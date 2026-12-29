# -*- coding: utf-8 -*-
"""
笛卡尔空间路径：直线 moveL 与圆弧 moveC

背景（对照《商用机械臂能力与性能测试验收调研报告》§4-#3「轨迹规划」/ P04~P07）
-------------------------------------------------------------------
报告要求轨迹规划「支持任务需要的**点到点和连续路径**」「平滑衔接，速度/加速度及
必要加加速度受控」。本项目此前只有**关节空间**的途经点规划（`teaching.plan_trajectory`）
与笛卡尔**遥操作**（逐帧增量），**没有**「给定末端直线/圆弧 → 自动走一条受控的
笛卡尔路径」这一类工业示教编程的基本能力。据此补齐。

实现思路
--------
1. 在**任务空间**定义路径几何：直线（起点→终点）或圆弧（过三点的圆）。
2. 用**梯形/三角速度剖面**给路径长度一个受控时间轴（巡航速度 + 加速度上限，
   必要时加加加速度上限）—— 满足 P04~P07「速度/加速度受控」。
3. 沿路径按固定 `rate` 采样出**笛卡尔位姿序列**（位置线性/弧向插值，姿态 SLERP）。
4. 逐点 **IK**（以上一点解为初值，保证关节解连续）→ **关节空间轨迹**（与
   teaching 同一 JSON schema，可直接回放 / 走 arm_web 回放链）。
5. 输出 `task` 元数据（几何类型、弧长/半径、末端速度/加速度峰值、IK 残差）。

坐标系与单位：URDF 关节角（度）↔ 轨迹存 rad；位姿在 base_link 世界系，m / rad。

用法::

    python -m arm_control.cartesian_path --selftest
    # 从当前位姿直线下移 0.1 m（示例，需真机可用）
    python -m arm_control.cartesian_path movel --dz -0.1 --out line.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arm_control.kinematics import load_kinematics
from arm_control.teach_transform import frame_from_dict, matrix_to_rpy

TRAJ_VERSION = 1
ARM_IDS = [1, 2, 3, 4, 5]
PATH_POSITION_TOL_M = 0.005


class PathError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# 位姿/旋转小工具
# --------------------------------------------------------------------------
def as_matrix(pose) -> np.ndarray:
    """位姿 → 4x4。支持 dict{xyz,rpy} / 4x4 / ([xyz],[rpy])"""
    if pose is None:
        return np.eye(4)
    if isinstance(pose, dict):
        return frame_from_dict(pose)
    if isinstance(pose, (list, tuple)) and len(pose) == 2:
        return frame_from_dict(pose)
    T = np.asarray(pose, dtype=float)
    if T.shape == (4, 4):
        return T
    raise PathError("位姿格式不支持（需 dict{xyz,rpy} 或 4x4）：{}".format(type(pose)))


def pose_dict(T) -> dict:
    T = np.asarray(T, dtype=float)
    return {"xyz": [round(float(v), 6) for v in T[:3, 3]],
            "rpy": [round(float(v), 6) for v in matrix_to_rpy(T[:3, :3])]}


def quat_from_matrix(R) -> np.ndarray:
    """旋转矩阵 → 单位四元数 [w,x,y,z]（Shepperd 法）"""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    d = float(q0 @ q1)
    if d < 0.0:            # 取最短弧
        q1 = -q1
        d = -d
    d = max(-1.0, min(1.0, d))
    if d > 0.9995:
        return _nlerp(q0, q1, t)
    th = math.acos(d)
    st = math.sin(th)
    return (math.sin((1 - t) * th) / st) * q0 + (math.sin(t * th) / st) * q1


def _nlerp(q0, q1, t: float) -> np.ndarray:
    q = (1 - t) * q0 + t * q1
    return q / np.linalg.norm(q)


# --------------------------------------------------------------------------
# 时间轴（梯形/三角速度剖面）
# --------------------------------------------------------------------------
def trapezoid_profile(length: float, v_max: float, a_max: float,
                      rate: float = 100.0) -> list:
    """
    直线路径长度 `length`、巡航速度 `v_max`、加速度上限 `a_max` →
    返回 `[(t, s), ...]`（s = 走过的弧长，0..length），固定 `rate` 采样。

    * 若加速段未达巡航速度即需减速 ⇒ 三角剖面（峰值 v = sqrt(a·L)）。
    """
    L = float(length)
    if L <= 1e-9:
        return [(0.0, 0.0)]
    v = max(1e-6, float(v_max))
    a = max(1e-6, float(a_max))
    t_acc = v / a
    s_acc = 0.5 * a * t_acc * t_acc
    if 2 * s_acc > L:                    # 三角
        v_pk = math.sqrt(a * L)
        t_acc = v_pk / a
        T = 2 * t_acc
        v_used = v_pk
        s_acc = 0.5 * a * t_acc * t_acc
    else:                                # 梯形
        T = 2 * t_acc + (L - 2 * s_acc) / v
        v_used = v

    n = max(2, int(round(T * float(rate))) + 1)
    out = []
    for k in range(n):
        t = T * k / (n - 1)
        if t <= t_acc:
            s = 0.5 * a * t * t
        elif t <= T - t_acc:
            s = s_acc + v_used * (t - t_acc)
        else:
            td = T - t
            s = L - 0.5 * a * td * td
        out.append((round(t, 6), max(0.0, min(L, s))))
    out[-1] = (round(T, 6), L)
    return out


def _apply_jerk(profile: list, jerk_limit: float, rate: float) -> list:
    """
    对已生成的时间轴做**加加速度抑制**：整体放慢（与 teaching 同思路）。
    有限差分估 |da/dt|max，若超限则把时间轴拉长 factor 倍，重新采样 s(t)。
    """
    if not jerk_limit or jerk_limit <= 0 or len(profile) < 4:
        return profile, 1.0
    ts = np.array([p[0] for p in profile])
    ss = np.array([p[1] for p in profile])
    dt = (ts[-1] - ts[0]) / (len(ts) - 1)
    if dt <= 0:
        return profile, 1.0
    acc = np.diff(ss, 2) / (dt * dt)
    jrk = np.diff(acc) / dt
    jmax = float(np.max(np.abs(jrk))) if jrk.size else 0.0
    if jmax <= float(jerk_limit):
        return profile, 1.0
    factor = (jmax / float(jerk_limit)) ** (1.0 / 3.0)
    factor = max(1.0, factor)
    T = ts[-1] * factor
    n = max(2, int(round(T * float(rate))) + 1)
    out = []
    for k in range(n):
        t = T * k / (n - 1)
        s = float(np.interp(t / factor, ts, ss))
        out.append((round(t, 6), s))
    return out, factor


# --------------------------------------------------------------------------
# 路径几何
# --------------------------------------------------------------------------
def line_poses(T0, T1) -> callable:
    """直线：返回 f(u∈[0,1]) → 4x4（位置线性，姿态 SLERP）"""
    T0 = as_matrix(T0)
    T1 = as_matrix(T1)
    q0, q1 = quat_from_matrix(T0[:3, :3]), quat_from_matrix(T1[:3, :3])
    p0, p1 = T0[:3, 3], T1[:3, 3]

    def f(u):
        T = np.eye(4)
        T[:3, 3] = p0 + u * (p1 - p0)
        T[:3, :3] = quat_to_matrix(slerp(q0, q1, u))
        return T
    return f


def circle_arc(T0, T_via, T1) -> tuple:
    """
    三点定圆的圆弧：返回 `(f, meta)`，`f(u∈[0,1])` → 4x4。

    位置沿圆（过 p0→pvia→p1 的走向）插值，姿态 SLERP；不足三点或共线时报错。
    """
    p0 = np.asarray(as_matrix(T0)[:3, 3], dtype=float)
    pv = np.asarray(as_matrix(T_via)[:3, 3], dtype=float)
    p1 = np.asarray(as_matrix(T1)[:3, 3], dtype=float)
    n = np.cross(p0 - pv, p1 - pv)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        raise PathError("圆弧三点共线（无法定圆）")
    n = n / nn
    # 在平面内以 pv 为原点建基
    e1 = (p0 - pv)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(n, e1)
    # 圆心 c 满足 |c-pv|=|c-p0|=|c-p1|：c = pv + x·e1 + y·e2，
    # 方程 c·(p_i-pv) = 0.5·|p_i|²-0.5·|pv|² ⇒ 等价于 x·e1·a_i + y·e2·a_i = 0.5·|a_i|²
    a1 = np.array([p0 - pv, p1 - pv])
    b1 = 0.5 * np.array([a1[0] @ a1[0], a1[1] @ a1[1]])
    A2 = np.array([[a1[0] @ e1, a1[0] @ e2],
                   [a1[1] @ e1, a1[1] @ e2]])
    xy = np.linalg.solve(A2, b1)
    center = pv + xy[0] * e1 + xy[1] * e2
    radius = float(np.linalg.norm(p0 - center))
    # 角度参数
    u0 = math.atan2((p0 - center) @ e2, (p0 - center) @ e1)
    uv = math.atan2((pv - center) @ e2, (pv - center) @ e1)
    u1 = math.atan2((p1 - center) @ e2, (p1 - center) @ e1)

    def _norm(a):
        while a < 0:
            a += 2 * math.pi
        return a
    # 选择经过 pv 的方向（顺/逆），使 [u0→uv] 与 [u0→u1] 同向
    d1 = _norm(uv - u0)
    d2 = _norm(u1 - u0)
    sgn = 1.0 if d1 <= d2 else -1.0
    span = (d2 if sgn > 0 else (2 * math.pi - d2))
    q0, q1 = quat_from_matrix(as_matrix(T0)[:3, :3]), quat_from_matrix(as_matrix(T1)[:3, :3])

    def f(u):
        ang = u0 + sgn * span * u
        p = center + radius * (math.cos(ang) * e1 + math.sin(ang) * e2)
        T = np.eye(4)
        T[:3, 3] = p
        T[:3, :3] = quat_to_matrix(slerp(q0, q1, u))
        return T
    meta = {"center": [round(float(v), 6) for v in center],
            "radius": round(radius, 6),
            "normal": [round(float(v), 6) for v in n],
            "arc_angle": round(float(span), 6),
            "arc_length": round(radius * span, 6)}
    return f, meta


# --------------------------------------------------------------------------
# 生成关节轨迹
# --------------------------------------------------------------------------
def _ik_track(pose_fn, length, profile, q_seed_deg, kin, ori_weight: float = 0.01,
              pos_tol: float = PATH_POSITION_TOL_M) -> tuple:
    """沿 `pose_fn(u)` 按 `profile` 采样并 IK，返回 (samples, max_err, over, worst)"""
    samples = []
    seed = [float(v) for v in q_seed_deg]
    max_err = 0.0
    over = 0
    worst = -1
    for k, (t, s) in enumerate(profile):
        u = 0.0 if length <= 1e-9 else max(0.0, min(1.0, s / length))
        T = pose_fn(u)
        if not np.all(np.isfinite(T)):
            raise PathError(f"[IK_NOT_CONVERGED] 路点 {k} 含非有限位姿")
        solve = getattr(kin, "solve_ik", None)
        if solve:
            result = solve(seed, T, orientation_weight=ori_weight, position_tolerance=pos_tol)
            q = result.joint_positions_deg  # caller reports the worst residual and rejects export
        else:
            q = kin.inverse_kinematics(seed, T, orientation_weight=ori_weight)
        if len(q) < len(ARM_IDS) or not np.all(np.isfinite(q)):
            raise PathError(f"[IK_NOT_CONVERGED] 路点 {k} 产生非有限或不完整逆解")
        seed = [float(v) for v in q]
        Tk = kin.forward_kinematics(q)
        err = float(np.linalg.norm(Tk[:3, 3] - T[:3, 3]))
        if not math.isfinite(err):
            raise PathError(f"[IK_NOT_CONVERGED] 路点 {k} 产生非有限逆解")
        if err > max_err:
            max_err, worst = err, k
        if err > pos_tol:
            over += 1
        samples.append({"t": t, "q": [math.radians(float(v)) for v in q]})
    if over:
        raise PathError(f"[IK_NOT_CONVERGED] {over} 个路点超差；最差路点 {worst}，"
                        f"误差 {max_err:.4f} m > {pos_tol:.4f} m，拒绝导出轨迹")
    return samples, max_err, over, worst


def build_traj(samples, ids=None, rate: float = 100.0, notes: str = "",
               task: dict = None, ik: dict = None) -> dict:
    out = {
        "version": TRAJ_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rate": float(rate),
        "ids": list(ids) if ids else list(ARM_IDS),
        "unit": "rad",
        "frame": "urdf",
        "notes": notes,
        "markers": [],
        "samples": samples,
    }
    if task:
        out["task"] = task
    if ik:
        out["ik"] = ik
    return out


def move_l(start_pose, end_pose, q_seed_deg, kin=None, rate: float = 100.0,
           cruise: float = 0.24, accel: float = 0.5, jerk: float = None,
           ids=None, notes: str = "") -> dict:
    """笛卡尔**直线** moveL → 关节轨迹 dict"""
    kin = kin or load_kinematics()
    T0, T1 = as_matrix(start_pose), as_matrix(end_pose)
    length = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    profile = trapezoid_profile(length, cruise, accel, rate)
    profile, tscale = _apply_jerk(profile, jerk, rate)
    samples, err, over, worst = _ik_track(line_poses(T0, T1), length, profile,
                                          q_seed_deg, kin)
    task = {"type": "moveL", "length": round(length, 6),
            "cruise": cruise, "accel": accel, "jerk": jerk,
            "duration": round(profile[-1][0], 4), "time_scale": round(tscale, 4),
            "start": pose_dict(T0), "end": pose_dict(T1)}
    return build_traj(samples, ids, rate,
                      notes or "笛卡尔直线 moveL（{} m）".format(round(length, 4)),
                      task=task,
                      ik={"max_pos_err": round(err, 5), "over_tol": over, "worst_index": worst})


def move_circle(start_pose, via_pose, end_pose, q_seed_deg, kin=None,
                rate: float = 100.0, cruise: float = 0.24, accel: float = 0.5,
                jerk: float = None, ids=None, notes: str = "") -> dict:
    """笛卡尔**圆弧** moveC（过三点的圆）→ 关节轨迹 dict"""
    kin = kin or load_kinematics()
    T0, Tv, T1 = as_matrix(start_pose), as_matrix(via_pose), as_matrix(end_pose)
    f, meta = circle_arc(T0, Tv, T1)
    length = meta["arc_length"]
    profile = trapezoid_profile(length, cruise, accel, rate)
    profile, tscale = _apply_jerk(profile, jerk, rate)
    samples, err, over, worst = _ik_track(f, length, profile, q_seed_deg, kin)
    task = {"type": "moveC", "length": round(length, 6),
            "cruise": cruise, "accel": accel, "jerk": jerk,
            "duration": round(profile[-1][0], 4), "time_scale": round(tscale, 4),
            "arc": meta, "start": pose_dict(T0), "end": pose_dict(T1)}
    return build_traj(samples, ids, rate,
                      notes or "笛卡尔圆弧 moveC（R={} m）".format(meta["radius"]),
                      task=task,
                      ik={"max_pos_err": round(err, 5), "over_tol": over, "worst_index": worst})


def joint_to_task(traj, kin=None) -> dict:
    """把关节轨迹映射成末端位姿序列（验证/可视化用）"""
    kin = kin or load_kinematics()
    if traj.get("unit", "rad") != "rad" or traj.get("joint_frame", traj.get("frame", "urdf")) != "urdf":
        raise PathError("[TRAJ_FRAME] 正解需要 URDF 弧度关节角")
    ids = traj.get("ids")
    if (not isinstance(ids, list) or any(type(m) is not int for m in ids)
            or len(ids) != len(set(ids)) or not set(ARM_IDS).issubset(ids)):
        raise PathError("[TRAJ_JOINTS] 正解需要完整且不重复的 ID1–ID5")
    id_col = {m: k for k, m in enumerate(ids)}
    poses = []
    for s in (traj.get("samples") or []):
        q = s.get("q") or []
        if len(q) != len(ids) or not all(math.isfinite(float(v)) for v in q):
            raise PathError("[TRAJ_JOINTS] 关节角列数不匹配或含非有限数")
        deg = [math.degrees(float(q[id_col[m]])) for m in ARM_IDS]
        T = kin.forward_kinematics(deg)
        poses.append(pose_dict(T))
    return {"n": len(poses), "poses": poses}


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  cartesian_path 离线自检（moveL / moveC）")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    kin = load_kinematics()
    q0 = [0.0, 0.0, 0.0, 0.0, 0.0]
    T0 = kin.forward_kinematics(q0)
    # 末端平移一小段（可达）
    T1 = T0.copy()
    T1[:3, 3] = T0[:3, 3] + np.array([0.0, 0.08, 0.0])

    t_line = move_l(pose_dict(T0), pose_dict(T1), q0, kin=kin,
                    rate=100.0, cruise=0.15, accel=0.4)
    poses = joint_to_task(t_line, kin)["poses"]
    p_first = np.array(poses[0]["xyz"])
    p_last = np.array(poses[-1]["xyz"])
    check("moveL 起点到位", np.linalg.norm(p_first - T0[:3, 3]) < 3e-3,
          np.linalg.norm(p_first - T0[:3, 3]))
    check("moveL 终点到位", np.linalg.norm(p_last - T1[:3, 3]) < 3e-3,
          np.linalg.norm(p_last - T1[:3, 3]))
    check("moveL IK 残差小", t_line["ik"]["max_pos_err"] < 5e-3,
          t_line["ik"]["max_pos_err"])
    # 中点应在直线上
    pmid = np.array(poses[len(poses) // 2]["xyz"])
    d_line = np.linalg.norm(np.cross(T1[:3, 3] - T0[:3, 3],
                                     pmid - T0[:3, 3])) / np.linalg.norm(T1[:3, 3] - T0[:3, 3])
    check("moveL 中点共线", d_line < 5e-3, d_line)
    check("moveL 有 task 元数据", t_line["task"]["type"] == "moveL")
    check("moveL 时长>0", t_line["task"]["duration"] > 0, t_line["task"]["duration"])

    # 速度上限：相邻帧任务空间速度 ≤ cruise×1.1
    ps = np.array([p["xyz"] for p in poses])
    ts = np.array([s["t"] for s in t_line["samples"]])
    vmax = max(np.linalg.norm((ps[i + 1] - ps[i]) / max(ts[i + 1] - ts[i], 1e-9))
               for i in range(len(ps) - 1))
    check("moveL 峰值速度≤巡航×1.1", vmax <= 0.15 * 1.1 + 1e-6, vmax)

    # 圆弧：三点定圆（z 略有起伏 ⇒ 非共线），验证圆周半径一致性
    P0 = np.array([0.10, 0.00, 0.40])
    Pv = np.array([0.05, 0.05, 0.42])
    P1 = np.array([0.00, 0.10, 0.40])
    A0 = np.eye(4); A0[:3, 3] = P0; A0[:3, :3] = T0[:3, :3]
    Av = np.eye(4); Av[:3, 3] = Pv; Av[:3, :3] = T0[:3, :3]
    A1 = np.eye(4); A1[:3, 3] = P1; A1[:3, :3] = T0[:3, :3]
    t_arc = move_circle(pose_dict(A0), pose_dict(Av), pose_dict(A1), q0, kin=kin,
                        rate=100.0, cruise=0.15, accel=0.4)
    arc = t_arc["task"]["arc"]
    poses_a = joint_to_task(t_arc, kin)["poses"]
    pa = np.array([p["xyz"] for p in poses_a])
    c = np.array(arc["center"])
    rr = np.array([np.linalg.norm(p - c) for p in pa])
    check("moveC 起点到位", np.linalg.norm(pa[0] - P0) < 1.2e-2, np.linalg.norm(pa[0] - P0))
    check("moveC 过中间点", min(np.linalg.norm(p - Pv) for p in pa) < 1.2e-2,
          float(min(np.linalg.norm(p - Pv) for p in pa)))
    check("moveC 终点到位", np.linalg.norm(pa[-1] - P1) < 1.2e-2, np.linalg.norm(pa[-1] - P1))
    check("moveC 半径一致(≤12mm)", float(np.max(np.abs(rr - arc["radius"]))) < 1.2e-2,
          float(np.max(np.abs(rr - arc["radius"]))))
    check("moveC 半径∈(0.05,0.20)", 0.05 < arc["radius"] < 0.20, arc["radius"])
    check("moveC task 类型", t_arc["task"]["type"] == "moveC")

    # 时间剖面
    pr = trapezoid_profile(0.3, 0.2, 0.4, rate=100.0)
    check("梯形剖面首=0", pr[0][1] == 0.0)
    check("梯形剖面末=L", abs(pr[-1][1] - 0.3) < 1e-9, pr[-1][1])
    check("梯形剖面单调不减", all(pr[i + 1][1] >= pr[i][1] - 1e-9 for i in range(len(pr) - 1)))

    # 三点共线报错
    try:
        circle_arc(pose_dict(np.eye(4)),
                   pose_dict(np.array([[1, 0, 0, 0.1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)),
                   pose_dict(np.array([[1, 0, 0, 0.2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)))
        check("三点共线应报错", False, "未报错")
    except PathError:
        check("三点共线应报错", True)

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _current_ee(args):
    """连真机/仿真读当前关节并算末端位姿（CLI 用；离线时不出调用）"""
    raise PathError("CLI 需接入 arm_control.arm.Arm；请用 --from-joints 指定起始关节角")


def _parse_pose(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 6:
        raise PathError("位姿需 6 个数：x,y,z,r,p,y（m/rad）")
    return {"xyz": v[:3], "rpy": v[3:]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="笛卡尔路径规划 moveL / moveC")
    p.add_argument("--selftest", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    m = sub.add_parser("movel", help="直线路径")
    m.add_argument("--start", required=True, help="起点位姿 x,y,z,r,p,y")
    m.add_argument("--end", required=True, help="终点位姿 x,y,z,r,p,y")
    m.add_argument("--q-seed", default="0,0,0,0,0", help="起始关节角（度，IK 初值）")
    m.add_argument("--cruise", type=float, default=0.24)
    m.add_argument("--accel", type=float, default=0.5)
    m.add_argument("--jerk", type=float, default=0.0)
    m.add_argument("--rate", type=float, default=100.0)
    m.add_argument("--out", required=True)
    c = sub.add_parser("movec", help="圆弧路径")
    c.add_argument("--start", required=True)
    c.add_argument("--via", required=True)
    c.add_argument("--end", required=True)
    c.add_argument("--q-seed", default="0,0,0,0,0")
    c.add_argument("--cruise", type=float, default=0.24)
    c.add_argument("--accel", type=float, default=0.5)
    c.add_argument("--jerk", type=float, default=0.0)
    c.add_argument("--rate", type=float, default=100.0)
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.selftest:
        return selftest()
    q_seed = [float(v) for v in args.q_seed.split(",")]
    jerk = args.jerk if args.jerk > 0 else None
    if args.cmd == "movel":
        traj = move_l(_parse_pose(args.start), _parse_pose(args.end), q_seed,
                      rate=args.rate, cruise=args.cruise, accel=args.accel, jerk=jerk)
    elif args.cmd == "movec":
        traj = move_circle(_parse_pose(args.start), _parse_pose(args.via),
                           _parse_pose(args.end), q_seed, rate=args.rate,
                           cruise=args.cruise, accel=args.accel, jerk=jerk)
    else:
        p.print_help()
        return 0
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(traj, f, ensure_ascii=False, indent=1)
    print("已生成 {} → {}（{} 点，IK 残差 max={:.4f} m）".format(
        traj["task"]["type"], args.out, len(traj["samples"]),
        traj["ik"]["max_pos_err"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
