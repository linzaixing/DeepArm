# -*- coding: utf-8 -*-
"""
示教轨迹的**工件坐标迁移**与**参数化复用**

背景（对照《商用机械臂能力与性能测试验收调研报告》§4.1 / §4 示教行 / E01）
-------------------------------------------------------------------
报告要求「示教」能力项应做到：保存工具与**工件坐标系**，并能「改一个工件坐标就复用
任务，不需要重教所有点」（§4.1），以及「参数化复用」（§4 能力矩阵）。

本模块把一条已示教/已规划的**关节空间轨迹**重新投影到一个**新的工件坐标系**上：

    对每个采样点 q（rad）
        q → FK → T_tool（base_link 世界系）
        T'_tool = F · T_tool     （F = 目标工件系相对源工件系的刚体变换）
        T'_tool → IK → q'        （以上一点解为初值，保证解连续）
    重排回轨迹 schema（version 1）→ 可直接 save()/网页回放

因此「工件平移/绕基座回转」后无需重新示教，只改工件系即可复用整条轨迹。
「参数化复用」通过 :func:`scale_time`（速度/节拍缩放）与 :func:`replicate`
（同一轨迹铺到多个工件位）实现。

坐标系与单位
------------
* 轨迹 `samples[].q`：**rad，URDF 关节角空间**（与 teaching 记录/回放同口径）。
* 工件系 `frame`：`{"xyz": [x,y,z] (m), "rpy": [r,p,y] (rad)}`，相对 **base_link**。
* FK/IK 由 `DeepArmKinematics`（纯 NumPy）承担 —— 不依赖 pinocchio/placo，
  离线可跑（真机/仿真同一套运动学）。
* 夹爪 ID6 不在运动学链上：其列**原样透传**，不参与迁移。

用法::

    python -m arm_control.teach_transform --selftest
    python -m arm_control.teach_transform migrate --file teach_x.json \
        --xyz 0.10 0 0 --rpy 0 0 0.7854 --out teach_x_moved.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: URDF 与工具坐标系（与 gravity.py / teleop_cartesian.py 同源）
URDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "urdf", "URDF_armv001_a3tip.urdf")
TOOL_FRAME = "tool_tcp"

#: 运动学链关节名（**必须**与电机 ID 1..5 一一对应，顺序即链顺序）
ARM_JOINT_NAMES = ["first_joint", "second_joint", "third_joint",
                   "fourth_joint", "fifth_joint"]
ARM_IDS = [1, 2, 3, 4, 5]
#: 夹爪 ID（不在链上，迁移时原样保留）
GRIPPER_ID = 6

TRAJ_VERSION = 1


class TransformError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# 运动学加载（绕过 lerobot 插件「同名命名空间目录」陷阱，直接按文件加载）
# --------------------------------------------------------------------------
_KIN_CACHE = {}


def load_kinematics(urdf_path: str = None):
    """
    加载 `DeepArmKinematics`（纯 NumPy，独立于 lerobot 包结构）。

    为什么不用 `import lerobot_robot_deeparm.deeparm_kinematics`：仓库根存在
    同名工程目录 `lerobot_robot_deeparm/`（内含真正的包），当仓库根进 sys.path 时
    `import lerobot_robot_deeparm` 可能命中**空壳命名空间**（项目既有教训）。
    这里用 `importlib` 按**文件路径**加载，稳定且与插件工程解耦。
    """
    path = os.path.abspath(urdf_path or URDF_PATH)
    if path in _KIN_CACHE:
        return _KIN_CACHE[path]
    mod_path = os.path.join(REPO_ROOT, "lerobot_robot_deeparm",
                            "lerobot_robot_deeparm", "deeparm_kinematics.py")
    if not os.path.isfile(mod_path):
        raise TransformError("找不到运动学模块：{}".format(mod_path))
    spec = importlib.util.spec_from_file_location("_deeparm_kinematics", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kin = mod.DeepArmKinematics(path, target_frame_name=TOOL_FRAME,
                                joint_names=list(ARM_JOINT_NAMES))
    _KIN_CACHE[path] = kin
    return kin


# --------------------------------------------------------------------------
# 刚体变换小工具（约定与 URDF 一致：R = Rz(y) · Ry(p) · Rx(r)）
# --------------------------------------------------------------------------
def rpy_to_matrix(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def matrix_to_rpy(R) -> list:
    """旋转矩阵 → URDF rpy（用于诊断/回读，非必需）"""
    R = np.asarray(R, dtype=float)
    sy = -R[2, 0]
    if abs(sy) < 1.0 - 1e-9:
        p = math.asin(float(np.clip(sy, -1.0, 1.0)))
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:  # 万向节锁
        p = math.pi / 2 if sy > 0 else -math.pi / 2
        r = 0.0
        y = math.atan2(-R[0, 1], R[1, 1])
    return [r, p, y]


def frame_matrix(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """工件系（相对 base_link）→ 4x4 齐次矩阵"""
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = [float(v) for v in xyz]
    return T


def frame_from_dict(frame) -> np.ndarray:
    """`{"xyz":[...], "rpy":[...]}`（或 None=单位阵）→ 4x4"""
    if frame is None:
        return np.eye(4)
    if isinstance(frame, (list, tuple)) and len(frame) == 2:
        return frame_matrix(frame[0], frame[1])
    xyz = frame.get("xyz") or [0.0, 0.0, 0.0]
    rpy = frame.get("rpy") or [0.0, 0.0, 0.0]
    return frame_matrix(xyz, rpy)


def invert_T(T) -> np.ndarray:
    """刚体逆（R 正交 ⇒ 逆=Rᵀ，平移=−Rᵀ·t），比通用求逆更稳"""
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def relative_transform(source_frame, target_frame) -> np.ndarray:
    """
    源工件系 → 目标工件系的变换 `F = T_dst · T_src⁻¹`（均在 base_link 下表达）。

    `source_frame=None` 视为单位阵（直接在基座系示教的情况）。
    """
    return frame_from_dict(target_frame) @ invert_T(frame_from_dict(source_frame))


def normalize_frame(frame) -> dict:
    """统一成 `{"name":str,"xyz":[3],"rpy":[3]}`（None → 单位系）"""
    if frame is None:
        return {"name": "", "xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]}
    if isinstance(frame, dict):
        return {"name": str(frame.get("name", "") or ""),
                "xyz": [float(v) for v in (frame.get("xyz") or [0.0, 0.0, 0.0])],
                "rpy": [float(v) for v in (frame.get("rpy") or [0.0, 0.0, 0.0])]}
    raise TransformError("工件系必须是 dict 或 None")


# --------------------------------------------------------------------------
# 轨迹迁移
# --------------------------------------------------------------------------
def _arm_columns(ids) -> list:
    """返回 `arm_ids` 出现在 `ids` 里的列号（按 ID 1..5 顺序排列）"""
    id_col = {int(m): k for k, m in enumerate(ids)}
    cols = []
    for mid in ARM_IDS:
        if mid in id_col:
            cols.append((mid, id_col[mid]))
    return cols


def transform_trajectory(traj: dict, target_frame, source_frame=None,
                         kin=None, pos_tol: float = 2e-3,
                         ori_weight: float = 0.01, keep_vel: bool = True) -> dict:
    """
    把轨迹重新投影到**目标工件坐标系**，返回一条同 schema 的新轨迹。

    Args:
        traj:         源轨迹 dict（teaching / plan_trajectory 产物，version 1）
        target_frame: 目标工件系 `{"xyz":[3],"rpy":[3]}` 或 None（=回基座系）
        source_frame: 源工件系（源轨迹当初相对它示教）；None=单位阵
        kin:          `DeepArmKinematics`；None 时按 URDF 自动加载
        pos_tol:      单点位置残差告警阈值（m）
        ori_weight:   IK 姿态权重（软姿态，5 自由度臂位置优先）
        keep_vel:     是否保留原样本的 v/tau 列（仅供 schema 兼容）

    Returns:
        新轨迹 dict（追加 `frame` 与 `migration` 字段），**不修改入参**。
    """
    if traj.get("version") != TRAJ_VERSION:
        raise TransformError("轨迹版本不支持：{}".format(traj.get("version")))
    samples = traj.get("samples") or []
    if len(samples) < 2:
        raise TransformError("轨迹样本不足（至少 2 个点）")

    ids = [int(m) for m in (traj.get("ids") or ARM_IDS)]
    cols = _arm_columns(ids)
    if len(cols) < 2:
        raise TransformError("轨迹缺少臂关节列（找到 ID {}）".format(
            [m for m, _ in cols]))

    F = relative_transform(source_frame, target_frame)
    kin = kin or load_kinematics()
    nq = len(ids)

    new_samples = []
    seed_deg = None
    max_err = 0.0
    over = 0
    worst_idx = -1

    for i, s in enumerate(samples):
        q = [float(v) for v in s["q"]]
        if len(q) != nq:
            raise TransformError("样本 {} 维度 {} != ids 长度 {}".format(i, len(q), nq))
        # 组装臂关节向量（ID 1..5 顺序 == 链关节顺序）
        deg = [math.degrees(q[k]) for _m, k in cols]
        T = kin.forward_kinematics(deg)
        T2 = F @ T
        init = seed_deg if seed_deg is not None else deg
        q2 = kin.inverse_kinematics(init, T2, orientation_weight=ori_weight)
        seed_deg = [float(v) for v in q2]
        # 残差（位置）：IK 后 FK 与目标之差
        T_chk = kin.forward_kinematics(q2)
        err = float(np.linalg.norm(T_chk[:3, 3] - T2[:3, 3]))
        if err > max_err:
            max_err = err
            worst_idx = i
        if err > pos_tol:
            over += 1

        out_q = list(q)
        for j, (_m, k) in enumerate(cols):
            out_q[k] = math.radians(float(q2[j]))
        ns = {"t": s.get("t", 0.0), "q": out_q}
        if keep_vel:
            if "v" in s:
                ns["v"] = list(s["v"])
            if "tau" in s:
                ns["tau"] = list(s["tau"])
        new_samples.append(ns)

    out = dict(traj)
    out["samples"] = new_samples
    out["ids"] = list(ids)
    out["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out["frame"] = normalize_frame(target_frame)
    out["migration"] = {
        "source_frame": normalize_frame(source_frame),
        "target_frame": normalize_frame(target_frame),
        "tool": TOOL_FRAME,
        "n": len(new_samples),
        "max_pos_err": round(max_err, 5),
        "pos_tol": float(pos_tol),
        "over_tol": over,
        "worst_index": worst_idx,
    }
    base_notes = (traj.get("notes") or "").strip()
    tf = normalize_frame(target_frame)
    tag = "工件迁移 → xyz={} rpy={}".format(
        [round(v, 4) for v in tf["xyz"]], [round(v, 4) for v in tf["rpy"]])
    out["notes"] = (base_notes + " | " + tag).strip(" |")
    return out


def scale_time(traj: dict, factor: float) -> dict:
    """
    **参数化复用**：整体缩放时间轴（factor>1 变慢 / <1 变快），几何不变。

    只改每个样本的 `t`（与 markers 的 `t`），不改 `q`、`ids`、`rate` 口径。
    """
    f = float(factor)
    if f <= 0:
        raise TransformError("时间缩放因子必须 > 0")
    samples = traj.get("samples") or []
    if len(samples) < 2:
        raise TransformError("轨迹样本不足（至少 2 个点）")
    t0 = float(samples[0].get("t", 0.0))
    out = dict(traj)
    out["samples"] = [dict(s, t=round(t0 + (float(s.get("t", 0.0)) - t0) * f, 5))
                      for s in samples]
    if traj.get("markers"):
        out["markers"] = [dict(m, t=round(t0 + (float(m.get("t", 0.0)) - t0) * f, 5))
                          for m in traj["markers"]]
    out["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if traj.get("dynamics"):
        d = dict(traj["dynamics"])
        d["time_scale"] = round(float(d.get("time_scale", 1.0)) * f, 4)
        out["dynamics"] = d
    if out.get("migration"):
        m = dict(out["migration"])
        m["time_scale_applied"] = f
        out["migration"] = m
    return out


def replicate(traj: dict, frames, kin=None, source_frame=None) -> list:
    """
    **参数化复用**：同一条源轨迹铺到若干个工件位 → 列表（每项一条新轨迹）。

    典型用法：一排工件的抓放只示教一次，其余靠 `frames`（每个工件的 xyz/rpy）批量生成。
    """
    frames = list(frames or [])
    if not frames:
        raise TransformError("frames 不能为空")
    return [transform_trajectory(traj, f, source_frame=source_frame, kin=kin)
            for f in frames]


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def _fake_traj(n=25, nq=6):
    """构造一条 q2 单调移动的小轨迹（含夹爪列，验证透传）"""
    samples = []
    for i in range(n):
        q = [0.0] * nq
        q[1] = 0.20 + 0.30 * i / (n - 1)   # second_joint 慢速移动
        q[2] = 0.10
        q[5] = 0.30 + 0.20 * i / (n - 1)   # 夹爪列（rad）
        samples.append({"t": round(0.02 * i, 5), "q": q,
                        "v": [0.0] * nq, "tau": [0.0] * nq})
    return {"version": 1, "created": "2026-01-01T00:00:00", "rate": 50.0,
            "ids": [1, 2, 3, 4, 5, 6], "unit": "rad", "notes": "", "markers": [],
            "samples": samples}


def selftest() -> int:
    print("=" * 68)
    print("  teach_transform 离线自检（工件坐标迁移 + 参数化复用）")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    kin = load_kinematics()
    traj = _fake_traj()

    # 1) 恒等迁移（源=目标=单位系）解应基本不变
    ident = transform_trajectory(traj, target_frame=None, source_frame=None, kin=kin)
    dq = max(abs(ident["samples"][i]["q"][j] - traj["samples"][i]["q"][j])
             for i in range(len(traj["samples"])) for j in ARM_IDS)
    check("恒等迁移 q 几乎不变", dq < 5e-3, dq)
    check("恒等迁移位置残差≈0", ident["migration"]["max_pos_err"] < 1e-4,
          ident["migration"]["max_pos_err"])
    check("轨迹样本数保持", len(ident["samples"]) == len(traj["samples"]))

    # 2) 夹爪列原样透传
    g_ok = all(abs(ident["samples"][i]["q"][5] - traj["samples"][i]["q"][5]) < 1e-12
               for i in range(len(traj["samples"])))
    check("夹爪列原样透传", g_ok)

    # 3) 平移 +Z 0.05：FK 首点应整体上移 0.05
    dz = 0.05
    moved = transform_trajectory(traj, target_frame={"xyz": [0, 0, dz]}, kin=kin)
    p0 = kin.forward_kinematics([math.degrees(v) for v in traj["samples"][0]["q"][:5]])[:3, 3]
    p0m = kin.forward_kinematics([math.degrees(v) for v in moved["samples"][0]["q"][:5]])[:3, 3]
    check("工件 +Z 平移：FK 随动", abs((p0m[2] - p0[2]) - dz) < 5e-3,
          (p0[2], p0m[2]))
    check("平移迁移位置残差小", moved["migration"]["max_pos_err"] < 5e-3,
          moved["migration"]["max_pos_err"])

    # 4) 相对变换组合性：先迁到 src，再从 src 迁到 dst  == 直接迁到 dst
    src = {"xyz": [0.0, 0.0, 0.05], "rpy": [0, 0, 0]}
    dst = {"xyz": [0.0, 0.0, 0.10], "rpy": [0, 0, 0]}
    t_src = transform_trajectory(traj, target_frame=src, source_frame=None, kin=kin)
    t_via = transform_trajectory(t_src, target_frame=dst, source_frame=src, kin=kin)
    t_dir = transform_trajectory(traj, target_frame=dst, source_frame=None, kin=kin)
    q_via = t_via["samples"][0]["q"][:5]
    q_dir = t_dir["samples"][0]["q"][:5]
    dv = max(abs(q_via[j] - q_dir[j]) for j in range(5))
    check("相对变换可组合（via==direct）", dv < 5e-3, dv)

    # 5) 绕基座 Z 转 90°：位置的 xy 旋转
    rot = transform_trajectory(traj, target_frame={"rpy": [0, 0, math.pi / 2]}, kin=kin)
    pr0 = kin.forward_kinematics([math.degrees(v) for v in rot["samples"][0]["q"][:5]])[:3, 3]
    x, y = p0[0], p0[1]
    check("绕 Z 转 90°：x'≈-y, y'≈x",
          abs(pr0[0] - (-y)) < 8e-3 and abs(pr0[1] - x) < 8e-3,
          (p0[:2], pr0[:2]))

    # 6) 参数化：时间缩放
    slow = scale_time(traj, 2.0)
    t_first2 = slow["samples"][1]["t"] - slow["samples"][0]["t"]
    t_first1 = traj["samples"][1]["t"] - traj["samples"][0]["t"]
    check("时间缩放 ×2", abs(t_first2 - 2 * t_first1) < 1e-6, (t_first1, t_first2))
    check("缩放不改 q", slow["samples"][3]["q"] == traj["samples"][3]["q"])
    try:
        scale_time(traj, 0)
        check("缩放非法因子应报错", False, "未报错")
    except TransformError:
        check("缩放非法因子应报错", True)

    # 7) 参数化：多工件复现
    frames = [{"name": "A", "xyz": [0, 0, 0.0]},
              {"name": "B", "xyz": [0.08, 0, 0]},
              {"name": "C", "xyz": [0, 0.08, 0]}]
    reps = replicate(traj, frames, kin=kin)
    check("批量复现条数", len(reps) == 3, len(reps))
    check("批量各条 frame 名保留",
          [r["frame"]["name"] for r in reps] == ["A", "B", "C"],
          [r["frame"]["name"] for r in reps])
    pA = kin.forward_kinematics([math.degrees(v) for v in reps[0]["samples"][0]["q"][:5]])[:3, 3]
    pB = kin.forward_kinematics([math.degrees(v) for v in reps[1]["samples"][0]["q"][:5]])[:3, 3]
    check("批量 B 相对 A 平移 0.08",
          abs(np.linalg.norm(pB - pA) - 0.08) < 8e-3, float(np.linalg.norm(pB - pA)))

    # 8) 入参未被修改
    check("入参轨迹未被修改",
          traj["samples"][0]["q"][1] == _fake_traj()["samples"][0]["q"][1])

    # 9) 异常输入
    try:
        transform_trajectory({"version": 2, "samples": []}, None, kin=kin)
        check("版本不符应报错", False, "未报错")
    except TransformError:
        check("版本不符应报错", True)
    try:
        transform_trajectory({"version": 1, "ids": [1], "samples": [
            {"t": 0, "q": [0]}, {"t": 1, "q": [0]}]}, None, kin=kin)
        check("臂关节列不足应报错", False, "未报错")
    except TransformError:
        check("臂关节列不足应报错", True)

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description="示教轨迹工件坐标迁移 / 参数化复用",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="离线自检")
    sub = p.add_subparsers(dest="cmd")

    m = sub.add_parser("migrate", help="把轨迹迁移到新工件坐标系")
    m.add_argument("--file", required=True, help="源轨迹 JSON")
    m.add_argument("--xyz", nargs=3, type=float, default=[0, 0, 0],
                   help="目标工件系平移 m")
    m.add_argument("--rpy", nargs=3, type=float, default=[0, 0, 0],
                   help="目标工件系姿态 rad")
    m.add_argument("--src-xyz", nargs=3, type=float, default=[0, 0, 0],
                   help="源工件系平移 m（默认基座系）")
    m.add_argument("--src-rpy", nargs=3, type=float, default=[0, 0, 0],
                   help="源工件系姿态 rad")
    m.add_argument("--scale", type=float, default=1.0, help="附带的节拍缩放因子")
    m.add_argument("--out", default=None, help="输出路径")
    return p


def cmd_migrate(args) -> int:
    with open(args.file, "r", encoding="utf-8") as f:
        traj = json.load(f)
    out = transform_trajectory(
        traj,
        target_frame={"xyz": list(args.xyz), "rpy": list(args.rpy)},
        source_frame={"xyz": list(args.src_xyz), "rpy": list(args.src_rpy)})
    if abs(args.scale - 1.0) > 1e-9:
        out = scale_time(out, args.scale)
    path = args.out
    if not path:
        base = os.path.splitext(os.path.basename(args.file))[0]
        path = os.path.join(os.path.dirname(os.path.abspath(args.file)),
                            "{}_migrated_{}.json".format(
                                base, time.strftime("%Y%m%d_%H%M%S")))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("已生成迁移轨迹：{}".format(path))
    print("  位置残差 max={:.4f} m，超限样本 {} / {}".format(
        out["migration"]["max_pos_err"], out["migration"]["over_tol"],
        out["migration"]["n"]))
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    if args.cmd == "migrate":
        return cmd_migrate(args)
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
