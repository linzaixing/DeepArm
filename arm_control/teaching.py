# -*- coding: utf-8 -*-
"""
拖动示教骨架 —— kp=0 柔顺拖动 + 重力补偿 + 记录/回放

原理
----
示教时把位置环"关掉"（**kp = 0**），只留阻尼（kd）+ 重力前馈：
  * kp = 0    → 电机不再"顶住"目标位置，人手可以自由拖动
  * kd 自适应 → 慢速拖动时阻尼大（稳、不晃），快速拖动时阻尼小（轻、不黏）
                公式与 EDULITE_A3 一致：洛伦兹衰减 + EMA 平滑
  * 重力前馈   → 抵消自重，否则失能/零力矩状态下机械臂会直接砸下来

⚠️ **没有重力补偿就不要开示教**：kp=0 时电机只出力矩 τ_ff，
   没有 τ_ff 的关节会因重力自由下坠。`DragTeacher` 会在未挂载重力补偿时告警。

状态机
------
    IDLE ──start()──▶ READY ──begin_record()──▶ RECORDING
                        ▲                          │
                        └──────stop_record()───────┘
    PAUSED 可在 RECORDING 中暂停/恢复；REPLAY 独立于上述流程。

数据格式（JSON，版本 1）::

    {
      "version": 1,
      "created": "2026-09-22T10:30:00",
      "rate": 50.0,
      "ids": [1, 2, 3, 4, 5],
      "unit": "rad",
      "markers": [{"t": 1.23, "label": "抓取点"}],
      "samples": [{"t": 0.0, "q": [...], "v": [...], "tau": [...]}, ...]
    }

用法::

    python -m arm_control.teaching --port COM10 record --gravity --seconds 30
    python -m arm_control.teaching --port COM10 replay --file traj.json --speed 0.5
    python -m arm_control.teaching --selftest
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
import threading
import time

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.gravity import ARM_JOINT_IDS, GravityCompensator, GravityError, load_mapping
    from arm_control.protocol import arm_params_map
    from arm_control.safety import JointLimit
    from arm_control.transport import ATTransport, find_at_port
else:
    from .gravity import ARM_JOINT_IDS, GravityCompensator, GravityError, load_mapping
    from .protocol import arm_params_map
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port

TRAJ_VERSION = 1

#: 示教**控制环**默认只覆盖臂关节 —— ID6 夹爪的增益由调用方单独管理，
#: 不能进控制环（示教环每帧会把 `ids` 的增益写回 (0, kd)，会抹掉手柄给夹爪的合爪增益）。
#: 需要把夹爪的状态一起**记录**进轨迹时，用 `record_ids=[1..5, 6]`。
DEFAULT_TEACH_IDS = list(ARM_JOINT_IDS)


class TeachError(RuntimeError):
    pass


def validate_motor_replay(traj, limiter, *, require_frame=False):
    """Validate every source sample before arming or dispatching a replay."""
    metadata = traj.get("task") or {}
    frame = traj.get("joint_frame", traj.get("frame"))
    if (traj.get("unit") != "rad" or frame not in (None, "motor")
            or (frame is None and (require_frame or traj.get("ik") or metadata.get("type") in {"moveL", "moveC"}))):
        raise TeachError("[TRAJ_FRAME] 回放要求电机坐标弧度，不能直接回放 URDF 或坐标未确认的轨迹")
    ids = traj.get("ids")
    if (not isinstance(ids, list) or not ids or any(type(m) is not int or m not in limiter for m in ids)
            or len(set(ids)) != len(ids)):
        raise TeachError("[TRAJ_JOINTS] 回放关节 ID 缺失、重复或未配置限位")
    samples = traj.get("samples")
    if not isinstance(samples, list) or not 2 <= len(samples) <= 100_000:
        raise TeachError("[TRAJ_SAMPLES] 轨迹必须有 2–100000 个采样点")
    previous = -1.0
    for index, sample in enumerate(samples):
        timestamp = sample.get("t") if isinstance(sample, dict) else None
        q = sample.get("q") if isinstance(sample, dict) else None
        if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                or timestamp < 0 or timestamp <= previous or timestamp > 600):
            raise TeachError(f"[TRAJ_TIME] 第 {index} 帧时间非有限、非递增或超过 600 秒")
        if not isinstance(q, list) or len(q) != len(ids):
            raise TeachError(f"[TRAJ_JOINTS] 第 {index} 帧关节列数不符")
        for mid, value in zip(ids, q):
            limits = limiter.limit_of(mid)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise TeachError(f"[TRAJ_SAMPLES] 第 {index} 帧 ID{mid} 不是有限角度")
            if not limits.pos_min <= value <= limits.pos_max:
                raise TeachError(f"[TRAJ_LIMIT] 第 {index} 帧 ID{mid} 超关节窗口")
        previous = timestamp
    return ids


def prepare_replay(arm, traj, *, rate=100.0, speed=1.0, smooth=False, loop=1, mapping=None):
    """Common preflight for CLI and web, with extra measured checks on real Arm."""
    from arm_control.arm import Arm

    physical = isinstance(arm, Arm)
    if (not math.isfinite(rate) or not 1 <= rate <= 200 or not math.isfinite(speed)
            or not .05 <= speed <= 2 or type(loop) is not int or not 1 <= loop <= 10):
        raise TeachError("[TRAJ_TIMING] 回放频率、速度或循环次数超范围")
    ids = validate_motor_replay(traj, arm.limiter, require_frame=physical)
    dense = resample_trajectory(traj, rate=rate, smooth=smooth)
    validate_motor_replay({**traj, "samples": [{"t": t, "q": q} for t, q in dense]}, arm.limiter,
                          require_frame=physical)
    if not physical:
        return ids, dense

    required = set(ARM_JOINT_IDS)
    if not required.issubset(ids) or any(arm.limiter.limit_of(m).relative_window for m in ids):
        raise TeachError("[TRAJ_JOINTS] 真机回放必须记录全部臂轴并使用绝对限位")
    try:
        sign, m0 = mapping["sign"], mapping["m0"]
        if any(sign[m] not in (-1, 1) or not math.isfinite(float(m0[m])) for m in required):
            raise ValueError("无效标定")
    except (TypeError, ValueError, KeyError) as exc:
        raise TeachError("[TRAJ_CALIBRATION] 缺少有效的电机到 URDF 标定") from exc

    measured = arm.fresh_positions(ids)
    if len(measured) != len(ids):
        raise TeachError("[TRAJ_FEEDBACK] 实测关节反馈缺失或过期")
    if any(abs(measured[m] - v) > .02 for m, v in zip(ids, dense[0][1])):
        raise TeachError("[TRAJ_START] 当前姿态与轨迹起点不一致；拒绝自动走到起点")
    if loop > 1 and any(abs(a-b) > .005 for a, b in zip(dense[0][1], dense[-1][1])):
        raise TeachError("[TRAJ_START] 非闭合轨迹不能循环回放")

    from arm_control.collision import ModelCollisionChecker, SelfCollisionChecker

    checker = SelfCollisionChecker()
    try:
        mesh_checker = ModelCollisionChecker()
    except Exception as exc:
        raise TeachError("[TRAJ_COLLISION] 无法加载完整碰撞模型，拒绝真机回放") from exc
    columns = {m: ids.index(m) for m in ARM_JOINT_IDS}
    gripper_column = ids.index(6) if 6 in ids else None
    held_gripper = arm.fresh_positions([6]).get(6) if gripper_column is None and 6 in arm.limiter else 0.
    if held_gripper is None:
        raise TeachError("[TRAJ_FEEDBACK] 缺少未参与轨迹的夹爪实测位置")

    def check(row):
        q = [sign[m] * (row[columns[m]] - m0[m]) for m in ARM_JOINT_IDS]
        result = checker.check([math.degrees(value) for value in q])
        if result["collision"]:
            raise TeachError(f"[TRAJ_COLLISION] 自碰撞粗筛拒绝：{result['min_pair_names']}")
        collisions = mesh_checker.contacts(q, held_gripper if gripper_column is None else row[gripper_column])
        if collisions:
            raise TeachError(f"[TRAJ_COLLISION] 模型几何接触拒绝：{collisions}")

    prior = [measured[m] for m in ids]
    check(prior)
    for index, (t, row) in enumerate(dense):
        if index:
            dt = (t - dense[index - 1][0]) / speed
            if any(abs(b-a) > (arm.limiter.limit_of(m).max_vel + .001) * dt
                   for m, a, b in zip(ids, prior, row)):
                raise TeachError(f"[TRAJ_TIMING] 第 {index} 帧超关节速度；请降低回放速度")
        # Gripper opening changes the tool geometry even when all five arm axes hold.
        count = max(1, math.ceil(max(abs(b-a) for a, b in zip(prior, row)) / .012))
        for i in range(1, count + 1):
            check([a + (b-a)*i/count for a, b in zip(prior, row)])
        prior = row
    return ids, dense


class TeachState:
    IDLE = "IDLE"
    READY = "READY"
    RECORDING = "RECORDING"
    PAUSED = "PAUSED"
    REPLAY = "REPLAY"


# --------------------------------------------------------------------------
# 自适应 Kd（洛伦兹衰减 + EMA，与 EDULITE_A3 一致）
# --------------------------------------------------------------------------
def adaptive_kd(velocity: float, prev_kd: float, kd_min: float = 0.02,
                kd_max: float = 0.10, v_ref: float = 0.5,
                alpha: float = 0.2) -> float:
    """
    kd_raw = kd_min + (kd_max - kd_min) / (1 + (|v| / v_ref)²)
    kd     = alpha · kd_raw + (1 - alpha) · prev_kd
    """
    v = abs(float(velocity))
    ratio = v / max(float(v_ref), 1e-6)
    kd_raw = kd_min + (kd_max - kd_min) / (1.0 + ratio * ratio)
    kd = alpha * kd_raw + (1.0 - alpha) * float(prev_kd)
    return max(0.0, min(5.0, kd))


# --------------------------------------------------------------------------
# 轨迹插值
# --------------------------------------------------------------------------
def _interp_linear(ts, ys, t):
    if t <= ts[0]:
        return ys[0]
    if t >= ts[-1]:
        return ys[-1]
    i = bisect.bisect_right(ts, t) - 1
    i = max(0, min(i, len(ts) - 2))
    t0, t1 = ts[i], ts[i + 1]
    if t1 <= t0:
        return ys[i + 1]
    r = (t - t0) / (t1 - t0)
    return ys[i] + r * (ys[i + 1] - ys[i])


def _interp_catmull(ts, ys, t):
    """Catmull-Rom（有限差分切向），比线性更平滑，但极端拐点可能轻微过冲"""
    if t <= ts[0]:
        return ys[0]
    if t >= ts[-1]:
        return ys[-1]
    i = bisect.bisect_right(ts, t) - 1
    i = max(0, min(i, len(ts) - 2))
    t0, t1 = ts[i], ts[i + 1]
    dt = t1 - t0
    if dt <= 0:
        return ys[i + 1]
    r = (t - t0) / dt
    y0, y1 = ys[i], ys[i + 1]
    m0 = (ys[i + 1] - ys[i - 1]) / (ts[i + 1] - ts[i - 1]) if i > 0 else (y1 - y0) / dt
    m1 = ((ys[i + 2] - ys[i]) / (ts[i + 2] - ts[i])
          if i + 2 < len(ys) else (y1 - y0) / dt)
    h00 = 2 * r ** 3 - 3 * r ** 2 + 1
    h10 = r ** 3 - 2 * r ** 2 + r
    h01 = -2 * r ** 3 + 3 * r ** 2
    h11 = r ** 3 - r ** 2
    return h00 * y0 + h10 * dt * m0 + h01 * y1 + h11 * dt * m1


def resample_trajectory(traj: dict, rate: float = 100.0, smooth: bool = False) -> list:
    """
    把示教轨迹按固定频率重采样，返回 [(t, q[...]), ...]（时间轴为轨迹原始时间）

    Args:
        traj:   轨迹 dict（需含 "samples"，每条含 "t" 与 "q"）
        rate:   重采样频率 Hz
        smooth: True 用 Catmull-Rom，False 用线性（更保守，无过冲）
    """
    samples = traj.get("samples") or []
    if len(samples) < 2:
        raise TeachError("轨迹样本不足（至少 2 个点）")
    ts = [float(s["t"]) for s in samples]
    nq = len(samples[0]["q"])
    cols = [[float(s["q"][j]) for s in samples] for j in range(nq)]
    interp = _interp_catmull if smooth else _interp_linear

    t0, t1 = ts[0], ts[-1]
    if t1 <= t0:
        raise TeachError("轨迹时间轴无效（首尾时间相同）")
    n = max(2, int(round((t1 - t0) * float(rate))) + 1)
    out = []
    for k in range(n):
        t = t0 + (t1 - t0) * k / (n - 1)
        q = [interp(ts, cols[j], t) for j in range(nq)]
        out.append((t - t0, q))
    return out


def _max_derivatives(samples: list) -> list:
    """由**等间隔**样本有限差分估计各关节的 |v|max / |a|max / |j|max（rad/s、rad/s²、rad/s³）。"""
    n = len(samples)
    if n < 2:
        return [0.0, 0.0, 0.0]
    ts = [float(s["t"]) for s in samples]
    dt = (ts[-1] - ts[0]) / (n - 1)
    if dt <= 0:
        return [0.0, 0.0, 0.0]
    nq = len(samples[0]["q"])
    cols = [[float(s["q"][j]) for s in samples] for j in range(nq)]
    vmax = amax = jmax = 0.0
    for col in cols:
        for i in range(n - 1):
            vmax = max(vmax, abs(col[i + 1] - col[i]) / dt)
        for i in range(n - 2):
            amax = max(amax, abs(col[i + 2] - 2 * col[i + 1] + col[i]) / (dt * dt))
        for i in range(n - 3):
            jmax = max(jmax, abs(col[i + 3] - 3 * col[i + 2] + 3 * col[i + 1] - col[i])
                       / (dt ** 3))
    return [vmax, amax, jmax]


def _build_samples(ts, cols, t0, span, factor, rate, interp) -> list:
    """
    在样条路径上按固定 `rate` 采样为稠密样本。`factor`（≥1）把时间轴整体拉长：
    输出第 k 帧 t=span·k/(n−1)，对应样条源时间 t0 + t/factor —— 因
    `span = (t1−t0)·factor`，路径**几何形状不变**（只是被放慢 factor 倍），
    故过点性质保持，仅 v/a/j 按 1/factor、1/factor²、1/factor³ 下降。
    """
    nq = len(cols)
    n = max(2, int(round(span * float(rate))) + 1)
    out = []
    for k in range(n):
        t = span * k / (n - 1)
        ts_src = t0 + t / float(factor)
        out.append({
            "t": round(t, 5),
            "q": [round(interp(ts, cols[j], ts_src), 6) for j in range(nq)],
        })
    return out


def plan_trajectory(waypoints, ids=None, rate: float = 100.0,
                    cruise_speed: float = 0.5, smooth: bool = True,
                    notes: str = "", markers: list = None,
                    accel_limit: float = None, jerk_limit: float = None,
                    collision_checker=None, collision_strict: bool = False) -> dict:
    """
    **关节空间途经点轨迹规划**：给定若干途经点（关节角 rad），自动生成一条带时间轴
    的平滑轨迹 —— 与拖动示教**同一 JSON schema**，因此可直接 `save()` / 网页回放。

    与「示教」的区别：示教是**人手拖出来的连续采样**（时间轴来自墙钟）；本函数是
    「用户只标了几个点 → 自动补齐中间路径与时间轴」，即所谓**自动规划路线**。

    规划策略：
      1. **段时长**：每段用时 = `max|Δq| / cruise_speed`（cruise = 巡航角速度 rad/s），
         即保证任一关节的**峰值速度 ≈ cruise_speed**；下限 0.1 s 防止墙钟过短。
      2. **时间轴**：各段时长累加 → 途经点时间戳 `t_k`。
      3. **路径平滑**：`smooth=True` 用 Catmull-Rom（C1 连续、**过全部途经点**，
         拐点可能轻微过冲）；`False` 用线性（无过冲，但角点不圆滑）。
         —— 无论哪种，下发时仍由 `SafetyLimiter` 增量钳制兜底，不会猛冲。
      4. **重采样**：在固定 `rate` 上重采样为稠密样本（回放按固定频率逐帧下发）。
      5. **加速度/加加速度受限**（可选）：若给了 `accel_limit`/`jerk_limit`，则在
         **保持几何路径不变**的前提下整体放慢时间轴（`factor` 倍）使有限差分估计出的
         各关节 |a|max、|j|max 落回上限内（充分条件，非时间最优）。放慢后过点性质、
         `rate` 口径均不变，仅运动变慢；实际达到的 v/a/j 峰值写入 `dynamics` 便于审计。

    Args:
        waypoints: 途经点列表，每项为 `[q0, q1, ...]`（rad）或含 "q" 的 dict
        ids:       关节 ID 列表（写入轨迹 `ids`；默认臂关节 1–5）
        rate:      重采样频率 Hz
        cruise_speed: 巡航速度 rad/s（越大越快）
        smooth:    是否用 Catmull-Rom 平滑
        notes:     备注（写入轨迹 notes）
        markers:   额外标记（会与自动生成的「途经点」标记合并）
        accel_limit: 关节加速度上限 rad/s²（None=不限；给出则整体放慢以满足）
        jerk_limit:  关节加加速度上限 rad/s³（None=不限）

    Returns:
        轨迹 dict（version/created/rate/ids/unit/notes/markers/samples[/dynamics]）
    """
    pts, labels = [], []
    for w in (waypoints or []):
        if isinstance(w, dict):
            q = w.get("q") or []
            labels.append(str(w.get("label", "") or ""))
        else:
            q = w
            labels.append("")
        q = [float(x) for x in q]
        if q:
            pts.append(q)
    if len(pts) < 2:
        raise TeachError("轨迹规划至少需要 2 个途经点（当前 {}）".format(len(pts)))
    nq = len(pts[0])
    for i, p in enumerate(pts):
        if len(p) != nq:
            raise TeachError("途经点 {} 维数与首点不一致（{} != {}）".format(i, len(p), nq))

    _rate = max(1.0, float(rate))
    _v = max(1e-3, float(cruise_speed))
    ts = [0.0]
    for i in range(1, len(pts)):
        dmax = max(abs(pts[i][j] - pts[i - 1][j]) for j in range(nq))
        ts.append(ts[-1] + max(0.1, dmax / _v))

    cols = [[p[j] for p in pts] for j in range(nq)]
    interp = _interp_catmull if smooth else _interp_linear
    t0, t1 = ts[0], ts[-1]

    # 速度/加速度/加加速度受限：先按 cruise_speed 采样（峰值速度 ≈ cruise）测出 a/j 峰值，
    # 若超过 accel_limit / jerk_limit，则把时间轴**整体放慢** factor 倍（路径几何不变、
    # 过点保持）：v→v/factor、a→a/factor²、j→j/factor³（充分条件，非时间最优）。
    factor = 1.0
    if (accel_limit and float(accel_limit) > 0) or (jerk_limit and float(jerk_limit) > 0):
        base = _build_samples(ts, cols, t0, t1 - t0, 1.0, _rate, interp)
        _vmax, _amax, _jmax = _max_derivatives(base)
        if accel_limit and float(accel_limit) > 0:
            factor = max(factor, math.sqrt(_amax / float(accel_limit)))
        if jerk_limit and float(jerk_limit) > 0:
            factor = max(factor, (_jmax / float(jerk_limit)) ** (1.0 / 3.0))
        factor = max(1.0, factor)

    samples = _build_samples(ts, cols, t0, (t1 - t0) * factor, factor, _rate, interp)

    dynamics = None
    if factor > 1.0 or accel_limit or jerk_limit:
        v2, a2, j2 = _max_derivatives(samples)
        dynamics = {
            "accel_limit": float(accel_limit) if accel_limit else None,
            "jerk_limit": float(jerk_limit) if jerk_limit else None,
            "time_scale": round(factor, 4),
            "max_vel": round(v2, 4),
            "max_accel": round(a2, 4),
            "max_jerk": round(j2, 4),
        }

    def _scale_t(t):
        return round((t - t0) * (dynamics["time_scale"] if dynamics else 1.0), 5)

    mk = [{"t": _scale_t(ts[i]),
           "label": labels[i] or "途经点{}".format(i + 1)}
          for i in range(len(pts))]
    if markers:
        mk.extend(markers)

    out = {
        "version": TRAJ_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rate": _rate,
        "ids": list(ids) if ids else list(DEFAULT_TEACH_IDS),
        "unit": "rad",
        "frame": "motor",
        "notes": notes or "轨迹规划（{} 途经点）".format(len(pts)),
        "markers": mk,
        "samples": samples,
    }
    if dynamics:
        out["dynamics"] = dynamics
    if collision_checker is not None:
        res = collision_checker.validate_trajectory(out)
        out["collision"] = res
        if collision_strict and res.get("collision"):
            raise TeachError("规划轨迹存在自碰撞风险（clearance {} < margin，最差位形 {}）".format(
                res.get("min_clearance"), res.get("worst_index")))
    return out


# --------------------------------------------------------------------------
# 拖动示教
# --------------------------------------------------------------------------
class DragTeacher:
    """
    拖动示教控制器。

    ⚠️ 进入示教前请确认：机械臂已被支撑好、周围无人、已标定零位、
       并已挂载重力补偿（否则 kp=0 的关节会自由下坠）。
    """

    def __init__(
        self,
        arm,
        gravity: GravityCompensator = None,
        ids=None,
        record_ids=None,
        rate: float = 50.0,
        kd_min: float = 0.02,
        kd_max: float = 0.10,
        kd_v_ref: float = 0.5,
        kd_alpha: float = 0.2,
        out_dir: str = None,
        verbose: bool = True,
        on_tick=None,
    ):
        self.arm = arm
        self.gravity = gravity
        #: **示教控制环**的关节：每帧把增益写回 (kp=0, 自适应 kd)，也就是"被放开可手拖"的关节
        self.ids = list(ids) if ids else list(DEFAULT_TEACH_IDS)
        #: **记录集合**：写进轨迹的关节。与 `ids` 刻意分开 —— 夹爪 ID6 必须被**记录**
        #: （否则轨迹里没有它的状态，回放也无法复现开合），但**不能**进控制环：示教环
        #: 每帧都会把 `ids` 的增益写回 (0, kd)，塞进去就会把手柄 L2/R2 给夹爪的合爪
        #: 增益立刻抹掉（真机反馈「点示教后夹爪锁死」的修复配套）。
        self.record_ids = list(record_ids) if record_ids else list(self.ids)
        self.rate = float(rate)
        self.kd_min = float(kd_min)
        self.kd_max = float(kd_max)
        self.kd_v_ref = float(kd_v_ref)
        self.kd_alpha = float(kd_alpha)
        self.verbose = verbose
        self.out_dir = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "teach_routines")

        self.state = TeachState.IDLE
        self.samples = []
        self.markers = []
        self._kd = {mid: kd_max for mid in self.ids}
        self._thread = None
        self._running = False
        self._t0 = 0.0
        self._last_sample_t = -1e9
        self._lock = threading.Lock()
        self._warnings = []
        #: 每帧回调（可选）：`on_tick(teacher)`，供上层落盘逐帧黑匣子。
        #: 由采样线程调用，**必须自己保证快、不抛、不阻塞**（异常在此吞掉）。
        self._on_tick = on_tick

    # ---- 查询 ----
    @property
    def is_active(self) -> bool:
        return self.state in (TeachState.READY, TeachState.RECORDING, TeachState.PAUSED)

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def warnings(self) -> list:
        return list(self._warnings)

    # ---- 进入 / 退出示教 ----
    def start(self):
        """进入可拖动状态（kp=0 + 自适应 kd + 重力前馈）"""
        if self.is_active:
            raise TeachError("示教已在进行中（{}）".format(self.state))
        if not getattr(self.arm, "is_enabled", False):
            raise TeachError("机械臂未使能，请先 arm.enable()")

        self._warnings = []
        if self.gravity is None or not self.gravity.available:
            msg = ("未挂载可用的重力补偿：kp=0 的关节会因重力下坠！"
                   "请先 GravityCompensator.attach(arm)")
            self._warnings.append(msg)
            if self.verbose:
                print("[示教][警告] " + msg)

        # 首帧保护：目标 = 当前实测位置（退出示教时恢复 kp 才不会猛冲）
        fb = self.arm.get_feedback()
        for mid in self.ids:
            f = fb.get(mid)
            if f and f.get("position_rad") is not None:
                self.arm.set_target(mid, f["position_rad"])
                self._kd[mid] = self.kd_max
            else:
                raise TeachError("ID{} 无反馈，拒绝进入示教".format(mid))

        # 挂载重力前馈（若已挂载则复用）
        if self.gravity is not None and self.gravity.available:
            self.gravity.reset_smoothing()
            self.arm.set_torque_provider(self.gravity.make_provider(self.arm))

        self.state = TeachState.READY
        self._start_thread()
        if self.verbose:
            print("[示教] 已进入可拖动状态（kp=0, kd 自适应, 关节 {}）".format(self.ids))
        return True

    def begin_record(self, notes: str = ""):
        """开始记录轨迹"""
        if self.state not in (TeachState.READY, TeachState.PAUSED):
            raise TeachError("当前状态 {} 不能开始记录".format(self.state))
        if self.state == TeachState.READY:
            with self._lock:
                self.samples = []
                self.markers = []
            self._t0 = time.time()
            self._last_sample_t = -1e9
        self.notes = notes
        self.state = TeachState.RECORDING
        if self.verbose:
            print("[示教] 开始记录 @ {} Hz".format(self.rate))
        return True

    def pause_record(self):
        if self.state != TeachState.RECORDING:
            return False
        self.state = TeachState.PAUSED
        if self.verbose:
            print("[示教] 记录已暂停（仍可拖动，不记录）")
        return True

    def resume_record(self):
        if self.state != TeachState.PAUSED:
            return False
        self.state = TeachState.RECORDING
        if self.verbose:
            print("[示教] 记录已恢复")
        return True

    def mark(self, label: str = ""):
        """在当前位置打一个标记点"""
        t = time.time() - self._t0
        with self._lock:
            self.markers.append({"t": t, "label": label})
        if self.verbose:
            print("[示教] 标记 @ {:.2f}s {}".format(t, label))
        return t

    def stop_record(self) -> dict:
        """结束记录，返回轨迹 dict"""
        if self.state not in (TeachState.RECORDING, TeachState.PAUSED):
            raise TeachError("当前状态 {} 没有在记录".format(self.state))
        self.state = TeachState.READY
        traj = self.trajectory()
        if self.verbose:
            print("[示教] 记录结束：{} 个采样点，{} 个标记".format(
                len(traj["samples"]), len(traj["markers"])))
        return traj

    def stop(self):
        """退出示教：先把目标对齐实测位置，再恢复 kp（避免猛冲）"""
        if not self.is_active:
            self.state = TeachState.IDLE
            return
        self._stop_thread()

        # 关键：恢复 kp 前把目标设为当前实测位置，否则 kp 会把差值放大成猛冲
        fb = self.arm.get_feedback()
        for mid in self.ids:
            f = fb.get(mid)
            if f and f.get("position_rad") is not None:
                self.arm.set_target(mid, f["position_rad"])
        time.sleep(0.05)
        self.arm.set_torque_provider(None)
        if self.gravity is not None:
            self.gravity.reset_smoothing()
        self.state = TeachState.IDLE
        if self.verbose:
            print("[示教] 已退出（目标已对齐实测位置，前馈已卸载）")

    # ---- 采样线程 ----
    def _start_thread(self):
        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, name="drag-teach", daemon=True)
        self._thread.start()

    def _stop_thread(self, timeout: float = 2.0):
        self._running = False
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _sample_loop(self):
        period = 1.0 / self.rate
        next_t = time.perf_counter()
        while self._running:
            try:
                self._tick()
            except Exception as exc:  # noqa: BLE001
                self._warnings.append("采样异常：{}".format(exc))
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def _notify_tick(self):
        """逐帧回调（黑匣子）。**吞掉所有异常**：记录失败绝不能拖垮示教控制环。"""
        if self._on_tick is None:
            return
        try:
            self._on_tick(self)
        except Exception:  # noqa: BLE001
            pass

    def _tick(self):
        fb = self.arm.get_feedback()

        # 1) 自适应 kd 更新（kp 恒为 0）
        for mid in self.ids:
            f = fb.get(mid)
            vel = (f or {}).get("velocity_rad_s") or 0.0
            self._kd[mid] = adaptive_kd(
                vel, self._kd[mid], self.kd_min, self.kd_max,
                self.kd_v_ref, self.kd_alpha)
            self.arm.set_gains(mid, 0.0, self._kd[mid])

        # 逐帧回调放在**所有分支都会经过**的地方：不只是 RECORDING ——
        # 「示教期间被别的模块抢走运动权限」这类事故恰好发生在 READY/PAUSED 窗口。
        try:
            # 2) 记录
            if self.state == TeachState.RECORDING:
                now = time.time() - self._t0
                if now - self._last_sample_t >= 1.0 / self.rate:
                    self._last_sample_t = now
                    q, v, tau = [], [], []
                    ok = True
                    for mid in self.record_ids:
                        f = fb.get(mid)
                        if not f or f.get("position_rad") is None:
                            ok = False  # 反馈缺失，本帧丢弃
                            break
                        pos = f["position_rad"]
                        if getattr(self.arm, "engine", None) == "mujoco":
                            # A compliant simulated joint stop can deflect by
                            # a fraction of a degree. Record an executable
                            # boundary target; raw measured feedback stays intact.
                            lim = self.arm.limiter.limit_of(mid)
                            bounded = min(lim.pos_max, max(lim.pos_min, pos))
                            if abs(pos - bounded) <= .005:
                                pos = bounded
                        q.append(pos)
                        v.append(f.get("velocity_rad_s") or 0.0)
                        tau.append(f.get("torque_nm") or 0.0)
                    if ok:
                        with self._lock:
                            self.samples.append(
                                {"t": round(now, 5), "q": q, "v": v, "tau": tau})
        finally:
            self._notify_tick()

    # ---- 轨迹 ----
    def trajectory(self) -> dict:
        with self._lock:
            samples = list(self.samples)
            markers = list(self.markers)
        return {
            "version": TRAJ_VERSION,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rate": self.rate,
            "ids": list(self.record_ids),
            "unit": "rad",
            "frame": "motor",
            "notes": getattr(self, "notes", ""),
            "markers": markers,
            "samples": samples,
        }

    def save(self, path: str = None) -> str:
        """保存轨迹 JSON，返回文件路径"""
        traj = self.trajectory()
        if not traj["samples"]:
            raise TeachError("没有采样点可保存")
        if path is None:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(
                self.out_dir, "teach_{}.json".format(time.strftime("%Y%m%d_%H%M%S")))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(traj, f, ensure_ascii=False, indent=1)
        if self.verbose:
            print("[示教] 已保存 {} 个点 → {}".format(len(traj["samples"]), path))
        return path

    @staticmethod
    def load(path: str) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            traj = json.load(f)
        if traj.get("version") != TRAJ_VERSION:
            raise TeachError("轨迹版本不支持：{}".format(traj.get("version")))
        if not traj.get("samples"):
            raise TeachError("轨迹文件没有采样点")
        return traj

    # ---- 回放 ----
    def replay(self, traj, speed: float = 1.0, kp: float = 30.0, kd: float = 1.0,
               rate: float = 100.0, smooth: bool = False, loop: int = 1,
               watchdog_timeout: float = 0.5, mapping=None):
        """
        回放轨迹。

        ⚠️ 回放会真实驱动机械臂。调用前请确认：机械臂已使能、已退出示教状态、
           工作空间内无人无障碍，且目标姿态与当前姿态不会冲突。

        实现：把轨迹按 `rate` 重采样 → 按 `speed` 缩放时间轴 → 逐帧
        `arm.set_target()`。**目标变化仍由 `SafetyLimiter` 的增量钳制限速**，
        所以即使轨迹有突变也不会猛冲。
        """
        if self.is_active:
            raise TeachError("请先 stop() 退出示教状态再回放")
        ids, dense = prepare_replay(self.arm, traj, rate=rate, speed=speed, smooth=smooth,
                                    loop=loop, mapping=mapping)
        if self.verbose:
            print("[回放] {} 个关节，{} 个重采样点，速度 ×{}，循环 {} 次".format(
                len(ids), len(dense), speed, loop))

        self.state = TeachState.REPLAY
        try:
            fresh = getattr(self.arm, "fresh_positions", None)
            measured = fresh(ids) if fresh else dict(zip(ids, dense[0][1]))
            if len(measured) != len(ids) or any(abs(measured[m] - q) > .02 for m, q in zip(ids, dense[0][1])):
                raise TeachError("[TRAJ_START] 预检后起始姿态或反馈发生变化")
            for mid in ids:
                self.arm.set_target(mid, measured[mid], kp=kp, kd=kd)
            time.sleep(0.3)

            for _ in range(max(1, loop)):
                t_prev = 0.0
                for t, q in dense:
                    dt = (t - t_prev) / float(speed)
                    t_prev = t
                    if dt > 0:
                        time.sleep(dt)
                    if not self._running and not self.arm.is_running:
                        raise TeachError("控制循环已停止，回放中止")
                    # 看门狗：控制循环心跳超时 → 中止
                    if self.arm.heartbeat_age() > watchdog_timeout or (fresh and len(fresh(ids)) != len(ids)):
                        self.arm.emergency_stop(verbose=False)
                        raise TeachError("[TRAJ_FEEDBACK] 控制循环心跳或实测反馈超时，回放中止")
                    for i, mid in enumerate(ids):
                        self.arm.set_target(mid, q[i])
            if self.verbose:
                print("[回放] 完成")
        finally:
            self.state = TeachState.IDLE


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def _fake_traj(n=20, nq=5):
    return {
        "version": TRAJ_VERSION,
        "created": "2026-01-01T00:00:00",
        "rate": 50.0,
        "ids": list(range(1, nq + 1)),
        "unit": "rad",
        "notes": "",
        "markers": [{"t": 0.1, "label": "起点"}],
        "samples": [
            {"t": i * 0.05, "q": [0.1 * i + 0.01 * j for j in range(nq)],
             "v": [0.0] * nq, "tau": [0.0] * nq}
            for i in range(n)
        ],
    }


def selftest() -> int:
    print("=" * 68)
    print("  teaching 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) 自适应 kd
    check("kd 静止≈kd_max", abs(adaptive_kd(0.0, 0.10) - 0.10) < 1e-9,
          adaptive_kd(0.0, 0.10))
    high_v = adaptive_kd(5.0, 0.10, kd_min=0.02, kd_max=0.10, v_ref=0.5, alpha=1.0)
    check("kd 高速→接近 kd_min", abs(high_v - 0.02) < 0.01, high_v)
    check("kd 单调递减", adaptive_kd(1.0, 0.1, alpha=1.0) < adaptive_kd(0.1, 0.1, alpha=1.0),
          (adaptive_kd(1.0, 0.1, alpha=1.0), adaptive_kd(0.1, 0.1, alpha=1.0)))
    check("kd ∈ [0,5]", 0.0 <= adaptive_kd(100.0, 0.1) <= 5.0, adaptive_kd(100.0, 0.1))

    # 2) 线性插值
    ts, ys = [0.0, 1.0, 2.0], [0.0, 10.0, 20.0]
    check("线性中点", abs(_interp_linear(ts, ys, 0.5) - 5.0) < 1e-9,
          _interp_linear(ts, ys, 0.5))
    check("线性左外推=端点", _interp_linear(ts, ys, -1.0) == 0.0)
    check("线性右外推=端点", _interp_linear(ts, ys, 5.0) == 20.0)
    check("线性过节点", abs(_interp_linear(ts, ys, 1.0) - 10.0) < 1e-9)

    # 3) Catmull-Rom 过节点 + 单调数据不过冲
    check("CR 过节点", abs(_interp_catmull(ts, ys, 1.0) - 10.0) < 1e-9,
          _interp_catmull(ts, ys, 1.0))
    cr_mid = _interp_catmull(ts, ys, 0.5)
    check("CR 中点接近线性(≤6.0)", abs(cr_mid - 5.0) < 1.0, cr_mid)

    # 4) 重采样
    traj = _fake_traj()
    dense = resample_trajectory(traj, rate=100.0)
    check("重采样点数 > 原样本", len(dense) > len(traj["samples"]), len(dense))
    check("重采样首点=原首点",
          abs(dense[0][1][0] - traj["samples"][0]["q"][0]) < 1e-9, dense[0])
    check("重采样末点=原末点",
          abs(dense[-1][1][0] - traj["samples"][-1]["q"][0]) < 1e-6, dense[-1])
    check("重采样时间从 0 开始", abs(dense[0][0]) < 1e-12, dense[0][0])
    check("重采样时间递增",
          all(dense[i + 1][0] > dense[i][0] for i in range(len(dense) - 1)))

    # 5) 单调数据插值不过冲（关键安全性质）
    vals = [d[1][0] for d in dense]
    lo, hi = min(vals), max(vals)
    check("插值无过冲", lo >= traj["samples"][0]["q"][0] - 1e-6
          and hi <= traj["samples"][-1]["q"][0] + 1e-6, (lo, hi))

    # 6) JSON 往返
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "_teach_selftest.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(traj, f)
    loaded = DragTeacher.load(tmp)
    check("JSON 往返样本数一致", len(loaded["samples"]) == len(traj["samples"]),
          len(loaded["samples"]))
    check("JSON 往返标记一致", loaded["markers"] == traj["markers"])
    try:
        os.remove(tmp)
    except OSError:
        pass

    # 7) 异常输入
    try:
        resample_trajectory({"samples": []})
        check("空轨迹应报错", False, "未报错")
    except TeachError:
        check("空轨迹应报错", True)
    try:
        DragTeacher.load(tmp)
        check("不存在文件应报错", False, "未报错")
    except (TeachError, OSError, FileNotFoundError):
        check("不存在文件应报错", True)

    # 8) 默认示教关节不含夹爪
    check("默认示教关节不含 ID6", 6 not in DEFAULT_TEACH_IDS, DEFAULT_TEACH_IDS)

    # 9) 轨迹规划的加速度/加加速度受限
    wp2 = [[0.0, 0.0], [1.0, 1.0]]
    t_free = plan_trajectory(wp2, rate=100.0, cruise_speed=1.0, smooth=False)
    v_free, _, _ = _max_derivatives(t_free["samples"])
    check("规划: 峰值速度≈巡航", abs(v_free - 1.0) < 0.05, v_free)
    check("规划: 无限制时不附 dynamics", "dynamics" not in t_free)

    # 往复路径（方向反转）→ 存在真实加速度，用低上限强制放慢
    wp3 = [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    t_lim = plan_trajectory(wp3, rate=100.0, cruise_speed=1.5, smooth=True,
                            accel_limit=0.5, jerk_limit=3.0)
    check("规划: 附 dynamics", "dynamics" in t_lim)
    check("规划: 时间轴被放慢", t_lim["dynamics"]["time_scale"] > 1.0,
          t_lim["dynamics"]["time_scale"])
    check("规划: 加速度≤限", t_lim["dynamics"]["max_accel"] <= 0.5 * 1.05,
          t_lim["dynamics"]["max_accel"])
    check("规划: 加加速度≤限", t_lim["dynamics"]["max_jerk"] <= 3.0 * 1.05,
          t_lim["dynamics"]["max_jerk"])
    check("规划: rate 口径不变", t_lim["rate"] == t_free["rate"], t_lim["rate"])
    check("规划: 受限后过起末点",
          abs(t_lim["samples"][0]["q"][0]) < 1e-6
          and abs(t_lim["samples"][-1]["q"][0]) < 1e-3,
          (t_lim["samples"][0]["q"][0], t_lim["samples"][-1]["q"][0]))
    check("规划: 受限后仍过中间途经点",
          any(abs(s["q"][0] - 1.0) < 1e-3 for s in t_lim["samples"]))

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_limits_from_current(arm, ids, args) -> list:
    """按当前实测位置 ± 窗口构造软限位（与 jog.py 同思路，防止示教跑飞）"""
    limits = []
    cur = arm.read_positions(ids)
    for mid in ids:
        pos = cur.get(mid)
        if pos is None:
            raise TeachError("ID{} 无响应，无法构造限位".format(mid))
        limits.append(JointLimit(
            mid=mid,
            name="teach",
            pos_min=pos - args.window,
            pos_max=pos + args.window,
            max_step=args.max_step,
            max_vel=args.speed,
            max_torque=args.torque,
            kp_max=args.kp_max,
            kd_max=args.kd_max,
        ))
    return limits


def build_parser():
    p = argparse.ArgumentParser(
        description="拖动示教（记录 / 回放）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.teaching --port COM10 record --gravity --seconds 30
  python -m arm_control.teaching --port COM10 record --gravity --interactive
  python -m arm_control.teaching --port COM10 replay --file teach_xxx.json --speed 0.5
  python -m arm_control.teaching --selftest
""",
    )
    p.add_argument("--port", default=None, help="串口名（如 COM10）")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率")
    p.add_argument("--ids", default="1-5", help="示教关节（默认 1-5，不含夹爪）")
    p.add_argument("--rate", type=float, default=50.0, help="示教采样率 Hz")
    p.add_argument("--window", type=float, default=0.4,
                   help="相对起始位置的活动窗口 ±rad（默认 0.4）")
    p.add_argument("--speed", type=float, default=0.6, help="限速 rad/s")
    p.add_argument("--max-step", type=float, default=0.005, help="单帧最大增量 rad")
    p.add_argument("--torque", type=float, default=3.0, help="前馈力矩上限 N·m")
    p.add_argument("--kp-max", type=float, default=60.0, help="kp 上限")
    p.add_argument("--kd-max", type=float, default=5.0, help="kd 上限")
    p.add_argument("--selftest", action="store_true", help="离线自检")

    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("record", help="拖动示教记录")
    r.add_argument("--gravity", action="store_true", help="挂载重力补偿（强烈建议）")
    r.add_argument("--mapping", default=None,
                   help="sign_identify --solve --out 的辨识结果 JSON（sign + 零位 m0 + 幅度 α）；"
                        "**真机强烈建议带上**，否则用占位映射")
    r.add_argument("--ratio", type=float, default=1.0,
                   help="前馈力矩总缩放（1.0=全补偿；首次真机可从 0.3 起逐步加）")
    r.add_argument("--seconds", type=float, default=30.0, help="记录时长秒（0=直到回车）")
    r.add_argument("--interactive", action="store_true",
                   help="交互模式：回车开始/暂停，m 打标记，q 结束")
    r.add_argument("--out", default=None, help="保存路径")

    y = sub.add_parser("replay", help="回放轨迹")
    y.add_argument("--file", required=True, help="轨迹 JSON 路径")
    y.add_argument("--mapping", default=os.path.join(os.path.dirname(__file__), "sign_mapping.json"),
                   help="经核对的电机方向和零位标定 JSON")
    y.add_argument("--play-speed", type=float, default=1.0, help="回放速度倍率")
    y.add_argument("--loop", type=int, default=1, help="循环次数")
    y.add_argument("--smooth", action="store_true", help="用 Catmull-Rom 平滑插值")
    y.add_argument("--replay-kp", type=float, default=30.0, help="回放 kp")
    y.add_argument("--replay-kd", type=float, default=1.0, help="回放 kd")
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def _make_arm(port, baudrate, args):
    """建立 transport + Arm + 安全限位（示教场景）"""
    from arm_control.arm import Arm
    from arm_control.bus_quality_test import parse_ids

    ids = parse_ids(args.ids)
    tr = ATTransport(port=port, baudrate=baudrate, read_only=False)
    tr.open()

    # 先用只读方式读一遍位置，据此构造窗口限位
    probe = ATTransport(port=port, baudrate=baudrate, read_only=True)
    probe.open()
    cur = {}
    from arm_control.protocol import ParamIndex
    for mid in ids:
        _i, val = probe.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
        cur[mid] = val
    probe.close()

    limits = []
    for mid in ids:
        pos = cur.get(mid)
        if pos is None:
            tr.close()
            raise TeachError("ID{} 无响应".format(mid))
        limits.append(JointLimit(
            mid=mid, name="teach",
            pos_min=pos - args.window, pos_max=pos + args.window,
            max_step=args.max_step, max_vel=args.speed,
            max_torque=args.torque, kp_max=args.kp_max, kd_max=args.kd_max,
        ))
    arm = Arm(tr, limits, arm_params_map(), loop_hz=100.0)
    return tr, arm, ids


def cmd_record(args) -> int:
    port = args.port
    if port is None:
        from arm_control.bus_quality_test import parse_ids
        found, _d = find_at_port(baudrate=args.baudrate, probe_id=parse_ids(args.ids)[0])
        if found is None:
            print("未找到可通信的串口。")
            return 2
        port = found
        print("已选中: {}".format(port))

    signs = zeros = scales = None
    if args.gravity and args.mapping:
        try:
            mp = load_mapping(args.mapping, require_solvable=True)
        except GravityError as exc:
            print("✗ 重力映射不可用，已中止（去掉 --gravity 可纯 PD 记录）：{}".format(exc))
            return 2
        signs, zeros, scales = mp["sign"], mp["m0"], mp["scale"]
        print("  [重力补偿] 映射来源 {}（关键关节 ID[2,3,5] 全部可信）".format(args.mapping))

    tr, arm, ids = _make_arm(port, args.baudrate, args)
    gravity = GravityCompensator(joint_signs=signs, zero_offset=zeros,
                                 tau_scale=scales, ratio=args.ratio)
    if args.gravity:
        print(gravity.info())
        if not gravity.available:
            print("[警告] 重力补偿不可用，kp=0 时机械臂会因重力下坠！")
    try:
        print("\n" + "!" * 68)
        print("  即将使能机械臂并进入可拖动状态（kp=0）。")
        print("  请确认：机械臂已被支撑好、周围无人、零位已标定。")
        print("!" * 68)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0

        arm.enable(kp=30.0, kd=1.0)
        if args.gravity and gravity.available:
            gravity.attach(arm)

        teacher = DragTeacher(arm, gravity=gravity if args.gravity else None,
                              ids=ids, rate=args.rate)
        teacher.start()
        for w in teacher.warnings():
            print("[警告] " + w)
        teacher.begin_record()

        if args.interactive:
            print("\n交互模式：回车=暂停/恢复，m=打标记，q=结束记录\n")
            while True:
                try:
                    line = input().strip().lower()
                except EOFError:
                    break
                if line == "q":
                    break
                if line == "m":
                    label = input("  标记说明(可空): ").strip()
                    teacher.mark(label)
                elif line == "":
                    if teacher.state == TeachState.RECORDING:
                        teacher.pause_record()
                    elif teacher.state == TeachState.PAUSED:
                        teacher.resume_record()
        else:
            secs = args.seconds
            print("[示教] 记录中 ... {} 秒后可 Ctrl+C 提前结束".format(secs))
            t_end = time.time() + secs if secs > 0 else None
            try:
                while t_end is None or time.time() < t_end:
                    time.sleep(0.2)
            except KeyboardInterrupt:
                print("\n[示教] 提前结束")

        teacher.stop_record()
        path = teacher.save(args.out)
        print("\n完成。回放命令：")
        print("  python -m arm_control.teaching --port {} replay --file \"{}\"".format(
            port, path))
        return 0
    except KeyboardInterrupt:
        print("\n中断")
        return 1
    finally:
        try:
            if 'teacher' in locals():
                teacher.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            arm.disable()
        except Exception:  # noqa: BLE001
            pass
        tr.close()
        print("[退出] 已失能并关闭串口（机械臂会因重力下坠，请托住）")


def cmd_replay(args) -> int:
    port = args.port
    if port is None:
        print("回放必须指定 --port（不自动扫描，避免误连）")
        return 2
    from arm_control.protocol import ARM_MAX_TORQUE, ARM_MOTOR_LIMITS
    from arm_control.safety import SafetyLimiter

    try:
        traj = DragTeacher.load(args.file)
        mapping = load_mapping(args.mapping)
        ids = traj.get("ids") or []
        if not isinstance(ids, list) or any(type(mid) is not int or mid not in ARM_MOTOR_LIMITS for mid in ids):
            raise TeachError("[TRAJ_JOINTS] 轨迹含未配置机械行程的关节")
        if not set(ARM_JOINT_IDS).issubset(ids):
            raise TeachError("[TRAJ_JOINTS] 真机回放需要全部臂轴")
        limits = [JointLimit(mid=mid, name="replay", pos_min=ARM_MOTOR_LIMITS[mid][0],
                             pos_max=ARM_MOTOR_LIMITS[mid][1], relative_window=False, multi_turn=mid != 6,
                             max_step=min(args.max_step, .02), max_vel=min(args.speed, .5),
                             max_torque=min(args.torque, ARM_MAX_TORQUE[mid]),
                             kp_max=min(args.kp_max, 60.), kd_max=min(args.kd_max, 5.)) for mid in ids]
        validate_motor_replay(traj, SafetyLimiter(limits), require_frame=True)
    except (OSError, ValueError, TeachError, GravityError) as exc:
        print(f"回放被拒绝：{exc}")
        return 2
    print("[回放] 载入 {}：{} 个点，关节 {}".format(
        args.file, len(traj["samples"]), traj.get("ids")))

    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    tr.open()
    from arm_control.arm import Arm, ArmError
    arm = Arm(tr, limits, arm_params_map(), loop_hz=100.0)
    try:
        print("\n" + "!" * 68)
        print("  即将使能并回放轨迹。确认工作空间内无人无障碍。")
        print("!" * 68)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0
        arm.enable(kp=args.replay_kp, kd=args.replay_kd)
        teacher = DragTeacher(arm, gravity=None, ids=ids, rate=args.rate)
        teacher.replay(traj, speed=args.play_speed, kp=args.replay_kp,
                       kd=args.replay_kd, smooth=args.smooth, loop=args.loop, mapping=mapping)
        return 0
    except (TeachError, ArmError) as exc:
        print(f"回放被拒绝：{exc}")
        return 2
    except KeyboardInterrupt:
        print("\n中断")
        return 1
    finally:
        try:
            arm.disable()
        except Exception:  # noqa: BLE001
            pass
        tr.close()
        print("[退出] 已失能并关闭串口")


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "replay":
        return cmd_replay(args)
    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
