# -*- coding: utf-8 -*-
"""
安全限制器 —— 所有运动指令的必经关卡（**第一优先级**）

设计原则
--------
1. **默认拒绝**：未显式配置限值的关节，一律拒绝下发指令（不会"忘了配就默认放行"）
2. **多重钳制**：软限位 → 增量钳制 → 速度 → 前馈力矩 → kp/kd 上限
3. **单一入口**：上层（点动 / 手柄 / 语音 / 示教）都必须经过 `clamp_command()`
4. **可审计**：每次钳制都留记录，便于事后复盘"到底是哪一层把指令压下来的"

⚠️ 本模块只做**数值钳制**，不负责通信、时序、使能流程 —— 那些在 `arm.py`。

为什么需要"增量钳制"
--------------------
即使目标位置在软限位内，从当前位置**瞬间跳到大目标**也会让电机猛冲。
`max_step` 限制单帧目标的最大变化量，把"阶跃"变成"斜坡"，
是防止上位机 bug（例如算错坐标系）造成高速甩臂的最后一道闸。
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import ARM_SOFT_LIMITS, ModeState, max_torque_of
else:
    from .protocol import ARM_SOFT_LIMITS, ModeState, max_torque_of


class SafetyViolation(Exception):
    """触发**不可钳制**的安全问题 —— 需立即停机，而不是把指令压低继续跑"""


@dataclass
class JointLimit:
    """单个关节的安全限值（调试期保守初值，见文档 §7.2）"""

    mid: int
    name: str = ""

    #: 位置软限位（rad，绝对机械角）
    pos_min: float = -3.14
    pos_max: float = 3.14

    #: 单帧目标位置最大增量（rad/帧）—— 把阶跃变斜坡，防猛冲
    max_step: float = 0.02

    #: 速度上限（rad/s）
    max_vel: float = 0.5

    #: 前馈力矩上限（N·m）
    max_torque: float = 1.0

    #: 增益上限
    kp_max: float = 50.0
    kd_max: float = 5.0

    #: 温度报警上限（℃）
    temp_max: float = 80.0

    #: 位置越界判定余量（rad）：实测位置超出软限位 ± 该值 → 报警
    pos_margin: float = 0.05

    #: `pos_min`/`pos_max` 是否为「相对起始位置」的窗口。
    #:   True  —— `jog.py` / `teleop.py` 按「实测位置 ± range」生成。
    #:            ⚠️ 起始位置来自 `MECH_POS`（**0~2π 单圈报告**），而
    #:            `Arm.enable()` 的零力矩探测取回的是**连续位置**，两者在
    #:            2π 边界处差一整圈。窗口必须随之**平移**，否则目标会被钳到
    #:            错误的一圈上（本机 ID5 报告 6.159 / 连续 −0.124 → 差 6.28 rad），
    #:            机械臂会朝错误方向持续蠕动。
    #:   False —— 绝对限位（`ARM_SOFT_LIMITS`，或换算后的电机读数区间），
    #:            不随起始位置移动。
    relative_window: bool = True

    #: 该关节的读数是否会**跨圈累积**（连续多圈量）。
    #:   True  —— 臂关节（ID1~ID5）：`position_rad` 是连续量，同一物理位置换个
    #:            圈数就是另一个数（差 2π 整数倍），起始越界时可按 2π 平移窗口。
    #:   False —— **单圈行程**关节（夹爪 ID6：0~1.71 rad）：读数被机械行程夹在一圈
    #:            之内，根本不存在「换了个圈数」这回事。硬按 2π 平移会得到
    #:            [6.28, 7.98] 这种荒谬窗口，平移放不下时又退化成「以实测为中心」
    #:            的窗口 → `gripper("open"/"close")` 的目标（取 pos_min/pos_max）
    #:            全错，夹爪要么张不到最大、要么顶死在机械限位上不动。
    multi_turn: bool = True


def default_limits(ids=None, **overrides) -> list:
    """
    用**权威表**构造各关节的 `JointLimit`（调试期保守初值，见文档 §7.2）。

    - 位置软限位 ← `protocol.ARM_SOFT_LIMITS`（URDF ∩ config.yaml 交集，内缩 0.1 rad）
    - 前馈力矩上限 ← `protocol.ARM_MAX_TORQUE`（实测重力需求 × 余量，≤ 电机额定）
    - 增量 / 限速 / 增益 / 温度 / 越界余量 ← `JointLimit` 的保守默认值

    Args:
        ids: 关节 ID 序列，默认取软限位表中的全部关节（ID1~ID5，**不含夹爪 ID6**）
        overrides: 覆盖 `JointLimit` 的任意字段（如 `max_vel=0.2`、`kp_max=100`）；
            但 `pos_min`/`pos_max` **始终以表为准**，不允许从外部覆盖

    Raises:
        SafetyViolation: 请求的 ID 不在软限位表内（默认拒绝，而非放行）

    ⚠️ 前提：关节**方向约定与 URDF 一致**、且**零点已标定**。这两条未核对前，
       请继续使用「实测位置 ± 窗口」的相对限位（见 `jog.py` / `pose_check.py`）。
    """
    if ids is None:
        ids = sorted(ARM_SOFT_LIMITS)
    out = []
    for mid in ids:
        span = ARM_SOFT_LIMITS.get(int(mid))
        if span is None:
            raise SafetyViolation(
                "关节 ID{} 不在软限位表 ARM_SOFT_LIMITS 内，拒绝构造默认限值".format(mid)
            )
        kw = dict(overrides)
        kw["pos_min"], kw["pos_max"] = span
        kw.setdefault("max_torque", max_torque_of(mid))
        # 绝对限位：不随起始位置平移（起始位置因 2π 解缠被改写时也不动）
        kw.setdefault("relative_window", False)
        out.append(JointLimit(int(mid), "ID{}".format(int(mid)), **kw))
    return out


@dataclass
class ClampRecord:
    """一次钳制记录"""

    t: float
    mid: int
    field: str
    requested: float
    applied: float


class SafetyLimiter:
    """
    安全限制器。

    用法::

        limiter = SafetyLimiter([JointLimit(1, "底座", -0.05, 3.30), ...])
        cmd = limiter.clamp_command(1, pos=1.0, kp=20, kd=1.0)   # 钳制
        arm.send_mit(cmd)                                        # 下发
        limiter.commit(1, cmd["pos"])                            # 记基准
    """

    def __init__(self, limits, enable_step_clamp: bool = True, log_size: int = 500):
        limits = list(limits)
        self.limits = {lim.mid: lim for lim in limits}
        if len(self.limits) != len(limits):
            raise SafetyViolation("[LIMIT_CONFIG] 关节限位 ID 重复")
        for mid in self.limits:
            self.limit_of(mid)
        self.enable_step_clamp = enable_step_clamp
        self._last_cmd = {}
        self.records = []
        self._log_size = log_size

    # ------------------------------------------------------------------
    # 限值查询
    # ------------------------------------------------------------------
    def __contains__(self, mid) -> bool:
        return mid in self.limits

    def __len__(self) -> int:
        return len(self.limits)

    @property
    def ids(self):
        return sorted(self.limits)

    def limit_of(self, mid: int) -> JointLimit:
        if mid not in self.limits:
            raise SafetyViolation("关节 ID{} 未配置安全限值，拒绝下发指令".format(mid))
        lim = self.limits[mid]
        if (not math.isfinite(lim.pos_min) or not math.isfinite(lim.pos_max) or lim.pos_min >= lim.pos_max
                or not all(math.isfinite(value) and value >= 0 for value in
                           (lim.max_step, lim.max_vel, lim.max_torque, lim.kp_max, lim.kd_max,
                            lim.temp_max, lim.pos_margin))):
            raise SafetyViolation(f"[LIMIT_CONFIG] ID{mid} 关节限位配置非法")
        return lim

    # ------------------------------------------------------------------
    # 指令钳制
    # ------------------------------------------------------------------
    def clamp_command(self, mid, pos, vel=0.0, torque=0.0, kp=0.0, kd=0.0,
                      dt=None) -> dict:
        """
        把一条期望指令钳制到安全范围内。

        Args:
            dt: 本帧与上一帧的时间间隔（秒）。给出后增量上限取
                ``min(max_step, max_vel × dt)``，保证目标变化率不超过速度上限；
                不给则只用 max_step。

        Returns:
            {"mid", "pos", "vel", "torque", "kp", "kd"} —— 可直接用于 MIT 帧
        """
        lim = self.limit_of(mid)
        out = {"mid": int(mid)}

        # 1) 位置软限位
        out["pos"] = self._clamp(mid, "pos", pos, lim.pos_min, lim.pos_max)

        # 2) 增量钳制（相对上一帧已下发的目标）
        prev = self._last_cmd.get(mid)
        if self.enable_step_clamp and prev is not None:
            step_limit = lim.max_step
            if dt is not None and dt > 0:
                step_limit = min(step_limit, lim.max_vel * dt)
            lo = max(lim.pos_min, prev - step_limit)
            hi = min(lim.pos_max, prev + step_limit)
            if lo > hi:
                raise SafetyViolation(f"[LIMIT_ALIGNMENT] ID{mid} 上一指令与当前窗口无安全交集")
            out["pos"] = self._clamp(mid, "step", out["pos"], lo, hi)

        # 3) 速度 / 前馈力矩 / 增益
        out["vel"] = self._clamp(mid, "vel", vel, -lim.max_vel, lim.max_vel)
        out["torque"] = self._clamp(mid, "torque", torque, -lim.max_torque, lim.max_torque)
        out["kp"] = self._clamp(mid, "kp", kp, 0.0, lim.kp_max)
        out["kd"] = self._clamp(mid, "kd", kd, 0.0, lim.kd_max)
        return out

    def _clamp(self, mid, field_name, value, lo, hi) -> float:
        if value is None:
            value = 0.0
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            raise SafetyViolation(
                "关节 ID{} 的 {} 为非法值 {}".format(mid, field_name, value)
            )
        clamped = min(max(value, lo), hi)
        if clamped != value:
            self._record(mid, field_name, value, clamped)
        return clamped

    def _record(self, mid, field_name, requested, applied):
        self.records.append(
            ClampRecord(time.time(), int(mid), field_name, requested, applied)
        )
        if len(self.records) > self._log_size:
            del self.records[: len(self.records) - self._log_size]

    def commit(self, mid, pos):
        """指令成功下发后调用，记录本帧目标作为下一帧增量钳制的基准"""
        value = float(pos)
        if not math.isfinite(value):
            raise SafetyViolation(f"[LIMIT_ALIGNMENT] ID{mid} 增量基准非有限")
        self._last_cmd[int(mid)] = value

    def last_command(self, mid):
        """最近一帧实际下发的目标位置（无记录返回 None）"""
        return self._last_cmd.get(int(mid))

    def commit_all(self, commands):
        """批量提交：commands 为 clamp_command() 返回值的可迭代对象"""
        for cmd in commands:
            self.commit(cmd["mid"], cmd["pos"])

    def reset(self, mid=None):
        """清除增量基准（失能 / 重新使能前必须调用，避免拿旧基准做钳制）"""
        if mid is None:
            self._last_cmd.clear()
        else:
            self._last_cmd.pop(int(mid), None)

    def rebase_relative(self, offsets: dict) -> dict:
        """
        把**相对窗口**随起始位置一起平移（用于 2π 解缠后的参考系对齐）。

        背景：`jog.py` / `teleop.py` 用「实测位置 ± range」生成窗口，而
        `read_positions()` 读的 `MECH_POS` 是 **0~2π 单圈报告**；`Arm.enable()`
        的零力矩探测会取回**连续位置**，两者在 2π 边界处差一整圈。
        窗口若不跟着平移，`clamp_command()` 会把目标钳到**错误的一圈**上
        （本机 ID5 实测报告 6.159 / 连续 −0.124 → 差 6.28 rad），
        机械臂会朝错误方向持续蠕动 —— 极危险。

        绝对窗口（`relative_window=False`）**不平移**：它本来就是固定的
        机械/URDF 约束，起始位置应当落在其中；不在则应报警而非移动窗口。

        Args:
            offsets: {mid: 连续位置 − 报告位置}

        Returns:
            {mid: ((旧pos_min, 旧pos_max), (新pos_min, 新pos_max))}，仅含被平移的关节
        """
        moved = {}
        for mid, off in offsets.items():
            lim = self.limits.get(int(mid))
            if lim is None or not lim.relative_window or not off:
                continue
            old = (lim.pos_min, lim.pos_max)
            lim.pos_min = float(lim.pos_min) + float(off)
            lim.pos_max = float(lim.pos_max) + float(off)
            moved[int(mid)] = (old, (lim.pos_min, lim.pos_max))
        return moved

    def rebase_absolute(self, base: dict, period: float = 2.0 * math.pi):
        """
        使能前把**绝对窗口**对齐到实测起始位置，返回被平移 / 无法对齐的关节。

        为什么必须做：`position_rad` 是**连续多圈**读数，而绝对限位表是按某一次
        实测记录下来的「圈内区间」；同一个物理位置换个圈数就是另一个数（差 2π 的
        整数倍）。所以「起始位置不在窗口内」**不代表机械越界**，但
        `clamp_command()` 会把首帧目标直接钳到窗口边界 —— 电机一使能就朝边界
        **自动运动**（实测：ID5 读数 −0.12，窗口 [5.1, 8.1] → 首帧被钳到 5.1，
        电机自转了 5.2 rad）。

        处理顺序（两种都**不放行越界运动**）：
          1. 用 ±k·2π 平移窗口把 base 圈进来（同一物理行程，只是换了个圈数）；
          2. 平移也放不进去 → 拒绝对齐；所有原窗口不变。

        ⚠️ `multi_turn=False` 的**单圈行程**关节（夹爪 ID6）**不走 2π 平移**：
           它的读数被机械行程夹在一圈之内，不存在「换圈数」。硬平移会得到
           [6.28, 7.98] 这种窗口，平移放不下时又会退化成「以实测为中心」的窗口
           —— 于是 `gripper("open"/"close")`（取 pos_min/pos_max）的目标全错。
           这类关节只报错，窗口保持绝对行程不动。

        Args:
            base:   {mid: 实测起始位置（rad，连续量）}
            period: 一圈对应的读数增量（默认 2π）

        Returns:
            (moved, failed)
              moved:  {mid: ((旧lo, 旧hi), (新lo, 新hi))}  已按 2π 平移的关节
            failed: {mid: (base, 旧lo, 旧hi)}            无法对齐的关节
        """
        moved, failed = {}, {}
        for mid, pos in dict(base).items():
            lim = self.limits.get(int(mid))
            if lim is None or lim.relative_window or pos is None:
                continue
            pos = float(pos)
            lo, hi = float(lim.pos_min), float(lim.pos_max)
            if math.isfinite(pos) and lo - 0.001 <= pos <= hi + 0.001:
                continue
            if not lim.multi_turn:
                # 单圈行程（夹爪）：窗口就是物理极限，平移无意义 → 不动窗口，只报警
                failed[int(mid)] = (pos, lo, hi)
                continue
            span = hi - lo
            hit = None
            for k in (1, -1, 2, -2):
                cand = (lo + k * period, hi + k * period)
                if cand[0] - 0.001 <= pos <= cand[1] + 0.001:
                    hit = cand
                    break
            if hit is not None:
                moved[int(mid)] = ((lo, hi), hit)
                continue
            failed[int(mid)] = (pos, lo, hi)
        if failed:
            return {}, failed
        for mid, (_, aligned) in moved.items():
            self.limits[mid].pos_min, self.limits[mid].pos_max = aligned
        return moved, failed

    # ------------------------------------------------------------------
    # 反馈检查
    # ------------------------------------------------------------------
    def check_feedback(self, mid, fb, expect_enabled: bool = False) -> list:
        """
        检查一帧电机反馈，返回问题描述列表（空列表 = 正常）。

        Args:
            fb: `protocol.parse_feedback()` 的返回值，None 表示通信超时
            expect_enabled: 期望电机处于使能态；为 True 时会检查 mode_state
        """
        lim = self.limit_of(mid)
        issues = []
        if fb is None:
            return ["无反馈（通信超时）"]

        fault = fb.get("fault_code", 0)
        if fault:
            desc = "、".join(fb.get("faults") or []) or "未定义"
            issues.append("故障位 0x{:02X}（{}）".format(fault, desc))

        temp = fb.get("temperature_c")
        if temp is not None and temp > lim.temp_max:
            issues.append("温度 {:.1f}℃ 超过上限 {:.0f}℃".format(temp, lim.temp_max))

        pos = fb.get("position_rad")
        if pos is not None and (
            pos < lim.pos_min - lim.pos_margin or pos > lim.pos_max + lim.pos_margin
        ):
            issues.append(
                "实测位置 {:+.3f} rad 超出软限位 [{:+.3f}, {:+.3f}]".format(
                    pos, lim.pos_min, lim.pos_max
                )
            )

        if expect_enabled:
            mode = fb.get("mode_state")
            if mode != ModeState.MOTOR:
                issues.append(
                    "模式状态异常：{}（期望 MOTOR={}）".format(mode, int(ModeState.MOTOR))
                )
        return issues

    # ------------------------------------------------------------------
    # 审计
    # ------------------------------------------------------------------
    def summary(self) -> str:
        """钳制统计摘要"""
        if not self.records:
            return "无钳制记录"
        counter = {}
        for r in self.records:
            key = (r.mid, r.field)
            counter[key] = counter.get(key, 0) + 1
        parts = [
            "ID{}·{}×{}".format(mid, fld, n) for (mid, fld), n in sorted(counter.items())
        ]
        return "共钳制 {} 次：{}".format(len(self.records), "，".join(parts))

    def clear_records(self):
        self.records.clear()
