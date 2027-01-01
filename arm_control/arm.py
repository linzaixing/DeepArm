# -*- coding: utf-8 -*-
"""
机械臂控制封装 —— 使能/失能、MIT 指令下发、后台控制循环

职责边界
--------
  * `transport.py` —— 一帧怎么收发（协议 / 串口 / 半双工锁）
  * `safety.py`    —— 一条指令该不该被压低（数值钳制）
  * `arm.py`（本文件）—— 多关节怎么协调、何时使能、循环怎么跑

安全要点（务必阅读）
--------------------
1. **首帧保护**：使能后的第一帧必须是「实测当前位置 + 零速度 + 零力矩」，
   且 `limiter` 的增量基准同步设为实测位置。否则目标与实测之差会被 kp 放大成猛冲。
   其中"实测位置"取**运控帧的连续位置**（`probe_positions()` 零力矩探测得到），
   而不是 `MECH_POS` 的 0~2π 单圈报告值 —— 两者在 2π 边界处会差一整圈。
2. **失能即下坠**：`disable()` / `emergency_stop()` 之后电机不再出力，
   机械臂会因重力下坠。调用方必须确保机械臂已支撑好或有人托住。
3. **半双工串行**：发送与接收由 transport 的锁保证串行；
   控制循环内**不并发**发起其它通信，避免响应被吞。
4. **MIT 模式反馈机制**：电机只在**收到运控帧后**才回一帧 Type 2 反馈。
   因此本模块的 `_step()` 天然是「发一帧控制 + 收一帧反馈」的配对往返，
   不需要额外发只读请求去轮询状态。
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import (
        CommType,
        ModeState,
        ParamIndex,
        encode_torque,
        parse_feedback,
        payload_disable,
        payload_enable,
        payload_motion_control,
    )
    from arm_control.safety import SafetyLimiter, SafetyViolation
else:
    from .protocol import (
        CommType,
        ModeState,
        ParamIndex,
        encode_torque,
        parse_feedback,
        payload_disable,
        payload_enable,
        payload_motion_control,
    )
    from .safety import SafetyLimiter, SafetyViolation


class ArmError(RuntimeError):
    pass


class Arm:
    """
    六轴臂控制对象。

    典型用法（**必须在机械臂已支撑好、周围无人时执行**）::

        arm = Arm(transport, limits, params_map, loop_hz=100.0)
        transport.open()
        arm.enable(kp=30.0, kd=1.0)      # 全关节使能，目标=实测位置
        time.sleep(1.0)
        arm.set_target(1, cur + 0.05)    # 缓慢改变目标（增量钳制自动限速）
        ...
        arm.disable()                     # ⚠️ 之后会因重力下坠
    """

    def __init__(self, transport, limits, params_map, loop_hz: float = 100.0,
                 cmd_timeout: float = 0.02, max_consecutive_errors: int = 20,
                 smooth: bool = True):
        """
        Args:
            transport: `ATTransport` 实例（**非只读模式**）
            limits:    `JointLimit` 列表
            params_map: {mid: MotorParams}，用于 MIT 量化
            loop_hz:   控制循环频率
            cmd_timeout: 单帧控制指令等待反馈的超时（秒）
            max_consecutive_errors: 连续通信失败达到该值即判定链路异常
            smooth:    帧内插值 + 速度前馈（见 `_step`）。前端以 20 Hz 下发**阶梯**
                       目标，关掉它则控制环会「限幅器提前追平 → 空转到下一帧」，
                       表现为明显点动顿挫；开启后目标摊到整帧、`vel` 作前馈反馈给
                       电机，运动连续。设为 False 即回到旧行为（排查/对比用）。
        """
        self.transport = transport
        self.limiter = SafetyLimiter(limits)
        self.params = dict(params_map)
        self.ids = self.limiter.ids
        self.loop_hz = float(loop_hz)
        self.cmd_timeout = float(cmd_timeout)
        self.max_consecutive_errors = int(max_consecutive_errors)

        missing = [m for m in self.ids if m not in self.params]
        if missing:
            raise ArmError("关节 {} 缺少 MIT 量程配置（params_map）".format(missing))

        self._lock = threading.Lock()
        self._startup_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._motion_send_lock = threading.RLock()
        self._hold_epoch = 0
        self._stops_in_progress = 0
        self._cancel_enable = threading.Event()
        self._stop_unconfirmed = False
        self._stop_requested = False
        self._targets = {}
        self._gains = {}

        self._thread = None
        self._running = False
        self._loop_count = 0
        self._last_heartbeat = 0.0

        self._feedback = {}
        self._feedback_time = {}
        self._issues = {}
        self._comm_fail = {}
        self._errors = []
        self._enabled = False

        #: 前馈力矩提供者：provider(mid, feedback) -> 力矩(N·m)
        #: 用于重力补偿 / 拖动示教。返回值仍会经过 limiter 的 max_torque 钳制。
        self._torque_provider = None

        #: 最近一次 enable() 的参考系对齐结果（见 get_reference_info()）
        self._ref_base = {}
        self._ref_probed = {}
        self._ref_fallback = {}
        self._ref_mismatch = {}

        #: 帧内插值 + 速度前馈（见 `_step`）
        self._smooth = bool(smooth)
        #: 前端目标更新间隔估计（秒，默认 20 Hz）。`set_target()` 按实际间隔 EMA 更新，
        #: `_step` 用它把每帧阶梯摊成连续速度。
        self._frame_dt = 0.05
        self._last_set_ts = 0.0

        #: 控制环时序统计（H3 排查用；环形缓冲，开销固定，不落盘）
        self._stat_dt = deque(maxlen=600)
        self._stat_busy = deque(maxlen=600)

    # ------------------------------------------------------------------
    # 只读查询
    # ------------------------------------------------------------------
    def read_positions(self, ids=None, timeout: float = 0.3) -> dict:
        """只读读取关节机械角（Type 17 读 MECH_POS），返回 {mid: rad 或 None}"""
        ids = list(ids) if ids else list(self.ids)
        out = {}
        for mid in ids:
            _idx, val = self.transport.read_param(mid, ParamIndex.MECH_POS, timeout=timeout)
            out[mid] = val
        return out

    def get_feedback(self, mid=None):
        """最近一帧控制往返带回的反馈（MIT 模式下才有值）"""
        with self._lock:
            if mid is None:
                return dict(self._feedback)
            return self._feedback.get(int(mid))

    def fresh_positions(self, ids, max_age=0.25):
        """Return only current healthy positions, never commanded targets."""
        return {mid: sample["position_rad"] for mid, (sample, _) in
                self.fresh_motion_feedback(ids, max_age).items()}

    def fresh_motion_feedback(self, ids, max_age=0.25):
        """Read motion feedback and its timestamp from the same control sample."""
        now = time.monotonic()
        with self._lock:
            return {mid: (self._feedback[mid], self._feedback_time[mid]) for mid in ids
                    if mid in self._feedback and not self._issues.get(mid)
                    and not self._comm_fail.get(mid)
                    and now - self._feedback_time.get(mid, -math.inf) <= max_age}

    def hold_measured_positions(self, ids):
        """Withdraw a position move and invalidate any old control-cycle snapshot."""
        with self._motion_send_lock, self._lock:
            now = time.monotonic()
            positions = {}
            for mid in ids:
                pos = (self._feedback.get(mid) or {}).get("position_rad", math.nan)
                limit = self.limiter.limit_of(mid)
                if (not self._running or self._cancel_enable.is_set() or self._issues.get(mid)
                        or self._comm_fail.get(mid) or now - self._feedback_time.get(mid, -math.inf) > .25
                        or not math.isfinite(pos) or not limit.pos_min <= pos <= limit.pos_max):
                    return False
                positions[mid] = pos
            self._targets.update(positions)
            for mid, pos in positions.items():
                self.limiter.commit(mid, pos)
            self._hold_epoch += 1
            return True

    def get_issues(self, mid=None):
        """最近一次反馈检查发现的问题"""
        with self._lock:
            if mid is None:
                return {k: list(v) for k, v in self._issues.items()}
            return list(self._issues.get(int(mid), []))

    def clear_issues(self):
        """
        清空「最近一次反馈检查的问题」缓存。

        用途：上层已**显式处理**掉某个越界告警（例如把绝对窗口单向扩到包含
        起始姿态）后，让看门狗不再读到那条已失效的记录 —— `_issues` 只在收到
        反馈帧时才被覆盖，跨帧读到旧串会把已解决的问题当成故障反复急停。
        """
        with self._lock:
            self._issues.clear()

    def get_command(self, mid):
        """
        限幅器**最近一帧实际下发**的目标位置（增量钳制后的斜坡值）。

        与 `get_target()` 的差别：`get_target()` 是最终目标，可能离得很远；
        这个值是电机"此刻被要求守住"的位置。慢速长行程回零时，用最终目标做
        「保持误差」判据会把正常爬坡误判成撑不住。
        """
        return self.limiter.last_command(mid)

    def get_errors(self, clear: bool = False) -> list:
        with self._lock:
            errs = list(self._errors)
            if clear:
                self._errors.clear()
        return errs

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def stop_state(self) -> str:
        if self._stop_unconfirmed:
            return "unconfirmed"
        if self._stop_requested and not self._enabled:
            return "requested"  # the write path does not verify drive feedback
        return "idle"

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def loop_count(self) -> int:
        return self._loop_count

    def heartbeat_age(self) -> float:
        """控制循环心跳距现在多久（秒）；用于应用层看门狗"""
        if not self._last_heartbeat:
            return float("inf")
        return time.time() - self._last_heartbeat

    def _record_error(self, msg: str):
        with self._lock:
            self._errors.append("{}  {}".format(time.strftime("%H:%M:%S"), msg))
            if len(self._errors) > 200:
                del self._errors[:100]

    # ------------------------------------------------------------------
    # 目标与增益
    # ------------------------------------------------------------------
    def set_target(self, mid, pos, kp=None, kd=None):
        """设置某关节的目标位置（线程安全）。增量钳制在控制循环内自动限速。"""
        mid = int(mid)
        self.limiter.limit_of(mid)  # 未配置限值直接抛错
        with self._lock:
            self._targets[mid] = float(pos)
            if kp is not None or kd is not None:
                cur_kp, cur_kd = self._gains.get(mid, (0.0, 0.0))
                self._gains[mid] = (
                    cur_kp if kp is None else float(kp),
                    cur_kd if kd is None else float(kd),
                )
            self._note_target_update()

    def submit_position_targets(self, targets, max_feedback_age_s):
        """Queue a complete motor-coordinate batch, or reject it without changes."""
        with self._lock:
            if not self._enabled or not self._running or self._cancel_enable.is_set():
                return "NOT_ENABLED", None
            now = time.monotonic()
            for mid, value in targets.items():
                if mid not in self._targets:
                    return "JOINT_NOT_ENABLED", mid
                limit = self.limiter.limit_of(mid)
                if not limit.pos_min <= value <= limit.pos_max:
                    return "JOINT_LIMIT", mid
                if (now - self._feedback_time.get(mid, -math.inf) > max_feedback_age_s
                        or self._issues.get(mid) or self._comm_fail.get(mid)):
                    return "FEEDBACK_UNAVAILABLE", mid
            self._targets.update(targets)
            self._note_target_update()
            return "ACCEPTED", None

    def _note_target_update(self):
        # 帧间隔估计：同一个 20 Hz 帧内的多关节调用间隔≈0（<5 ms）忽略；跨帧调用
        # 间隔≈50 ms 计入 EMA。用于 `_step` 的帧内插值（见 `_smooth`）。
        now = time.perf_counter()
        if self._last_set_ts > 0.0:
            gap = now - self._last_set_ts
            if 0.005 <= gap <= 0.25:
                self._frame_dt = 0.9 * self._frame_dt + 0.1 * gap
        self._last_set_ts = now

    def set_gains(self, mid, kp, kd):
        """单独设置增益（不改目标）"""
        mid = int(mid)
        with self._lock:
            self._gains[mid] = (float(kp), float(kd))

    def get_gains(self, mid=None):
        """
        读取当前增益（与 `set_gains` 成对）。诊断/黑匣子用 —— 「恢复 kp 的那一帧
        误差有多大」是失控复盘的充要条件之一，所以增益必须能和 meas/last/tgt
        一起落盘。
        """
        with self._lock:
            if mid is None:
                return dict(self._gains)
            return self._gains.get(int(mid))

    def set_torque_provider(self, provider):
        """
        注册前馈力矩提供者，用于重力补偿 / 拖动示教。

        Args:
            provider: 可调用对象，签名 ``provider(mid, feedback) -> float``，
                      ``feedback`` 为上一帧该关节的反馈 dict（可能为 None）；
                      传 None 取消前馈。

        ⚠️ 返回值仍会经过 `SafetyLimiter.clamp_command()` 的 ``max_torque`` 钳制，
           提供者只需关心物理正确性，不必自己限幅。
        """
        self._torque_provider = provider

    def get_torque_provider(self):
        return self._torque_provider

    def get_target(self, mid=None):
        with self._lock:
            if mid is None:
                return dict(self._targets)
            return self._targets.get(int(mid))

    def timing_stats(self):
        """
        控制环时序统计（排查「点动顿挫」的 H3：环周期与单周期耗时是否稳定）。

        返回最近 ≤600 个控制周期的：环周期 `dt` 与单周期实际耗时 `busy`
        （含 5 关节**串行** MIT 往返）的分位数；`frame_dt_ms` 为前端目标更新
        间隔估计。`busy/dt → 1` 说明环已饱和（串行总线来不及），调度抖动大
        ⇒ 目标到达节奏不均，需先解决总线时序再看插值效果。
        """
        def _pct(arr, p):
            s = sorted(arr)
            if not s:
                return None
            k = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
            return s[k]

        dt = list(self._stat_dt)
        busy = list(self._stat_busy)
        if not dt:
            return {"n": 0}
        mean_dt = sum(dt) / len(dt)
        return {
            "n": len(dt),
            "loop_hz": (1.0 / mean_dt) if mean_dt > 0 else 0.0,
            "dt_ms_p50": _pct(dt, 0.5) * 1000.0,
            "dt_ms_p95": _pct(dt, 0.95) * 1000.0,
            "dt_ms_max": max(dt) * 1000.0,
            "busy_ms_p50": _pct(busy, 0.5) * 1000.0,
            "busy_ms_p95": _pct(busy, 0.95) * 1000.0,
            "busy_ms_max": max(busy) * 1000.0,
            "frame_dt_ms": self._frame_dt * 1000.0,
        }

    # ------------------------------------------------------------------
    # 使能 / 失能
    # ------------------------------------------------------------------
    def probe_positions(self, ids=None, refs=None, kd: float = 1.0,
                        verbose: bool = False) -> dict:
        """
        零力矩探测 —— 取回运控帧里**连续位置**，用于对齐参考系。

        为什么需要：`read_positions()` 读的 `MECH_POS` 是 `zero_sta=0` 约定的
        **0~2π 单圈报告**（见文档 §2.5），而运控帧里的位置标量是连续量
        （±12.57 rad）。两者在 2π 边界处会差一整圈 —— 若把报告值直接当目标
        下发，位置环误差会突增 2π。

        探测帧 `kp=0`、前馈力矩 `0`，只保留 `kd` 阻尼：
        **不产生位置力矩，不会驱动关节**（前提：关节已使能，使能前电机不执行运控帧）。

        Args:
            refs: {mid: 参考位置}，写进探测帧的位置字段（kp=0 所以无效果，
                  只是让帧内容"围绕当前位置"，避免任何实现误判为大误差）

        Returns:
            {mid: 位置(rad)}；无反馈的关节不在字典里（调用方退回报告值）
        """
        ids = list(ids) if ids else list(self.ids)
        refs = dict(refs or {})
        out = {}
        for mid in ids:
            params = self.params.get(mid)
            if params is None:
                continue
            payload = payload_motion_control(
                float(refs.get(mid, 0.0)), 0.0, 0.0, float(kd), params
            )
            try:
                with self._motion_send_lock:
                    if self._cancel_enable.is_set():
                        break
                    resp = self.transport.request(
                        CommType.MOTION_CONTROL, mid, payload,
                        timeout=self.cmd_timeout,
                        match=lambda p: (
                            p["comm_type"] == CommType.FEEDBACK and p["responder_id"] == mid
                        ),
                        data_area2=encode_torque(0.0, params),
                    )
            except Exception as exc:  # noqa: BLE001
                self._record_error("参考系探测 ID{} 失败：{}".format(mid, exc))
                continue
            fb = self._parse_feedback(resp, mid) if resp is not None else None
            if (fb and fb.get("position_rad") is not None
                    and math.isfinite(float(fb["position_rad"])) and not fb.get("fault_code")
                    and (fb.get("temperature_c") is None or fb["temperature_c"] <= self.limiter.limit_of(mid).temp_max)
                    and fb.get("mode_state") == ModeState.MOTOR):
                out[mid] = float(fb["position_rad"])
        if verbose:
            print("[probe] 零力矩探测（kp=0 kd={}）取得 {} 个关节的连续位置".format(
                kd, len(out)))
        return out

    def get_reference_info(self) -> dict:
        """
        最近一次 `enable()` 的参考系对齐结果::

            {"base": {mid: 位置}, "probed": [mid...], "fell_back": [mid...],
             "mismatch": {mid: 报告值 - 连续值}}
        """
        return {
            "base": dict(self._ref_base),
            "probed": sorted(self._ref_probed),
            "fell_back": sorted(self._ref_fallback),
            "mismatch": dict(self._ref_mismatch),
        }

    def enable(self, ids=None, kp: float = 30.0, kd: float = 1.0,
               settle: float = 0.2, verbose: bool = True,
               ref_probe: bool = True) -> dict:
        if not self._startup_lock.acquire(blocking=False):
            raise ArmError("[ALREADY_ENABLED] 正在使能，拒绝并发启动")
        try:
            with self._lifecycle_lock:
                if self._stops_in_progress:
                    raise ArmError("[STOP_IN_PROGRESS] 正在停止，拒绝使能")
                if self._stop_unconfirmed:
                    raise ArmError("[STOP_UNCONFIRMED] 上次失能发送失败，核实设备状态后重新连接")
                self._cancel_enable.clear()
            return self._enable(ids, kp, kd, settle, verbose, ref_probe)
        finally:
            self._startup_lock.release()

    def _enable(self, ids, kp, kd, settle, verbose, ref_probe):
        """
        使能关节并启动控制循环。

        流程：
          1. 只读读一次实测位置；有任一关节无响应 → **拒绝使能**（不做部分使能）
          2. 逐关节发送 Type 3 使能
          3. **参考系对齐**（`ref_probe=True`）：发 kp=0 的零力矩探测帧，取回
             运控帧里的连续位置；避免 `MECH_POS` 单圈报告在 2π 边界处
             让首帧目标差一整圈（详见 `probe_positions()`）
          4. 首帧保护：目标 = 基准位置，增量基准 = 基准位置，kp 立即给值
             （目标与实测一致 → 输出力矩 ≈ 0，不会猛冲）
          5. 启动控制循环

        ⚠️ 步骤 2~5 之间电机已使能但无位置力矩（只有阻尼），机械臂在这
           ~50 ms 内会因重力轻微下沉；低姿态 / 已支撑时无碍。

        Returns:
            {mid: 基准位置（rad，运控帧连续量）}
        """
        ids = list(ids) if ids else list(self.ids)
        if self._enabled or self._running or (self._thread and self._thread.is_alive()):
            raise ArmError("[ALREADY_ENABLED] 控制循环尚未停止")
        if not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in (kp, kd, settle)):
            raise ArmError("[STARTUP_SETTINGS] kp、kd 和等待时间必须是有限非负数")
        for mid in ids:
            self.limiter.limit_of(mid)
        if not ref_probe and any(not self.limiter.limit_of(mid).relative_window for mid in ids):
            raise ArmError("[STARTUP_FEEDBACK] 绝对限位必须用连续位置对齐")

        if verbose:
            print("[enable] 读取实测位置 ...")
        pos = self.read_positions(ids)
        missing = [m for m in ids if pos.get(m) is None or not math.isfinite(float(pos[m]))]
        if missing:
            raise ArmError(
                "[STARTUP_FEEDBACK] 关节 {} 无有效位置，拒绝使能".format(missing)
            )

        if verbose:
            print("[enable] 发送使能（kp={} kd={}）...".format(kp, kd))
        attempted = []
        try:
            for m in ids:
                with self._motion_send_lock:
                    if self._cancel_enable.is_set():
                        raise ArmError("[ENABLE_CANCELLED] 使能期间收到停止请求")
                    attempted.append(m)  # An ambiguous send can still reach the drive.
                    self.transport.send(CommType.ENABLE, m, payload_enable())
                time.sleep(0.05)
            if self._cancel_enable.is_set():
                raise ArmError("[ENABLE_CANCELLED] 使能期间收到停止请求")
            measured = self.probe_positions(ids, refs=pos, kd=max(float(kd), 0.5)) if ref_probe else pos
            missing = [m for m in ids if m not in measured or not math.isfinite(float(measured[m]))]
            if missing:
                raise ArmError(f"[STARTUP_FEEDBACK] ID{missing} 无健康连续位置反馈")
            base = {m: float(measured[m]) for m in ids}
            probed, fallback = (ids, []) if ref_probe else ([], ids)
            mismatch = {m: base[m] - float(pos[m]) for m in ids if abs(base[m] - float(pos[m])) > 0.5}
            for m in ids:
                lim = self.limiter.limit_of(m)
                if not lim.relative_window:
                    continue
                offset = mismatch.get(m, 0.0)
                if not lim.pos_min + offset - .001 <= base[m] <= lim.pos_max + offset + .001:
                    raise ArmError(f"[LIMIT_ALIGNMENT] ID{m} 脱离预设活动窗口；请重新读取起点")
            moved_abs, failed_abs = self.limiter.rebase_absolute(base)
            if failed_abs:
                raise ArmError(f"[LIMIT_ALIGNMENT] ID{sorted(failed_abs)} 与绝对行程不符；保持原限位")
        except (Exception, KeyboardInterrupt) as exc:
            self._send_disable(attempted)
            if isinstance(exc, (ArmError, KeyboardInterrupt)):
                raise
            raise ArmError(f"[ENABLE_FAILED] 使能未完成：{exc}") from exc

        # ---- 相对窗口随参考系平移 ----
        # 窗口是用 `MECH_POS`（0~2π 单圈报告）生成的，而 base 已改用连续位置；
        # 不平移的话 `clamp_command()` 会把目标钳到错误的一圈上（可能差 2π），
        # 机械臂会朝错误方向持续蠕动。
        moved = self.limiter.rebase_relative(mismatch)
        if verbose and moved:
            for mid, (old, new) in sorted(moved.items()):
                print("        ↳ ID{} 相对窗口随连续位置平移：[{:+.3f}, {:+.3f}] "
                      "→ [{:+.3f}, {:+.3f}]".format(
                          mid, old[0], old[1], new[0], new[1]))
        # 绝对窗口与实测起始位置对齐 —— **绝不让首帧目标被钳到窗口边界**。
        # 否则电机一使能就朝边界自动运动（真机实测：ID5 连续读数 −0.12，而限位表是
        # [5.1, 8.1]（同一物理行程的另一个圈数）→ 首帧被钳到 5.1，电机自转 5.2 rad）。
        if verbose and moved_abs:
            for mid, (old, new) in sorted(moved_abs.items()):
                print("        ↳ ID{} 绝对窗口按 2π 对齐到实测位置：[{:+.3f}, {:+.3f}] "
                      "→ [{:+.3f}, {:+.3f}]".format(
                          mid, old[0], old[1], new[0], new[1]))
        self._ref_base = dict(base)
        self._ref_probed = {m: None for m in probed}
        self._ref_fallback = {m: None for m in fallback}
        self._ref_mismatch = dict(mismatch)
        if verbose:
            if probed:
                print("[enable] 参考系对齐：{} 个关节已取连续位置".format(len(probed)))
            if mismatch:
                print("        ⚠ 报告值与连续值不一致（跨 2π 边界）：{}".format(
                    ", ".join("ID{} {:+.3f} rad".format(m, d)
                              for m, d in sorted(mismatch.items()))))
                print("          已改用连续值作为目标与增量基准（否则首帧会差一整圈）")
            if fallback:
                print("        ⚠ {} 按显式配置关闭探测，使用 MECH_POS；".format(
                    sorted(fallback)))
                print("          若该关节读数贴近 0 或 2π，请改用相反方向点动")

        # 首帧保护
        with self._lock:
            self._targets = {m: float(base[m]) for m in ids}
            self._gains = {m: (float(kp), float(kd)) for m in ids}
            self._feedback.clear()
            self._feedback_time.clear()
            self._issues.clear()
            self._comm_fail = {m: 0 for m in ids}
        self.limiter.reset()
        for m in ids:
            lim = self.limiter.limit_of(m)
            self.limiter.commit(m, min(max(base[m], lim.pos_min), lim.pos_max))

        if verbose:
            for m in ids:
                print("        ID{} 起始 {:+8.4f} rad".format(m, base[m]))

        with self._lifecycle_lock:
            aborted = self._cancel_enable.is_set()
            if not aborted:
                self._enabled = True
                self.start_loop()
        if aborted:
            self._send_disable(attempted)
            raise ArmError("[ENABLE_CANCELLED] 使能期间收到停止请求")
        if settle > 0:
            time.sleep(settle)
        if not self._enabled or not self._running:
            raise ArmError("[ENABLE_CANCELLED] 使能收尾时控制已停止，请查看关节反馈和日志")
        if verbose:
            print("[enable] 控制循环已启动 @ {} Hz".format(self.loop_hz))
        return base

    def _send_disable(self, ids, clear_fault=False):
        with self._motion_send_lock:
            self._stop_requested = True
            for mid in ids:
                try:
                    self.transport.send(CommType.DISABLE, mid, payload_disable(clear_fault))
                except Exception as exc:  # noqa: BLE001
                    self._stop_unconfirmed = True
                    self._record_error(f"[STOP_UNCONFIRMED] ID{mid} 失能指令发送失败：{exc}")

    def disable(self, ids=None, clear_fault: bool = False, verbose: bool = False):
        """
        停止控制循环并失能关节。

        ⚠️ 失能后电机不再出力，机械臂会因重力下坠 —— 调用前务必确认已支撑好。
        """
        if ids is not None and set(ids) != set(self.ids):
            raise ArmError("[PARTIAL_DISABLE] 整臂控制循环只支持全部配置关节一起失能")
        self._stop_drives(clear_fault=clear_fault)
        if verbose:
            print(f"[disable] ID{self.ids} 停止状态：{self.stop_state}；请核对硬件状态")

    def emergency_stop(self, verbose: bool = True):
        """
        急停：停循环 → 逐个发零力矩帧 → 失能。

        注意：这只切断电机出力，**不阻止机械臂下坠**。
        真正防止损坏要靠支撑、限位、以及人及时断电。
        """
        self._stop_drives(zero_torque=True)
        if verbose:
            print("[急停] 已请求停止控制并发送零力矩/失能指令；请核对硬件状态")

    def _stop_drives(self, *, clear_fault=False, zero_torque=False):
        with self._lifecycle_lock:
            self._stops_in_progress += 1
        try:
            self.stop_loop(timeout=0)
            # A pending calculation may outlive the stop; it cannot send after
            # this fence. An in-flight serial transaction finishes first.
            with self._motion_send_lock:
                if zero_torque:
                    for mid in self.ids:
                        params = self.params[mid]
                        try:
                            self.transport.send(
                                CommType.MOTION_CONTROL, mid,
                                payload_motion_control(0., 0., 0., 0., params),
                                data_area2=encode_torque(0., params),
                            )
                        except Exception as exc:  # noqa: BLE001
                            self._record_error(f"ID{mid} 零力矩指令发送失败：{exc}")
                self._send_disable(self.ids, clear_fault)
                with self._lock:
                    self._targets.clear()
                    self._gains.clear()
                self.limiter.reset()
                self._enabled = False
        finally:
            with self._lifecycle_lock:
                self._stops_in_progress -= 1

    # ------------------------------------------------------------------
    # 控制循环
    # ------------------------------------------------------------------
    def start_loop(self):
        if self._running:
            return
        self._running = True
        self._last_heartbeat = time.time()
        self._thread = threading.Thread(target=self._loop, name="arm-control-loop", daemon=True)
        self._thread.start()

    def stop_loop(self, timeout: float = 2.0):
        with self._lifecycle_lock:
            self._cancel_enable.set()
            self._running = False
        thread = self._thread
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and not thread.is_alive() and self._thread is thread:
            self._thread = None

    def _halt_on_fault(self, message):
        self._record_error(message)
        self.emergency_stop(verbose=False)

    def _loop(self):
        period = 1.0 / self.loop_hz
        next_t = time.perf_counter()
        prev_t = next_t
        while self._running:
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            try:
                self._step(dt)
            except Exception as exc:  # noqa: BLE001
                self._halt_on_fault(f"[CONTROL_FAULT] {type(exc).__name__}: {exc}")
            if not self._running:
                break
            # 时序统计（H3）：环周期 dt 与单周期实际耗时（含 5 关节串行往返）
            self._stat_dt.append(dt)
            self._stat_busy.append(time.perf_counter() - now)
            self._loop_count += 1
            self._last_heartbeat = time.time()

            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                # 落后于计划（通信耗时过长），重置基准避免"追赶式"突发发送
                next_t = time.perf_counter()

    def _step(self, dt: float):
        with self._lock:
            hold_epoch = self._hold_epoch
            targets = dict(self._targets)
            gains = dict(self._gains)
            feedback = {m: dict(f) for m, f in self._feedback.items() if f}

        # 前馈力矩（重力补偿 / 示教）必须在**整臂姿态**下算：串臂上任何关节的重力
        # 力矩都依赖它之后所有关节的角度（ID3 的力矩直接由 ID4/ID5 决定）。所以优先
        # 走 provider 的批量接口，**每个控制周期整臂算一次**；只有拿不到批量接口
        # （自定义 provider）时才逐关节退化为单关节调用。
        ff_all = None
        if self._torque_provider is not None:
            batch = getattr(self._torque_provider, "compute_all", None)
            if batch is not None:
                pos = {m: f.get("position_rad") for m, f in feedback.items()
                       if f.get("position_rad") is not None}
                passive = {mid for mid in targets if gains.get(mid, (0., 0.))[0] <= 0 and mid <= 5}
                if passive and len(self.fresh_positions(passive)) != len(passive):
                    self._halt_on_fault("[GRAVITY_FEEDBACK] 柔顺关节缺少健康位置，停止控制")
                    return
                try:
                    ff_all = batch(pos) or {}
                    if any(mid not in ff_all or not math.isfinite(float(ff_all[mid])) for mid in passive):
                        raise ValueError("缺少柔顺关节的有限补偿力矩")
                except Exception as exc:  # noqa: BLE001
                    if passive:
                        self._halt_on_fault(f"[GRAVITY_PROVIDER] 柔顺补偿失效：{exc}")
                        return
                    self._record_error(
                        "前馈力矩计算失败（整臂）：{}: {}".format(type(exc).__name__, exc))
                    ff_all = {}

        for mid in self.ids:
            if not self._running:
                return
            target = targets.get(mid)
            if target is None:
                continue
            kp, kd = gains.get(mid, (0.0, 0.0))

            # 前馈力矩（重力补偿 / 示教）：基于上一帧反馈快照，失败则退回 0
            tq_ff = 0.0
            if self._torque_provider is not None:
                if ff_all is not None:
                    tq_ff = float(ff_all.get(mid, 0.0) or 0.0)
                else:
                    try:
                        tq_ff = float(self._torque_provider(mid, feedback.get(mid)) or 0.0)
                    except Exception as exc:  # noqa: BLE001
                        if kp <= 0 and mid <= 5:
                            self._halt_on_fault(f"[GRAVITY_PROVIDER] ID{mid} 柔顺补偿失效：{exc}")
                            return
                        self._record_error(
                            "前馈力矩计算失败 ID{}：{}: {}".format(mid, type(exc).__name__, exc)
                        )
                        tq_ff = 0.0

            # ---- 帧内插值 + 速度前馈（消除 20 Hz 阶梯的「走一下停一下」）----
            # 前端以 20 Hz 更新**目标**（每次一整个台阶，见 app.py `cart_jog` / `jog`），
            # 控制环却是 100 Hz：不插值就是「限幅器用 max_vel 提前追平台阶 →
            # 剩余时间空转 → 下一帧再冲」，慢推时最明显（点动顿挫）。这里把
            # 「上一帧实发位置 → 目标」的剩余量按**帧间隔**摊到每个控制周期，并把该
            # 速度作为 `vel` 前馈给电机（MIT 的 kd 项据此提前出力，跟随更顺、不再冲停）。
            cmd_vel = 0.0
            cmd_pos = target
            prev_cmd = self.limiter.last_command(mid)
            if self._smooth and prev_cmd is not None and dt > 0.0:
                lim = self.limiter.limit_of(mid)
                rem = float(target) - float(prev_cmd)
                frame_dt = min(max(self._frame_dt, 0.01), 0.2)
                cmd_vel = min(max(rem / frame_dt, -lim.max_vel), lim.max_vel)
                step = cmd_vel * dt
                if abs(step) > abs(rem):      # 本周期即可到位，不越过目标
                    step = rem
                    cmd_vel = step / dt
                cmd_pos = float(prev_cmd) + step

            try:
                cmd = self.limiter.clamp_command(mid, cmd_pos, cmd_vel, tq_ff, kp, kd, dt=dt)
            except SafetyViolation as exc:
                self._halt_on_fault(f"[INVALID_COMMAND] {exc}")
                return

            with self._motion_send_lock:
                if (not self._running or self._cancel_enable.is_set()
                        or hold_epoch != self._hold_epoch):
                    return
                resp = self._send_mit(mid, cmd)
                fb = self._parse_feedback(resp, mid) if resp is not None else None
                if not fb or fb.get("position_rad") is None or not math.isfinite(float(fb["position_rad"])):
                    fails = self._comm_fail.get(mid, 0) + 1
                    self._comm_fail[mid] = fails
                    if fails < self.max_consecutive_errors:
                        continue
                else:
                    fails = self._comm_fail[mid] = 0
                    self.limiter.commit(mid, cmd["pos"])
                    issues = self.limiter.check_feedback(mid, fb, expect_enabled=True)
                    with self._lock:
                        self._feedback[mid] = fb
                        self._feedback_time[mid] = time.monotonic()
                        self._issues[mid] = issues
            if fails:
                self._halt_on_fault(f"[FEEDBACK_LOST] ID{mid} 连续 {fails} 帧无有效反馈")
                return
            if issues:
                self._halt_on_fault(f"[DRIVE_UNHEALTHY] ID{mid} {'；'.join(issues)}")
                return

    def _send_mit(self, mid, cmd):
        """发送一帧 MIT 运控并等待该关节的 Type 2 反馈；超时返回 None"""
        params = self.params[mid]
        payload = payload_motion_control(
            cmd["pos"], cmd["vel"], cmd["kp"], cmd["kd"], params
        )
        tq_uint = encode_torque(cmd["torque"], params)
        return self.transport.request(
            CommType.MOTION_CONTROL, mid, payload,
            timeout=self.cmd_timeout,
            match=lambda p: (
                p["comm_type"] == CommType.FEEDBACK and p["responder_id"] == mid
            ),
            data_area2=tq_uint,
        )

    def _parse_feedback(self, resp, mid):
        can_id = resp.get("can_id")
        if can_id is None:
            raw = resp.get("raw") or b""
            if len(raw) < 6:
                return None
            can_id = int.from_bytes(raw[2:6], "big")
            if self.transport.use_uart2can:
                can_id = can_id >> 3
        return parse_feedback(can_id, resp["payload"], self.params.get(mid))

    # ------------------------------------------------------------------
    # 监控
    # ------------------------------------------------------------------
    def status_line(self) -> str:
        """一行状态摘要，便于实时打印"""
        fb = self.get_feedback()
        parts = []
        for mid in self.ids:
            f = fb.get(mid)
            if f is None:
                parts.append("ID{}:--".format(mid))
                continue
            tgt = self._targets.get(mid)
            pos = f.get("position_rad")
            if tgt is not None and pos is not None:
                parts.append("ID{}:{:+.3f}(Δ{:+.3f})".format(mid, pos, pos - tgt))
            elif pos is not None:
                parts.append("ID{}:{:+.3f}".format(mid, pos))
            else:
                parts.append("ID{}:?".format(mid))
        return "  ".join(parts)
