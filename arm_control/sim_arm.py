# -*- coding: utf-8 -*-
"""
六轴臂仿真后端 —— 无硬件时驱动网页控制工具

设计目标
--------
提供一个与 `arm_control.arm.Arm` **公共接口一致**的替身对象，让网页后端
（`arm_web.app`）不必区分「仿真 / 真机」：

    仿真: SimArm  —— 同一套 SafetyLimiter 钳制 —— 二阶模型数值积分
    真机: Arm     —— 同一套 SafetyLimiter 钳制 —— MIT 帧串口下发

关键点：**安全逻辑走的是同一个 `SafetyLimiter`**（软限位 → 增量钳制 →
限速 → 前馈力矩 → kp/kd 上限），所以仿真里能验证的安全行为与真机一致；
差别只在「物理响应」是假的。这样网页工具的所有交互、限幅、看门狗
都能在机械臂不在身边时先跑通。

物理模型（示意级，**不追求准确**）
----------------------------------
每关节一个二阶输出轴模型：

    I·q̈ = τ_cmd − τ_grav·sin(q) − b·q̇ − τ_coulomb·tanh(10·q̇)

其中 `τ_grav` 是「该关节承受的重力载荷」的粗略等效，只为让仿真看起来
合理。**禁止**把这里的参数用于任何真实动力学分析或重力补偿标定。
"""

from __future__ import annotations

import math
import threading
import time

from .safety import SafetyLimiter, SafetyViolation

#: 环境温度（℃）
AMBIENT_TEMP = 30.0

#: 仿真力矩硬上限（N·m）—— 仅用于让仿真不至于发散，非真机限值
SIM_TORQUE_LIMIT = 20.0

#: 每关节仿真参数：(惯量 kg·m², 粘性阻尼 N·m·s/rad, 库仑摩擦 N·m, 重力载荷 N·m)
#: ID1 底座回转 / ID4 腕部回转为竖直轴 → 重力载荷 0
JOINT_PARAMS = {
    1: (0.020, 0.030, 0.05, 0.0),
    2: (0.030, 0.040, 0.08, 2.5),
    3: (0.015, 0.025, 0.05, 1.2),
    4: (0.008, 0.015, 0.03, 0.0),
    5: (0.006, 0.012, 0.03, 0.6),
    6: (0.004, 0.010, 0.02, 0.0),
}
DEFAULT_JOINT_PARAMS = (0.010, 0.020, 0.04, 0.5)

#: 物理积分步长（秒）—— 远小于控制周期，保证显式积分稳定
PHYSICS_DT = 0.002


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class SimArm:
    """
    六轴臂仿真对象。公共接口与 `arm_control.arm.Arm` 对齐。

    与真机的差异（务必知悉）：
      * `get_feedback()[mid]["position_rad"]` 是模型积分出来的假值；
      * 不会真的因重力下坠，`disable()` 后只是停止出力并缓慢停住；
      * 不会有真实故障位 / 过温 / 欠压。
    """

    engine = "lightweight"

    def __init__(self, limits, loop_hz: float = 100.0, *, stepped: bool = False, reference_acceleration=None):
        """
        Args:
            limits: `JointLimit` 列表（与真机用同一套构造方式）
            loop_hz: 控制循环频率
            stepped: 只在调用 advance() 时推进，不开启后台线程
        """
        self.limiter = SafetyLimiter(limits)
        self.ids = self.limiter.ids
        self.loop_hz = float(loop_hz)
        self.is_simulator = True
        self._stepped = stepped
        self._simulation_time = 0.0

        self._lock = threading.Lock()
        from .motion import MotionSession

        self._motion = MotionSession(self.limiter.limits, 1. / self.loop_hz, reference_acceleration)
        self._hold_epoch = 0
        self._targets = {}
        self._gains = {}

        self._q = {m: 0.0 for m in self.ids}
        self._qd = {m: 0.0 for m in self.ids}
        self._tau = {m: 0.0 for m in self.ids}
        self._temp = {m: AMBIENT_TEMP for m in self.ids}

        self._feedback = {}
        self._feedback_times = {}
        self._issues = {}
        self._errors = []
        self._enabled = False
        self._enabled_ids = set()

        self._thread = None
        self._running = False
        self._loop_count = 0
        self._last_heartbeat = 0.0

        self._torque_provider = None

    # ------------------------------------------------------------------
    # 只读查询
    # ------------------------------------------------------------------
    def read_positions(self, ids=None, timeout: float = 0.3) -> dict:
        """仿真中永远立即返回当前机械角"""
        ids = list(ids) if ids else list(self.ids)
        with self._lock:
            return {m: self._q.get(m) for m in ids}

    def get_feedback(self, mid=None):
        with self._lock:
            if mid is None:
                return dict(self._feedback)
            return self._feedback.get(int(mid))

    def get_issues(self, mid=None):
        with self._lock:
            if mid is None:
                return {k: list(v) for k, v in self._issues.items()}
            return list(self._issues.get(int(mid), []))

    def joint_samples(self, ids):
        """Snapshot each requested joint's feedback, timestamp, target and issues."""
        with self._lock:
            return {mid: (dict(self._feedback.get(mid) or {}), self._feedback_times.get(mid),
                          self._targets.get(mid), list(self._issues.get(mid, []))) for mid in ids}

    def fresh_motion_feedback(self, ids, max_age=0.25):
        with self._lock:
            now = self.feedback_clock()
            return {mid: (self._feedback[mid], self._feedback_times[mid][1]) for mid in ids
                    if mid in self._feedback and mid in self._enabled_ids and not self._issues.get(mid)
                    and now - self._feedback_times.get(mid, (0., -math.inf))[1] <= max_age}

    def hold_measured_positions(self, ids):
        """Replace an active move with its measured position and reset the limiter."""
        with self._lock:
            positions = {}
            for mid in ids:
                limit = self.limiter.limit_of(mid)
                pos = self._q.get(mid, math.nan)
                stamp = self._feedback_times.get(mid)
                if (not self._running or mid not in self._enabled_ids or self._issues.get(mid)
                        or stamp is None or not 0 <= self.feedback_clock() - stamp[1] <= .25
                        or not math.isfinite(pos) or not limit.pos_min <= pos <= limit.pos_max):
                    return False
                positions[mid] = pos
            self._targets.update(positions)
            for mid, pos in positions.items():
                self.limiter.commit(mid, pos)
            self._hold_epoch += 1
            self._motion.reset({mid: self._targets[mid] for mid in self._enabled_ids}, state='cancelled')
            return True

    def cancel_motion(self):
        with self._lock:
            ids = tuple(self._enabled_ids)
        if not self._running or not ids:
            return 'NOT_ENABLED'
        if self.hold_measured_positions(ids):
            return 'CANCELLED'
        self.emergency_stop(verbose=False)
        return 'FEEDBACK_UNAVAILABLE'

    def motion_status(self, ids=None):
        with self._lock:
            return self._motion.status(self.feedback_clock(), active=self._running and self._enabled, ids=ids)

    def motion_sample_batch(self, ids):
        """Keep motion evidence and the positions that support it in one snapshot."""
        with self._lock:
            now = self.feedback_clock()
            samples = {mid: (dict(self._feedback.get(mid) or {}), self._feedback_times.get(mid),
                             self._targets.get(mid), list(self._issues.get(mid, []))) for mid in ids}
            return samples, now, self._motion.status(now, active=self._running and self._enabled, ids=ids)

    def submit_position_targets(self, targets, max_feedback_age_s):
        """Validate and enqueue the entire simulated position batch under one lock."""
        with self._lock:
            if not self._enabled or not self._running:
                return "NOT_ENABLED", None
            now = self.feedback_clock()
            for mid, value in targets.items():
                if mid not in self._enabled_ids:
                    return "JOINT_NOT_ENABLED", mid
                if not self.position_target_within_limits(mid, value):
                    return "JOINT_LIMIT", mid
                stamp = self._feedback_times.get(mid)
                feedback = self._feedback.get(mid) or {}
                if (stamp is None or not 0 <= now - stamp[1] <= max_feedback_age_s
                        or self._issues.get(mid) or not math.isfinite(feedback.get("position_rad", math.nan))):
                    return "FEEDBACK_UNAVAILABLE", mid
            self._targets.update(targets)
            self._motion.accept({mid: self._targets[mid] for mid in self._enabled_ids})
            return "ACCEPTED", None

    def position_target_within_limits(self, mid, value):
        limit = self.limiter.limit_of(mid)
        return limit.pos_min <= value <= limit.pos_max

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
    def is_running(self) -> bool:
        return self._running

    def feedback_clock(self) -> float:
        """Return the clock used for sample freshness, frozen between explicit steps."""
        return self._simulation_time if self._stepped else time.monotonic()

    @property
    def loop_count(self) -> int:
        return self._loop_count

    def heartbeat_age(self) -> float:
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
        mid = int(mid)
        self.limiter.limit_of(mid)
        with self._lock:
            self._targets[mid] = float(pos)
            if kp is not None or kd is not None:
                cur_kp, cur_kd = self._gains.get(mid, (0.0, 0.0))
                self._gains[mid] = (
                    cur_kp if kp is None else float(kp),
                    cur_kd if kd is None else float(kd),
                )

    def set_gains(self, mid, kp, kd):
        mid = int(mid)
        with self._lock:
            self._gains[mid] = (float(kp), float(kd))

    def get_gains(self, mid=None):
        """读取当前增益（与 `set_gains` 成对）。与真机 `Arm.get_gains` 同签名 ——
        示教/回放黑匣子要同时落盘 meas/last/tgt 与 kp/kd 才能复盘「恢复 kp 那一帧」
        的误差来源，仿真后端不能缺这一环。"""
        with self._lock:
            if mid is None:
                return dict(self._gains)
            return self._gains.get(int(mid))

    def set_torque_provider(self, provider):
        self._torque_provider = provider

    def get_torque_provider(self):
        return self._torque_provider

    def get_target(self, mid=None):
        with self._lock:
            if mid is None:
                return dict(self._targets)
            return self._targets.get(int(mid))

    # ------------------------------------------------------------------
    # 使能 / 失能
    # ------------------------------------------------------------------
    def enable(self, ids=None, kp: float = 30.0, kd: float = 1.0,
               settle: float = 0.2, verbose: bool = True) -> dict:
        """使能并启动控制循环（首帧保护与真机一致：目标 = 实测位置）"""
        ids = list(ids) if ids else list(self.ids)
        for mid in ids:
            self.limiter.limit_of(mid)

        pos = self.read_positions(ids)
        with self._lock:
            self._targets = {m: float(pos[m]) for m in ids}
            self._gains = {m: (float(kp), float(kd)) for m in ids}
            self._feedback.clear()
            self._feedback_times.clear()
            self._issues.clear()
            self._enabled_ids = set(ids)
            self._motion.reset(self._targets)
        self.limiter.reset()
        for m in ids:
            self.limiter.commit(m, pos[m])

        self._enabled = True
        self.start_loop()
        if settle > 0 and not self._stepped:
            time.sleep(settle)
        if verbose:
            print("[仿真] 已使能 kp={} kd={} @ {}Hz".format(kp, kd, self.loop_hz))
        return pos

    def disable(self, ids=None, clear_fault: bool = True, verbose: bool = False):
        self.stop_loop()
        with self._lock:
            self._targets.clear()
            self._gains.clear()
            self._enabled_ids.clear()
            self._motion.reset()
        self.limiter.reset()
        self._enabled = False
        if verbose:
            print("[仿真] 已失能")

    def emergency_stop(self, verbose: bool = True):
        self.stop_loop()
        self._enabled = False
        with self._lock:
            self._enabled_ids.clear()
            self._motion.reset(state='faulted')
            for m in self.ids:
                self._qd[m] = 0.0
                self._tau[m] = 0.0
        self._record_error("急停：已停止控制循环并失能所有关节")
        if verbose:
            print("[仿真][急停] 已停止控制循环并失能所有关节")

    # ------------------------------------------------------------------
    # 控制循环
    # ------------------------------------------------------------------
    def start_loop(self):
        if self._running:
            return
        self._running = True
        self._last_heartbeat = time.time()
        if self._stepped:
            self._step(0.0)  # Publish the initial measured state without advancing time.
            return
        self._thread = threading.Thread(
            target=self._loop, name="sim-arm-loop", daemon=True)
        self._thread.start()

    def advance(self, ticks: int, *, after_tick=None) -> None:
        """Run fixed control ticks; the stepped backend's owner serializes calls."""
        if not self._stepped or not self._running or not self._enabled:
            raise RuntimeError("Explicit advance requires an active stepped simulation")
        if type(ticks) is not int or ticks < 1:
            raise ValueError("ticks must be a positive integer")
        period = 1.0 / self.loop_hz
        for _ in range(ticks):
            self._simulation_time += period
            self._step(period)
            self._loop_count += 1
            if after_tick is not None:
                after_tick()

    def stop_loop(self, timeout: float = 2.0):
        if not self._running:
            return
        self._running = False
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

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
                self._record_error("控制循环异常：{}: {}".format(type(exc).__name__, exc))
            self._loop_count += 1
            self._last_heartbeat = time.time()
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def _position_references(self, targets, dt):
        return self._motion.references(targets, dt)

    def _step(self, dt: float):
        with self._lock:
            hold_epoch = self._hold_epoch
            references = self._position_references(
                {mid: target for mid, target in self._targets.items() if mid in self._enabled_ids}, dt)
            gains = dict(self._gains)
            fb_snapshot = dict(self._feedback)

        # 与真机 `Arm._step` 同源：前馈必须在**整臂姿态**下算（串臂上任一关节的
        # 重力力矩都依赖它之后所有关节的角度），所以优先走 provider 的批量接口，
        # 每周期整臂算一次；没有批量接口才逐关节退化。
        ff_all = None
        if self._torque_provider is not None:
            batch = getattr(self._torque_provider, "compute_all", None)
            if batch is not None:
                pos = {m: f.get("position_rad") for m, f in fb_snapshot.items()
                       if f and f.get("position_rad") is not None}
                try:
                    ff_all = batch(pos) or {}
                except Exception as exc:  # noqa: BLE001
                    self._record_error(
                        "前馈力矩计算失败（整臂）：{}: {}".format(type(exc).__name__, exc))
                    ff_all = {}

        commands = {}
        for mid in self.ids:
            if mid not in references:
                continue
            target, velocity = references[mid]
            kp, kd = gains.get(mid, (0.0, 0.0))

            tq_ff = 0.0
            if self._torque_provider is not None:
                if ff_all is not None:
                    tq_ff = float(ff_all.get(mid, 0.0) or 0.0)
                else:
                    try:
                        tq_ff = float(self._torque_provider(mid, fb_snapshot.get(mid)) or 0.0)
                    except Exception as exc:  # noqa: BLE001
                        self._record_error(
                            "前馈力矩计算失败 ID{}：{}: {}".format(mid, type(exc).__name__, exc)
                        )
                        tq_ff = 0.0

            try:
                cmd = self.limiter.clamp_command(mid, target, velocity, tq_ff, kp, kd, dt=dt)
            except SafetyViolation as exc:
                self._record_error(str(exc))
                continue

            commands[mid] = cmd

        with self._lock:
            if hold_epoch != self._hold_epoch:
                return
            self._integrate_batch(commands, dt)
            for mid, cmd in commands.items():
                self.limiter.commit(mid, cmd["pos"])
                fb = self._make_feedback(mid)
                self._feedback[mid] = fb
                self._feedback_times[mid] = (time.time(), self.feedback_clock())
                self._issues[mid] = self.limiter.check_feedback(
                    mid, fb, expect_enabled=True)
            self._motion.observe(self._feedback, self._feedback_times, self._issues,
                                 {mid: cmd['pos'] for mid, cmd in commands.items()}, self.feedback_clock())

    def _integrate_batch(self, commands, dt):
        for mid, cmd in commands.items():
            self._integrate(mid, cmd, dt)

    def _integrate(self, mid, cmd, dt: float):
        """二阶模型数值积分（子步长固定，避免显式积分发散）"""
        inertia, damp, coulomb, tgrav = JOINT_PARAMS.get(mid, DEFAULT_JOINT_PARAMS)
        q = self._q[mid]
        qd = self._qd[mid]
        tau = 0.0

        steps = max(1, int(math.ceil(dt / PHYSICS_DT)))
        h = dt / steps
        for _ in range(steps):
            if self._enabled:
                tau = (cmd["kp"] * (cmd["pos"] - q)
                       + cmd["kd"] * (cmd["vel"] - qd)
                       + cmd["torque"])
            else:
                tau = 0.0
            tau = _clip(tau, -SIM_TORQUE_LIMIT, SIM_TORQUE_LIMIT)
            acc = (tau
                   - tgrav * math.sin(q)
                   - damp * qd
                   - coulomb * math.tanh(10.0 * qd)) / inertia
            qd += acc * h
            q += qd * h

        # 软限位处硬截断（对应真机的机械限位）
        lim = self.limiter.limit_of(mid)
        if q > lim.pos_max:
            q = lim.pos_max
            qd = min(qd, 0.0)
        elif q < lim.pos_min:
            q = lim.pos_min
            qd = max(qd, 0.0)

        self._q[mid] = q
        self._qd[mid] = qd
        self._tau[mid] = tau
        # 温度：焦耳热升温 + 向环境散热
        heat = 0.02 * (tau * tau) / (SIM_TORQUE_LIMIT * SIM_TORQUE_LIMIT)
        cool = 0.01 * (self._temp[mid] - AMBIENT_TEMP)
        self._temp[mid] = _clip(self._temp[mid] + (heat - cool) * dt,
                                AMBIENT_TEMP, 90.0)

    def _make_feedback(self, mid) -> dict:
        return {
            "motor_id": mid,
            "position_rad": self._q[mid],
            "velocity_rad_s": self._qd[mid],
            "torque_nm": self._tau[mid],
            "temperature_c": self._temp[mid],
            "mode_state": 2,
            "fault_code": 0,
            "faults": [],
        }

    # ------------------------------------------------------------------
    # 辅助：直接把某关节放到指定角（仅供离线演示 / 自检用，非真机接口）
    # ------------------------------------------------------------------
    def preset(self, mid, pos, vel: float = 0.0):
        """把仿真关节直接置于给定角度（不经过限幅器，仅离线用）"""
        mid = int(mid)
        self.limiter.limit_of(mid)
        with self._lock:
            self._q[mid] = float(pos)
            self._qd[mid] = float(vel)
