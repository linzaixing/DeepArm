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
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .gravity import ARM_JOINT_IDS, GravityCompensator, GravityError, load_mapping
    from .protocol import arm_params_map
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port, pyserial_available

TRAJ_VERSION = 1

#: 示教**控制环**默认只覆盖臂关节 —— ID6 夹爪的增益由调用方单独管理，
#: 不能进控制环（示教环每帧会把 `ids` 的增益写回 (0, kd)，会抹掉手柄给夹爪的合爪增益）。
#: 需要把夹爪的状态一起**记录**进轨迹时，用 `record_ids=[1..5, 6]`。
DEFAULT_TEACH_IDS = list(ARM_JOINT_IDS)


class TeachError(RuntimeError):
    pass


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

        # 2) 记录
        if self.state != TeachState.RECORDING:
            return
        now = time.time() - self._t0
        if now - self._last_sample_t < 1.0 / self.rate:
            return
        self._last_sample_t = now

        q, v, tau = [], [], []
        for mid in self.record_ids:
            f = fb.get(mid)
            if not f or f.get("position_rad") is None:
                return  # 反馈缺失，本帧丢弃
            q.append(f["position_rad"])
            v.append(f.get("velocity_rad_s") or 0.0)
            tau.append(f.get("torque_nm") or 0.0)
        with self._lock:
            self.samples.append({"t": round(now, 5), "q": q, "v": v, "tau": tau})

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
               watchdog_timeout: float = 0.5):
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
        ids = list(traj.get("ids") or self.ids)
        if not ids:
            raise TeachError("轨迹未记录关节 ID")

        dense = resample_trajectory(traj, rate=rate, smooth=smooth)
        if self.verbose:
            print("[回放] {} 个关节，{} 个重采样点，速度 ×{}，循环 {} 次".format(
                len(ids), len(dense), speed, loop))

        self.state = TeachState.REPLAY
        try:
            # 先对齐到轨迹起点（由限幅器缓慢逼近，不是瞬间跳）
            q_start = dense[0][1]
            for i, mid in enumerate(ids):
                self.arm.set_target(mid, q_start[i], kp=kp, kd=kd)
            time.sleep(0.3)

            for _ in range(max(1, loop)):
                t_prev = 0.0
                for t, q in dense:
                    if not self._running and not self.arm.is_running:
                        raise TeachError("控制循环已停止，回放中止")
                    # 看门狗：控制循环心跳超时 → 中止
                    if self.arm.heartbeat_age() > watchdog_timeout:
                        raise TeachError("控制循环心跳超时，回放中止")
                    for i, mid in enumerate(ids):
                        self.arm.set_target(mid, q[i])
                    dt = (t - t_prev) / max(float(speed), 1e-3)
                    t_prev = t
                    if dt > 0:
                        time.sleep(dt)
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
    traj = DragTeacher.load(args.file)
    print("[回放] 载入 {}：{} 个点，关节 {}".format(
        args.file, len(traj["samples"]), traj.get("ids")))

    # 回放限位：以轨迹各关节的极值 ± 余量作为软限位
    from arm_control.bus_quality_test import parse_ids
    ids = list(traj.get("ids") or parse_ids(args.ids))
    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    tr.open()
    limits = []
    for j, mid in enumerate(ids):
        vals = [s["q"][j] for s in traj["samples"]]
        limits.append(JointLimit(
            mid=mid, name="replay",
            pos_min=min(vals) - args.window, pos_max=max(vals) + args.window,
            max_step=args.max_step, max_vel=args.speed,
            max_torque=args.torque, kp_max=args.kp_max, kd_max=args.kd_max,
        ))
    from arm_control.arm import Arm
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
                       kd=args.replay_kd, smooth=args.smooth, loop=args.loop)
        return 0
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
