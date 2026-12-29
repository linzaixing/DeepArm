# -*- coding: utf-8 -*-
"""
手柄命令行遥操作（PS4 蓝牙手柄 → 六轴臂关节空间点动）

设计取舍
--------
* **关节空间**（不是末端笛卡尔）：关节空间增量直接映射到各关节目标，
  不依赖 IK，**不会因为奇异/工作空间边界产生不可预测的姿态跳变**，
  是调试期最安全的手柄控制方式。等重力补偿 + IK 验证通过后再上笛卡尔。
* **增量式**：摇杆给的是"速度"，`目标 += 轴值 × 最大速度 × 速度档 × dt`，
  松手即停（轴回零 → 增量归零），不会像"绝对位置映射"那样一推就飞。
* **所有指令仍走 `SafetyLimiter`**：软限位 + 增量钳制 + 限速 + 限矩，
  手柄只是"提议"，限幅器才是"决定"。
* **看门狗线程**：控制循环心跳超时 → 自动急停并退出。

默认映射
--------
    左摇杆 Y   →  ID1（底座回转）
    左摇杆 X   →  ID2（大臂）
    右摇杆 Y   →  ID3（小臂）
    右摇杆 X   →  ID4（腕部回转）
    R2 / L2    →  ID6（夹爪）闭合 / 张开（需 --gripper，按住才动）
    方向键 ←→  →  ID5（腕部俯仰）− / +
    方向键 ↑↓  →  ID6（夹爪）开 / 闭（需 --gripper）
    A(×)       →  切换速度档（5 档）
    B(○)       →  回起始位姿
    Y(△)       →  切换柔顺模式（kp=0，可手拖；需 --gravity）
    Share      →  急停
    Options    →  退出（默认**缓慢回零**后失能，见 --no-exit-home）

退出回零
--------
默认（`--exit-home-pose zero`）在退出前把 ID1~ID5 顺序移回 **URDF q=0**
（＝各关节电机读数 `m = m0`，取自 `--mapping`）；未给 `--mapping` 时无法
知道真零位，退化为**回起始位姿**（`start`）并告警。回零速度默认 0.15 rad/s，
顺序远端→近端（ID5→ID1），全程有 `homing.HomingWatchdog` 守护。
⚠️ 回零完成后仍会**失能**，臂会因重力下坠 —— 仍需托住或加支撑。

用法::

    python -m arm_control.teleop --port COM10                      # 真机
    python -m arm_control.teleop --port COM10 --gravity             # 带重力补偿
    python -m arm_control.teleop --port COM10 --mapping arm_control/sign_mapping.json
    python -m arm_control.teleop --dry-run                          # 无硬件演练映射
    python -m arm_control.teleop --selftest
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control import gamepad as gp
    from arm_control import homing
    from arm_control.gravity import (ARM_JOINT_IDS, GravityCompensator, GravityError,
                                     load_mapping, motor_limits_from_soft)
    from arm_control.protocol import arm_params_map, max_torque_of
    from arm_control.safety import JointLimit
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from . import gamepad as gp
    from . import homing
    from .gravity import (ARM_JOINT_IDS, GravityCompensator, GravityError,
                          load_mapping, motor_limits_from_soft)
    from .protocol import arm_params_map, max_torque_of
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port, pyserial_available


def build_limits(cur, ids, args, motor_soft=None):
    """
    构造遥操作限位。

    * 默认（相对窗口）：各关节 `cur ± --window`
    * `--abs-limits`：表内关节（ID1~ID5）改用绝对软限位表
      `protocol.ARM_SOFT_LIMITS`（URDF ∩ config.yaml 交集，文档 §7.2）；
      表外关节（夹爪 ID6）仍用相对窗口。
      ⚠️ 该表是 **URDF 关节角 q** 的约束，而限位器比较的是**电机读数 m**
      （差一个 `m = m0 + sign×q`）。因此必须传入 `motor_soft`
      （由 `gravity.motor_limits_from_soft` 换算）；不给则**拒绝启用**
      绝对限位，避免把 URDF 数值当成读数用而算错边界。
    """
    if getattr(args, "abs_limits", False) and motor_soft is None:
        raise ValueError(
            "--abs-limits 需要 --mapping（ARM_SOFT_LIMITS 是 URDF 空间的值，"
            "必须用 sign/m0 换算到电机读数空间；直接套用会算错边界）")

    limits = []
    for mid in ids:
        span = (motor_soft or {}).get(mid) if getattr(args, "abs_limits", False) else None
        if span is not None:
            lo, hi = span
        else:
            lo, hi = cur[mid] - args.window, cur[mid] + args.window
        limits.append(JointLimit(
            mid=mid, name="teleop",
            pos_min=lo, pos_max=hi,
            max_step=0.01, max_vel=args.max_vel,
            max_torque=max_torque_of(mid), kp_max=60.0, kd_max=5.0,
            # span 来自 ARM_SOFT_LIMITS（绝对）；否则是「实测位置 ± window」（相对）
            relative_window=(span is None),
        ))
    return limits

#: 速度档（名称, 倍率）
SPEED_LEVELS = [
    ("极慢", 0.10),
    ("慢", 0.25),
    ("中", 0.50),
    ("快", 0.75),
    ("最大", 1.00),
]

#: 摇杆轴 → 关节 ID 的默认映射
AXIS_TO_JOINT = {
    "left_y": 1,
    "left_x": 2,
    "right_y": 3,
    "right_x": 4,
}

#: 方向键（hat）→ 关节 ID 的默认映射
#:   hat[0] = 左右（−1 左 / +1 右）→ ID5 腕部俯仰
#:   hat[1] = 上下（−1 下 / +1 上）→ ID6 夹爪（需 --gripper）
HAT_TO_JOINT = {"hat_x": 5, "hat_y": 6}

#: 夹爪点动默认速度（rad/s，摇杆推到底的等效速度；夹爪总行程约 1.83 rad）
#: 2026-10-11 用户要求夹爪开合×4（0.3 → 1.2）
DEFAULT_GRIPPER_VEL = 1.2

#: 扳机当作"按键"的触发阈值（归一化后 0~1）：按下过半才算按下
TRIGGER_BTN_THRESHOLD = 0.5


class TeleopError(RuntimeError):
    pass


class TeleopController:
    """手柄 → 关节增量遥操作控制器"""

    def __init__(
        self,
        arm,
        pad,
        ids=None,
        gripper_id: int = None,
        max_vel: float = 0.5,
        gripper_vel: float = DEFAULT_GRIPPER_VEL,
        deadzone: float = 0.12,
        rate: float = 50.0,
        watchdog_timeout: float = 0.5,
        gravity: GravityCompensator = None,
        verbose: bool = True,
    ):
        self.arm = arm
        self.pad = pad
        self.ids = list(ids) if ids else list(ARM_JOINT_IDS)
        self.gripper_id = gripper_id
        self.max_vel = float(max_vel)
        self.gripper_vel = float(gripper_vel)
        self.deadzone = float(deadzone)
        self.rate = float(rate)
        self.watchdog_timeout = float(watchdog_timeout)
        self.gravity = gravity
        self.verbose = verbose

        self._running = False
        self._exit = False
        self._estop = False
        self._compliant = False
        self._speed_idx = 2
        self._prev_buttons = {}
        self._prev_hat = (0, 0)
        self._home = {}
        self._watchdog_thread = None
        self._last_warn = 0.0

    # ---- 状态 ----
    @property
    def exit_requested(self) -> bool:
        return self._exit

    @property
    def speed_name(self) -> str:
        return SPEED_LEVELS[self._speed_idx][0]

    @property
    def speed_factor(self) -> float:
        return SPEED_LEVELS[self._speed_idx][1]

    @property
    def home_pose(self) -> dict:
        """起始位姿（`setup()` 记录的电机连续位置读数）"""
        return dict(self._home)

    # ---- 起始姿态超出绝对软限位 ----
    def extend_to_include_motor(self, m_by_id: dict, verbose: bool = True) -> list:
        """
        起始姿态落在**绝对**软限位之外时，把窗口**单向**扩到恰好包含当前读数。

        与 `teleop_cartesian.py` 的同名能力**同构**（那里还多一层 URDF 空间的
        `solver.soft` 要同步，本模块只控制电机读数，故只动限幅器）。

        为什么必须扩、而不是硬钳在表上：限幅器一旦不含实测位置，
        `clamp_command()` 会把目标钳到盒边（**硬拽回盒内**），同时看门狗把
        「实测在盒外」判成故障（**急停**）—— 两条叠加等于**开机即不可用**。

        扩到「当前位置」是唯一既保留安全（该方向只剩「退回限位内」的自由，
        不能更往外走）又让人能操作的折中。

        ⚠️ 这会掩盖「映射/零位标定错误」这类真问题，所以每次都**大声打印**
        超界量；若你认为不该在盒外，请先 Ctrl-C 核对 `--mapping`。

        相对窗口（`relative_window=True`）天然以当前姿态为中心，**不动**。
        """
        changed = []
        for mid in sorted(m_by_id):
            mid = int(mid)
            try:
                lim = self.arm.limiter.limit_of(mid)
            except Exception:  # noqa: BLE001
                continue
            if getattr(lim, "relative_window", True):
                continue
            m = float(m_by_id[mid])
            lo, hi = float(lim.pos_min), float(lim.pos_max)
            nlo, nhi = min(lo, m), max(hi, m)
            if nlo == lo and nhi == hi:
                continue
            lim.pos_min, lim.pos_max = nlo, nhi
            lim.relative_window = False
            changed.append((mid, m, (lo, hi), (nlo, nhi)))
        if changed and verbose:
            print("  ⚠ 起始姿态超出绝对软限位表 ARM_SOFT_LIMITS，已把窗口**单向**扩到"
                  "包含当前姿态：")
            for mid, m, old, new in changed:
                side = "下限" if m < old[0] else "上限"
                edge = old[0] if m < old[0] else old[1]
                print("      ID{} 读数={:+.3f}  超{} {:+.3f}（{:+.3f} → {:+.3f}）"
                      "".format(mid, m, side, abs(m - edge), edge, m))
            print("      ↳ 只在此方向扩到当前位置，不能再往外走；"
                  "若确定是映射/零位标定错误，请立刻 Ctrl-C / Share 急停。")
        return changed

    # ---- 生命周期 ----
    def setup(self):
        """记录起始位姿作为 HOME（必须在使能后、运动前调用）"""
        fb = self.arm.get_feedback()
        for mid in self.ids:
            f = fb.get(mid)
            if f and f.get("position_rad") is not None:
                self._home[mid] = f["position_rad"]
            else:
                raise TeleopError("ID{} 无反馈，无法记录起始位姿".format(mid))
        # 绝对限位下列表可能不含当前姿态 → 单向扩窗，否则看门狗马上急停
        self.extend_to_include_motor(self._home, verbose=self.verbose)
        # 清掉 `enable()` 期间因越界记下的历史故障位，避免看门狗立刻触发
        try:
            self.arm.clear_issues()
        except Exception:  # noqa: BLE001
            pass
        if self.verbose:
            print("[遥操作] 起始位姿：{}".format(
                " ".join("ID{}={:+.3f}".format(m, self._home[m]) for m in self.ids)))

    def run(self):
        """阻塞运行控制循环，直到退出/急停"""
        self._running = True
        self._start_watchdog()
        period = 1.0 / self.rate
        next_t = time.perf_counter()
        prev_t = next_t
        try:
            while self._running and not self._exit:
                now = time.perf_counter()
                dt = now - prev_t
                prev_t = now
                try:
                    self._tick(dt)
                except Exception as exc:  # noqa: BLE001
                    self._warn("控制循环异常：{}: {}".format(type(exc).__name__, exc))
                next_t += period
                sleep = next_t - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_t = time.perf_counter()
        finally:
            self._running = False
            self._stop_watchdog()

    def stop(self):
        self._running = False

    # ---- 看门狗 ----
    def _start_watchdog(self):
        def _loop():
            while self._running:
                age = self.arm.heartbeat_age()
                if age > self.watchdog_timeout:
                    self._warn("控制循环心跳超时 {:.2f}s → 急停".format(age))
                    try:
                        self.arm.emergency_stop(verbose=False)
                    except Exception:  # noqa: BLE001
                        pass
                    self._estop = True
                    self._exit = True
                    return
                # 反馈异常（故障位 / 过温 / 位置越界 / 模式异常）同样急停
                # —— 与 jog.py 的看门狗保持一致的判据
                for mid, issues in self.arm.get_issues().items():
                    if issues:
                        self._warn("ID{} 反馈异常：{} → 急停".format(
                            mid, "；".join(issues)))
                        try:
                            self.arm.emergency_stop(verbose=False)
                        except Exception:  # noqa: BLE001
                            pass
                        self._estop = True
                        self._exit = True
                        return
                time.sleep(0.05)

        self._watchdog_thread = threading.Thread(
            target=_loop, name="teleop-watchdog", daemon=True)
        self._watchdog_thread.start()

    def _stop_watchdog(self):
        t = self._watchdog_thread
        self._watchdog_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    # ---- 单帧 ----
    def _tick(self, dt: float):
        st = self.pad.poll()
        if not st.connected:
            return
        self._handle_buttons(st)
        if self._exit or self._estop:
            return

        if self._compliant:
            return  # 柔顺模式：kp=0，不需要下发位置增量

        lx, ly = self.pad.left_stick(st)
        rx, ry = self.pad.right_stick(st)
        lt, rt = self.pad.triggers(st)

        # 摇杆向上（轴为负）→ 关节正向；故取负号
        axis_vals = {
            "left_y": -ly,
            "left_x": lx,
            "right_y": -ry,
            "right_x": rx,
        }
        # 扳机 → 夹爪（L2 张开 / R2 闭合）：当作按键，按住才动、松开即停
        grip_val = 0.0
        if lt >= TRIGGER_BTN_THRESHOLD:
            grip_val -= 1.0
        if rt >= TRIGGER_BTN_THRESHOLD:
            grip_val += 1.0

        factor = self.speed_factor
        for key, mid in AXIS_TO_JOINT.items():
            if mid not in self.ids:
                continue
            delta = axis_vals[key] * self.max_vel * factor * dt
            self._nudge(mid, delta)

        if self.gripper_id is not None and grip_val:
            self._nudge(self.gripper_id,
                        grip_val * self.gripper_vel * factor * dt)

        # 方向键：←→ ID5（腕部俯仰），↑↓ ID6（夹爪）
        self._handle_dpad(st, dt)

    def _nudge(self, mid: int, delta: float):
        """在当前目标上叠加增量（限幅器会做增量钳制与软限位）"""
        if abs(delta) < 1e-9:
            return
        cur = self.arm.get_target(mid)
        if cur is None:
            return
        self.arm.set_target(mid, cur + delta)

    # ---- 按键 ----
    def _edge(self, st, idx: int) -> bool:
        now = st.button(idx)
        prev = self._prev_buttons.get(idx, 0)
        return now == 1 and prev == 0

    def _handle_buttons(self, st):
        if self._edge(st, gp.BTN_CROSS):
            self._speed_idx = (self._speed_idx + 1) % len(SPEED_LEVELS)
            print("[遥操作] 速度档 → {}/{} [{}] ({:.0f} mm/s)".format(
                self._speed_idx + 1, len(SPEED_LEVELS), self.speed_name,
                self.max_vel * self.speed_factor * 1000))

        if self._edge(st, gp.BTN_CIRCLE):
            self._go_home()

        if self._edge(st, gp.BTN_TRIANGLE):
            self._toggle_compliant()

        if self._edge(st, gp.BTN_SHARE):
            self._emergency_stop()

        if self._edge(st, gp.BTN_OPTIONS):
            print("[遥操作] 收到退出请求")
            self._exit = True

        # 记录按键状态（仅保留关心的索引）
        for idx in (gp.BTN_CROSS, gp.BTN_CIRCLE, gp.BTN_TRIANGLE,
                    gp.BTN_SHARE, gp.BTN_OPTIONS):
            self._prev_buttons[idx] = st.button(idx)

    def _handle_dpad(self, st, dt: float):
        """
        方向键点动（按住持续移动，松开即停）。

        * ←→ → ID5（腕部俯仰），速度同 `--max-vel`
        * ↑↓ → ID6（夹爪开/闭），速度 `--gripper-vel`，需 `--gripper`
        """
        hx, hy = st.hat[0], st.hat[1]
        # 方向键状态变化时打印一行 —— 若按了方向键却什么都不打印，
        # 说明手柄没把方向键报成 hat/按键11~14（见 gamepad.py 的 hat 合成）
        if st.hat != self._prev_hat:
            self._prev_hat = st.hat
            print("[遥操作] 方向键 hat={} → ID5{:+.0f} / ID6{:+.0f}".format(
                st.hat, hx if HAT_TO_JOINT["hat_x"] in self.ids else 0,
                hy if self.gripper_id is not None else 0))
        factor = self.speed_factor
        if hx and HAT_TO_JOINT["hat_x"] in self.ids:
            self._nudge(HAT_TO_JOINT["hat_x"], hx * self.max_vel * factor * dt)
        if hy and self.gripper_id is not None:
            self._nudge(self.gripper_id,
                        -hy * self.gripper_vel * factor * dt)

    # ---- 退出回零 ----
    def prepare_exit_home(self, targets: dict, speed: float = 0.15) -> dict:
        """
        退出回零前的准备：抬高 kp 撑住重力、放宽位置窗口、限速。

        * **抬 kp**：手柄遥操作用 kp=30，在 q=0 姿态 ID3 会下垂约 0.2 rad
          （URDF 静态力矩 5.985 N·m ÷ 30），超过 `settle_tol` 会让回零判定失败；
          回零期改用 kp=60 / kd=2（与 `homing.py` 一致）。
        * **放宽窗口**：遥操作默认是「实测位置 ± --window」的**相对窗口**，
          目标 `m0` 通常落在窗口外，不放宽会被 `clamp_command()` 钳到边界 →
          回零永远到不了位。这里把窗口扩到恰好覆盖 [当前位置, 目标]（只放宽、
          不缩小），并标记为**绝对**（不再随参考系平移）。
        * **限速**：`max_step=0.01` + `max_vel=0.5` 会让回零跑到约 0.5 rad/s，
          必须按 `speed` 压下来。

        Returns:
            {mid: {"span": (旧lo, 旧hi) → (新lo, 新hi), "max_vel": 旧值}}
        """
        changed = {}
        for mid, tgt in sorted(targets.items()):
            try:
                lim = self.arm.limiter.limit_of(mid)
            except Exception:  # noqa: BLE001
                continue
            cur = self.arm.get_target(mid)
            if cur is None:
                continue
            old = (lim.pos_min, lim.pos_max, lim.max_vel)
            lim.pos_min = min(lim.pos_min, float(cur), float(tgt))
            lim.pos_max = max(lim.pos_max, float(cur), float(tgt))
            lim.relative_window = False
            lim.max_vel = float(speed)
            lim.max_step = min(lim.max_step, float(speed) * 0.02)
            self.arm.set_gains(mid, 60.0, 2.0)
            changed[int(mid)] = {"span": (old[:2], (lim.pos_min, lim.pos_max)),
                                 "max_vel": (old[2], lim.max_vel)}
        return changed

    def exit_home(self, targets: dict, speed: float = 0.15,
                  settle_tol: float = 0.15, hold_err: float = 0.35):
        """
        退出前缓慢回零（顺序远端→近端，复用 `homing.home_to` + 其看门狗）。

        Args:
            targets: {电机ID: 目标角（电机连续读数）}；空字典 / 已急停 → 直接跳过
            settle_tol: 到位判据（rad）。取 0.15 而非 homing 默认的 0.02 ——
                kp=60 下 ID3 在 q=0 仍有约 0.1 rad 的重力下垂

        Returns:
            `homing.home_to()` 的结果字典；被跳过时返回 None
        """
        if self._estop:
            print("[退出] 已急停，跳过回零（电机已失能）")
            return None
        if not targets:
            return None
        if self._compliant:            # 柔顺模式下 kp=0，先恢复正常增益
            self._toggle_compliant()

        changed = self.prepare_exit_home(targets, speed)
        for mid, ch in sorted(changed.items()):
            print("  [退出回零] ID{} 窗口 [{:+.3f},{:+.3f}] → [{:+.3f},{:+.3f}]，"
                  "限速 {:.2f} rad/s，kp=60".format(
                      mid, ch["span"][0][0], ch["span"][0][1],
                      ch["span"][1][0], ch["span"][1][1], ch["max_vel"][1]))
        print("  [退出回零] 顺序 {}，速度 {:.2f} rad/s".format(
            "→".join(str(m) for m in sorted(targets, reverse=True)), speed))
        res = homing.home_to(self.arm, targets, speed=speed,
                             settle_tol=settle_tol, hold_err=hold_err,
                             verbose=True)
        return res

    def _go_home(self):
        if not self._home:
            return
        print("[遥操作] 回起始位姿（由限幅器缓慢逼近）")
        for mid, pos in self._home.items():
            self.arm.set_target(mid, pos)

    def _toggle_compliant(self):
        """切换柔顺（可手拖）模式：kp=0 + 自适应 kd（+ 重力前馈）"""
        new_state = not self._compliant
        if new_state:
            if self.gravity is None or not self.gravity.available:
                print("[遥操作] 柔顺模式需要重力补偿（--gravity），已忽略")
                return
            fb = self.arm.get_feedback()
            for mid in self.ids:
                f = fb.get(mid)
                if f and f.get("position_rad") is not None:
                    self.arm.set_target(mid, f["position_rad"])
                    # ⚠️ 限幅器的「增量钳制」基准是**上一帧已下发的指令位置**，不是实测位置。
                    #    柔顺模式下 kp=0、机械臂被拖走而基准停在旧位姿，若不一起对齐，
                    #    恢复 kp 的那一帧误差可达 1 rad → 力矩瞬间打满（2026-09-24 真机反馈）。
                    self.arm.limiter.commit(mid, f["position_rad"])
                    self.arm.set_gains(mid, 0.0, 0.05)
            self.gravity.reset_smoothing()
            self.arm.set_torque_provider(self.gravity.make_provider(self.arm))
            self._compliant = True
            print(">>> 柔顺模式已开启：可手动拖动机械臂 <<<")
        else:
            # 恢复 kp 前先把目标对齐实测位置，避免猛冲
            fb = self.arm.get_feedback()
            for mid in self.ids:
                f = fb.get(mid)
                if f and f.get("position_rad") is not None:
                    self.arm.set_target(mid, f["position_rad"])
                    # 只对齐目标不够：增量基准也要 commit 成实测位置（见开启分支的说明）
                    self.arm.limiter.commit(mid, f["position_rad"])
                    self.arm.set_gains(mid, 30.0, 1.0)
            self.arm.set_torque_provider(None)
            self.gravity.reset_smoothing() if self.gravity else None
            self._compliant = False
            print(">>> 柔顺模式已关闭：恢复手柄控制 <<<")

    def _emergency_stop(self):
        print("\n!!! 急停 !!!")
        try:
            self.arm.emergency_stop(verbose=False)
        except Exception as exc:  # noqa: BLE001
            self._warn("急停异常：{}".format(exc))
        self._estop = True
        self._exit = True

    def _warn(self, msg: str):
        now = time.time()
        if now - self._last_warn > 0.5:
            print("[遥操作][警告] " + msg)
            self._last_warn = now


# --------------------------------------------------------------------------
# 无硬件演练（dry-run）
# --------------------------------------------------------------------------
def dry_run(args) -> int:
    """不接机械臂，只用假目标演示摇杆→关节增量的映射（可离线验证）"""
    print("=" * 68)
    print("  手柄映射演练（--dry-run，不接机械臂）")
    print("=" * 68)
    pad = gp.Ps4Gamepad(index=args.pad_index, deadzone=args.deadzone)
    with pad:
        print("  " + pad.info())
        print("  拨动摇杆 / 按方向键观察目标角变化；Options 退出。")
        print("  方向键 ←→ = ID5（腕部俯仰），↑↓ = ID6（夹爪）")
        print("-" * 68)
        targets = {mid: 0.0 for mid in list(ARM_JOINT_IDS) + [6]}
        speed_idx = 2
        prev = {}
        t_last = time.perf_counter()
        try:
            while True:
                st = pad.poll()
                now = time.perf_counter()
                dt = min(0.2, now - t_last)
                t_last = now

                # 按键边沿
                for idx, name in ((gp.BTN_CROSS, "×"), (gp.BTN_OPTIONS, "Options")):
                    cur = st.button(idx)
                    if cur == 1 and prev.get(idx, 0) == 0:
                        if idx == gp.BTN_CROSS:
                            speed_idx = (speed_idx + 1) % len(SPEED_LEVELS)
                            print("  速度档 → {} [{}]".format(
                                speed_idx + 1, SPEED_LEVELS[speed_idx][0]))
                        else:
                            print("  退出演练")
                            return 0
                    prev[idx] = cur

                lx, ly = pad.left_stick(st)
                rx, ry = pad.right_stick(st)
                lt, rt = pad.triggers(st)
                factor = SPEED_LEVELS[speed_idx][1]
                vals = {"left_y": -ly, "left_x": lx, "right_y": -ry, "right_x": rx}
                for key, mid in AXIS_TO_JOINT.items():
                    targets[mid] += vals[key] * args.max_vel * factor * dt
                # 扳机 → 夹爪（L2 张开 / R2 闭合，按住才动）
                if lt >= TRIGGER_BTN_THRESHOLD:
                    targets[6] += args.gripper_vel * factor * dt
                if rt >= TRIGGER_BTN_THRESHOLD:
                    targets[6] -= args.gripper_vel * factor * dt
                # 方向键：←→ ID5，↑↓ ID6（夹爪）
                hx, hy = st.hat[0], st.hat[1]
                targets[5] += hx * args.max_vel * factor * dt
                targets[6] += hy * args.gripper_vel * factor * dt

                line = "  " + " ".join(
                    "ID{}={:+.3f}".format(m, targets[m])
                    for m in sorted(targets))
                print(line + "   [{}]".format(SPEED_LEVELS[speed_idx][0]), end="\r")
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            print("\n  演练结束")
            return 0


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  teleop 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    check("速度档 5 档", len(SPEED_LEVELS) == 5, len(SPEED_LEVELS))
    check("速度档倍率递增",
          all(SPEED_LEVELS[i][1] < SPEED_LEVELS[i + 1][1] for i in range(4)),
          [s[1] for s in SPEED_LEVELS])
    check("倍率 ∈ (0,1]", all(0 < s[1] <= 1.0 for s in SPEED_LEVELS))
    check("映射覆盖 ID1-4", sorted(AXIS_TO_JOINT.values()) == [1, 2, 3, 4],
          AXIS_TO_JOINT)
    check("映射目标不重复", len(set(AXIS_TO_JOINT.values())) == 4)

    # ---- 限位构造：相对窗口 vs --abs-limits ----
    from arm_control.gravity import motor_limits_from_soft
    from arm_control.protocol import ARM_SOFT_LIMITS

    cur = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5, 6: 0.5}
    ids = [1, 2, 3, 4, 5, 6]
    rel = {l.mid: l for l in build_limits(cur, ids, parse_args([]))}
    check("默认相对窗口 = 当前 ± window",
          all(abs(rel[m].pos_min - (0.5 - 1.0)) < 1e-9
              and abs(rel[m].pos_max - (0.5 + 1.0)) < 1e-9 for m in ids))

    # --abs-limits 缺 motor_soft 必须拒绝：ARM_SOFT_LIMITS 是 URDF 空间的值，
    # 限位器比较的却是电机读数，直接套用会算错边界
    try:
        build_limits(cur, ids, parse_args(["--abs-limits"]))
        check("abs-limits 缺 mapping 时拒绝", False, "未抛 ValueError")
    except ValueError:
        check("abs-limits 缺 mapping 时拒绝", True)

    # 单位映射（sign=+1 / m0=0）时读数空间 == URDF 空间
    unit = {m: 1.0 for m in ids}
    zero = {m: 0.0 for m in ids}
    abs_map = {l.mid: l for l in
               build_limits(cur, ids, parse_args(["--abs-limits"]),
                            motor_limits_from_soft(unit, zero))}
    check("abs-limits：ID1~ID5 用绝对表（单位映射）",
          all((abs_map[m].pos_min, abs_map[m].pos_max) == ARM_SOFT_LIMITS[m]
              for m in range(1, 6)),
          str({m: (abs_map[m].pos_min, abs_map[m].pos_max) for m in range(1, 6)}))
    check("abs-limits：ID6（夹爪）仍用相对窗口",
          abs(abs_map[6].pos_min - (0.5 - 1.0)) < 1e-9
          and abs(abs_map[6].pos_max - (0.5 + 1.0)) < 1e-9)
    check("abs-limits：速度/力矩等其余限值不变",
          abs_map[2].max_vel == rel[2].max_vel
          and abs_map[2].max_torque == rel[2].max_torque)

    # 非单位映射：ID2 的 m0 = −1.4924 → 读数区间必须整体平移
    z2 = dict(zero)
    z2[2] = -1.4924
    conv = motor_limits_from_soft(unit, z2)
    check("abs-limits：ID2 按 m0 平移（不换算会撞硬限位）",
          abs(conv[2][0] - (ARM_SOFT_LIMITS[2][0] - 1.4924)) < 1e-6
          and abs(conv[2][1] - (ARM_SOFT_LIMITS[2][1] - 1.4924)) < 1e-6,
          conv[2])

    # 增量计算正确性（纯数学）
    from arm_control.safety import SafetyLimiter

    # ---- 起始姿态越界时的单向扩窗（真机首跑暴露）----
    class _WidenArm:
        def __init__(self, spans):
            self.limiter = SafetyLimiter([
                JointLimit(mid=m, name="widen", pos_min=lo, pos_max=hi,
                           max_step=0.02, max_vel=0.5, max_torque=3.0,
                           kp_max=60.0, kd_max=5.0, relative_window=False)
                for m, (lo, hi) in sorted(spans.items())
            ])
            self.cleared = 0

        def clear_issues(self):
            self.cleared += 1

    # 本机实测绝对窗口（URDF 表按 sign/m0 换算到电机读数空间）
    spans = {1: (-0.284, 4.456), 2: (-3.542, -0.792), 3: (3.839, 6.139),
             4: (0.451, 4.051), 5: (-0.749, 1.651)}
    w = _WidenArm(spans)
    ctrl_w = TeleopController(w, pad=None, max_vel=0.5, verbose=False)
    changed = ctrl_w.extend_to_include_motor({2: -0.002, 3: 3.152}, verbose=False)
    l2, l3 = w.limiter.limit_of(2), w.limiter.limit_of(3)
    check("扩窗：ID2 上限扩到当前读数", abs(l2.pos_max - (-0.002)) < 1e-9, l2.pos_max)
    check("扩窗：ID2 下限不动", abs(l2.pos_min - (-3.542)) < 1e-9)
    check("扩窗：ID3 下限扩到当前读数", abs(l3.pos_min - 3.152) < 1e-9, l3.pos_min)
    check("扩窗：ID3 上限不动", abs(l3.pos_max - 6.139) < 1e-9)
    check("扩窗：只含被越界的 2 个关节", sorted(c[0] for c in changed) == [2, 3])
    check("扩窗后仍标记为绝对窗口（不平移）", l2.relative_window is False)
    check("扩窗幂等（只放宽不缩小）",
          ctrl_w.extend_to_include_motor({2: -0.002, 3: 3.152}, verbose=False) == [])
    check("扩窗：盒内关节窗口不变",
          (w.limiter.limit_of(1).pos_min, w.limiter.limit_of(1).pos_max) == spans[1])

    # 相对窗口天然以当前姿态为中心 → 不扩
    rw = _WidenArm({2: (-0.5, 0.5)})
    rw.limiter.limit_of(2).relative_window = True
    ctrl_rw = TeleopController(rw, pad=None, max_vel=0.5, verbose=False)
    check("扩窗：相对窗口不动",
          ctrl_rw.extend_to_include_motor({2: 0.9}, verbose=False) == []
          and rw.limiter.limit_of(2).pos_max == 0.5)

    # 端到端：真 Arm + MockTransport，越界起始姿态扩窗后不再被判越界
    from arm_control.arm import Arm
    from arm_control.protocol import arm_params_map as _apm
    from arm_control.selftest_offline import MockTransport as _MT

    class _WrappedMock(_MT):
        """让 ID2 报告值落在绝对窗口之外（模拟折叠位）"""

        def read_param(self, mid, idx, timeout=0.3, **kw):
            from arm_control.protocol import ParamIndex
            i, val = super().read_param(mid, idx, timeout=timeout, **kw)
            if int(mid) == 2 and idx == ParamIndex.MECH_POS and val is not None:
                val = -0.002
            return i, val

    _pm = _apm()
    arm_w = Arm(_WrappedMock({2: -0.002}, _pm),
                build_limits({2: -0.002}, [2], parse_args(["--abs-limits"]),
                             motor_limits_from_soft({2: 1.0}, {2: -1.4924})),
                _pm, loop_hz=50.0)
    lim2 = arm_w.limiter.limit_of(2)
    check("端到端：起始姿态确实落在绝对窗口之外",
          not (lim2.pos_min <= -0.002 <= lim2.pos_max),
          (lim2.pos_min, lim2.pos_max))
    ctrl_w2 = TeleopController(arm_w, pad=None, ids=[2], max_vel=0.5, verbose=False)
    ctrl_w2.extend_to_include_motor({2: -0.002}, verbose=False)
    check("端到端：扩窗后窗口包含实测读数（看门狗不再判越界）",
          lim2.pos_min <= -0.002 <= lim2.pos_max,
          (lim2.pos_min, lim2.pos_max))

    class _FakeArm:
        def __init__(self):
            self.t = {m: 0.0 for m in list(ARM_JOINT_IDS) + [6]}
            self.gains = {}
            # 与 build_limits 的相对窗口同构：cur ± 1.0，relative_window=True
            self.limiter = SafetyLimiter([
                JointLimit(mid=m, name="fake", pos_min=-1.0, pos_max=1.0,
                           max_step=0.01, max_vel=0.5, max_torque=3.0,
                           kp_max=60.0, kd_max=5.0, relative_window=True)
                for m in list(ARM_JOINT_IDS) + [6]
            ])

        @property
        def heartbeat_age(self):
            return 0.0

        def get_target(self, mid):
            return self.t.get(mid)

        def set_target(self, mid, pos, kp=None, kd=None):
            self.t[mid] = pos

        def set_gains(self, mid, kp, kd):
            self.gains[mid] = (kp, kd)

        def get_feedback(self):
            return {m: {"position_rad": 0.0} for m in list(ARM_JOINT_IDS) + [6]}

        def emergency_stop(self, verbose=False):
            pass

    class _FakePad:
        def __init__(self, st):
            self._st = st
            self.deadzone = 0.12

        def poll(self):
            return self._st

        def left_stick(self, st):
            return (gp.apply_deadzone(st.axis(0), self.deadzone),
                    gp.apply_deadzone(st.axis(1), self.deadzone))

        def right_stick(self, st):
            return (gp.apply_deadzone(st.axis(2), self.deadzone),
                    gp.apply_deadzone(st.axis(3), self.deadzone))

        def triggers(self, st):
            return (gp.normalize_trigger(st.axis(4), self.deadzone),
                    gp.normalize_trigger(st.axis(5), self.deadzone))

    arm = _FakeArm()
    # 左摇杆推到底向上：轴1 = -1 → 关节1 正向
    st = gp.GamepadState(axes=[0.0, -1.0, 0.0, 0.0, -1.0, -1.0], buttons=[0] * 11, connected=True)
    pad = _FakePad(st)
    ctrl = TeleopController(arm, pad, max_vel=0.5, rate=50.0, verbose=False)
    ctrl._tick(0.1)  # dt=0.1
    # 期望：0.5 * 0.5(档2) * 0.1 = 0.025
    check("摇杆向上→ID1 正增量", abs(arm.t[1] - 0.025) < 1e-9, arm.t[1])
    check("其它关节不动",
          abs(arm.t[2]) < 1e-12 and abs(arm.t[3]) < 1e-12 and abs(arm.t[4]) < 1e-12,
          arm.t)

    # 死区内不应有增量
    arm2 = _FakeArm()
    st2 = gp.GamepadState(axes=[0.05, 0.05, 0.05, 0.05, -1.0, -1.0], buttons=[0] * 11, connected=True)
    ctrl2 = TeleopController(arm2, _FakePad(st2), max_vel=0.5, verbose=False)
    ctrl2._tick(0.1)
    check("死区内无增量", all(abs(v) < 1e-12 for v in arm2.t.values()), arm2.t)

    # R2 全按 → 夹爪闭合（ID6 正增量）；不再动 ID5
    arm3 = _FakeArm()
    st3 = gp.GamepadState(axes=[0.0, 0.0, 0.0, 0.0, -1.0, 1.0], buttons=[0] * 11, connected=True)
    ctrl3 = TeleopController(arm3, _FakePad(st3), gripper_id=6,
                             max_vel=0.5, verbose=False)
    ctrl3._tick(0.1)
    check("R2 → 夹爪闭合（ID6 正增量）",
          abs(arm3.t[6] - ctrl3.gripper_vel * ctrl3.speed_factor * .1) < 1e-9, arm3.t[6])
    check("R2 不再动 ID5", abs(arm3.t[5]) < 1e-12, arm3.t[5])

    # L2 全按 → 夹爪张开（ID6 负增量）
    arm4 = _FakeArm()
    st4 = gp.GamepadState(axes=[0.0, 0.0, 0.0, 0.0, 1.0, -1.0], buttons=[0] * 11, connected=True)
    ctrl4 = TeleopController(arm4, _FakePad(st4), gripper_id=6,
                             max_vel=0.5, verbose=False)
    ctrl4._tick(0.1)
    check("L2 → 夹爪张开（ID6 负增量）",
          abs(arm4.t[6] + ctrl4.gripper_vel * ctrl4.speed_factor * .1) < 1e-9, arm4.t[6])
    check("L2 不再动 ID5", abs(arm4.t[5]) < 1e-12, arm4.t[5])

    # 未启用夹爪（gripper_id=None）时扳机不动 ID6
    arm4b = _FakeArm()
    st4b = gp.GamepadState(axes=[0.0, 0.0, 0.0, 0.0, 1.0, 1.0], buttons=[0] * 11, connected=True)
    ctrl4b = TeleopController(arm4b, _FakePad(st4b), max_vel=0.5, verbose=False)
    ctrl4b._tick(0.1)
    check("未启用夹爪时 L2/R2 不动 ID6",
          abs(arm4b.t[6]) < 1e-12, arm4b.t[6])

    # 扳机未过半 → 不当作按下（半按不误动）
    arm4c = _FakeArm()
    st4c = gp.GamepadState(axes=[0.0, 0.0, 0.0, 0.0, -0.5, -0.5], buttons=[0] * 11, connected=True)
    ctrl4c = TeleopController(arm4c, _FakePad(st4c), gripper_id=6,
                              max_vel=0.5, verbose=False)
    ctrl4c._tick(0.1)
    check("扳机半按（<0.5）不动夹爪",
          abs(arm4c.t[6]) < 1e-12, arm4c.t[6])

    # 速度档切换（× 边沿）
    arm5 = _FakeArm()
    st5 = gp.GamepadState(axes=[0.0] * 6, buttons=[0] * 11, connected=True)
    ctrl5 = TeleopController(arm5, _FakePad(st5), verbose=False)
    before = ctrl5._speed_idx
    st5.buttons[gp.BTN_CROSS] = 1
    ctrl5._tick(0.01)
    check("× 切换速度档", ctrl5._speed_idx == (before + 1) % 5, ctrl5._speed_idx)
    # 持续按住不应重复切换
    idx_after = ctrl5._speed_idx
    ctrl5._tick(0.01)
    check("按住 × 不重复切换", ctrl5._speed_idx == idx_after, ctrl5._speed_idx)

    # Options 退出
    arm6 = _FakeArm()
    st6 = gp.GamepadState(axes=[0.0] * 6, buttons=[0] * 11, connected=True)
    ctrl6 = TeleopController(arm6, _FakePad(st6), verbose=False)
    st6.buttons[gp.BTN_OPTIONS] = 1
    ctrl6._tick(0.01)
    check("Options 触发退出", ctrl6.exit_requested)

    # Share 急停
    arm7 = _FakeArm()
    st7 = gp.GamepadState(axes=[0.0] * 6, buttons=[0] * 11, connected=True)
    ctrl7 = TeleopController(arm7, _FakePad(st7), verbose=False)
    st7.buttons[gp.BTN_SHARE] = 1
    ctrl7._tick(0.01)
    check("Share 触发急停并退出", ctrl7._estop and ctrl7.exit_requested)

    # 柔顺模式在无重力补偿时被拒绝
    arm8 = _FakeArm()
    st8 = gp.GamepadState(axes=[0.0] * 6, buttons=[0] * 11, connected=True)
    ctrl8 = TeleopController(arm8, _FakePad(st8), gravity=None, verbose=False)
    ctrl8._toggle_compliant()
    check("无重力补偿时拒绝柔顺模式", not ctrl8._compliant)

    # ---- 方向键映射：←→ ID5，↑↓ ID6 ----
    check("方向键映射 ←→ID5 / ↑↓ID6",
          HAT_TO_JOINT == {"hat_x": 5, "hat_y": 6}, HAT_TO_JOINT)

    def _dpad_arm(hat, ids=(1, 2, 3, 4, 5), gripper_id=None, **kw):
        a = _FakeArm()
        st = gp.GamepadState(axes=[0.0] * 6, buttons=[0] * 11,
                             hat=hat, connected=True)
        c = TeleopController(a, _FakePad(st), ids=list(ids),
                             gripper_id=gripper_id, max_vel=0.5,
                             gripper_vel=0.3, verbose=False, **kw)
        c._tick(0.1)
        return a, c

    a9, _ = _dpad_arm((-1, 0))
    check("方向键 ← → ID5 负增量", abs(a9.t[5] + 0.025) < 1e-9, a9.t[5])
    a10, _ = _dpad_arm((1, 0))
    check("方向键 → → ID5 正增量", abs(a10.t[5] - 0.025) < 1e-9, a10.t[5])
    check("方向键 ←→ 不影响 ID6", abs(a9.t[6]) < 1e-12 and abs(a10.t[6]) < 1e-12)

    a11, _ = _dpad_arm((0, 1), ids=(1, 2, 3, 4, 5, 6), gripper_id=6)
    check("方向键 ↑ → ID6 张开（负增量）",
          abs(a11.t[6] + 0.3 * 0.5 * 0.1) < 1e-9, a11.t[6])
    a12, _ = _dpad_arm((0, -1), ids=(1, 2, 3, 4, 5, 6), gripper_id=6)
    check("方向键 ↓ → ID6 闭合（正增量）", abs(a12.t[6] - 0.015) < 1e-9, a12.t[6])
    a13, _ = _dpad_arm((0, 1), ids=(1, 2, 3, 4, 5, 6), gripper_id=None)
    check("未启用夹爪（gripper_id=None）时 ↑↓ 不动 ID6",
          abs(a13.t[6]) < 1e-12, a13.t[6])
    check("方向键 ↑↓ 不影响 ID5", abs(a11.t[5]) < 1e-12 and abs(a12.t[5]) < 1e-12)

    # ---- 退出回零 ----
    check("急停后跳过回零（电机已失能）", ctrl7.exit_home({1: 0.0}) is None)
    check("空目标跳过回零", ctrl.exit_home({}) is None)

    a14, ctrl14 = _dpad_arm((0, 0))
    for m in (1, 2, 3, 4, 5):
        a14.t[m] = 0.6
    changed = ctrl14.prepare_exit_home({m: -1.4 for m in (1, 2, 3, 4, 5)},
                                       speed=0.15)
    l1 = a14.limiter.limit_of(1)
    check("回零窗口放宽到覆盖目标（原 [-1.0,1.0] → 下限 −1.4）",
          abs(l1.pos_min + 1.4) < 1e-9, l1.pos_min)
    check("回零窗口只放宽不缩小（上限保持 1.0）", abs(l1.pos_max - 1.0) < 1e-9,
          l1.pos_max)
    check("回零窗口标记为绝对（不再随参考系平移）", l1.relative_window is False)
    check("回零限速 = 0.15 rad/s（否则 max_step 会跑到 0.5）",
          abs(l1.max_vel - 0.15) < 1e-9, l1.max_vel)
    check("回零单帧增量随之收紧", l1.max_step <= 0.15 * 0.02 + 1e-12, l1.max_step)
    check("回零抬高 kp=60 / kd=2（撑住 ID3 重力下垂）",
          a14.gains.get(1) == (60.0, 2.0), a14.gains.get(1))
    check("prepare_exit_home 报告 5 个关节的改动明细", len(changed) == 5, len(changed))

    # 目标位姿换算
    class _FakeCtrl:
        ids = [1, 2, 3, 4, 5]

        @property
        def home_pose(self):
            return {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5}

    class _A:
        exit_home_pose = "zero"

    tgt = exit_home_targets(_A(), _FakeCtrl(),
                            {"m0": {"1": 2.7556, "2": -1.4924, "3": 4.2386,
                                    "4": 1.7513, "5": 0.4508}})
    check("退出回零 zero：目标 = m0（不是 0）",
          abs(tgt[2] + 1.4924) < 1e-9 and abs(tgt[1] - 2.7556) < 1e-9, tgt)
    _A.exit_home_pose = "start"
    tgt = exit_home_targets(_A(), _FakeCtrl(), {"m0": {"1": 9.9}})
    check("退出回零 start：目标 = 起始位姿",
          tgt == {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5}, tgt)
    _A.exit_home_pose = "zero"
    tgt = exit_home_targets(_A(), _FakeCtrl(), None)
    check("退出回零 zero 但无 mapping：退化为起始位姿（不猜零位）",
          tgt == {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5}, tgt)

    # ---- 退出回零端到端（真实 Arm + 真实限幅器 + MockTransport）----
    # 起始 0.6，窗口只有 ±0.3 → 目标 0.0 在窗口外，只有窗口被放宽才可能到位
    from arm_control.arm import Arm
    from arm_control.protocol import arm_params_map
    from arm_control.selftest_offline import MockTransport

    params_map = arm_params_map()
    start = {m: 0.6 for m in range(1, 6)}
    mock = MockTransport(start, params_map)
    arm15 = Arm(mock, build_limits(start, [1, 2, 3, 4, 5],
                                   parse_args(["--window", "0.3"])),
                params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm15.enable(kp=30.0, kd=1.0, settle=0.3, verbose=False)
    ctrl15 = TeleopController(arm15, _FakePad(gp.GamepadState(connected=True)),
                              ids=[1, 2, 3, 4, 5], max_vel=0.5, verbose=False)
    ctrl15.setup()
    res15 = ctrl15.exit_home({m: 0.0 for m in range(1, 6)},
                             speed=1.0, settle_tol=0.1)
    check("端到端：退出回零成功（含窗口放宽 + homing 看门狗）",
          res15 is not None and res15["ok"],
          "{} / {}".format(res15 and res15["reason"], res15 and res15["watchdog"]))
    check("端到端：目标在 ±0.3 窗口外仍到位（证明窗口确实被放宽）",
          all(abs(mock.positions[m]) < 0.1 for m in range(1, 6)),
          " ".join("ID{}={:+.3f}".format(m, mock.positions[m]) for m in range(1, 6)))
    arm15.disable(verbose=False)

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def exit_home_targets(args, ctrl, mapping):
    """
    计算退出回零的电机目标角（**电机连续读数**口径）。

    * `--exit-home-pose zero`：URDF q=0 ⇒ 电机读数 `m = m0 + sign×0 = m0`。
      **必须给 `--mapping`** —— 没有 m0 就不知道真零位在哪（本机 ID2 的
      m0 = −1.4924，若按 `m=0` 回零会偏 1.49 rad）。缺 mapping 时退化为
      回起始位姿并告警，而不是猜一个零位。
    * `--exit-home-pose start`：起始位姿（`ctrl.home_pose`），一定可达。
    """
    if args.exit_home_pose == "zero" and mapping:
        m0 = mapping.get("m0") or {}
        out = {int(m): float(v) for m, v in m0.items()}
        missing = [m for m in ctrl.ids if m in ARM_JOINT_IDS and m not in out]
        if missing:
            print("[退出回零] ⚠ 映射缺 ID{} 的 m0，这些关节不参与回零".format(missing))
        if out:
            return out
        print("[退出回零] ⚠ 映射里没有 m0，退化为回起始位姿")
    elif args.exit_home_pose == "zero":
        print("[退出回零] ⚠ 未给 --mapping，无法确定真零位（q=0 ⇒ m = m0）；"
              "退化为回起始位姿。要回零请加 --mapping")
    return ctrl.home_pose


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="手柄命令行遥操作（PS4 蓝牙 → 关节空间点动）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.teleop --dry-run
  python -m arm_control.teleop --port COM10
  python -m arm_control.teleop --port COM10 --gravity --gripper
  python -m arm_control.teleop --selftest
""",
    )
    p.add_argument("--port", default=None, help="串口名（如 COM10）")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率")
    p.add_argument("--ids", default="1-5", help="受控关节（默认 1-5）")
    p.add_argument("--gripper", action="store_true",
                   help="启用夹爪（ID6）：L2 张开 / R2 闭合、方向键 ↑↓ 开/闭；"
                        "默认关闭。开启时 ID6 会自动加入受控关节（限位器必须知道它）")
    p.add_argument("--gravity", action="store_true", help="挂载重力补偿（推荐）")
    p.add_argument("--mapping", default=None,
                   help="sign_identify --solve --out 的辨识结果 JSON（sign + 零位 m0 + 幅度 α）。"
                        "**真机强烈建议带上**；不带则用占位映射（方向/姿态/幅度都可能错）")
    p.add_argument("--ratio", type=float, default=1.0,
                   help="前馈力矩总缩放（1.0=全补偿；首次真机可从 0.3 起逐步加）")
    p.add_argument("--max-vel", type=float, default=0.5,
                   help="摇杆推到底的关节速度 rad/s（默认 0.5）")
    p.add_argument("--gripper-vel", type=float, default=DEFAULT_GRIPPER_VEL,
                   help="夹爪点动速度 rad/s（L2/R2 与方向键 ↑↓，默认 {:.2f}）".format(
                       DEFAULT_GRIPPER_VEL))
    p.add_argument("--window", type=float, default=1.0,
                   help="相对起始位置的活动窗口 ±rad（默认 1.0）")
    p.add_argument("--abs-limits", action="store_true",
                   help="表内关节（ID1~ID5）改用绝对软限位表 ARM_SOFT_LIMITS；"
                        "**必须同时给 --mapping**（该表是 URDF 空间的值，"
                        "需用 sign/m0 换算到电机读数空间）")
    p.add_argument("--deadzone", type=float, default=0.12, help="摇杆死区")
    p.add_argument("--exit-home-pose", choices=("zero", "start"), default="zero",
                   help="退出回零的目标位姿：zero=URDF q=0（＝电机读数 m0，需 --mapping）；"
                        "start=起始位姿。默认 zero")
    p.add_argument("--exit-home-speed", type=float, default=0.15,
                   help="退出回零速度 rad/s（默认 0.15，与 homing.py 一致）")
    p.add_argument("--no-exit-home", action="store_true",
                   help="退出时不回零，直接失能（臂会就地因重力下坠）")
    p.add_argument("--rate", type=float, default=50.0, help="输入处理频率 Hz")
    p.add_argument("--pad-index", type=int, default=0, help="手柄索引")
    p.add_argument("--dry-run", action="store_true", help="无硬件演练映射")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.dry_run:
        if not gp.PYGAME_AVAILABLE:
            print("未安装 pygame，请执行: pip install pygame")
            return 2
        try:
            return dry_run(args)
        except gp.GamepadError as exc:
            print(exc)
            return 2

    # ---- 真机模式 ----
    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2
    if not gp.PYGAME_AVAILABLE:
        print("未安装 pygame，请执行: pip install pygame")
        return 2

    from arm_control.bus_quality_test import parse_ids
    from arm_control.arm import Arm

    ids = parse_ids(args.ids)
    # 夹爪（ID6）不在 ARM_SOFT_LIMITS 内，必须显式加入受控关节，
    # 否则 limiter 不认识它 → arm.set_target(6, ...) 抛 SafetyViolation，
    # 方向键 ↑↓ 会静默失效（每次都被 _tick 的 except 吞掉）。
    if args.gripper and 6 not in ids:
        ids = sorted(ids + [6])
    port = args.port
    if port is None:
        print("自动扫描串口 ...")
        found, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if found is None:
            print("未找到可通信的串口。")
            return 2
        port = found
        print("已选中: {}".format(port))

    # 先只读读位置 → 构造窗口限位
    probe = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    probe.open()
    from arm_control.protocol import ParamIndex
    cur = {}
    for mid in ids:
        _i, val = probe.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
        cur[mid] = val
    probe.close()
    missing = [m for m in ids if cur.get(m) is None]
    if missing:
        print("ID{} 无响应，中止".format(missing))
        return 2

    # 映射（sign/m0/α）先校验：绝对限位与重力补偿都要用它；映射不合格就不开串口
    mp = None
    if args.mapping:
        try:
            mp = load_mapping(args.mapping, require_solvable=True)
        except GravityError as exc:
            print("✗ 映射不可用，已中止：{}".format(exc))
            return 2
    motor_soft = None
    if args.abs_limits:
        if mp is None:
            print("✗ --abs-limits 需要 --mapping：ARM_SOFT_LIMITS 是 **URDF 关节角 q** 的约束，")
            print("  而限位器比较的是**电机读数 m**（差 m = m0 + sign×q）。")
            print("  直接套用会算错边界（本机 ID2 会多出约 1.49 rad → 撞硬限位）。")
            return 2
        motor_soft = motor_limits_from_soft(mp["sign"], mp["m0"])
        print("  [绝对限位] 已按 sign/m0 换算到电机读数空间：{}".format(
            {m: tuple(round(v, 3) for v in motor_soft[m]) for m in sorted(motor_soft)}))

    limits = build_limits(cur, ids, args, motor_soft)

    # 重力映射先校验，避免开了串口又中途退出（占口/半初始化）
    gravity = None
    if args.gravity:
        if mp is not None:
            gravity = GravityCompensator(joint_signs=mp["sign"], zero_offset=mp["m0"],
                                         tau_scale=mp["scale"], ratio=args.ratio)
            print("  [重力补偿] 映射来源 {}（关键关节 ID[2,3,5] 全部可信；总比例 {:.2f}）"
                  .format(args.mapping, args.ratio))
        else:
            gravity = GravityCompensator(ratio=args.ratio)

    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    tr.open()
    arm = Arm(tr, limits, arm_params_map(), loop_hz=100.0)

    pad = gp.Ps4Gamepad(index=args.pad_index, deadzone=args.deadzone)
    ctrl = None
    try:
        pad.open()
        print("  " + pad.info())

        print("\n" + "!" * 68)
        print("  即将使能机械臂并接管手柄控制。")
        print("  请确认：机械臂已被支撑好、周围无人、零位已标定。")
        print("!" * 68)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0

        arm.enable(kp=30.0, kd=1.0)
        if 6 in ids:
            # 夹爪用柔和增益（kp=8/kd=0.5），别用遥操作的 kp=30 去硬夹
            arm.set_gains(6, 8.0, 0.5)
        if gravity is not None:
            print(gravity.info())
            gravity.attach(arm)

        ctrl = TeleopController(
            arm=arm, pad=pad, ids=ids,
            gripper_id=6 if args.gripper else None,
            max_vel=args.max_vel, gripper_vel=args.gripper_vel,
            deadzone=args.deadzone,
            rate=args.rate, gravity=gravity,
        )
        ctrl.setup()
        print("\n  控制已就绪：[{}]  松手即停，Share=急停，Options=退出".format(
            ctrl.speed_name))
        ctrl.run()
        return 0
    except gp.GamepadError as exc:
        print(exc)
        return 2
    except KeyboardInterrupt:
        print("\n中断")
        return 1
    finally:
        try:
            pad.close()
        except Exception:  # noqa: BLE001
            pass
        # ---- 退出回零（必须在失能之前）----
        if ctrl is not None and not args.no_exit_home:
            print("\n" + "=" * 68)
            print("  退出回零：目标 {}，速度 {:.2f} rad/s".format(
                "URDF q=0" if args.exit_home_pose == "zero" else "起始位姿",
                args.exit_home_speed))
            print("=" * 68)
            try:
                res = ctrl.exit_home(exit_home_targets(args, ctrl, mp),
                                     speed=args.exit_home_speed)
                if res is not None:
                    print("  [退出回零] {}".format(
                        "完成" if res["ok"] else "未完成：{}".format(res["reason"])))
            except Exception as exc:  # noqa: BLE001
                print("  [退出回零] 异常，直接失能：{}".format(exc))
        try:
            arm.disable()
        except Exception:  # noqa: BLE001
            pass
        tr.close()
        print("[退出] 已失能并关闭串口（机械臂会因重力下坠，请托住）")


if __name__ == "__main__":
    raise SystemExit(main())
