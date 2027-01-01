# -*- coding: utf-8 -*-
"""
DeepArm 的 LeRobot `Robot` 实现 —— **Route B（官方 HIL-SERL：笛卡尔动作 + IK）**

角色
----
本适配器是 HIL-SERL 流水线里的**末端执行器（关节目标下发器）**：

    env 观测 ──(`.pos` = URDF 关节角、度)──> 处理器（FK → EE 位姿）
    策略/手柄 ─> delta 动作 ─> 处理器（IK，度空间）─> 关节目标 `.pos`（度）
    ─> `send_action()` ─>（换算回电机读数 rad）─> arm_web `/ws` ─> 电机

* `robot.bus.motors`：键顺序 = ``["first_joint", …, "fifth_joint", "gripper"]``
  （HIL-SERL 直接读它来定动作/观测维度顺序，见 `gym_manipulator.py`）；
  提供 `sync_read("Present_Position")` / `sync_write("Goal_Position", dict)`。
* `robot.get_observation()`：``{"<关节名>.pos": q_urdf_度, …, "<相机名>": 图像}``
  （相机键是**裸名** `wrist` / `global`，`RobotEnv` 会把它们收进 `"pixels"`）。
* `robot.send_action()`：入参 ``{"<关节名>.pos": q_urdf_度}``，本适配器换算回
  **电机读数（rad）** 再下发，因此 arm_web 的 `SafetyLimiter` 语义完全不变。

安全（两道闸）
-------------
1. **本适配器**：先夹到 `.pos` 软限位（= `ARM_MOTOR_LIMITS` 经 sign/m0 换算、两侧
   −`CART_SOFT_MARGIN`，与 IK 求解器**同源**），再按 `max_delta`（0.02 rad/帧，
   夹爪 ×4）对**上一帧已下发目标**做增量钳制 —— 与 arm_web `clamp_command` 同口径，
   这样 HIL-SERL 每帧的关节目标**本身就在安全斜坡内**，arm_web 无需二次钳制。
2. **arm_web `SafetyLimiter`**：最后一道后备闸（软限位→增量→速度→力矩→增益）。
   事后比对「我们发的目标」与 `state.target`，不一致即说明被静默钳制 → 抛
   `DeepArmSafetyError`（保护 off-policy 假设）。

后端
----
* `backend="ws"` —— 走 arm_web `/ws`（真机 / arm_web 仿真均可），串口唯一属主仍是 arm_web。
* `backend="sim"` —— 同进程运行 MuJoCo（无串口、无 FastAPI）。

关于「IK 不准确」
-----------------
`m0` 零点偏差只影响 IK 的**绝对笛卡尔定位**；HIL-SERL 是闭环（观测走 FK、奖励走像素），
只要 FK/IK 用**同一张 sign/m0 成对换回**（本适配器两侧都走 `JointUnits`）即互为逆，
绝对偏差被闭环吸收。详见计划文档。
"""

from __future__ import annotations

import io
import math
import time
from collections import OrderedDict

import numpy as np
from PIL import Image

from lerobot.robots.robot import Robot

from .config_deeparm import DeepArmConfig
from .deeparm_limits import (
    JOINT_MOTOR_IDS,
    JOINT_NAMES,
    JointUnits,
    build_rl_limits,
    urdf_soft_limits_deg,
)
from .ws_client import DeepArmWsClient, DeepArmWsError, fetch_camera


class DeepArmError(RuntimeError):
    """适配器层错误（未连接 / 取帧失败 / 状态过期）"""


class DeepArmSafetyError(DeepArmError):
    """安全相关错误（未使能 / 服务端钳制 / 有故障位）——应结束 episode 而非继续训练"""


# --------------------------------------------------------------------------
# bus 兼容层（HIL-SERL 只读 bus.motors 的键序 + sync_read/sync_write）
# --------------------------------------------------------------------------
class _PlaceholderMotor:
    """`bus.motors` 的占位值。HIL-SERL 只用到**键名与顺序**，值仅需带 `id` 供人工排查。"""

    __slots__ = ("name", "id")

    def __init__(self, name: str, mid: int):
        self.name = name
        self.id = int(mid)

    def __repr__(self) -> str:  # pragma: no cover - 仅调试
        return "_PlaceholderMotor({!r}, id={})".format(self.name, self.id)


class DeepArmBus:
    """
    复刻 lerobot `MotorsBus` 的一小部分接口（不碰串口，全部转发给 `DeepArm`）。

    * `motors`：``OrderedDict{关节名: _PlaceholderMotor}``，键顺序 = HIL-SERL 维度顺序；
    * `sync_read("Present_Position")` → ``{关节名: q_urdf_度}``；
    * `sync_write("Goal_Position", {关节名: q_urdf_度})`` → 走 `send_action` 同一路径。
    """

    def __init__(self, robot: "DeepArm"):
        self.robot = robot
        self.motors = OrderedDict(
            (name, _PlaceholderMotor(name, mid))
            for name, mid in zip(JOINT_NAMES, JOINT_MOTOR_IDS)
        )

    def sync_read(self, data_name: str, motor_names=None) -> dict:
        if data_name != "Present_Position":
            raise NotImplementedError(
                "DeepArmBus 只支持 sync_read('Present_Position')，收到 {!r}".format(data_name))
        present = self.robot.present_positions_deg()
        names = list(self.motors) if motor_names is None else list(motor_names)
        return {name: float(present[name]) for name in names}

    def sync_write(self, data_name: str, values: dict) -> None:
        if data_name != "Goal_Position":
            raise NotImplementedError(
                "DeepArmBus 只支持 sync_write('Goal_Position')，收到 {!r}".format(data_name))
        # 复位路径专用：上游 `reset_follower_position` 以 15ms 连发 50 个插值点，
        # 必然超出 arm_web 的速率限幅（每帧 min(max_step, max_vel×dt)），服务端钳制
        # 属合法速率滞后，故此处 `verify=False` 关掉交叉校验（学习循环仍会校验）。
        self.robot.send_action(
            {"{}.pos".format(k): v for k, v in values.items()}, verify=False)


# --------------------------------------------------------------------------
# 后端抽象
# --------------------------------------------------------------------------
class _Backend:
    """两个后端（ws / sim）的统一接口。`state()` 返回与 arm_web `snapshot()` 同构的 dict。"""

    is_connected = False

    def connect(self, **kwargs):  # pragma: no cover - 抽象
        raise NotImplementedError

    def close(self):  # pragma: no cover - 抽象
        raise NotImplementedError

    def state(self) -> dict:  # pragma: no cover - 抽象
        raise NotImplementedError

    def set_targets(self, targets: dict):  # pragma: no cover - 抽象
        raise NotImplementedError

    def enable(self, kp: float, kd: float, window: float):  # pragma: no cover
        raise NotImplementedError

    def set_gains(self, kp: float, kd: float):  # pragma: no cover
        raise NotImplementedError

    def set_window(self, window: float):  # pragma: no cover
        raise NotImplementedError

    def disable(self):  # pragma: no cover
        raise NotImplementedError

    def estop(self):  # pragma: no cover
        raise NotImplementedError

    def camera(self, cam: str) -> bytes:  # pragma: no cover
        raise NotImplementedError


class _WsBackend(_Backend):
    """走 arm_web `/ws`。串口唯一属主仍是 arm_web 进程，本类绝不碰串口。"""

    def __init__(self, config: DeepArmConfig):
        self.config = config
        self.client = None
        self.is_connected = False

    def connect(self, wait_state: float = 5.0):
        self.client = DeepArmWsClient(self.config.ws_url, connect_timeout=5.0)
        self.client.connect(wait_state=wait_state)
        self.is_connected = True

    def close(self):
        if self.client is not None:
            self.client.close()
        self.client = None
        self.is_connected = False

    def state(self) -> dict:
        snap = self.client.latest() if self.client is not None else None
        if snap is None:
            raise DeepArmError("尚未收到任何 state 帧（arm_web 未连接或未推送）")
        return snap

    def state_age(self) -> float:
        return self.client.age() if self.client is not None else float("inf")

    def set_targets(self, targets: dict):
        try:
            result = self.client.request_targets(targets)
        except DeepArmWsError as exc:
            raise DeepArmSafetyError(str(exc)) from exc
        if result.get("accepted") is not True:
            raise DeepArmSafetyError("[{}] 关节批量目标未获受理（ID={}）".format(
                result.get("code", "UNKNOWN"), result.get("joint_id")))

    def enable(self, kp, kd, window):
        self.client.send({"type": "enable", "kp": float(kp), "kd": float(kd),
                          "window": float(window)})

    def set_gains(self, kp, kd):
        self.client.send({"type": "set_gains", "kp": float(kp), "kd": float(kd)})

    def set_window(self, window):
        self.client.send({"type": "set_window", "window": float(window)})

    def disable(self):
        self.client.send({"type": "disable"})

    def estop(self):
        self.client.send({"type": "estop"})

    def camera(self, cam: str) -> bytes:
        return fetch_camera(self.config.cam_url, cam)


class _SimBackend(_Backend):
    """
    同进程运行机械臂仿真。相机由 arm_web 的 HTTP 接口单独提供。
    """

    def __init__(self, config: DeepArmConfig, limits, units, loop_hz: float = 100.0):
        self.config = config
        self._limits = limits
        self._loop_hz = float(loop_hz)
        self._units = units
        self.sim = None
        self.is_connected = False

    def connect(self, settle: float = 0.5, **kwargs):
        from arm_control.mujoco_arm import create_sim_arm
        mapping = {mid: (self._units.sign[mid], self._units.m0[mid]) for mid in self.config.arm_ids}
        self.sim = create_sim_arm(self._limits, loop_hz=self._loop_hz, motor_mapping=mapping)
        for mid in self.sim.ids:
            lim = self.sim.limiter.limit_of(mid)
            self.sim.preset(lim.mid, 0.5 * (lim.pos_min + lim.pos_max))
        self._settle = float(settle)
        self.is_connected = True

    def close(self):
        if self.sim is not None:
            try:
                self.sim.disable()
            except Exception:  # noqa: BLE001
                pass
        self.sim = None
        self.is_connected = False

    def _ids(self):
        return [*self.config.arm_ids, self.config.gripper_id]

    def state(self) -> dict:
        sim = self.sim
        ids = self._ids()
        pos = sim.read_positions(ids)
        joints = []
        gripper = None
        for mid in ids:
            fb = sim.get_feedback(mid) or {}
            lim = sim.limiter.limit_of(mid)
            entry = {
                "id": mid,
                "pos": fb.get("position_rad", pos.get(mid)),
                "vel": fb.get("velocity_rad_s"),
                "torque": fb.get("torque_nm"),
                "temp": fb.get("temperature_c"),
                "target": sim.get_target(mid),
                "lo": lim.pos_min,
                "hi": lim.pos_max,
                "issues": list(sim.get_issues(mid) or []),
                "faults": list(fb.get("faults") or []),
            }
            if mid == self.config.gripper_id:
                gripper = entry
            else:
                joints.append(entry)
        return {
            "type": "state",
            "connected": True,
            "mode": "sim",
            "enabled": bool(sim.is_enabled),
            "joints": joints,
            "gripper": gripper,
            "push": {"age": 0.0},
            "errors": list(sim.get_errors() or []),
        }

    def state_age(self) -> float:
        return 0.0

    def set_targets(self, targets: dict):
        from arm_control.capabilities import submit_joint_command

        receipt = submit_joint_command(self.sim, targets.items())
        if not receipt['accepted']:
            raise DeepArmSafetyError('[{}] 关节批量目标未获受理（ID={}）'.format(
                receipt['code'], receipt.get('joint_id')))

    def enable(self, kp, kd, window):
        self.sim.enable(self._ids(), kp=float(kp), kd=float(kd), settle=self._settle,
                        verbose=False)

    def set_gains(self, kp, kd):
        for mid in self._ids():
            self.sim.set_gains(mid, float(kp), float(kd))

    def set_window(self, window):
        pass  # sim 后端用绝对行程，无窗口概念

    def disable(self):
        self.sim.disable()

    def estop(self):
        self.sim.emergency_stop(verbose=False)

    def camera(self, cam: str) -> bytes:
        # 仿真后端本身不提供相机；若 arm_web 在跑则仍可 HTTP 取帧
        return fetch_camera(self.config.cam_url, cam)


# --------------------------------------------------------------------------
# Robot
# --------------------------------------------------------------------------
class DeepArm(Robot):
    """
    DeepArm 六轴臂的 LeRobot 适配器（Route B：观测/动作 `.pos` = URDF 关节角，度）。

    典型用法::

        cfg = DeepArmConfig(backend="ws", id="deeparm", enable_on_connect=True)
        robot = make_robot_from_config(cfg)   # 或 DeepArm(cfg)
        robot.connect()                       # ⚠️ enable_on_connect=True 时会上电
        obs = robot.get_observation()          # {"first_joint.pos": 12.3, ..., "wrist": img}
        robot.send_action({"first_joint.pos": obs["first_joint.pos"] + 1.0, ...})
        robot.disable()                        # ⚠️ 之后因重力下坠
    """

    config_class = DeepArmConfig
    name = "deeparm"
    #: 由 arm_web 侧持续保持最后目标（见 arm_web.stream_loop），本适配器不额外实现保持
    supports_position_hold = True

    def __init__(self, config: DeepArmConfig):
        super().__init__(config)
        self.config = config

        #: 电机读数(rad) ↔ `.pos`(URDF 关节角, 度)
        self._units = JointUnits(config.sign_mapping_path)
        #: 电机侧限值（唯一真源 `ARM_MOTOR_LIMITS`）
        self._limits = build_rl_limits(list(JOINT_MOTOR_IDS))
        self._motor_bounds = {lim.mid: (lim.pos_min, lim.pos_max) for lim in self._limits}
        self._max_step = {lim.mid: lim.max_step for lim in self._limits}
        self._motor_ids = list(JOINT_MOTOR_IDS)
        #: `.pos`（度）软限位 —— 与 IK 求解器/arm_web 同源
        self._q_bounds = urdf_soft_limits_deg(self._units)

        if config.backend == "sim":
            self._backend = _SimBackend(config, self._limits, self._units)
        elif config.backend == "ws":
            self._backend = _WsBackend(config)
        else:
            raise ValueError(
                "未知 backend={!r}（可选 'ws' | 'sim'）".format(config.backend))

        #: HIL-SERL 兼容层（`RobotEnv` / `make_processors` 读它）
        self.bus = DeepArmBus(self)
        #: `RobotEnv` 用 `robot.cameras.keys()` 决定图像观测键（裸名：wrist / global）
        self.cameras = dict(config.cameras)

        #: 上一帧下发的**电机读数**目标 {mid: pos}，用于增量钳制与事后比对服务端钳制
        self._last_sent: dict | None = None

    # ------------------------------------------------------------------
    # LeRobot 必需接口
    # ------------------------------------------------------------------
    @property
    def observation_features(self) -> dict:
        """结构须与 `get_observation()` 一致：`<关节名>.pos`（度）+ 裸相机键。"""
        f = {"{}.pos".format(name): float for name in JOINT_NAMES}
        w, h = self.config.image_size
        for cam in self.config.cameras:
            f[cam] = (h, w, 3)
        return f

    @property
    def action_features(self) -> dict:
        """结构须与 `send_action()` 入参一致：`<关节名>.pos`（度）。"""
        return {"{}.pos".format(name): float for name in JOINT_NAMES}

    @property
    def is_connected(self) -> bool:
        return bool(self._backend.is_connected)

    @property
    def is_calibrated(self) -> bool:
        """本机零位由厂家在电机侧定义，换算用**唯一真源** `sign_mapping.json` → 恒为 True。"""
        return True

    def calibrate(self) -> None:
        """无需现场标定：`.pos` ↔ 电机读数的换算集中在 `JointUnits`（sign/m0 唯一真源）。"""
        return None

    def configure(self) -> None:
        """下发增益与探索窗口（**不使能**）。"""
        if not self.is_connected:
            raise DeepArmError("configure() 前须先 connect()")
        self._backend.set_gains(self.config.kp, self.config.kd)
        self._backend.set_window(self.config.window)

    def connect(self, calibrate: bool = True) -> None:
        """
        建立通信。默认**不使能**；`config.enable_on_connect=True` 时自动 `enable()`。

        ⚠️ `enable_on_connect=True`（HIL-SERL 必须）= 关节上电、臂会上电保持/运动。
           调用前必须已支撑好机械臂、周围无人。
        """
        self._backend.connect()
        if calibrate:
            self.calibrate()
        if self.config.enable_on_connect:
            self.enable()

    def disconnect(self) -> None:
        """
        断开通信。

        ⚠️ **不会失能**：arm_web 侧仍保持最后目标（臂保持位姿）。断电前请先支撑机械臂，
           再手动调用 `disable()`。
        """
        self._backend.close()
        self._last_sent = None

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------
    def get_observation(self) -> dict:
        state = self._check_state()
        by_id = {j["id"]: j for j in state.get("joints", [])}
        grip = state.get("gripper") or {}

        self._verify_no_clip(by_id, grip)

        obs = {}
        for name, mid in zip(JOINT_NAMES, self._motor_ids):
            obs["{}.pos".format(name)] = self._units.to_deg(name, self._present_of(by_id, grip, mid))

        for cam in self.config.cameras:
            obs[cam] = self._frame(cam)
        return obs

    def present_positions_deg(self) -> dict:
        """``{关节名: `.pos`(URDF 关节角, 度)}`` —— 供 `bus.sync_read("Present_Position")`。"""
        state = self._check_state()
        by_id = {j["id"]: j for j in state.get("joints", [])}
        grip = state.get("gripper") or {}
        return {
            name: float(self._units.to_deg(name, self._present_of(by_id, grip, mid)))
            for name, mid in zip(JOINT_NAMES, self._motor_ids)
        }

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------
    def send_action(self, action: dict, *, verify: bool = True) -> dict:
        """
        入参 ``{"<关节名>.pos": 度}``；缺省键 = 保持当前实测。

        处理顺序（与 arm_web `clamp_command` 同口径）：
          1) 夹到 `.pos` 软限位（度，与 IK 求解器同源）；
          2) 增量钳制 —— 相对**上一帧已下发目标**，上限 `max_delta`（电机读数 rad）；
          3) 夹到电机硬行程（后备）；
          4) 换算回电机读数（rad）下发。

        ``verify=False``：跳过 `_verify_no_clip` 交叉校验。仅供**复位路径**
        （上游 `reset_follower_position` 以 15ms 连发 50 个插值点）使用 —— 那种
        连发必然超出 arm_web 的速率限幅（每帧 `min(max_step, max_vel×dt)`），
        服务端钳制属**合法速率滞后**，不是「两侧限值口径不一致」。
        """
        state = self._check_state()
        by_id = {j["id"]: j for j in state.get("joints", [])}
        grip = state.get("gripper") or {}
        present_m = {mid: self._present_of(by_id, grip, mid) for mid in self._motor_ids}

        if verify:
            self._verify_no_clip(by_id, grip)

        # 增量钳制的基准 = 上一帧已下发目标（无则用实测），与 arm_web 的 `_last_cmd` 同义
        base = dict(self._last_sent) if self._last_sent else dict(present_m)

        targets = {}
        out = {}
        for name, mid in zip(JOINT_NAMES, self._motor_ids):
            key = "{}.pos".format(name)

            # 1) 绝对软限位（度）
            want_deg = float(action.get(key, self._units.to_deg(name, present_m[mid])))
            if not math.isfinite(want_deg):
                raise DeepArmSafetyError(f"[JOINT_TARGET] {key} 不是有限数")
            lo_d, hi_d = self._q_bounds.get(name, (-1e9, 1e9))
            if want_deg < lo_d:
                want_deg = lo_d
            elif want_deg > hi_d:
                want_deg = hi_d

            # 2) 增量钳制（换算到电机读数后，与 `max_step` 同量纲，|Δq| = |Δm|）
            m = self._units.to_motor(name, want_deg)
            step = self._max_step[mid]
            prev = base[mid]
            if m > prev + step:
                m = prev + step
            elif m < prev - step:
                m = prev - step

            # 3) 电机硬行程后备（正常情况下软限位更紧，此处不触发）
            lo_m, hi_m = self._motor_bounds[mid]
            if m < lo_m:
                m = lo_m
            elif m > hi_m:
                m = hi_m

            targets[mid] = m
            out[key] = float(self._units.to_deg(name, m))

        self._backend.set_targets(targets)
        self._last_sent = dict(targets)
        return out

    # ------------------------------------------------------------------
    # 使能 / 失能 / 急停（显式调用，不自动触发；enable_on_connect 除外）
    # ------------------------------------------------------------------
    def enable(self, kp: float | None = None, kd: float | None = None,
               window: float | None = None, *, wait: bool = True,
               timeout: float | None = None) -> None:
        """
        ⚠️ **使能 = 关节上电**。调用前必须已支撑好机械臂、周围无人。
        首帧目标 = 实测位置（arm_web 内部保证），窗口由 arm_web 收窄为探索盒。

        arm_web 侧 `enable` 是**异步**的（`asyncio.to_thread(arm.enable, …)`：逐电机
        握手 + 逐关节健康检查，真机实测耗时可达数秒），而本方法只发一条 WS 消息。
        若不等它生效就返回，紧接着 `RobotEnv._setup_spaces()` 里的
        `get_observation()` 会读到 `state.enabled=False` 而抛「未使能」。
        故默认 `wait=True`：轮询到 `enabled` 置起（或超时给出可操作报错）才返回。
        """
        if not self.is_connected:
            raise DeepArmError("enable() 前须先 connect()")
        self._backend.enable(
            self.config.kp if kp is None else kp,
            self.config.kd if kd is None else kd,
            self.config.window if window is None else window,
        )
        # 使能后第一帧目标基准 = 实测，避免把上电前的目标当成「已下发目标」
        self._last_sent = None
        if wait:
            self._wait_enabled(timeout=timeout)

    def _wait_enabled(self, *, timeout: float | None = None) -> dict:
        """
        轮询等待 arm_web 把 `enabled` 置起（`enable` 消息只是「已下发」，不是「已生效」）。

        超时/失败时给出可操作报错 —— arm_web 侧 `enable()` 的常见静默失败：
        机械臂未连接（`arm is None`，只 log warn）、逐关节健康检查不通过（会**自动撤销使能**）。
        """
        limit = self.config.enable_timeout if timeout is None else timeout
        deadline = time.monotonic() + limit
        last = None
        while True:
            try:
                last = self._backend.state()
            except DeepArmError:
                last = None
            if last is not None and last.get("enabled"):
                return last
            if time.monotonic() >= deadline:
                detail = ""
                if last is not None:
                    detail = "（connected={}，mode={}）".format(
                        last.get("connected"), last.get("mode"))
                raise DeepArmSafetyError(
                    "enable() 已下发但 {:.1f}s 内未生效（state.enabled 仍为 False）{}："
                    "arm_web 侧 enable 可能失败或未连接——请查 arm_web 日志"
                    "（常见：机械臂未连接、逐关节健康检查不通过已自动撤销使能）。".format(
                        limit, detail))
            time.sleep(0.05)

    def disable(self) -> None:
        """⚠️ 失能后因重力下坠，需先支撑机械臂。"""
        if self.is_connected:
            self._backend.disable()
        self._last_sent = None

    def estop(self) -> None:
        """急停：停止控制循环并失能所有关节。"""
        if self.is_connected:
            self._backend.estop()
        self._last_sent = None

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    @staticmethod
    def _present_of(by_id: dict, grip: dict, mid: int) -> float:
        row = by_id.get(mid, grip if grip.get("id") == mid else {})
        measured = row.get("pos")
        if type(measured) not in (int, float) or not math.isfinite(measured):
            raise DeepArmSafetyError(f"[JOINT_FEEDBACK] 缺少 ID{mid} 的有效实测位置")
        return float(measured)

    def _check_state(self) -> dict:
        """取状态并做安全前置检查：必须已连接、已使能、无故障、链路未停滞。"""
        if not self.is_connected:
            raise DeepArmError("未连接：先 connect()")
        state = self._backend.state()

        age = self._backend.state_age()
        if age > self.config.state_timeout:
            raise DeepArmSafetyError(
                "状态帧已过期 {:.2f}s（>{}s）——链路停滞".format(age, self.config.state_timeout))

        if not state.get("enabled"):
            raise DeepArmSafetyError(
                "机械臂未使能（state.enabled=False）——HIL-SERL 下不能沿用『静默忽略』语义，"
                "那等价于奖励噪声。请先 enable()（或 config.enable_on_connect=True）。")

        for j in state.get("joints", []) or []:
            if j.get("faults"):
                raise DeepArmSafetyError(
                    "关节 ID{} 故障位非空：{}".format(j.get("id"), j.get("faults")))
        grip = state.get("gripper") or {}
        if grip.get("faults"):
            raise DeepArmSafetyError("夹爪故障位非空：{}".format(grip.get("faults")))
        return state

    def _verify_no_clip(self, by_id: dict, grip: dict):
        """
        比对「上一帧我们发的目标」与「服务端当前 target」：

        不一致 ⇒ 服务端 `SafetyLimiter` 把指令压下去了（软限位/增量/速度任一）。
        本适配器已按同样口径做增量钳制，正常情况下不该触发；一旦触发即说明两侧限值
        口径不一致（真问题），抛 `DeepArmSafetyError` 结束 episode。

        容差 2e-3：arm_web 快照用 `_r()` 取整到小数点后 3 位（最大误差 5e-4）。
        """
        if not self._last_sent:
            return
        tol = 2e-3
        for mid, sent in self._last_sent.items():
            if mid in by_id:
                got = by_id[mid].get("target")
            elif grip.get("id") == mid:
                got = grip.get("target")
            else:
                continue
            if got is None:
                continue
            if abs(float(got) - float(sent)) > tol:
                self._last_sent = None
                raise DeepArmSafetyError(
                    "服务端钳制了 ID{} 的目标：发出 {:.4f}，实际 {:.4f}"
                    "（差 {:.4f} > 容差 {:.0e}）——两侧限值口径不一致，结束 episode".format(
                        mid, sent, float(got), abs(float(got) - float(sent)), tol))

    def _frame(self, cam: str) -> np.ndarray:
        jpeg = self._backend.camera(cam)
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        w, h = self.config.image_size
        img = img.resize((int(w), int(h)))
        return np.asarray(img, dtype=np.uint8)
