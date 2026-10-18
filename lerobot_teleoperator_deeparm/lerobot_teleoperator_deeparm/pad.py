# -*- coding: utf-8 -*-
"""手柄状态 → 笛卡尔增量 / 夹爪 / 干预事件 的纯映射逻辑（**不依赖 lerobot**）

为什么单独一层
--------------------------------------------------------------------------
本模块只 import ``arm_control.gamepad``（那是本仓库的实现，不是 pip 包），
**不 import lerobot / torch**，所以能在轻量 conda 环境里整根离线自检：

    python -m lerobot_teleoperator_deeparm.selftest

``deeparm_teleop.py`` 只负责把这里的产品包成 lerobot 的 ``Teleoperator`` 契约。

输出口径（与 lerobot 上游严格对齐）
--------------------------------------------------------------------------
* ``delta_*`` 是**归一化倍数**（大致 −1…+1），**不是米**。真正的米在这里算：
  ``EEReferenceAndDelta`` 里 ``delta_p = target_x * end_effector_step_sizes["x"]``，
  而 ``end_effector_step_sizes`` 来自 HIL-SERL 的
  ``processor.inverse_kinematics.end_effector_step_sizes``。
  若在这里就乘成米，会和上游再乘一次，位移被放大几十倍。
* ``gripper`` 是**离散档位** {0=close, 1=stay, 2=open}（与 lerobot 的
  ``GripperAction`` 同值），因为下游 ``GripperVelocityToJoint`` 是
  ``discrete_gripper=True``。这里本地重复定义 IntEnum 是为了保持 lerobot-free，
  **值必须与上游一致**。

事件语义（一个容易踩的坑）
--------------------------------------------------------------------------
``success`` / ``failure`` / ``rerecord`` 是**上升沿**（按键按下那一帧报一次），
``is_intervention`` 是**电平**（按住期间每帧都为真）。

上升沿必须由本模块自己记：``Ps4Gamepad.poll()`` 是轮询式的、没有事件队列，
不做边沿检测的话按住 △ 会每帧报一次成功。

另一个坑：一个控制帧里 lerobot 会**先后**调 ``get_action()``（拿增量）和
``get_teleop_events()``（拿事件）。若两次都去 ``poll()`` 一遍，第二次会因为
边沿已被消费而丢掉事件。所以本模块把一次性事件暂存在 ``_pending``，
由一个显式的 ``consume_events()`` 排空 —— 与调用顺序无关。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from arm_control.gamepad import (
    AXIS_LEFT_X,
    AXIS_LEFT_Y,
    AXIS_LT,
    AXIS_RIGHT_Y,
    AXIS_RT,
    BTN_CROSS,
    BTN_L1,
    BTN_SQUARE,
    BTN_TRIANGLE,
    GamepadState,
    apply_deadzone,
    normalize_trigger,
)


class GripperAction(IntEnum):
    """夹爪离散档位。值必须与 ``lerobot.teleoperators.gamepad.GripperAction`` 一致。"""

    CLOSE = 0
    STAY = 1
    OPEN = 2


@dataclass(frozen=True)
class PadMapping:
    """手柄 → 增量的映射参数（默认值就是 DS4 / SDL2 的实测布局）

    默认映射（与 lerobot 内置 ``GamepadTeleop`` 保持同一套直觉，便于对照）::

        左摇杆 Y（轴 1，上为负）→ delta_x   前推 = +x
        左摇杆 X（轴 0）        → delta_y
        右摇杆 Y（轴 3，上为负）→ delta_z   上推 = +z
        L2（轴 4）/ R2（轴 5）  → 夹爪 闭 / 开
        L1                      → 按住 = 干预中
        △ / × / □               → 成功 / 失败 / 作废重录
    """

    x_axis: int = AXIS_LEFT_Y
    y_axis: int = AXIS_LEFT_X
    z_axis: int = AXIS_RIGHT_Y
    invert_x: bool = True
    invert_y: bool = True
    invert_z: bool = True

    deadzone: float = 0.12
    speed_scale: float = 1.0

    trigger_threshold: float = 0.5
    close_trigger_axis: int = AXIS_LT
    open_trigger_axis: int = AXIS_RT

    intervention_button: int = BTN_L1
    success_button: int = BTN_TRIANGLE
    failure_button: int = BTN_CROSS
    rerecord_button: int = BTN_SQUARE

    def describe(self) -> str:
        inv = lambda flag: "-" if flag else "+"  # noqa: E731
        return (
            "delta_x = {}轴{}  delta_y = {}轴{}  delta_z = {}轴{}  死区 {}  倍率 {}  "
            "干预键 {}  成功键 {}  失败键 {}  重录键 {}".format(
                inv(self.invert_x), self.x_axis,
                inv(self.invert_y), self.y_axis,
                inv(self.invert_z), self.z_axis,
                self.deadzone, self.speed_scale,
                self.intervention_button, self.success_button,
                self.failure_button, self.rerecord_button,
            )
        )


@dataclass
class PadFrame:
    """一帧的手柄产品：连续量 + 电平量"""

    delta_x: float = 0.0
    delta_y: float = 0.0
    delta_z: float = 0.0
    gripper: int = int(GripperAction.STAY)
    is_intervention: bool = False
    connected: bool = False

    def action(self, use_gripper: bool = True) -> dict:
        """→ lerobot ``RobotAction``（``MapDeltaActionToRobotActionStep`` 的输入格式）"""
        out = {
            "delta_x": float(self.delta_x),
            "delta_y": float(self.delta_y),
            "delta_z": float(self.delta_z),
        }
        if use_gripper:
            out["gripper"] = int(self.gripper)
        return out

    def __repr__(self) -> str:
        return (
            "PadFrame(d=({:+.3f},{:+.3f},{:+.3f}) gripper={} intervention={} connected={})".format(
                self.delta_x, self.delta_y, self.delta_z,
                GripperAction(self.gripper).name, self.is_intervention, self.connected,
            )
        )


@dataclass
class PadEvents:
    """一次性事件（已由 ``consume_events()`` 排空）+ 干预电平"""

    success: bool = False
    failure: bool = False
    rerecord: bool = False
    is_intervention: bool = False

    def __repr__(self) -> str:
        return "PadEvents(success={} failure={} rerecord={} intervention={})".format(
            self.success, self.failure, self.rerecord, self.is_intervention
        )


def _btn(buttons, idx: int) -> int:
    """越界安全地读按键（手柄按键数随固件变化，不足时当未按）"""
    if idx is None or idx < 0 or idx >= len(buttons):
        return 0
    return int(buttons[idx])


class PadReader:
    """有状态的映射器：负责边沿检测与一次性事件暂存

    典型用法::

        reader = PadReader(PadMapping(deadzone=0.12))
        frame = reader.frame(pad.poll())      # 每帧一次，拿增量/夹爪/干预电平
        ...
        events = reader.consume_events()      # 拿一次性事件（会排空）
    """

    def __init__(self, mapping: PadMapping | None = None):
        self.mapping = mapping if mapping is not None else PadMapping()
        self._prev_buttons: dict[int, int] = {}
        self._pending = PadEvents()
        self._last_frame = PadFrame()

    # ---- 上升沿 ----
    def _rising(self, buttons, idx: int) -> bool:
        cur = _btn(buttons, idx)
        prev = self._prev_buttons.get(idx, 0)
        self._prev_buttons[idx] = cur
        return bool(cur) and not prev

    # ---- 每帧调用 ----
    def frame(self, state: GamepadState | None) -> PadFrame:
        """把一帧手柄快照映射成 ``PadFrame``（幂等：同一次快照重复调用结果相同）"""
        m = self.mapping
        if state is None or not state.connected:
            self._last_frame = PadFrame(connected=False)
            return self._last_frame

        sx = -1.0 if m.invert_x else 1.0
        sy = -1.0 if m.invert_y else 1.0
        sz = -1.0 if m.invert_z else 1.0

        delta_x = sx * apply_deadzone(state.axis(m.x_axis), m.deadzone) * m.speed_scale
        delta_y = sy * apply_deadzone(state.axis(m.y_axis), m.deadzone) * m.speed_scale
        delta_z = sz * apply_deadzone(state.axis(m.z_axis), m.deadzone) * m.speed_scale

        buttons = state.buttons
        # 一次性事件：只记「暂存」，等 consume_events() 取走
        if self._rising(buttons, m.success_button):
            self._pending.success = True
        if self._rising(buttons, m.failure_button):
            self._pending.failure = True
        if self._rising(buttons, m.rerecord_button):
            self._pending.rerecord = True

        self._last_frame = PadFrame(
            delta_x=float(delta_x),
            delta_y=float(delta_y),
            delta_z=float(delta_z),
            gripper=int(self._gripper_from(state)),
            is_intervention=bool(_btn(buttons, m.intervention_button)),
            connected=True,
        )
        return self._last_frame

    def _gripper_from(self, state: GamepadState) -> GripperAction:
        m = self.mapping
        close = normalize_trigger(state.axis(m.close_trigger_axis)) >= m.trigger_threshold
        open_ = normalize_trigger(state.axis(m.open_trigger_axis)) >= m.trigger_threshold
        # 两个扳机同时按（或都不按）→ 保持不动，避免抖动
        if close == open_:
            return GripperAction.STAY
        return GripperAction.CLOSE if close else GripperAction.OPEN

    # ---- 事件 ----
    def consume_events(self) -> PadEvents:
        """取走一次性事件并排空暂存；同时带上最近一帧的干预电平"""
        ev = self._pending
        self._pending = PadEvents()
        ev.is_intervention = bool(self._last_frame.is_intervention)
        return ev

    def peek_pending(self) -> PadEvents:
        """只看不排空（调试 / 自检用）"""
        return PadEvents(
            success=self._pending.success,
            failure=self._pending.failure,
            rerecord=self._pending.rerecord,
            is_intervention=bool(self._last_frame.is_intervention),
        )

    def prime(self, state: GamepadState | None) -> None:
        """记下当前按键状态但**不产生事件**。

        用途：``connect()`` 的瞬间若 △/×/□ 恰好被按住，清空历史后再取帧会被判成
        「上升沿」而误报一次成功/失败。先 prime 一遍，把已按下的键记为「本来就按着」。
        """
        if state is None or not state.connected:
            return
        m = self.mapping
        for idx in (m.success_button, m.failure_button, m.rerecord_button):
            self._prev_buttons[idx] = _btn(state.buttons, idx)

    def reset(self) -> None:
        """清空边沿历史、暂存与上一帧。

        ⚠️ 只 reset 不 prime 的话，紧接着的一帧会把「当前已按住的键」判成上升沿 ——
        重连手柄时请 ``reset()`` + ``prime(poll())`` 成对使用。
        """
        self._prev_buttons.clear()
        self._pending = PadEvents()
        self._last_frame = PadFrame()
