# -*- coding: utf-8 -*-
"""``lerobot_teleoperator_deeparm`` 离线自检（**不需要手柄、不需要 lerobot** 也能跑）

判定口径：**看退出码**（0 = 全过），不看输出里有没有「失败」字样。

分两段：
* 第 1 段（永远跑）：``pad.py`` 的纯映射逻辑 —— 死区/符号/夹爪档位/边沿事件/排空语义
* 第 2 段（环境里有 lerobot 时才跑）：``DeepArmTeleop`` 的契约 —— 特征形状、
  设备类解析、``HasTeleopEvents`` 协议、以及「``get_action`` 先跑、事件不被吃掉」
  这个真实踩坑点

用法::

    python -m lerobot_teleoperator_deeparm.selftest
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_PARENT = os.path.dirname(_HERE)  # <repo>/lerobot_teleoperator_deeparm
_REPO_ROOT = os.path.dirname(_PKG_PARENT)  # <repo>（给 arm_control）
for _p in (_PKG_PARENT, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from arm_control.gamepad import (  # noqa: E402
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
)
from lerobot_teleoperator_deeparm.pad import (  # noqa: E402
    GripperAction,
    PadEvents,
    PadFrame,
    PadMapping,
    PadReader,
)

_RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    _RESULTS.append((name, bool(cond), "" if cond else str(detail)))
    return bool(cond)


def section(title: str) -> None:
    print("\n" + "-" * 68)
    print("  " + title)
    print("-" * 68)


def report(ok: bool, name: str, detail: str = "") -> None:
    print("  [{}] {}{}".format("PASS" if ok else "FAIL", name, "" if ok else "  <- " + detail))


# ----------------------------------------------------------------------
# 假手柄（不碰硬件、不碰 pygame）
# ----------------------------------------------------------------------
class FakePad:
    """最小可用的手柄替身：只实现 PadReader/Teleop 用到的接口"""

    def __init__(self, axes=None, buttons=None, hat=(0, 0), name="FakePad", is_open=False):
        self.axes = list(axes or [])
        self.buttons = list(buttons or [])
        self.hat = tuple(hat)
        self.name = name
        self.is_open = bool(is_open)
        self.open_calls = 0
        self.close_calls = 0
        self.poll_calls = 0

    def open(self):
        self.open_calls += 1
        self.is_open = True
        return True

    def close(self):
        self.close_calls += 1
        self.is_open = False

    def info(self):
        return "FakePad 轴={} 键={}".format(len(self.axes), len(self.buttons))

    def poll(self):
        self.poll_calls += 1
        return GamepadState(self.axes, self.buttons, self.hat, self.name, connected=self.is_open)

    def set(self, axes=None, buttons=None):
        if axes is not None:
            self.axes = list(axes)
        if buttons is not None:
            self.buttons = list(buttons)


N_AXES = 6
N_BUTTONS = 15


def axes6(*values) -> list:
    """构造 6 轴数组，未给的补 −1.0（SDL 未按状态）"""
    out = [-1.0] * N_AXES
    for i, v in enumerate(values):
        out[i] = float(v)
    return out


def buttons15(*pressed) -> list:
    """构造 15 键数组，只有给定索引为 1"""
    out = [0] * N_BUTTONS
    for i in pressed:
        out[i] = 1
    return out


STICK_FULL = axes6(1.0, -1.0, -1.0, -1.0)  # 轴0=+1 轴1=−1 轴3=−1，扳机未按
# 摇杆回中：摇杆轴 0~3 归零（SDL2 摇杆居中 = 0.0），扳机未按 = −1.0
STICK_CENTER = axes6(0.0, 0.0, 0.0, 0.0, -1.0, -1.0)


# ----------------------------------------------------------------------
# 第 1 段：pad.py 纯逻辑
# ----------------------------------------------------------------------
def test_mapping_basics() -> None:
    section("1. 映射默认值与自描述")
    m = PadMapping()
    check("x_axis 默认 = 左摇杆 Y(1)", m.x_axis == AXIS_LEFT_Y == 1, m.x_axis)
    check("y_axis 默认 = 左摇杆 X(0)", m.y_axis == AXIS_LEFT_X == 0, m.y_axis)
    check("z_axis 默认 = 右摇杆 Y(3)", m.z_axis == AXIS_RIGHT_Y == 3, m.z_axis)
    check("夹爪扳机轴 = L2(4) / R2(5)",
          (m.close_trigger_axis, m.open_trigger_axis) == (AXIS_LT, AXIS_RT) == (4, 5))
    check("干预键 = L1(4)", m.intervention_button == BTN_L1 == 4, m.intervention_button)
    check("成功/失败/重录键 = △(3) / ×(0) / □(2)",
          (m.success_button, m.failure_button, m.rerecord_button)
          == (BTN_TRIANGLE, BTN_CROSS, BTN_SQUARE) == (3, 0, 2))
    desc = m.describe()
    check("describe() 有内容", isinstance(desc, str) and len(desc) > 20, desc)
    check("PadMapping 冻结（防止运行时被改坏）", PadMapping.__dataclass_params__.frozen)


def test_deltas() -> None:
    section("2. 增量：符号 / 死区 / 倍率")
    m = PadMapping()
    r = PadReader(m)

    f = r.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    check("左摇杆上推到底 → delta_x = +1", abs(f.delta_x - 1.0) < 1e-9, f.delta_x)
    check("左摇杆右推到底 → delta_y = −1", abs(f.delta_y + 1.0) < 1e-9, f.delta_y)
    check("右摇杆上推到底 → delta_z = +1", abs(f.delta_z - 1.0) < 1e-9, f.delta_z)

    # 死区内 → 0
    r2 = PadReader(m)
    f2 = r2.frame(GamepadState(axes6(0.05, -0.05, 0.0, 0.05), buttons15(), connected=True))
    check("死区内的轴全部归零",
          (f2.delta_x, f2.delta_y, f2.delta_z) == (0.0, 0.0, 0.0),
          (f2.delta_x, f2.delta_y, f2.delta_z))

    # 死区边界值严格归零（apply_deadzone 是 < dz）
    f2b = PadReader(m).frame(
        GamepadState(axes6(0.0, -0.12, 0.0, -0.12), buttons15(), connected=True))
    check("轴值 == 死区 时归零",
          (f2b.delta_x, f2b.delta_z) == (0.0, 0.0), (f2b.delta_x, f2b.delta_z))

    # 死区外的残余被拉伸（0.56 → 0.5）
    f2c = PadReader(m).frame(
        GamepadState(axes6(0.0, -0.56, 0.0, -0.56), buttons15(), connected=True))
    check("死区外残余拉伸到 0.5",
          abs(f2c.delta_x - 0.5) < 1e-9 and abs(f2c.delta_z - 0.5) < 1e-9,
          (f2c.delta_x, f2c.delta_z))

    # 倍率
    r3 = PadReader(PadMapping(speed_scale=0.5))
    f3 = r3.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    check("speed_scale=0.5 时增量减半",
          abs(f3.delta_x - 0.5) < 1e-9 and abs(f3.delta_y + 0.5) < 1e-9,
          (f3.delta_x, f3.delta_y))

    # 取反
    r4 = PadReader(PadMapping(invert_x=False, invert_y=False, invert_z=False))
    f4 = r4.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    check("关掉 invert 后符号反转",
          abs(f4.delta_x + 1.0) < 1e-9 and abs(f4.delta_y - 1.0) < 1e-9,
          (f4.delta_x, f4.delta_y))

    # 未连接
    f5 = PadReader(m).frame(None)
    check("state=None → connected=False 且增量全 0",
          (not f5.connected) and (f5.delta_x, f5.delta_y, f5.delta_z) == (0.0, 0.0, 0.0), f5)
    f6 = PadReader(m).frame(GamepadState(STICK_FULL, buttons15(), connected=False))
    check("未连接状态 → 不产出增量", (not f6.connected) and f6.delta_x == 0.0, f6)

    # 轴数不足（手柄固件差异）不崩
    f7 = PadReader(m).frame(GamepadState([0.0], [], connected=True))
    check("轴/键数组过短不崩", f7.delta_z == 0.0 and f7.connected, f7)


def test_gripper() -> None:
    section("3. 夹爪：L2 闭 / R2 开 / 同按或未按 = 保持")
    m = PadMapping()
    stay = int(GripperAction.STAY)

    f = PadReader(m).frame(GamepadState(axes6(-1.0, -1.0, -1.0, -1.0, -1.0, 1.0),
                                       buttons15(), connected=True))
    check("R2 按到底 → OPEN", f.gripper == int(GripperAction.OPEN), f.gripper)

    f = PadReader(m).frame(GamepadState(axes6(-1.0, -1.0, -1.0, -1.0, 1.0, -1.0),
                                       buttons15(), connected=True))
    check("L2 按到底 → CLOSE", f.gripper == int(GripperAction.CLOSE), f.gripper)

    f = PadReader(m).frame(GamepadState(axes6(-1.0, -1.0, -1.0, -1.0, 1.0, 1.0),
                                       buttons15(), connected=True))
    check("L2 与 R2 同时按下 → STAY（不抖）", f.gripper == stay, f.gripper)

    f = PadReader(m).frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    check("都不按 → STAY", f.gripper == stay, f.gripper)

    f = PadReader(m).frame(GamepadState(axes6(-1.0, -1.0, -1.0, -1.0, -1.0, 0.0),
                                       buttons15(), connected=True))
    check("扳机归一到阈值(0.5)即算按下", f.gripper == int(GripperAction.OPEN), f.gripper)

    f = PadReader(PadMapping(trigger_threshold=0.9)).frame(
        GamepadState(axes6(-1.0, -1.0, -1.0, -1.0, -1.0, 0.0), buttons15(), connected=True))
    check("阈值 0.9 时半按不算按下", f.gripper == stay, f.gripper)

    check("夹爪档位值必须 = 上游 GripperAction {0,1,2}",
          (int(GripperAction.CLOSE), int(GripperAction.STAY), int(GripperAction.OPEN))
          == (0, 1, 2))


def test_events() -> None:
    section("4. 事件：边沿(一次性) / 干预(电平) / 排空")
    m = PadMapping()
    r = PadReader(m)

    # 未按 → 无事件
    r.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    ev = r.consume_events()
    check("未按键 → 无事件", not (ev.success or ev.failure or ev.rerecord), ev)

    # △ 按下 → 上升沿报一次
    r.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    ev = r.consume_events()
    check("△ 上升沿 → success", ev.success, ev)
    ev = r.consume_events()
    check("已排空 → 再取为 False", not ev.success, ev)

    # 仍按住 → 不再报（轮询式必须有边沿检测）
    r.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    r.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    ev = r.consume_events()
    check("按住不放不会每帧报成功", not ev.success, ev)

    # 松开再按 → 再报
    r.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    r.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    ev = r.consume_events()
    check("松开后再按 → 重新报", ev.success, ev)

    # ★ 关键：同一帧被 frame() 调两次，事件不能被吃掉
    r2 = PadReader(m)
    r2.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    r2.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    ev = r2.consume_events()
    check("同一帧重复取帧，事件仍保留", ev.success, ev)

    # × / □
    r3 = PadReader(m)
    r3.frame(GamepadState(STICK_FULL, buttons15(BTN_CROSS), connected=True))
    check("× → failure", r3.consume_events().failure)
    r4 = PadReader(m)
    r4.frame(GamepadState(STICK_FULL, buttons15(BTN_SQUARE), connected=True))
    ev = r4.consume_events()
    check("□ → rerecord", ev.rerecord, ev)

    # 干预：电平
    r5 = PadReader(m)
    f = r5.frame(GamepadState(STICK_FULL, buttons15(BTN_L1), connected=True))
    check("按住 L1 → 帧内干预标记", f.is_intervention)
    check("consume_events 带上干预电平", r5.consume_events().is_intervention)
    r5.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    check("松开 L1 → 干预标记消失", not r5.consume_events().is_intervention)

    # peek 不排空
    r6 = PadReader(m)
    r6.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    check("peek_pending 只看不排空", r6.peek_pending().success)
    check("peek 之后仍能取到", r6.consume_events().success)

    # reset
    r7 = PadReader(m)
    r7.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    r7.reset()
    check("reset 清空暂存", not r7.peek_pending().success)
    check("reset 清空后帧回到未连接默认值", not r7.peek_pending().is_intervention)

    # prime：把「本来就按着」的键记为已知状态，不产生事件
    r8 = PadReader(m)
    r8.prime(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    r8.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    check("prime 后仍按住的键不算上升沿", not r8.consume_events().success)
    r8.frame(GamepadState(STICK_FULL, buttons15(), connected=True))
    r8.frame(GamepadState(STICK_FULL, buttons15(BTN_TRIANGLE), connected=True))
    check("prime 后松开再按仍能报", r8.consume_events().success)
    pad_none = PadReader(m)
    pad_none.prime(None)
    check("prime(None) 不崩", not pad_none.consume_events().success)

    # 空读
    check("从未取帧就 consume 不崩", not PadReader(m).consume_events().success)
    check("按键数组为空不崩",
          PadReader(m).frame(GamepadState(STICK_FULL, [], connected=True)).gripper
          == int(GripperAction.STAY))


def test_frame_action() -> None:
    section("5. PadFrame.action() 输出格式")
    f = PadFrame(delta_x=1.0, delta_y=-0.5, delta_z=0.25,
                 gripper=int(GripperAction.OPEN), connected=True)
    a = f.action(use_gripper=True)
    check("use_gripper=True 时 4 个键",
          set(a) == {"delta_x", "delta_y", "delta_z", "gripper"}, sorted(a))
    check("增量是 float", all(isinstance(a[k], float) for k in ("delta_x", "delta_y", "delta_z")))
    check("gripper 是 int（下游按离散档位解）", isinstance(a["gripper"], int), type(a["gripper"]))
    check("gripper 值原样传递", a["gripper"] == 2, a["gripper"])

    a3 = f.action(use_gripper=False)
    check("use_gripper=False 时 3 个键",
          set(a3) == {"delta_x", "delta_y", "delta_z"}, sorted(a3))

    check("PadEvents 默认全 False",
          not any([PadEvents().success, PadEvents().failure,
                   PadEvents().rerecord, PadEvents().is_intervention]))
    check("PadFrame 默认 STAY 且未连接", PadFrame().gripper == 1 and not PadFrame().connected)


# ----------------------------------------------------------------------
# 第 2 段：lerobot 契约（环境里没有 lerobot 时跳过）
# ----------------------------------------------------------------------
def test_lerobot_contract() -> None:
    section("6. lerobot 契约（DeepArmTeleop）")
    try:
        from lerobot.teleoperators import TeleoperatorConfig  # noqa: F401
        from lerobot.teleoperators.utils import TeleopEvents, make_teleoperator_from_config
        from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

        from lerobot_teleoperator_deeparm import DeepArmTeleop, DeepArmTeleopConfig
    except ImportError as exc:
        print("  [SKIP] 环境里没有 lerobot（{}），跳过本段".format(exc))
        return

    # -- 注册与设备类解析 --
    cfg = DeepArmTeleopConfig()
    check("config.type == 'deeparm_teleop'", cfg.type == "deeparm_teleop", cfg.type)
    check("config 是 TeleoperatorConfig 子类", isinstance(cfg, TeleoperatorConfig))
    made = make_teleoperator_from_config(DeepArmTeleopConfig())
    check("make_teleoperator_from_config 能解析出 DeepArmTeleop",
          isinstance(made, DeepArmTeleop), type(made).__name__)
    check("类名 = 去尾部 Config（make_device_from_device_class 的约定）",
          DeepArmTeleopConfig.__name__[:-6] == DeepArmTeleop.__name__)

    # -- 特征（未连接也可调用）--
    t = DeepArmTeleop(DeepArmTeleopConfig(), pad=FakePad())
    ft = t.action_features
    check("action_features 与内置 gamepad 同形（dtype/shape/names）",
          ft.get("dtype") == "float32" and ft.get("shape") == (4,), ft)
    check("names 顺序 delta_x/delta_y/delta_z/gripper",
          ft["names"] == {"delta_x": 0, "delta_y": 1, "delta_z": 2, "gripper": 3}, ft["names"])
    t3 = DeepArmTeleop(DeepArmTeleopConfig(use_gripper=False), pad=FakePad())
    check("use_gripper=False → shape=(3,) 且无 gripper 名",
          t3.action_features["shape"] == (3,) and "gripper" not in t3.action_features["names"])
    check("feedback_features 为空", t.feedback_features == {}, t.feedback_features)
    check("is_calibrated 恒 True", t.is_calibrated)
    check("未连接时 is_connected=False", not t.is_connected)

    # -- 生命周期 --
    try:
        t.get_action()
        check("未连接时 get_action 抛 DeviceNotConnectedError", False, "没抛")
    except DeviceNotConnectedError:
        check("未连接时 get_action 抛 DeviceNotConnectedError", True)
    except Exception as exc:  # noqa: BLE001
        check("未连接时 get_action 抛 DeviceNotConnectedError", False, repr(exc))

    pad = FakePad()
    t = DeepArmTeleop(DeepArmTeleopConfig(), pad=pad)
    t.connect()
    check("connect() 打开了注入的手柄", pad.open_calls == 1 and t.is_connected,
          (pad.open_calls, t.is_connected))
    try:
        t.connect()
        check("重复 connect() 抛 DeviceAlreadyConnectedError", False, "没抛")
    except DeviceAlreadyConnectedError:
        check("重复 connect() 抛 DeviceAlreadyConnectedError", True)
    check("pad_info() 可读", isinstance(t.pad_info(), str) and t.pad_info())

    # connect() 的按键预热：接着手柄上线时若 △ 已被按住，不该误报一次成功
    pad2 = FakePad(buttons=buttons15(BTN_TRIANGLE))
    t2 = DeepArmTeleop(DeepArmTeleopConfig(), pad=pad2)
    t2.connect()
    t2.get_action()
    check("connect 时已按住的 △ 不误报成功",
          not bool(t2.get_teleop_events()[TeleopEvents.SUCCESS]))
    t2.disconnect()

    # -- HasTeleopEvents 协议（AddTeleopEventsAsInfoStep 会强校验）--
    from lerobot.processor.hil_processor import HasTeleopEvents, _check_teleop_with_events

    check("isinstance(t, HasTeleopEvents) 成立", isinstance(t, HasTeleopEvents))
    try:
        _check_teleop_with_events(t)
        check("_check_teleop_with_events 不抛 TypeError", True)
    except TypeError as exc:
        check("_check_teleop_with_events 不抛 TypeError", False, exc)

    # -- get_action 契约 --
    pad.set(axes=STICK_FULL, buttons=buttons15())
    act = t.get_action()
    check("get_action 返回 4 个键", set(act) == {"delta_x", "delta_y", "delta_z", "gripper"},
          sorted(act))
    check("get_action 增量与 pad 层一致",
          abs(act["delta_x"] - 1.0) < 1e-9 and abs(act["delta_y"] + 1.0) < 1e-9, act)

    # -- ★ 真实踩坑点：lerobot 一个控制帧里先 get_action 再 get_teleop_events --
    pad.set(buttons=buttons15(BTN_TRIANGLE))
    t.get_action()  # 先取增量（内部会 poll 一次）
    ev = t.get_teleop_events()  # 再取事件，不能被吃掉
    check("get_action 之后 get_teleop_events 仍能拿到 SUCCESS",
          bool(ev[TeleopEvents.SUCCESS]), ev)
    check("事件返回 4 个档位且键是 TeleopEvents",
          set(ev) == {TeleopEvents.IS_INTERVENTION, TeleopEvents.TERMINATE_EPISODE,
                      TeleopEvents.SUCCESS, TeleopEvents.RERECORD_EPISODE}, sorted(map(str, ev)))
    ev2 = t.get_teleop_events()
    check("事件已被消费，第二次为 False", not ev2[TeleopEvents.SUCCESS], ev2)

    # -- 失败/重录 → TERMINATE_EPISODE --
    pad.set(buttons=buttons15(BTN_CROSS))
    t.get_action()
    ev = t.get_teleop_events()
    check("× → TERMINATE_EPISODE 且非 SUCCESS",
          bool(ev[TeleopEvents.TERMINATE_EPISODE]) and not ev[TeleopEvents.SUCCESS], ev)

    pad.set(buttons=buttons15(BTN_SQUARE))
    t.get_action()
    ev = t.get_teleop_events()
    check("□ → RERECORD 且 TERMINATE_EPISODE",
          bool(ev[TeleopEvents.RERECORD_EPISODE]) and bool(ev[TeleopEvents.TERMINATE_EPISODE]), ev)

    # -- 干预电平 --
    pad.set(buttons=buttons15(BTN_L1))
    t.get_action()
    check("按住 L1 → IS_INTERVENTION", bool(t.get_teleop_events()[TeleopEvents.IS_INTERVENTION]))
    pad.set(buttons=buttons15())
    t.get_action()
    check("松开 L1 → 不再干预", not t.get_teleop_events()[TeleopEvents.IS_INTERVENTION])

    # -- 与上游 IK 管线的接口对齐（MapDeltaActionToRobotActionStep 是无条件 pop 的）--
    map_step = None
    try:
        from lerobot.processor import MapDeltaActionToRobotActionStep

        map_step = MapDeltaActionToRobotActionStep
    except ImportError as exc:
        print("  [SKIP] 无法导入 MapDeltaActionToRobotActionStep：{}".format(exc))

    if map_step is not None:
        step = map_step()
        pad.set(axes=STICK_FULL, buttons=buttons15())
        mapped = step.action(dict(t.get_action()))
        check("能喂进 MapDeltaActionToRobotActionStep 且产出 target_*",
              {"enabled", "target_x", "target_y", "target_z", "gripper_vel"} <= set(mapped),
              sorted(mapped))
        check("推杆时 enabled=True（有位移 → 允许运动）", mapped["enabled"] is True, mapped)
        check("target_x 是归一化倍数而非米（= delta_x × position_scale）",
              abs(mapped["target_x"] - 1.0) < 1e-9, mapped["target_x"])

        # 停机时 enabled 必须为 False（否则下游会保持上一指令、机械臂"自己走"）
        # 注意：SDL2 里摇杆「回中」= 0.0；−1.0 是推到底、不是回中（只有扳机以 −1 表示未按）
        pad.set(axes=STICK_CENTER, buttons=buttons15())
        mapped = map_step().action(dict(t.get_action()))
        check("摇杆回中 → enabled=False",
              mapped["enabled"] is False and mapped["target_x"] == 0.0, mapped)

    # -- 断连 --
    t.disconnect()
    check("disconnect 关闭手柄且 is_connected=False",
          pad.close_calls == 1 and not t.is_connected, (pad.close_calls, t.is_connected))
    ev = t.get_teleop_events()
    check("断连后事件全 False", not any(ev.values()), ev)

    # -- 上游 GripperAction 值对拍（能导入才比）--
    try:
        from lerobot.teleoperators.gamepad.teleop_gamepad import GripperAction as UpGripper

        check("夹爪档位与上游 GripperAction 数值一致",
              (int(UpGripper.CLOSE), int(UpGripper.STAY), int(UpGripper.OPEN))
              == (int(GripperAction.CLOSE), int(GripperAction.STAY), int(GripperAction.OPEN)))
    except ImportError as exc:
        print("  [SKIP] 无法导入上游 GripperAction 对拍：{}".format(exc))


# ----------------------------------------------------------------------
def main() -> int:
    print("=" * 68)
    print("  lerobot_teleoperator_deeparm 离线自检")
    print("=" * 68)
    print("  [INFO] python {}".format(sys.version.split()[0]))
    print("  [INFO] sys.path 已补：{}".format(_PKG_PARENT))

    test_mapping_basics()
    test_deltas()
    test_gripper()
    test_events()
    test_frame_action()
    test_lerobot_contract()

    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    for name, ok, detail in _RESULTS:
        if not ok:
            report(False, name, detail)

    print("\n" + "=" * 68)
    print("  结果：{}/{} 通过".format(passed, total))
    print("=" * 68)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
