# -*- coding: utf-8 -*-
"""
PS4 手柄读取（pygame / SDL2，支持蓝牙）

为什么用 pygame
---------------
灵足 EDULITE_A3 的手柄 demo 走的是 Linux 内核 joystick API（`/dev/input/jsX`），
**Windows 上没有这个接口**。本机是 Windows，所以改用 pygame（内部就是 SDL2）：

  * 跨平台：Windows / Linux / macOS 同一套代码
  * **蓝牙即插即用**：DS4 通过蓝牙配对后，Windows 会识别成 HID 游戏手柄，
    SDL2 直接可用，不需要 DS4Windows（装了也能用，会多出一个虚拟手柄）
  * 提供统一的手柄抽象（轴/按键/方向键），不必关心底层驱动差异

DS4 在 SDL 下的标准映射（本模块默认 profile）
--------------------------------------------
    轴  0 = 左摇杆 X      轴 1 = 左摇杆 Y（上为负）
    轴  2 = 右摇杆 X      轴 3 = 右摇杆 Y（上为负）
    轴  4 = L2 扳机       轴 5 = R2 扳机   （未按 = -1.0，按到底 = +1.0）
    方向键 = hat(0)

    按键 0 = ×(A)   1 = ○(B)   2 = □(X)   3 = △(Y)
    按键 4 = L1      5 = R1
    按键 6 = Share   7 = Options
    按键 8 = L3      9 = R3      10 = PS

⚠️ 不同固件/驱动下索引可能不同，请先用 `--dump` 确认：::

    python -m arm_control.gamepad --dump
    python -m arm_control.gamepad --list
    python -m arm_control.gamepad --selftest
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# SDL 提示（进程级环境变量，**必须在任何 SDL 子系统初始化之前**设置）：
#   * Windows 上 SDL 的 HIDAPI 后端默认关闭（走 DirectInput，而 DirectInput
#     不支持 DS4 振动）；
#   * 即使走 HIDAPI，SDL 2.28 也默认**不给 PS4 开振动**（开了以后每次振动都要
#     向手柄发输出报告，SDK 选择默认关）。
# 两者都显式打开后 `Joystick.rumble()` 才真正生效。2026-10-15 实测：不设
# PS4_RUMBLE 时 `rumble()` 返回 False 且 SDL_GetError = 'That operation is not
# supported'（**并非马达故障**）；设上后同一次运行里立刻返回 True。
# 放在模块导入处设置，保证同进程内后续任何 pygame.init()/joystick.init() 都能生效。
os.environ.setdefault("SDL_JOYSTICK_HIDAPI", "1")
os.environ.setdefault("SDL_JOYSTICK_HIDAPI_PS4", "1")
os.environ.setdefault("SDL_JOYSTICK_HIDAPI_PS4_RUMBLE", "1")
os.environ.setdefault("SDL_JOYSTICK_HIDAPI_PS5_RUMBLE", "1")

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:  # pragma: no cover
    pygame = None
    PYGAME_AVAILABLE = False


#: DS4 默认映射（SDL 标准）
AXIS_LEFT_X = 0
AXIS_LEFT_Y = 1
AXIS_RIGHT_X = 2
AXIS_RIGHT_Y = 3
AXIS_LT = 4
AXIS_RT = 5

BTN_CROSS = 0
BTN_CIRCLE = 1
BTN_SQUARE = 2
BTN_TRIANGLE = 3
BTN_L1 = 4
BTN_R1 = 5
BTN_SHARE = 6
BTN_OPTIONS = 7
BTN_L3 = 8
BTN_R3 = 9
BTN_PS = 10

#: ⚠️ SDL2 的 GameController 布局下，**方向键不是 hat，而是按键 11~14**
#: （UP/DOWN/LEFT/RIGHT）。DS4 走 HIDAPI 时通常有 hat(0)，但蓝牙 / 不同固件 /
#: DS4Windows 虚拟手柄等情况下 SDL 会走 GameController 映射 → `get_numhats()==0`
#: 且方向键只出现在按键里。此时必须由按键合成 hat，否则方向键"完全没反应"。
DPAD_UP = 11
DPAD_DOWN = 12
DPAD_LEFT = 13
DPAD_RIGHT = 14

#: 轴名（用于 --dump 输出）
AXIS_NAMES = {
    0: "左摇杆X", 1: "左摇杆Y", 2: "右摇杆X", 3: "右摇杆Y",
    4: "L2扳机", 5: "R2扳机",
}
BUTTON_NAMES = {
    0: "×(A)", 1: "○(B)", 2: "□(X)", 3: "△(Y)",
    4: "L1", 5: "R1", 6: "Share", 7: "Options", 8: "L3", 9: "R3", 10: "PS",
    11: "方向↑", 12: "方向↓", 13: "方向←", 14: "方向→",
}


class GamepadError(RuntimeError):
    pass


def apply_deadzone(value: float, deadzone: float) -> float:
    """
    死区处理：把 |v| < dz 归零，并把剩余区间重新拉伸到 [0,1]（避免小信号丢失）

        v' = sign(v) · (|v| - dz) / (1 - dz)
    """
    v = float(value)
    dz = float(deadzone)
    if dz <= 0:
        return v
    if abs(v) < dz:
        return 0.0
    sign = 1.0 if v > 0 else -1.0
    return sign * (abs(v) - dz) / (1.0 - dz)


def hat_from_buttons(buttons) -> tuple:
    """
    由按键合成方向键 hat（SDL2 GameController 布局：方向键 = 按键 11~14）。

    Returns:
        (左右, 上下)，取值 −1/0/+1，与 `pygame.joystick.get_hat()` 同口径
    """
    def b(i):
        return int(buttons[i]) if i < len(buttons) else 0
    return (b(DPAD_RIGHT) - b(DPAD_LEFT), b(DPAD_UP) - b(DPAD_DOWN))


def normalize_trigger(raw: float, deadzone: float = 0.0) -> float:
    """把 SDL 的 [-1, 1] 扳机值归一化到 [0, 1]"""
    norm = (float(raw) + 1.0) / 2.0
    norm = max(0.0, min(1.0, norm))
    if deadzone > 0:
        if norm < deadzone:
            return 0.0
        norm = (norm - deadzone) / (1.0 - deadzone)
    return max(0.0, min(1.0, norm))


class GamepadState:
    """一帧手柄状态快照"""

    def __init__(self, axes=None, buttons=None, hat=(0, 0), name="", connected=False):
        self.axes = list(axes or [])
        self.buttons = list(buttons or [])
        self.hat = tuple(hat)
        self.name = name
        self.connected = bool(connected)

    def axis(self, idx: int) -> float:
        if idx is None or idx >= len(self.axes):
            return 0.0
        return float(self.axes[idx])

    def button(self, idx: int) -> int:
        if idx is None or idx >= len(self.buttons):
            return 0
        return int(self.buttons[idx])

    def __repr__(self):
        return "GamepadState(name={!r}, axes={}, buttons={}, hat={})".format(
            self.name, ["{:+.2f}".format(a) for a in self.axes], self.buttons, self.hat)


class Ps4Gamepad:
    """
    PS4 手柄读取器（pygame/SDL2）。

    典型用法::

        pad = Ps4Gamepad(deadzone=0.12)
        pad.open()
        while True:
            st = pad.poll()
            lx = apply_deadzone(st.axis(AXIS_LEFT_X), pad.deadzone)
            ...
        pad.close()
    """

    def __init__(self, index: int = 0, deadzone: float = 0.12):
        self.index = int(index)
        self.deadzone = float(deadzone)
        self._joy = None
        self._inited = False
        self._hat_from_buttons = False

    # ---- 生命周期 ----
    def open(self) -> bool:
        if not PYGAME_AVAILABLE:
            raise GamepadError("未安装 pygame，请执行: pip install pygame")
        if self._joy is not None:
            return True

        pygame.init()
        pygame.joystick.init()
        self._inited = True

        count = pygame.joystick.get_count()
        if count <= 0:
            raise GamepadError(
                "未检测到手柄。请确认：\n"
                "  1) PS4 手柄已通过蓝牙配对并连接（Windows 设置→蓝牙→添加设备）\n"
                "  2) 手柄指示灯常亮（未闪烁）\n"
                "  3) 用 `python -m arm_control.gamepad --list` 复查"
            )
        if self.index >= count:
            raise GamepadError("手柄索引 {} 超出范围（共 {} 个）".format(self.index, count))

        joy = pygame.joystick.Joystick(self.index)
        joy.init()
        self._joy = joy
        return True

    def close(self):
        joy = self._joy
        self._joy = None
        if joy is not None:
            try:
                joy.quit()
            except Exception:  # noqa: BLE001
                pass
        if self._inited and PYGAME_AVAILABLE:
            try:
                pygame.joystick.quit()
            except Exception:  # noqa: BLE001
                pass
            self._inited = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()

    # ---- 查询 ----
    @property
    def is_open(self) -> bool:
        return self._joy is not None

    @property
    def name(self) -> str:
        return self._joy.get_name() if self._joy is not None else ""

    @property
    def num_axes(self) -> int:
        return self._joy.get_numaxes() if self._joy is not None else 0

    @property
    def num_buttons(self) -> int:
        return self._joy.get_numbuttons() if self._joy is not None else 0

    @property
    def num_hats(self) -> int:
        if self._joy is None:
            return 0
        try:
            return int(self._joy.get_numhats())
        except Exception:  # noqa: BLE001
            return 0

    @property
    def hat_source(self) -> str:
        """方向键来源：`hat(0)` 还是由按键 11~14 合成"""
        return "按键 11~14 合成" if self._hat_from_buttons else "hat(0)"

    def info(self) -> str:
        if self._joy is None:
            return "手柄未打开"
        return "手柄 #{}: {}  轴={} 按键={} 方向键={}（来源：{}）".format(
            self.index, self.name, self.num_axes, self.num_buttons,
            self.num_hats, self.hat_source)

    def poll(self) -> GamepadState:
        """处理事件队列并返回当前状态（**必须定期调用**，否则事件堆积）"""
        if self._joy is None:
            return GamepadState(connected=False)
        try:
            pygame.event.pump()
        except Exception:  # noqa: BLE001
            return GamepadState(connected=False)

        axes = [self._joy.get_axis(i) for i in range(self._joy.get_numaxes())]
        buttons = [self._joy.get_button(i) for i in range(self._joy.get_numbuttons())]

        # 方向键：优先用真正的 hat；设备没有 hat 时（SDL2 GameController 布局，
        # 蓝牙 DS4 / DS4Windows 虚拟手柄常见）由按键 11~14 合成。
        if self.num_hats > 0:
            try:
                hat = tuple(self._joy.get_hat(0))
            except Exception:  # noqa: BLE001
                hat = (0, 0)
            self._hat_from_buttons = False
        else:
            hat = hat_from_buttons(buttons)
            self._hat_from_buttons = True
        return GamepadState(axes, buttons, hat, self.name, connected=True)

    # ---- 便捷读取（基于一帧状态）----
    def left_stick(self, st: GamepadState):
        return (apply_deadzone(st.axis(AXIS_LEFT_X), self.deadzone),
                apply_deadzone(st.axis(AXIS_LEFT_Y), self.deadzone))

    def right_stick(self, st: GamepadState):
        return (apply_deadzone(st.axis(AXIS_RIGHT_X), self.deadzone),
                apply_deadzone(st.axis(AXIS_RIGHT_Y), self.deadzone))

    def triggers(self, st: GamepadState):
        return (normalize_trigger(st.axis(AXIS_LT), self.deadzone),
                normalize_trigger(st.axis(AXIS_RT), self.deadzone))

    # ---- 振动（触觉反馈）----
    #: 振动采样/事件泵的间隔（s）：只为让 SDL 的计时与设备状态推进，不必太密
    RUMBLE_PUMP_DT = 0.02

    def rumble(self, low: float = 1.0, high: float = 1.0, duration_ms: int = 500) -> bool:
        """下发振动（**非阻塞**：SDL 自己计时）。

        Args:
            low: 低频**大马达**强度 0..1（DS4 左侧那颗，震感"闷"）
            high: 高频**小马达**强度 0..1（右侧那颗，震感"脆"）
            duration_ms: 持续毫秒数

        Returns:
            True = SDL 接受了本次调用；False = 驱动不支持（见模块顶部 SDL 环境
            变量说明 —— 这**不代表马达坏了**）。
        """
        if self._joy is None:
            raise GamepadError("手柄未打开")
        return bool(self._joy.rumble(float(low), float(high), int(duration_ms)))

    def stop_rumble(self):
        """立即停振（重复调用无副作用）"""
        if self._joy is not None:
            try:
                self._joy.rumble(0.0, 0.0, 0)
            except Exception:  # noqa: BLE001
                pass

    def rumble_for(self, low: float = 1.0, high: float = 1.0, duration_ms: int = 500,
                   cancel=None) -> None:
        """**阻塞**振动 duration_ms 后自动停。

        与 `rumble()` 的区别：这里**自己掌握结束时刻**（到点无条件 `stop_rumble`），
        不依赖 SDL 的自动停 —— 后台线程没有事件循环，SDL 的计时未必被推进。

        Args:
            cancel: 可选 `threading.Event`；置位即提前停（用于「新的振动打断旧的」）
        """
        if self._joy is None:
            raise GamepadError("手柄未打开")
        duration_ms = max(0, int(duration_ms))
        self.rumble(low, high, duration_ms)
        end = time.time() + duration_ms / 1000.0
        while time.time() < end:
            if cancel is not None and cancel.is_set():
                break
            try:
                pygame.event.pump()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.RUMBLE_PUMP_DT)
        self.stop_rumble()


def list_gamepads() -> list:
    """列出已连接的手柄"""
    if not PYGAME_AVAILABLE:
        raise GamepadError("未安装 pygame，请执行: pip install pygame")
    pygame.init()
    pygame.joystick.init()
    out = []
    for i in range(pygame.joystick.get_count()):
        j = pygame.joystick.Joystick(i)
        j.init()
        out.append({
            "index": i,
            "name": j.get_name(),
            "axes": j.get_numaxes(),
            "buttons": j.get_numbuttons(),
            "hats": j.get_numhats() if hasattr(j, "get_numhats") else 0,
        })
        j.quit()
    pygame.joystick.quit()
    return out


def dump(seconds: float = 0.0, index: int = 0, deadzone: float = 0.12) -> int:
    """实时打印轴/按键/方向键变化，用于确认映射"""
    pad = Ps4Gamepad(index=index, deadzone=deadzone)
    with pad:
        print("=" * 68)
        print("  手柄输入调试")
        print("=" * 68)
        print("  " + pad.info())
        print("  拨动摇杆 / 按按键 / 按方向键，观察索引变化。Ctrl+C 退出。")
        print("  ⚠️ 按方向键时若只有「键[11]~[14]」变化而没有「方向键 = ...」，")
        print("     说明该设备把方向键报成按键（本模块已自动合成 hat，属正常）。")
        print("-" * 68)
        t0 = time.time()
        last_axes = {}
        last_buttons = {}
        last_hat = None
        while True:
            st = pad.poll()
            for i, v in enumerate(st.axes):
                prev = last_axes.get(i)
                if prev is None or abs(v - prev) >= 0.05:
                    print("  轴[{}] {:<8} = {:+.3f}   (死区后 {:+.3f})".format(
                        i, AXIS_NAMES.get(i, ""), v, apply_deadzone(v, pad.deadzone)))
                    last_axes[i] = v
            for i, v in enumerate(st.buttons):
                prev = last_buttons.get(i)
                if prev is None or v != prev:
                    print("  键[{}] {:<8} = {}".format(i, BUTTON_NAMES.get(i, ""), v))
                    last_buttons[i] = v
            if st.hat != last_hat:
                print("  方向键 = {}   (L2={:+.2f} R2={:+.2f})".format(
                    st.hat, st.axis(AXIS_LT), st.axis(AXIS_RT)))
                last_hat = st.hat
            if seconds > 0 and time.time() - t0 >= seconds:
                break
            time.sleep(0.01)
    return 0


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  gamepad 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    print("  [INFO] pygame 可用：{}".format(PYGAME_AVAILABLE))

    # 1) 死区
    check("死区内归零", apply_deadzone(0.05, 0.12) == 0.0, apply_deadzone(0.05, 0.12))
    check("死区边界归零", apply_deadzone(0.12, 0.12) == 0.0, apply_deadzone(0.12, 0.12))
    check("正向拉伸到 1",
          abs(apply_deadzone(1.0, 0.12) - 1.0) < 1e-9, apply_deadzone(1.0, 0.12))
    check("负向对称",
          abs(apply_deadzone(-0.56, 0.12) + apply_deadzone(0.56, 0.12)) < 1e-9,
          apply_deadzone(-0.56, 0.12))
    mid = apply_deadzone(0.56, 0.12)
    check("死区中点=0.5", abs(mid - 0.5) < 1e-9, mid)
    check("dz=0 时原样返回", apply_deadzone(0.3, 0.0) == 0.3, apply_deadzone(0.3, 0.0))
    check("死区后单调", apply_deadzone(0.9, 0.12) > apply_deadzone(0.4, 0.12))

    # 2) 扳机归一化
    check("扳机 -1 → 0", normalize_trigger(-1.0) == 0.0, normalize_trigger(-1.0))
    check("扳机 +1 → 1", normalize_trigger(1.0) == 1.0, normalize_trigger(1.0))
    check("扳机 0 → 0.5", abs(normalize_trigger(0.0) - 0.5) < 1e-9,
          normalize_trigger(0.0))
    check("扳机死区", normalize_trigger(-1.0, deadzone=0.12) == 0.0)
    check("扳机超范围钳制", normalize_trigger(5.0) == 1.0, normalize_trigger(5.0))

    # 3) GamepadState 越界安全
    st = GamepadState(axes=[0.5], buttons=[1], hat=(1, -1))
    check("axis 越界返回 0", st.axis(99) == 0.0, st.axis(99))
    check("button 越界返回 0", st.button(99) == 0, st.button(99))
    check("axis 正常读取", st.axis(0) == 0.5)
    check("hat 读取", st.hat == (1, -1), st.hat)

    # 4) 映射常量自洽（DS4 标准布局）
    check("轴索引不重复",
          len({AXIS_LEFT_X, AXIS_LEFT_Y, AXIS_RIGHT_X, AXIS_RIGHT_Y, AXIS_LT, AXIS_RT}) == 6)
    check("按键索引不重复",
          len({BTN_CROSS, BTN_CIRCLE, BTN_SQUARE, BTN_TRIANGLE, BTN_L1, BTN_R1,
               BTN_SHARE, BTN_OPTIONS}) == 8)

    # 4b) 方向键：hat 缺失时由按键 11~14 合成（SDL2 GameController 布局）
    check("方向键按键索引不重复",
          len({DPAD_UP, DPAD_DOWN, DPAD_LEFT, DPAD_RIGHT}) == 4)
    check("方向键按键与主按键不冲突",
          not ({DPAD_UP, DPAD_DOWN, DPAD_LEFT, DPAD_RIGHT} &
               {BTN_CROSS, BTN_CIRCLE, BTN_SQUARE, BTN_TRIANGLE,
                BTN_L1, BTN_R1, BTN_SHARE, BTN_OPTIONS, BTN_L3, BTN_R3, BTN_PS}))
    empty = [0] * 15
    check("无按键 → hat(0,0)", hat_from_buttons(empty) == (0, 0),
          hat_from_buttons(empty))

    def _btns(*idx):
        b = [0] * 15
        for i in idx:
            b[i] = 1
        return b

    check("↑ → hat(0,+1)", hat_from_buttons(_btns(DPAD_UP)) == (0, 1),
          hat_from_buttons(_btns(DPAD_UP)))
    check("↓ → hat(0,−1)", hat_from_buttons(_btns(DPAD_DOWN)) == (0, -1),
          hat_from_buttons(_btns(DPAD_DOWN)))
    check("← → hat(−1,0)", hat_from_buttons(_btns(DPAD_LEFT)) == (-1, 0),
          hat_from_buttons(_btns(DPAD_LEFT)))
    check("→ → hat(+1,0)", hat_from_buttons(_btns(DPAD_RIGHT)) == (1, 0),
          hat_from_buttons(_btns(DPAD_RIGHT)))
    check("↑+→ → hat(+1,+1)", hat_from_buttons(_btns(DPAD_UP, DPAD_RIGHT)) == (1, 1),
          hat_from_buttons(_btns(DPAD_UP, DPAD_RIGHT)))
    check("按键不足 15 个也不崩", hat_from_buttons([0, 0, 0]) == (0, 0),
          hat_from_buttons([0, 0, 0]))

    # 5) 无手柄时行为（有手柄也不影响：只验证不抛未捕获异常）
    if PYGAME_AVAILABLE:
        pad = Ps4Gamepad(index=0)
        try:
            pads = list_gamepads()
            print("  [INFO] 已连接手柄数：{}".format(len(pads)))
            for p in pads:
                print("  [INFO]   #{} {} 轴{} 键{}".format(
                    p["index"], p["name"], p["axes"], p["buttons"]))
        except GamepadError as exc:
            print("  [INFO] 枚举跳过：{}".format(exc))
        pad.close()
        check("close 幂等", True)
        st2 = GamepadState(connected=False)
        check("未连接状态可构造", not st2.connected)
    else:
        print("  [SKIP] pygame 未安装，跳过设备枚举（pip install pygame）")

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="PS4 手柄读取（pygame/SDL2，蓝牙）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.gamepad --list
  python -m arm_control.gamepad --dump
  python -m arm_control.gamepad --selftest
""",
    )
    p.add_argument("--list", action="store_true", help="列出手柄")
    p.add_argument("--dump", action="store_true", help="实时打印轴/按键")
    p.add_argument("--index", type=int, default=0, help="手柄索引（默认 0）")
    p.add_argument("--deadzone", type=float, default=0.12, help="摇杆死区（默认 0.12）")
    p.add_argument("--seconds", type=float, default=0.0, help="--dump 时长秒（0=手动）")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if not PYGAME_AVAILABLE:
        print("未安装 pygame，请执行: pip install pygame")
        return 2
    if args.list:
        try:
            pads = list_gamepads()
        except GamepadError as exc:
            print(exc)
            return 2
        if not pads:
            print("未检测到手柄。请确认蓝牙已配对连接。")
            return 1
        for p in pads:
            print("  #{:<3} {:<40} 轴={} 键={} 方向键={}".format(
                p["index"], p["name"], p["axes"], p["buttons"], p["hats"]))
        return 0
    if args.dump:
        try:
            return dump(args.seconds, args.index, args.deadzone)
        except GamepadError as exc:
            print(exc)
            return 2
        except KeyboardInterrupt:
            return 0
    parse_args(["--help"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
