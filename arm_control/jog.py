#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stage 1 —— 单关节极小幅度点动（安全等级：最高，**机械臂首次上电运动**）

目的：第一次让真机在受控条件下动起来，逐个确认：
  1. 该关节的**方向**（目标 + 是否对应物理上的正方向）
  2. 该关节的**可用行程**（从起始位置能安全走多远）
  3. 该关节在 MIT 位置环下的**跟随表现**（Δ = 实测 − 目标，反映 kp 是否够）

安全设计（务必逐条阅读）
------------------------
1. **全关节使能，只点动一个**
   若只使能目标关节，其余关节失能后会因重力**自由下坠**，整条臂会塌下来。
   本脚本对所有关节使能并令其保持在实测位置，只改目标关节的目标值。
2. **活动窗口钳制**
   ID2~ID6 的实际行程尚未测得，因此默认只允许在**起始位置 ± --range**（默认 0.15 rad）
   内活动；超出即被软限位挡住。窗口随起始位置自动生成，与关节朝向无关。
3. **增量钳制**
   每帧目标变化量取 `min(max_step, max_vel × dt)`，阶跃变斜坡（见 `safety.py`）。
4. **首帧保护**
   使能后第一帧目标 = 实测位置，输出力矩 ≈ 0，不会猛冲（见 `arm.py`）。
5. **独立看门狗线程**
   下列任一情况立即 `emergency_stop()`：
     * 控制循环心跳超时（通信卡死）
     * 任一关节报故障 / 过温 / 位置越界 / 模式异常
     * 保持关节偏离目标超过 `--sag`（说明 kp 撑不住重力，臂在往下掉）
6. **退出必失能**
   任何路径（正常退出 / Ctrl-C / 异常）都会执行 `disable()`。
   ⚠️ 失能后电机不再出力，**机械臂会因重力下坠** —— 请提前托住或让臂处于低姿态。

⚠️ 运行前必须确认：
  * 机械臂已固定牢靠，活动范围内**无人、无杂物**
  * 手放在电源开关上，随时可断电
  * 已知该关节大致不会被线缆 / 结构卡住

用法::

    # 自动扫描串口，点动 ID1，步长 0.05 rad
    python -m arm_control.jog --id 1

    # 指定串口 + 更小的窗口与速度
    python -m arm_control.jog --port COM10 --id 2 --range 0.1 --speed 0.08

    # 只看起始位置不使能（纯只读预演）
    python -m arm_control.jog --id 3 --dry-run

交互命令（使能后）::

    +        目标 +step（默认 0.05 rad）
    -        目标 -step
    ++ / --  目标 ±2×step
    z        目标回到起始位置
    p        打印当前状态
    q        退出（失能）
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

if __package__ in (None, ""):  # 支持直接 python jog.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.arm import Arm, ArmError
    from arm_control.gravity import GravityError, load_mapping, motor_limits_from_soft
    from arm_control.protocol import (
        ARM_MOTOR_TYPES,
        MOTOR_TYPE_NAMES,
        MOTOR_PARAMS,
        ParamIndex,
        arm_params_map,
    )
    from arm_control.safety import JointLimit
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .arm import Arm, ArmError
    from .gravity import GravityError, load_mapping, motor_limits_from_soft
    from .protocol import (
        ARM_MOTOR_TYPES,
        MOTOR_TYPE_NAMES,
        MOTOR_PARAMS,
        ParamIndex,
        arm_params_map,
    )
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port, pyserial_available


BANNER = r"""
================================================================================
  Stage 1 —— 单关节极小幅度点动（机械臂首次上电运动）
================================================================================
  本脚本会让机械臂**真的动起来**。开始前请逐条确认：

    [ ] 机械臂已固定牢靠，底座不会翘起
    [ ] 活动范围内无人、无杂物、无缠绕线缆
    [ ] 手放在电源开关上，随时可断电
    [ ] 已知该关节方向不受限（若被结构挡住，请先改 --range 或换关节）

  安全机制：全关节使能防下坠 / 活动窗口钳制 / 增量钳制 / 首帧保护 / 看门狗急停
================================================================================
"""


# ---------------------------------------------------------------------------
# 安全窗口构造
# ---------------------------------------------------------------------------
def build_limits(start, target_id, args, motor_soft=None):
    """
    根据**实测起始位置**生成每个关节的安全窗口。

    * 默认（相对窗口）：目标关节 `start ± --range`，保持关节 `start ± --sag`
    * `--abs-limits`：表内关节（ID1~ID5）改用**绝对软限位表**
      `protocol.ARM_SOFT_LIMITS`（URDF ∩ config.yaml 交集，文档 §7.2）；
      表外关节（夹爪 ID6）仍用相对窗口。
      ⚠️ 该表是 **URDF 关节角 q** 的约束，而限位器比较的是**电机读数 m**
      （差 `m = m0 + sign×q`）。必须传入 `motor_soft`
      （由 `gravity.motor_limits_from_soft` 换算）；不给则**拒绝启用**，
      避免把 URDF 数值当读数用而算错边界（本机 ID2 会多出约 1.49 rad → 撞硬限位）。
    """
    if getattr(args, "abs_limits", False) and motor_soft is None:
        raise ValueError(
            "--abs-limits 需要 --mapping（ARM_SOFT_LIMITS 是 URDF 空间的值，"
            "必须用 sign/m0 换算到电机读数空间；直接套用会算错边界）")

    limits = []
    for mid in sorted(start):
        span = (motor_soft or {}).get(mid) if getattr(args, "abs_limits", False) else None
        if mid == target_id:
            lo, hi = (span if span else
                      (start[mid] - args.range, start[mid] + args.range))
            name = "点动关节"
        else:
            lo, hi = (span if span else
                      (start[mid] - args.sag, start[mid] + args.sag))
            name = "保持关节"
        limits.append(JointLimit(
            mid=mid,
            name=name,
            pos_min=lo,
            pos_max=hi,
            max_step=args.max_step,
            max_vel=args.speed,
            max_torque=args.torque,
            kp_max=args.kp_max,
            kd_max=args.kd_max,
            pos_margin=args.sag,
            # span 来自 ARM_SOFT_LIMITS（绝对）；否则是「实测位置 ± 窗口」（相对）
            relative_window=(span is None),
        ))
    return limits


def widen_abs_to_start(arm, start, target_id, verbose=True):
    """
    绝对限位（`relative_window=False`）下把点动关节的窗口**单向**扩到包含起始读数。

    为什么必须做：`--abs-limits` 给的是 `ARM_SOFT_LIMITS` 换算来的**绝对**区间，
    而臂实际可能停在区间外（例如测绘/上次急停停在机械限位上）。此时限幅器会把
    目标钳到**边界**——而边界正好在「越界的那一侧」，等于把臂**继续往机械限位推**；
    同时 `enable()` 会因越界 `_record_error()`，看门狗的 `get_issues()` 一读就急停。
    与 `teleop.py` / `teleop_cartesian.py` 的同名能力同构：**只放宽不缩小**。
    """
    try:
        lim = arm.limiter.limit_of(target_id)
    except Exception:  # noqa: BLE001
        return []
    if getattr(lim, "relative_window", True):
        return []
    m = float(start[target_id])
    lo, hi = float(lim.pos_min), float(lim.pos_max)
    nlo, nhi = min(lo, m), max(hi, m)
    if (nlo, nhi) == (lo, hi):
        return []
    lim.pos_min, lim.pos_max = nlo, nhi
    lim.relative_window = False
    if verbose:
        side = "下限" if m < lo else "上限"
        edge = lo if m < lo else hi
        print("  ⚠ 起始姿态超出绝对软限位表 ARM_SOFT_LIMITS，已把 ID{} 的窗口**单向**"
              "扩到包含当前读数：".format(target_id))
        print("      ID{} 读数={:+.4f}  超{} {:+.4f}（{:+.4f} → {:+.4f}）".format(
            target_id, m, side, abs(m - edge), edge, m))
        print("      ↳ 只在此方向扩到当前位置，不能再往外走；"
              "若确定是映射/零位标定错误，请立刻按 q / Ctrl-C 退出。")
    return [(target_id, m, (lo, hi), (nlo, nhi))]


def refresh_reference(arm, start, ids, verbose=True):
    """
    使能后用**连续位置**刷新参考 `start`（就地修改），并返回 `stale` / `shifts`。

    为什么必须做：`start` 是使能**之前**、臂还失能时读的。从读表到 `enable()`
    之间臂会被重力 / 手托移动（本机实测 ID5 差 0.414 rad、ID3 差 0.109 rad），
    而目标、限幅器、看门狗都拿 `enable()` 之后的值当基准 —— 拿旧值当基准会让
    看门狗一上来就判「保持关节下坠」急停（实际首帧 Δ=−0.0001，臂在完美跟踪）。

    顺带把**相对窗口**（`relative_window=True`，语义是「实测位置 ± 窗口」）
    重定心到刷新后的实测位置；绝对窗口（`ARM_SOFT_LIMITS`）不平移
    （`rebase_relative` 自己会跳过）。

    返回 `(stale, shifts)`：`stale` 是刷新前的副本，`shifts` 是各关节的平移量。
    """
    stale = dict(start)
    fb = arm.get_feedback()
    for mid in ids:
        f = fb.get(mid)
        if f and f.get("position_rad") is not None:
            start[mid] = float(f["position_rad"])
    shifts = {}
    for mid in ids:
        try:
            lim = arm.limiter.limit_of(mid)
        except Exception:  # noqa: BLE001
            continue
        if not getattr(lim, "relative_window", True):
            continue
        shifts[mid] = start[mid] - 0.5 * (float(lim.pos_min) + float(lim.pos_max))
    try:
        arm.limiter.rebase_relative(shifts)
    except Exception:  # noqa: BLE001
        pass
    if verbose:
        for mid in ids:
            if abs(start[mid] - stale[mid]) > 1e-4:
                print("        ↳ ID{} 参考刷新（使能前 {:+.4f} → 使能后 {:+.4f}）".format(
                    mid, stale[mid], start[mid]))
    return stale, shifts


# ---------------------------------------------------------------------------
# 看门狗
# ---------------------------------------------------------------------------
class Watchdog(threading.Thread):
    """
    独立线程监控运动安全，任一条件触发即 `emergency_stop()`。

    监控项：
      * 控制循环心跳超时 —— 通信卡死，电机可能收不到新指令
      * 反馈异常 —— 故障位 / 过温 / 位置越界 / 模式异常
      * 保持关节掉队 —— 偏离目标超过 sag，说明 kp 撑不住重力
    """

    def __init__(self, arm, start, target_id, args):
        super().__init__(name="jog-watchdog", daemon=True)
        self.arm = arm
        # ⚠️ 不能叫 self.start —— 会覆盖 threading.Thread.start()
        self.start_pos = dict(start)
        self.target_id = target_id
        self.args = args
        self.reason = None
        # 绝对限位（--abs-limits）下「起始 ± range」不再是活动边界（边界是
        # ARM_SOFT_LIMITS 换算来的绝对区间），此时**不能**再用 range×1.5 卡行程，
        # 否则从限位处展开只需挪 0.2 rad 就被急停。
        try:
            self.target_relative = bool(
                getattr(arm.limiter.limit_of(target_id), "relative_window", True))
        except Exception:  # noqa: BLE001
            self.target_relative = True
        # ⚠️ 不能叫 self._stop —— 会覆盖 threading.Thread._stop()，
        #    导致 join() 时 `TypeError: 'Event' object is not callable`
        self._stop_evt = threading.Event()

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.wait(self.args.watch_interval):
            if self.reason:
                return

            age = self.arm.heartbeat_age()
            if age > self.args.heartbeat_timeout:
                self._trip("控制循环心跳超时 {:.2f}s（通信卡死）".format(age))
                return

            for mid, issues in self.arm.get_issues().items():
                if issues:
                    self._trip("ID{} 反馈异常：{}".format(mid, "；".join(issues)))
                    return

            fb = self.arm.get_feedback()
            for mid, f in fb.items():
                pos = f.get("position_rad")
                if pos is None:
                    continue
                dev = abs(pos - self.start_pos[mid])
                if mid == self.target_id:
                    if self.target_relative and dev > self.args.range * 1.5:
                        self._trip(
                            "点动关节 ID{} 偏离起始位置 {:.3f} rad（超窗口 1.5 倍）".format(
                                mid, dev
                            )
                        )
                        return
                elif dev > self.args.sag:
                    self._trip(
                        "保持关节 ID{} 偏离目标 {:.3f} rad（超 sag {:.3f}，"
                        "kp 撑不住重力，臂在下坠）".format(mid, dev, self.args.sag)
                    )
                    return

    def _trip(self, reason):
        self.reason = reason
        print("\n\n[看门狗] 触发急停：{}".format(reason))
        try:
            self.arm.emergency_stop(verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("[看门狗] 急停过程出错：{}".format(exc))
        print("[看门狗] 已停止控制循环、发送零力矩并失能。请立即托住机械臂。")


# ---------------------------------------------------------------------------
# 状态打印
# ---------------------------------------------------------------------------
def print_table(start, target_id):
    print("\n  关节  电机型号    起始位置(rad)     点动窗口(rad)        角色")
    print("  " + "-" * 68)
    for mid in sorted(start):
        mt = ARM_MOTOR_TYPES.get(mid)
        mtn = MOTOR_TYPE_NAMES.get(mt, "?") if mt else "?"
        params = MOTOR_PARAMS.get(mt)
        rng = "±{:.3f}".format(params.p_max) if params else "?"
        if mid == target_id:
            print("   ID{}   {:<8}   {:+9.4f}      {:<16}  ← 点动".format(
                mid, mtn, start[mid], "窗口 ±见下"))
        else:
            print("   ID{}   {:<8}   {:+9.4f}      {:<16}    保持".format(
                mid, mtn, start[mid], "量程 " + rng))
    print()


def print_state(arm, start, target_id, args):
    tgt = arm.get_target()
    fb = arm.get_feedback()
    print("\n  " + "-" * 74)
    for mid in sorted(start):
        f = fb.get(mid) or {}
        pos = f.get("position_rad")
        vel = f.get("velocity_rad_s")
        tq = f.get("torque_nm")
        temp = f.get("temperature_c")
        t = tgt.get(mid)
        mark = "←" if mid == target_id else " "
        if pos is None:
            print("  {} ID{}  --（无反馈）".format(mark, mid))
            continue
        print("  {} ID{}  位置 {:+.4f}  目标 {}  Δ {:+.4f}  速度 {:+.3f}  "
              "力矩 {:+.3f}Nm  {:.0f}℃".format(
                  mark, mid, pos,
                  "{:+.4f}".format(t) if t is not None else "  --  ",
                  pos - t if t is not None else 0.0,
                  vel or 0.0, tq or 0.0, temp or 0.0))
    print("  " + "-" * 74)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Stage 1 单关节极小幅度点动（安全等级最高）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--port", default=None, help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                   help="全部关节 ID（都会被使能以保持姿态）")
    p.add_argument("--id", type=int, default=1, help="要**点动**的关节 ID")

    g = p.add_argument_group("运动限制（保守初值，见文档 §7.2）")
    g.add_argument("--step", type=float, default=0.05, help="单次点动步长 rad")
    g.add_argument("--range", type=float, default=0.15,
                   help="目标关节相对起始位置的活动半径 rad")
    g.add_argument("--speed", type=float, default=0.10, help="速度上限 rad/s")
    g.add_argument("--torque", type=float, default=1.0, help="前馈力矩上限 N·m")
    g.add_argument("--max-step", type=float, default=0.005,
                   help="单帧目标最大增量 rad（默认 0.005 @100Hz = 0.5 rad/s 上限内）")
    g.add_argument("--kp", type=float, default=20.0, help="位置环 Kp")
    g.add_argument("--kd", type=float, default=1.0, help="阻尼 Kd")
    g.add_argument("--kp-max", type=float, default=50.0)
    g.add_argument("--kd-max", type=float, default=5.0)
    g.add_argument("--sag", type=float, default=0.15,
                   help="保持关节允许的重力下垂量 rad，超过即急停")
    g.add_argument("--abs-limits", action="store_true",
                   help="表内关节（ID1~ID5）改用绝对软限位表 ARM_SOFT_LIMITS；"
                        "**必须同时给 --mapping**（该表是 URDF 空间的值，"
                        "需用 sign/m0 换算到电机读数空间）")
    g.add_argument("--mapping", default=None,
                   help="sign_identify --solve --out 的辨识结果 JSON（--abs-limits 必需）")
    g.add_argument("--loop-hz", type=float, default=100.0)
    g.add_argument("--cmd-timeout", type=float, default=0.02)

    g2 = p.add_argument_group("看门狗")
    g2.add_argument("--watch-interval", type=float, default=0.1)
    g2.add_argument("--heartbeat-timeout", type=float, default=0.5)

    p.add_argument("--dry-run", action="store_true",
                   help="只读读取起始位置并打印，不使能、不运动")
    p.add_argument("--yes", action="store_true", help="跳过交互确认")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(BANNER)

    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    if args.id not in args.ids:
        print("--id {} 不在 --ids {} 内".format(args.id, args.ids))
        return 2

    # ---- 串口 ----
    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口 ...")
        port, _details = find_at_port(baudrate=args.baudrate, probe_id=args.ids[0])
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}\n".format(port))

    # ---- 映射（sign/m0）：绝对限位要用它换算到电机读数空间 ----
    motor_soft = None
    if args.abs_limits:
        if not args.mapping:
            print("✗ --abs-limits 需要 --mapping：ARM_SOFT_LIMITS 是 **URDF 关节角 q** 的约束，")
            print("  而限位器比较的是**电机读数 m**（差 m = m0 + sign×q）。")
            print("  直接套用会算错边界（本机 ID2 会多出约 1.49 rad → 撞硬限位）。")
            return 2
        try:
            mp = load_mapping(args.mapping, require_solvable=True)
        except GravityError as exc:
            print("✗ 映射不可用，已中止：{}".format(exc))
            return 2
        motor_soft = motor_limits_from_soft(mp["sign"], mp["m0"])
        print("[绝对限位] 已按 sign/m0 换算到电机读数空间：")
        for mid in sorted(motor_soft):
            print("    ID{} 读数范围 [{:+.4f}, {:+.4f}] rad".format(mid, *motor_soft[mid]))

    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    params_map = arm_params_map()

    # ---- 只读读起始位置 ----
    arm = Arm(transport, build_limits({m: 0.0 for m in args.ids}, args.id, args, motor_soft),
              params_map, loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    try:
        transport.open()
        print("[只读] 读取 {} 个关节的起始位置 ...".format(len(args.ids)))
        start = arm.read_positions(args.ids, timeout=0.3)
    finally:
        transport.close()

    missing = [m for m in args.ids if start.get(m) is None]
    if missing:
        print("\n以下关节无响应：{}".format(missing))
        print("请检查接线 / CAN ID / 供电后重试。")
        return 4
    print_table(start, args.id)

    if args.dry_run:
        print("--dry-run：仅只读读取，未使能、未运动。退出。")
        return 0

    # ---- 确认 ----
    if not args.yes:
        print("即将使能全部 {} 个关节并点动 ID{}。".format(len(args.ids), args.id))
        if args.abs_limits:
            print("点动窗口：ID{} 绝对软限位 [{:+.4f}, {:+.4f}] rad（起始姿态若在区间外"
                  "会**单向**扩到当前位置）；速度上限 {:.3f} rad/s；力矩上限 {:.2f} N·m".format(
                      args.id, *motor_soft.get(args.id, (float("nan"),) * 2),
                      args.speed, args.torque))
        else:
            print("点动窗口：ID{} 起始位置 ± {:.3f} rad；速度上限 {:.3f} rad/s；"
                  "力矩上限 {:.2f} N·m".format(args.id, args.range, args.speed, args.torque))
        print("⚠️ 使能前的读数只是**预读**（臂还失能、可能被手托/重力移动）；"
              "使能后会以连续位置刷新参考，看门狗以刷新后的值为准。")
        print("⚠️ 失能退出时机械臂会因重力下坠，请提前托住。")
        ans = input("\n确认已做好安全准备？输入 yes 继续：").strip().lower()
        if ans != "yes":
            print("已取消。")
            return 0

    # ---- 使能 + 点动 ----
    limits = build_limits(start, args.id, args, motor_soft)
    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    arm = Arm(transport, limits, params_map,
              loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    wd = None
    try:
        transport.open()
        arm.enable(kp=args.kp, kd=args.kd, settle=0.3, verbose=True)
        # ---- 使能后以**连续位置**刷新参考（见 refresh_reference 文档）----
        refresh_reference(arm, start, args.ids, verbose=True)
        # 起始姿态可能在绝对软限位之外 → 先单向扩窗，再清掉 enable() 记下的
        # 越界故障位；否则限幅器把目标钳到边界（＝继续往机械限位推），
        # 且看门狗读到历史故障位会立刻急停。
        widen_abs_to_start(arm, start, args.id, verbose=True)
        try:
            arm.clear_issues()
        except Exception:  # noqa: BLE001
            pass
        _lim = arm.limiter.limit_of(args.id)
        print("\n[窗口] ID{} 允许范围 [{:+.4f}, {:+.4f}] rad（{}）".format(
            args.id, _lim.pos_min, _lim.pos_max,
            "相对：起始 ± {:.3f}".format(args.range)
            if getattr(_lim, "relative_window", True) else "绝对软限位 ARM_SOFT_LIMITS"))
        print("[窗口] 其余关节允许下垂 ± {:.3f} rad，超过即急停".format(args.sag))

        wd = Watchdog(arm, start, args.id, args)
        wd.start()

        print_state(arm, start, args.id, args)
        print("\n命令: + / - / ++ / -- / z(回起始) / p(状态) / q(退出)")
        print("当前目标 = 起始位置（首帧保护，输出力矩≈0）\n")

        while True:
            if wd.reason:
                break
            try:
                cmd = input("jog> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if cmd in ("q", "quit", "exit"):
                break
            if cmd in ("p", ""):
                print_state(arm, start, args.id, args)
                continue

            cur = arm.get_target(args.id)
            if cmd == "+":
                new = cur + args.step
            elif cmd == "-":
                new = cur - args.step
            elif cmd == "++":
                new = cur + 2 * args.step
            elif cmd == "--":
                new = cur - 2 * args.step
            elif cmd == "z":
                new = start[args.id]
            else:
                print("未知命令：{}".format(cmd))
                continue

            # 窗口取**限幅器实际生效**的区间：--abs-limits 时是绝对软限位
            # （可能已被 widen_abs_to_start 单向扩到起始读数），否则是「起始 ± range」
            lo, hi = _lim.pos_min, _lim.pos_max
            if new < lo - 1e-9 or new > hi + 1e-9:
                print("拒绝：目标 {:+.4f} 超出活动窗口 [{:+.4f}, {:+.4f}]".format(
                    new, lo, hi))
                continue

            arm.set_target(args.id, new)
            print("目标 → {:+.4f} rad（软限位内，增量钳制自动限速）".format(new))
            time.sleep(max(0.3, args.step / max(args.speed, 1e-6)) + 0.2)
            print_state(arm, start, args.id, args)

    except ArmError as exc:
        print("\n[拒绝执行] {}".format(exc))
        return 5
    finally:
        if wd is not None:
            wd.stop()
            # 看门狗可能正在执行急停（reason 先置位、急停随后执行），等它收尾再失能
            wd.join(timeout=2.0)
        print("\n[退出] 停止控制循环并失能 ...")
        try:
            arm.disable(verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("[退出] 失能出错：{}".format(exc))
        transport.close()
        if wd is not None and wd.reason:
            print("[退出] 本次因看门狗急停结束：{}".format(wd.reason))
        print("[退出] ⚠️ 电机已失能，机械臂会因重力下坠。")
        errs = arm.get_errors()
        if errs:
            print("[退出] 控制循环记录的问题（{} 条，显示前 5 条）：".format(len(errs)))
            for e in errs[:5]:
                print("        " + e)
        print("[退出] 钳制统计：{}".format(arm.limiter.summary()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
