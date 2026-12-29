# -*- coding: utf-8 -*-
"""
断电重启回零（homing）—— 上电后把机械臂从任意姿态安全移回 home 姿态

为什么需要
----------
零位标定（`set_zero.py`）把 home 姿态写进电机 Flash 后，掉电重启位置基准不丢；
但重启后臂停在**上次断电时的任意姿态**。本模块把它**分关节顺序**移回 home，
全部运动仍走 `SafetyLimiter`（绝对软限位表 + 增量钳制 + 限速 + 限矩）。

安全设计（文档 §7.8）
--------------------
1. **门禁**：任一关节 `zero_sta=0`（零位未标定）→ 拒绝回零（除非 `--force`），
   绝对 home 目标在未标定时没有参照
2. **绝对软限位**：`safety.default_limits()`（URDF ∩ config.yaml 交集，文档 §7.2）；
   home 目标超出该表的关节直接拒绝下发
3. **顺序回零**：默认远端→近端（ID5→ID1），一次只动一个关节
4. **慢速**：默认 0.15 rad/s（`max_step` 与 `max_vel` 双重限制，增量钳制自动斜坡）
5. **看门狗**：心跳超时 / 反馈异常 / 保持误差 >0.35 rad / 速度 >0.6 rad/s → 急停
6. **退出必失能**（或 `--hold` 保持位姿退出，供上层接管）

用法
----
    python -m arm_control.homing --selftest              # 离线自检
    python -m arm_control.homing --port COM10 --dry-run  # 只读：打印回零计划
    python -m arm_control.homing --port COM10            # 顺序回零

注意：
  * home 姿态默认 = URDF q=0（`--home` 可改，5 个 URDF 坐标）；
  * 换算约定见 `motor_targets()`：``q_urdf = sign × (m − m0)``
    ⇒ ``m = m0 + sign × q_urdf``。**零位偏移 `m0` 不能漏** ——
    只做 ``sign × q`` 会让 ID2 整整偏 1.49 rad（见 `motor_targets` 的说明）。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.arm import Arm
    from arm_control.safety import SafetyViolation
    from arm_control.gravity import (
        DEFAULT_JOINT_MAP,
        DEFAULT_JOINT_SIGNS,
        load_mapping,
    )
    from arm_control.protocol import (
        ARM_MOTOR_LIMITS, ParamIndex,
        arm_params_map,
        soft_limit_of,
    )
    from arm_control.safety import default_limits
    from arm_control.transport import ATTransport, find_at_port
else:
    from .arm import Arm
    from .safety import SafetyViolation
    from .gravity import DEFAULT_JOINT_MAP, DEFAULT_JOINT_SIGNS, load_mapping
    from .protocol import (
        ARM_MOTOR_LIMITS, ParamIndex,
        arm_params_map,
        soft_limit_of,
    )
    from .safety import default_limits
    from .transport import ATTransport, find_at_port


#: 本机默认的 `sign/m0` 辨识结果（`sign_identify --solve --out` 的产物）。
#: `motor_targets()` 不给 `m0` 时从这里读 —— 它是「真零位在哪」的唯一来源。
DEFAULT_MAPPING = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "sign_mapping.json")


# ---------------------------------------------------------------------------
# 目标换算与门禁（纯函数，自检覆盖）
# ---------------------------------------------------------------------------
def load_m0(path=None):
    """
    读 `sign_mapping.json` 里的 `m0`（电机 ID → 零位偏移，int 键）。

    读不到（文件缺失 / 没辨识过 / 没有 m0 字段）直接抛 `ValueError` ——
    这是 **fail-closed**：没有 `m0` 就不知道真零位在哪，宁可拒绝回零，
    也不能像旧实现那样默认 `m = 0`（本机 ID2 会整整偏 1.49 rad，
    正好把目标送到上机械限位上）。
    """
    p = path or DEFAULT_MAPPING
    try:
        mp = load_mapping(p)
    except Exception as exc:  # noqa: BLE001 —— 统一收敛成「没有 m0」这一种语义
        raise ValueError(
            "读不到零位偏移 m0（{}：{}）。回零目标必须按 m = m0 + sign×q 算，"
            "请先跑 sign_identify --solve --out".format(p, exc))
    m0 = mp.get("m0") or {}
    if not m0:
        raise ValueError("{} 里没有 m0 字段，无法确定真零位".format(p))
    return {int(k): float(v) for k, v in m0.items()}


def motor_targets(home_q, joint_signs=None, m0=None):
    """
    URDF home 坐标 → 电机目标角（**电机连续读数**口径）。

    约定（与 `gravity` 的力矩符号一致，见信息汇总 §11.4）：
        q_urdf = sign × (m − m0)   ⇒   m = m0 + sign × q_urdf

    ⚠️ 只做 ``sign × q`` 而**漏掉 `m0`** 是本项目已踩过的坑（2026-09-23 §B5）：
       本机 ID2 的 m0 = −1.4924，按 `m = 0` 回零整整偏 1.49 rad，正好顶到上机械限位。
       `arm_control/lerobot` 侧已用正确式并有自检锁死，这里补齐同一条。

    Args:
        home_q:       {电机ID: URDF 关节角 q}
        joint_signs:  方向符号，缺省 `gravity.DEFAULT_JOINT_SIGNS`
        m0:           {电机ID: 零位偏移}；**缺省从 `DEFAULT_MAPPING` 读**，
                      读不到抛 `ValueError`（不猜零位）

    Returns:
        {电机ID: 电机目标读数 m}
    """
    signs = joint_signs or DEFAULT_JOINT_SIGNS
    zeros = load_m0() if m0 is None else {int(k): float(v) for k, v in m0.items()}
    out = {}
    for mid, q in home_q.items():
        mid = int(mid)
        if mid not in zeros:
            raise ValueError("ID{} 缺零位偏移 m0，无法换算回零目标".format(mid))
        out[mid] = zeros[mid] + float(signs.get(mid, 1.0)) * float(q)
    return out


def check_problems(targets, zero_states=None, *, limits=None):
    """
    回零前的门禁检查，返回问题列表（空列表 = 放行）。

    * 目标必须在绝对软限位表内（表外关节 / 越界目标都拒绝）
    * zero_states 给出时，任一关节 zero_sta=0 → 零位未标定
    """
    problems = []
    for mid, tgt in sorted(targets.items()):
        span = soft_limit_of(mid) if limits is None else limits.get(mid)
        if span is None:
            problems.append(
                "ID{} 不在软限位表 ARM_SOFT_LIMITS 内（夹爪不参与回零）".format(mid))
            continue
        lo, hi = span
        if not (lo <= tgt <= hi):
            problems.append(
                "ID{} 目标 {:+.3f} rad 超出软限位 [{:+.3f}, {:+.3f}]".format(
                    mid, tgt, lo, hi))
    if zero_states:
        for mid, sta in sorted(zero_states.items()):
            if not sta:
                problems.append("ID{} 零位未标定（zero_sta=0），绝对目标无参照".format(mid))
    return problems


def plan_rows(cur, targets, speed):
    """生成回零计划表行：当前角 / 目标角 / 行程 / 预计时间"""
    rows = []
    for mid in sorted(targets, reverse=True):   # 远端→近端展示
        c = cur.get(mid)
        t = targets[mid]
        delta = None if c is None else t - c
        eta = None if (c is None or speed <= 0) else abs(delta) / speed
        rows.append({"mid": mid, "cur": c, "target": t, "delta": delta, "eta": eta})
    return rows


# ---------------------------------------------------------------------------
# 看门狗
# ---------------------------------------------------------------------------
class HomingWatchdog(threading.Thread):
    """
    独立线程监控回零安全，任一条件触发即 `emergency_stop()`。

    监控项（与 pose_check.PoseWatchdog 同思路）：
      * 控制循环心跳超时
      * 反馈异常（故障 / 过温 / 越界 / 模式异常 / 无反馈）
      * 保持误差 |实测 − 目标| > hold_err 连续 vel_persist 帧
      * |速度| > vel_max 连续 vel_persist 帧
    """

    def __init__(self, arm, ids, hold_err=0.35, vel_max=0.6, vel_persist=6,
                 watch_interval=0.05, heartbeat_timeout=1.0):
        super().__init__(name="homing-watchdog", daemon=True)
        self.arm = arm
        self.ids = list(ids)
        self.hold_err = float(hold_err)
        self.vel_max = float(vel_max)
        self.vel_persist = int(vel_persist)
        self.watch_interval = float(watch_interval)
        self.heartbeat_timeout = float(heartbeat_timeout)
        self.reason = None
        self._stop_evt = threading.Event()

    def stop(self):
        self._stop_evt.set()

    def _trip(self, reason):
        if self.reason is None:
            self.reason = reason
            print("\n[看门狗] 触发急停：{}".format(reason))
            try:
                self.arm.emergency_stop(verbose=False)
            except Exception as exc:            # 急停本身失败也要把原因留下
                print("[看门狗] 急停发送异常：{}".format(exc))

    def run(self):
        bad_pos = {mid: 0 for mid in self.ids}
        bad_vel = {mid: 0 for mid in self.ids}
        while not self._stop_evt.is_set() and self.reason is None:
            try:
                age = self.arm.heartbeat_age()
                if age is not None and age > self.heartbeat_timeout:
                    self._trip("控制循环心跳超时 {:.2f}s".format(age))
                    break
                for mid in self.ids:
                    issues = self.arm.get_issues(mid)
                    if issues:
                        self._trip("ID{} 反馈异常：{}".format(mid, " | ".join(issues)))
                        break
                    fb = self.arm.get_feedback(mid)
                    tgt = self.arm.get_target(mid)
                    if fb is None or tgt is None:
                        continue
                    # 保持误差的参照取「限幅器本帧实际下发的斜坡值」而非最终目标：
                    # 长行程慢速回零时，最终目标可能还差 1 rad 以上，用它会一路
                    # 判成"撑不住"直接急停。以斜坡值为准仍然能抓到真下垂/卡阻
                    # （电机跟不上它此刻被要求守住的位置）。
                    ref = None
                    cmd_of = getattr(self.arm, "get_command", None)
                    if cmd_of is not None:
                        ref = cmd_of(mid)
                    if ref is None:
                        ref = tgt
                    err = abs(fb["position_rad"] - ref)
                    if err > self.hold_err:
                        bad_pos[mid] += 1
                    else:
                        bad_pos[mid] = 0
                    if bad_pos[mid] >= self.vel_persist:
                        self._trip("ID{} 保持误差 {:+.3f} rad 超限（撑不住？）".format(
                            mid, fb["position_rad"] - tgt))
                        break
                    if abs(fb["velocity_rad_s"]) > self.vel_max:
                        bad_vel[mid] += 1
                    else:
                        bad_vel[mid] = 0
                    if bad_vel[mid] >= self.vel_persist:
                        self._trip("ID{} 速度 {:+.3f} rad/s 超限".format(
                            mid, fb["velocity_rad_s"]))
                        break
            except Exception as exc:
                self._trip("看门狗自身异常：{}".format(exc))
                break
            time.sleep(self.watch_interval)


# ---------------------------------------------------------------------------
# 核心流程（无交互；voice / 网页控制台可复用）
# ---------------------------------------------------------------------------
def home_to(arm, targets, order=None, settle_tol=0.02, settle_vel=0.02,
            joint_timeout=None, speed=0.15, hold_err=0.35, vel_max=0.6,
            vel_persist=6, watch_interval=0.05, heartbeat_timeout=1.0,
            verbose=True):
    """
    顺序回零（前提：`arm` 已 `enable()`）。

    Args:
        targets: {电机ID: 目标角 rad}（用 `motor_targets()` 换算）
        order:   回零顺序（默认远端→近端 = 按 ID 降序）

    Returns:
        {"ok": bool, "reason": str, "reached": {mid: bool}, "watchdog": reason|None}
    """
    ids = list(order) if order else sorted(targets, reverse=True)
    reached = dict.fromkeys(ids, False)

    def reject(reason):
        return {"ok": False, "reason": reason, "reached": reached, "watchdog": None}

    if (not ids or len(ids) != len(set(ids)) or not set(ids).issubset(targets)
            or not math.isfinite(speed) or speed <= 0
            or (joint_timeout is not None and (not math.isfinite(joint_timeout) or joint_timeout <= 0))):
        return reject("[HOME_INPUT] 回零关节、速度或超时无效")
    limits = {}
    for mid in ids:
        try:
            limit = arm.limiter.limit_of(mid)
            target = float(targets[mid])
        except (KeyError, TypeError, ValueError, AttributeError, SafetyViolation) as exc:
            return reject(f"[HOME_LIMIT] ID{mid} 无有效限位或目标：{exc}")
        if not math.isfinite(target) or not limit.pos_min <= target <= limit.pos_max or limit.max_vel <= 0:
            return reject(f"[HOME_LIMIT] ID{mid} 回零目标超出当前电机行程或无允许速度")
        limits[mid] = limit

    def measured_positions():
        fresh = getattr(arm, "fresh_positions", None)
        feedback = arm.get_feedback() or {}
        result = fresh(ids) if fresh else {m: (feedback.get(m) or {}).get("position_rad") for m in ids}
        return {m: float(result[m]) for m in ids if result.get(m) is not None and math.isfinite(result[m])}

    if not arm.is_enabled or len(measured_positions()) != len(ids):
        return reject("[HOME_FEEDBACK] 未使能或无完整新鲜位置")

    wd = HomingWatchdog(arm, ids, hold_err=hold_err, vel_max=vel_max,
                        vel_persist=vel_persist, watch_interval=watch_interval,
                        heartbeat_timeout=heartbeat_timeout)
    wd.start()
    reason = None
    old_velocities = {mid: lim.max_vel for mid, lim in limits.items()}
    try:
        for mid in ids:
            tgt = float(targets[mid])
            limits[mid].max_vel = min(old_velocities[mid], speed)
            if verbose:
                print("  [回零] ID{} → {:+.4f} rad".format(mid, tgt))
            arm.set_target(mid, tgt)
            t0 = time.monotonic()
            timeout = joint_timeout
            if timeout is None:
                cur = (arm.get_feedback(mid) or {}).get("position_rad", 0.0)
                timeout = max(abs(tgt - cur) / limits[mid].max_vel * 2.0 + 3.0, 8.0)
            while time.monotonic() - t0 < timeout:
                if wd.reason:
                    reason = wd.reason
                    break
                if not arm.is_running:
                    reason = "控制循环已停止（{}）".format(
                        arm.get_errors()[:1] or "未知原因")
                    break
                fb = arm.get_feedback(mid)
                current = measured_positions().get(mid)
                if current is not None and fb is not None and abs(current - tgt) < settle_tol \
                        and abs(fb["velocity_rad_s"]) < settle_vel:
                    reached[mid] = True
                    break
                time.sleep(0.02)
            if reason:
                break
            if not reached[mid]:
                reason = "[HOME_TIMEOUT] ID{} 回零超时（{:.2f}s 未到位）".format(mid, timeout)
                break
            if verbose:
                fb = arm.get_feedback(mid)
                pos = fb["position_rad"] if fb else float("nan")
                print("        到位：实测 {:+.4f} rad（误差 {:+.4f}）".format(
                    pos, (pos - tgt) if fb else float("nan")))
    except (Exception, KeyboardInterrupt):
        reason = "[HOME_INTERRUPTED] 回零发生异常或被中断"
        raise
    finally:
        wd.stop()
        wd.join(timeout=3.0)
        try:
            if reason and arm.is_enabled and arm.is_running:
                positions = measured_positions()
                if len(positions) == len(ids) and all(limits[m].pos_min <= value <= limits[m].pos_max
                                                     for m, value in positions.items()):
                    try:
                        for m, value in positions.items():
                            arm.set_target(m, value)
                    except Exception:
                        arm.emergency_stop(verbose=False)
                else:
                    arm.emergency_stop(verbose=False)
        finally:
            for mid, original in old_velocities.items():
                limits[mid].max_vel = original
    return {"ok": reason is None and all(reached.values()),
            "reason": reason, "reached": reached, "watchdog": wd.reason}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def read_state(transport, ids, timeout=0.3):
    """只读读取各关节当前位置与零位状态（zero_sta）"""
    cur, zero = {}, {}
    for mid in ids:
        try:
            _i, pos = transport.read_param(mid, ParamIndex.MECH_POS, timeout=timeout)
            _i, sta = transport.read_param(mid, ParamIndex.ZERO_STA, timeout=timeout)
        except Exception:
            pos, sta = None, None
        cur[mid] = pos
        zero[mid] = sta
    return cur, zero


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="homing.py",
        description="断电重启回零：分关节顺序移回 home（默认 URDF q=0）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--home", type=float, nargs=5, metavar=("Q1", "Q2", "Q3", "Q4", "Q5"),
                   default=[0.0] * 5, help="home 姿态（URDF 坐标 rad，默认全 0）")
    p.add_argument("--order", type=int, nargs="+", default=None,
                   help="回零顺序（默认 ID5→ID1 远端→近端）")
    p.add_argument("--speed", type=float, default=0.15, help="回零速度 rad/s")
    p.add_argument("--max-step", type=float, default=0.005,
                   help="单帧目标最大增量 rad")
    p.add_argument("--kp", type=float, default=60.0, help="位置环 Kp（撑住重力）")
    p.add_argument("--kd", type=float, default=2.0, help="阻尼 Kd")
    p.add_argument("--kp-max", type=float, default=100.0)
    p.add_argument("--kd-max", type=float, default=10.0)
    p.add_argument("--hold-err", type=float, default=0.35,
                   help="允许的保持误差 rad（重力下垂余量）")
    p.add_argument("--vel-max", type=float, default=0.6, help="速度硬上限 rad/s")
    p.add_argument("--loop-hz", type=float, default=100.0)
    p.add_argument("--cmd-timeout", type=float, default=0.2)
    p.add_argument("--dry-run", action="store_true",
                   help="只读读取并打印回零计划，不使能、不运动")
    p.add_argument("--force", action="store_true",
                   help="零位未标定也强制回零（不建议）")
    p.add_argument("--hold", action="store_true",
                   help="回零完成后保持位姿退出（不失能，供上层接管）")
    p.add_argument("--yes", action="store_true", help="跳过交互确认")
    p.add_argument("--selftest", action="store_true", help="离线自检，不接硬件")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        return selftest()

    home_q = {mid: args.home[DEFAULT_JOINT_MAP[mid]] for mid in sorted(DEFAULT_JOINT_MAP)}
    mapping = load_mapping(DEFAULT_MAPPING, require_solvable=True)
    targets = motor_targets(home_q, joint_signs=mapping["sign"], m0=mapping["m0"])
    ids = sorted(targets)

    # ---- 串口 ----
    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口 ...")
        port, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}\n".format(port))

    # ---- 只读读取当前状态 ----
    probe = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    probe.open()
    try:
        cur, zero = read_state(probe, ids)
    finally:
        probe.close()

    missing = [m for m in ids if cur.get(m) is None]
    if missing:
        print("以下关节无响应：{}".format(missing))
        return 4

    # ---- 计划表 ----
    print("=" * 64)
    print("  回零计划（顺序：{}）".format(
        "→".join(str(m) for m in (args.order or sorted(ids, reverse=True)))))
    print("=" * 64)
    print("  ID | 当前 rad    | 目标 rad    | 行程     | 预计 s")
    for r in plan_rows(cur, targets, args.speed):
        print("  {:>2} | {:>+10.4f} | {:>+10.4f} | {:>+7.4f} | {:>6.1f}".format(
            r["mid"], r["cur"], r["target"], r["delta"], r["eta"]))
    print("  速度上限 {:.2f} rad/s，保持误差上限 {:.2f} rad".format(
        args.speed, args.hold_err))

    motor_limits = {mid: ARM_MOTOR_LIMITS[mid] for mid in ids}
    problems = check_problems(targets, zero if not args.force else None, limits=motor_limits)
    if problems:
        print("\n[拒绝回零]")
        for p_ in problems:
            print("  ✗ " + p_)
        if not args.force or any("软限位" in p_ or "不在" in p_ for p_ in problems):
            return 5
        print("  （--force：忽略零位未标定继续，目标仍受软限位约束）")
    if not args.force and any(not v for v in zero.values()):
        print("\n[提示] 检测到零位未标定；如确已标定过请用 --force，或先跑 set_zero.py")

    if args.dry_run:
        print("\n--dry-run：仅只读读取，未使能、未运动。退出。")
        return 0

    # ---- 确认 ----
    if not args.yes:
        print("\n" + "!" * 64)
        print("  即将使能并顺序回零（速度 {:.2f} rad/s）。".format(args.speed))
        print("  请确认：机械臂回零路径无障碍、周围无人、可随时断电。")
        print("!" * 64)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0

    # ---- 使能 + 回零 ----
    limits = default_limits(ids=ids, max_step=args.max_step, max_vel=args.speed,
                            kp_max=args.kp_max, kd_max=args.kd_max,
                            pos_margin=min(args.hold_err, .05))
    for limit in limits:
        limit.pos_min, limit.pos_max = motor_limits[limit.mid]
    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    arm = Arm(transport, limits, arm_params_map(),
              loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    try:
        transport.open()
        arm.enable(kp=args.kp, kd=args.kd, settle=0.3, verbose=True)
        result = home_to(arm, targets, order=args.order, speed=args.speed,
                         hold_err=args.hold_err, vel_max=args.vel_max)
        print("\n" + "=" * 64)
        if result["ok"]:
            print("  回零完成：{}".format(
                " ".join("ID{}={:+.3f}".format(m, targets[m]) for m in ids)))
        else:
            print("  回零失败：{}".format(result["reason"]))
        print("=" * 64)
        rc = 0 if result["ok"] else 6
    except Exception as exc:
        print("回零异常：{}".format(exc))
        rc = 7
    finally:
        if args.hold and arm.is_enabled:
            print("\n--hold：保持位姿退出（控制循环仍在跑，由上层接管/失能）。")
        else:
            try:
                if arm.is_enabled:
                    print("\n即将失能退出。⚠️ 请托住机械臂，防止因重力下坠！")
                arm.disable(verbose=True)
            except Exception as exc:
                print("失能退出异常：{}".format(exc))
        try:
            transport.close()
        except Exception:
            pass
    return rc


# ---------------------------------------------------------------------------
# 离线自检
# ---------------------------------------------------------------------------
def selftest():
    from arm_control.selftest_offline import MockTransport

    PASS, FAIL = "  [PASS]", "  [FAIL]"
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print("{} {}{}".format(PASS if ok else FAIL, name,
                               ("  " + detail) if detail else ""))
        return ok

    print("=" * 64)
    print("  homing 离线自检（不接硬件）")
    print("=" * 64)

    # ---- 纯函数 ----
    tg = motor_targets({1: 0.1, 2: -0.2, 3: 0.0, 4: 0.3, 5: -0.4},
                       m0={m: 0.0 for m in (1, 2, 3, 4, 5)})
    check("m0=0、sign=+1 时电机目标 = URDF 目标",
          abs(tg[1] - 0.1) < 1e-9 and abs(tg[2] + 0.2) < 1e-9)
    tg2 = motor_targets({1: 0.1}, joint_signs={1: -1.0}, m0={1: 0.0})
    check("sign=-1 时电机目标取反", abs(tg2[1] + 0.1) < 1e-9)

    # ⚠️ 回归锁：q=0 必须落到 m0，**不是** 0。旧实现漏了 m0，本机 ID2 会偏 1.49 rad。
    m0_real = load_m0()
    tg3 = motor_targets({m: 0.0 for m in m0_real}, m0=m0_real)
    check("q=0 ⇒ 电机目标等于当前标定 m0，不是电机角 0",
          tg3 == m0_real and abs(m0_real[2]) > 1e-6, str({k: round(v, 4) for k, v in tg3.items()}))
    for bad, tag in (({}, "空 m0"), ({1: 0.0}, "缺 ID2~ID5")):
        try:
            motor_targets({1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}, m0=bad)
            check("{} 时拒绝换算（fail-closed）".format(tag), False)
        except ValueError:
            check("{} 时拒绝换算（fail-closed）".format(tag), True)

    check("表内目标无问题", check_problems({1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}) == [])
    probs = check_problems({1: 99.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0})
    check("越界目标被拒", any("超出软限位" in p for p in probs), str(probs))
    probs = check_problems({6: 0.0})
    check("夹爪 ID6 不参与回零", any("不在软限位表" in p for p in probs))
    probs = check_problems({1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0},
                           zero_states={1: 1, 2: 0, 3: 1, 4: 1, 5: 1})
    check("零位未标定被拒", any("零位未标定" in p for p in probs))

    rows = plan_rows({1: 0.3, 5: -0.15}, {1: 0.0, 5: 0.0}, 0.15)
    row1 = [r for r in rows if r["mid"] == 1][0]
    check("计划表行程/时间正确",
          abs(row1["delta"] + 0.3) < 1e-9 and abs(row1["eta"] - 2.0) < 1e-6)
    check("计划表缺反馈关节行程为 None",
          all(r["cur"] is None and r["eta"] is None
              for r in plan_rows({1: 0.0}, {1: 0.0, 2: 0.0}, 0.15) if r["mid"] == 2))

    # ---- 核心流程（模拟传输层） ----
    params_map = arm_params_map()
    start = {1: 0.30, 2: 0.20, 3: -0.10, 4: 0.15, 5: -0.25}
    mock = MockTransport(start, params_map)
    limits = default_limits(ids=[1, 2, 3, 4, 5])
    arm = Arm(mock, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm.enable(kp=60.0, kd=2.0, settle=0.2, verbose=False)

    seq = []
    orig_set = arm.set_target

    def rec_set(mid, pos, **kw):
        seq.append(int(mid))
        return orig_set(mid, pos, **kw)
    arm.set_target = rec_set

    targets = {m: 0.0 for m in start}
    res = home_to(arm, targets, verbose=False)
    check("模拟臂回零成功", res["ok"], res["reason"] or "")
    check("按远端→近端顺序下发", seq[:5] == [5, 4, 3, 2, 1], str(seq[:5]))
    check("各关节最终接近目标",
          all(abs(mock.positions[m] - targets[m]) < 0.05 for m in targets),
          " ".join("ID{}={:+.3f}".format(m, mock.positions[m]) for m in sorted(targets)))
    check("看门狗未误触发", res["watchdog"] is None, str(res["watchdog"]))

    # ---- 看门狗：模拟 ID2 被重力拖走 → 必须急停 ----
    class SagMock(MockTransport):
        def request(self, comm_type, target_id, payload=b"", timeout=0.3,
                    match=None, data_area2=None):
            resp = super().request(comm_type, target_id, payload, timeout,
                                   match, data_area2)
            if target_id == 2:
                # 拖动发生在反馈生成之后 → 看门狗可见的反馈平衡点 = -拖动量
                # （50% 一阶跟随收敛后）。要超过 hold_err=0.35，拖动量必须
                # > 0.35，取 0.5（此前拖 0.08/0.3 时反馈只到 -0.08/-0.3，
                # 看门狗永远不触发，自检失败即此因）
                self.positions[2] -= 0.5
            return resp

    sag = SagMock({m: 0.0 for m in params_map}, params_map)
    arm2 = Arm(sag, default_limits(ids=[1, 2, 3, 4, 5]), params_map,
               loop_hz=200.0, cmd_timeout=0.05)
    arm2.enable(kp=60.0, kd=2.0, settle=0.2, verbose=False)
    res2 = home_to(arm2, {m: 0.0 for m in range(1, 6)}, verbose=False)
    check("保持关节下坠触发看门狗", res2["watchdog"] is not None,
          str(res2["watchdog"]))
    check("看门狗急停后循环停止", not arm2.is_running)

    arm.disable(verbose=False)

    total, passed = len(results), sum(results)
    print("\n  结果：{}/{} 通过{}".format(
        passed, total, "" if passed == total else "  ❌ 有失败项"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
