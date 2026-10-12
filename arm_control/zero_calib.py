# -*- coding: utf-8 -*-
"""
软件零位标定（zero_calib）—— 接管你扶着的姿态，稳定 N 秒后固化成「软件零位」

⚠️ 2026-10-10 语义修正（重要）：本脚本**不再改写 `m0`**
------------------------------------------------------------
`m0` 是 URDF 运动学锚点（`q_urdf = sign×(m_motor − m0)`），决定 FK/IK/软限位/
重力前馈的整个坐标系 —— 它只能来自 `sign_identify --solve` 的辨识，**绝不因
「用户把臂摆到了一个新姿态」而改动**。旧版把手持姿态读数写进 `m0`，等于把整个
URDF 框架平移过去：软限位错位 0.33 rad、正解错位、IK 方向系统性跑偏 ——
2026-10-10 用户反馈「电机2从软件零位后无法向下倒、死区多、动不动就奇异」的
根因就是它（先被 zero_calib 覆写 m0，再被全方向 σ_min 门禁拦住所有指令）。

本脚本现在的职责：把「用户摆定的软件零位姿态」固化成**两个独立字段**（先备份
旧 json 为 `.bak-<时间戳>`）：

    * `home_motor`  —— 零位姿态的**电机读数**（App 展示 `qz = sign×(m − home_motor)`）
    * `home_q`      —— 同一姿态的 **URDF 关节角**（raw 不折圈，恒满足
                       `m0 + sign×home_q == home_motor`，供 FK 复核）

`m0` / `sign` / 两张限位表一律不动 ⇒ 完全可逆，改错可还原。

实测佐证（为什么 m0 不能动，2026-10-09）：臂停在折叠位时，用旧 `m0` 正解得
末端 **z≈0.142 m**，与 `机械臂项目_信息汇总.md §7.11` 记录的真机折叠位
**z≈0.135 m** 吻合；而 URDF 在 `q=0` 的正解是 **z=0.427 m**（大臂抬起、小臂
水平伸展）。旧版若把折叠位读数写成 `m0`，模型会错 **285 mm** —— 2026-09-29
「逆运动学运动失控磕碎夹爪把手」就是这一类故障。
（2026-10-11 URDF 换真实支架 arm_v002b 后数字略变：q=0 正解 z=0.413 m、
折叠位 FK z=0.1385 m，仍与真机带 0.135~0.142 吻合——结论不变：m0 恒为
URDF 运动学零位的读数；但 α 与 m0 本身需再次重辨识/复核。）

流程
----
    1. 只读读一遍当前读数，打印限位余量表（不使能、不运动）
    2. 提示你把臂**保持在你要定为软件零位的姿态**，输入 YES
    3. 使能（kp/kd 撑住重力；**目标＝手持时的读数**，不产生运动）
    4. 你松手 → 连续 `--settle-s` 秒（默认 2.0）每个关节位移 < `--tol` ⇒ 成功
    5. 把**手持时的读数**写成 `home_motor`（并按当前 m0/sign 推导 `home_q`）
    6. 退出必失能（⚠️ 失能后会因重力下坠，请提前托住或让臂靠稳）

> `home_motor` 取「手持时的读数」而不是「接管后的读数」：接管瞬间电机会接管
> 自重，可能产生几十毫弧度的下垂（`Arm.enable()` 的零力矩探测所致）。下垂是
> **真实**的关节位移，应当体现在读数上，而不是被吸收进零位定义里。

⚠️ **运行前必须先让网页控制台「断开」** —— 串口被占用时本脚本打不开。

安全
----
  * 绝对限位用 `protocol.ARM_MOTOR_LIMITS`（**电机读数空间**，真机表），与
    `arm_web.app.build_measured_limits()` 同源；**不是** `ARM_SOFT_LIMITS`（URDF 空间，
    两者差 `m = m0 + sign×q` 的换算，混用会直接算错）
  * 全程走 `SafetyLimiter`：软限位 / 单帧增量 / 限速 / 限矩 / kp,kd 上限
  * **不写电机 Flash**（不跑 `Type 6 SET_ZERO`，见 §2.6）⇒ 完全可逆，改错可还原
  * 只新增/更新 `sign_mapping.json` 的 `home_motor` / `home_q`；`m0` / `sign` /
    两张限位表都不动

用法::
    python -m arm_control.zero_calib --port COM12 --dry-run   # 只读看现状
    python -m arm_control.zero_calib --port COM12             # 交互确认后执行
    python -m arm_control.zero_calib --selftest               # 离线自检，不接硬件
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.arm import Arm
    from arm_control.gravity import ARM_JOINT_IDS, GRIPPER_ID, load_mapping
    from arm_control.homing import read_state
    from arm_control.protocol import ARM_MOTOR_LIMITS, arm_params_map, max_torque_of
    from arm_control.safety import JointLimit
    from arm_control.transport import ATTransport, find_at_port
else:
    from .arm import Arm
    from .gravity import ARM_JOINT_IDS, GRIPPER_ID, load_mapping
    from .homing import read_state
    from .protocol import ARM_MOTOR_LIMITS, arm_params_map, max_torque_of
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port


#: 本机默认的 `sign/m0` 辨识结果（`sign_identify --solve --out` 的产物）
DEFAULT_MAPPING = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "sign_mapping.json")

# 限位参数：与 `arm_web/app.py` 的真机路径保持同源（数值在自检里锁住）
MAX_STEP = 0.02        # rad/帧
MAX_VEL = 0.5          # rad/s
KP_MAX = 60.0
KD_MAX = 5.0
FALLBACK_MAX_TORQUE = 3.0


def measured_limits(ids=None) -> list:
    """
    真机绝对限位：直接用 `ARM_MOTOR_LIMITS`（电机读数空间）。

    与 `arm_web.app.build_measured_limits()` 同源 —— `SafetyLimiter` 比较的对象就是
    电机连续读数 `position_rad`，所以这张表**无需 m0/sign 换算，零位未标定也能用**。
    """
    out = []
    for mid in (list(ids) if ids else sorted(ARM_MOTOR_LIMITS)):
        mid = int(mid)
        span = ARM_MOTOR_LIMITS.get(mid)
        if span is None:
            continue
        out.append(JointLimit(
            mid=mid,
            pos_min=float(span[0]),
            pos_max=float(span[1]),
            max_step=MAX_STEP,
            max_vel=MAX_VEL,
            max_torque=max_torque_of(mid, FALLBACK_MAX_TORQUE),
            kp_max=KP_MAX,
            kd_max=KD_MAX,
            pos_margin=0.05,
            relative_window=False,             # 绝对限位：不随起始位姿平移
            multi_turn=(mid != GRIPPER_ID),    # 夹爪单圈行程，不做 2π 平移
        ))
    return out


def margin_of(reading: float, span) -> float:
    """读数到该关节行程两端中较近那一端的距离（rad）；无表返回 nan"""
    if not span:
        return float("nan")
    lo, hi = float(span[0]), float(span[1])
    if lo <= reading <= hi:
        return min(reading - lo, hi - reading)
    return -min(abs(reading - lo), abs(reading - hi))   # 负值 = 已在行程外


def wrap_pi(v: float) -> float:
    """把角度差折到 (−π, π]。用于跨圈关节的「新旧 m0 差值」比较。

    ⚠️ 不折的话会被 2π 假象顶掉真实信号：2026-10-09 实测 ID5 的差值 +5.8075
       其实是 2π − 0.4756（同一物理角），而真正有意义的 ID2 +1.4906 / ID3 −1.0555
       反而排不上「最大」，几何提醒就报错了对象。
    """
    return (v + math.pi) % (2.0 * math.pi) - math.pi


def pose_deviation(held: dict, taken: dict, ids):
    """
    接管**前后**的位姿偏差；返回 `(最大偏差的关节, 最大偏差绝对值, 逐关节偏差)`。

    为什么必须有它：本脚本的「只读探测」与「使能接管」之间隔着用户输入 YES 的时间，
    臂可能已经掉了。2026-10-09 实机踩过 —— ID2 从 −0.0018 掉到 −1.0867（Δ1.08 rad），
    当时脚本照写不误，落盘的 `m0` 对应一个臂**已经不在**的姿态，进 IK 会整体错位。
    所以这个偏差必须在中途拦下来，而不是当成「下垂」写进表里。
    """
    dev = {int(m): float(taken[m]) - float(held[m]) for m in ids}
    worst_mid = max(dev, key=lambda m: abs(dev[m]))
    return worst_mid, abs(dev[worst_mid]), dev


def wait_settled(read_fn, ids, settle_s: float = 2.0, tol: float = 0.005,
                 timeout: float = 15.0):
    """
    停稳判定：连续 `settle_s` 秒内**每个**关节的读数位移都 < `tol` ⇒ 成功。

    `read_fn()` 需返回 `{电机ID: 电机读数}`；任一关节读不到直接判失败。
    任何一次超过 `tol` 的跳变都会**重置计时**（所以「动了 2 秒后又停住」不会被误判）。

    Returns:
        (ok: bool, detail) —— detail 是成功时的各关节最大漂移，或失败原因
    """
    t0 = time.time()
    ref = None
    stable_since = None
    drift = {}
    while time.time() - t0 < timeout:
        cur = read_fn()
        if not cur:
            return False, "读取反馈失败"
        for mid in ids:
            if cur.get(mid) is None:
                return False, "ID{} 无反馈".format(mid)
        if ref is None:
            ref, stable_since, drift = dict(cur), time.time(), {m: 0.0 for m in ids}
        else:
            d = {mid: abs(float(cur[mid]) - float(ref[mid])) for mid in ids}
            if max(d.values()) > tol:
                ref, stable_since = dict(cur), time.time()
                drift = {m: 0.0 for m in ids}
            else:
                for mid in ids:
                    drift[mid] = max(drift.get(mid, 0.0), d[mid])
                if time.time() - stable_since >= settle_s:
                    return True, drift
        time.sleep(0.02)
    return False, "{}s 内未停稳（位移始终超过 {:.4f} rad）".format(timeout, tol)


def write_home(path: str, held: dict, sign: dict = None, m0: dict = None,
               backup: bool = True, initial_zero: dict = None):
    """
    把软件零位写回 `sign_mapping.json` 的 `home_motor` / `home_q`（**m0 不动**）。

    * `home_motor` = `held`（零位姿态的电机读数）
    * `home_q`     = `sign×(held − m0)`（同一姿态的 URDF 关节角，raw 不折圈；
      恒满足 `m0 + sign×home_q == home_motor`，供 FK 复核）。某关节缺 sign 或
      m0 时跳过该关节的 `home_q`（`home_motor` 照写）。
    * `m0` / `sign` / 两张限位表一律不动 —— `m0` 是 URDF 运动学锚点，只能来自
      `sign_identify --solve`（旧版覆写 m0 是 2026-10-10「ID2 无法向下倒」的根因）。
    * `initial_zero` 仍作为纯记录字段写入（脚本启动瞬间的读数），另加时间戳。

    先整文件备份成 `<path>.bak-<时间戳>`，再用临时文件 + `os.replace` 原子替换，
    避免写一半掉电把标定文件写坏。返回备份路径（未备份则 None）。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("{} 不是 dict，拒绝写入".format(path))
    bak = None
    if backup:
        bak = "{}.bak-{}".format(path, time.strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(path, bak)
    home_motor = {str(int(k)): float(v) for k, v in sorted(held.items())}
    data["home_motor"] = home_motor
    sign = sign or {}
    m0 = m0 or {}
    home_q = {}
    for mid in sorted(held):
        s = sign.get(int(mid), sign.get(str(mid)))
        z = m0.get(int(mid), m0.get(str(mid)))
        if s is None or z is None:
            continue
        home_q[str(int(mid))] = float(s) * (float(held[mid]) - float(z))
    data["home_q"] = home_q
    data["home_calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if initial_zero:
        data["initial_zero"] = {str(int(k)): float(v)
                                for k, v in sorted(initial_zero.items())}
        data["initial_zero_at"] = data["home_calibrated_at"]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return bak


def probe_readings(port, ids, baudrate=921600):
    """
    开只读通道读一遍各关节电机读数；返回 `(读数 dict 或 None, 失败原因或 None)`。

    脚本要采样两次（初始零位 / 软件零位），所以抽出来 —— 两次都必须**现场重新读**，
    不能复用启动时那一份（见 `do_calibration` 的说明）。
    """
    p = ATTransport(port=port, baudrate=baudrate, read_only=True)
    try:
        p.open()
    except Exception as exc:  # noqa: BLE001
        return None, ("打不开串口 {}：{}\n"
                      "⚠️ 若网页控制台还连着，请先在网页上点「断开」再运行本脚本。").format(
                          port, exc)
    try:
        cur, _zero = read_state(p, ids)
    finally:
        p.close()
    missing = [m for m in ids if cur.get(m) is None]
    if missing:
        return None, "以下关节无响应：{}".format(missing)
    return cur, None


def do_calibration(read_fn, ids, held, args, mapping, initial_zero=None) -> int:
    """
    接管之后的全流程：**位姿一致性闸** → 停稳判定 → 写盘。返回退出码（0 = 已写盘）。

    抽成独立函数是为了让「闸」可以被自检覆盖 —— 这道闸是本脚本唯一能拦住
    「臂在输入 YES 期间掉了」的地方（2026-10-09 实机事故）。

    `held` 必须是**输入 YES 那一刻**现场读到的读数（＝软件零位），`initial_zero`
    是脚本启动瞬间的读数（＝初始零位）。两者都不能复用对方的采样：
    启动到 YES 之间臂可能已经掉了，复用会让写入的 `m0` 对应一个臂已经不在的姿态。
    """
    taken = read_fn()
    if any(taken.get(m) is None for m in ids):
        print("\n[中止] 接管后读不到反馈，未写盘。")
        return 8

    worst_mid, worst, dev = pose_deviation(held, taken, ids)
    print("\n  接管前 → 接管后 位姿核对（阈值 {:.4f} rad）：".format(args.pose_tol))
    for mid in ids:
        print("    ID{}  {:+.4f} → {:+.4f}   Δ{:+.4f}{}".format(
            mid, held[mid], taken[mid], dev[mid],
            "   ← 最大" if mid == worst_mid else ""))
    if worst > args.pose_tol:
        print("\n" + "!" * 72)
        print("  [中止] 接管前后位姿不一致：ID{} 差 {:.4f} rad > {:.4f}。".format(
            worst_mid, worst, args.pose_tol))
        print("  这不是重力下垂，是**臂自己动了** —— 该姿态不是重力平衡位，扶不住。")
        print("  **未写盘**，映射（m0/home_motor）保持不变。建议：先用支架托住；或先电动走到目标姿态再标定。")
        print("!" * 72)
        return 8
    print("  位姿一致 ✓（最大差 {:.4f} rad）".format(worst))

    print("\n已接管。请松手 —— 电机会撑住。等待停稳 …")
    ok, detail = wait_settled(read_fn, ids, settle_s=args.settle_s, tol=args.tol)
    settled = read_fn()
    print("\n" + "=" * 72)
    if not ok:
        print("  停稳判定失败：{}".format(detail))
        print("  未写入任何文件。请排查后重跑。")
        print("=" * 72)
        return 6

    print("  停稳判定通过（各关节最大漂移 {:.4f} rad）".format(
        max(detail.values()) if detail else 0.0))
    print("=" * 72)
    print("  关节 | 初始零位 | 软件零位(写 home_motor) | 接管后 | 下垂 | 锚点 m0 | 与锚点差")
    old = mapping.get("m0") or {}
    i0 = {int(k): float(v) for k, v in (initial_zero or {}).items()}
    for mid in ids:
        raw = old.get(str(mid), old.get(mid))
        if raw is None or not math.isfinite(float(raw)):
            d = float("nan")
        else:
            # 跨圈关节（ID1~ID5）折到 (−π, π]：否则 ID5 的 2π 假象会顶掉真实信号
            d = wrap_pi(held[mid] - float(raw))
        print("  {:>3} | {:>+8.4f} | {:>+14.4f} | {:>+7.4f} | {:>+5.4f} | {:>+7.4f} | {:>+7.4f}".format(
            mid, i0.get(mid, float("nan")), held[mid], settled[mid],
            settled[mid] - held[mid], float(raw) if raw is not None else float("nan"), d))
    print("=" * 72)
    if i0:
        moved = {m: wrap_pi(held[m] - i0[m]) for m in ids}
        print("  初始零位 → 软件零位（你这次把臂挪了多少，已折圈）：")
        for mid in ids:
            print("    ID{}  {:+.4f} → {:+.4f}   Δ{:+.4f}".format(
                mid, i0[mid], held[mid], moved[mid]))
    print("=" * 72)
    print("  软件零位 ≠ URDF q=0 是**正常**的：m0 是 URDF 运动学锚点（只能来自")
    print("  `sign_identify --solve`），本脚本只把零位姿态写进 home_motor/home_q，")
    print("  **不改 m0**（2026-10-10 定案；旧版覆写 m0 曾导致 IK 框架整体平移）。")
    print("  与锚点的差值已折圈，仅供了解「零位离 URDF q=0 有多远」。")
    print("=" * 72)
    bak = write_home(args.mapping, held,
                     sign={int(k): float(v)
                           for k, v in (mapping.get("sign") or {}).items()},
                     m0={int(k): float(v)
                         for k, v in (mapping.get("m0") or {}).items()},
                     backup=not args.no_backup, initial_zero=initial_zero)
    print("\n  已写入 {} 的 home_motor/home_q{}（m0 未改动）。".format(
        args.mapping, "（旧文件已备份到 {}）".format(bak) if bak else ""))
    print("  下一步：在网页上**重新连接** COM12 即生效 —— 映射是在连接时加载的"
          "（`arm_web/app.py`），**不必重启服务**。")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="zero_calib.py",
        description="软件零位标定：接管当前姿态 → 停稳 N 秒 → 固化成 home_motor/home_q（m0 不动）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--mapping", default=DEFAULT_MAPPING,
                   help="sign_mapping.json 路径（默认本机那份）")
    p.add_argument("--settle-s", type=float, default=2.0,
                   help="停稳判定窗口，秒（默认 2.0）")
    p.add_argument("--tol", type=float, default=0.005,
                   help="停稳判定的单关节位移上限 rad（默认 0.005）")
    p.add_argument("--pose-tol", type=float, default=0.15,
                   help="接管前后位姿一致性闸 rad（默认 0.15；超过即中止不写盘）")
    p.add_argument("--kp", type=float, default=60.0, help="位置环 Kp（撑住重力）")
    p.add_argument("--kd", type=float, default=2.0, help="阻尼 Kd")
    p.add_argument("--loop-hz", type=float, default=100.0)
    p.add_argument("--cmd-timeout", type=float, default=0.2)
    p.add_argument("--dry-run", action="store_true",
                   help="只读读取并打印现状，不使能、不运动、不写文件")
    p.add_argument("--yes", action="store_true", help="跳过交互确认（不建议）")
    p.add_argument("--no-backup", action="store_true", help="不备份旧 json（不建议）")
    p.add_argument("--keep-enabled", action="store_true",
                   help="标定完成后保持使能退出（不自动失能）")
    p.add_argument("--selftest", action="store_true", help="离线自检，不接硬件")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        return selftest()

    ids = list(ARM_JOINT_IDS)
    try:
        mapping = load_mapping(args.mapping)
    except Exception as exc:  # noqa: BLE001
        print("读不到 sign/m0 映射（{}）：{}".format(args.mapping, exc))
        return 2

    # ---- 串口 ----
    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口 ...")
        port, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}\n".format(port))

    # ---- 只读读现状（第 1 次采样：初始零位）----
    cur, err = probe_readings(port, ids, args.baudrate)
    if err:
        print(err)
        return 3
    initial_zero = {mid: float(cur[mid]) for mid in ids}

    print("=" * 72)
    print("  软件零位标定 —— 接管当前姿态（不产生任何运动）")
    print("=" * 72)
    print("  第 1 次采样 · 初始零位（脚本启动这一瞬间的臂位形）")
    print("  ⚠️ 若臂此刻不在你要的初始零位上，先把它放回去，再重新运行本脚本。")
    print()
    print("  关节 | 初始零位读数 rad | 机械行程（结构零位） | 到端点余量")
    for mid in ids:
        span = ARM_MOTOR_LIMITS.get(mid)
        print("  {:>3} | {:>+15.4f} | [{:+.2f}, {:+.2f}]       | {:>8.3f}".format(
            mid, initial_zero[mid], span[0], span[1],
            margin_of(initial_zero[mid], span)))
    print()
    print("  第 2 次采样 · 软件零位 = 你输入 YES 那一刻**现场重读**的读数")
    print("  （两次采样必须分开 —— 启动到 YES 之间臂可能已经掉了）")
    print("  停稳判定：连续 {:.1f}s 内每个关节位移 < {:.4f} rad".format(
        args.settle_s, args.tol))
    print("  限位表：ARM_MOTOR_LIMITS（电机读数空间，真机表）；不写电机 Flash，可逆")

    if args.dry_run:
        print("\n--dry-run：仅只读读取，未使能、未运动、未写文件。退出。")
        return 0

    # ---- 确认 ----
    if not args.yes:
        print("\n" + "!" * 68)
        print("  接下来会**使能**（电机通电并锁住当前位姿）。")
        print("  请确认：")
        print("    * 你正把臂保持在「你要定为软件零位」的那个姿态上")
        print("    * 周围无人、无遮挡，可随时断电")
        print("    * 臂很重的话先用支架，或单手扶住、另一只手输入")
        print("!" * 68)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0

    # ---- 第 2 次采样：软件零位（**此刻现场重读**，绝不复用第 1 次那份）----
    # 2026-10-09 实机事故：旧实现把启动时那份直接当 m0 写盘，而用户在输入 YES
    # 期间臂已经掉了 1.08 rad ⇒ 写进去的零位对应一个「臂已经不在」的姿态。
    cur2, err = probe_readings(port, ids, args.baudrate)
    if err:
        print(err)
        return 3
    held = {mid: float(cur2[mid]) for mid in ids}
    print("\n  软件零位（此刻重读）      = " + " ".join(
        "ID{}{:+.4f}".format(m, held[m]) for m in ids))
    print("  与初始零位之差（已折圈）  = " + " ".join(
        "ID{}{:+.4f}".format(m, wrap_pi(held[m] - initial_zero[m])) for m in ids))

    # ---- 使能并接管 ----
    limits = measured_limits(ids)
    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    arm = Arm(transport, limits, arm_params_map(),
              loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    rc = 0
    try:
        transport.open()
        arm.enable(kp=args.kp, kd=args.kd, settle=0.3, verbose=True)

        def read_fn():
            out = {}
            for mid in ids:
                fb = arm.get_feedback(mid)
                out[mid] = None if fb is None else float(fb["position_rad"])
            return out

        rc = do_calibration(read_fn, ids, held, args, mapping, initial_zero)
    except Exception as exc:  # noqa: BLE001
        print("标定异常：{}".format(exc))
        rc = 7
    finally:
        if args.keep_enabled and arm.is_enabled:
            print("\n--keep-enabled：保持使能退出（控制循环仍在跑）。")
        else:
            try:
                if arm.is_enabled:
                    print("\n即将失能退出。⚠️ 请托住机械臂，防止因重力下坠！")
                arm.disable(verbose=True)
            except Exception as exc:  # noqa: BLE001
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
    import tempfile

    PASS, FAIL = "  [PASS]", "  [FAIL]"
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print("{} {}{}".format(PASS if ok else FAIL, name,
                               ("  " + detail) if detail else ""))
        return ok

    print("=" * 68)
    print("  zero_calib 离线自检（不接硬件）")
    print("=" * 68)

    # ---- 限位表：必须是 ARM_MOTOR_LIMITS 的数值与语义 ----
    lims = measured_limits([1, 2, 3, 4, 5, 6])
    by_id = {lim.mid: lim for lim in lims}
    check("限位表覆盖 ID1~ID6", sorted(by_id) == [1, 2, 3, 4, 5, 6])
    check("限位值 = ARM_MOTOR_LIMITS（电机读数空间，不是 URDF 空间）",
          all((by_id[m].pos_min, by_id[m].pos_max) == tuple(ARM_MOTOR_LIMITS[m])
              for m in by_id))
    check("全部为绝对限位 relative_window=False",
          all(not by_id[m].relative_window for m in by_id))
    check("夹爪 ID6 不做 2π 平移、臂关节做",
          by_id[6].multi_turn is False and by_id[2].multi_turn is True)

    # ---- 余量 ----
    check("行程内余量取近端距离", abs(margin_of(3.0, (2.0, 6.0)) - 1.0) < 1e-9)
    check("行程外余量为负", margin_of(1.0, (2.0, 6.0)) < 0)

    # ---- 位姿一致性闸（2026-10-09 实机事故的回归锁）----
    # 事故：只读探测读到 ID2 = −0.0018，用户输入 YES 期间臂掉了，使能后 ID2 = −1.0867；
    #       旧脚本把它当「下垂」照写 ⇒ 落盘的 m0 对应一个臂已经不在的姿态。
    check("wrap_pi 折圈：2π−0.4756 ⇒ −0.4756",
          abs(wrap_pi(2.0 * math.pi - 0.4756) + 0.4756) < 1e-9)
    check("wrap_pi 不动小角度", abs(wrap_pi(1.4906) - 1.4906) < 1e-9)
    wm, wv, _ = pose_deviation({1: 0.0, 2: -0.0018}, {1: 0.0, 2: -1.0862}, [1, 2])
    check("pose_deviation 抓到 ID2 掉臂 1.0844 rad",
          wm == 2 and abs(wv - 1.0844) < 1e-3)

    with tempfile.TemporaryDirectory() as td:
        gate_path = os.path.join(td, "gate.json")
        base = {"m0": {"1": 0.0, "2": -0.0018},
                "sign": {"1": 1.0, "2": 1.0}}
        with open(gate_path, "w", encoding="utf-8") as f:
            json.dump(base, f)
        gargs = parse_args(["--mapping", gate_path, "--settle-s", "0.05",
                            "--pose-tol", "0.15"])

        fallen = {1: 0.0, 2: -1.0862}
        rc_gate = do_calibration(lambda: dict(fallen), [1, 2],
                                 {1: 0.0, 2: -0.0018}, gargs, base)
        with open(gate_path, "r", encoding="utf-8") as f:
            after_gate = json.load(f)
        check("接管前后位姿不一致 ⇒ 中止，退出码 8", rc_gate == 8, str(rc_gate))
        check("中止时**不写盘**（文件逐字节未变）", after_gate == base)

        steady = {1: 0.0, 2: -0.0018}
        rc_ok = do_calibration(lambda: dict(steady), [1, 2],
                               {1: 0.0, 2: -0.0018}, gargs, base)
        with open(gate_path, "r", encoding="utf-8") as f:
            after_ok = json.load(f)
        check("位姿一致 + 停稳 ⇒ 写盘，退出码 0", rc_ok == 0, str(rc_ok))
        check("home_motor = 手持读数", after_ok["home_motor"] == {"1": 0.0, "2": -0.0018})
        check("home_q = sign×(held − m0)（此处零位≈锚点 ⇒ ≈0）",
              after_ok["home_q"] == {"1": 0.0, "2": 0.0}, str(after_ok.get("home_q")))
        check("m0 未被标定覆盖（URDF 锚点只认 sign_identify）",
              after_ok["m0"] == {"1": 0.0, "2": -0.0018})

    # ---- 停稳判定 ----
    hold = {m: 1.0 for m in (1, 2, 3, 4, 5)}
    ok, drift = wait_settled(lambda: dict(hold), [1, 2, 3, 4, 5],
                             settle_s=0.2, tol=0.005, timeout=3.0)
    check("不动 ⇒ 停稳判定通过", ok, str(drift))
    state = {"n": 0}

    def drifting():
        state["n"] += 1
        if state["n"] < 4:
            return {m: 1.0 + 0.05 * state["n"] for m in (1, 2, 3, 4, 5)}
        return {m: 1.0 for m in (1, 2, 3, 4, 5)}
    ok2, _ = wait_settled(drifting, [1, 2, 3, 4, 5], settle_s=0.2, tol=0.005,
                          timeout=3.0)
    check("先动后停 ⇒ 计时被重置，仍判通过", ok2)
    ok3, why = wait_settled(lambda: None, [1, 2, 3, 4, 5], settle_s=0.2, timeout=0.5)
    check("读不到反馈 ⇒ 判失败", not ok3, why)
    ok4, why4 = wait_settled(lambda: {1: 0.0, 2: None}, [1, 2],
                             settle_s=0.2, timeout=0.5)
    check("某关节无反馈 ⇒ 判失败", not ok4, why4)

    # ---- 写盘：只写 home_motor/home_q、m0 不动、先备份、其余字段原样 ----
    src = {"timestamp": "t", "sign": {"1": 1.0, "2": -1.0}, "m0": {"1": 1.0, "2": 2.0},
           "solvable": {"1": True}, "scale": {"1": 0.5}}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sign_mapping.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(src, f)
        bak = write_home(path, {1: 9.0, 2: 8.0, 3: 7.0},
                         sign={1: 1.0, 2: -1.0}, m0={1: 1.0, 2: 2.0})
        with open(path, "r", encoding="utf-8") as f:
            got = json.load(f)
        with open(bak, "r", encoding="utf-8") as f:
            old = json.load(f)
        check("home_motor 已写入", got["home_motor"] == {"1": 9.0, "2": 8.0, "3": 7.0})
        check("home_q = sign×(held − m0)，缺 sign/m0 的 ID3 跳过，raw 不折圈（7.0 > π）",
              got["home_q"] == {"1": 8.0, "2": -6.0}, str(got.get("home_q")))
        check("m0 未被改动", got["m0"] == {"1": 1.0, "2": 2.0})
        check("备份文件保留旧内容（无 home_motor）",
              old["m0"] == {"1": 1.0, "2": 2.0} and "home_motor" not in old)
        check("其余字段原样保留（sign/solvable/scale）",
              got["sign"] == src["sign"] and got["solvable"] == src["solvable"]
              and got["scale"] == src["scale"])
        check("写入后仍是合法 JSON 且无残留 .tmp",
              not os.path.exists(path + ".tmp"))
        check("home_calibrated_at 时间戳已写入", bool(got.get("home_calibrated_at")))
        check("未给 initial_zero 时不写该字段", "initial_zero" not in got)
        write_home(path, {1: 5.0}, initial_zero={1: 1.0, 2: 2.0})
        with open(path, "r", encoding="utf-8") as f:
            got2 = json.load(f)
        check("给了 initial_zero 时写入，且与 home_motor 各自独立",
              got2["initial_zero"] == {"1": 1.0, "2": 2.0}
              and got2["home_motor"] == {"1": 5.0})
        check("initial_zero 带自己的时间戳", bool(got2.get("initial_zero_at")))
        check("未给 sign/m0 时只跳过 home_q、home_motor 照写",
              got2["home_q"] == {} and got2["home_motor"] == {"1": 5.0})

    n_pass = sum(1 for r in results if r)
    print("\n  结果：{}/{} 通过".format(n_pass, len(results)))
    if n_pass != len(results):
        print("  失败：{}".format([
            i for i, r in enumerate(results) if not r]))
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())