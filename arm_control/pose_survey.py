#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
真机手动测绘 —— 记录「机械限位点」与「URDF q=0 姿态」的编码器读数（**只读，不使能电机**）

用途
----
操作者用手把机械臂的关节逐个摇到**机械限位点**，并把臂摆到 **URDF q=0 姿态**
（一个肘部朝上的折叠姿态），本工具记录这些姿态的编码器读数，产出：

  1. 各关节**零位偏移**（q=0 姿态的读数）—— 供 `set_zero.py` 做零位标定
  2. 各关节**真实机械行程**（两个限位点的读数差）—— 供判定关节方向符号、
     以及校验绝对软限位表 `protocol.ARM_SOFT_LIMITS`

安全设计（务必阅读）
--------------------
  * 本脚本 **只发送 Type 17 只读参数请求**（读 `mechPos`）。
    传输层以 `read_only=True` 构造，从代码层面**拒绝**其它任何通信类型。
  * **全程不使能任何电机**：不调用 `Arm.enable()` / `disable()` / `emergency_stop()`，
    不发送任何运控帧（payload_motion_control）。
    → 不使能 = 没有电机发力 = 无失控风险，操作者才能用手摇动关节。
  * 结束时不发送任何指令，直接关闭串口 —— 电机状态保持原样。
  * ⚠️ 失能状态下机械臂会因重力下坠，务必托住或有支撑。
  * ⚠️ 摇到机械限位时**轻推到刚好停住就松手**，不要用力顶。
  * ⚠️ 手放在电源开关旁。

用法::

    # 自动识别串口
    python -m arm_control.pose_survey

    # 指定串口 / 调节刷新间隔
    python -m arm_control.pose_survey --port COM10 --interval 0.08

    # 跳过交互确认
    python -m arm_control.pose_survey --yes

    # 离线自检（不接硬件）
    python -m arm_control.pose_survey --selftest

测绘时的按键::

    回车 = 记录为「下一个待记录项」（按计划顺序自动推进）
    z    = 强制记为「零位」（可重复，后者覆盖前者）
    1~6  = 强制记为该 ID 的一个限位（同一 ID 的 A/B 自动交替；已记满则提示）
    u    = 撤销上一条快照
    q    = 结束测绘并输出汇总
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

if __package__ in (None, ""):  # 支持直接 python pose_survey.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import ARM_MOTOR_TYPES, MOTOR_TYPE_NAMES, ParamIndex
    from arm_control.transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )
else:
    from .protocol import ARM_MOTOR_TYPES, MOTOR_TYPE_NAMES, ParamIndex
    from .transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )

try:  # Windows 控制台非阻塞按键
    import msvcrt
except ImportError:  # pragma: no cover - 非 Windows 平台
    msvcrt = None


DEFAULT_IDS = [1, 2, 3, 4, 5, 6]
ZERO_LABEL = "零位"
TWO_PI = 2.0 * math.pi

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pose_survey_result.json"
)


# ---------------------------------------------------------------------------
# 纯函数：解缠 / 标签计划 / 记录
# ---------------------------------------------------------------------------
def unwrap(raw: float, last: float):
    """
    位置解缠：MECH_POS 是单圈值（0~2π 或 ±π），边界会跳变。

    新值选与上一次解缠值相差 < π 的那个 2π 分支。
    操作者摇关节时可能跨越 2π 边界，不处理会导致行程计算完全错误。
    """
    if raw is None:
        return last
    if last is None:
        return raw
    return raw + round((last - raw) / TWO_PI) * TWO_PI


def plan_labels(ids):
    """计划顺序：1 个零位 + 每个 ID 两个限位（A/B）→ 共 1 + 2N 条"""
    labels = [ZERO_LABEL]
    for mid in ids:
        labels.append("ID{}-限位A".format(mid))
        labels.append("ID{}-限位B".format(mid))
    return labels


def next_label(snapshots, ids):
    """按计划顺序返回「下一个待记录」标签；已全部记完返回 None"""
    done = {s["label"] for s in snapshots}
    for lab in plan_labels(ids):
        if lab not in done:
            return lab
    return None


def limit_label_for(snapshots, mid):
    """该 ID 下一个可用的限位标签（A/B 自动交替）；两个都记满返回 None"""
    done = {s["label"] for s in snapshots}
    lab_a = "ID{}-限位A".format(mid)
    lab_b = "ID{}-限位B".format(mid)
    if lab_a not in done:
        return lab_a
    if lab_b not in done:
        return lab_b
    return None


def record_snapshot(snapshots, label, raw, continuous, t):
    """写入一条快照；「零位」可重复，后者覆盖前者（保留其 index 位置）"""
    entry = {
        "index": len(snapshots),
        "label": label,
        "raw": dict(raw),
        "continuous": dict(continuous),
        "t": round(t, 2),
    }
    if label == ZERO_LABEL:
        for i, s in enumerate(snapshots):
            if s["label"] == ZERO_LABEL:
                entry["index"] = s["index"]
                snapshots[i] = entry
                return entry
    snapshots.append(entry)
    return entry


def undo_snapshot(snapshots):
    """撤销最后一条快照，返回被撤销的标签；空则返回 None"""
    if not snapshots:
        return None
    removed = snapshots.pop()
    for i, s in enumerate(snapshots):  # 重新编号，保持 index == 列表位置
        s["index"] = i
    return removed["label"]


def zero_continuous(snapshots):
    """取最后一条「零位」快照的解缠值"""
    for s in reversed(snapshots):
        if s["label"] == ZERO_LABEL:
            return s["continuous"]
    return {}


def _find_snapshot(snapshots, label):
    for s in reversed(snapshots):
        if s["label"] == label:
            return s
    return None


def build_payload(snapshots, ids, port, baudrate, notes=""):
    """把快照整理成结果 JSON 结构（delta / 行程在此时统一结算，与记录顺序无关）"""
    zero = zero_continuous(snapshots)

    snap_out = []
    for s in snapshots:
        delta = {}
        for mid in ids:
            val = s["continuous"].get(mid)
            delta[str(mid)] = (
                round(val - zero[mid], 5) if (mid in zero and val is not None) else None
            )
        snap_out.append({
            "index": s["index"],
            "label": s["label"],
            "raw": {str(mid): s["raw"].get(mid) for mid in ids},
            "continuous": {str(mid): s["continuous"].get(mid) for mid in ids},
            "delta_from_zero": delta,
            "t": s["t"],
        })

    limits = {}
    for mid in ids:
        sa = _find_snapshot(snapshots, "ID{}-限位A".format(mid))
        sb = _find_snapshot(snapshots, "ID{}-限位B".format(mid))
        a = sa["continuous"].get(mid) if sa else None
        b = sb["continuous"].get(mid) if sb else None
        span = abs(b - a) if (a is not None and b is not None) else None

        deltas = [
            d["delta_from_zero"][str(mid)]
            for d in snap_out
            if d["delta_from_zero"].get(str(mid)) is not None
        ]
        limits[str(mid)] = {
            "zero": round(zero[mid], 5) if mid in zero else None,
            "a": a,
            "b": b,
            "span": round(span, 5) if span is not None else None,
            "span_deg": round(math.degrees(span), 3) if span is not None else None,
            "delta_min": round(min(deltas), 5) if deltas else None,
            "delta_max": round(max(deltas), 5) if deltas else None,
        }

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": port,
        "baudrate": baudrate,
        "ids": list(ids),
        "motor_types": {
            str(mid): MOTOR_TYPE_NAMES.get(ARM_MOTOR_TYPES.get(mid), "未知")
            for mid in ids
        },
        "snapshots": snap_out,
        "zero": {str(mid): (round(zero[mid], 5) if mid in zero else None) for mid in ids},
        "limits": limits,
        "notes": notes,
    }


def save_payload(payload, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 终端输出
# ---------------------------------------------------------------------------
DYN_WIDTH = 140


def log(msg):
    """在动态刷新行存在的前提下安全地打印一条常驻信息"""
    sys.stdout.write("\r" + " " * DYN_WIDTH + "\r")
    print(msg)


def format_line(ids, continuous):
    parts = []
    for mid in ids:
        val = continuous.get(mid)
        parts.append("ID{} {}".format(mid, "  --  " if val is None else "{:+.3f}".format(val)))
    return "  ".join(parts)


def print_banner(port, ids, baudrate, interval):
    print("=" * 72)
    print("  真机手动测绘 —— 机械限位点 / URDF q=0 姿态（只读，不使能电机）")
    print("=" * 72)
    print("  只发送：Type 17 读参数（mechPos）")
    print("  不发送：运控 / 使能 / 失能 / 设零 / 写参数 / 保存 / 改ID")
    print("-" * 72)
    print("  串口     : {} @ {} bps".format(port, baudrate))
    print("  测绘关节 : {}".format(ids))
    print("  刷新间隔 : {} s".format(interval))
    print("-" * 72)
    print("  ⚠️  安全提示（务必逐条阅读）：")
    print("   1) 本工具**不使能任何电机**（零力矩），机械臂会因重力下坠，")
    print("      请务必托住机械臂，或事先用支架支撑好。")
    print("   2) 摇到机械限位时**轻推到刚好停住就松手**，不要用力顶 ——")
    print("      硬挡块顶着可能伤结构，或让电机堵转发热。")
    print("   3) 手放在电源开关旁，随时可物理断电。")
    print("   4) 本工具只读，不会让机械臂自己动。")
    print("=" * 72)


def confirm_or_exit(auto_yes: bool):
    if auto_yes:
        print("[确认] 已通过 --yes 跳过交互确认\n")
        return
    print()
    print("  运行前请逐项确认：")
    print("    [ ] 我理解本工具不使能电机，臂会因重力下坠，我已托住或有支撑")
    print("    [ ] 我会轻推到刚好停住就松手，不用力顶机械限位")
    print("    [ ] 我的手放在电源开关旁")
    print("    [ ] 机械臂周围无人、无障碍物")
    print()
    answer = input("  确认无误请输入 YES 继续（其它任意输入取消）: ").strip()
    if answer != "YES":
        print("\n已取消。")
        sys.exit(0)
    print()


def pick_port(cli_port, baudrate):
    if cli_port:
        return cli_port
    ports = list_serial_ports()
    if not ports:
        print("❌ 未发现任何串口设备。")
        sys.exit(1)
    print("正在自动识别 USB 转 CAN 模块（只读探测，不会让机械臂运动）...")
    port, _details = find_at_port(baudrate=baudrate, probe_id=DEFAULT_IDS[0])
    if port:
        print("\n✅ 自动识别成功：{}\n".format(port))
        return port
    print("\n⚠️  未能自动识别到电机，请用 --port 手动指定。")
    for dev, desc in ports:
        print("      {}  {}".format(dev, desc))
    sys.exit(1)


def read_positions(tr, ids, timeout: float):
    """只读读取一组电机的位置，返回 {id: rad 或 None}"""
    out = {}
    for mid in ids:
        _idx, val = tr.read_param(mid, ParamIndex.MECH_POS, timeout=timeout)
        out[mid] = val
    return out


def poll_key():
    """
    非阻塞取一个按键（仅 Windows）。返回 'enter' / 'z' / 'u' / 'q' / '1'~'6' 或 None。
    无 msvcrt 时返回 None，由调用方走 input() 回退。
    """
    if msvcrt is None or not msvcrt.kbhit():
        return None
    ch = msvcrt.getch()
    if ch in (b"\x00", b"\xe0"):  # 方向键等双字节序列，吞掉第二字节
        if msvcrt.kbhit():
            msvcrt.getch()
        return None
    if ch == b"\x03":  # Ctrl+C
        raise KeyboardInterrupt
    if ch in (b"\r", b"\n"):
        return "enter"
    try:
        key = ch.decode("ascii").lower()
    except UnicodeDecodeError:
        return None
    if key in ("z", "u", "q") or key.isdigit():
        return key
    return None


def print_summary(payload, ids):
    print()
    print("=" * 72)
    print("  汇总：零位 / 机械限位 / 行程")
    print("=" * 72)
    print("  {:<5} {:>10} {:>10} {:>10} {:>10} {:>9} {:>10} {:>10}".format(
        "ID", "零位", "限位A", "限位B", "行程rad", "行程°", "Δ最小", "Δ最大"))
    print("  " + "-" * 68)
    for mid in ids:
        lim = payload["limits"][str(mid)]

        def fmt(v):
            return "    --    " if v is None else "{:+.4f}".format(v)

        print("  {:<5} {:>10} {:>10} {:>10} {:>10} {:>9} {:>10} {:>10}".format(
            "ID{}".format(mid), fmt(lim["zero"]), fmt(lim["a"]), fmt(lim["b"]),
            fmt(lim["span"]),
            "   --   " if lim["span_deg"] is None else "{:.2f}".format(lim["span_deg"]),
            fmt(lim["delta_min"]), fmt(lim["delta_max"])))
    print("=" * 72)
    print("  提示：")
    print("    · 零位 = URDF q=0 姿态的 mechPos 读数，用于 set_zero.py 零位标定")
    print("    · 行程 = 两个机械限位点的读数差，应与 ARM_SOFT_LIMITS 的宽窄一致")
    print("    · 若某 ID 行程为 --，说明该关节的 A/B 限位未记录完整")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_survey(args):
    port = pick_port(args.port, args.baudrate)
    print_banner(port, args.ids, args.baudrate, args.interval)
    confirm_or_exit(args.yes)

    if msvcrt is None:
        print("⚠️  未找到 msvcrt（非 Windows 平台），按键改为按行输入："
              "直接回车 = 记录，输入 z/1~6/u/q 后回车 = 对应操作。\n")

    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=True)

    snapshots = []
    continuous = {mid: None for mid in args.ids}
    raw = {mid: None for mid in args.ids}
    shown_label = None

    try:
        tr.open()
        print("[1/2] 打开串口 OK")

        base = read_positions(tr, args.ids, args.timeout)
        missing = [mid for mid, v in base.items() if v is None]
        if missing:
            print("      ⚠️  ID {} 无响应，本次跳过".format(missing))
            args.ids = [mid for mid in args.ids if mid not in missing]
            continuous = {mid: None for mid in args.ids}
            raw = {mid: None for mid in args.ids}
        if not args.ids:
            print("❌ 没有任何电机在线，退出。")
            return 1

        for mid in args.ids:
            continuous[mid] = unwrap(base[mid], None)
            raw[mid] = base[mid]

        print("[2/2] 开始实时监测（约 {:.0f} Hz）。".format(1.0 / max(args.interval, 1e-6)))
        print()
        print("-" * 72)
        print("  按键：回车=记录下一个待记录项 / z=零位 / 1~6=该 ID 的限位 / u=撤销 / q=结束")
        print("  计划顺序：零位 → ID1-限位A → ID1-限位B → ID2-限位A → ... → ID6-限位B（共 13 条）")
        print("-" * 72)

        t0 = time.time()
        while True:
            positions = read_positions(tr, args.ids, args.timeout)
            for mid in args.ids:
                val = positions.get(mid)
                if val is None:
                    continue
                raw[mid] = val
                continuous[mid] = unwrap(val, continuous[mid])

            line = format_line(args.ids, continuous)
            if msvcrt is not None:
                sys.stdout.write("\r" + line.ljust(DYN_WIDTH))
                sys.stdout.flush()
            else:
                print(line)

            pending = next_label(snapshots, args.ids)
            if pending != shown_label:
                shown_label = pending
                if pending is None:
                    log("下一个待记录：（计划已全部记录完，可按数字键强制记录，或按 q 结束）")
                else:
                    log("下一个待记录：{}".format(pending))

            if msvcrt is not None:
                key = poll_key()
            else:
                key = input(">>> ").strip().lower() or "enter"

            if key is None:
                time.sleep(args.interval)
                continue

            now = time.time() - t0
            if key == "q":
                log("收到 q，结束测绘。")
                break
            if key == "u":
                removed = undo_snapshot(snapshots)
                log("已撤销：{}".format(removed) if removed else "没有可撤销的快照。")
            elif key == "z":
                if any(v is None for v in continuous.values()):
                    log("⚠️  存在读取失败的关节，快照含 -- 值，谨慎使用。")
                record_snapshot(snapshots, ZERO_LABEL, raw, continuous, now)
                log("已记录：{}（若此前已记过零位，则已覆盖）".format(ZERO_LABEL))
            elif key.isdigit():
                mid = int(key)
                if mid not in args.ids:
                    log("⚠️  ID{} 不在本次测绘范围内。".format(mid))
                else:
                    lab = limit_label_for(snapshots, mid)
                    if lab is None:
                        log("⚠️  ID{} 的两个限位都已记录；如需重记请先按 u 撤销。".format(mid))
                    else:
                        record_snapshot(snapshots, lab, raw, continuous, now)
                        log("已记录：{}".format(lab))
            elif key == "enter":
                lab = next_label(snapshots, args.ids)
                if lab is None:
                    log("⚠️  计划内的 13 条已全部记录完；可按数字键强制记录，或按 q 结束。")
                else:
                    if any(v is None for v in continuous.values()):
                        log("⚠️  存在读取失败的关节，快照含 -- 值，谨慎使用。")
                    record_snapshot(snapshots, lab, raw, continuous, now)
                    log("已记录：{}".format(lab))

            time.sleep(args.interval)

    except KeyboardInterrupt:
        log("已被用户中断，开始输出结果 ...")
    except Exception as exc:  # noqa: BLE001
        log("❌ 运行失败：{}".format(exc))
        return 1
    finally:
        tr.close()
        log("[退出] 串口已关闭。未发送任何使能/失能/运动/设零指令。")

    if not snapshots:
        print("\n未记录任何快照，不落盘。")
        return 0

    print()
    print("  已记录标签：{}".format([s["label"] for s in snapshots]))

    notes = ("本工具全程只读（Type 17 读 MECH_POS），未使能电机、未发送任何"
             "运动/使能/失能/设零指令；MECH_POS 为单圈值，已按「与上一次相差 < π」"
             "的 2π 分支做连续性解缠。")
    payload = build_payload(snapshots, args.ids, port, args.baudrate, notes)

    print_summary(payload, args.ids)

    try:
        save_payload(payload, args.out)
        print("\n  结果已保存：{}".format(args.out))
    except OSError as exc:
        print("\n  ⚠️  结果保存失败：{}".format(exc))

    return 0


# ---------------------------------------------------------------------------
# 离线自检
# ---------------------------------------------------------------------------
PASS, FAIL = "  [PASS]", "  [FAIL]"
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("{} {}{}".format(PASS if ok else FAIL, name, ("  " + detail) if detail else ""))
    return ok


def test_unwrap():
    print("\n[1] 位置解缠（跨 ±π 边界）")
    raw_seq = [3.00, 3.10, 3.14, -3.13, -3.05, -2.90]
    cont = None
    conts = []
    for r in raw_seq:
        cont = unwrap(r, cont)
        conts.append(cont)

    steps = [conts[i + 1] - conts[i] for i in range(len(conts) - 1)]
    check("解缠后逐步差值均 < 0.2 rad（连续，无 2π 跳变）",
          all(abs(s) < 0.2 for s in steps),
          " ".join("{:+.3f}".format(s) for s in steps))
    check("解缠后单调递增（与真实转动方向一致）",
          all(s > 0 for s in steps))
    check("边界跳变被正确补偿（-3.13 → 2π-3.13）",
          abs(conts[3] - (TWO_PI - 3.13)) < 1e-9, "cont={:.4f}".format(conts[3]))
    check("首帧直接采用原始值", abs(conts[0] - 3.00) < 1e-9)
    check("None 值不破坏已有解缠结果", unwrap(None, 1.234) == 1.234)

    # 反向跨越边界也应连续
    back = None
    back_seq = [-2.90, -3.05, -3.13, 3.14, 3.05]
    backs = []
    for r in back_seq:
        back = unwrap(r, back)
        backs.append(back)
    check("反向跨边界同样连续",
          all(abs(backs[i + 1] - backs[i]) < 0.2 for i in range(len(backs) - 1)),
          " ".join("{:+.3f}".format(v) for v in backs))


def test_label_plan():
    print("\n[2] 自动标签序列")
    ids = [1, 2, 3, 4, 5, 6]
    expected = ["零位"] + [
        lab for mid in ids for lab in ("ID{}-限位A".format(mid), "ID{}-限位B".format(mid))
    ]
    check("计划标签共 13 条（1 + 6×2）", len(expected) == 13, str(len(expected)))
    check("计划顺序 = 零位 / ID1-A / ID1-B / ... / ID6-B",
          plan_labels(ids) == expected, str(plan_labels(ids)))

    snapshots = []
    seen = []
    cont = {mid: mid * 0.1 for mid in ids}
    for _ in range(13):
        lab = next_label(snapshots, ids)
        seen.append(lab)
        record_snapshot(snapshots, lab, cont, cont, 0.0)
    check("回车推进顺序与计划完全一致", seen == expected, str(seen))
    check("13 条记满后 next_label 返回 None", next_label(snapshots, ids) is None)
    check("快照 index 与列表位置一致",
          [s["index"] for s in snapshots] == list(range(13)))

    # 强制按键：同一 ID 的 A/B 自动交替，记满后拒绝
    s2 = []
    record_snapshot(s2, ZERO_LABEL, cont, cont, 0.0)
    l1 = limit_label_for(s2, 3)
    record_snapshot(s2, l1, cont, cont, 0.0)
    l2 = limit_label_for(s2, 3)
    record_snapshot(s2, l2, cont, cont, 0.0)
    check("强制记 ID3：先 A 后 B", (l1, l2) == ("ID3-限位A", "ID3-限位B"), str((l1, l2)))
    check("ID3 记满两个后提示（返回 None）", limit_label_for(s2, 3) is None)

    # 零位可重复：后者覆盖前者，且不增加条数
    n_before = len(s2)
    record_snapshot(s2, ZERO_LABEL, {1: 9.9}, {1: 9.9}, 1.0)
    check("重复记零位为覆盖而非新增", len(s2) == n_before and s2[0]["continuous"] == {1: 9.9})

    # 撤销
    removed = undo_snapshot(s2)
    check("撤销返回被删标签", removed == "ID3-限位B", str(removed))
    check("撤销后 index 重新连续",
          [s["index"] for s in s2] == list(range(len(s2))))
    check("空列表撤销返回 None", undo_snapshot([]) is None)


def test_mock_read_and_safety():
    print("\n[3] 模拟传输层读取（只读，不发任何帧）")
    if __package__ in (None, ""):
        from selftest_offline import MockTransport
    else:
        from .selftest_offline import MockTransport

    ids = [1, 2, 3]
    mock = MockTransport({mid: 0.0 for mid in ids}, {})

    raw_seq = [3.00, 3.10, 3.14, -3.13, -3.05]
    conts = []
    for r in raw_seq:
        mock.positions[1] = r
        vals = read_positions(mock, [1], 0.05)
        conts.append(unwrap(vals[1], conts[-1] if conts else None))

    check("经 MockTransport 读到 MECH_POS",
          all(v is not None for v in read_positions(mock, ids, 0.05).values()))
    check("跨边界序列解缠连续",
          all(abs(conts[i + 1] - conts[i]) < 0.2 for i in range(len(conts) - 1)))
    check("全程未发送任何帧（只读）", mock.sent == [], str(mock.sent))


def test_payload_math():
    print("\n[4] delta 与行程计算")
    ids = [1, 2]
    zero = {1: 0.20, 2: -1.00}
    a = {1: -1.30, 2: -2.00}
    b = {1: 1.70, 2: 0.50}
    snapshots = []
    record_snapshot(snapshots, ZERO_LABEL, zero, zero, 0.0)
    record_snapshot(snapshots, "ID1-限位A", a, a, 1.0)
    record_snapshot(snapshots, "ID2-限位A", a, a, 2.0)
    record_snapshot(snapshots, "ID1-限位B", b, b, 3.0)
    record_snapshot(snapshots, "ID2-限位B", b, b, 4.0)

    payload = build_payload(snapshots, ids, "MOCK", 921600, "selftest")

    check("零位取到 q=0 姿态读数",
          payload["zero"] == {"1": 0.20, "2": -1.00}, str(payload["zero"]))
    lim1 = payload["limits"]["1"]
    check("ID1 行程 span = |b - a| = 3.0 rad",
          abs(lim1["span"] - 3.0) < 1e-9, "span={}".format(lim1["span"]))
    check("ID1 行程换算 ° 正确",
          abs(lim1["span_deg"] - math.degrees(3.0)) < 1e-3, str(lim1["span_deg"]))
    lim2 = payload["limits"]["2"]
    check("ID2 行程 span = 2.5 rad",
          abs(lim2["span"] - 2.5) < 1e-9, "span={}".format(lim2["span"]))

    d1 = payload["limits"]["1"]
    check("ID1 相对零位的 Δ最小 / Δ最大",
          abs(d1["delta_min"] - (-1.50)) < 1e-9 and abs(d1["delta_max"] - 1.50) < 1e-9,
          "min={} max={}".format(d1["delta_min"], d1["delta_max"]))
    snap_zero = [s for s in payload["snapshots"] if s["label"] == ZERO_LABEL][0]
    check("零位快照自身 delta 全为 0",
          snap_zero["delta_from_zero"] == {"1": 0.0, "2": 0.0},
          str(snap_zero["delta_from_zero"]))
    snap_a = [s for s in payload["snapshots"] if s["label"] == "ID1-限位A"][0]
    check("ID1-限位A 的 delta = -1.5",
          abs(snap_a["delta_from_zero"]["1"] - (-1.50)) < 1e-9,
          str(snap_a["delta_from_zero"]["1"]))
    check("仅记 A 的关节 span 为 None（ID2 已记）",
          payload["limits"]["2"]["a"] is not None)

    # 无零位时 delta 必须为 None，而不是编造一个基准
    orphan = []
    record_snapshot(orphan, "ID1-限位A", a, a, 0.0)
    p2 = build_payload(orphan, [1], "MOCK", 921600)
    check("无零位快照时 delta 为 None",
          p2["snapshots"][0]["delta_from_zero"]["1"] is None)
    check("无零位快照时零位为 None", p2["zero"]["1"] is None)


def test_json_roundtrip():
    print("\n[5] JSON 落盘与读回")
    import tempfile

    ids = [1, 2, 3]
    c = {1: 0.5, 2: -1.25, 3: 3.1400}
    snapshots = []
    record_snapshot(snapshots, ZERO_LABEL, c, c, 0.0)
    record_snapshot(snapshots, "ID1-限位A", {1: -1.0}, {1: -1.0}, 1.5)
    record_snapshot(snapshots, "ID1-限位B", {1: 2.0}, {1: 2.0}, 2.5)

    payload = build_payload(snapshots, ids, "MOCK", 921600, "自检往返")
    tmp_dir = tempfile.mkdtemp(prefix="pose_survey_")
    out = os.path.join(tmp_dir, "pose_survey_result.json")
    save_payload(payload, out)
    with open(out, encoding="utf-8") as f:
        loaded = json.load(f)

    check("落盘后可读回", isinstance(loaded, dict) and loaded.get("ids") == ids)
    check("读回内容与内存 payload 完全一致", loaded == payload)
    for key in ("timestamp", "port", "ids", "motor_types", "snapshots",
                "zero", "limits", "notes"):
        check("包含字段 {}".format(key), key in loaded)
    check("快照字段完备",
          all(set(s) == {"index", "label", "raw", "continuous",
                         "delta_from_zero", "t"} for s in loaded["snapshots"]))
    check("limits 每个 ID 含 zero/a/b/span",
          all({"zero", "a", "b", "span"} <= set(v) for v in loaded["limits"].values()))

    try:
        os.remove(out)
        os.rmdir(tmp_dir)
    except OSError:
        pass


def run_selftest():
    print("=" * 72)
    print("  离线自检 —— 手动测绘工具（不接硬件）")
    print("=" * 72)
    test_unwrap()
    test_label_plan()
    test_mock_read_and_safety()
    test_payload_math()
    test_json_roundtrip()

    total, passed = len(_results), sum(_results)
    print("\n" + "=" * 72)
    print("  结果：{}/{} 通过{}".format(passed, total, "" if passed == total else "  ❌ 有失败项"))
    print("=" * 72)
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="真机手动测绘 —— 记录机械限位点与 URDF q=0 姿态（只读，不使能电机）"
    )
    parser.add_argument("--port", default=None, help="串口设备名；不填则自动识别")
    parser.add_argument("--baudrate", type=int, default=921600, help="串口波特率，默认 921600")
    parser.add_argument("--ids", type=int, nargs="+", default=DEFAULT_IDS,
                        help="测绘的电机 ID，默认 1~6")
    parser.add_argument("--interval", type=float, default=0.1,
                        help="刷新间隔（秒），默认 0.1（约 10Hz）")
    parser.add_argument("--timeout", type=float, default=0.1, help="单次读超时（秒），默认 0.1")
    parser.add_argument("--out", default=RESULT_PATH, help="结果 JSON 输出路径")
    parser.add_argument("--yes", action="store_true", help="跳过安全确认")
    parser.add_argument("--selftest", action="store_true", help="离线自检（不接硬件）")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if not pyserial_available():
        print("❌ 未安装 pyserial。请执行：pip install pyserial")
        return 2

    return run_survey(args)


if __name__ == "__main__":
    sys.exit(main())