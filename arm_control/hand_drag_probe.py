#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手拖法标定 —— 确定「电机 CAN ID ↔ 物理关节」映射、方向与行程（**只读，零风险**）

原理
----
灵足电机使用**绝对值编码器**，失能状态下用手缓慢移动某个关节时，
该关节对应电机的位置读数会连续变化，而其它电机不变。
因此只要连续只读监测 6 个电机的位置，就能确定 ID ↔ 关节 的对应关系。

安全设计（务必阅读）
--------------------
  * 本脚本 **只发送 Type 17 读参数指令**（读 `mechPos`）。
    传输层以 `read_only=True` 构造，从代码层面**拒绝**其它任何通信类型。
  * **不发送**：运控 / 使能 / 失能 / 设零 / 写参数 / 保存 / 改ID。
  * 结束时不发送任何指令，直接关闭串口 —— 电机状态保持原样。
  * ⚠️ **失能状态下机械臂会因重力下坠**。运行前必须确认：
        - 机械臂已支撑好，或你能稳稳托住它
        - 若电机当前处于使能保持状态，本实验无法进行（拖不动），
          需先确认电机状态后再决定是否失能（失能需另行确认安全）
  * ⚠️ **每次只缓慢移动一个关节**，移到位后停 2 秒再换下一个。

用法::

    # 自动识别串口
    python -m arm_control.hand_drag_probe

    # 指定串口 / 调节刷新间隔与判定阈值
    python -m arm_control.hand_drag_probe --port COM10 --interval 0.15 --threshold 0.01

    # 跳过交互确认
    python -m arm_control.hand_drag_probe --yes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

if __package__ in (None, ""):  # 支持直接 python hand_drag_probe.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import ParamIndex
    from arm_control.transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )
else:
    from .protocol import ParamIndex
    from .transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )


DEFAULT_IDS = [1, 2, 3, 4, 5, 6]
RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_drag_probe_result.json"
)


def print_banner(port, ids, baudrate, interval, threshold):
    print("=" * 72)
    print("  手拖法标定 —— 确定电机 ID ↔ 物理关节映射（只读，零风险）")
    print("=" * 72)
    print("  只发送：Type 17 读参数（mechPos）")
    print("  不发送：运控 / 使能 / 失能 / 设零 / 写参数 / 保存 / 改ID")
    print("-" * 72)
    print("  串口     : {} @ {} bps".format(port, baudrate))
    print("  监测电机 : {}".format(ids))
    print("  刷新间隔 : {} s      判定阈值 : {} rad".format(interval, threshold))
    print("=" * 72)


def confirm_or_exit(auto_yes: bool):
    if auto_yes:
        print("[确认] 已通过 --yes 跳过交互确认\n")
        return
    print()
    print("  运行前请逐项确认：")
    print("    [ ] 机械臂已支撑好，或我能稳稳托住它（失能会因重力下坠）")
    print("    [ ] 电机当前是**失能**状态（否则拖不动，本实验无意义）")
    print("    [ ] 机械臂周围无人、无障碍物")
    print("    [ ] 已了解物理断电方式（电源开关）")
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
    print("正在自动识别 USB 转 CAN 模块（只读探测）...")
    port, _details = find_at_port(baudrate=baudrate, probe_id=DEFAULT_IDS[0])
    if port:
        print("\n✅ 自动识别成功：{}\n".format(port))
        return port
    print("\n⚠️  未能自动识别到电机，请用 --port 手动指定。")
    for dev, desc in ports:
        print("      {}  {}".format(dev, desc))
    sys.exit(1)


def read_positions(tr: ATTransport, ids, timeout: float):
    """只读读取一组电机的位置，返回 {id: rad 或 None}"""
    out = {}
    for mid in ids:
        _idx, val = tr.read_param(mid, ParamIndex.MECH_POS, timeout=timeout)
        out[mid] = val
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="手拖法标定 —— 确定电机 ID ↔ 物理关节映射（只读，零风险）"
    )
    parser.add_argument("--port", default=None, help="串口设备名；不填则自动识别")
    parser.add_argument("--baudrate", type=int, default=921600, help="串口波特率，默认 921600")
    parser.add_argument("--ids", type=int, nargs="+", default=DEFAULT_IDS, help="监测的电机 ID，默认 1~6")
    parser.add_argument("--interval", type=float, default=0.15, help="刷新间隔（秒），默认 0.15")
    parser.add_argument("--timeout", type=float, default=0.1, help="单次读超时（秒），默认 0.1")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="判定“该 ID 在动”的阈值（rad），默认 0.01")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    args = parser.parse_args(argv)

    if not pyserial_available():
        print("❌ 未安装 pyserial。请执行：pip install pyserial")
        return 2

    port = pick_port(args.port, args.baudrate)
    print_banner(port, args.ids, args.baudrate, args.interval, args.threshold)
    confirm_or_exit(args.yes)

    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=True)

    baseline = {}
    stats = {mid: {"min": 0.0, "max": 0.0, "travel": 0.0, "last": None} for mid in args.ids}
    events = []

    try:
        tr.open()
        print("[1/2] 打开串口 OK")
        print("[2/2] 采集基线位置 ...")
        baseline = read_positions(tr, args.ids, args.timeout)
        missing = [mid for mid, v in baseline.items() if v is None]
        if missing:
            print("      ⚠️  ID {} 无响应，将跳过".format(missing))
            args.ids = [mid for mid in args.ids if mid not in missing]
        if not args.ids:
            print("❌ 没有任何电机在线，退出。")
            return 1

        print()
        for mid in args.ids:
            print("      ID{} 基线 = {:+.4f} rad".format(mid, baseline[mid]))
        for mid in args.ids:
            stats[mid]["last"] = baseline[mid]

        print()
        print("-" * 72)
        print("  开始监测。请【每次只缓慢移动一个关节】，移到位后停 2 秒再换下一个。")
        print("  按 Ctrl+C 结束并输出结论。")
        print("-" * 72)
        print()

        t0 = time.time()
        while True:
            positions = read_positions(tr, args.ids, args.timeout)
            now = time.time()
            moving = []
            for mid in args.ids:
                val = positions.get(mid)
                if val is None:
                    continue
                d = val - baseline[mid]
                st = stats[mid]
                st["min"] = min(st["min"], d)
                st["max"] = max(st["max"], d)
                if st["last"] is not None:
                    st["travel"] += abs(val - st["last"])
                st["last"] = val
                if abs(d) >= args.threshold:
                    moving.append((mid, d))
            if moving:
                moving.sort(key=lambda x: -abs(x[1]))
                line = "  [{:6.1f}s] ".format(now - t0) + "   ".join(
                    "ID{} {:+.4f}".format(mid, d) for mid, d in moving
                )
                print(line)
                events.append({
                    "t": round(now - t0, 2),
                    "moving": [{"id": mid, "delta_rad": round(d, 5)} for mid, d in moving],
                })
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n\n已被用户中断，输出结论 ...")
    except Exception as exc:  # noqa: BLE001
        print("\n❌ 运行失败：{}".format(exc))
        return 1
    finally:
        tr.close()
        print("\n[退出] 串口已关闭。未发送任何使能/失能/运动/设零指令。")

    # ---------------- 结论 ----------------
    if not stats:
        return 0

    print()
    print("=" * 72)
    print("  结论：各电机相对基线的位移")
    print("=" * 72)
    print("  {:<6} {:>12} {:>12} {:>12} {:>14}".format(
        "ID", "最大正偏移", "最大负偏移", "总行程", "净位移"))
    print("  " + "-" * 68)
    ranked = []
    for mid in args.ids:
        st = stats[mid]
        net = (st["last"] - baseline[mid]) if st["last"] is not None else 0.0
        print("  {:<6} {:>+12.4f} {:>+12.4f} {:>12.4f} {:>+14.4f}".format(
            "ID{}".format(mid), st["max"], st["min"], st["travel"], net))
        ranked.append((mid, st["travel"], st["max"], st["min"], net))

    ranked.sort(key=lambda x: -x[1])
    print()
    print("  按「总行程」排序（行程大的就是被拖动过的关节）：")
    for mid, travel, mx, mn, net in ranked:
        tag = "  ← 明显被拖动" if travel > 0.05 else ("  (几乎没动)" if travel < 0.005 else "")
        print("    ID{}  总行程 {:.4f} rad   范围 {:+.4f} ~ {:+.4f}{}".format(
            mid, travel, mn, mx, tag))
    print()
    print("  提示：总行程 < 0.005 rad 的电机（含夹爪 ID6）属于正常 ——")
    print("        夹爪通常自锁、无法用手拖动；未拖动的关节也应保持不动。")
    print("=" * 72)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": port,
        "baudrate": args.baudrate,
        "note": "手拖法只读标定结果，未发送任何状态改变指令",
        "baseline_rad": {str(k): v for k, v in baseline.items()},
        "stats": {
            str(mid): {
                "max_positive_delta_rad": round(stats[mid]["max"], 5),
                "max_negative_delta_rad": round(stats[mid]["min"], 5),
                "total_travel_rad": round(stats[mid]["travel"], 5),
                "final_rad": stats[mid]["last"],
            }
            for mid in args.ids
        },
        "events": events,
    }
    try:
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("\n  结果已保存：{}".format(RESULT_PATH))
    except OSError as exc:
        print("\n  ⚠️  结果保存失败：{}".format(exc))

    return 0


if __name__ == "__main__":
    sys.exit(main())
