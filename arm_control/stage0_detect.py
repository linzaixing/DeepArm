#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stage 0 —— 机械臂硬件**只读**探测脚本（安全等级：最高）

目的：在不产生任何运动、不改变任何电机状态的前提下，摸清：
  1. USB 转 CAN 模块的串口号与通信是否正常
  2. 总线上存在哪些电机 ID
  3. 每个电机的固件版本（用于推断型号）
  4. 每个电机的当前运行模式 / 母线电压 / 机械位置 / 力矩限制 / CAN 超时等参数

安全设计（务必阅读）：
  * 本脚本 **只发送** 三类只读指令：
        AT+AT       握手
        Type 17     读参数
        Type 26     读固件版本
  * 传输层 `read_only=True`，从代码层面**拒绝**任何其他通信类型
        （不发 Type 1 运控 / Type 3 使能 / Type 4 停止 / Type 6 设零 / Type 18 写参数 ...）
  * 探测结束后 **不发送任何失能/停止指令**，直接关闭串口。
    原因：若机械臂当前正处于使能保持姿态，贸然发失能会让它**掉落**。
    本脚本选择「什么都不改变」这一最安全的退出方式。
  * 运行前请确认：机械臂已固定、周围无人、有物理急停可用。

用法::

    # 自动扫描串口
    python -m arm_control.stage0_detect

    # 指定串口
    python -m arm_control.stage0_detect --port COM9

    # 跳过交互确认（谨慎）
    python -m arm_control.stage0_detect --port COM9 --yes

    # 探测更多电机 ID
    python -m arm_control.stage0_detect --port COM9 --ids 1 2 3 4 5 6 7 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

if __package__ in (None, ""):  # 支持直接 python stage0_detect.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import (
        CommType,
        ParamIndex,
        PARAM_NAMES,
        MOTOR_TYPE_NAMES,
        RunMode,
    )
    from arm_control.transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )
else:
    from .protocol import (
        CommType,
        ParamIndex,
        PARAM_NAMES,
        MOTOR_TYPE_NAMES,
        RunMode,
    )
    from .transport import (
        ATTransport,
        find_at_port,
        list_serial_ports,
        pyserial_available,
    )


DEFAULT_IDS = [1, 2, 3, 4, 5, 6, 7]

#: 每个电机要读的参数（顺序即输出顺序）
PROBE_PARAMS = [
    ParamIndex.RUN_MODE,
    ParamIndex.VBUS,
    ParamIndex.MECH_POS,
    ParamIndex.MECH_VEL,
    ParamIndex.MEASURED_TORQUE,
    ParamIndex.LIMIT_TORQUE,
    ParamIndex.LIMIT_CUR,
    ParamIndex.LIMIT_SPD,
    ParamIndex.CAN_TIMEOUT,
    ParamIndex.ZERO_STA,
    ParamIndex.ADD_OFFSET,
    ParamIndex.CUR_KP,
    ParamIndex.CUR_KI,
    ParamIndex.CUR_FILT_GAIN,
    ParamIndex.LOC_KP,
    ParamIndex.SPD_KP,
    ParamIndex.SPD_KI,
    ParamIndex.SPD_FILT_GAIN,
    ParamIndex.ACC_RAD,
    ParamIndex.VEL_MAX,
    ParamIndex.ACC_SET,
    ParamIndex.EPSCAN_TIME,
]

RESULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage0_detect_result.json")


# --------------------------------------------------------------------------
# 输出辅助
# --------------------------------------------------------------------------
def print_banner(port, ids, baudrate):
    print("=" * 72)
    print("  Stage 0 —— 机械臂硬件只读探测")
    print("=" * 72)
    print("  安全等级：最高（只读，不改变任何电机状态）")
    print("  将发送的指令：AT+AT 握手 / Type 17 读参数 / Type 26 读版本")
    print("  不会发送：运控、使能、失能、设零、写参数、保存、改ID")
    print("-" * 72)
    print("  目标串口 : {} @ {} bps".format(port, baudrate))
    print("  探测电机 : {}".format(ids))
    print("=" * 72)


def confirm_or_exit(auto_yes: bool):
    if auto_yes:
        print("[确认] 已通过 --yes 跳过交互确认\n")
        return
    print()
    print("  运行前请逐项确认：")
    print("    [ ] 机械臂已可靠固定，不会因任何意外而倾倒")
    print("    [ ] 机械臂周围无人、无障碍物")
    print("    [ ] 已了解物理急停/断电方式")
    print("    [ ] 本次只做只读探测，不会让机械臂运动")
    print()
    answer = input("  确认无误请输入 YES 继续（其它任意输入取消）: ").strip()
    if answer != "YES":
        print("\n已取消。")
        sys.exit(0)
    print()


def pick_port(cli_port, baudrate, use_uart2can):
    """确定串口：命令行指定优先，否则自动识别，最后回退手动选择"""
    ports = list_serial_ports()
    if cli_port:
        if ports and all(p[0] != cli_port for p in ports):
            print("⚠️  指定串口 {} 不在系统串口列表中，仍将尝试打开".format(cli_port))
        return cli_port

    if not ports:
        print("❌ 未发现任何串口设备。")
        print("   请确认 USB 转 CAN 模块已插好、驱动已安装，然后重新运行。")
        sys.exit(1)

    print("发现以下串口，正在自动识别 USB 转 CAN 模块（只读探测，不会让机械臂运动）...")
    port, details = find_at_port(
        baudrate=baudrate, probe_id=DEFAULT_IDS[0], use_uart2can=use_uart2can
    )
    if port:
        desc = next((d["description"] for d in details if d["port"] == port), "")
        print("\n✅ 自动识别成功：{}  {}".format(port, desc))
        print("   （如需指定其它串口，可用 --port 参数覆盖）\n")
        return port

    print("\n⚠️  未能自动识别到电机。可能原因：模块未上电 / CAN 波特率不符 / 缺少终端电阻 / 电机未供电。")
    print("    以下是全部串口，请手动选择：")
    for i, (dev, desc) in enumerate(ports):
        print("  [{}] {}  {}".format(i, dev, desc))
    print()

    while True:
        raw = input("请选择串口序号（或直接输入设备名如 COM10）: ").strip()
        if raw.isdigit() and 0 <= int(raw) < len(ports):
            return ports[int(raw)][0]
        if raw:
            return raw
        print("输入无效，请重试。")


# --------------------------------------------------------------------------
# 探测逻辑
# --------------------------------------------------------------------------
def probe_motor(tr: ATTransport, motor_id: int, per_req_timeout: float) -> dict:
    """对单个电机做只读探测"""
    result = {
        "motor_id": motor_id,
        "present": False,
        "firmware": None,
        "params": {},
        "errors": [],
    }

    # 1) 读运行模式：能读到即认为电机在线
    index, value = tr.read_param(motor_id, ParamIndex.RUN_MODE, timeout=per_req_timeout)
    if index is None:
        result["errors"].append("读 run_mode 无响应")
        return result

    result["present"] = True
    result["params"][PARAM_NAMES[ParamIndex.RUN_MODE][0]] = value

    # 2) 逐个读其余参数
    for pidx in PROBE_PARAMS:
        if pidx == ParamIndex.RUN_MODE:
            continue
        key = PARAM_NAMES[pidx][0]
        _idx, val = tr.read_param(motor_id, pidx, timeout=per_req_timeout)
        if _idx is None:
            result["errors"].append("读 {} 无响应".format(key))
        else:
            result["params"][key] = val
        time.sleep(0.01)

    # 3) 读一次反馈（只读：借 Type 26 请求获取 Type 2 反馈帧）
    fb = tr.read_feedback(motor_id, timeout=per_req_timeout)
    if fb is None:
        result["errors"].append("读反馈无响应")
    else:
        result["feedback"] = {
            "pos_raw": fb["pos_raw"],
            "vel_raw": fb["vel_raw"],
            "torque_raw": fb["torque_raw"],
            "temperature_c": fb["temperature_c"],
            "mode_state": fb["mode_state"],
            "fault_code": fb["fault_code"],
            "faults": fb["faults"],
        }

    # 4) 尝试读固件版本（实测：该固件应答为反馈帧，通常读不到版本号）
    version, version_raw = tr.read_version(motor_id, timeout=per_req_timeout)
    result["firmware"] = version
    result["firmware_raw"] = version_raw

    return result


def print_results(results, ids):
    print()
    print("=" * 72)
    print("  探测结果")
    print("=" * 72)

    found = [r for r in results if r["present"]]
    missing = [i for i in ids if i not in [r["motor_id"] for r in found]]

    if not found:
        print("  ❌ 未探测到任何电机。")
        print("     可能原因：")
        print("       - 串口选错 / 模块未上电")
        print("       - CAN 波特率不是 1 Mbps（需先用厂家工具确认）")
        print("       - 总线缺少 120Ω 终端电阻")
        print("       - 电机未供电")
        print("       - 电机 CAN ID 不在探测范围内")
        return

    for r in found:
        print()
        print("  ── 电机 ID {} ──".format(r["motor_id"]))
        fb = r.get("feedback")
        if fb:
            print("     反馈(只读)  : 温度 {:.1f}℃ / 力矩raw {} / 速度raw {} / 模式 {} / 故障 0x{:02X} {}".format(
                fb["temperature_c"], fb["torque_raw"], fb["vel_raw"], fb["mode_state"],
                fb["fault_code"], fb["faults"] or "无"))
        print("     固件版本 : {}".format(
            r["firmware"] or "不可用（应答为反馈帧，见 transport.read_version 注释）"))
        p = r["params"]
        for pidx in PROBE_PARAMS:
            key, desc, unit = PARAM_NAMES[pidx]
            if key not in p:
                continue
            val = p[key]
            if key == "run_mode":
                try:
                    text = "{} ({})".format(int(val), RunMode(int(val)).name)
                except ValueError:
                    text = "{} (未知)".format(val)
            elif key == "can_timeout":
                text = "{} ({})".format(val, "未启用" if val == 0 else "≈{:.2f}s".format(val / 20000.0))
            elif key == "zero_sta":
                text = "{} (0:上电0~2π / 1:上电-π~π)".format(val)
            elif isinstance(val, float):
                text = "{:.4f} {}".format(val, unit).strip()
            else:
                text = "{} {}".format(val, unit).strip()
            print("     {:<12} : {}".format(desc, text))
        if r["errors"]:
            print("     ⚠️  {} 项读取失败：{}".format(len(r["errors"]), "; ".join(r["errors"])))

    print()
    print("-" * 72)
    print("  汇总：在线电机 {} 个 → {}".format(len(found), [r["motor_id"] for r in found]))
    if missing:
        print("        无响应 ID {} → 该 ID 未使用 / 未供电 / 不在总线上".format(missing))
    print("-" * 72)


def save_result(results, port, baudrate):
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "port": port,
        "baudrate": baudrate,
        "note": "Stage 0 只读探测结果，未发送任何状态改变指令",
        "motors": results,
    }
    try:
        with open(RESULT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("\n  结果已保存：{}".format(RESULT_PATH))
    except OSError as exc:
        print("\n  ⚠️  结果保存失败：{}".format(exc))


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage 0 —— 机械臂硬件只读探测（安全等级：最高）"
    )
    parser.add_argument("--port", default=None, help="串口设备名，如 COM9；不填则自动扫描")
    parser.add_argument("--baudrate", type=int, default=921600, help="串口波特率，默认 921600")
    parser.add_argument("--ids", type=int, nargs="+", default=DEFAULT_IDS, help="要探测的电机 ID，默认 1~7")
    parser.add_argument("--timeout", type=float, default=0.3, help="单次读参数超时（秒），默认 0.3")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认（谨慎使用）")
    parser.add_argument("--use-uart2can", dest="use_uart2can", action="store_true", default=True,
                        help="使用 USB 转 CAN 模块（默认开启）")
    parser.add_argument("--no-uart2can", dest="use_uart2can", action="store_false",
                        help="关闭 USB 转 CAN 模块的 ID 转换")
    args = parser.parse_args(argv)

    if not pyserial_available():
        print("❌ 未安装 pyserial。请执行：pip install pyserial")
        return 2

    port = pick_port(args.port, args.baudrate, args.use_uart2can)
    print_banner(port, args.ids, args.baudrate)
    confirm_or_exit(args.yes)

    tr = ATTransport(
        port=port,
        baudrate=args.baudrate,
        use_uart2can=args.use_uart2can,
        read_only=True,          # 关键安全开关
    )

    try:
        print("[1/3] 打开串口 ...", end=" ")
        tr.open()
        print("OK")

        print("[2/3] 握手 (AT+AT) ...", end=" ")
        if tr.handshake():
            print("OK")
        else:
            print("无应答")
            print("\n⚠️  握手未收到应答，但继续尝试读参数（部分模块不回显握手帧）。\n")

        print("[3/3] 逐电机探测 ...")
        results = []
        for mid in args.ids:
            print("    → 电机 ID {} ...".format(mid), end=" ")
            try:
                r = probe_motor(tr, mid, args.timeout)
                print("在线" if r["present"] else "无响应")
            except Exception as exc:  # noqa: BLE001
                # 不静默吞掉异常，否则代码 bug 会被误报成“电机无响应”
                print("探测异常: {}: {}".format(type(exc).__name__, exc))
                r = {"motor_id": mid, "present": False, "firmware": None,
                     "params": {}, "errors": ["探测异常: {}: {}".format(type(exc).__name__, exc)]}
            results.append(r)
    except KeyboardInterrupt:
        print("\n\n已被用户中断。")
        return 130
    except Exception as exc:  # noqa: BLE001
        print("\n❌ 探测失败：{}".format(exc))
        return 1
    finally:
        # 只关闭串口，不发送任何状态改变指令
        tr.close()
        print("\n[退出] 串口已关闭。未发送任何失能/停止/设零指令，电机状态保持原样。")

    print_results(results, args.ids)
    save_result(results, port, args.baudrate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
