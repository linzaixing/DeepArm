# -*- coding: utf-8 -*-
"""
零位标定脚本（Type 6 SET_ZERO + Type 22 SAVE_PARAMS）

用途
----
Stage 0 实测：6 个关节 **零位全部未标定**（`zero_sta=0`、`add_offset=0`），
此时 `MECH_POS` 读出来是**单圈绝对值 0~2π**，跨圈时会从 6.28 跳回 0，
位置环会瞬间反向猛冲。**必须先标定零位**，才能做点动、重力补偿、示教。

本脚本把「机械臂当前所处的物理姿态」定义为**零点**：
  1. 只读读一次各关节 `MECH_POS`（记录标定前读数）
  2. 逐个发送 Type 6 `SET_ZERO`（data[0]=1，立即生效）
  3. 再只读复读 `MECH_POS`（应≈0）与 `ZERO_STA`/`ADD_OFFSET`（应变化）
  4. 逐个发送 Type 22 `SAVE_PARAMS` 写入 Flash（掉电不丢）

⚠️ 安全前提（脚本会强制确认）
------------------------------
  * **机械臂必须已被支撑好**，且已摆到你希望的「零位姿态」；
    标定过程电机不出力，标定后失能状态下机械臂会因重力下坠。
  * 标定后**所有关节角读数都会平移**：旧的目标位置/示教轨迹全部作废。
  * 建议先用 `--dry-run` 看一遍将要发生什么。

用法::

    python -m arm_control.set_zero --port COM10 --verify       # 只看零位状态
    python -m arm_control.set_zero --port COM10 --dry-run      # 预演，不发任何写指令
    python -m arm_control.set_zero --port COM10                # 交互确认后标定全部 6 关节
    python -m arm_control.set_zero --port COM10 --ids 1 --yes  # 只标定 ID1，跳过交互
    python -m arm_control.set_zero --selftest                  # 离线自检
"""

from __future__ import annotations

import argparse
import os
import sys
import time

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import (
        CommType,
        ParamIndex,
        payload_save_params,
        payload_set_zero,
    )
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .protocol import (
        CommType,
        ParamIndex,
        payload_save_params,
        payload_set_zero,
    )
    from .transport import ATTransport, find_at_port, pyserial_available

from arm_control.bus_quality_test import parse_ids  # noqa: E402  （复用 ID 解析）


#: 判定「已回到零点」的容差（rad）
ZERO_TOLERANCE = 0.02


def read_zero_state(tr: ATTransport, mid: int, timeout: float = 0.3) -> dict:
    """只读读取某关节的零位相关参数"""
    _i, mech_pos = tr.read_param(mid, ParamIndex.MECH_POS, timeout=timeout)
    _i, zero_sta = tr.read_param(mid, ParamIndex.ZERO_STA, timeout=timeout)
    _i, add_offset = tr.read_param(mid, ParamIndex.ADD_OFFSET, timeout=timeout)
    return {"mid": mid, "mech_pos": mech_pos, "zero_sta": zero_sta, "add_offset": add_offset}


def fmt(v, spec="{:.4f}"):
    return "None" if v is None else spec.format(v)


def cmd_verify(tr: ATTransport, ids, timeout: float) -> int:
    """只读打印零位状态，判断是否已标定"""
    print("=" * 68)
    print("  零位状态检查（只读）")
    print("=" * 68)
    print("  {:<5}{:>14}{:>12}{:>16}{:>14}".format(
        "ID", "MECH_POS", "ZERO_STA", "ADD_OFFSET", "判定"))
    print("  " + "-" * 62)
    uncalibrated = []
    for mid in ids:
        st = read_zero_state(tr, mid, timeout)
        if st["mech_pos"] is None:
            verdict = "无响应"
        elif st["zero_sta"] in (None, 0) and (st["add_offset"] in (None, 0.0)):
            verdict = "未标定"
            uncalibrated.append(mid)
        else:
            verdict = "已标定"
        print("  {:<5}{:>14}{:>12}{:>16}{:>14}".format(
            mid, fmt(st["mech_pos"]), str(st["zero_sta"]),
            fmt(st["add_offset"]), verdict))
    print("  " + "-" * 62)
    if uncalibrated:
        print("\n  ⚠ 关节 {} 零位未标定 —— 位置读数会在 0/2π 处跳变，".format(uncalibrated))
        print("    必须先执行标定（去掉 --verify）才能做点动/重力补偿/示教。")
        return 1
    print("\n  全部关节零位已标定。")
    return 0


def cmd_calibrate(tr: ATTransport, ids, timeout: float, dry_run: bool,
                  save: bool) -> int:
    """执行零位标定"""
    print("=" * 68)
    print("  零位标定{}".format("（预演 --dry-run，不会发送任何写指令）" if dry_run else ""))
    print("=" * 68)

    before = {}
    print("\n[1/4] 读取标定前位置 ...")
    for mid in ids:
        st = read_zero_state(tr, mid, timeout)
        before[mid] = st
        if st["mech_pos"] is None:
            print("  ✗ ID{} 无响应，中止（避免只标定部分关节）".format(mid))
            return 2
        print("  ID{}  MECH_POS={:+.4f} rad  ZERO_STA={}  ADD_OFFSET={}".format(
            mid, st["mech_pos"], st["zero_sta"], fmt(st["add_offset"])))

    print("\n[2/4] 发送 SET_ZERO（Type 6）...")
    if dry_run:
        for mid in ids:
            print("  [预演] ID{} ← SET_ZERO".format(mid))
    else:
        for mid in ids:
            tr.send(CommType.SET_ZERO, mid, payload_set_zero())
            print("  ID{} ← SET_ZERO 已发送".format(mid))
            time.sleep(0.1)

    print("\n[3/4] 复读验证 ...")
    time.sleep(0.2)
    after = {}
    all_zero = True
    for mid in ids:
        st = read_zero_state(tr, mid, timeout)
        after[mid] = st
        pos = st["mech_pos"]
        ok = pos is not None and abs(pos) < ZERO_TOLERANCE
        if not dry_run:
            all_zero = all_zero and ok
        print("  ID{}  MECH_POS={:>10}  ZERO_STA={}  ADD_OFFSET={}  {}".format(
            mid, fmt(pos), str(st["zero_sta"]), fmt(st["add_offset"]),
            "" if dry_run else ("✓ 已归零" if ok else "✗ 未归零")))
    if dry_run:
        print("\n  [预演] 未发送任何写指令，电机状态未改变。")

    print("\n[4/4] 保存到 Flash（Type 22 SAVE_PARAMS）...")
    if dry_run:
        for mid in ids:
            print("  [预演] ID{} ← SAVE_PARAMS".format(mid))
    elif not save:
        print("  已跳过（--no-save）：本次标定掉电后会丢失")
    else:
        for mid in ids:
            tr.send(CommType.SAVE_PARAMS, mid, payload_save_params())
            print("  ID{} ← SAVE_PARAMS 已发送".format(mid))
            time.sleep(0.1)

    print("\n" + "=" * 68)
    if dry_run:
        print("  预演完成。去掉 --dry-run 即真正执行。")
        return 0
    if not all_zero:
        print("  ⚠ 有节点未归零到 ±{:.2f} rad，请复核；如异常可断电重启后再试。".format(
            ZERO_TOLERANCE))
        return 1
    print("  零位标定完成{}。".format("并已保存到 Flash" if save else "（未保存）"))
    print("  注意：所有旧的目标位置 / 示教轨迹已作废，需重新采集。")
    return 0


def confirm(ids) -> bool:
    """交互确认"""
    print("\n" + "!" * 68)
    print("  即将把**当前姿态**设为关节 {} 的零点，并写入 Flash。".format(ids))
    print("  请确认：")
    print("    1) 机械臂已被支撑好，不会因重力下坠")
    print("    2) 当前姿态就是你希望的「零位姿态」")
    print("    3) 没有正在运行的控制/示教程序占用串口")
    print("!" * 68)
    try:
        ans = input("  输入 YES 继续，其它任意键取消: ").strip()
    except EOFError:
        return False
    return ans == "YES"


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  set_zero 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) SET_ZERO 载荷：data[0]=1，其余 0
    p = payload_set_zero()
    check("payload_set_zero 长度=8", len(p) == 8, len(p))
    check("payload_set_zero data[0]=1", p[0] == 1, p.hex(" "))
    check("payload_set_zero 其余为0", all(b == 0 for b in p[1:]), p.hex(" "))

    # 2) SAVE_PARAMS 载荷：全 0
    p2 = payload_save_params()
    check("payload_save_params 长度=8", len(p2) == 8, len(p2))
    check("payload_save_params 全0", all(b == 0 for b in p2), p2.hex(" "))

    # 3) 通信类型常量正确
    check("CommType.SET_ZERO=6", int(CommType.SET_ZERO) == 6, int(CommType.SET_ZERO))
    check("CommType.SAVE_PARAMS=22", int(CommType.SAVE_PARAMS) == 22,
          int(CommType.SAVE_PARAMS))

    # 4) 容差判定逻辑
    check("±0.02 内判为归零", abs(0.01) < ZERO_TOLERANCE, ZERO_TOLERANCE)
    check("0.05 判为未归零", not (abs(0.05) < ZERO_TOLERANCE), ZERO_TOLERANCE)

    # 5) fmt 处理 None
    check("fmt(None)='None'", fmt(None) == "None", fmt(None))

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="零位标定（Type 6 SET_ZERO + Type 22 SAVE_PARAMS）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.set_zero --port COM10 --verify
  python -m arm_control.set_zero --port COM10 --dry-run
  python -m arm_control.set_zero --port COM10 --ids 1-6
  python -m arm_control.set_zero --selftest
""",
    )
    p.add_argument("--port", default=None, help="串口名（如 COM10）")
    p.add_argument("--auto", action="store_true", help="自动扫描串口")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率（默认 921600）")
    p.add_argument("--ids", default="1-6", help="关节 ID（默认 1-6）")
    p.add_argument("--timeout", type=float, default=0.3, help="单次读超时秒（默认 0.3）")
    p.add_argument("--verify", action="store_true", help="只读检查零位状态，不标定")
    p.add_argument("--dry-run", action="store_true", help="预演，不发送任何写指令")
    p.add_argument("--no-save", action="store_true", help="只标定不写 Flash（掉电丢失）")
    p.add_argument("--yes", action="store_true", help="跳过交互确认（脚本化用）")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()

    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    ids = parse_ids(args.ids)

    port = args.port
    if port is None or args.auto:
        print("自动扫描串口 ...")
        found, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if found is None:
            print("未找到可通信的串口。")
            return 2
        port = found
        print("已选中: {}".format(port))

    # ⚠️ 只读模式用于 --verify 与 --dry-run（预演时若误发写指令会被 transport 直接拒绝）；
    #    真正标定时才切换到可写模式
    if args.verify or args.dry_run:
        with ATTransport(port=port, baudrate=args.baudrate, read_only=True) as tr:
            if args.verify:
                return cmd_verify(tr, ids, args.timeout)
            return cmd_calibrate(tr, ids, args.timeout, dry_run=True,
                                 save=not args.no_save)

    if not args.yes:
        if not confirm(ids):
            print("已取消。")
            return 0

    with ATTransport(port=port, baudrate=args.baudrate, read_only=False) as tr:
        return cmd_calibrate(tr, ids, args.timeout, dry_run=False,
                             save=not args.no_save)


if __name__ == "__main__":
    raise SystemExit(main())
