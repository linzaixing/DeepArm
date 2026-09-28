# -*- coding: utf-8 -*-
"""
CAN 通信质量量化测试（**只读，零风险**）

背景
----
自研六轴臂用菊花链供电 + USB 转 CAN 模块，CAN 总线目前只有**单端 120Ω**
终端电阻（甚至可能两端都没有）。缺少终端电阻会在 1 Mbps 下造成信号反射、
振铃与位错误，表现为**随机丢帧**。静态低频通信往往"看起来正常"，
但在 1200+ 帧/秒的高频控制下就会暴露。

本脚本用**纯只读**请求（Type 17 读参数）量化这条总线的实际可靠性：

  * 成功率 / 超时率
  * 往返延迟（min / 均值 / P50 / P95 / max）
  * 延迟抖动（标准差）
  * 逐关节对比（定位是某个电机/某段线缆的问题）

它**不会**发送任何运控/使能/写参数指令，电机不会有任何动作。

用法::

    python -m arm_control.bus_quality_test --auto                 # 自动找串口
    python -m arm_control.bus_quality_test --port COM10 --count 200
    python -m arm_control.bus_quality_test --port COM10 --ids 1-6 --param mech_pos
    python -m arm_control.bus_quality_test --selftest             # 离线自检（不接硬件）

判读标准（经验值）
------------------
  * 成功率 ≥ 99.9% 且 P95 延迟 < 3ms → 总线健康
  * 成功率 95%~99.9%            → 有隐患，建议补 120Ω 终端电阻后再跑高频控制
  * 成功率 < 95%                → 不要直接上 200Hz 控制循环，先修总线
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.protocol import ParamIndex
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .protocol import ParamIndex
    from .transport import ATTransport, find_at_port, pyserial_available


#: 可测参数（全部为只读参数）
PARAM_CHOICES = {
    "run_mode": ParamIndex.RUN_MODE,
    "mech_pos": ParamIndex.MECH_POS,
    "mech_vel": ParamIndex.MECH_VEL,
    "vbus": ParamIndex.VBUS,
    "limit_torque": ParamIndex.LIMIT_TORQUE,
    "zero_sta": ParamIndex.ZERO_STA,
}


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------
class Stats:
    """单个关节的通信统计"""

    def __init__(self, mid: int):
        self.mid = int(mid)
        self.attempts = 0
        self.ok = 0
        self.timeouts = 0
        self.latencies = []  # 秒

    def add_ok(self, latency: float):
        self.attempts += 1
        self.ok += 1
        self.latencies.append(float(latency))

    def add_timeout(self):
        self.attempts += 1
        self.timeouts += 1

    @property
    def success_rate(self) -> float:
        return self.ok / self.attempts if self.attempts else 0.0

    def latency_stats(self) -> dict:
        if not self.latencies:
            return {}
        vals = sorted(self.latencies)
        n = len(vals)

        def pct(p):
            idx = min(n - 1, max(0, int(round(p * (n - 1)))))
            return vals[idx]

        return {
            "min": vals[0],
            "mean": sum(vals) / n,
            "p50": pct(0.50),
            "p95": pct(0.95),
            "max": vals[-1],
            "stdev": statistics.pstdev(vals) if n > 1 else 0.0,
        }


def merge_stats(items) -> Stats:
    """把多个 Stats 合并成一个总计"""
    total = Stats(0)
    for s in items:
        total.attempts += s.attempts
        total.ok += s.ok
        total.timeouts += s.timeouts
        total.latencies.extend(s.latencies)
    return total


def verdict(overall: Stats) -> tuple:
    """
    根据总体统计给出 (等级, 结论文字)。

    等级：OK / WARN / BAD
    """
    if overall.attempts == 0:
        return "BAD", "没有任何有效样本"
    rate = overall.success_rate
    lat = overall.latency_stats()
    p95 = lat.get("p95", 0.0)
    if rate >= 0.999 and p95 < 0.003:
        return "OK", "总线健康：可放心上 200Hz 控制循环"
    if rate >= 0.95:
        return "WARN", (
            "存在丢帧隐患（成功率 {:.2%}，P95 {:.1f}ms）："
            "建议补齐 CAN 两端各 120Ω 终端电阻后再跑高频控制".format(rate, p95 * 1000)
        )
    return "BAD", (
        "总线质量不合格（成功率 {:.2%}）："
        "先检查终端电阻、菊花链供电压降与线缆屏蔽，不要直接上高频控制".format(rate)
    )


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def parse_ids(text: str) -> list:
    """解析 '1-6' / '1,3,5' / '1-3,5' 形式的 ID 列表"""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def run_test(port: str, ids, param_index: int, count: int, timeout: float,
             baudrate: int, interval: float, verbose: bool) -> int:
    """执行通信质量测试，返回进程退出码"""
    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    stats = {mid: Stats(mid) for mid in ids}

    # ⚠️ 只读模式：transport 层会拒绝一切非白名单通信类型，双重保险
    tr = ATTransport(port=port, baudrate=baudrate, timeout=timeout, read_only=True)
    try:
        tr.open()
    except Exception as exc:  # noqa: BLE001
        print("打开串口 {} 失败：{}".format(port, exc))
        return 2

    print("=" * 68)
    print("  CAN 通信质量测试（只读）")
    print("=" * 68)
    print("  串口    : {} @ {} 8N1".format(port, baudrate))
    print("  关节    : {}".format(ids))
    print("  参数    : {}".format(param_index_name(param_index)))
    print("  轮次    : {} 轮（每轮依次轮询所有关节）".format(count))
    print("  单次超时: {:.0f} ms".format(timeout * 1000))
    print("-" * 68)

    try:
        for round_idx in range(count):
            for mid in ids:
                t0 = time.perf_counter()
                try:
                    idx, _val = tr.read_param(mid, param_index, timeout=timeout)
                except Exception as exc:  # noqa: BLE001
                    idx = None
                    if verbose:
                        print("  ID{} 异常：{}".format(mid, exc))
                dt = time.perf_counter() - t0
                if idx is None:
                    stats[mid].add_timeout()
                else:
                    stats[mid].add_ok(dt)
                if interval > 0:
                    time.sleep(interval)
            if verbose and (round_idx + 1) % max(1, count // 10) == 0:
                done = merge_stats(stats.values())
                print("  进度 {}/{}  成功率 {:.2%}".format(
                    round_idx + 1, count, done.success_rate))
    except KeyboardInterrupt:
        print("\n  用户中断，输出已完成部分的统计")
    finally:
        tr.close()

    print_report(stats, ids)
    overall = merge_stats(stats.values())
    level, text = verdict(overall)
    print("\n[{}] {}".format(level, text))
    return 0 if level == "OK" else 1


def param_index_name(param_index: int) -> str:
    for name, idx in PARAM_CHOICES.items():
        if idx == param_index:
            return name
    return hex(param_index)


def print_report(stats: dict, ids):
    """打印逐关节 + 总体统计表"""
    print("\n" + "=" * 68)
    print("  逐关节统计")
    print("=" * 68)
    header = "  {:<6}{:>7}{:>7}{:>8}  {:>7}{:>7}{:>7}{:>7}{:>7}".format(
        "ID", "尝试", "成功", "成功率", "均值ms", "P50ms", "P95ms", "最大ms", "抖动ms")
    print(header)
    print("  " + "-" * 64)
    for mid in ids:
        s = stats[mid]
        lat = s.latency_stats()
        if lat:
            print("  {:<6}{:>7}{:>7}{:>8.2%}  {:>7.2f}{:>7.2f}{:>7.2f}{:>7.2f}{:>7.2f}".format(
                mid, s.attempts, s.ok, s.success_rate,
                lat["mean"] * 1000, lat["p50"] * 1000, lat["p95"] * 1000,
                lat["max"] * 1000, lat["stdev"] * 1000))
        else:
            print("  {:<6}{:>7}{:>7}{:>8.2%}  {:>7}".format(
                mid, s.attempts, s.ok, s.success_rate, "--"))

    overall = merge_stats(stats.values())
    lat = overall.latency_stats()
    print("  " + "-" * 64)
    if lat:
        print("  {:<6}{:>7}{:>7}{:>8.2%}  {:>7.2f}{:>7.2f}{:>7.2f}{:>7.2f}{:>7.2f}".format(
            "合计", overall.attempts, overall.ok, overall.success_rate,
            lat["mean"] * 1000, lat["p50"] * 1000, lat["p95"] * 1000,
            lat["max"] * 1000, lat["stdev"] * 1000))

    # 逐关节差异提示：定位问题线缆/电机
    bad = [m for m in ids if stats[m].attempts and stats[m].success_rate < 0.99]
    if bad:
        print("\n  ⚠ 以下关节成功率 < 99%，重点检查其线缆/接插件：{}".format(bad))


# --------------------------------------------------------------------------
# 离线自检（不接硬件）
# --------------------------------------------------------------------------
def selftest() -> int:
    """验证统计/判定逻辑，无需硬件"""
    print("=" * 68)
    print("  bus_quality_test 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) ID 解析
    check("parse_ids '1-6'", parse_ids("1-6") == [1, 2, 3, 4, 5, 6], parse_ids("1-6"))
    check("parse_ids '1-3,5'", parse_ids("1-3,5") == [1, 2, 3, 5], parse_ids("1-3,5"))
    check("parse_ids '2,2,1' 去重排序", parse_ids("2,2,1") == [1, 2], parse_ids("2,2,1"))

    # 2) Stats 计数
    s = Stats(1)
    for lat in (0.001, 0.002, 0.003):
        s.add_ok(lat)
    s.add_timeout()
    check("attempts=4", s.attempts == 4, s.attempts)
    check("ok=3", s.ok == 3, s.ok)
    check("timeouts=1", s.timeouts == 1, s.timeouts)
    check("success_rate=0.75", abs(s.success_rate - 0.75) < 1e-9, s.success_rate)

    # 3) 延迟统计
    lat = s.latency_stats()
    check("latency min", abs(lat["min"] - 0.001) < 1e-9, lat)
    check("latency max", abs(lat["max"] - 0.003) < 1e-9, lat)
    check("latency mean", abs(lat["mean"] - 0.002) < 1e-9, lat)
    check("latency p95 在 [min,max]", lat["min"] <= lat["p95"] <= lat["max"], lat)

    # 4) 合并
    a, b = Stats(1), Stats(2)
    a.add_ok(0.001)
    b.add_timeout()
    m = merge_stats([a, b])
    check("merge attempts=2", m.attempts == 2, m.attempts)
    check("merge ok=1", m.ok == 1, m.ok)

    # 5) 判定等级
    good = Stats(0)
    for _ in range(1000):
        good.add_ok(0.001)
    check("verdict OK", verdict(good)[0] == "OK", verdict(good))
    warn = Stats(0)
    for _ in range(970):
        warn.add_ok(0.001)
    for _ in range(30):
        warn.add_timeout()
    check("verdict WARN", verdict(warn)[0] == "WARN", verdict(warn))
    bad = Stats(0)
    for _ in range(100):
        bad.add_ok(0.001)
    for _ in range(100):
        bad.add_timeout()
    check("verdict BAD", verdict(bad)[0] == "BAD", verdict(bad))
    empty = Stats(0)
    check("verdict 空样本=BAD", verdict(empty)[0] == "BAD", verdict(empty))

    # 6) 高延迟应把 OK 降级为 WARN
    slow = Stats(0)
    for i in range(1000):
        slow.add_ok(0.001 if i < 900 else 0.02)
    check("verdict 高 P95 → WARN", verdict(slow)[0] == "WARN", verdict(slow))

    # 7) 参数名映射
    check("param_index_name", param_index_name(ParamIndex.RUN_MODE) == "run_mode",
          param_index_name(ParamIndex.RUN_MODE))

    print("\n  结果：{} 通过 / {} 失败".format(
        len(failures) and "部分" or "全部", len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="CAN 通信质量量化测试（只读，零风险）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.bus_quality_test --auto
  python -m arm_control.bus_quality_test --port COM10 --count 200 --verbose
  python -m arm_control.bus_quality_test --port COM10 --ids 1-6 --param vbus
  python -m arm_control.bus_quality_test --selftest
""",
    )
    p.add_argument("--port", default=None, help="串口名（如 COM10）；不给则用 --auto 自动探测")
    p.add_argument("--auto", action="store_true", help="自动扫描并选中能读到电机的串口")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率（默认 921600）")
    p.add_argument("--ids", default="1-6", help="关节 ID，如 '1-6' 或 '1,3,5'（默认 1-6）")
    p.add_argument("--param", default="run_mode", choices=sorted(PARAM_CHOICES),
                   help="被测只读参数（默认 run_mode）")
    p.add_argument("--count", type=int, default=100, help="轮询轮次（默认 100）")
    p.add_argument("--timeout", type=float, default=0.05, help="单次超时秒（默认 0.05）")
    p.add_argument("--interval", type=float, default=0.0,
                   help="每帧之间额外间隔秒（默认 0，模拟高频连续通信）")
    p.add_argument("--verbose", action="store_true", help="打印进度")
    p.add_argument("--selftest", action="store_true", help="离线自检，不接硬件")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()

    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    port = args.port
    if port is None or args.auto:
        print("自动扫描串口 ...")
        found, _details = find_at_port(baudrate=args.baudrate, probe_id=parse_ids(args.ids)[0])
        if found is None:
            print("未找到可通信的串口。请检查 USB 转 CAN 模块与供电。")
            return 2
        port = found
        print("已选中: {}".format(port))

    ids = parse_ids(args.ids)
    param_index = PARAM_CHOICES[args.param]
    return run_test(
        port=port, ids=ids, param_index=param_index, count=args.count,
        timeout=args.timeout, baudrate=args.baudrate, interval=args.interval,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    raise SystemExit(main())
