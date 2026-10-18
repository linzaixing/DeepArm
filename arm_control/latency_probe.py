# -*- coding: utf-8 -*-
"""
遥操作链路：端到端**延迟量化** + **断链/丢包注入**测试

背景（对照《商用机械臂能力与性能测试验收调研报告》实验 E06「遥操作链路」）
-------------------------------------------------------------------
E06 要求：「同一时间基准记录主端指令和从端反馈，测试不同负载及网络延迟」，
结果字段为**端到端延迟 P50/P95/P99、抖动、跟踪误差、丢包恢复**。

本项目此前**没有任何延迟量化手段**（控制频率高只是接口事实，不证明延迟低）。
本模块补齐两块能力：

1. `LatencyProbe` —— 以**同一单调时钟**（`time.perf_counter`）记录「主端发号 →
   从端回显」的往返延迟，统计 **P50/P95/P99、抖动、丢包率、跟踪误差**。
   时间基准说明：主端发号时刻 `t0`、从端收到时刻 `t1`（可选，由从端回传）、
   主端收到回显时刻 `t2`。往返 RTT=`t2-t0`；单向（前向）=`t1-t0`、
   回程=`t2-t1`；抖动 = 相邻 RTT 差的均值绝对偏差（MAD）。

2. `LinkInjector` —— **断链注入**：按概率丢包 + 连续突发丢包，用于验证
   「丢包后能否恢复」（下一帧成功回显 ⇒ 已恢复）与降级行为。

3. `LoopbackEcho` —— 纯软回环（带可配延迟/抖动/丢包），供**离线自检**与
   「不同网络延迟」对比实验；真机上可替换为 websocket/串口收发。

用法::

    python -m arm_control.latency_probe --selftest
    python -m arm_control.latency_probe --sim --count 2000 --delay 5 --loss 0.05
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import threading
import time

if __package__ in (None, ""):
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pct(sorted_vals, q: float) -> float:
    """百分位数（线性插值，q∈[0,100]）"""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


# --------------------------------------------------------------------------
# 断链/丢包注入
# --------------------------------------------------------------------------
class LinkInjector:
    """
    丢包/断链注入器。

    Args:
        loss:   独立丢包概率（0..1）
        burst:  突发丢包长度（>0 时，一旦命中丢包，就**连续丢** burst 个）
        seed:   随机种子（可复现）
        down_windows: `[(t_start_s, t_end_s), ...]` 完全断链时间窗（按注入器
                      单调时钟）；窗内一律丢弃，用于测「断链恢复」。
    """

    def __init__(self, loss: float = 0.0, burst: int = 0, seed: int = 0,
                 down_windows=None):
        self.loss = max(0.0, min(1.0, float(loss)))
        self.burst = max(0, int(burst))
        self._rng = random.Random(int(seed))
        self.down_windows = list(down_windows or [])
        self._remaining_burst = 0
        self.stats = {"sent": 0, "dropped": 0}

    def allow(self, now: float = None) -> bool:
        """返回 True=放行，False=丢弃"""
        self.stats["sent"] += 1
        now = time.perf_counter() if now is None else now
        for a, b in self.down_windows:
            if a <= now <= b:
                self.stats["dropped"] += 1
                return False
        if self._remaining_burst > 0:
            self._remaining_burst -= 1
            self.stats["dropped"] += 1
            return False
        if self.loss > 0 and self._rng.random() < self.loss:
            self._remaining_burst = self.burst
            self.stats["dropped"] += 1
            return False
        return True

    def reset(self):
        self._remaining_burst = 0
        self.stats = {"sent": 0, "dropped": 0}


# --------------------------------------------------------------------------
# 延迟探针
# --------------------------------------------------------------------------
class LatencyProbe:
    """
    记录「主端发号 → 从端回显」的延迟样本。

    约定：每条指令带一个**自增 seq**；从端回显必须携带同一 seq（可选携带
    从端收到的时刻 `t1` 与从端自身状态，用于单向延迟与跟踪误差）。
    """

    def __init__(self, name: str = "link"):
        self.name = name
        self._sent = {}          # seq -> t0
        self._order = []         # 完成顺序
        self.rtt = []            # ms
        self.oneway_fwd = []     # ms（需从端回传 t1）
        self.oneway_back = []    # ms
        self.tracking = []       # 跟踪误差（任意标量，调用方给）
        self.lost = 0
        self.late = 0
        self.timeout_ms = None   # >0 时，超过该值未回显记为丢包（需调用 sweep）

    # ---- 记录 ----
    def send(self, seq: int) -> float:
        t0 = time.perf_counter()
        if seq not in self._sent:
            self._order.append(seq)
        self._sent[seq] = t0
        return t0

    def ack(self, seq: int, t1: float = None, tracking_err: float = None) -> float:
        t2 = time.perf_counter()
        t0 = self._sent.pop(seq, None)
        if t0 is None:
            return float("nan")
        rtt_ms = (t2 - t0) * 1000.0
        self.rtt.append(rtt_ms)
        if t1 is not None:
            self.oneway_fwd.append((t1 - t0) * 1000.0)
            self.oneway_back.append((t2 - t1) * 1000.0)
        if tracking_err is not None:
            self.tracking.append(float(tracking_err))
        return rtt_ms

    def sweep(self, timeout_ms: float = None):
        """把超过 `timeout_ms` 仍未回显的 seq 记为丢包（需外部周期调用）"""
        to = self.timeout_ms if timeout_ms is None else timeout_ms
        if not to or to <= 0:
            return
        now = time.perf_counter()
        dead = [s for s, t0 in self._sent.items() if (now - t0) * 1000.0 > to]
        for s in dead:
            self._sent.pop(s, None)
            self.lost += 1

    def note_late(self, n: int = 1):
        self.late += int(n)

    # ---- 统计 ----
    def report(self) -> dict:
        rtt = sorted(self.rtt)
        rep = {
            "name": self.name,
            "n": len(self.rtt),
            "sent": len(self._order),
            "lost": self.lost,
            "loss_ratio": (self.lost / len(self._order)) if self._order else 0.0,
            "rtt_ms": {
                "p50": round(_pct(rtt, 50), 3),
                "p95": round(_pct(rtt, 95), 3),
                "p99": round(_pct(rtt, 99), 3),
                "min": round(rtt[0], 3) if rtt else float("nan"),
                "max": round(rtt[-1], 3) if rtt else float("nan"),
                "mean": round(statistics.fmean(self.rtt), 3) if self.rtt else float("nan"),
            },
            "jitter_ms": round(self._jitter(), 3),
        }
        if self.oneway_fwd:
            f = sorted(self.oneway_fwd)
            rep["oneway_fwd_ms"] = {"p50": round(_pct(f, 50), 3),
                                    "p95": round(_pct(f, 95), 3),
                                    "p99": round(_pct(f, 99), 3)}
        if self.oneway_back:
            b = sorted(self.oneway_back)
            rep["oneway_back_ms"] = {"p50": round(_pct(b, 50), 3),
                                     "p95": round(_pct(b, 95), 3),
                                     "p99": round(_pct(b, 99), 3)}
        if self.tracking:
            rep["tracking_err"] = {"mean": round(statistics.fmean(self.tracking), 5),
                                   "max": round(max(self.tracking), 5)}
        return rep

    def _jitter(self) -> float:
        """抖动 = 相邻 RTT 绝对差的均值（MAD，越小越稳）"""
        if len(self.rtt) < 2:
            return 0.0
        d = [abs(self.rtt[i + 1] - self.rtt[i]) for i in range(len(self.rtt) - 1)]
        return statistics.fmean(d)

    def reset(self):
        self._sent.clear()
        self._order.clear()
        self.rtt.clear()
        self.oneway_fwd.clear()
        self.oneway_back.clear()
        self.tracking.clear()
        self.lost = 0
        self.late = 0


# --------------------------------------------------------------------------
# 软回环（离线自检 / 延迟对比实验用）
# --------------------------------------------------------------------------
class LoopbackEcho:
    """
    在后台线程里把「主端发的 seq」延迟 `delay_ms`（±`jitter_ms`）后回显。

    每个回显包携带从端收到时刻 `t1`（同一 perf_counter 基准）⇒ 可算单向延迟。
    可在回显前调用 `injector.allow()` 注入丢包/断链。
    """

    def __init__(self, delay_ms: float = 2.0, jitter_ms: float = 0.0,
                 injector: LinkInjector = None, track_fn=None):
        self.delay_ms = float(delay_ms)
        self.jitter_ms = float(jitter_ms)
        self.injector = injector
        self.track_fn = track_fn
        self._rng = random.Random(1234)
        self._alive = False
        self._thread = None
        self._lock = threading.Lock()
        self._queue = []         # [(due_ts, seq, t1)]
        self.delivered = 0

    def start(self):
        self._alive = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._alive = False
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def push(self, seq: int):
        """主端发号：从端立即收到（t1=now），按 delay 排队回显"""
        t1 = time.perf_counter()
        if self.injector is not None and not self.injector.allow(t1):
            return
        due = t1 + self.delay_ms / 1000.0
        if self.jitter_ms > 0:
            due += self._rng.uniform(-self.jitter_ms, self.jitter_ms) / 1000.0
        with self._lock:
            self._queue.append((due, seq, t1))

    def _loop(self):
        while self._alive:
            now = time.perf_counter()
            ready = []
            with self._lock:
                rest = []
                for item in self._queue:
                    (ready if item[0] <= now else rest).append(item)
                self._queue = rest
            for _due, seq, t1 in ready:
                self.on_ack(seq, t1)
                self.delivered += 1
            time.sleep(0.0005)

    def on_ack(self, seq, t1):  # 由子类/回调覆盖
        pass


def run_loopback_test(delay_ms: float = 2.0, jitter_ms: float = 0.5,
                      n: int = 1000, loss: float = 0.0, rate_hz: float = 500.0,
                      timeout_ms: float = 50.0, injector: LinkInjector = None):
    """离线自检：软回环上打 n 个 seq，返回 (probe.report(), delivered, injector)"""
    probe = LatencyProbe("loopback")
    inj = injector or LinkInjector(loss=loss, seed=7)

    class _Echo(LoopbackEcho):
        def on_ack(self, seq, t1):
            probe.ack(seq, t1=t1)

    echo = _Echo(delay_ms=delay_ms, jitter_ms=jitter_ms, injector=inj)
    probe.timeout_ms = timeout_ms
    echo.start()
    period = 1.0 / max(1.0, rate_hz)
    nxt = time.perf_counter()
    try:
        for seq in range(n):
            probe.send(seq)
            echo.push(seq)
            nxt += period
            sleep = nxt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            probe.sweep()
        # 收尾：等最后一波回显
        time.sleep((delay_ms + jitter_ms + 10.0) / 1000.0)
        probe.sweep()
    finally:
        echo.stop()
    return probe.report(), echo.delivered, inj


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  latency_probe 离线自检（延迟量化 + 断链注入）")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) 百分位函数
    check("p50 of 1..11 = 6", abs(_pct(list(range(1, 12)), 50) - 6.0) < 1e-9)
    check("p100 = max", abs(_pct([1, 2, 3], 100) - 3.0) < 1e-9)
    check("p0 = min", abs(_pct([1, 2, 3], 0) - 1.0) < 1e-9)

    # 2) 注入器：0 丢包全放行
    inj0 = LinkInjector(loss=0.0, seed=1)
    check("0丢包全放行", all(inj0.allow() for _ in range(100)))
    # 3) 注入器：100% 丢包
    inj1 = LinkInjector(loss=1.0, seed=1, burst=0)
    check("100%丢包全丢", not any(inj1.allow() for _ in range(50)))
    check("注入器计数", inj1.stats["dropped"] == 50, inj1.stats)
    # 4) 突发丢包：命中后连续丢 burst 个
    inj2 = LinkInjector(loss=1.0, burst=2, seed=1)
    seq_allow = [inj2.allow() for _ in range(6)]
    check("突发丢包长度=1+2", seq_allow[:3] == [False, False, False], seq_allow)
    # 5) 断链时间窗
    now = time.perf_counter()
    inj3 = LinkInjector(down_windows=[(now - 1, now + 1)])
    check("断链窗内丢", not inj3.allow())
    inj4 = LinkInjector(down_windows=[(now + 10, now + 20)])
    check("断链窗外放行", inj4.allow())

    # 6) 无丢包回环：延迟统计合理
    rep, delivered, _ = run_loopback_test(delay_ms=2.0, jitter_ms=0.2,
                                          n=600, loss=0.0, rate_hz=1000.0,
                                          timeout_ms=60.0)
    rtt = rep["rtt_ms"]
    check("无丢包 loss≈0", rep["loss_ratio"] < 0.02, rep["loss_ratio"])
    check("RTT p50 与设定同量级(1~8ms)", 1.0 < rtt["p50"] < 8.0, rtt["p50"])
    check("RTT p99 ≥ p50", rtt["p99"] >= rtt["p50"], (rtt["p50"], rtt["p99"]))
    check("单向延迟已记录", "oneway_fwd_ms" in rep)
    check("抖动字段存在", "jitter_ms" in rep and rep["jitter_ms"] >= 0, rep.get("jitter_ms"))

    # 7) 丢包注入：loss 与统计一致，且有「恢复」（后续帧仍成功）
    inj = LinkInjector(loss=0.15, seed=3)
    rep2, delivered2, inj2b = run_loopback_test(delay_ms=2.0, jitter_ms=0.2,
                                                n=600, rate_hz=1000.0,
                                                timeout_ms=60.0, injector=inj)
    drop_ratio = inj2b.stats["dropped"] / max(1, inj2b.stats["sent"])
    check("丢包率≈0.15(±0.08)", abs(drop_ratio - 0.15) < 0.08, drop_ratio)
    check("统计丢包率>0", rep2["loss_ratio"] > 0.0, rep2["loss_ratio"])
    check("丢包后仍有大量成功(已恢复)", rep2["n"] > 0.5 * 600, (rep2["n"], 600))
    check("未全部丢光（断链可恢复）", delivered2 > 300, delivered2)

    # 8) 跟踪误差记录
    probe = LatencyProbe("t")
    for i in range(5):
        seq = probe.send(i)
        probe.ack(i, tracking_err=0.001 * i)
    r = probe.report()
    check("跟踪误差统计", "tracking_err" in r and abs(r["tracking_err"]["max"] - 0.004) < 1e-9,
          r.get("tracking_err"))

    # 9) sweep 超时丢包
    probe2 = LatencyProbe("s")
    probe2.timeout_ms = 1.0
    probe2.send(1)
    time.sleep(0.003)
    probe2.sweep()
    check("超时未回显记为丢包", probe2.lost == 1, probe2.lost)

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="遥操作延迟量化 + 断链注入测试")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--sim", action="store_true", help="跑软回环延迟实验")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--delay", type=float, default=5.0, help="单向延迟 ms")
    p.add_argument("--jitter", type=float, default=0.5, help="延迟抖动 ms")
    p.add_argument("--loss", type=float, default=0.0, help="丢包率 0..1")
    p.add_argument("--burst", type=int, default=0, help="突发丢包长度")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.sim:
        import json
        inj = LinkInjector(loss=args.loss, burst=args.burst, seed=7)
        rep, delivered, inj2 = run_loopback_test(
            delay_ms=args.delay, jitter_ms=args.jitter, n=args.count,
            rate_hz=1000.0, timeout_ms=max(50.0, args.delay * 5), injector=inj)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        print("注入器：{}".format(inj2.stats))
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
