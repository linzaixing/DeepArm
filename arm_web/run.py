# -*- coding: utf-8 -*-
"""
六轴机械臂网页控制台启动 / 离线自检脚本

用法::

    python -m arm_web.run                 # 启动，浏览器打开 http://localhost:8010
    python -m arm_web.run --selftest      # 离线自检（不需要硬件，不启服务）

⚠️ 首次打开请先选「仿真」模式验证交互；接真机前务必确认机械臂已支撑好、
   周围无人、零位已标定。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time


def selftest() -> int:
    """离线自检：仿真臂 + 管理器全链路，不需要机械臂与相机"""
    from arm_control.safety import JointLimit, SafetyLimiter

    from arm_web.app import (
        ARM_IDS,
        DEFAULT_WINDOW,
        GRIPPER_ID,
        ArmWebManager,
        _r,
        _replay_gains,
        _sanitize,
        build_limits,
        build_measured_limits,
        placeholder_jpeg,
    )
    from arm_web.grasp import GRIP_KD, GRIP_KP
    from arm_web.sim_arm import SimArm

    print("=" * 68)
    print("  arm_web 离线自检（仿真模式，无硬件）")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # ---------------- 0. 快照数值清洗（非有限浮点必须变 None） ----------------
    # 真机故障根因：Arm.heartbeat_age() 在控制环启动前返回 inf（连接真机但
    # 尚未使能 = 最常见的状态），旧版 _r 把 inf 原样放进快照 → json.dumps 抛
    # "Out of range float values are not JSON compliant" → /api/state 500、
    # stream_loop 被异常杀死 → 前端收不到 state → 「使能」按钮永久禁用。
    check("_r 保留有限值", _r(1.23456, 3) == 1.235, _r(1.23456, 3))
    check("_r 保留 None（区分「无数据」）", _r(None) is None)
    check("_r 把 inf 转为 None", _r(float("inf")) is None, _r(float("inf")))
    check("_r 把 -inf 转为 None", _r(float("-inf")) is None, _r(float("-inf")))
    check("_r 把 nan 转为 None", _r(float("nan")) is None, _r(float("nan")))
    check("_r 对非数值返回 None", _r("abc") is None and _r({}) is None)
    check("含 inf 的 dict 可被 json.dumps 序列化",
          json.dumps({"a": _r(float("inf"))}) == '{"a": null}')

    # ---------------- 0b. 广播路径必须产出「浏览器能解析」的 JSON ----------------
    # 实验证实：Python 的 json.dumps 默认 allow_nan=True，会把 inf 写成**裸 Infinity**，
    # 这不是合法 JSON，浏览器 JSON.parse 会抛错 → 前端 catch{return} 静默丢弃整帧
    # → 界面永久冻结（正是「使能按钮点不动 / 远程看不到状态」的机制）。
    # 因此：1) 默认 dumps 确实不报错（证明仅靠 try/except 拦不住）；
    #       2) encode() 必须 allow_nan=False + 清洗，保证输出一定能被严格解析。
    def _strict(text):
        """模拟浏览器 JSON.parse：拒绝 NaN/Infinity 这类非标准字面量"""
        def _bad(tok):
            raise ValueError("nonfinite token " + tok)
        return json.loads(text, parse_constant=_bad)

    check("默认 dumps 会把 inf 写成裸 Infinity（不报错）",
          json.dumps({"a": float("inf")}) == '{"a": Infinity}',
          json.dumps({"a": float("inf")}))
    check("_sanitize 递归清洗 dict/list 内的非有限值",
          _sanitize({"a": [float("inf"), float("nan"), 1.5],
                     "b": {"c": float("-inf")}, "d": "x", "e": True})
          == {"a": [None, None, 1.5], "b": {"c": None}, "d": "x", "e": True})
    check("_sanitize 保留有限浮点原值", _sanitize([2.5]) == [2.5])

    _mgr = ArmWebManager()
    _poisoned = {"type": "state", "a": float("inf"), "b": [float("nan")], "c": 1}
    _txt = _mgr.encode(_poisoned)
    check("encode 对含 inf/nan 的帧仍返回可解析文本",
          _txt is not None and _strict(_txt) == {"type": "state", "a": None, "b": [None], "c": 1},
          _txt)
    check("encode 清洗时累计 push_errors", _mgr._push_errors == 1, _mgr._push_errors)
    check("干净帧 encode 后严格可解析且不计数",
          _strict(_mgr.encode({"type": "state", "a": 1.0})) == {"type": "state", "a": 1.0}
          and _mgr._push_errors == 1)

    # ---------------- 0c. 推送循环必须「永不退出」且「未连接也推帧」 ----------------
    # 旧版 stream_loop 无 try/except：snapshot()/broadcast() 任一异常都会让推送 task
    # 永久死掉，前端此后收不到 state 且无法自愈；且 arm is None 时完全不推，
    # 前端只能收到 WS 首帧那一帧，丢了就永久停在初始界面。
    class _StubWS:
        def __init__(self):
            self.sent = []

        async def send_text(self, text):
            self.sent.append(text)

    async def _loop_probe():
        m = ArmWebManager()
        ws = _StubWS()
        m.clients.add(ws)
        boom = {"n": 0}

        def _bad_snapshot():
            boom["n"] += 1
            if boom["n"] == 2:          # 第 2 帧故意抛异常
                raise RuntimeError("boom")
            return {"type": "state", "n": boom["n"], "push": {}}

        m.snapshot = _bad_snapshot
        task = asyncio.create_task(m.stream_loop())
        await asyncio.sleep(0.25)       # 默认 20Hz → 至少 4 个周期
        alive = not task.done()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return {"alive": alive, "frames": len(ws.sent),
                "loop_errors": m._loop_errors, "n": boom["n"]}

    _lp = asyncio.run(_loop_probe())
    check("stream_loop 遇到异常后仍存活（不退出）", _lp["alive"], _lp)
    check("stream_loop 异常被计数", _lp["loop_errors"] >= 1, _lp)
    check("异常之后仍继续推帧", _lp["n"] > 2 and _lp["frames"] >= 2, _lp)
    check("未连接（arm is None）时也持续推帧", _lp["frames"] >= 3, _lp)

    # ---------------- 1. 软限位构造 ----------------
    center = {1: 0.0, 2: 0.30, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
    limits = build_limits(center, 0.5)
    check("限位数量 = 6", len(limits) == 6, len(limits))
    lim2 = [l for l in limits if l.mid == 2][0]
    check("窗口以实测位姿为中心",
          abs(lim2.pos_min - (-0.20)) < 1e-9 and abs(lim2.pos_max - 0.80) < 1e-9,
          (lim2.pos_min, lim2.pos_max))
    check("限速/限矩已设置",
          lim2.max_vel > 0 and lim2.max_torque > 0 and lim2.kp_max > 0,
          (lim2.max_vel, lim2.max_torque, lim2.kp_max))

    # ---------------- 1b. 真机「实测机械全行程」绝对限位 ----------------
    # 回归：旧行为是「使能位姿 ±0.6」的相对窗口，ID3 中心 3.814 时下界被卡在 3.214，
    #       用户报「ID3 只能到 3.214 就不能再小了」→ 改为实测全行程 3.1~6.2。
    mlim = build_measured_limits()
    check("实测限位数量 = 6（含夹爪 ID6）", len(mlim) == 6, len(mlim))
    check("实测限位是绝对限位（不随起始位姿平移）",
          all(not l.relative_window for l in mlim))
    m3 = [l for l in mlim if l.mid == 3][0]
    check("ID3 用实测全行程 3.1~6.2（不再是 3.214 起）",
          abs(m3.pos_min - 3.1) < 1e-9 and abs(m3.pos_max - 6.2) < 1e-9,
          (m3.pos_min, m3.pos_max))
    m5 = [l for l in mlim if l.mid == 5][0]
    check("ID5 上限 8.1 > 2π 不做 2π 折叠（读数是连续位置）",
          abs(m5.pos_min - 5.1) < 1e-9 and abs(m5.pos_max - 8.1) < 1e-9,
          (m5.pos_min, m5.pos_max))
    m6 = [l for l in mlim if l.mid == 6][0]
    check("夹爪 ID6 全行程 0~1.7（张开=下限 / 闭合=上限）",
          abs(m6.pos_min - 0.0) < 1e-9 and abs(m6.pos_max - 1.7) < 1e-9,
          (m6.pos_min, m6.pos_max))

    _lim3 = SafetyLimiter(build_measured_limits([3]))
    check("限幅器放行 ID3 到 3.1（修复前被相对窗口卡在 3.214）",
          abs(_lim3.clamp_command(3, 3.0)["pos"] - 3.1) < 1e-9,
          _lim3.clamp_command(3, 3.0)["pos"])
    check("限幅器仍拒绝越过 ID3 下限",
          abs(_lim3.clamp_command(3, -99.0)["pos"] - 3.1) < 1e-9,
          _lim3.clamp_command(3, -99.0)["pos"])

    # ---------------- 1b2. 仿真下夹爪也必须用真机行程（单圈行程关节） ----------------
    # 用户反馈「夹爪电机的开合大小不对，没有到最大位置」。
    # 根因：旧版 build_limits 对**所有**关节统一用 `center ± window`，夹爪被算成
    #       [-0.6, +0.6] —— 行程 1.2 rad（真机 1.7），还会跑到真机不可能的负值。
    #       `gripper("open"/"close")` 取的是 pos_min/pos_max，所以张不到最大。
    #       夹爪读数是**单圈物理行程**（不跨圈、无零位偏移），仿真没理由用别的值。
    _slim = build_limits({m: 0.0 for m in ARM_IDS + [GRIPPER_ID]}, 0.6)
    _s6 = [l for l in _slim if l.mid == GRIPPER_ID][0]
    check("仿真夹爪行程 = 真机 0~1.7（不再是 ±0.6）",
          abs(_s6.pos_min) < 1e-9 and abs(_s6.pos_max - 1.7) < 1e-9
          and not _s6.relative_window and not _s6.multi_turn,
          (_s6.pos_min, _s6.pos_max, _s6.relative_window, _s6.multi_turn))
    _s1 = [l for l in _slim if l.mid == 1][0]
    check("仿真臂关节仍用 ±0.6 相对窗口（虚拟 q 以 0 起算）",
          abs(_s1.pos_min + 0.6) < 1e-9 and abs(_s1.pos_max - 0.6) < 1e-9
          and _s1.relative_window,
          (_s1.pos_min, _s1.pos_max, _s1.relative_window))

    # ---------------- 1c. 使能时绝对窗口必须对齐到实测位置（防「一使能就自动运动」） ----------------
    # 真机 2026-09-24 反馈：「点击使能后 ID5 电机从零位自动运动，之前不这样的」。
    # 根因：position_rad 是**连续多圈**读数，绝对限位表却是某一次实测记下的圈内区间；
    #       起始位置落在窗口外时 clamp_command 会把首帧目标直接钳到窗口边界
    #       （ID5 读数 −0.12 / 窗口 [5.1, 8.1] → 钳到 5.1，电机自转 5.2 rad）。
    _limA = SafetyLimiter([JointLimit(5, "腕", 5.1, 8.1, relative_window=False)])
    _mvA, _faA = _limA.rebase_absolute({5: -0.124})
    check("绝对窗口按 2π 对齐到实测位置（同一行程、换了个圈数）",
          not _faA and 5 in _mvA and _mvA[5][1][0] < -0.124 < _mvA[5][1][1], (_mvA, _faA))
    check("对齐后首帧目标不再被钳走（不会自动运动）",
          abs(_limA.clamp_command(5, -0.124)["pos"] - (-0.124)) < 1e-9,
          _limA.clamp_command(5, -0.124)["pos"])

    # 2π 平移也放不进去 → 退化为「以实测位置为中心」的相对窗口（宽度不变），
    # 同样**不许产生运动**（宁可不给行程，也不能一使能就把电机拽到边界）
    _limB = SafetyLimiter([JointLimit(2, "大臂", -3.5, 0.0, relative_window=False)])
    _mvB, _faB = _limB.rebase_absolute({2: 0.4})
    check("平移放不下时退化为相对窗口且行程宽度不变",
          2 in _faB and _limB.limit_of(2).relative_window
          and abs((_limB.limit_of(2).pos_max - _limB.limit_of(2).pos_min) - 3.5) < 1e-9,
          (_faB, _limB.limit_of(2)))
    check("退化后首帧目标同样不被钳走",
          abs(_limB.clamp_command(2, 0.4)["pos"] - 0.4) < 1e-9,
          _limB.clamp_command(2, 0.4)["pos"])
    _limC = SafetyLimiter([JointLimit(5, "腕", 5.1, 8.1, relative_window=False)])
    _mvC, _faC = _limC.rebase_absolute({5: 6.0})
    check("起始位置本来就在窗口内时不做任何改动",
          _mvC == {} and _faC == {} and _limC.limit_of(5).pos_min == 5.1,
          (_mvC, _faC, _limC.limit_of(5)))

    # 夹爪是**单圈行程**（0~1.7），读数不存在「换了个圈数」这回事。若照搬 2π 平移
    # 会得到 [6.28, 7.98] 这种荒谬窗口；平移放不下时又退化成「以实测为中心」的窗口
    # → `gripper("open"/"close")` 的目标（取 pos_min/pos_max）全错。
    _limD = SafetyLimiter([JointLimit(6, "夹爪", 0.0, 1.7, relative_window=False,
                                      multi_turn=False)])
    _mvD, _faD = _limD.rebase_absolute({6: -0.30})
    check("单圈行程关节（夹爪）不做 2π 平移、窗口保持 0~1.7",
          _mvD == {} and 6 in _faD and not _limD.limit_of(6).relative_window
          and _limD.limit_of(6).pos_min == 0.0 and _limD.limit_of(6).pos_max == 1.7,
          (_mvD, _faD, _limD.limit_of(6)))

    # ---------------- 2. 仿真臂：限幅 + 限速 ----------------
    arm = SimArm(build_limits({m: 0.0 for m in ARM_IDS + [GRIPPER_ID]}, 0.6),
                 loop_hz=100.0)
    check("仿真臂关节 = ID1..ID6", arm.ids == [1, 2, 3, 4, 5, 6], arm.ids)
    check("未使能时 is_enabled=False", not arm.is_enabled)

    arm.enable(None, 30.0, 1.0, 0.2, verbose=False)
    check("使能后 is_enabled=True", arm.is_enabled)
    check("使能后控制循环在跑", arm.is_running)
    check("首帧保护：目标 = 实测位置",
          all(abs(arm.get_target(m) - 0.0) < 1e-9 for m in arm.ids),
          arm.get_target())
    check("心跳正常", arm.heartbeat_age() < 0.5, arm.heartbeat_age())

    # 阶跃到窗口外 → 目标保留原值，但实测位置被限幅器钳制在窗口内
    arm.set_target(1, 5.0)
    time.sleep(2.0)
    fb = arm.get_feedback(1)
    pos1 = fb["position_rad"]
    check("超窗口目标被软限位截住", pos1 <= 0.6 + 1e-6, pos1)
    check("已逼近窗口边界", pos1 > 0.5, pos1)
    check("目标值本身不被篡改（钳制在指令层）", abs(arm.get_target(1) - 5.0) < 1e-9,
          arm.get_target(1))

    # 限速：从 0.6 回到 0，0.1s 内最多走 0.5*0.1 = 0.05 rad
    arm.set_target(1, 0.0)
    time.sleep(0.1)
    moved = abs(arm.get_feedback(1)["position_rad"] - 0.6)
    check("单帧增量钳制生效（限速 0.5 rad/s）", moved < 0.15, moved)

    # 前馈力矩提供者被调用
    calls = []

    def _prov(mid, feedback):
        calls.append(mid)
        return 0.0

    arm.set_torque_provider(_prov)
    time.sleep(0.15)
    check("前馈力矩提供者被调用", len(calls) > 0, len(calls))
    arm.set_torque_provider(None)

    # ⚠️ 回归（2026-09-23 真机反馈「柔顺模式下 ID3 被顶死拖不动」）：
    #    前馈必须在**整臂姿态**下算 —— 串臂上任一关节的重力力矩都依赖它之后
    #    所有关节的角度（ID3 的力矩直接由 ID4/ID5 决定）。老实现逐关节调 provider，
    #    provider 只拿得到一路反馈、其余关节被当成 URDF q=0 → 力矩算错、电机顶死。
    poses = []

    def _batch_prov(pos):
        poses.append(dict(pos))
        return {m: 0.0 for m in pos}

    _batch_prov.compute_all = _batch_prov
    n0 = arm.loop_count
    arm.set_torque_provider(_batch_prov)
    time.sleep(0.15)
    arm.set_torque_provider(None)
    dn = arm.loop_count - n0
    check("前馈优先走整臂批量接口", len(poses) > 0, len(poses))
    check("批量前馈每周期只算一次（不是每关节一次）",
          len(poses) <= dn + 2, (len(poses), dn))
    check("批量前馈输入含全部臂关节（ID1~ID5）姿态",
          set(poses[-1]) >= {1, 2, 3, 4, 5}, sorted(poses[-1]))
    check("批量前馈输入姿态均为有限数",
          all(isinstance(v, float) and v == v for v in poses[-1].values()),
          poses[-1])

    arm.disable()
    check("失能后 is_enabled=False", not arm.is_enabled)
    check("失能后控制循环已停", not arm.is_running)

    # ---------------- 3. 管理器全链路（仿真） ----------------
    mgr = ArmWebManager()

    async def _flow():
        out = {}
        await mgr.connect("sim", None, 921600, camera_index=99)  # 99 号相机必然打不开
        out["connected"] = mgr.connected
        out["mode"] = mgr.mode
        out["cam_unavailable"] = not mgr._camera_snapshot()["available"]

        snap = mgr.snapshot()
        out["joints"] = len(snap["joints"])
        out["has_gripper"] = snap["gripper"] is not None
        out["snap_keys"] = all(
            k in snap for k in ("connected", "enabled", "joints", "gripper",
                                "errors", "rec", "camera", "teaching"))

        # 关键回归：此刻正是「已连接、**尚未使能**」—— 心跳为 inf 的状态。
        # 快照必须能直接 json.dumps（REST /api/state 与 WS 首帧都依赖它）。
        try:
            json.dumps(snap, ensure_ascii=False)
            out["snap_json_ok"] = True
        except Exception as exc:  # noqa: BLE001
            out["snap_json_ok"] = "{}: {}".format(type(exc).__name__, exc)
        out["hb_before_enable"] = snap["heartbeat_age"]

        await mgr.enable(30.0, 1.0, DEFAULT_WINDOW)
        out["enabled"] = mgr.enabled
        out["home_recorded"] = len(mgr._home) == 6

        await mgr.jog(1, 0.05)
        out["jog_target"] = mgr.arm.get_target(1)
        await mgr.home()
        out["home_target"] = mgr.arm.get_target(1)

        # 越界目标：实测位置应被钳制
        await mgr.set_target(2, 9.0)
        await asyncio.sleep(1.5)
        out["pos2"] = mgr.snapshot()["joints"][1]["pos"]

        # 柔顺模式在无重力补偿时必须被拒绝（显式摘掉 gravity 来构造该条件）
        keep = mgr.gravity
        mgr.gravity = None
        await mgr.set_compliant(True)
        out["compliant_rejected"] = not mgr._compliant

        # 有重力补偿时应能进入柔顺（kp→0，前馈接管）
        mgr.gravity = keep
        await mgr.set_compliant(True)
        out["compliant_on"] = mgr._compliant
        await mgr.set_compliant(False)
        out["compliant_off"] = not mgr._compliant

        # ---------------- 柔顺 → 位置「无扰动切换」回归 ----------------
        # 真机 2026-09-24 反馈：「开启柔顺模式后正常，再关掉柔顺模式瞬间失控，力矩很大」。
        # 根因：柔顺模式下 kp=0、机械臂被手拖走，但限幅器的**增量钳制基准** `_last_cmd`
        #       仍停在「进入柔顺那一刻」的位姿。退出时旧代码只 set_target、没动基准 →
        #       恢复 kp=30 的首帧误差 =「旧指令位置 − 实际位置」可达 1 rad，且被
        #       max_vel=0.5 rad/s 卡住要好几秒才追平 → 力矩持续打满。
        # 断言：退出柔顺后，增量基准必须已被对齐到实测位置（首帧误差 ≈ 0）。
        await mgr.set_compliant(True)
        for _mid in mgr.arm.limiter.ids:
            _f = mgr.arm.get_feedback(_mid) or {}
            if _f.get("position_rad") is not None:
                # 伪造成「手拖走了 0.5 rad」：基准停在旧位姿
                mgr.arm.limiter.commit(_mid, float(_f["position_rad"]) + 0.5)
        await mgr.set_compliant(False)
        _worst = 0.0
        for _mid in mgr.arm.limiter.ids:
            _f = mgr.arm.get_feedback(_mid) or {}
            _p = _f.get("position_rad")
            _lc = mgr.arm.limiter.last_command(_mid)
            if _p is not None and _lc is not None:
                _worst = max(_worst, abs(_lc - _p))
        out["bumpless_err"] = round(_worst, 6)

        # 窗口重建
        await mgr.set_window(0.3)
        out["window"] = mgr._window
        lim = mgr.arm.limiter.limit_of(3)
        out["win_span"] = round(lim.pos_max - lim.pos_min, 6)
        # 收窄活动窗口**不能**碰夹爪：它是单圈物理行程，「当前位姿 ±window」会把
        # open/close 的目标（pos_min/pos_max）改小 → 「夹爪张不到最大位置」。
        _glim = mgr.arm.limiter.limit_of(GRIPPER_ID)
        out["grip_span_after_window"] = round(_glim.pos_max - _glim.pos_min, 6)

        # 夹爪（ID6）必须与 ID1–ID5 **同一次使能**一起进入状态（真机反馈「夹爪没和其他电机
        # 一起使能、手柄控制不了」）：使能后 ID6 要有目标、有增益，且和臂关节同源。
        out["enable_ids"] = sorted(mgr.arm.get_target().keys())
        out["enable_gain_ids"] = sorted(mgr.arm._gains.keys())
        out["gripper_in_limiter"] = GRIPPER_ID in mgr.arm.limiter
        gsnap = mgr.snapshot()["gripper"] or {}
        out["grip_snap_keys"] = all(
            k in gsnap for k in ("temp", "issues", "faults", "lo", "hi"))
        out["grip_target_after_enable"] = gsnap.get("target")

        # 夹爪
        await mgr.gripper("open")
        out["grip_open"] = mgr.arm.get_target(GRIPPER_ID)
        await mgr.gripper("close")
        out["grip_close"] = mgr.arm.get_target(GRIPPER_ID)

        # 夹爪目标被清掉（极端情况）时应**自愈**而不是静默忽略
        mgr.arm._targets.pop(GRIPPER_ID, None)
        await mgr.gripper("open")
        out["grip_selfheal"] = mgr.arm.get_target(GRIPPER_ID)

        # ---------------- 示教：「开始记录」必须真的能开起来 ----------------
        # 真机反馈「示教状态始终在 idle，没有开启的按钮」。根因：`record_action()`
        # 先判 `self.teacher is None` 就 return，而**第一次**点「开始记录」时 teacher
        # 本来就是 None（它正是由 `start_teaching()` 创建出来的）→ 永远进不去示教。
        # 这里只验证**路由**（teacher 为 None 时也能走到 start_teaching），不真的起
        # 示教线程，避免自检依赖重力映射/真机。
        _started = []

        async def _stub_start(label=""):
            _started.append(label)

        _real_start = mgr.start_teaching
        mgr.start_teaching = _stub_start
        try:
            await mgr.record_action("start", "自检")
        finally:
            mgr.start_teaching = _real_start
        out["teach_start_routed"] = list(_started)

        # ---------------- 示教：夹爪必须同步放开（真机反馈「点示教后夹爪锁死」） ----------------
        # 根因：`DragTeacher.ids = [1,2,3,4,5]` 只把臂关节 kp 归零，ID6 仍被 kp=8
        #       刚性顶在目标上 → 手拖不动 = 「夹爪锁死」。夹爪不该被独立对待。
        # 断言三点：进入示教 kp=0 / 示教中手柄仍能接管 / 退出后无扰动恢复位置控制。
        await mgr.start_teaching("自检")
        out["teach_grip_gains"] = mgr.arm._gains.get(GRIPPER_ID)
        out["teach_state"] = mgr._teaching_state()
        # 夹爪必须被**记录**进轨迹（真机反馈「示教时夹爪的状态没有被记录进去」）：
        # 采样集合 = 控制集合 + ID6。控制集合仍只有 ID1–ID5（每帧写增益的只有它们）。
        out["teach_ctl_ids"] = list(mgr.teacher.ids)
        out["teach_record_ids"] = list(mgr.teacher.record_ids)
        await asyncio.sleep(0.25)          # 50 Hz 采样，至少产出几帧
        _traj = mgr.teacher.trajectory()
        out["teach_traj_ids"] = list(_traj["ids"])
        out["teach_n"] = len(_traj["samples"])
        out["teach_q_len"] = len(_traj["samples"][0]["q"]) if _traj["samples"] else 0
        await mgr.gripper("open")           # 模拟示教中手柄 L2/R2 合爪
        out["teach_grip_cmd"] = mgr.arm._gains.get(GRIPPER_ID)
        await mgr.stop_teaching(save=False)
        out["after_teach_grip_gains"] = mgr.arm._gains.get(GRIPPER_ID)

        # 轨迹列表（目录可能为空）
        out["traj_is_list"] = isinstance(mgr.list_traj(), list)

        # 不存在的轨迹 → 应记录错误而不是抛异常
        await mgr.replay("__not_exist__.json")
        out["bad_replay_ok"] = True

        await mgr.estop()
        out["estop_disabled"] = not mgr.enabled

        await mgr.disconnect()
        out["disconnected"] = not mgr.connected
        out["teaching_idle"] = mgr._teaching_state() == "idle"
        return out

    res = asyncio.run(_flow())
    check("仿真连接成功", res["connected"] and res["mode"] == "sim", res)
    check("无相机时 camera.available=False", res["cam_unavailable"])
    check("快照含 5 个臂关节", res["joints"] == 5, res["joints"])
    check("快照含夹爪", res["has_gripper"])
    check("快照字段齐全", res["snap_keys"])
    check("未使能时快照仍可 JSON 序列化（心跳 inf → None）",
          res["snap_json_ok"] is True,
          "heartbeat_age={!r} / {}".format(res["hb_before_enable"], res["snap_json_ok"]))
    check("使能成功", res["enabled"])
    check("起始位姿已记录 6 个关节", res["home_recorded"])
    check("点动叠加增量", abs(res["jog_target"] - 0.05) < 1e-9, res["jog_target"])
    check("回位目标归零", abs(res["home_target"]) < 1e-9, res["home_target"])
    check("越界目标被限幅截住", res["pos2"] is not None and res["pos2"] <= 0.6 + 1e-6,
          res["pos2"])
    check("无重力补偿时拒绝柔顺模式", res["compliant_rejected"])
    check("有重力补偿时允许柔顺模式", res["compliant_on"])
    check("退出柔顺恢复 kp", res["compliant_off"])
    check("退出柔顺无扰动：增量基准已对齐实测位置（修复「关柔顺瞬间力矩打满」）",
          res["bumpless_err"] < 1e-6, res["bumpless_err"])
    check("活动窗口重建 ±0.3", abs(res["win_span"] - 0.6) < 1e-6, res["win_span"])
    check("收窄活动窗口不碰夹爪行程（仍是 1.7，修复「张不到最大位置」）",
          abs(res["grip_span_after_window"] - 1.7) < 1e-9,
          res["grip_span_after_window"])
    check("夹爪 open → 下限 0.0（真机行程；旧版被 ±0.6 拖到 −0.6，张不到最大）",
          res["grip_open"] is not None and abs(res["grip_open"] - 0.0) < 1e-9,
          res["grip_open"])
    check("夹爪 close → 上限 1.7（真机全行程）",
          res["grip_close"] is not None and abs(res["grip_close"] - 1.7) < 1e-9,
          res["grip_close"])
    check("夹爪 ID6 与臂关节在同一次使能中（目标含 6）",
          res["enable_ids"] == [1, 2, 3, 4, 5, 6], res["enable_ids"])
    check("夹爪 ID6 使能后同样有增益（增益含 6）",
          res["enable_gain_ids"] == [1, 2, 3, 4, 5, 6], res["enable_gain_ids"])
    check("夹爪 ID6 在限幅器内（与臂关节同一套限位）", res["gripper_in_limiter"])
    check("使能后夹爪快照含目标（不是 None）",
          res["grip_target_after_enable"] is not None, res["grip_target_after_enable"])
    check("夹爪快照字段与关节同源（温度/故障/限位）", res["grip_snap_keys"])
    check("夹爪目标缺失时自愈（不静默忽略）",
          res["grip_selfheal"] is not None, res["grip_selfheal"])
    check("示教「开始记录」能路由到 start_teaching（teacher 为 None 时也生效，修复「状态永远 idle」）",
          res["teach_start_routed"] == ["自检"], res["teach_start_routed"])
    check("示教真的进入 recording（不再是 idle）",
          res["teach_state"] == "recording", res["teach_state"])
    check("示教时夹爪同步放开（kp=0，修复「点示教后夹爪锁死」）",
          res["teach_grip_gains"] == (0.0, 0.05), res["teach_grip_gains"])
    check("示教中手柄仍能控制夹爪（L2/R2 重新给增益，不被示教环抹掉）",
          res["teach_grip_cmd"] == (GRIP_KP, GRIP_KD), res["teach_grip_cmd"])
    check("退出示教后夹爪恢复位置控制",
          res["after_teach_grip_gains"] == (GRIP_KP, GRIP_KD),
          res["after_teach_grip_gains"])
    check("示教控制环仍只有 ID1–ID5（夹爪不进控制环）",
          res["teach_ctl_ids"] == [1, 2, 3, 4, 5], res["teach_ctl_ids"])
    check("示教记录集合含夹爪 ID6（修复「示教时夹爪状态没被记录」）",
          res["teach_record_ids"] == [1, 2, 3, 4, 5, 6], res["teach_record_ids"])
    check("轨迹 ids 与采样列数一致且含 ID6",
          res["teach_traj_ids"] == [1, 2, 3, 4, 5, 6] and res["teach_q_len"] == 6
          and res["teach_n"] > 0,
          (res["teach_traj_ids"], res["teach_q_len"], res["teach_n"]))
    check("回放：夹爪用 GRIP_KP/GRIP_KD，臂关节用传入的 kp/kd",
          _replay_gains(GRIPPER_ID, 30.0, 1.0) == (GRIP_KP, GRIP_KD)
          and _replay_gains(3, 30.0, 1.0) == (30.0, 1.0),
          (_replay_gains(GRIPPER_ID, 30.0, 1.0), _replay_gains(3, 30.0, 1.0)))
    check("轨迹列表返回列表", res["traj_is_list"])
    check("不存在的轨迹不抛异常", res["bad_replay_ok"])
    check("急停后失能", res["estop_disabled"])
    check("断开成功", res["disconnected"])
    check("断开后示教状态 idle", res["teaching_idle"])

    # ---------------- 3b. 双相机：两路独立 + 同 index 必须被拒 ----------------
    # ⚠️ 同一 index 不能被同一进程打开两次（第二次必然失败），若不显式拦截，
    #    用户只会看到「打开失败（被占用或不存在）」，排查方向完全错。
    mgr2 = ArmWebManager()

    class _FakeCam:
        """桩相机：只为验证「同 index 双开被拒」的分支，不带任何真实 IO"""

        def __init__(self, index):
            self.index = index
            self.is_open = True
            self.actual = {"width": 640, "height": 480}

        def close(self):
            self.is_open = False

    async def _cam_probe():
        out = {}
        snap = mgr2._camera_snapshot()
        out["has_both"] = ("wrist" in snap and "global" in snap)
        out["top_is_wrist"] = snap["available"] == snap["wrist"]["available"]
        out["both_unavailable"] = (not snap["wrist"]["available"]
                                   and not snap["global"]["available"])

        mgr2.cameras["wrist"] = _FakeCam(99)
        await mgr2.open_camera(99, "global")      # 同 index → 应被拒
        out["global_rejected"] = mgr2.cam("global") is None
        out["reject_msg"] = mgr2.cam_error("global")
        out["wrist_kept"] = mgr2.cam("wrist") is not None
        out["wrist_idx"] = mgr2._cam_info("wrist")["index"]

        # 非法路名必须回落 wrist（旧前端 /video.mjpg 不带参数仍要能用）
        out["kind_fallback"] = (ArmWebManager._kind("nope") == "wrist"
                               and ArmWebManager._kind("global") == "global")
        out["wrong_kind_falls_back"] = mgr2._cam_info("nope")["index"] == 99

        await mgr2.close_camera()                 # kind=None → 关全部
        out["all_closed"] = (mgr2.cam("wrist") is None and mgr2.cam("global") is None
                             and mgr2._camera_snapshot()["available"] is False)
        return out

    _cp = asyncio.run(_cam_probe())
    check("快照含 wrist/global 两路", _cp["has_both"])
    check("顶层 available 与 wrist 一致（旧前端兼容）", _cp["top_is_wrist"])
    check("未配置时两路都不可用", _cp["both_unavailable"])
    check("同 index 双开被拒（global 未打开）", _cp["global_rejected"], _cp)
    check("拒绝原因说明被哪一路占用", "已被" in _cp["reject_msg"]
          and "wrist" in _cp["reject_msg"], _cp["reject_msg"])
    check("被占用的 wrist 未被误关", _cp["wrist_kept"] and _cp["wrist_idx"] == 99)
    check("非法 cam 参数回落 wrist", _cp["kind_fallback"] and _cp["wrong_kind_falls_back"])
    check("close_camera() 关闭全部两路", _cp["all_closed"])

    # ---------------- 3b2. 连接**不得等待相机**（真机实测 MSMF 打开内置摄像头 40 s） ----------------
    # 用户反馈「点击连接后，全局视野要过了好久才打开」。根因是 `cv2.VideoCapture`
    # 在 MSMF 下打开某些摄像头要几十秒，而 connect() 一直 await 它。相机改后台打开后，
    # 「点连接」应立刻返回，两路画面各自就绪后由 camera 广播自己出现。
    mgr3 = ArmWebManager()
    _opened = []

    async def _slow_open(index, kind="wrist"):
        await asyncio.sleep(0.4)          # 模拟慢驱动
        _opened.append(kind)

    async def _nonblock_probe():
        real = mgr3.open_camera
        mgr3.open_camera = _slow_open
        try:
            t0 = time.perf_counter()
            await mgr3.connect("sim", None, 921600, camera_index=0, camera_index2=1)
            dt = time.perf_counter() - t0
            await asyncio.sleep(0.05)     # 让后台任务先跑起来（但远早于 0.4s 的「慢驱动」）
            early = list(_opened)         # 此刻相机还没打开
            pending_msg = mgr3.cam_error("global")
            await asyncio.sleep(0.8)      # 等后台任务跑完
            return {"dt": dt, "early": early, "late": sorted(_opened),
                    "pending_msg": pending_msg}
        finally:
            mgr3.open_camera = real
            await mgr3.disconnect()

    _nb = asyncio.run(_nonblock_probe())
    check("connect 立刻返回（不等相机）", _nb["dt"] < 0.2 and _nb["early"] == [], _nb)
    check("等待期前端能看到「正在打开…」", "正在打开" in _nb["pending_msg"],
          _nb["pending_msg"])
    check("后台任务最终把两路都打开", _nb["late"] == ["global", "wrist"], _nb)

    # ---------------- 3c. 语音桥（WebVoiceController，离线 mock） ----------------
    # 这里同时验证「同步 handle_text + 协程 manager」不会自锁：
    # handle_text 在工作线程里跑，_ask 用 run_coroutine_threadsafe 回事件循环。
    from arm_control.voice import MockClient, handle_text
    from arm_web.app import DryVoiceController, WebVoiceController, api_voice_command

    async def _voice_probe():
        m = ArmWebManager()
        await m.connect("sim", None, 921600, camera_index=99)
        await m.enable(30.0, 1.0, DEFAULT_WINDOW)
        loop = asyncio.get_running_loop()
        ctl = WebVoiceController(m, loop)
        out = {}

        async def run(text, raw):
            return await asyncio.wait_for(
                asyncio.to_thread(handle_text, text, MockClient([raw]), ctl),
                timeout=5.0)          # 死锁则这里超时，测试会明确失败

        it, reply = await run("张开夹爪", '{"action": "grip", "dir": "open"}')
        out["grip_intent"] = it["action"]
        out["grip_skipped"] = ctl.skipped
        out["grip_open"] = m.arm.get_target(GRIPPER_ID)

        ctl.skipped = False
        it, _ = await run("大臂抬一点", '{"action": "jog", "joint": 2, "delta": 0.1}')
        out["jog_target"] = m.arm.get_target(2)
        out["jog_skipped"] = ctl.skipped

        ctl.skipped = False
        it, reply = await run("急停", '{"action": "estop"}')
        out["estop_reply"] = reply
        out["estop_disabled"] = not m.enabled

        # grab：P3 起真的会跑伺服，这里故意放在「已失能」之后 —— 既验证安全闸门
        # 拒绝得干净（一步都不动），又避免在语音小节里塞一次 4s 的完整伺服；
        # 使能状态下的完整闭环在 3e 用真机仿真臂端到端跑。
        ctl.skipped = False
        it, reply = await run("抓杯子", '{"action": "grab", "target": "杯子"}')
        out["grab_action"] = it["action"]
        out["grab_skipped"] = ctl.skipped
        out["grab_reply"] = reply

        # 未使能时任何运动意图都必须被拒且不动手
        ctl.skipped = False
        it, reply = await run("停机", '{"action": "home"}')
        out["home_reply"] = reply
        out["home_skipped"] = ctl.skipped

        # 路由层：无 Key / 未连接 都要给出明确原因（不触网）
        # ⚠️ 临时摘掉环境变量，否则「无 Key」用例会被真 Key 顶掉而失去意义
        _keep_key = os.environ.pop("QWEN_API_KEY", None)
        try:
            out["no_key"] = await api_voice_command({"text": "急停"})
        finally:
            if _keep_key is not None:
                os.environ["QWEN_API_KEY"] = _keep_key
        out["no_key_msg"] = out["no_key"]["reply"]
        out["no_key_ok"] = out["no_key"]["ok"]
        # 干跑控制器（`dry_run=true`）：只翻译意图，**不碰机械臂**（这里全程离线，不调模型）
        dry = DryVoiceController(m, cam="global")
        out["dry_grip"] = dry.grip("close")
        out["dry_grab"] = dry.grab("杯子")
        out["dry_skipped"] = dry.skipped
        out["dry_cam"] = dry.cam
        await m.disconnect()
        out["disc"] = await api_voice_command({"text": "急停", "api_key": "sk-x"})
        return out

    _vp = asyncio.run(_voice_probe())
    check("语音 grip 意图真的动了夹爪",
          _vp["grip_intent"] == "grip" and not _vp["grip_skipped"]
          and _vp["grip_open"] is not None and abs(_vp["grip_open"]) < 1e-9,
          (_vp["grip_intent"], _vp["grip_open"]))
    check("语音 jog 意图真的改了目标",
          abs(_vp["jog_target"] - 0.1) < 1e-9 and not _vp["jog_skipped"],
          _vp["jog_target"])
    check("grab 意图被路由到 P3 伺服：未使能时被拒且不动手",
          _vp["grab_action"] == "grab" and _vp["grab_skipped"]
          and "未使能" in _vp["grab_reply"], _vp["grab_reply"])
    check("语音急停被执行", _vp["estop_disabled"] and "急停" in _vp["estop_reply"])
    check("未使能时回位被拒且不动手",
          _vp["home_skipped"] and "未使能" in _vp["home_reply"], _vp["home_reply"])
    check("无 API Key 时返回明确错误",
          _vp["no_key_ok"] is False and "API Key" in _vp["no_key_msg"],
          _vp["no_key_msg"])
    check("未连接时语音指令被拒",
          _vp["disc"]["ok"] is False and "未连接" in _vp["disc"]["reply"],
          _vp["disc"]["reply"])
    # 干跑（dry_run）：必须「说得像会做、实际一步不动」，且明确标成未执行
    check("dry_run 只回「将执行：…」不执行",
          _vp["dry_skipped"] and _vp["dry_grip"].startswith("将执行：夹爪")
          and "已闭合" not in _vp["dry_grip"], _vp["dry_grip"])
    check("dry_run 会提醒未使能（真正执行时会被拒）",
          "未使能" in _vp["dry_grab"], _vp["dry_grab"])
    check("dry_run 的抓取说明带相机路与颜色阈值口径",
          "global" in _vp["dry_grab"] and "取色阈值" in _vp["dry_grab"]
          and _vp["dry_cam"] == "global", _vp["dry_grab"])

    # ---------------- 3d. 视觉检测路由（只读相机、绝不驱动关节） ----------------
    # P2 的硬约束：检测端点只允许「读一帧 + 算像素」，任何运动方法都不能被它碰到。
    from arm_control.camera import CV2_AVAILABLE as _CAM_CV2

    import arm_web.app as _app_mod
    from arm_web.app import api_vision_detect

    if not _CAM_CV2:
        check("视觉检测路由（无 opencv，跳过）", True)
    else:
        import numpy as np

        class _FakeVisionCam:
            """桩相机：合成帧（大红块 + 小蓝块），不带任何真实 IO"""

            def __init__(self):
                self.index = 77
                self.is_open = True
                self.actual = {"width": 640, "height": 480}   # 供 _cam_info 读取
                self.frame = np.full((480, 640, 3), 40, np.uint8)
                self.frame[200:320, 300:420] = (0, 0, 255)     # 红（BGR）
                self.frame[100:160, 100:160] = (255, 0, 0)     # 蓝
                self.reads = 0

            def read(self, warmup=0):
                self.reads += 1
                return True, self.frame.copy()

        async def _vision_probe():
            mgr = _app_mod.manager        # 路由用的是模块级 manager，必须是同一个
            keep = mgr.cameras["global"]
            fake = _FakeVisionCam()
            out = {}
            try:
                await mgr.connect("sim", None, 921600, camera_index=99)
                await mgr.enable(30.0, 1.0, DEFAULT_WINDOW)
                before = {j["id"]: j["target"] for j in mgr.snapshot()["joints"]}
                mgr.cameras["global"] = fake

                out["red"] = await api_vision_detect(cam="global", preset="red")
                out["blue"] = await api_vision_detect(cam="global", preset="blue")
                out["green"] = await api_vision_detect(cam="global", preset="green")
                out["custom"] = await api_vision_detect(
                    cam="global", preset="", h_min=100, h_max=130)
                # 非法 cam 与「相机未打开」走 503 分支（返回 JSONResponse）
                out["bad"] = json.loads(
                    (await api_vision_detect(cam="nope", preset="red")).body)
                closed = await api_vision_detect(cam="wrist", preset="red")
                out["closed_status"] = closed.status_code
                out["closed_msg"] = json.loads(closed.body)["msg"]

                after = {j["id"]: j["target"] for j in mgr.snapshot()["joints"]}
                out["no_motion"] = (before == after)
                out["reads"] = fake.reads
            finally:
                mgr.cameras["global"] = keep
                await mgr.disconnect()
            return out

        _xp = asyncio.run(_vision_probe())
        _red, _blue = _xp["red"], _xp["blue"]
        check("检测端点返回 {found,cx,cy,bbox,ms}",
              all(k in _red for k in ("found", "cx", "cy", "bbox", "ms"))
              and _red["ok"] and _red["found"] and _red["cam"] == "global",
              _red)
        check("红色阈值定位到大红块（质心 ±2px）",
              abs(_red["cx"] - 360) <= 2 and abs(_red["cy"] - 260) <= 2
              and abs(_red["area"] - 14400) <= 1440,
              (_red["cx"], _red["cy"], _red["area"]))
        check("换预设只认对应颜色（蓝块没被 red 认到、被 blue 认到）",
              _blue["found"] and abs(_blue["cx"] - 130) <= 2
              and abs(_red["bbox"][0] - 300) <= 2, _blue)
        check("无该颜色目标时 found=False（不是错误）",
              _xp["green"]["ok"] and not _xp["green"]["found"])
        check("显式 HSV 阈值生效（preset 传空）",
              _xp["custom"]["found"] and _xp["custom"]["preset"] == "")
        check("非法 cam 回落 wrist", _xp["bad"]["cam"] == "wrist", _xp["bad"])
        check("相机未打开时明确报错（503 + 具体原因）",
              _xp["closed_status"] == 503 and "相机" in _xp["closed_msg"],
              (_xp["closed_status"], _xp["closed_msg"]))
        check("检测全程不改任何关节目标（只读）", _xp["no_motion"])
        check("每帧只读一次相机", _xp["reads"] == 4, _xp["reads"])

    # ---------------- 3e. 视觉伺服（P3：探针 → 对准 → 下降 → 合爪） ----------------
    # 三段：(a)「瞬时跟随」桩臂 + 线性像素模型跑 20 组随机初值（快，验闭环数学）；
    #       (b) 各中止分支（离线像素源，绝不碰硬件）；
    #       (c) 真仿真臂 + 真管理器端到端（互斥 / 语音桥 / 跑一半急停）。
    from arm_control.vision import build_range
    from arm_web.app import GRAB_DESCEND_M, api_vision_grab
    from arm_web.grasp import GraspRunner, PixelSource, SyntheticScene

    if not _CAM_CV2:
        check("视觉伺服闭环（无 opencv，跳过）", True)
    else:
        import random

        import numpy as np

        _SV_IDS = (1, 2, 3, 4, 5)

        class _StubArm:
            """
            「瞬时跟随」桩臂：目标一下发，反馈立刻到位（无动力学、无 settle 等待）。

            为什么不用 `SimArm`：仿真臂的反馈受 max_vel 限制，每动一下都要真等
            0.25s 才看得到位移 —— 20 组收敛测试会变成几十秒。桩臂把运动学换成
            瞬时映射，只保留软限位钳制，测的是**闭环与中止逻辑**本身。
            """

            def __init__(self, center, window):
                self.limiter = SafetyLimiter(build_limits(center, window))
                self.is_enabled = True
                self._q = {int(m): float(v) for m, v in center.items()}
                self._tg = dict(self._q)

            def get_feedback(self, mid=None):
                if mid is None:
                    return {m: {"position_rad": v} for m, v in self._q.items()}
                v = self._q.get(int(mid))
                return None if v is None else {"position_rad": v}

            def get_target(self, mid):
                return self._tg.get(int(mid))

            def set_target(self, mid, pos, kp=None, kd=None):
                lim = self.limiter.limit_of(int(mid))
                v = min(max(float(pos), float(lim.pos_min)), float(lim.pos_max))
                self._tg[int(mid)] = v
                self._q[int(mid)] = v

        def _new_arm(window=0.6):
            return _StubArm({m: 0.0 for m in _SV_IDS}, window)

        async def _runner_for(arm, src, **kw):
            async def set_joint(mid, pos):
                arm.set_target(mid, pos)
            return GraspRunner(arm=arm, pixel_source=src, set_joint=set_joint,
                               settle=0.0, **kw)

        class _ViewArm:
            """只给像素源看的「缩比视图」：把反馈值缩小 k 倍（等效于像素增益 ÷1/k）"""

            def __init__(self, arm, k):
                self.arm = arm
                self.k = float(k)

            def get_feedback(self):
                return {m: {"position_rad": v["position_rad"] * self.k}
                        for m, v in self.arm.get_feedback().items()}

        class _DeadSource(PixelSource):
            kind = "dead"

            def read(self):
                return False, None

        class _BlankSource(PixelSource):
            kind = "blank"

            def read(self):
                return True, np.zeros((480, 640, 3), np.uint8)

        class _VanishSource(PixelSource):
            """前 `alive` 帧有目标，之后全黑（模拟「目标移出视野 / 突然消失」）"""

            kind = "vanish"

            def __init__(self, inner, alive):
                self.inner = inner
                self.alive = int(alive)
                self.n = 0

            def read(self):
                self.n += 1
                if self.n <= self.alive:
                    return self.inner.read()
                return True, np.zeros((480, 640, 3), np.uint8)

        class _FreezeSource(PixelSource):
            """
            前 `alive` 帧目标随关节响应，之后「冻住」（返回同一帧）。

            探针约用 11 帧（首帧 1 + 5 关节 × 2），放在响应期内完成 → J 正常测到；
            迭代期目标不再移动 → 误差恒定不下降 → 触发 `no_improve` 分支。
            这是真机摩擦/噪声导致「对准到极限后不再进步」的确定性替身。
            """

            kind = "freeze"

            def __init__(self, inner, alive=11):
                self.inner = inner
                self.alive = int(alive)
                self.n = 0
                self._frozen = None

            def read(self):
                self.n += 1
                if self.n <= self.alive:
                    return self.inner.read()
                if self._frozen is None:      # 第一帧非响应帧：缓存「当前」画面
                    ok, frame = self.inner.read()
                    if not ok or frame is None:
                        return False, None
                    self._frozen = frame.copy()
                return True, self._frozen.copy()

        async def _closure_probe():
            """(a) 20 组随机初始误差：全部必须收敛（固定种子，失败可复现）"""
            rnd = random.Random(20260923)
            fails, errs, rounds_used, travels, closed = [], [], [], [], 0
            for i in range(20):
                arm = _new_arm()
                for m in (1, 2):        # 随机绝对初值（kinematics 上无影响，但确认任意位形都能解）
                    arm.set_target(m, rnd.uniform(-0.04, 0.04))
                src = SyntheticScene(arm, model="linear",
                                     obj_offset=(rnd.uniform(-45.0, 45.0),
                                                 rnd.uniform(-45.0, 45.0)))
                # `run()` 默认 close=True：不注入回调时对准成功也会返回 ok=False
                #（「已对准但未提供合爪回调」），因此这里必须真的提供一个。
                fired = {"n": 0}

                async def _close_grip(_f=fired):
                    _f["n"] += 1

                res = await (await _runner_for(
                    arm, src, close_gripper=_close_grip)).run(build_range("red"))
                if res["ok"]:
                    closed += 1 if fired["n"] > 0 else 0
                if not res["ok"]:
                    fails.append((i, res["reason"]))
                else:
                    errs.append(res["err_px"])
                    rounds_used.append(res["rounds"])
                    travels.append(max(res["travel"].values()))
            return fails, errs, rounds_used, travels, closed

        async def _abort_probe():
            """(b) 每条中止分支都必须「给出具体原因」，且不能假装成功"""
            out = {}
            rng = build_range("red")

            arm = _new_arm()
            arm.is_enabled = False
            res = await (await _runner_for(arm, SyntheticScene(arm, model="linear"))).run(rng)
            out["disabled"] = res

            res = await (await _runner_for(_new_arm(), _DeadSource())).run(rng)
            out["no_frame"] = res

            res = await (await _runner_for(_new_arm(), _BlankSource())).run(rng)
            out["not_found"] = res

            arm = _new_arm()
            inner = SyntheticScene(arm, model="linear")
            res = await (await _runner_for(arm, _VanishSource(inner, 11))).run(rng)
            out["lost"] = res

            arm = _new_arm()
            res = await (await _runner_for(
                arm, SyntheticScene(_ViewArm(arm, 1 / 2000.0), model="linear"))).run(rng)
            out["tiny_jac"] = res

            arm = _new_arm(window=0.03)
            res = await (await _runner_for(arm, SyntheticScene(arm, model="linear"))).run(rng)
            out["soft_limit"] = res

            arm = _new_arm()
            res = await (await _runner_for(
                arm, SyntheticScene(arm, model="linear"), abort=lambda: True)).run(rng)
            out["abort"] = res

            # 跑一半才中止（模拟「对准到一半按急停」）
            hits = {"n": 0}

            def _late_abort():
                hits["n"] += 1
                return hits["n"] > 6

            arm = _new_arm()
            res = await (await _runner_for(
                arm, SyntheticScene(arm, model="linear"), abort=_late_abort)).run(rng)
            out["abort_mid"] = res
            return out

        async def _no_improve_probe():
            """误差不再下降：J 测得到，但目标不动 → 必须中止，绝不能空转到超时"""
            arm = _new_arm()
            src = _FreezeSource(SyntheticScene(arm, model="linear"))
            return await (await _runner_for(arm, src)).run(build_range("red"))

        async def _timeout_probe():
            """
            总超时：用一个**阻塞**像素源把每帧取帧拖到 0.3s。

            必须包一层**真场景**（不能返回空帧）：空帧会在「首帧未检出目标」处
            提前返回，根本走不到超时判断。包真场景后：首帧 0.3s + 探针每关节
            2 帧，`timeout=0.5` 会在探针阶段被跨过 → 报「探针阶段已超过总超时」。
            """
            arm = _new_arm()

            class _SlowSource(PixelSource):
                kind = "slow"

                def __init__(self, inner):
                    self.inner = inner

                def read(self):
                    time.sleep(0.3)
                    return self.inner.read()

            return await (await _runner_for(
                arm, _SlowSource(SyntheticScene(arm, model="linear")))).run(
                build_range("red"), timeout=0.5)

        _cf_fails, _cf_errs, _cf_rounds, _cf_travel, _cf_closed = \
            asyncio.run(_closure_probe())
        check("20 组随机初始误差全部收敛（闭环数学）", not _cf_fails, _cf_fails[:3])
        check("收敛残余均 < 判据（8px）且轮数有界",
              bool(_cf_errs) and max(_cf_errs) < 8.0 and max(_cf_rounds) <= 25,
              (max(_cf_errs) if _cf_errs else None, max(_cf_rounds) if _cf_rounds else None))
        check("单关节累计行程不超上限（0.3 rad）",
              bool(_cf_travel) and max(_cf_travel) < 0.3, _cf_travel[:3])
        check("收敛后确实触发了合爪回调（20 组全触发）", _cf_closed == 20,
              _cf_closed)

        _ab = asyncio.run(_abort_probe())
        check("未使能时一步都不动（未开始：已失能）",
              "失能" in _ab["disabled"]["reason"] and _ab["disabled"]["rounds"] == 0,
              _ab["disabled"]["reason"])
        check("取帧失败与「没找到目标」必须区分",
              "取帧失败" in _ab["no_frame"]["reason"]
              and "未检出" in _ab["not_found"]["reason"],
              (_ab["no_frame"]["reason"], _ab["not_found"]["reason"]))
        check("目标连续丢失即中止（不得当成已对准）",
              "丢失" in _ab["lost"]["reason"] and not _ab["lost"]["converged"],
              _ab["lost"]["reason"])
        _ni = asyncio.run(_no_improve_probe())
        check("误差连续不下降即中止", "不下降" in _ni["reason"] and not _ni["ok"],
              _ni["reason"])
        check("探针测不到位移时明确拒绝伺服（|J| 下限）",
              "像素位移" in _ab["tiny_jac"]["reason"], _ab["tiny_jac"]["reason"])
        check("下一步会越过软限位即中止", "软限位" in _ab["soft_limit"]["reason"],
              _ab["soft_limit"]["reason"])
        _to = asyncio.run(_timeout_probe())
        check("总超时生效", "超时" in _to["reason"] and not _to["ok"],
              (_to["reason"], _to["ms"]))
        check("急停/中止请求立即生效（含跑到一半）",
              "中止" in _ab["abort"]["reason"] and "中止" in _ab["abort_mid"]["reason"],
              (_ab["abort"]["reason"], _ab["abort_mid"]["reason"]))
        check("所有中止分支都 ok=False 且未合爪",
              all(not r["ok"] and not r["closed"] for r in
                  list(_ab.values()) + [_ni, _to]))

        _sc = SyntheticScene(_new_arm(), model="auto")
        check("model=auto 构造不抛异常且有说明与生效模型",
              _sc.mode in ("fk", "linear") and bool(_sc.note), (_sc.mode, _sc.note))

        # ---- (c) 端到端：真仿真臂 + 真管理器（含互斥与急停） ----
        try:
            from arm_control.teleop_cartesian import CartesianSolver, blas_path_ok
            _fk_ok = bool(blas_path_ok()) and CartesianSolver().available
        except Exception:  # noqa: BLE001
            _fk_ok = False

        async def _p3_probe():
            m = _app_mod.manager      # 路由与语音桥用的都是模块级 manager
            out = {}
            await m.connect("sim", None, 921600, camera_index=99)
            before = {j["id"]: j["target"] for j in m.snapshot()["joints"]}
            out["before"] = before
            out["disabled"] = await api_vision_grab({"cam": "wrist", "preset": "red"})
            out["disabled_unchanged"] = (
                before == {j["id"]: j["target"] for j in m.snapshot()["joints"]})
            await m.enable(30.0, 1.0, DEFAULT_WINDOW)
            ctl = WebVoiceController(m, asyncio.get_running_loop())
            out["replies"] = {}

            async def _wait_busy():
                for _ in range(80):       # 最多 4s：等它建好场景、真正进入伺服
                    if m._grab_busy:
                        return True
                    await asyncio.sleep(0.05)
                return False

            t1 = asyncio.create_task(asyncio.to_thread(ctl.grab, "杯子"))
            out["entered"] = await _wait_busy()
            out["busy"] = await api_vision_grab({"cam": "wrist", "preset": "red"})
            out["voice"] = await t1
            out["after"] = {j["id"]: j["target"] for j in m.snapshot()["joints"]}
            out["grip"] = m.arm.get_target(GRIPPER_ID)
            out["busy_flag_cleared"] = not m._grab_busy

            t2 = asyncio.create_task(asyncio.to_thread(ctl.grab, "杯子"))
            await _wait_busy()
            await asyncio.sleep(0.3)
            await m.estop()               # 跑到一半按急停
            out["estop"] = await t2
            await m.disconnect()
            return out

        _p3 = asyncio.run(_p3_probe())
        check("未使能时抓取接口拒绝且不改任何关节目标",
              _p3["disabled"]["ok"] is False and _p3["disabled_unchanged"]
              and "使能" in _p3["disabled"]["reason"], _p3["disabled"]["reason"])
        check("并发第二次抓取被互斥拒绝",
              _p3["busy"]["ok"] is False and "进行" in _p3["busy"]["reason"],
              _p3["busy"]["reason"])
        check("真仿真臂端到端：对准完成（语音「抓杯子」路径）",
              "已对准" in _p3["voice"], _p3["voice"])
        if _fk_ok:
            check("真仿真臂端到端：下降 + 合爪 + 复位互斥标志",
                  "已对准并抓取" in _p3["voice"] and _p3["grip"] is not None
                  and _p3["grip"] > 0 and _p3["busy_flag_cleared"]
                  and _p3["after"] != _p3["before"],
                  (_p3["voice"], _p3["grip"], _p3["busy_flag_cleared"]))
        else:
            check("真仿真臂端到端：无逆解时提前止于下降前（不硬撑）",
                  "下降" in _p3["voice"] and _p3["busy_flag_cleared"]
                  and _p3["after"] != _p3["before"], _p3["voice"])
        check("跑到一半急停：伺服立即中止", "中止" in _p3["estop"] or "失能" in _p3["estop"],
              _p3["estop"])

    # ---------------- 3f. 手柄 ○ 回零位 / □ 关节 ↔ 笛卡尔（逆运动学） ----------------
    # 手柄标准映射：○(button 1) → home；□(button 2) → 切换「关节（正运动学）/
    # 笛卡尔（逆运动学）」。**默认必须是关节模式**；笛卡尔模式须同时满足
    # 「已连接 + 已使能 + 非柔顺 + sign/m0 可解 + BLAS(PATH) 可用」五道门禁。
    def _align_gap(mgr):
        """「限幅器增量基准 vs 实测位置」的最大偏差（无扰动切换时应 ≈ 0）"""
        worst = 0.0
        for _mid in mgr.arm.limiter.ids:
            _p = (mgr.arm.get_feedback(_mid) or {}).get("position_rad")
            _lc = mgr.arm.limiter.last_command(_mid)
            if _p is not None and _lc is not None:
                worst = max(worst, abs(float(_lc) - float(_p)))
        return worst

    async def _cart_probe():
        m = ArmWebManager()
        out = {}
        await m.connect("sim", None, 921600, camera_index=99)
        await m.enable(30.0, 1.0, DEFAULT_WINDOW)
        await asyncio.sleep(0.3)
        out["default_joint"] = (m.snapshot()["cart_mode"] is False)

        # ① 拿不到 sign/m0 映射 → 拒绝进笛卡尔，且保持关节模式
        keep_mp = m._mapping
        m._mapping = None
        await m.handle_message({"type": "set_cart_mode", "on": True})
        out["no_map_rejected"] = (m._cart_mode is False
                                  and m.snapshot()["cart_mode"] is False)
        m._mapping = keep_mp
        # 预热逆解器：避免切换瞬间在事件循环里加载 URDF 把对齐窗口拖长
        out["solver"] = (m._cart_get_solver() is not None)

        # ③ 切换前人为把「目标 + 增量基准」挪偏 0.3 rad，验证切换会对齐实测位置
        _fb = m.arm.get_feedback()
        for _mid in (1, 3):
            _p = (_fb.get(_mid) or {}).get("position_rad")
            if _p is not None:
                m.arm.set_target(_mid, _p + 0.3)
                m.arm.limiter.commit(_mid, _p + 0.3)
        await m.handle_message({"type": "set_cart_mode", "on": True})
        out["cart_on"] = m.snapshot()["cart_mode"]
        out["align_on"] = _align_gap(m)

        # ② 笛卡尔单帧：前推左摇杆 = 沿径向远离基座
        _axes = {"lx": 0.0, "ly": 1.0, "rx": 0.0, "ry": 0.0, "hx": 0.0, "hy": 0.0}
        out["tick"] = m._cart_tick(_axes, 0.05, 1.0)
        await m.handle_message({"type": "cart_jog", "axes": _axes, "dt": 0.05,
                                "factor": 1.0})       # WS 路由也要能走通
        tgt, finite, in_lim = {}, True, True
        for _mid in ARM_IDS:
            _v = m.arm.get_target(_mid)
            _lim = m.arm.limiter.limit_of(_mid)
            tgt[_mid] = _r(_v, 6)
            if _v is None or not math.isfinite(float(_v)):
                finite = False
            elif float(_v) < _lim.pos_min - 1e-9 or float(_v) > _lim.pos_max + 1e-9:
                in_lim = False
        out["targets"] = tgt
        out["finite"] = finite
        out["in_lim"] = in_lim

        # 切回关节：同样必须对齐（无扰动切换）
        await m.handle_message({"type": "set_cart_mode", "on": False})
        out["cart_off"] = (m.snapshot()["cart_mode"] is False)
        out["align_off"] = _align_gap(m)

        # ④ ○(button 1) → home 消息：目标回到使能时记录的位姿
        await m.handle_message({"type": "jog", "id": 1, "delta": 0.3})
        out["jogged"] = (_r(m.arm.get_target(1)) != _r(m._home.get(1)))
        await m.handle_message({"type": "home"})
        _h = m._home.get(1)
        out["home_ok"] = (_h is not None
                          and abs(float(m.arm.get_target(1)) - float(_h)) < 1e-9)
        out["home_val"] = _r(m.arm.get_target(1))

        # 未使能时必须拒绝进笛卡尔（门禁的另一条）
        m.arm.disable()
        await m.handle_message({"type": "set_cart_mode", "on": True})
        out["disabled_rejected"] = (m.snapshot()["cart_mode"] is False)
        await m.disconnect()
        return out

    _cp2 = asyncio.run(_cart_probe())
    check("默认是关节（正运动学）模式（绝不自作主张切换）", _cp2["default_joint"])
    check("① 无 sign/m0 映射时拒绝进入笛卡尔模式（保持关节模式）",
          _cp2["no_map_rejected"])
    check("门禁：未使能时拒绝进入笛卡尔模式", _cp2["disabled_rejected"])
    if _cp2["solver"]:
        _ti = _cp2["tick"]
        check("② 笛卡尔单帧逆解正常返回（ok 或奇异冻结，不抛异常）",
              bool(_ti.get("ok")) or bool(_ti.get("frozen")), _ti)
        check("② 笛卡尔单帧下发的各关节目标均为有限数", _cp2["finite"])
        check("② 笛卡尔单帧目标均在各关节限位内", _cp2["in_lim"], _cp2["targets"])
        check("③ 进入笛卡尔后增量基准已对齐实测位置（无扰动切换）",
              _cp2["align_on"] < 1e-3, _cp2["align_on"])
        check("切回关节后增量基准同样已对齐实测位置",
              _cp2["align_off"] < 1e-3, _cp2["align_off"])
        check("笛卡尔模式确实被打开、也能切回", _cp2["cart_on"] and _cp2["cart_off"])
    else:
        check("② 笛卡尔单帧（逆解器不可用，跳过）", True)
        check("③ 模式切换对齐（逆解器不可用，跳过）", True)
    check("④ ○(button 1) 的 home 消息把目标设回使能时的位姿",
          _cp2["jogged"] and _cp2["home_ok"], _cp2["home_val"])

    # ---------------- 4. 无相机占位帧 ----------------
    jpg = placeholder_jpeg("test")
    check("无相机占位帧可生成（cv2 可用时）", jpg == b"" or jpg[:2] == b"\xff\xd8",
          jpg[:4])

    # ---------------- 5. SafetyLimiter 直连校验 ----------------
    limiter = SafetyLimiter(build_limits({1: 0.0}, 0.2))
    cmd = limiter.clamp_command(1, 10.0, 0.0, 0.0, 30.0, 1.0, dt=0.01)
    check("SafetyLimiter 独立钳制到 pos_max", abs(cmd["pos"] - 0.2) < 1e-9, cmd["pos"])

    print("\n  结果：{} 失败".format(len(failures)))
    if failures:
        for f in failures:
            print("    - " + f)
    return 0 if not failures else 1


def _lan_urls(port: int) -> list:
    """
    列出本机局域网地址，供**手机等其它设备**访问。

    ⚠️ 只监听 127.0.0.1 时手机连不上（会表现为「网页打不开」），
       必须用 `--host 0.0.0.0`（默认值）才能被局域网访问。
    """
    import socket
    urls = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith("127.") or ip.startswith("169.254."):
                continue
            url = "http://{}:{}".format(ip, port)
            if url not in urls:
                urls.append(url)
    except OSError:
        pass
    return urls


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="六轴机械臂网页控制台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_web.run                 # 启动 http://localhost:8010
  python -m arm_web.run --selftest      # 离线自检
  python -m arm_web.run --port 8011     # 换端口
""",
    )
    p.add_argument("--selftest", action="store_true", help="离线自检（不启服务）")
    p.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    p.add_argument("--port", type=int, default=8010, help="监听端口（默认 8010）")
    args = p.parse_args(argv)

    if args.selftest:
        return selftest()

    try:
        import uvicorn
    except ImportError:
        print("未安装 uvicorn，请执行: pip install 'uvicorn[standard]' fastapi")
        return 2

    print("=" * 68)
    print("  六轴机械臂网页控制台")
    print("  本机打开:    http://localhost:{}".format(args.port))
    if args.host == "0.0.0.0":
        lan = _lan_urls(args.port)
        if lan:
            print("  手机/平板打开（需同一局域网）:")
            for u in lan:
                print("              {}".format(u))
        else:
            print("  手机打开:    未检测到局域网地址，请用 ipconfig 查看 IPv4")
    else:
        print("  ⚠️ 当前只监听 {}，手机等其它设备无法访问".format(args.host))
        print("     如需手机控制请改用: python -m arm_web.run --host 0.0.0.0")
    print("  安全提示: 先在「仿真」模式验证交互；接真机前确认机械臂已支撑好、")
    print("            周围无人、零位已标定。急停按钮永远可见。")
    print("=" * 68)
    uvicorn.run("arm_web.app:app", host=args.host, port=args.port,
                reload=False, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
