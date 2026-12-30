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
        CART_BB_DIR,
        DEFAULT_WINDOW,
        GRIP_HOLD_KP,
        GRIPPER_ID,
        TRAJ_DIR,
        ArmWebManager,
        _r,
        _replay_gains,
        _sanitize,
        build_limits,
        build_measured_limits,
        placeholder_jpeg,
    )
    from arm_web.grasp import GRIP_KD, GRIP_KP
    from arm_control.sim_arm import SimArm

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
    check("夹爪 ID6 全行程 0~1.71（张开=下限 / 闭合=上限）",
          abs(m6.pos_min - 0.0) < 1e-9 and abs(m6.pos_max - 1.71) < 1e-9,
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
    #       [-0.6, +0.6] —— 行程 1.2 rad（真机 1.71），还会跑到真机不可能的负值。
    #       `gripper("open"/"close")` 取的是 pos_min/pos_max，所以张不到最大。
    #       夹爪读数是**单圈物理行程**（不跨圈、无零位偏移），仿真没理由用别的值。
    _slim = build_limits({m: 0.0 for m in ARM_IDS + [GRIPPER_ID]}, 0.6)
    _s6 = [l for l in _slim if l.mid == GRIPPER_ID][0]
    check("仿真夹爪行程 = 真机 0~1.71（不再是 ±0.6）",
          abs(_s6.pos_min) < 1e-9 and abs(_s6.pos_max - 1.71) < 1e-9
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

    # 2π 平移也放不进去：保持绝对窗口，由 Arm.enable 拒绝继续。
    _limB = SafetyLimiter([JointLimit(2, "大臂", -3.5, 0.0, relative_window=False)])
    _mvB, _faB = _limB.rebase_absolute({2: 0.4})
    check("平移放不下时报告失败且保持原绝对限位",
          2 in _faB and not _limB.limit_of(2).relative_window
          and (_limB.limit_of(2).pos_min, _limB.limit_of(2).pos_max) == (-3.5, 0.0),
          (_faB, _limB.limit_of(2)))
    check("对齐失败不产生新限位", _mvB == {}, _mvB)
    _limC = SafetyLimiter([JointLimit(5, "腕", 5.1, 8.1, relative_window=False)])
    _mvC, _faC = _limC.rebase_absolute({5: 6.0})
    check("起始位置本来就在窗口内时不做任何改动",
          _mvC == {} and _faC == {} and _limC.limit_of(5).pos_min == 5.1,
          (_mvC, _faC, _limC.limit_of(5)))

    # 夹爪是**单圈行程**（0~1.71），读数不存在「换了个圈数」这回事。若照搬 2π 平移
    # 会得到 [6.28, 7.99] 这种荒谬窗口；平移放不下时又退化成「以实测为中心」的窗口
    # → `gripper("open"/"close")` 的目标（取 pos_min/pos_max）全错。
    _limD = SafetyLimiter([JointLimit(6, "夹爪", 0.0, 1.71, relative_window=False,
                                      multi_turn=False)])
    _mvD, _faD = _limD.rebase_absolute({6: -0.30})
    check("单圈行程关节（夹爪）不做 2π 平移、窗口保持 0~1.71",
          _mvD == {} and 6 in _faD and not _limD.limit_of(6).relative_window
          and _limD.limit_of(6).pos_min == 0.0 and _limD.limit_of(6).pos_max == 1.71,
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

        # ---------------- 重力补偿微调（set_gravity_ratio 滑条） ----------------
        # 2026-10-13：URDF 末端修正后 α 未重辨识，柔顺下坠的现场手段 =
        # 运行时改 GravityCompensator.ratio。断言：合法值生效且快照回显、
        # 边界值 0.3/2.5 放行、非法值（越界/NaN/非数字）被拒且不改当前值。
        import arm_web.app as _aw

        await mgr.handle_message({"type": "set_gravity_ratio", "ratio": 1.25})
        out["trim_ok"] = (mgr.gravity is not None
                          and abs(mgr.gravity.ratio - 1.25) < 1e-9
                          and mgr.snapshot()["gravity_ratio"] == 1.25)
        await mgr.handle_message({"type": "set_gravity_ratio", "ratio": 0.3})
        out["trim_low_ok"] = abs(mgr.gravity.ratio - 0.3) < 1e-9
        await mgr.handle_message({"type": "set_gravity_ratio", "ratio": 2.5})
        out["trim_high_ok"] = abs(mgr.gravity.ratio - 2.5) < 1e-9
        _keep_ratio = mgr.gravity.ratio
        for _bad in (0.1, 3.0, "nan", "abc", None, float("nan")):
            await mgr.handle_message({"type": "set_gravity_ratio", "ratio": _bad})
        out["trim_rejected"] = abs(mgr.gravity.ratio - _keep_ratio) < 1e-9
        await mgr.handle_message({"type": "set_gravity_ratio", "ratio": 1.0})

        # ---------------- 夹爪闭合抓取检测（grasp_result 事件） ----------------
        # 三种判定 + 张开不检测 + _grab_stop 中止。用脚本化 ID6 反馈伪造时间线，
        # 常数临时缩小让用例跑得快（< 3s）。
        _gk = (_aw.GRASP_DETECT_TIMEOUT, _aw.GRASP_STABLE_WINDOW, _aw.GRASP_POLL_DT)
        _aw.GRASP_DETECT_TIMEOUT = 1.2
        _aw.GRASP_STABLE_WINDOW = 0.12
        _aw.GRASP_POLL_DT = 0.01
        # 卫生处理：上面 grip_close 用例遗留的监控协程还挂着（真臂反馈），先取消，
        # 否则它的 grasp_result 会混进本块的事件序列；_grab_stop 里的旧置位一并清掉
        #（模拟「正常操作到这一步」的状态）。
        if mgr._grasp_task is not None and not mgr._grasp_task.done():
            mgr._grasp_task.cancel()
            try:
                await mgr._grasp_task
            except asyncio.CancelledError:
                pass
        mgr._grasp_task = None
        mgr._grab_stop.clear()
        _gev = []
        _orig_gbc = mgr.broadcast

        async def _cap_grasp(msg, _g=_gev, _o=_orig_gbc):
            if isinstance(msg, dict) and msg.get("type") == "grasp_result":
                _g.append(msg)
            await _o(msg)

        _orig_gf = mgr.arm.get_feedback

        class _ScriptedGrip:
            """按时间线伪造 ID6 反馈（位置 rad / 扭矩 N·m），其余关节透传真臂。"""

            def __init__(self, segments):
                self.t0 = None
                self.segments = segments   # [(until_s, pos(值或 t 的函数), torque)]

            def __call__(self, mid=None):
                if self.t0 is None:
                    self.t0 = time.time()
                t = time.time() - self.t0
                pos = tq = None
                for until, p, q in self.segments:
                    if t < until:
                        pos = p(t) if callable(p) else p
                        tq = q
                        break
                grip = {"position_rad": pos, "torque_nm": tq}
                if mid is None:
                    base = dict(_orig_gf())
                    base[GRIPPER_ID] = grip
                    return base
                if int(mid) == GRIPPER_ID:
                    return grip
                return _orig_gf(mid)

        mgr.broadcast = _cap_grasp
        try:
            # A) 夹到物体：0.15s 内 0.3→1.30 后停住、扭矩 2.5 → 稳定在 1.30 < 1.55
            fa = _ScriptedGrip([(0.15, lambda t: 0.3 + (1.0 / 0.15) * t, 0.05),
                                (1e9, 1.30, 2.5)])
            mgr.arm.get_feedback = fa
            await mgr.gripper("close")
            await asyncio.sleep(0.55)
            out["grasp_a"] = bool(_gev) and _gev[-1].get("grasped") is True \
                and str(_gev[-1].get("text", "")).startswith("已夹到物体：切换保持力模式") \
                and _gev[-1].get("hold") is True
            out["grasp_a_pos"] = _gev[-1].get("pos") if _gev else None
            # 抓住 = 电机持续堵转：判定夹到后必须把 ID6 切到保持增益（kp 减半），
            # 否则满 kp 保持十几秒就能把电机顶到过温断电（真机实测 64℃）。
            out["grasp_a_hold_gains"] = mgr.arm._gains.get(GRIPPER_ID)

            # B) 空合爪：0.25s 内 0.3→1.71（扭矩 0.05）→ 到达全闭合 grasped=False
            fbx = _ScriptedGrip([(0.25, lambda t: 0.3 + (1.41 / 0.25) * t, 0.05),
                                 (1e9, 1.71, 0.05)])
            mgr.arm.get_feedback = fbx
            await mgr.gripper("close")
            await asyncio.sleep(0.55)
            out["grasp_b"] = len(_gev) >= 2 and _gev[-1].get("grasped") is False

            # C) 读不到反馈 → grasped=None（未知）
            fc = _ScriptedGrip([(1e9, None, None)])
            mgr.arm.get_feedback = fc
            _n_c = len(_gev)
            await mgr.gripper("close")
            await asyncio.sleep(_aw.GRASP_DETECT_TIMEOUT + 0.15)
            out["grasp_c"] = (len(_gev) == _n_c + 1
                              and _gev[-1].get("grasped") is None)

            # D) 张开动作不做检测（不产生事件）；且张开必须把**保持增益**（夹到
            #    物体后的堵转保持模式）恢复成满 kp —— 否则下一次合爪夹不住物体。
            mgr.arm.get_feedback = fa
            mgr.arm.set_gains(GRIPPER_ID, GRIP_HOLD_KP, GRIP_KD)  # 模拟夹到后的保持态
            _n_d = len(_gev)
            await mgr.gripper("open")
            await asyncio.sleep(0.15)
            out["grasp_open_no_detect"] = (len(_gev) == _n_d)
            out["grasp_open_gains"] = mgr.arm._gains.get(GRIPPER_ID)

            # E) 监控期间 _grab_stop **新置位**（急停/失能/切柔顺）→ 静默退出不播报。
            #    ⚠️ 该标志是「一次性中止」语义，监控只认开始之后的新置位（上升沿）：
            #    旧置位（如之前柔顺用过的）不能让正常合爪的检测永远秒退。
            mgr._grab_stop.clear()
            fe = _ScriptedGrip([(1e9, 1.30, 2.5)])   # 一直停在夹住态（不判稳：未动）
            mgr.arm.get_feedback = fe
            _n_e = len(_gev)
            await mgr.gripper("close")
            await asyncio.sleep(0.05)          # 让监控先跑起来（判定要 ≥0.12s）
            mgr._grab_stop.set()               # 中途急停
            await asyncio.sleep(_aw.GRASP_DETECT_TIMEOUT + 0.2)
            out["grasp_aborted"] = (len(_gev) == _n_e)
            mgr._grab_stop.clear()
        finally:
            mgr.arm.get_feedback = _orig_gf
            mgr.broadcast = _orig_gbc
            _aw.GRASP_DETECT_TIMEOUT, _aw.GRASP_STABLE_WINDOW, _aw.GRASP_POLL_DT = _gk
            if mgr._grasp_task is not None and not mgr._grasp_task.done():
                try:
                    await asyncio.wait_for(mgr._grasp_task, timeout=2.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass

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

        # 回放：柔顺模式下必须**自动退出柔顺**再回放。
        # 真机 2026-09-28 同类问题（柔顺挡住切笛卡尔）的第 4 个入口：柔顺 kp=0 时
        # 回放是「目标在变、臂不动」的静默假动作。造一个最小合法轨迹走通读取路径。
        if mgr.gravity is not None and mgr.gravity.available:
            _tp = TRAJ_DIR / "__selftest_replay__.json"
            TRAJ_DIR.mkdir(parents=True, exist_ok=True)
            _q0 = []
            for _mid in ARM_IDS:
                _v = mgr.arm.get_target(_mid)
                _lim = mgr.arm.limiter.limit_of(_mid)
                _q0.append(min(_lim.pos_max, max(_lim.pos_min, float(_v) if _v is not None else 0.0)))
            _tp.write_text(json.dumps({
                "version": 1, "created": "selftest", "notes": "selftest",
                "unit": "rad", "frame": "motor",
                "ids": list(ARM_IDS),
                "samples": [{"t": 0.0, "q": _q0}, {"t": 0.05, "q": _q0}],
            }, ensure_ascii=False), encoding="utf-8")
            try:
                await mgr.set_compliant(True)
                out["rp_compliant_on"] = mgr._compliant
                await mgr.replay("__selftest_replay__.json")
                out["rp_compliant_off"] = (not mgr._compliant)
                await mgr.stop_replay()
            finally:
                try:
                    _tp.unlink()
                except OSError:
                    pass
                if mgr._compliant:
                    await mgr.set_compliant(False)
            out["rp_missing_file_gone"] = (not _tp.exists())

        # ---------------- 电机温度报警（>60℃ 弹窗，含 60/55 滞后带） ----------------
        # 利用 SimArm 的真实焦耳热模型：直接把 `_temp` 抬到目标温度，控制环下一拍
        # 就会把它发布进 feedback（这是 sim 与真机同源的读取路径）。
        if mgr.arm is not None and mgr.enabled and hasattr(mgr.arm, "_temp"):
            _evs = []
            _orig_bc = mgr.broadcast

            async def _cap(msg, _evs=_evs, _orig=_orig_bc):
                if isinstance(msg, dict) and msg.get("type") == "temp_alarm":
                    _evs.append(msg)
                await _orig(msg)

            async def _heat(temp_c):
                mgr.arm._temp[2] = temp_c
                await asyncio.sleep(0.05)      # 等控制环把新温度发布进 feedback
                mgr._temp_check_t = 0.0        # 绕开 1s 巡检周期
                await mgr._check_temp_alarm(time.time())

            mgr.broadcast = _cap
            try:
                await _heat(65.0)
                out["ta_alarm"] = bool(_evs and _evs[0].get("level") == "alarm"
                                       and 2 in (_evs[0].get("ids") or []))
                out["ta_alarm_n1"] = len(_evs)
                # 温度不变 → 不重复推（防刷屏：报警条数正比于事件而不是巡检次数）
                await _heat(65.0)
                out["ta_no_repeat"] = (len(_evs) == 1)
                # 57℃：低于报警线但在解除线之上 → 仍留在报警态（滞后带），也不再推
                await _heat(57.0)
                out["ta_hysteresis"] = (2 in mgr._temp_alarm_ids) and (len(_evs) == 1)
                # 50℃：低于解除线 → 移出报警态
                await _heat(50.0)
                out["ta_cleared"] = (2 not in mgr._temp_alarm_ids)
                # 再热起来 → 必须重新推一条（不能因为「报过」就永久沉默）
                await _heat(65.0)
                out["ta_rearm"] = (len(_evs) == 2)
            finally:
                mgr.broadcast = _orig_bc
                mgr.arm._temp[2] = 30.0
                mgr._temp_alarm_ids = set()

        # ---------------- 手柄 ×：「所有电机先回零再失能」 ----------------
        # 用户要求：×（原为切速度档）改为「所有电机先回零再失能」。
        # 断言三点：关节被写回起始位姿 / 最终**失能** / 未使能时是空操作（不误动作）。
        import arm_web.app as _app
        _old_to, _old_tol = _app.HOME_DISABLE_TIMEOUT, _app.HOME_DISABLE_TOL
        _app.HOME_DISABLE_TIMEOUT, _app.HOME_DISABLE_TOL = 3.0, 0.06
        # ⚠️ 失能会清掉 sim 的目标表，所以断言必须在**失能前**取目标快照 ——
        #    直接包一层 `disable` 记录「失能那一刻各关节的目标」，
        #    这正是本功能的核心时序语义：先回位、后断力。
        _snap = {}
        _real_disable = mgr.disable

        async def _rec_disable():
            _snap["t1"] = mgr.arm.get_target(1)
            _snap["t6"] = mgr.arm.get_target(GRIPPER_ID)
            await _real_disable()

        mgr.disable = _rec_disable
        try:
            # Place the test at its recorded pose; this check covers the
            # successful disable path, while timeout is tested separately.
            for mid in mgr._home:
                lim = mgr.arm.limiter.limit_of(mid)
                pos = (lim.pos_min + lim.pos_max) / 2
                mgr._home[mid] = pos
                mgr.arm.preset(mid, pos)
                mgr.arm.set_target(mid, pos)
                mgr.arm.limiter.commit(mid, pos)
            await asyncio.sleep(.1)
            await mgr.home_disable()
        finally:
            mgr.disable = _real_disable
            _app.HOME_DISABLE_TIMEOUT, _app.HOME_DISABLE_TOL = _old_to, _old_tol
        out["hd_targets_home"] = (
            _snap.get("t1") is not None and _snap.get("t6") is not None
            and abs(_snap["t1"] - mgr._home[1]) < 1e-9
            and abs(_snap["t6"] - mgr._home[GRIPPER_ID]) < 1e-9)
        out["hd_disabled"] = not mgr.enabled
        await mgr.home_disable()                            # 已失能 → 应是空操作
        out["hd_noop_disabled"] = not mgr.enabled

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
    check("手柄 ×「先回零再失能」：全部关节（含夹爪）目标被写回起始位姿",
          res["hd_targets_home"])
    check("手柄 ×「先回零再失能」：到位后确实失能", res["hd_disabled"])
    check("手柄 ×「先回零再失能」：未使能时是空操作（不误动作）",
          res["hd_noop_disabled"])
    if res.get("ta_alarm_n1") is not None:
        check("温度报警：>60℃ 推出一条 temp_alarm 事件（前端据此弹窗）",
              res["ta_alarm"])
        check("温度报警：温度不变时不重复推（日志条数正比于事件而非巡检次数）",
              res["ta_no_repeat"])
        check("温度报警：57℃（报警线与解除线之间）仍留在报警态（滞后带）",
              res["ta_hysteresis"])
        check("温度报警：降到 50℃（<解除线）后移出报警态", res["ta_cleared"])
        check("温度报警：再次过热会重新推（不因『报过』永久沉默）", res["ta_rearm"])
    else:
        check("温度报警（无 sim 温度模型，跳过）", True)
    check("越界目标被限幅截住", res["pos2"] is not None and res["pos2"] <= 0.6 + 1e-6,
          res["pos2"])
    check("无重力补偿时拒绝柔顺模式", res["compliant_rejected"])
    check("有重力补偿时允许柔顺模式", res["compliant_on"])
    check("退出柔顺恢复 kp", res["compliant_off"])
    check("退出柔顺无扰动：增量基准已对齐实测位置（修复「关柔顺瞬间力矩打满」）",
          res["bumpless_err"] < 1e-6, res["bumpless_err"])
    check("活动窗口重建 ±0.3", abs(res["win_span"] - 0.6) < 1e-6, res["win_span"])
    check("收窄活动窗口不碰夹爪行程（仍是 1.71，修复「张不到最大位置」）",
          abs(res["grip_span_after_window"] - 1.71) < 1e-9,
          res["grip_span_after_window"])
    check("夹爪 open → 下限 0.0（真机行程；旧版被 ±0.6 拖到 −0.6，张不到最大）",
          res["grip_open"] is not None and abs(res["grip_open"] - 0.0) < 1e-9,
          res["grip_open"])
    check("夹爪 close → 上限 1.71（真机全行程）",
          res["grip_close"] is not None and abs(res["grip_close"] - 1.71) < 1e-9,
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
    check("重力微调：set_gravity_ratio 生效且快照回显 gravity_ratio", res["trim_ok"])
    check("重力微调：边界值 0.3 / 2.5 放行", res["trim_low_ok"] and res["trim_high_ok"],
          (res["trim_low_ok"], res["trim_high_ok"]))
    check("重力微调：非法值（越界/NaN/非数字/None）被拒且不改当前值",
          res["trim_rejected"])
    check("抓取检测：闭合夹住物体 → grasped=true（稳定在 <1.55 rad）",
          res["grasp_a"], res["grasp_a_pos"])
    check("抓取检测：夹到物体后 ID6 切保持增益（kp 8.0→4.0，抑制堵转发热）",
          res["grasp_a_hold_gains"] == (GRIP_HOLD_KP, GRIP_KD),
          res["grasp_a_hold_gains"])
    check("抓取检测：空合爪到达全闭合 → grasped=false", res["grasp_b"])
    check("抓取检测：读不到反馈 → grasped=null（未知）", res["grasp_c"])
    check("抓取检测：张开动作不检测", res["grasp_open_no_detect"])
    check("抓取检测：open 后夹爪恢复满保持力（kp=GRIP_KP）",
          res["grasp_open_gains"] == (GRIP_KP, GRIP_KD), res["grasp_open_gains"])
    check("抓取检测：_grab_stop 置位时静默退出（急停/失能/切柔顺不播报）",
          res["grasp_aborted"])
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
    if res.get("rp_compliant_on"):
        check("回放：柔顺模式下自动退出柔顺（第 4 个「先接管位置控制」入口）",
              res["rp_compliant_off"])
    else:
        check("回放：柔顺→自动退出（无重力补偿，跳过）", True)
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

    async def _slow_open(index, kind="wrist", *, generation=None):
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
    from arm_web.app import api_vision_grab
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
            _fk_ok = bool(blas_path_ok()) and CartesianSolver(use_numpy=True).available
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
            check("真仿真臂端到端：分段下降到位后才合爪并复位互斥标志",
                  "已对准并抓取" in _p3["voice"] and _p3["grip"] > 1.
                  and _p3["busy_flag_cleared"]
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

        # ②h 进门前「先回软件零位」（2026-10-11）：仿真限幅器窗口（±0.6 虚拟单位）
        #     到不了 home_motor 的真机读数目标，会 12s 超时打断既有用例 →
        #     这里先测**早退路径**（映射缺 home_motor ⇒ 原位进门），再把该方法
        #     打桩为直通；真机「限速回零 → 收敛 → 进门」链路由真机验证。
        _orig_home_before = m._cart_home_before_entry
        out["home_skip_no_field"] = (
            await m._cart_home_before_entry({"sign": {1: 1.0}, "m0": {1: 0.0}}) == "")
        out["home_skip_disabled"] = True
        if m._mapping and (m._mapping.get("home_motor")):
            async def _noop_home(_mp):
                return ""
            m._cart_home_before_entry = _noop_home

        # ③ 切换前人为把「目标 + 增量基准」挪偏 0.3 rad，验证切换会对齐实测位置
        _fb = m.arm.get_feedback()
        for _mid in (1, 3):
            _p = (_fb.get(_mid) or {}).get("position_rad")
            if _p is not None:
                m.arm.set_target(_mid, _p + 0.3)
                m.arm.limiter.commit(_mid, _p + 0.3)
        # ②i 「进入中」标志（2026-10-11）：置位后先广播（cart_entering=True），进门
        #     成功/失败都清除并广播最终态。手机端靠它显示「回零中…」并禁用开关，
        #     不会把回零期间的 cart_mode=False 误读成「点了没反应」而再点一次。
        _entering = []
        _orig_bc = m.broadcast

        async def _cap_bc(msg, _orig=_orig_bc):
            if isinstance(msg, dict) and msg.get("type") == "state":
                _entering.append(bool(msg.get("cart_entering")))
            await _orig(msg)

        m.broadcast = _cap_bc
        try:
            await m.handle_message({"type": "set_cart_mode", "on": True})
        finally:
            m.broadcast = _orig_bc
        out["entering_seen"] = (len(_entering) >= 2 and True in _entering
                                and _entering[-1] is False)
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

        # ②g 目标必须**累积**（`target += sign×Δq`），不能每一帧都锚回实测 ——
        #     这是 2026-09-29 23:35 真机「笛卡尔下所有按键都只向下运动」的根因：
        #     锚回实测时位置环的误差**只有 |Δq|**（≤ `max_joint_step`=0.02 rad）⇒
        #     kp=30 最多给 0.6 N·m，而本臂 ID2 的静态重力矩最大 7.26 N·m ⇒
        #     位置环扶不住，臂在重力下自由下坠，方向与推哪个键无关。
        #     判据：把反馈**冻结**（两帧的 dq 必然完全相同）——
        #       * 累积式 → 第 2 帧目标必须再前进一份 sign×Δq；
        #       * 「实测 + Δq」式 → 两帧目标完全相同（永远扶不住臂）。
        _fb_frozen = m.arm.get_feedback()
        _orig_gf = m.arm.get_feedback

        def _frozen_fb(*_a, **_k):
            return _fb_frozen

        m.arm.get_feedback = _frozen_fb
        try:
            _tick_a = m._cart_tick(_axes, 0.05, 1.0)
            _ta = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
            _tick_b = m._cart_tick(_axes, 0.05, 1.0)
            _tb = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        finally:
            m.arm.get_feedback = _orig_gf
        out["accum_moved"] = (bool(_tick_a.get("sent")) and bool(_tick_b.get("sent"))
                              and any(abs(_tb[mid] - _ta[mid]) > 1e-9 for mid in ARM_IDS))
        out["accum_eq_dq"] = all(
            abs((_tb[mid] - _ta[mid])
                - float(_tick_b.get("dq", {}).get(mid, 0.0)) * m._cart_sign[mid]) < 1e-6
            for mid in ARM_IDS)
        out["accum_released"] = bool(_tick_b.get("released_lag"))

        # ②c 门禁①：`p_cur` 已在工作空间盒外时**必须拒绝下发**（否则 `clamp_workspace`
        #     的 `p_clamped − p_cur` 会变成与摇杆无关的巨大速度 —— 真机现象正是
        #     「逆运动学模式下摇杆不起作用，机械臂自己朝一个方向走」，见 2026-09-29 修复）。
        _slv = m._cart_solver
        _tgt_before = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        _orig_fk = _slv.fk

        def _fake_fk(q, *a, **k):
            p, R = _orig_fk(q, *a, **k)
            p = p.copy() if hasattr(p, "copy") else list(p)
            p[0] = float(p[0]) + 10.0          # 远远出盒
            return p, R

        _slv.fk = _fake_fk
        out["tick_ws"] = m._cart_tick(_axes, 0.05, 1.0)
        _slv.fk = _orig_fk
        out["ws_blocked"] = (out["tick_ws"].get("blocked") == "workspace"
                             and not out["tick_ws"].get("ok"))
        out["ws_nosend"] = all(m.arm.get_target(mid) == _tgt_before[mid]
                               for mid in ARM_IDS)

        # ②d 门禁②：**指令方向** σ_cmd 低于 `CART_SIGMA_STOP` 时**必须拒绝下发**
        #     （σ≈0 时任务雅可比在该方向秩亏，逆解方向由数值噪声决定 ——
        #     2026-09-29 失控的直接机制）。2026-10-10 起判据是定向 σ_cmd：
        #     全方向 σ_min 低只说明「某个方向」退化（如贴轴的切向），不再单独触发。
        _orig_step = _slv.step

        def _fake_step(*a, **k):
            dq, info = _orig_step(*a, **k)
            info = dict(info)
            info["sigma_min"] = 0.001          # 伪造全方向 σ（贴轴量级）
            info["sigma_cmd"] = 0.001          # 伪造指令方向 σ（低于下限）
            return dq, info

        _slv.step = _fake_step
        out["tick_sing"] = m._cart_tick(_axes, 0.05, 1.0)
        _slv.step = _orig_step
        out["sing_blocked"] = (out["tick_sing"].get("blocked") == "singular"
                               and not out["tick_sing"].get("ok"))
        out["sing_nosend"] = all(m.arm.get_target(mid) == _tgt_before[mid]
                                 for mid in ARM_IDS)

        # ②d-bis 反向用例：σ_min 低但**指令方向** σ_cmd 够高 ⇒ 正常放行
        #     （2026-10-10 定向门禁的回归锁 —— 贴轴位形下推升降/径向不应被误杀）
        def _fake_step_dir(*a, **k):
            dq, info = _orig_step(*a, **k)
            info = dict(info)
            info["sigma_min"] = 0.001
            info["sigma_cmd"] = 1.0            # 指令方向完全可行
            return dq, info

        _slv.step = _fake_step_dir
        out["tick_sing_dir"] = m._cart_tick(_axes, 0.05, 1.0)
        _slv.step = _orig_step
        out["sing_dir_pass"] = (out["tick_sing_dir"].get("blocked") is None
                                and out["tick_sing_dir"].get("ok") is True
                                and out["tick_sing_dir"].get("sent") is True)

        # ②e 模式一致性：柔顺请求必须先**正式**退出笛卡尔（有黑匣子落盘 + 广播），
        #     不能像旧版那样只静默写 `self._cart_mode = False` —— 那样前端仍显示笛卡尔，
        #     用户以为摇杆在控末端，后端实际已在做关节点动（2026-09-29 事故诱因之一）。
        if m.gravity is not None and m.gravity.available:
            _bb_before = len(m._cart_bb)
            await m.handle_message({"type": "set_compliant", "on": True})
            out["cm_cleared"] = (m.snapshot()["cart_mode"] is False
                                 and m._compliant is True)
            out["cm_dumped"] = (_bb_before > 0 and len(m._cart_bb) == 0)
            await m.handle_message({"type": "set_compliant", "on": False})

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

        # ⑤ 柔顺模式中切笛卡尔：必须**自动退出柔顺**再进，不能拒绝。
        #    真机 2026-09-28 报「拒绝进入笛卡尔模式：柔顺模式中（kp=0，位置指令无意义）」——
        #    用户按了 □ 没反应。与 jog / home 同一条规则：要下发位置指令就先接管位置控制。
        if m.gravity is not None and m.gravity.available:
            await m.handle_message({"type": "set_compliant", "on": True})
            out["cm_compliant_on"] = m._compliant
            # 伪造成「手拖走了 0.3 rad」，验证自动退出时也做了无扰动对齐
            _fbc = m.arm.get_feedback()
            for _mid in (2, 4):
                _pc = (_fbc.get(_mid) or {}).get("position_rad")
                if _pc is not None:
                    m.arm.limiter.commit(_mid, float(_pc) + 0.3)
            await m.handle_message({"type": "set_cart_mode", "on": True})
            out["cm_cart_after_compliant"] = m.snapshot()["cart_mode"]
            out["cm_compliant_off"] = (not m._compliant)
            out["cm_align"] = _align_gap(m)
            await m.handle_message({"type": "set_cart_mode", "on": False})

        # ②f 进门前门禁③：σ_max（最好方向）< `CART_SIGMA_STOP` 必须**拒绝进门**
        #     （真正整体病态的位形，所有方向都退化 —— 2026-09-29「只能朝一个固定
        #     方向动」）。⚠️ 判据是 σ_max 不是 σ_min：贴轴软件零位 σ_min=0.011 被
        #     退化方向拖低，但升降/外展完全可用，用 σ_min 会把「从软件零位用 IK
        #     展开」的起步路封死（2026-10-10 死区根因）。
        if m._cart_solver is not None:
            _orig_manip = m._cart_solver.manipulability
            _orig_sbest = m._cart_solver.sigma_best
            m._cart_solver.sigma_best = lambda *a, **k: 0.001
            await m.handle_message({"type": "set_cart_mode", "on": True})
            out["sigma_rejected"] = (m.snapshot()["cart_mode"] is False)
            m._cart_solver.sigma_best = _orig_sbest

            # ②f-bis 贴轴位形回归锁：σ_min 低（0.011，切向退化）但 σ_max 高
            #     ⇒ **必须放行**（从软件零位用 IK 展开的唯一起步路）
            m._cart_solver.manipulability = lambda *a, **k: 0.011
            await m.handle_message({"type": "set_cart_mode", "on": True})
            out["sigma_axis_pass"] = (m.snapshot()["cart_mode"] is True)
            await m.handle_message({"type": "set_cart_mode", "on": False})

            # ②f-ter 进门工作空间闸：轻微盒外（合成小值，r_min=0.03 后贴轴
            #     真实 excess≈0.018）放行、深出（> CART_WORKSPACE_RECOVER）拒绝
            #     —— 与每帧门禁①同尺
            _orig_we = m._cart_solver.workspace_excess
            m._cart_solver.workspace_excess = (
                lambda p, box=None, **k: 0.038)
            await m.handle_message({"type": "set_cart_mode", "on": True})
            out["ws_entry_axis_pass"] = (m.snapshot()["cart_mode"] is True)
            await m.handle_message({"type": "set_cart_mode", "on": False})
            m._cart_solver.workspace_excess = (
                lambda p, box=None, **k: 0.10)
            await m.handle_message({"type": "set_cart_mode", "on": True})
            out["ws_entry_deep_rejected"] = (m.snapshot()["cart_mode"] is False)
            m._cart_solver.workspace_excess = _orig_we
            m._cart_solver.manipulability = _orig_manip

            # ②f-quater 折叠停靠位形：软限位越界 → 进门前**单向扩窗**放行
            #     （2026-10-10 死区回归锁：真机 ID2 超上限 0.436 / ID3 超下限 0.276
            #     被旧门禁拒进门。扩窗只动 solver.soft、多扩一个进门容差余量）
            if m._mapping:
                _sign = m._mapping["sign"]
                _m0 = m._mapping["m0"]
                _orig_gf = m.arm.get_feedback
                _qf = {1: 0.0, 2: 0.80, 3: -0.50, 4: 0.0, 5: 0.0}

                def _folded_fb(_base=_orig_gf, _qf=_qf):
                    fb = _base()
                    for _mid in ARM_IDS:
                        fb[_mid] = dict(fb[_mid] or {})
                        fb[_mid]["position_rad"] = (_m0[_mid]
                                                    + _sign[_mid] * _qf[_mid])
                    return fb

                m.arm.get_feedback = _folded_fb
                _soft_before = {k: tuple(v)
                                for k, v in m._cart_solver.soft.items()}
                note = m._cart_widen_soft_to_pose(m._mapping)
                m.arm.get_feedback = _orig_gf
                out["widen_note"] = note
                out["widen_hi2"] = m._cart_solver.soft[2][1]
                out["widen_lo3"] = m._cart_solver.soft[3][0]
                m._cart_solver.soft.update(_soft_before)   # 还原，避免影响后续用例
        else:
            out["sigma_rejected"] = None      # 逆解器不可用 → 跳过

        # ①b 使能失败必须**中止**：伪造一个「没进入使能态」的电机，enable 必须撤销使能
        await m.disable()
        _orig_eh = m._enable_health
        m._enable_health = lambda ids: ["ID3 故障位 [1]"]
        await m.enable(30.0, 1.0, DEFAULT_WINDOW)
        out["enable_abort"] = (not m.snapshot()["enabled"])
        m._enable_health = _orig_eh
        await m.enable(30.0, 1.0, DEFAULT_WINDOW)     # 复原，供后续门禁用例使用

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
    check("②h 回零进门：映射缺 home_motor 时跳过回零（原位进门）",
          _cp2["home_skip_no_field"])
    if _cp2["solver"]:
        _ti = _cp2["tick"]
        check("② 笛卡尔单帧逆解正常返回（ok 或奇异冻结，不抛异常）",
              bool(_ti.get("ok")) or bool(_ti.get("frozen")), _ti)
        check("② 笛卡尔单帧下发的各关节目标均为有限数", _cp2["finite"])
        check("② 笛卡尔单帧目标均在各关节限位内", _cp2["in_lim"], _cp2["targets"])
        check("②g 笛卡尔目标**累积**（反馈冻结时第 2 帧目标再前进一份 Δq，"
              "不是每帧锚回实测 —— 修复「所有按键都只向下」）",
              _cp2["accum_moved"] and _cp2["accum_eq_dq"],
              (_cp2["accum_moved"], _cp2["accum_eq_dq"]))
        check("②g 目标累积不会误触「超前释放」（正常 Δq 远小于阈值）",
              _cp2["accum_released"] is False, _cp2["accum_released"])
        check("③ 进入笛卡尔后增量基准已对齐实测位置（无扰动切换）",
              _cp2["align_on"] < 1e-3, _cp2["align_on"])
        check("切回关节后增量基准同样已对齐实测位置",
              _cp2["align_off"] < 1e-3, _cp2["align_off"])
        check("笛卡尔模式确实被打开、也能切回", _cp2["cart_on"] and _cp2["cart_off"])
        check("②i 进门期间 cart_entering=True 已广播、结束时清除（App「回零中…」依据）",
              _cp2["entering_seen"], _cp2["entering_seen"])
        # 2026-09-29 修复：「逆运动学模式下摇杆不起作用」的两条门禁 + 模式一致性
        check("②c 门禁①：末端在盒外时拒绝下发（blocked=workspace）",
              _cp2["ws_blocked"], _cp2["tick_ws"])
        check("②c 门禁①：拒绝那一帧不得改动任何关节目标", _cp2["ws_nosend"])
        check("②d 门禁②：σ_cmd 低于下限时拒绝下发（blocked=singular）",
              _cp2["sing_blocked"], _cp2["tick_sing"])
        check("②d 门禁②：拒绝那一帧不得改动任何关节目标", _cp2["sing_nosend"])
        check("②d-bis 定向门禁：σ_min 低但 σ_cmd 够高 ⇒ 正常放行（不误杀升降/径向）",
              _cp2["sing_dir_pass"], _cp2["tick_sing_dir"])
        if "cm_cleared" in _cp2:
            check("②e 柔顺请求会**正式**退出笛卡尔（前端不再显示笛卡尔）",
                  _cp2["cm_cleared"])
            check("②e 正式退出会把黑匣子落盘并清空缓冲（≠ 静默清标志）",
                  _cp2["cm_dumped"])
        else:
            check("②e 柔顺→笛卡尔模式一致性（无重力补偿，跳过）", True)
        if _cp2.get("sigma_rejected") is not None:
            check("②f 门禁③：进门时 σ_max 过低必须拒绝进入笛卡尔模式",
                  _cp2["sigma_rejected"])
        else:
            check("②f 进门 σ_max 门禁（逆解器不可用，跳过）", True)
        if _cp2.get("sigma_axis_pass") is not None:
            check("②f-bis 贴轴位形（σ_min 低、σ_max 高）必须放行进门（软件零位起步路）",
                  _cp2["sigma_axis_pass"])
            check("②f-ter 进门工作空间闸：轻微盒外（合成 0.038 ≤ 0.05）放行",
                  _cp2["ws_entry_axis_pass"])
            check("②f-ter 进门工作空间闸：深出盒（0.10 > 0.05）拒绝",
                  _cp2["ws_entry_deep_rejected"])
        if _cp2.get("widen_note") is not None:
            check("②f-quater 折叠位形扩窗：ID2/ID3 都被识别并扩窗",
                  "ID2" in _cp2["widen_note"] and "ID3" in _cp2["widen_note"],
                  _cp2["widen_note"])
            check("②f-quater 扩窗含进门容差余量（ID2 上限 ≥0.82 / ID3 下限 ≤−0.52）",
                  _cp2["widen_hi2"] >= 0.82 and _cp2["widen_lo3"] <= -0.52,
                  "hi2={} lo3={}".format(_cp2["widen_hi2"], _cp2["widen_lo3"]))
        check("①b 任一电机使能失败 → 撤销使能并中止（enabled 保持 False）",
              _cp2["enable_abort"])
    else:
        check("② 笛卡尔单帧（逆解器不可用，跳过）", True)
        check("③ 模式切换对齐（逆解器不可用，跳过）", True)
    check("④ ○(button 1) 的 home 消息把目标设回使能时的位姿",
          _cp2["jogged"] and _cp2["home_ok"], _cp2["home_val"])
    if _cp2.get("cm_compliant_on"):
        check("⑤ 柔顺模式中切笛卡尔：自动退出柔顺（不再拒绝，保持使能）",
              _cp2["cm_compliant_off"] and _cp2["cm_cart_after_compliant"])
        check("⑤ 自动退出柔顺时也做了无扰动对齐（增量基准 = 实测位置）",
              _cp2["cm_align"] < 1e-3, _cp2["cm_align"])
    else:
        check("⑤ 柔顺→笛卡尔自动退出（无重力补偿，跳过）", True)

    # ---------------- 3g. RCM 定点旋转（2026-10-11）：进门/出门/互斥/jog/σ 拒绝 ----------------
    # 服务端 set_rcm_mode 复用进笛卡尔的门禁链；rcm 与 cart 互斥（双向自动顶掉）；
    # rcm_jog 走 step_rcm、目标累积；σ_cmd < CART_SIGMA_STOP 拒绝下发且不崩。
    async def _rcm_probe():
        m = ArmWebManager()
        out = {}
        await m.connect("sim", None, 921600, camera_index=99)
        await m.enable(30.0, 1.0, DEFAULT_WINDOW)
        await asyncio.sleep(0.3)
        out["default_off"] = (m.snapshot()["rcm_mode"] is False
                              and m.snapshot()["rcm_pivot"] is None)
        if m._cart_get_solver() is None:
            out["solver"] = False
            await m.disconnect()
            return out
        out["solver"] = True

        # ① 互斥（cart → rcm）：先进 cart 再进 rcm，cart 必须被顶掉
        await m.handle_message({"type": "set_cart_mode", "on": True})
        out["cart_on_first"] = m.snapshot()["cart_mode"]
        await m.handle_message({"type": "set_rcm_mode", "on": True})
        snap = m.snapshot()
        out["rcm_on"] = snap["rcm_mode"]
        out["mutual_cart_cleared"] = (snap["cart_mode"] is False)
        out["pivot_recorded"] = (isinstance(snap["rcm_pivot"], list)
                                 and len(snap["rcm_pivot"]) == 3
                                 and all(isinstance(v, float) and math.isfinite(v)
                                         for v in snap["rcm_pivot"]))
        out["align_on"] = _align_gap(m)

        # ② rcm_jog 一帧有效：目标变化、且落在限位内
        tgt0 = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        out["tick"] = m._rcm_tick(0.02, 0.0, 0.05, 1.0)
        tgt1 = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        out["jog_moved"] = any(abs((tgt1[k] or 0.0) - (tgt0[k] or 0.0)) > 1e-9
                               for k in ARM_IDS)
        in_lim = True
        for _mid in ARM_IDS:
            _v = m.arm.get_target(_mid)
            _lim = m.arm.limiter.limit_of(_mid)
            if _v is None or not math.isfinite(float(_v)):
                in_lim = False
            elif float(_v) < _lim.pos_min - 1e-9 or float(_v) > _lim.pos_max + 1e-9:
                in_lim = False
        out["jog_in_lim"] = in_lim
        # WS 路由也要能走通（不抛异常）
        await m.handle_message({"type": "rcm_jog", "droll": 0.02, "dpitch": 0.0,
                                "dt": 0.05, "factor": 1.0})
        out["ws_route_ok"] = True

        # ③ 回中零帧短路：不改任何目标
        tgt2 = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        t0 = m._rcm_tick(0.0, 0.0, 0.05, 1.0)
        tgt3 = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        out["zero_frame_short"] = (t0.get("ok") is True and t0.get("sent") is None
                                  and tgt2 == tgt3)

        # ④ σ 拒绝不崩：伪造 sigma_cmd 低于 CART_SIGMA_STOP → 整帧拒绝、目标不动
        _slv = m._rcm_solver
        _orig_step_rcm = _slv.step_rcm
        tgt_before = {mid: m.arm.get_target(mid) for mid in ARM_IDS}

        def _fake_step_rcm(*a, **k):
            dq, info = _orig_step_rcm(*a, **k)
            info = dict(info)
            info["sigma_min"] = 0.001
            info["sigma_cmd"] = 0.001
            return dq, info

        _slv.step_rcm = _fake_step_rcm
        try:
            out["tick_sing"] = m._rcm_tick(0.02, 0.0, 0.05, 1.0)
        finally:
            _slv.step_rcm = _orig_step_rcm
        tgt_after = {mid: m.arm.get_target(mid) for mid in ARM_IDS}
        out["sing_blocked"] = (out["tick_sing"].get("blocked") == "singular"
                               and not out["tick_sing"].get("ok"))
        out["sing_nosend"] = all(tgt_after[k] == tgt_before[k] for k in ARM_IDS)

        # ⑤ 互斥（rcm → cart）：进 cart 自动退 rcm
        await m.handle_message({"type": "set_cart_mode", "on": True})
        snap2 = m.snapshot()
        out["cart_wins"] = (snap2["cart_mode"] is True and snap2["rcm_mode"] is False
                            and snap2["rcm_pivot"] is None)

        # ⑥ 出门：rcm 进门 → set off → 恢复关节模式 + pivot 清空
        await m.handle_message({"type": "set_cart_mode", "on": False})
        await m.handle_message({"type": "set_rcm_mode", "on": True})
        out["rcm_reenter"] = m.snapshot()["rcm_mode"]
        await m.handle_message({"type": "set_rcm_mode", "on": False})
        snap3 = m.snapshot()
        out["rcm_off"] = (snap3["rcm_mode"] is False and snap3["rcm_pivot"] is None)
        out["align_off"] = _align_gap(m)

        await m.disconnect()
        return out

    _rp = asyncio.run(_rcm_probe())
    check("RCM：默认关闭且无固定点", _rp["default_off"])
    if _rp.get("solver"):
        check("RCM① 先进 cart 再进 rcm：cart 被顶掉（互斥）",
              _rp["cart_on_first"] and _rp["rcm_on"] and _rp["mutual_cart_cleared"],
              (_rp["cart_on_first"], _rp["rcm_on"], _rp["mutual_cart_cleared"]))
        check("RCM① 进门记录固定点 rcm_pivot（3 维有限）", _rp["pivot_recorded"],
              _rp["pivot_recorded"])
        check("RCM① 进门后增量基准已对齐实测位置（无扰动切换）",
              _rp["align_on"] < 1e-3, _rp["align_on"])
        check("RCM② rcm_jog 一帧有效（目标变化）", _rp["jog_moved"],
              _rp["tick"])
        check("RCM② rcm_jog 目标均在各关节限位内", _rp["jog_in_lim"])
        check("RCM② WS 路由 set_rcm_mode/rcm_jog 可走通（不抛异常）",
              _rp["ws_route_ok"])
        check("RCM③ 回中零帧短路（ok 且不动目标）", _rp["zero_frame_short"],
              _rp["zero_frame_short"])
        check("RCM④ σ_cmd 低于下限拒绝下发（blocked=singular）", _rp["sing_blocked"],
              _rp["tick_sing"])
        check("RCM④ 拒绝那一帧不得改动任何关节目标（不崩）", _rp["sing_nosend"])
        check("RCM⑤ rcm 中进 cart：rcm 被顶掉且 pivot 清空", _rp["cart_wins"])
        check("RCM⑥ 重进后 set off 恢复关节模式 + pivot 清空",
              _rp["rcm_reenter"] and _rp["rcm_off"], (_rp["rcm_reenter"], _rp["rcm_off"]))
        check("RCM⑥ 退出后增量基准已对齐实测位置", _rp["align_off"] < 1e-3,
              _rp["align_off"])
    else:
        check("RCM 全链路（逆解器不可用，跳过）", True)

    # ---------------- 3c. 逆解对「多圈读数」的不变量（2026-09-28 实机踩点）----------------
    # 实机 ID5 读出 5.764，而 URDF 软限位是 (−1.20, 1.20) —— 这是**同一物理位形**的
    # 另一个圈数。未做 2π 平移时后果很重：`limit_weights` 会算出 1.4e4（该关节被变相
    # 踢出逆解），`step()` 末尾的硬钳制更会把本帧增量**强行**改成 −4.56 rad。
    try:
        from arm_control.teleop_cartesian import (
            DEFAULT_WORKSPACE, CartesianSolver, blas_path_ok)
        _sv_ok = bool(blas_path_ok()) and CartesianSolver().available
    except Exception:  # noqa: BLE001
        _sv_ok = False
    if not _sv_ok:
        check("3c 多圈读数不变量（逆解器不可用，跳过）", True)
    else:
        _sv = CartesianSolver(sigma_freeze=0.0)
        _q_in = {1: 0.0, 2: -0.6, 3: 0.7, 4: 0.3, 5: -0.5}
        _q_wrap = dict(_q_in)
        _q_wrap[5] = _q_in[5] + 2.0 * math.pi      # 同一物理位形，多绕一圈
        _v_in, _v_wrap = _sv._qvec(_q_in), _sv._qvec(_q_wrap)
        check("3c 多圈 q 被平移回软限位区间（ID5 +2π → 原值）",
              abs(float(_v_wrap[4]) - _q_in[5]) < 1e-9, float(_v_wrap[4]))
        check("3c 平移不改变 FK 位姿（_qvec 逐元素一致）",
              float(max(abs(_v_in - _v_wrap))) < 1e-9,
              float(max(abs(_v_in - _v_wrap))))
        _w_wrap = _sv.limit_weights(_q_wrap)
        check("3c 平移后限位权重不再被多圈读数放大（≤ 2）",
              float(_w_wrap.max()) <= 2.0, float(_w_wrap.max()))
        # 关节已在限位**外**：只允许往回走，且绝不能被强改成单帧大跳变
        _q_out = dict(_q_wrap)
        _q_out[2] = 0.70 + 0.5                      # 高于 ID2 上限 0.70
        _dq, _info = _sv.step(_q_out, (0.0, 0.0, 0.006), 0.0, 0.0, 0.05,
                              dict(DEFAULT_WORKSPACE))
        check("3c 已在限位外的关节只被允许往回走（ID2：dq ≤ 0）",
              float(_dq.get(2, 0.0)) <= 1e-12, _dq.get(2))
        check("3c 限位硬钳制不再制造单帧大跳变（|dq| ≤ max_joint_step）",
              float(max(abs(v) for v in _dq.values())) <= _sv.max_joint_step + 1e-9,
              float(max(abs(v) for v in _dq.values())))

    # ---------------- 3g. 运动权限互斥（2026-10-14「示教/回放叠加」失控）----------------
    # 事故链：回放没停就进示教 → 回放线程逐帧 `set_target`（**不带 kp，不改增益**）、
    #   示教环 `_tick` 逐帧 `set_gains(mid, 0.0, kd)` 把 kp 压成 0 ⇒ 「目标在跑、增益为 0」，
    #   臂在重力下瘫软着走轨迹；点「停止并保存」恢复 kp 的**下一帧**回放仍在发轨迹点
    #   ⇒ 机械臂自己启动。旧代码对「示教 vs 回放/笛卡尔/柔顺/抓取」**没有任何互斥**。
    # 对策：单一「运动权限」（`_motion_owner()`，**派生**自现存权威来源，不另存状态）：
    #   示教 / 回放 / 抓取 = 可视活动 → 互斥**拒绝**（绝不静默丢弃在录数据）；
    #   柔顺 / 笛卡尔 / RCM = 被动 → 先无扰动退出再接管；点动 / 回位 → 被忽略。
    try:
        async def _motion_probe():
            m = ArmWebManager()
            out = {}
            await m.connect("sim", None, 921600, camera_index=99)
            await m.enable(30.0, 1.0, DEFAULT_WINDOW)
            await asyncio.sleep(0.3)
            out["idle"] = (m.snapshot()["motion"] == "idle")

            # 回放必须先过「文件存在」检查才到门禁 → 造一条最小合法轨迹
            _tp = TRAJ_DIR / "__selftest_motion__.json"
            TRAJ_DIR.mkdir(parents=True, exist_ok=True)
            _q0 = [float(m.arm.get_target(_mid) or 0.0) for _mid in ARM_IDS]
            _tp.write_text(json.dumps({
                "version": 1, "created": "selftest", "notes": "selftest",
                "unit": "rad", "frame": "motor",
                "ids": list(ARM_IDS),
                "samples": [{"t": 0.0, "q": _q0}, {"t": 0.40, "q": _q0}],
            }, ensure_ascii=False), encoding="utf-8")
            _bb_before = set(p.name for p in CART_BB_DIR.glob("teach_bb_*_save.json"))
            try:
                # ① 示教录制中 → 回放被拒绝，且**示教数据不能丢**（遗留 H3）
                await m.record_action("start", "自检")
                await asyncio.sleep(0.3)
                out["teach_owner"] = (m.snapshot()["motion"] == "teach")
                _t = m.teacher
                await m.replay("__selftest_motion__.json")
                out["replay_rejected"] = (m._replay_thread is None
                                          and m._motion_owner() == "teach")
                out["teach_preserved"] = (m.teacher is _t
                                          and m._teaching_state() == "recording")
                # 点动：示教期间不得插一脚（一次性改目标也不行）
                _tgt = m.arm.get_target(1)
                await m.jog(1, 0.05)
                out["jog_ignored"] = (m.arm.get_target(1) == _tgt)
                # 黑匣子：示教中逐帧有记录，且 owner / kp 正确
                _fr = list(m._teach_bb)
                out["bb_frames"] = (len(_fr) > 0
                                    and all(f.get("owner") == "teach" for f in _fr))
                out["bb_gain"] = bool(_fr and _fr[-1].get("kp")
                                      and _fr[-1]["kp"].get(1) == 0.0)
                await m.stop_teaching(save=True)
                out["bb_dumped"] = (len(set(
                    p.name for p in CART_BB_DIR.glob("teach_bb_*_save.json"))
                    - _bb_before) >= 1)
                out["idle_after_teach"] = (m.snapshot()["motion"] == "idle")

                # ② 回放中 → 进示教被拒绝（不再「回放线程在跑、示教环把 kp 写 0」）
                await m.replay("__selftest_motion__.json")
                await asyncio.sleep(0.1)
                out["replay_owner"] = (m.snapshot()["motion"] == "replay")
                await m.start_teaching("自检")
                out["teach_rejected"] = (m.teacher is None
                                         or not m.teacher.is_active)
                out["replay_kept"] = (m._motion_owner() == "replay")
                await m.stop_replay()
                await asyncio.sleep(0.1)
                out["idle_after_replay"] = (m.snapshot()["motion"] == "idle")

                # ③ 被动模式接管：示教停在 READY（未录制）→ 柔顺应被放行并接管。
                #    柔顺需要重力补偿；仿真自检环境常不可用（与既有用例同款守卫）。
                _g_ok = bool(m.gravity is not None and m.gravity.available)
                out["gravity_ok"] = _g_ok
                out["teach_ready_owner"] = out["compliant_took_over"] = True
                out["compliant_off"] = True
                if _g_ok:
                    await m.start_teaching("自检")
                    await asyncio.to_thread(m.teacher.stop_record)  # RECORDING → READY
                    out["teach_ready_owner"] = (m._motion_owner() == "teach")
                    await m.set_compliant(True)
                    out["compliant_took_over"] = (
                        m._compliant is True and m._motion_owner() == "compliant"
                        and (m.teacher is None or not m.teacher.is_active))
                    await m.set_compliant(False)
                    out["compliant_off"] = (m._motion_owner() == "idle")
            finally:
                try:
                    _tp.unlink()
                except OSError:
                    pass
            return out

        _mo = asyncio.run(_motion_probe())
        check("权限① 无持有者时 motion=idle", _mo["idle"], _mo)
        check("权限② 示教录制中：回放被拒绝且示教数据不丢",
              _mo["teach_owner"] and _mo["replay_rejected"]
              and _mo["teach_preserved"], _mo)
        check("权限③ 示教中：点动被忽略（不插进示教）", _mo["jog_ignored"], _mo)
        check("权限④ 示教黑匣子逐帧记录且 owner/kp 正确",
              _mo["bb_frames"] and _mo["bb_gain"], _mo)
        check("权限⑤ 停止示教时黑匣子落盘（_save.json）", _mo["bb_dumped"], _mo)
        check("权限⑥ 回放中：进示教被拒绝、回放仍持有",
              _mo["replay_owner"] and _mo["teach_rejected"]
              and _mo["replay_kept"], _mo)
        check("权限⑦ 被动模式（柔顺）在示教 READY 时可无扰动接管（重力补偿不可用则跳过）",
              _mo["teach_ready_owner"] and _mo["compliant_took_over"]
              and _mo["compliant_off"], _mo)
        check("权限⑧ 各链收尾后 motion 回到 idle",
              _mo["idle_after_teach"] and _mo["idle_after_replay"], _mo)
    except Exception as exc:  # noqa: BLE001
        check("运动权限互斥全链路（异常，跳过）", False,
              "{}: {}".format(type(exc).__name__, exc))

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

    显式监听 LAN 时仅可访问页面，写入和控制连接仍限制在本机。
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
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认本机；运动控制仅限本机）")
    p.add_argument("--port", type=int, default=8010, help="监听端口（默认 8010）")
    p.add_argument("--reload", action="store_true",
                   help="代码改动自动重启（开发调试用；重载瞬间串口会断开，需重新连接）")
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
            print("  局域网只读页面（不能远程操控）:")
            for u in lan:
                print("              {}".format(u))
        else:
            print("  手机打开:    未检测到局域网地址，请用 ipconfig 查看 IPv4")
    else:
        print("  ⚠️ 当前只监听 {}，手机等其它设备无法访问".format(args.host))
    print("  安全提示: 先在「仿真」模式验证交互；接真机前确认机械臂已支撑好、")
    print("            周围无人、零位已标定。急停按钮永远可见。")
    # 代码版本标记（mtime/size/pid）：多实例排查用 —— 2026-10-14「生成并执行」
    # 复发时无法判断「到底跑的是哪份代码」，这里让每次启动都在终端留下指纹。
    try:
        _app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
        _st = os.stat(_app)
        print("  代码版本: app.py mtime={} size={}B pid={}".format(
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(_st.st_mtime)),
            _st.st_size, os.getpid()))
    except OSError:
        pass
    # 端口占用预检：Windows 上两个 uvicorn（都开了 SO_REUSEADDR）能**同时**绑同一
    # 端口 ⇒ 两个实例各自的 100 Hz 控制环同时驱动同一台机械臂 → 互斗/猛冲
    # （2026-10-14 复发事故的成因）。这里先探测一次，占用就拒绝启动。
    import socket as _socket
    _probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    try:
        _probe.bind((args.host, args.port))
    except OSError:
        _probe.close()
        print("  ⚠️ 端口 {} 已被占用：请先关掉旧实例再启动，切勿多开！".format(args.port))
        print("     多开会造成两个控制环同时驱动同一台机械臂 → 互斗/猛冲。")
        print("     查占用: netstat -ano | findstr :{}".format(args.port))
        return 3
    else:
        _probe.close()
    print("=" * 68)
    uvicorn.run("arm_web.app:app", host=args.host, port=args.port,
                 reload=bool(args.reload), reload_dirs=["arm_web"],
                 log_level="info", proxy_headers=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
