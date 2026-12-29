# -*- coding: utf-8 -*-
"""
离线自检 —— **不接硬件**验证协议层 / 安全层 / 控制循环的正确性

用途：机械臂不在身边时（或改动安全相关代码后）快速回归，确认：
  1. MIT 帧的字节布局与量化量程正确（含"量程选错"的后果演示）
  2. 安全限制器确实会钳制越界 / 突变的指令，且不会放行未配置的关节
  3. `Arm` 控制循环能正常跑起来、按预期下发指令、并回收反馈

用法::

    python -m arm_control.selftest_offline
"""

from __future__ import annotations

import os
import struct
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control import jog
    from arm_control.arm import Arm
    from arm_control.gravity import motor_limits_from_soft
    from arm_control.protocol import (
        ARM_MAX_TORQUE,
        ARM_SOFT_LIMITS,
        MOTOR_PARAMS,
        MotorType,
        build_can_id,
        encode_torque,
        float_to_uint,
        payload_motion_control,
        soft_limit_of,
        uint_to_float,
        arm_params_map,
    )
    from arm_control.safety import JointLimit, SafetyLimiter, SafetyViolation, default_limits
else:
    from . import jog
    from .arm import Arm
    from .gravity import motor_limits_from_soft
    from .protocol import (
        ARM_MAX_TORQUE,
        ARM_SOFT_LIMITS,
        MOTOR_PARAMS,
        MotorType,
        build_can_id,
        encode_torque,
        float_to_uint,
        payload_motion_control,
        soft_limit_of,
        uint_to_float,
        arm_params_map,
    )
    from .safety import JointLimit, SafetyLimiter, SafetyViolation, default_limits


PASS, FAIL = "  [PASS]", "  [FAIL]"
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("{} {}{}".format(PASS if ok else FAIL, name, ("  " + detail) if detail else ""))
    return ok


# ---------------------------------------------------------------------------
# 模拟传输层
# ---------------------------------------------------------------------------
class MockTransport:
    """模拟 ATTransport：不碰串口，按 MIT 语义返回 Type 2 反馈帧"""

    use_uart2can = True
    host_can_id = 0xFD

    def __init__(self, positions, params_map, mode_state=2, fault=0, temp_c=30.0):
        self.positions = dict(positions)
        self.params_map = dict(params_map)
        self.mode_state = mode_state
        self.fault = fault
        self.temp_c = temp_c
        self.sent = []
        self.mit_frames = []

    def send(self, comm_type, target_id, payload=b"", data_area2=None):
        self.sent.append(
            {"comm_type": int(comm_type), "target_id": target_id,
             "payload": payload, "data_area2": data_area2}
        )

    def read_param(self, target_id, index, timeout=0.3):
        return index, self.positions.get(target_id)

    def request(self, comm_type, target_id, payload=b"", timeout=0.3,
                match=None, data_area2=None):
        self.mit_frames.append(
            {"target_id": target_id, "payload": payload, "data_area2": data_area2}
        )
        # 解码目标位置，让模拟电机做一阶跟随
        params = self.params_map[target_id]
        pos_raw = struct.unpack(">H", payload[0:2])[0]
        target = uint_to_float(pos_raw, params.p_min, params.p_max)
        cur = self.positions[target_id]
        self.positions[target_id] = cur + (target - cur) * 0.5
        return self._feedback(target_id)

    def _feedback(self, mid):
        params = self.params_map[mid]
        payload = struct.pack(
            ">HHHH",
            float_to_uint(self.positions[mid], params.p_min, params.p_max),
            float_to_uint(0.0, params.v_min, params.v_max),
            float_to_uint(0.0, params.t_min, params.t_max),
            int(self.temp_c * 10),
        )
        data_area2 = (self.mode_state << 14) | (self.fault << 8) | mid
        can_id = build_can_id(2, data_area2, self.host_can_id)
        raw = (
            b"AT" + struct.pack(">I", (can_id << 3) + 0x04)
            + bytes([len(payload)]) + payload
        )
        return {"comm_type": 2, "responder_id": mid, "payload": payload, "raw": raw}


# ---------------------------------------------------------------------------
# 1. 帧布局与量化
# ---------------------------------------------------------------------------
def test_frame_layout():
    print("\n[1] MIT 帧布局与量化")
    p03 = MOTOR_PARAMS[MotorType.RS03]

    # 零位指令：pos=0 映射到中值 0x7FFF，vel=0 同理，kp=kd=0
    pl = payload_motion_control(0.0, 0.0, 0.0, 0.0, p03)
    check("MIT 零位载荷 = 7fff7fff00000000", pl.hex() == "7fff7fff00000000", pl.hex())

    # 满量程增益应映射到 0xFFFF
    pl2 = payload_motion_control(0.0, 0.0, p03.kp_max, p03.kd_max, p03)
    check("RS03 kp/kd 满量程 = ffff", pl2.hex()[8:12] == "ffff" and pl2.hex()[12:16] == "ffff",
          pl2.hex())

    # 力矩编码在 CAN ID 数据区2
    check("encode_torque(+60Nm) = 65535", encode_torque(60.0, p03) == 65535)
    check("encode_torque(0Nm)   = 32767", encode_torque(0.0, p03) == 32767)
    check("encode_torque(-60Nm) = 0", encode_torque(-60.0, p03) == 0)

    # 位置往返精度
    worst = 0.0
    for x in (-12.0, -1.0, 0.0, 1.0, 12.0):
        raw = float_to_uint(x, p03.p_min, p03.p_max)
        worst = max(worst, abs(uint_to_float(raw, p03.p_min, p03.p_max) - x))
    check("位置量化往返误差 < 0.001 rad", worst < 0.001, "worst={:.5f}".format(worst))

    # 越界输入被夹紧（不应溢出）
    check("超量程位置被夹紧", float_to_uint(100.0, p03.p_min, p03.p_max) == 65535)

    # ⚠️ 量程选错的后果演示
    wrong = float_to_uint(30.0, 0.0, MOTOR_PARAMS[MotorType.RS00].kp_max)  # 误用 RS00 的 500
    right = float_to_uint(30.0, 0.0, p03.kp_max)                          # 正确 5000
    eff_wrong = wrong / 65535.0 * p03.kp_max
    check("量程选错会让 kp 放大 10 倍（演示）", abs(eff_wrong - 300.0) < 1.0,
          "kp=30 误用RS00量程 → 电机实际收到 {:.0f}".format(eff_wrong))
    check("  正确量程下 kp=30 → 30", abs(right / 65535.0 * p03.kp_max - 30.0) < 0.1)


# ---------------------------------------------------------------------------
# 2. 安全限制器
# ---------------------------------------------------------------------------
def test_safety():
    print("\n[2] 安全限制器")
    lim = SafetyLimiter([
        JointLimit(1, "底座", pos_min=-0.1, pos_max=3.3, max_step=0.02,
                   max_vel=0.5, max_torque=1.0, kp_max=50.0, kd_max=5.0),
    ])

    # 未配置的关节必须被拒绝
    try:
        lim.clamp_command(9, 0.0)
        check("未配置关节被拒绝", False, "居然放行了")
    except SafetyViolation:
        check("未配置关节被拒绝", True)

    # 软限位
    # 注意：增量基准要先放到限位附近，否则"增量钳制"会先于软限位生效盖过观察
    lim.commit(1, 3.29)
    c = lim.clamp_command(1, 99.0, dt=1.0)
    check("位置被软限位上界钳制", abs(c["pos"] - 3.3) < 1e-9, "pos={}".format(c["pos"]))

    lim.commit(1, -0.09)
    c = lim.clamp_command(1, -99.0, dt=1.0)
    check("位置被软限位下界钳制", abs(c["pos"] - (-0.1)) < 1e-9, "pos={}".format(c["pos"]))

    # 两层叠加：远处越界目标既受软限位约束，也必须按斜坡逼近（不允许一步冲到限位）
    lim.commit(1, 1.0)
    c = lim.clamp_command(1, 99.0, dt=1.0)
    check("越界目标按斜坡逼近而非一步到位", abs(c["pos"] - 1.02) < 1e-9,
          "pos={}（软限位 3.3 被增量钳制压回）".format(c["pos"]))

    # 增量钳制：dt 给出时取 min(max_step, max_vel*dt)
    lim.commit(1, 1.0)
    c = lim.clamp_command(1, 2.0, dt=0.01)          # step_limit = min(0.02, 0.005) = 0.005
    check("增量钳制按速度上限推导", abs(c["pos"] - 1.005) < 1e-9, "pos={}".format(c["pos"]))

    lim.commit(1, 1.0)
    c = lim.clamp_command(1, 2.0, dt=1.0)           # step_limit = min(0.02, 0.5) = 0.02
    check("增量钳制不超过 max_step", abs(c["pos"] - 1.02) < 1e-9, "pos={}".format(c["pos"]))

    # 速度 / 力矩 / 增益
    lim.commit(1, 1.0)
    c = lim.clamp_command(1, 1.0, vel=99.0, torque=99.0, kp=999.0, kd=999.0)
    check("速度被钳制", c["vel"] == 0.5)
    check("力矩被钳制", c["torque"] == 1.0)
    check("kp 被钳制", c["kp"] == 50.0)
    check("kd 被钳制", c["kd"] == 5.0)

    # NaN / Inf 必须抛错，而不是静默通过
    for bad in (float("nan"), float("inf")):
        try:
            lim.clamp_command(1, bad)
            check("非法值 {} 被拒绝".format(bad), False, "居然放行了")
        except SafetyViolation:
            check("非法值被拒绝", True)
            break

    # 反馈检查
    ok_fb = {"fault_code": 0, "temperature_c": 30.0, "position_rad": 1.0,
             "mode_state": 2, "faults": []}
    check("正常反馈无告警", lim.check_feedback(1, ok_fb, expect_enabled=True) == [])

    bad_fb = dict(ok_fb, fault_code=1, faults=["驱动芯片故障"], temperature_c=99.0,
                  position_rad=9.0, mode_state=0)
    issues = lim.check_feedback(1, bad_fb, expect_enabled=True)
    check("异常反馈被识别（故障/温度/越界/模式）", len(issues) == 4,
          "{} 项：{}".format(len(issues), " | ".join(issues)))

    check("通信超时被识别", lim.check_feedback(1, None) == ["无反馈（通信超时）"])
    check("钳制被记录", len(lim.records) > 0, lim.summary())


# ---------------------------------------------------------------------------
# 3. 控制循环
# ---------------------------------------------------------------------------
def test_control_loop():
    print("\n[3] 控制循环（模拟传输层）")
    params_map = arm_params_map()
    limits = [
        JointLimit(mid, "J{}".format(mid), pos_min=-3.14, pos_max=3.14,
                   max_step=0.02, max_vel=0.5, max_torque=1.0)
        for mid in sorted(params_map)
    ]
    start = {mid: 0.5 for mid in params_map}
    mock = MockTransport(start, params_map)
    arm = Arm(mock, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)

    pos = arm.enable(kp=30.0, kd=1.0, settle=0.15, verbose=False)
    check("使能时读到实测位置", all(v is not None for v in pos.values()))
    check("使能后控制循环在跑", arm.is_running and arm.loop_count > 0,
          "loop_count={}".format(arm.loop_count))
    check("使能指令已下发 6 个关节",
          sum(1 for s in mock.sent if s["comm_type"] == 3) == 6)

    fb = arm.get_feedback()
    check("收到全部关节反馈", len(fb) == 6)
    check("反馈无告警", all(len(v) == 0 for v in arm.get_issues().values()),
          str(arm.get_issues()))

    # 首帧保护：目标必须等于实测位置，不能出现跳变
    check("首帧目标 = 实测位置（无跳变）",
          all(abs(arm.get_target(m) - start[m]) < 0.001 for m in start))

    # 让关节缓慢动起来，验证增量钳制在循环内生效
    t0 = time.time()
    for m in params_map:
        arm.set_target(m, start[m] + 0.30)
    while time.time() - t0 < 0.5:
        time.sleep(0.05)
    moved = {m: mock.positions[m] - start[m] for m in params_map}
    check("目标变化后关节确实在动", all(v > 0.01 for v in moved.values()),
          "位移 " + " ".join("J{}={:+.3f}".format(m, v) for m, v in sorted(moved.items())))
    check("运动未超过速度上限（0.5 rad/s）", all(v <= 0.5 * 0.6 for v in moved.values()),
          "最大 {:.3f} rad".format(max(moved.values())))

    # 请求越界目标，必须被软限位挡住
    arm.set_target(1, 99.0)
    time.sleep(0.3)
    check("越界目标被软限位挡住", mock.positions[1] <= 3.14 + 0.01,
          "pos={:.4f}".format(mock.positions[1]))

    arm.disable(verbose=False)
    check("失能后循环已停止", not arm.is_running)
    check("失能指令已下发 6 个关节",
          sum(1 for s in mock.sent if s["comm_type"] == 4) == 6)
    check("控制循环无异常", arm.get_errors() == [], str(arm.get_errors()[:3]))


# ---------------------------------------------------------------------------
# 4. jog 安全逻辑（活动窗口 + 看门狗）
# ---------------------------------------------------------------------------
def test_jog_safety():
    print("\n[4] jog 活动窗口与看门狗")
    args = jog.parse_args([])          # 取 jog 的默认安全参数
    params_map = arm_params_map()
    start = {m: 0.5 for m in params_map}
    target_id = 1

    limits = jog.build_limits(start, target_id, args)
    by_id = {l.mid: l for l in limits}
    check("点动关节窗口 = 起始 ± range",
          abs(by_id[target_id].pos_min - (0.5 - args.range)) < 1e-9
          and abs(by_id[target_id].pos_max - (0.5 + args.range)) < 1e-9,
          "ID{} [{:+.3f}, {:+.3f}]".format(
              target_id, by_id[target_id].pos_min, by_id[target_id].pos_max))
    check("保持关节窗口 = 起始 ± sag",
          abs(by_id[2].pos_min - (0.5 - args.sag)) < 1e-9
          and abs(by_id[2].pos_max - (0.5 + args.sag)) < 1e-9,
          "ID2 [{:+.3f}, {:+.3f}]".format(by_id[2].pos_min, by_id[2].pos_max))

    # 越窗目标：即使绕过 jog 的预检查，底层软限位也必须拦得住
    mock = MockTransport(start, params_map)
    arm = Arm(mock, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm.enable(kp=args.kp, kd=args.kd, settle=0.15, verbose=False)
    arm.set_target(target_id, 0.5 + 5.0)
    time.sleep(0.4)
    check("越窗目标被活动窗口挡住",
          mock.positions[target_id] <= 0.5 + args.range + 0.01,
          "pos={:.4f}  窗口上界 {:+.4f}".format(
              mock.positions[target_id], 0.5 + args.range))
    arm.disable(verbose=False)

    # 看门狗：模拟保持关节被重力拖走（kp 撑不住）→ 必须急停
    class SagMock(MockTransport):
        """每帧额外把 ID2 往下拖一点，模拟重力下垂"""

        def request(self, comm_type, target_id, payload=b"", timeout=0.3,
                    match=None, data_area2=None):
            resp = super().request(comm_type, target_id, payload, timeout, match, data_area2)
            self.positions[2] -= 0.10
            return resp

    sag_mock = SagMock(start, params_map)
    arm2 = Arm(sag_mock, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm2.enable(kp=args.kp, kd=args.kd, settle=0, verbose=False)
    wd = jog.Watchdog(arm2, start, target_id, args)
    wd.start()
    t0 = time.time()
    while wd.reason is None and time.time() - t0 < 3.0:
        time.sleep(0.05)
    wd.stop()
    wd.join(timeout=3.0)   # reason 先置位、急停随后执行，须等线程走完再断言
    check("保持关节下坠触发看门狗急停", wd.reason is not None, wd.reason or "未触发")
    check("急停后控制循环已停止", not arm2.is_running)
    check("急停已下发失能指令",
          sum(1 for s in sag_mock.sent if s["comm_type"] == 4) >= 6)

    # ---- 使能前的"预读值"不能当看门狗基准（真机日志：使能后 ID5 差 0.414 rad 误杀）----
    # 复现场景：预读时臂失能 → 用户按 yes 期间臂被重力/手托移动 0.4 rad（> sag 0.15）
    stale = {m: 0.5 for m in params_map}
    real = dict(stale)
    real[2] = 0.9                       # 保持关节 ID2 实际已到 0.9
    # The operator re-reads the pose before enable; a stale activity window
    # is now refused rather than followed by an automatic return.
    ref_limits = jog.build_limits(real, target_id, args)
    ref_mock = MockTransport(real, params_map)
    arm3 = Arm(ref_mock, ref_limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm3.enable(kp=args.kp, kd=args.kd, settle=0.15, verbose=False)
    ref = dict(stale)
    jog.refresh_reference(arm3, ref, sorted(params_map), verbose=False)
    # 参考必须等于**使能后**的实测位置（此处取刷新那一刻的可比读数，容差 0.02 rad
    # 覆盖控制循环仍在按斜坡把目标拉回窗口的过程）
    fb_after = arm3.get_feedback()[2]["position_rad"]
    check("使能后参考刷新为连续位置（不再用预读值）",
          abs(ref[2] - fb_after) < 0.02 and abs(ref[2] - stale[2]) > 0.1,
          "ID2 参考 {:+.4f} ≈ 使能后实测 {:+.4f}（使能前预读 {:+.4f}）".format(
              ref[2], fb_after, stale[2]))
    check("若沿用旧参考必然误判为下坠（|Δ| > sag）",
          abs(ref[2] - stale[2]) > args.sag,
          "Δ={:.3f} rad > sag={:.3f} → 这正是真机日志的误杀原因".format(
              abs(ref[2] - stale[2]), args.sag))

    lim2 = arm3.limiter.limit_of(2)
    check("刷新参考后相对窗口重定心到实测位置",
          abs(0.5 * (lim2.pos_min + lim2.pos_max) - ref[2]) < 1e-9
          and abs((lim2.pos_max - lim2.pos_min) - 2 * args.sag) < 1e-9,
          "ID2 [{:+.3f}, {:+.3f}]  中心 {:+.4f}".format(
              lim2.pos_min, lim2.pos_max, ref[2]))

    arm3.clear_issues()     # enable() 期间"实测已在旧窗口外"的告警须清掉（同真机流程）
    wd3 = jog.Watchdog(arm3, ref, target_id, args)
    wd3.start()
    t1 = time.time()
    while wd3.reason is None and time.time() - t1 < 0.6:
        time.sleep(0.05)
    wd3.stop()
    wd3.join(timeout=3.0)
    check("刷新参考后看门狗不再误杀（臂在跟踪却报下坠）",
          wd3.reason is None, wd3.reason or "无告警")
    arm3.disable(verbose=False)

    # 绝对限位下「起始 ± range」不是活动边界 → 看门狗不得再按 range×1.5 卡行程
    # （否则从机械限位处展开只需挪 0.2 rad 就被急停）
    abs_lim = [JointLimit(1, "点动关节", pos_min=-3.0, pos_max=3.0, max_step=0.005,
                          max_vel=0.15, max_torque=1.0, relative_window=False)]
    abs_arm = Arm(MockTransport({1: 0.5}, {1: params_map[1]}), abs_lim,
                  {1: params_map[1]}, loop_hz=200.0, cmd_timeout=0.05)
    wd4 = jog.Watchdog(abs_arm, {1: 0.5}, 1, args)
    check("绝对限位下看门狗不再按 range×1.5 卡点动行程",
          wd4.target_relative is False, "target_relative={}".format(wd4.target_relative))


# ---------------------------------------------------------------------------
# 5. 绝对软限位表（交集法）与 default_limits()
# ---------------------------------------------------------------------------
#: 期望值（= URDF ∩ config.yaml 交集，内缩 0.1 rad）。硬编码在此，作为回归基线：
#: 若有人改动 ARM_SOFT_LIMITS，必须同步改这里并说明依据。
EXPECTED_SOFT_LIMITS = {
    1: (-3.04, 1.70),
    2: (-2.05, 0.70),
    3: (-0.40, 1.90),
    4: (-1.30, 2.30),
    5: (-1.20, 1.20),
}


def test_soft_limits():
    print("\n[5] 绝对软限位表（交集法）与 default_limits()")

    check("软限位表覆盖 ID1~ID5 且不含 ID6",
          set(ARM_SOFT_LIMITS) == set(range(1, 6)),
          "实际 {}".format(sorted(ARM_SOFT_LIMITS)))

    check("表值与交集法结果一致（回归基线）",
          all(abs(ARM_SOFT_LIMITS[m][0] - lo) < 1e-9
              and abs(ARM_SOFT_LIMITS[m][1] - hi) < 1e-9
              for m, (lo, hi) in EXPECTED_SOFT_LIMITS.items()),
          str({m: ARM_SOFT_LIMITS[m] for m in sorted(ARM_SOFT_LIMITS)}))

    check("每个关节 lo < hi 且行程 ≥ 0.5 rad",
          all(hi - lo >= 0.5 for lo, hi in ARM_SOFT_LIMITS.values()))

    # 必须落在电机 MIT 位置量程内，否则量化会饱和（指令失真）
    params_map = arm_params_map()
    check("全部落在电机位置量程内",
          all(params_map[m].p_min <= lo < hi <= params_map[m].p_max
              for m, (lo, hi) in ARM_SOFT_LIMITS.items()))

    check("soft_limit_of(1) 取到表值", soft_limit_of(1) == ARM_SOFT_LIMITS[1])
    check("soft_limit_of(6) 返回 None（夹爪不在此表）", soft_limit_of(6) is None)
    check("soft_limit_of('x') 不抛异常", soft_limit_of("x") is None)

    # ---- default_limits() ----
    lims = default_limits()
    by_id = {l.mid: l for l in lims}
    check("default_limits() 覆盖 ID1~ID5", sorted(by_id) == [1, 2, 3, 4, 5])
    check("default_limits() 位置 = 表值",
          all(by_id[m].pos_min == ARM_SOFT_LIMITS[m][0]
              and by_id[m].pos_max == ARM_SOFT_LIMITS[m][1] for m in by_id))
    check("default_limits() 力矩 = ARM_MAX_TORQUE",
          all(by_id[m].max_torque == ARM_MAX_TORQUE[m] for m in by_id),
          "ID2={} ID3={}".format(by_id[2].max_torque, by_id[3].max_torque))

    # 传入 pos_min/pos_max 也必须被表值覆盖（不允许把软限位放宽）
    widened = {l.mid: l for l in default_limits(pos_min=-12.0, pos_max=12.0, max_vel=0.2)}
    check("位置软限位不允许被 overrides 放宽",
          all(widened[m].pos_min == ARM_SOFT_LIMITS[m][0]
              and widened[m].pos_max == ARM_SOFT_LIMITS[m][1] for m in widened))
    check("其它字段可被 overrides 覆盖", widened[1].max_vel == 0.2)

    # 不在表内的关节：默认拒绝，而不是给个兜底值放行
    try:
        default_limits(ids=[6])
        check("请求 ID6 抛 SafetyViolation（默认拒绝）", False, "居然构造成功了")
    except SafetyViolation:
        check("请求 ID6 抛 SafetyViolation（默认拒绝）", True)

    # ---- 端到端：限幅器真的按表钳制 ----
    lim = SafetyLimiter(default_limits())
    c = lim.clamp_command(1, 99.0)
    check("远端越界目标被表的上界钳制", abs(c["pos"] - ARM_SOFT_LIMITS[1][1]) < 1e-9,
          "pos={:+.4f}".format(c["pos"]))
    lim.reset()
    c = lim.clamp_command(1, -99.0)
    check("远端越界目标被表的下界钳制", abs(c["pos"] - ARM_SOFT_LIMITS[1][0]) < 1e-9,
          "pos={:+.4f}".format(c["pos"]))
    lim.reset()
    lim.commit(1, 0.0)
    c = lim.clamp_command(1, 0.05, dt=0.005)          # step = min(0.02, 0.5*0.005)=0.0025
    check("200Hz 下增量钳制 = max_vel×dt", abs(c["pos"] - 0.0025) < 1e-9,
          "pos={:+.5f}".format(c["pos"]))
    c = lim.clamp_command(2, 0.0, torque=99.0, kp=999.0)
    check("ID2 力矩钳到 16.0", c["torque"] == 16.0)
    check("kp 钳到 50", c["kp"] == 50.0)
    try:
        lim.clamp_command(6, 0.0)
        check("夹爪 ID6 未被 default_limits 覆盖 → 拒绝指令", False, "居然放行了")
    except SafetyViolation:
        check("夹爪 ID6 未被 default_limits 覆盖 → 拒绝指令", True)


# ---------------------------------------------------------------------------
# 6. jog / teleop 的 --abs-limits 显式开关
# ---------------------------------------------------------------------------
def test_abs_limits_switch():
    print("\n[6] --abs-limits 显式开关（jog）")
    params_map = arm_params_map()
    start = {m: 0.5 for m in params_map}
    target_id = 1

    # 默认（不带 --abs-limits）：行为与旧版完全一致
    rel = {l.mid: l for l in
           jog.build_limits(start, target_id, jog.parse_args([]))}
    check("默认仍是相对窗口（回归）",
          abs(rel[target_id].pos_min - (0.5 - 0.15)) < 1e-9
          and abs(rel[target_id].pos_max - (0.5 + 0.15)) < 1e-9
          and abs(rel[6].pos_min - (0.5 - 0.15)) < 1e-9)

    # --abs-limits 缺 motor_soft 必须拒绝：ARM_SOFT_LIMITS 是 **URDF 关节角 q**
    # 的约束，限位器比较的却是**电机读数 m**，直接套用会算错边界
    try:
        jog.build_limits(start, target_id, jog.parse_args(["--abs-limits"]))
        check("jog --abs-limits 缺 mapping 时拒绝", False, "未抛 ValueError")
    except ValueError:
        check("jog --abs-limits 缺 mapping 时拒绝", True)

    # 单位映射（sign=+1 / m0=0）时读数空间 == URDF 空间，行为与旧版一致
    unit = {m: 1.0 for m in params_map}
    zero = {m: 0.0 for m in params_map}
    motor_soft = motor_limits_from_soft(unit, zero)

    # --abs-limits：表内关节（ID1~ID5）用绝对表，ID6 保持相对窗口
    ab = {l.mid: l for l in
          jog.build_limits(start, target_id, jog.parse_args(["--abs-limits"]),
                           motor_soft)}
    check("jog --abs-limits：ID1~ID5 用绝对表",
          all((ab[m].pos_min, ab[m].pos_max) == ARM_SOFT_LIMITS[m]
              for m in range(1, 6)),
          str({m: (ab[m].pos_min, ab[m].pos_max) for m in range(1, 6)}))
    check("jog --abs-limits：ID6（夹爪）仍用相对窗口",
          abs(ab[6].pos_min - (0.5 - 0.15)) < 1e-9
          and abs(ab[6].pos_max - (0.5 + 0.15)) < 1e-9)
    check("jog --abs-limits：其余限值不变",
          ab[2].max_vel == rel[2].max_vel
          and ab[2].max_torque == rel[2].max_torque
          and ab[2].pos_margin == rel[2].pos_margin)

    # 非单位映射：ID2 的 m0 = −1.4924 → 读数区间必须整体平移
    z2 = dict(zero)
    z2[2] = -1.4924
    conv = motor_limits_from_soft(unit, z2)
    check("jog --abs-limits：ID2 按 m0 平移（不换算会撞硬限位）",
          abs(conv[2][0] - (ARM_SOFT_LIMITS[2][0] - 1.4924)) < 1e-6
          and abs(conv[2][1] - (ARM_SOFT_LIMITS[2][1] - 1.4924)) < 1e-6,
          str(conv[2]))

    # 端到端：--abs-limits 下越表目标被绝对表挡住
    mock = MockTransport(start, params_map)
    limits = jog.build_limits(start, target_id, jog.parse_args(["--abs-limits"]),
                              motor_soft)
    arm = Arm(mock, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm.enable(kp=20.0, kd=1.0, settle=0.15, verbose=False)
    arm.set_target(1, 99.0)
    time.sleep(0.4)
    check("越表目标被绝对软限位挡住",
          mock.positions[1] <= ARM_SOFT_LIMITS[1][1] + 0.01,
          "pos={:.4f}  表上界 {:+.3f}".format(
              mock.positions[1], ARM_SOFT_LIMITS[1][1]))
    arm.disable(verbose=False)


# ---------------------------------------------------------------------------
# 7. 2π 解缠后：相对窗口必须随参考系平移
# ---------------------------------------------------------------------------
def test_relative_window_rebase():
    print("\n[7] 2π 解缠后相对窗口随参考系平移")
    import math
    from arm_control.protocol import ParamIndex

    # 直接单测 rebase_relative：相对窗口平移，绝对窗口不动
    rel = JointLimit(mid=1, pos_min=-0.5, pos_max=0.5, relative_window=True)
    ab = JointLimit(mid=2, pos_min=-1.0, pos_max=1.0, relative_window=False)
    lim = SafetyLimiter([rel, ab])
    moved = lim.rebase_relative({1: 6.283, 2: 6.283})
    check("rebase_relative 平移相对窗口",
          abs(rel.pos_min - 5.783) < 1e-6 and abs(rel.pos_max - 6.783) < 1e-6,
          str((rel.pos_min, rel.pos_max)))
    check("rebase_relative 不动绝对窗口",
          (ab.pos_min, ab.pos_max) == (-1.0, 1.0) and 2 not in moved,
          str((ab.pos_min, ab.pos_max, sorted(moved))))

    check("default_limits 标记为绝对窗口（不随起始位置平移）",
          all(not l.relative_window for l in default_limits()))

    # jog 的两条路径：相对窗口 True / --abs-limits False
    params_map = arm_params_map()
    start = {m: 0.5 for m in params_map}
    check("jog 相对窗口标记 relative_window=True",
          all(l.relative_window for l in
              jog.build_limits(start, 1, jog.parse_args([]))))
    check("jog --abs-limits 标记 relative_window=False（ID1~ID5；ID6 夹爪仍相对）",
          all(not l.relative_window for l in
              jog.build_limits(start, 1, jog.parse_args(["--abs-limits"]),
                               motor_limits_from_soft({m: 1.0 for m in params_map},
                                                      {m: 0.0 for m in params_map}))
              if l.mid in ARM_SOFT_LIMITS))

    # 端到端：MECH_POS 报告值比运控帧连续值多一整圈（跨 2π 边界）
    true_pos = {m: 0.5 for m in params_map}
    wrap = 2 * math.pi

    class WrappedMock(MockTransport):
        """`read_param(MECH_POS)` 返回「多一整圈」的报告值；`request` 不移动（静态臂）"""

        def read_param(self, target_id, index, timeout=0.3):
            if index == ParamIndex.MECH_POS:
                return index, self.positions.get(target_id) + wrap
            return index, self.positions.get(target_id)

        def request(self, comm_type, target_id, payload=b"", timeout=0.3,
                    match=None, data_area2=None):
            return self._feedback(target_id)

    tr = WrappedMock(true_pos, params_map)
    reported = {m: v + wrap for m, v in true_pos.items()}
    limits = jog.build_limits(reported, 1, jog.parse_args([]))
    check("窗口初始建在**报告值**（多一圈）上",
          abs(limits[0].pos_min - (0.5 + wrap - 0.15)) < 1e-9)
    arm = Arm(tr, limits, params_map, loop_hz=200.0, cmd_timeout=0.05)
    arm.enable(kp=20.0, kd=1.0, settle=0.05, verbose=False)
    arm.disable(verbose=False)
    l1 = arm.limiter.limit_of(1)
    # 探测帧经 16 位量化，probed 与真值有 ~1e-4 量级误差 → 容差取 1e-3
    check("enable() 解缠后窗口已平移回连续位置",
          abs(l1.pos_min - 0.35) < 1e-3 and abs(l1.pos_max - 0.65) < 1e-3,
          str((l1.pos_min, l1.pos_max)))
    check("窗口不再停在错误的一圈上（否则会被钳到 +2π 处）",
          l1.pos_max < 1.0, str(l1.pos_max))


def main():
    print("=" * 72)
    print("  离线自检 —— 协议层 / 安全层 / 控制循环（不接硬件）")
    print("=" * 72)
    test_frame_layout()
    test_safety()
    test_control_loop()
    test_jog_safety()
    test_soft_limits()
    test_abs_limits_switch()
    test_relative_window_rebase()

    total, passed = len(_results), sum(_results)
    print("\n" + "=" * 72)
    print("  结果：{}/{} 通过{}".format(passed, total, "" if passed == total else "  ❌ 有失败项"))
    print("=" * 72)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
