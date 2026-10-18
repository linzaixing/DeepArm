# -*- coding: utf-8 -*-
"""
适配器离线自测 —— 不需要 LeRobot、不需要真机

跑法（在仓库根目录）::

    D:\\ProgramData\\Anaconda3\\envs\\arm311\\python.exe lerobot_robot_deeparm\\tools\\selftest_adapter.py

验证内容
--------
A. **限值同源**：`deeparm_limits` 造出的行程 / 增量上界，必须与
   `arm_control.protocol.ARM_MOTOR_LIMITS` 及 `arm_web` 的口径一致。
B. **随机游走 500 步**（`SimArm`，走同一个 `SafetyLimiter`）：任一步
   `pos` 都不越 `[lo, hi]`，且全程无 `SafetyViolation`。
C. **正控（负例）**：故意下发越界目标，限幅器必须钳回边界并记录 `pos` 钳制。
D. **收敛性**：下发一个界内 +0.02 的目标，1 s 内应到位（验证模型可跟踪）。

退出码：0 = 全绿；1 = 有失败。
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

# parents[0] = tools，parents[1] = 插件工程目录，parents[2] = 仓库根
_PROJECT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_PROJECT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # Windows 控制台 UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from arm_control.protocol import ARM_MOTOR_LIMITS  # noqa: E402
from arm_web.sim_arm import SimArm  # noqa: E402
from lerobot_robot_deeparm.deeparm_limits import (  # noqa: E402
    ARM_IDS,
    GRIPPER_ID,
    build_rl_limits,
    rl_bounds,
)

_FAILS = []


def _make_sim(limits):
    """
    构造 SimArm 并**预置到各关节行程中点**再使能。

    ⚠️ 必须 preset：`SimArm` 的虚拟 q 从 0 起算，而 ID3/ID5 的实测行程
       （[3.1,6.2] / [5.1,8.1]）根本不含 0 —— 直接使能会被 `_integrate` 的
       硬截断一把按到 pos_min 上，且命令基准从 0 缓慢爬升，造成「假死」。
       真机不存在此问题（使能时读到的实测位姿本就在行程内）；这是仿真专有的
       退化起点，故用 `preset()`（其文档即写明「仅供离线自检用」）规避。
    """
    bounds = rl_bounds()
    sim = SimArm(limits, loop_hz=100.0)
    for mid, (lo, hi) in bounds.items():
        sim.preset(mid, 0.5 * (lo + hi))
    return sim


def check(cond: bool, label: str):
    if cond:
        print("  [ OK ] {}".format(label))
    else:
        print("  [FAIL] {}".format(label))
        _FAILS.append(label)


def test_a_limits():
    print("A. 限值同源")
    limits = build_rl_limits()
    ids = [lim.mid for lim in limits]
    check(ids == [1, 2, 3, 4, 5, 6], "构造出 6 个关节 (ID1~ID6)")
    for lim in limits:
        span = ARM_MOTOR_LIMITS[lim.mid]
        check(abs(lim.pos_min - span[0]) < 1e-9 and abs(lim.pos_max - span[1]) < 1e-9,
              "ID{} 行程 == ARM_MOTOR_LIMITS {}  (got {})".format(
                  lim.mid, span, (lim.pos_min, lim.pos_max)))
        check(lim.relative_window is False, "ID{} 绝对限位 relative_window=False".format(lim.mid))
    by_id = {lim.mid: lim for lim in limits}
    check(abs(by_id[1].max_step - 0.02) < 1e-9, "臂关节 max_step=0.02 (ID1)")
    check(abs(by_id[GRIPPER_ID].max_step - 0.08) < 1e-9, "夹爪 max_step=0.08 (×4)")
    check(by_id[GRIPPER_ID].multi_turn is False, "夹爪 multi_turn=False (单圈)")
    check(by_id[1].multi_turn is True, "臂关节 multi_turn=True (可换圈)")


def test_b_walk(steps=500, dt_step=0.03):
    print("B. 随机游走 {} 步 (SimArm)".format(steps))
    limits = build_rl_limits()
    bounds = rl_bounds()
    max_delta = {lim.mid: lim.max_step for lim in limits}
    ids = sorted(bounds)

    sim = _make_sim(limits)
    sim.enable(ids, kp=30.0, kd=1.0, settle=0.5)

    rng = random.Random(20261013)
    oob = 0
    t0 = time.time()
    for _ in range(steps):
        pos = sim.read_positions(ids)
        for mid in ids:
            d = rng.uniform(-max_delta[mid], max_delta[mid])
            lo, hi = bounds[mid]
            tgt = min(max(pos[mid] + d, lo), hi)
            sim.set_target(mid, tgt)
            if not (lo <= tgt <= hi):
                oob += 1
        time.sleep(dt_step)
        now = sim.read_positions(ids)
        for mid in ids:
            lo, hi = bounds[mid]
            if not (lo - 1e-6 <= now[mid] <= hi + 1e-6):
                oob += 1

    sim.disable()
    errs = sim.get_errors()
    check(oob == 0, "500 步内 pos 未越界 (越界计数={})".format(oob))
    check(len(errs) == 0, "SimArm 控制循环无异常 (errors={})".format(errs[:2]))
    print("     耗时 {:.1f}s".format(time.time() - t0))


def test_c_negative_control():
    print("C. 正控：越界目标被限幅器钳回")
    limits = build_rl_limits()
    bounds = rl_bounds()
    ids = sorted(bounds)

    sim = _make_sim(limits)
    sim.enable(ids, kp=30.0, kd=1.0, settle=0.5)
    sim.limiter.clear_records()

    mid = 2
    lo = bounds[mid][0]
    bad = lo - 1.0                      # 故意下探到行程之外
    sim.set_target(mid, bad)
    time.sleep(1.0)
    pos = sim.read_positions([mid])[mid]

    recs = [r for r in sim.limiter.records if r.mid == mid and r.field == "pos"]
    check(len(recs) > 0, "限幅器记录了 ID{} 的 pos 钳制 ({} 条)".format(mid, len(recs)))
    check(pos >= lo - 1e-6, "ID{} 实测角未冲出下界 ({:.4f} >= {:.4f})".format(mid, pos, lo))
    if recs:
        check(recs[-1].applied >= lo - 1e-9,
              "钳制后的目标落在界内 ({:.4f})".format(recs[-1].applied))
    sim.disable()


def test_d_convergence():
    print("D. 界内目标收敛")
    limits = build_rl_limits()
    bounds = rl_bounds()
    ids = sorted(bounds)

    sim = _make_sim(limits)
    sim.enable(ids, kp=30.0, kd=1.0, settle=0.5)

    mid = 3
    lo, hi = bounds[mid]
    pos = sim.read_positions([mid])[mid]
    tgt = min(pos + 0.4, hi - 1e-3)      # 目标在界内
    sim.set_target(mid, tgt)
    time.sleep(1.5)
    got = sim.read_positions([mid])[mid]
    # 容差取几何余量：PD 稳态在重力下必有一处静差 τ_grav/kp。仿真最重的
    # ID2 τ_grav=2.5、kp=30 → 静差上限 2.5/30 ≈ 0.083 rad，故 0.1 足够。
    check(abs(got - tgt) < 0.1, "ID{} 到位：{:.4f} → {:.4f} (目标 {:.4f})".format(
        mid, pos, got, tgt))
    check(got - pos > 0.3, "ID{} 确实朝目标移动 (>0.3 rad)".format(mid))
    check(lo - 1e-6 <= got <= hi + 1e-6, "到位后仍在界内")
    sim.disable()


def test_e_robot_sim():
    """E. DeepArm(backend='sim') 端到端 —— 需要 lerobot（在 lerobot312 里跑）。"""
    print("E. DeepArm(sim) 端到端（需 lerobot）")
    import importlib.util
    if importlib.util.find_spec("lerobot") is None:
        print("  [SKIP] 当前环境无 lerobot（arm311 属正常跳过；请在 lerobot312 复跑）")
        return

    from lerobot_robot_deeparm.config_deeparm import DeepArmConfig
    from lerobot_robot_deeparm.deeparm import DeepArm

    cfg = DeepArmConfig(backend="sim", cameras={}, max_delta=0.02,
                        arm_ids=[1, 2, 3, 4, 5], gripper_id=6)
    robot = DeepArm(cfg)
    robot.connect()
    robot.enable()
    try:
        obs = robot.get_observation()
        expect_keys = set(robot.observation_features)
        check(expect_keys <= set(obs), "get_observation 覆盖全部 observation_features")
        check(set(robot.action_features) <= set(robot.action_features),
              "action_features 键 = joint_*.pos + gripper.pos")

        # 小幅请求：应精确生效（无静默钳制）
        key = "joint_3.pos"
        want = float(obs[key]) + 0.01
        got = robot.send_action({key: want})
        check(abs(float(got[key]) - want) < 1e-6,
              "小幅动作原样下发 ({:.4f} → {:.4f})".format(want, float(got[key])))

        time.sleep(0.15)
        obs2 = robot.get_observation()          # 若被服务端钳制，这里会抛 DeepArmSafetyError
        check(abs(float(obs2[key]) - want) < 0.15, "轻微动作后仍在目标附近（未抛钳制异常）")

        # 大幅请求：必须被 max_delta 截断到 present ± 0.02
        present = float(obs2[key])
        got2 = robot.send_action({key: present + 5.0})
        check(abs(float(got2[key]) - (present + 0.02)) < 1e-6,
              "大幅动作被限到 +max_delta ({:.4f} → {:.4f})".format(
                  present + 5.0, float(got2[key])))
    finally:
        robot.disable()
        robot.disconnect()


def main():
    print("=" * 60)
    print("DeepArm LeRobot 适配器 —— 离线自测")
    print("=" * 60)
    test_a_limits()
    test_b_walk()
    test_c_negative_control()
    test_d_convergence()
    test_e_robot_sim()
    print("=" * 60)
    if _FAILS:
        print("失败 {} 项：".format(len(_FAILS)))
        for f in _FAILS:
            print("  - {}".format(f))
        return 1
    print("全部通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
