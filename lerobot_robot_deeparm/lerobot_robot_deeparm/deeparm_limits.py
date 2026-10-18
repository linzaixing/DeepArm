# -*- coding: utf-8 -*-
"""
DeepArm RL 侧关节限值 —— 与 arm_web 限幅器**同源**

为什么需要单独这一份
--------------------
RL 适配器运行在**独立进程 / 独立 conda 环境**（`lerobot311`），不能 import
`arm_web.app`（会拖入 FastAPI / uvicorn / 相机线程，且串口属主必须是 arm_web）。
但动作边界必须与 arm_web 内 `SafetyLimiter` 的限值**逐字段一致**，否则策略
「以为发出去的动作」会在服务端被静默钳制 → 破坏 off-policy 假设。

因此这里直接从**唯一真源** [protocol.ARM_MOTOR_LIMITS](file:///f:/vibe_coding/DeepArm/arm_control/protocol.py)
（电机读数空间，零位未标定也可用）重建 `JointLimit`，对齐
`arm_web.app.build_measured_limits()` 的每一处口径：

  * 绝对限位（`relative_window=False`），不随使能位姿平移；
  * 夹爪 ID6 单圈行程（`multi_turn=False`），不参与 2π 平移；
  * 夹爪 ID6 增量/速度 ×4 提速（2026-10-11 用户要求）；
  * `max_torque` ← `protocol.max_torque_of()`。

坐标系
------
`JointLimit` 部分是**电机读数**（= Type 2 反馈 `position_rad` = 网页「实测角」），与
`arm_web` 的 `snapshot()` 里 `pos` / `target` / `lo` / `hi` **同一坐标系**，
**完全不涉及 m0 / sign 换算**。

本文件另附**电机读数（rad）↔ URDF 关节角（度）**的换算器 `JointUnits`：Route B
（官方 HIL-SERL，笛卡尔动作 + IK）要求 `robot.bus` 的 `.pos` 是 **URDF 关节角（度）**，
硬件侧仍是电机读数，因此两侧必须用**同一张** `sign_mapping.json` 的 sign/m0 成对换回。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# 本文件路径：<repo>/lerobot_robot_deeparm/lerobot_robot_deeparm/deeparm_limits.py
# parents[0] = 包目录，parents[1] = 插件工程目录，parents[2] = 仓库根
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arm_control.protocol import ARM_MOTOR_LIMITS, max_torque_of  # noqa: E402
from arm_control.safety import JointLimit  # noqa: E402

from .deeparm_kinematics import CART_SOFT_MARGIN  # noqa: E402

# --------------------------------------------------------------------------
# 常量（与 arm_web.app 保持一致，改动须同步两侧）
# --------------------------------------------------------------------------
ARM_IDS = (1, 2, 3, 4, 5)
GRIPPER_ID = 6

#: 单帧目标最大增量（rad/帧）—— 与 arm_web.app.DEFAULT_MAX_STEP 一致
DEFAULT_MAX_STEP = 0.02
#: 速度上限（rad/s）—— 与 arm_web.app.DEFAULT_MAX_VEL 一致
DEFAULT_MAX_VEL = 0.5
#: 增益上限 —— 与 arm_web.app.DEFAULT_KP_MAX / DEFAULT_KD_MAX 一致
DEFAULT_KP_MAX = 60.0
DEFAULT_KD_MAX = 5.0
#: 未知关节的力矩兜底 —— 与 arm_web.app.DEFAULT_MAX_TORQUE 一致
DEFAULT_MAX_TORQUE = 3.0
#: 夹爪提速倍率 —— 与 arm_web.app.build_measured_limits 一致
GRIPPER_SPEEDUP = 4.0


def build_rl_limits(ids=None) -> list:
    """
    用 `protocol.ARM_MOTOR_LIMITS` 构造 RL 侧 `JointLimit` 列表。

    与 `arm_web.app.build_measured_limits()` **逐字段等价**（同一张表、同一批
    默认量），保证 RL 侧算出的动作边界 == 服务端限幅器边界。

    Args:
        ids: 关节 ID 序列；默认全 6 个（ID1~ID5 + 夹爪 ID6）

    Returns:
        `JointLimit` 列表（顺序按 ids）
    """
    seq = [int(m) for m in (ids if ids is not None else sorted(ARM_MOTOR_LIMITS))]
    out = []
    for mid in seq:
        span = ARM_MOTOR_LIMITS.get(mid)
        if span is None:
            raise KeyError("关节 ID{} 不在 ARM_MOTOR_LIMITS 内".format(mid))
        is_gripper = (mid == GRIPPER_ID)
        speed = GRIPPER_SPEEDUP if is_gripper else 1.0
        out.append(JointLimit(
            mid=mid,
            name="ID{}".format(mid),
            pos_min=float(span[0]),
            pos_max=float(span[1]),
            max_step=DEFAULT_MAX_STEP * speed,      # 夹爪 0.08
            max_vel=DEFAULT_MAX_VEL * speed,        # 夹爪 2.0 rad/s
            max_torque=max_torque_of(mid, DEFAULT_MAX_TORQUE),
            kp_max=DEFAULT_KP_MAX,
            kd_max=DEFAULT_KD_MAX,
            pos_margin=0.05,
            relative_window=False,                  # 绝对限位，不平移
            multi_turn=not is_gripper,              # 夹爪单圈行程
        ))
    return out


def rl_bounds(ids=None) -> dict:
    """返回 ``{mid: (lo, hi)}``（电机读数空间）—— RL 动作的绝对活动空间。"""
    return {lim.mid: (lim.pos_min, lim.pos_max) for lim in build_rl_limits(ids)}


def max_delta_of(ids=None) -> dict:
    """返回 ``{mid: max_step}``（rad/帧）—— RL 单步动作幅值的硬上界。"""
    return {lim.mid: lim.max_step for lim in build_rl_limits(ids)}


def clip_to_bounds(value: float, span) -> float:
    """把 `value` 夹到 ``(lo, hi)`` 内。"""
    lo, hi = float(span[0]), float(span[1])
    return lo if value < lo else (hi if value > hi else float(value))


# --------------------------------------------------------------------------
# 关节名 ↔ 电机 ID，及「电机读数(rad) ↔ URDF 关节角(度)」换算
# --------------------------------------------------------------------------
#: URDF 链上的 5 个转动关节名（顺序 = 从 base 到 tool 的串联顺序）
CHAIN_JOINT_NAMES = ("first_joint", "second_joint", "third_joint", "fourth_joint", "fifth_joint")
#: URDF 关节名 → 电机 ID（与 `deeparm_kinematics._CHAIN_TO_MOTOR_ID` 同源）
CHAIN_TO_MOTOR_ID = {name: i + 1 for i, name in enumerate(CHAIN_JOINT_NAMES)}
#: 夹爪在 `robot.bus.motors` 里的键名 —— **必须是字面量 "gripper"**
#: （lerobot 的 `compute_forward_kinematics_joints_to_ee` / `GripperPenaltyProcessorStep`
#:  都硬编码 `"gripper.pos"`；`GripperVelocityToJoint` 也按 `name != "gripper"` 分支）
GRIPPER_JOINT_NAME = "gripper"
#: `robot.bus.motors` 的键顺序（= HIL-SERL 的动作/观测张量维度顺序）
JOINT_NAMES = (*CHAIN_JOINT_NAMES, GRIPPER_JOINT_NAME)
#: 与 bus 键顺序一一对应的电机 ID
JOINT_MOTOR_IDS = tuple(CHAIN_TO_MOTOR_ID.get(n, GRIPPER_ID) for n in JOINT_NAMES)

#: `arm_control/sign_mapping.json`（sign / m0 的唯一真源）
SIGN_MAPPING_PATH = _REPO_ROOT / "arm_control" / "sign_mapping.json"


def load_sign_mapping(path=None):
    """读 `sign_mapping.json` → ``(sign: {mid: ±1}, m0: {mid: rad})``（按电机 ID 索引）。"""
    p = Path(path) if path is not None else SIGN_MAPPING_PATH
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    sign = {int(k): float(v) for k, v in (raw.get("sign") or {}).items()}
    m0 = {int(k): float(v) for k, v in (raw.get("m0") or {}).items()}
    if not sign or not m0:
        raise ValueError("sign_mapping.json 缺少 sign/m0 字段：{}".format(p))
    return sign, m0


class JointUnits:
    """
    电机读数（rad） ↔ URDF 关节角（**度**）换算，与 arm_web 真机限位**同源**。

    * 臂关节（ID1~ID5）：``q_urdf = sign × (m_motor − m0)``，返回**度**；
    * 夹爪（ID6）：URDF 里没有夹爪关节，故 `.pos` 直接取电机读数换算的度
      （lerobot 侧不参与 FK/IK，只被 `GripperVelocityToJoint` 积分、被
      `GripperPenaltyProcessorStep` 用 `max_gripper_pos` 归一化），
      方向与 `m_gripper` 同向、量纲为度，与 `max_gripper_pos` 自洽即可。

    两侧必须用**同一张 sign/m0 成对换回**，否则 FK/IK 不再互逆（见项目记忆）。
    """

    def __init__(self, path=None):
        self.sign, self.m0 = load_sign_mapping(path)

    def to_deg(self, name: str, m_rad: float) -> float:
        """电机读数（rad）→ `.pos`（URDF 关节角，度）。"""
        mid = CHAIN_TO_MOTOR_ID.get(name)
        if mid is None:
            return math.degrees(float(m_rad))
        return math.degrees(self.sign[mid] * (float(m_rad) - self.m0[mid]))

    def to_motor(self, name: str, q_deg: float) -> float:
        """`.pos`（URDF 关节角，度）→ 电机目标读数（rad）。"""
        mid = CHAIN_TO_MOTOR_ID.get(name)
        if mid is None:
            return math.radians(float(q_deg))
        return self.m0[mid] + self.sign[mid] * math.radians(float(q_deg))


def urdf_soft_limits_deg(units: "JointUnits | None" = None,
                         margin_rad: float = CART_SOFT_MARGIN) -> dict:
    """
    ``{关节名: (lo_deg, hi_deg)}`` —— IK 求解器软限位（**度**，URDF 关节角空间）。

    与 `DeepArmKinematics._measured_limits_from_motor` **逐字段同源同口径**：
    源表 = `ARM_MOTOR_LIMITS`（实测机械全行程，电机读数）经 sign/m0 换算，两侧各内缩
    `margin_rad`（行程过窄时不内缩）。**禁止**改用 `ARM_SOFT_LIMITS`（调试期保守表）。
    """
    units = units or JointUnits()
    out = {}
    for name, mid in CHAIN_TO_MOTOR_ID.items():
        span = ARM_MOTOR_LIMITS.get(mid)
        s, z = units.sign.get(mid), units.m0.get(mid)
        if span is None or s is None or z is None:
            continue
        qa = s * (float(span[0]) - z)
        qb = s * (float(span[1]) - z)
        lo, hi = (qa, qb) if qa <= qb else (qb, qa)
        if hi - lo > 2.0 * margin_rad:
            lo, hi = lo + margin_rad, hi - margin_rad
        out[name] = (math.degrees(lo), math.degrees(hi))

    # 夹爪（ID6）：`.pos` = 电机读数换算的**度**，故限位 = 单圈行程换算成度再内缩。
    span = ARM_MOTOR_LIMITS.get(GRIPPER_ID)
    if span is not None:
        lo, hi = float(span[0]), float(span[1])
        if hi - lo > 2.0 * margin_rad:
            lo, hi = lo + margin_rad, hi - margin_rad
        out[GRIPPER_JOINT_NAME] = (math.degrees(lo), math.degrees(hi))
    return out


if __name__ == "__main__":  # 直接运行本文件时打印几张表，便于人工核对
    for lim in build_rl_limits():
        print("ID{}  行程 [{:.3f}, {:.3f}]  max_step={:.3f}  max_vel={:.2f}"
              "  max_torque={:.2f}".format(
                  lim.mid, lim.pos_min, lim.pos_max,
                  lim.max_step, lim.max_vel, lim.max_torque))
    print("---")
    print("bus 键序 = {}".format(list(JOINT_NAMES)))
    print("电机 ID  = {}".format(list(JOINT_MOTOR_IDS)))
    for name, (lo, hi) in urdf_soft_limits_deg().items():
        print("{}  软限位 [{:.2f}, {:.2f}] deg".format(name, lo, hi))
