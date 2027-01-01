# -*- coding: utf-8 -*-
"""
DeepArm 运动学（FK / IK）—— 与 lerobot 官方 `RobotKinematics` **同接口**的纯 NumPy 实现

为什么不用 placo / pinocchio
---------------------------
lerobot 0.6.1 的逆运动学处理器（`InverseKinematicsRLStep` / `EEReferenceAndDelta` /
`ForwardKinematicsJointsToEEObservation`）只依赖 `lerobot.model.RobotKinematics`
的两个方法：`forward_kinematics(q_deg) -> 4x4`、`inverse_kinematics(q_deg, T_des, …) -> q_deg`。
官方实现基于 **placo**，而 placo **没有任何 Windows 轮子**（PyPI 仅 macosx/manylinux）；
conda-forge 的 pinocchio 虽可替代，但本项目 lerobot 训练环境 `lerobot312` 的 numpy 是
**pip 装的**，conda 再装一份 numpy 会覆盖 `site-packages\\numpy` → 有 BLAS 崩溃风险
（项目既有硬约束）。

本臂的 URDF 只是一条 **5 转动副串联链 + 1 固定末端帧**（`first_joint`…`fifth_joint` +
`tool_tcp_joint`），FK 与雅可比可以十几行写完。于是这里**直接用 NumPy 实现**，
零额外依赖、零 conda 求解、零 pip/conda 混装风险。

坐标系与单位（**与官方严格一致**）
-----------------------------------
* `joint_pos_deg`：**URDF 关节角、单位「度」**（官方 `forward_kinematics` 内部
  `np.deg2rad`；so_follower 的 `use_degrees=True` 也是度）。
* 返回的 `T` 是 4x4 齐次矩阵，`T[:3,3]` = 工具点（`target_frame_name`，本机为
  `tool_tcp`）在 **base_link 世界系** 的位置（m），`T[:3,:3]` 为姿态。
* 关节按 **名字** 映射，与传入顺序无关；`joint_names` 里对 URDF 中不存在的名字
  （典型是 `"gripper"`，本 URDF 没有夹爪关节）**宽容跳过**，其值原样透传。

接口兼容性要点（对着 lerobot 源码逐条核对）
-------------------------------------------
* `forward_kinematics(joint_pos_deg)` —— 只用前 `len(joint_names)` 个分量，其余忽略。
* `inverse_kinematics(current_joint_pos, desired_ee_pose, position_weight=1.0,
  orientation_weight=0.01)` —— 返回数组长度 = `max(len(joint_names), len(current_joint_pos))`，
  模型关节填逆解结果、非模型关节（夹爪）**原样保留**（复刻 placo 版行为）。
* `InverseKinematicsRLStep` 会用 `motor_names` 的下标去索引返回值，因此
  **`joint_names` 的顺序必须 == `robot.bus.motors` 的键顺序**（调用方保证）。
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import NamedTuple

import numpy as np

__all__ = ["DeepArmKinematics", "KinematicsError", "IKResult", "CART_SOFT_MARGIN", "load_kinematics"]

URDF_PATH = str(Path(__file__).resolve().parent / "urdf" / "URDF_armv001_a3tip.urdf")
BASE_FRAME = "base_link"
TOOL_FRAME = "tool_tcp"
GRIPPER_TIP_FRAME = "gripper_tip"
GRIPPER_JOINT = "sim_gripper"
GRIPPER_SLIDE_JOINTS = ("gripper_left_slide", "gripper_right_slide")
GRIPPER_ROD_JOINTS = ("gripper_left_rod_joint", "gripper_right_rod_joint")
ARM_JOINT_NAMES = ("first_joint", "second_joint", "third_joint", "fourth_joint", "fifth_joint")


def load_kinematics(urdf_path=None):
    return _load_kinematics(os.path.abspath(urdf_path or URDF_PATH))


@lru_cache(maxsize=8)
def _load_kinematics(urdf_path):
    return DeepArmKinematics(urdf_path, target_frame_name=TOOL_FRAME, joint_names=ARM_JOINT_NAMES)

#: IK 软限位相对「实测机械全行程」两侧内缩的安全余量（rad）
#: —— 与 `arm_web.app.CART_SOFT_MARGIN` **逐字段一致**，改动须同步两侧。
CART_SOFT_MARGIN = 0.10


class KinematicsError(RuntimeError):
    """URDF 解析 / 运动学求解错误"""


class IKResult(NamedTuple):
    joint_positions_deg: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    converged: bool


# --------------------------------------------------------------------------
# 小的数学工具
# --------------------------------------------------------------------------
def _rpy_to_matrix(rpy) -> np.ndarray:
    """
    URDF `<origin rpy="r p y">` → 旋转矩阵。

    URDF 约定：`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`（对固定轴 xyz 依次转）。
    """
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rot_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """绕单位轴 `axis` 转 `angle`（Rodrigues 公式）"""
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0.0, -a[2], a[1]],
                  [a[2], 0.0, -a[0]],
                  [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    """
    旋转矩阵 → 旋转向量（axis*angle）。用于把 IK 的姿态误差写成 3 维残差。

    对 `theta -> pi` 的退化情形用对称矩阵最大特征值对应的特征向量兜底。
    """
    R = np.asarray(R, dtype=float)
    tr = float(np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    skew_axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(skew_axis))
    theta = math.atan2(0.5 * n, tr)
    if theta < 1e-8:
        return 0.5 * skew_axis
    if theta < math.pi - 1e-6:
        return (theta / n) * skew_axis
    # theta ≈ pi：R 对称，取 (R+I)/2 的最大特征向量为转轴
    A = 0.5 * (R + np.eye(3))
    w, V = np.linalg.eigh(A)
    axis = V[:, int(np.argmax(w))]
    # The symmetric part loses direction near pi; the skew still determines
    # the shortest rotation's sign except at an exact half turn.
    direction = float(axis @ skew_axis) if n > 1e-12 else axis[np.argmax(np.abs(axis))]
    if direction < 0:
        axis = -axis
    return theta * axis


def solve_dls(seed, bounds, evaluate, weights, *, damping, iterations, max_step, preserve_direction=False):
    """Iterate a bounded DLS task; evaluate returns error, Jacobian, rank and stop flag.

    The task owns acceptance and candidate priority. Check the seed and every
    updated candidate (including the last) before returning the best one.
    """
    lo, hi = (np.asarray(limit) for limit in bounds)
    q = np.clip(np.asarray(seed, dtype=float), lo, hi)
    weights = np.asarray(weights, dtype=float)
    best, best_rank = q.copy(), None
    for index in range(iterations + 1):
        error, jacobian, rank, done = evaluate(q)
        if best_rank is None or rank < best_rank:
            best, best_rank = q.copy(), rank
        if done:
            return q
        if index == iterations:
            break
        a = weights[:, None] * jacobian
        try:
            dq = a.T @ np.linalg.solve(a @ a.T + damping ** 2 * np.eye(weights.size), weights * error)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dq).all():
            break
        if preserve_direction:
            dq *= min(1., max_step / max(float(np.max(np.abs(dq))), 1e-9))
        else:
            dq = np.clip(dq, -max_step, max_step)
        next_q = np.clip(q + dq, lo, hi)
        if np.array_equal(next_q, q):
            break
        q = next_q
    return best


# --------------------------------------------------------------------------
# URDF 解析
# --------------------------------------------------------------------------
class _Joint:
    __slots__ = ("name", "kind", "xyz", "rpy", "axis", "lo", "hi", "parent", "child")

    def __init__(self, name, kind, xyz, rpy, axis, lo, hi, parent, child):
        self.name = name
        self.kind = kind            # "revolute" | "fixed" | ...
        self.xyz = np.asarray([float(v) for v in xyz], dtype=float)
        self.rpy = np.asarray([float(v) for v in rpy], dtype=float)
        self.axis = np.asarray([float(v) for v in axis], dtype=float)
        self.lo = lo                # URDF 限位（rad）；None 表示无
        self.hi = hi
        self.parent = parent
        self.child = child

    def origin_T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = _rpy_to_matrix(self.rpy)
        T[:3, 3] = self.xyz
        return T


def _parse_urdf(urdf_path: str):
    """返回 (joints_by_name, root_link)。只读 `origin / axis / limit / parent / child`。"""
    if not os.path.isfile(urdf_path):
        raise KinematicsError("URDF 不存在：{}".format(urdf_path))
    root = ET.parse(urdf_path).getroot()

    parents, children = set(), set()
    joints: dict[str, _Joint] = {}

    for j in root.findall("joint"):
        name = j.get("name")
        if not name or name in joints:
            raise KinematicsError("[URDF_JOINT] 关节名缺失或重复")
        kind = (j.get("type") or "").strip()
        o = j.find("origin")
        xyz = o.get("xyz", "0 0 0").split() if o is not None else ["0", "0", "0"]
        rpy = o.get("rpy", "0 0 0").split() if o is not None else ["0", "0", "0"]
        a = j.find("axis")
        axis = a.get("xyz", "0 0 1").split() if a is not None else ["0", "0", "1"]
        lim = j.find("limit")
        lo = hi = None
        if lim is not None and lim.get("lower") is not None:
            lo = float(lim.get("lower"))
            hi = float(lim.get("upper"))
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        parents.add(p)
        children.add(c)
        joints[name] = _Joint(name, kind, xyz, rpy, axis, lo, hi, p, c)

    roots = list(parents - children)
    if len(roots) != 1:
        raise KinematicsError("URDF 根 link 不唯一：{}".format(roots))
    return joints, roots[0]


# --------------------------------------------------------------------------
# 运动学
# --------------------------------------------------------------------------
class DeepArmKinematics:
    """
    lerobot `RobotKinematics` 的 DeepArm 纯 NumPy 版（接口同签名）。

    Args:
        urdf_path: URDF 路径
        target_frame_name: 工具坐标系所在的 **link** 名（本机 `"tool_tcp"`）
        joint_names: 参与运动学的关节名（**必须与 `robot.bus.motors` 键顺序一致**）；
                     None 时取 URDF 链上的全部转动关节名
        soft_limits: `{关节名: (lo, hi)}`（**rad，URDF 关节角空间**）逆解硬钳制用；
                     None 时用「实测机械全行程」（`protocol.ARM_MOTOR_LIMITS`，电机读数）
                     经 `sign_mapping.json` 的 sign/m0 换算到 q 空间、两侧各内缩
                     `CART_SOFT_MARGIN`（与 `arm_web.app.cart_soft_limits_from_motor`
                     同源同口径）；拿不到映射则退化为 URDF 自带限位
        damping: DLS 阻尼 λ
        max_iter: IK 迭代上限
        max_joint_step: 单次 IK 调用的每关节最大步长（rad）
        pos_tol / ori_tol: 收敛判据（m / rad）
    """

    #: 关节名（URDF 链顺序）→ 电机 ID 的规范对应（与 `gravity.DEFAULT_JOINT_MAP` 一致）。
    #: 用于把 `ARM_SOFT_LIMITS`（按电机 ID）换算到 URDF 关节名空间。
    _CHAIN_TO_MOTOR_ID = {"first_joint": 1, "second_joint": 2, "third_joint": 3,
                          "fourth_joint": 4, "fifth_joint": 5}

    def __init__(
        self,
        urdf_path: str,
        target_frame_name: str = "tool_tcp",
        joint_names=None,
        soft_limits=None,
        damping: float = 0.05,
        max_iter: int = 40,
        max_joint_step: float = 1.0,
        pos_tol: float = 1e-4,
        ori_tol: float = 1e-3,
    ):
        self.urdf_path = str(urdf_path)
        self.target_frame_name = str(target_frame_name)
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.max_joint_step = float(max_joint_step)
        self.pos_tol = float(pos_tol)
        self.ori_tol = float(ori_tol)
        if (self.max_iter < 1 or not all(math.isfinite(v) and v > 0 for v in
                                        (self.damping, self.max_joint_step, self.pos_tol, self.ori_tol))):
            raise KinematicsError("[IK_SETTINGS] 无效的迭代、阻尼或容差配置")

        joints, root_link = _parse_urdf(self.urdf_path)
        self.chain = self._build_chain(joints, root_link, self.target_frame_name)
        for joint in self.chain:
            if (joint.kind not in ("fixed", "revolute") or joint.xyz.shape != (3,) or joint.rpy.shape != (3,)
                    or joint.axis.shape != (3,) or not np.all(np.isfinite(np.r_[joint.xyz, joint.rpy, joint.axis]))
                    or (joint.kind == "revolute" and np.linalg.norm(joint.axis) < 1e-12)):
                raise KinematicsError(f"[URDF_JOINT] 目标链上的关节 {joint.name} 不受支持或参数无效")
        self._revolute = [j for j in self.chain if j.kind == "revolute"]
        if not self._revolute:
            raise KinematicsError("URDF 内 {} 链上没有转动关节".format(self.target_frame_name))

        self.joint_names = ([j.name for j in self._revolute] if joint_names is None
                            else list(joint_names))
        #: 关节名 → 链上转动关节下标
        self._chain_index = {j.name: i for i, j in enumerate(self._revolute)}
        if (len(set(self.joint_names)) != len(self.joint_names)
                or not self._chain_index.keys() <= set(self.joint_names)):
            raise KinematicsError("[JOINT_INPUT] 关节列表有重复或没有覆盖完整目标链")
        self.limits = self._resolve_limits(soft_limits)

    # ---- 构造辅助 ----
    @staticmethod
    def _build_chain(joints: dict, root_link: str, target_link: str) -> list:
        parents = {}
        for joint in joints.values():
            if joint.child in parents:
                raise KinematicsError(f"[URDF_JOINT] {joint.child} 有多个父关节")
            parents[joint.child] = joint
        chain, visited = [], set()
        cur = target_link
        while cur != root_link:
            if cur in visited:
                raise KinematicsError("URDF 关节链出现环")
            visited.add(cur)
            if cur not in parents:
                raise KinematicsError(
                    "从 {} 出发找不到通往 {} 的关节链（检查 URDF 拓扑）".format(
                        root_link, target_link))
            joint = parents[cur]
            chain.append(joint)
            cur = joint.parent
        return list(reversed(chain))

    def _resolve_limits(self, soft_limits) -> dict:
        """关节名 → (lo, hi)（rad，URDF 关节角空间）"""
        ranges = self._measured_limits_from_motor() if soft_limits is None else soft_limits
        out = {}
        for j in self._revolute:
            urdf_lo, urdf_hi = (j.lo, j.hi) if j.lo is not None and j.hi is not None else (-math.pi, math.pi)
            lo, hi = map(float, ranges.get(j.name, (urdf_lo, urdf_hi)))
            if not all(math.isfinite(v) for v in (lo, hi, urdf_lo, urdf_hi)):
                raise KinematicsError(f"[JOINT_LIMIT] {j.name} 的限位非有限")
            lo, hi = max(lo, urdf_lo), min(hi, urdf_hi)
            if lo >= hi:
                raise KinematicsError(f"[JOINT_LIMIT] {j.name} 的有效限位为空")
            out[j.name] = lo, hi
        return out

    def _measured_limits_from_motor(self) -> dict:
        """
        真机软限位 —— 与 `arm_web.app.cart_soft_limits_from_motor` **同源同口径**。

        * 源表 = `protocol.ARM_MOTOR_LIMITS`（**实测机械全行程**，电机读数空间）；
        * 换算 = `q = sign × (m − m0)`（`arm_control/sign_mapping.json`）；
        * 两侧各内缩 `CART_SOFT_MARGIN`（行程过窄时不内缩）。

        这样求解器软限位与 arm_web 真机限幅器**边界一致、量纲同源**，不会出现
        「求解器能规划到、真机到不了」或反之。**禁止使用 `ARM_SOFT_LIMITS`**
        （那是调试期保守初值表，与本机实测行程不一致）。
        """
        try:
            import json
            from .protocol import ARM_MOTOR_LIMITS
            with Path(__file__).with_name("sign_mapping.json").open(encoding="utf-8") as f:
                raw = json.load(f)
            sign = {int(k): float(v) for k, v in (raw.get("sign") or {}).items()}
            m0 = {int(k): float(v) for k, v in (raw.get("m0") or {}).items()}
        except Exception:  # noqa: BLE001 - 拿不到实测映射就退 URDF 限位
            return {}

        id_to_name = {mid: name for name, mid in self._CHAIN_TO_MOTOR_ID.items()}
        out = {}
        for mid, span in ARM_MOTOR_LIMITS.items():
            mid = int(mid)
            name = id_to_name.get(mid)
            if name is None or name not in self._chain_index:
                continue
            s = sign.get(mid)
            z = m0.get(mid)
            if s not in (-1., 1.) or z is None or not math.isfinite(z):
                continue
            qa = s * (float(span[0]) - z)
            qb = s * (float(span[1]) - z)
            lo, hi = (qa, qb) if qa <= qb else (qb, qa)
            if hi - lo > 2.0 * CART_SOFT_MARGIN:      # 行程太窄时不内缩
                lo, hi = lo + CART_SOFT_MARGIN, hi - CART_SOFT_MARGIN
            out[name] = (lo, hi)
        return out

    # ---- 内部换算 ----
    def _q_by_name(self, joint_pos_deg) -> dict:
        """取 `joint_names` 前段、按名字映射成 {链关节名: rad}"""
        q = np.asarray(joint_pos_deg, dtype=float)
        if q.ndim != 1 or not np.all(np.isfinite(q)):
            raise KinematicsError("[JOINT_INPUT] 关节反馈须为有限的一维数组")
        out = {}
        for i, name in enumerate(self.joint_names):
            if name in self._chain_index:
                if i >= q.size:
                    raise KinematicsError(f"[JOINT_INPUT] 缺少关节 {name}")
                out[name] = math.radians(float(q[i]))
        return out

    def _wrap(self, name: str, v: float) -> float:
        """把关节角平移到软限位区间最近的 ±2π 等价角（转动关节 2π 周期）"""
        span = self.limits.get(name)
        if span is None:
            return v
        lo, hi = span
        k0 = int(math.floor((v - lo) / (2.0 * math.pi)))
        for k in (k0, k0 + 1, k0 - 1):
            cand = v - k * 2.0 * math.pi
            if lo <= cand <= hi:
                return cand
        return v

    def _fk_chain(self, qmap: dict):
        """按链累乘，返回 (T_tool, [(关节, 关节在 q=0 时的世界变换)])"""
        T = np.eye(4)
        frames = []
        for j in self.chain:
            T0 = T @ j.origin_T()
            frames.append((j, T0.copy()))
            if j.kind == "revolute":
                R = np.eye(4)
                R[:3, :3] = _rot_axis(j.axis, qmap.get(j.name, 0.0))
                T = T0 @ R
            else:
                T = T0
        return T, frames

    @staticmethod
    def _jacobian_from(frames, p_tool, n_dof) -> np.ndarray:
        """
        世界系 6xNv 雅可比（列序 = `frames` 里转动关节的先后顺序）。

        列 = [ a × (p_tool − p_joint) ; a ]，a 为该关节转轴在世界系的单位向量
        —— 这正是 pinocchio `LOCAL_WORLD_ALIGNED` 的语义（线速度取工具点、
        角速度取世界系）。
        """
        J = np.zeros((6, n_dof))
        col = 0
        for j, T0 in frames:
            if j.kind != "revolute":
                continue
            a_world = T0[:3, :3] @ j.axis
            n = float(np.linalg.norm(a_world))
            if n < 1e-12:
                col += 1
                continue
            a_world = a_world / n
            J[:3, col] = np.cross(a_world, p_tool - T0[:3, 3])
            J[3:, col] = a_world
            col += 1
        return J

    # ---- 官方接口 ----
    def forward_kinematics(self, joint_pos_deg) -> np.ndarray:
        """URDF 关节角（度）→ tool 帧 4x4（base_link 世界系）"""
        T, _ = self._fk_chain(self._q_by_name(joint_pos_deg))
        return T

    def jacobian(self, joint_pos_deg) -> np.ndarray:
        """World-frame tool Jacobian ordered like joint_names; non-chain columns are zero."""
        T, frames = self._fk_chain(self._q_by_name(joint_pos_deg))
        chain_jac = self._jacobian_from(frames, T[:3, 3], len(self._revolute))
        jac = np.zeros((6, len(self.joint_names)))
        for i, name in enumerate(self.joint_names):
            if name in self._chain_index:
                jac[:, i] = chain_jac[:, self._chain_index[name]]
        return jac

    def link_transforms(self, joint_pos_deg) -> dict:
        """
        各**关节 child link** 在 base_link 世界系的 4x4 位姿（含关节转角）。

        返回 `{link_name: T}`；URDF 里 joint origin == child link origin，故
        `T[:3,3]` 即该关节的**世界坐标**（自碰撞检测、可视化等多处要用）。
        """
        qmap = self._q_by_name(joint_pos_deg)
        T = np.eye(4)
        out = {}
        for j in self.chain:
            T = T @ j.origin_T()
            if j.kind == "revolute":
                R = np.eye(4)
                R[:3, :3] = _rot_axis(j.axis, qmap.get(j.name, 0.0))
                T = T @ R
            out[j.child] = T.copy()
        return out

    def inverse_kinematics(self, current_joint_pos, desired_ee_pose, position_weight=1.0,
                           orientation_weight=None, *, position_tolerance=None, require_orientation=False):
        """Return only a solution meeting the requested tolerances; otherwise raise.

        Position is mandatory. Orientation is a soft objective unless
        ``require_orientation=True``; inspect both residuals via ``solve_ik``.
        """
        result = self.solve_ik(current_joint_pos, desired_ee_pose, position_weight, orientation_weight,
                               position_tolerance=position_tolerance, require_orientation=require_orientation)
        if not result.converged:
            raise KinematicsError(f"[IK_NOT_CONVERGED] 位置误差 {result.position_error_m:.5f} m，"
                                  f"姿态误差 {result.orientation_error_rad:.5f} rad")
        return result.joint_positions_deg

    def solve_ik(
        self,
        current_joint_pos,
        desired_ee_pose,
        position_weight: float = 1.0,
        orientation_weight: float | None = None,
        *, position_tolerance=None, require_orientation=False,
    ) -> IKResult:
        """
        阻尼最小二乘（DLS）迭代逆解。

        与官方 placo 版同样：**以 `current_joint_pos` 为初值**，返回长度 =
        `max(len(joint_names), len(current_joint_pos))` 的数组；模型关节填逆解结果，
        其余（如 `"gripper"`）**原样保留**。

        软姿态默认权重 0.01，严格姿态默认权重 0.5；可显式指定权重。
        """
        q_in = np.asarray(current_joint_pos, dtype=float)
        qmap = self._q_by_name(q_in)
        tolerance = self.pos_tol if position_tolerance is None else float(position_tolerance)
        if orientation_weight is None:
            orientation_weight = .5 if require_orientation else .01
        if (not math.isfinite(tolerance) or tolerance <= 0 or not math.isfinite(position_weight)
                or position_weight <= 0 or not math.isfinite(orientation_weight) or orientation_weight < 0):
            raise KinematicsError("[IK_SETTINGS] 位置容差或任务权重无效")
        # 用软限位区间内的等价角当迭代状态（避免多圈读数把限位判断搞乱）
        q = np.array([self._wrap(j.name, qmap.get(j.name, 0.0)) for j in self._revolute],
                     dtype=float)

        T_des = np.asarray(desired_ee_pose, dtype=float)
        if (T_des.shape != (4, 4) or not np.all(np.isfinite(T_des))
                or not np.allclose(T_des[3], (0., 0., 0., 1.), atol=1e-6, rtol=0)):
            raise KinematicsError("[IK_TARGET] 目标必须是有限的 4×4 齐次矩阵")
        p_des = T_des[:3, 3]
        R_des = T_des[:3, :3]
        if (not np.allclose(R_des.T @ R_des, np.eye(3), atol=1e-6, rtol=0)
                or abs(np.linalg.det(R_des) - 1) > 1e-6):
            raise KinematicsError("[IK_TARGET] 目标旋转矩阵不是有效的刚体旋转")

        w = [position_weight] * 3 + [orientation_weight] * 3
        lo = np.array([self.limits[j.name][0] for j in self._revolute])
        hi = np.array([self.limits[j.name][1] for j in self._revolute])

        def evaluate(q):
            qmap_it = {j.name: float(q[i]) for i, j in enumerate(self._revolute)}
            T, frames = self._fk_chain(qmap_it)
            e = np.empty(6)
            e[:3] = p_des - T[:3, 3]
            e[3:] = _rotvec_from_matrix(R_des @ T[:3, :3].T)

            pos = float(np.linalg.norm(e[:3]))
            ori = float(np.linalg.norm(e[3:]))
            pos_ok, ori_ok = pos <= tolerance, ori <= self.ori_tol
            if require_orientation:
                rank = (not (pos_ok and ori_ok), max(pos / tolerance, ori / self.ori_tol))
            elif pos_ok and orientation_weight > 0:
                rank = (False, ori, pos)
            else:
                rank = (not pos_ok, pos, ori)
            J = self._jacobian_from(frames, T[:3, 3], len(self._revolute))
            return e, J, rank, pos_ok and (ori_ok or orientation_weight == 0 and not require_orientation)

        q = solve_dls(q, (lo, hi), evaluate, w, damping=self.damping,
                      iterations=self.max_iter, max_step=self.max_joint_step)

        # ---- 组装输出：模型关节填解，其余沿用输入 ----
        n_out = max(len(self.joint_names), q_in.size)
        out = np.zeros(n_out, dtype=float)
        out[: q_in.size] = q_in
        for i, name in enumerate(self.joint_names):
            if i >= n_out:
                break
            ci = self._chain_index.get(name)
            if ci is not None:
                out[i] = math.degrees(float(q[ci]))
        final = self.forward_kinematics(out)
        position_error = float(np.linalg.norm(final[:3, 3] - p_des))
        orientation_error = float(np.linalg.norm(_rotvec_from_matrix(R_des @ final[:3, :3].T)))
        return IKResult(out, position_error, orientation_error,
                        position_error <= tolerance and (not require_orientation or orientation_error <= self.ori_tol))

    # ---- 诊断 ----
    def info(self) -> str:
        return ("DeepArmKinematics(NumPy)：URDF={} tool={} 链={} "
                "限位(rad)={} damping={}").format(
            os.path.basename(self.urdf_path), self.target_frame_name,
            [j.name for j in self._revolute],
            {k: (round(v[0], 3), round(v[1], 3)) for k, v in self.limits.items()},
            self.damping)
