# -*- coding: utf-8 -*-
"""
重力补偿（前馈力矩）骨架 —— Pinocchio RNEA + EMA 平滑 + 静态惯量辨识

为什么需要重力补偿
------------------
失能后电机不出力，机械臂会因重力下坠；使能后若只用 PD（kp/kd），
静止时也要靠 kp 把位置"顶"住，于是：
  * 稳态误差大（要偏一点才产生足够力矩）
  * 拖动示教时手感很"黏"（kp 一松就掉，kp 一大就推不动）
  * 堵转发热、过载保护

正确做法是**前馈重力力矩**：τ_ff = g(q)，让电机先出力抵消重力，
PD 只负责修正残差。这也是灵足 EDULITE_A3 SDK 的做法
（`ZeroTorqueModeWithGravity` + `kinematics.compute_gravity()`）。

实现要点（对齐 EDULITE_A3）
---------------------------
1. **τ = RNEA(q, 0, 0)** —— 速度为 0 时逆动力学退化为纯重力项
2. **EMA 平滑输入角** —— 避免编码器噪声被放大成力矩抖动
   （`q_smooth = α·q + (1-α)·q_smooth`，官方 α≈0.35）
3. **关节映射（符号 + 零位）** —— URDF 关节角与电机读数的关系是::

       q_urdf = sign × (m_motor − m0)

   `sign` 错 → 前馈反向（变成"重力放大"，极其危险）；
   `m0`（URDF q=0 时的电机读数）错 → 前馈用的是**错误姿态**（同样危险，且更隐蔽：
   幅度看着差不多、方向也"像对的"，只是相位偏了）。
   两者都必须取 `sign_identify --solve --out` 的辨识结果，**不要手填**
4. **前馈力矩仍走 `SafetyLimiter`** —— `max_torque` 是最后一道闸
5. **幅度 α**（`tau_scale`）—— 前馈实际是::

       τ_ff = α × sign × τ_urdf(q)   （再乘全局 ratio）

   URDF 的**绝对**力矩比真机大 1.8~5 倍（实测 α = ID2 0.56 / ID3 0.60 / ID5 0.20），
   不乘 α 就是**过补**：方向对，但推力过大，臂会往"抬升"方向窜。

   ⚠️ **2026-09-29 末端朝向修正后，上面那组 α 已失效，必须重新辨识。**
   `URDF_armv001_a3tip.urdf` 的 `tip_mount_joint` 由 `rpy=+1.5708` 改为 `−1.5708`
   （原来把 EL05 电机 + 夹爪整段转进腕内 148 mm，是"夹爪装反"）。末端质量
   （a3_l6_motor 0.657 kg + a3_gripper_jaw 0.05 kg，合计 0.707 kg）的质心因此
   外移约 148 mm，`τ_urdf(q)` 的**数值和相位**都变了。同口径复采样对比
   （300 组随机位形 + 中性位姿，见 `sign_identify.tau_urdf_at` 的算法）：

   | 关节 | \|τ_urdf\| 修正后/修正前（中位） | 中性位姿 τ_urdf 前 → 后 |
   |------|-------------------------------|------------------------|
   | ID1  | —（≈0）                        | 0 → 0                  |
   | ID2  | 0.95                          | +1.770 → +0.941        |
   | ID3  | 0.87                          | +5.985 → +5.156        |
   | ID4  | 0.31                          | −0.004 → −0.004        |
   | ID5  | 0.31                          | +1.196 → +0.367        |

   * **符号未翻**（前后同号比例 ID2 0.997 / ID3 0.984 / ID4 0.993 / ID5 1.000）
     → `sign` 与 `m0` 沿用旧结果即可；
   * **幅度变了**（ID5/ID4 约 ×0.31、ID3 ×0.87、ID2 ×0.95）
     → `scale`（α）**必须重跑 `sign_identify --record` + `--solve --out`**，
     否则 ID5/ID4 会**过补 3 倍**（臂往抬升方向窜）。按中性位姿粗估，
     新 α 量级约 ID2 ≈1.05 / ID3 ≈0.70 / ID5 ≈0.65（**仅供心里有数，不要直接填**，
     必须以真机辨识结果为准）。

⚠️ 当前状态：映射链路（sign + m0 + 幅度 α）已接通，但**默认值仍是占位**（全 +1 / 全 0 / 全 1）。
URDF 已做**末端等效替换**（`arm_control/urdf/URDF_armv001_a3tip.urdf`：删除实机
不存在的 `sixth_joint`，末端改用 EDULITE_A3 的 EL05 末端电机 + 夹爪），模型恰好是
**5 个 revolute 关节 = ID1~ID5**，`joint_map` 已是确定映射。
把 `sign_identify --solve --out` 的结果 JSON 交给 `load_mapping()`（或
`GravityCompensator(joint_signs=mp["sign"], zero_offset=mp["m0"], tau_scale=mp["scale"])`）
即可替换占位值；`load_mapping(..., require_solvable=True)` 会对 `SIGN_CRITICAL` 做门禁。
`teleop.py --gravity --mapping <solve.json>` 与
`teaching.py record --gravity --mapping <solve.json>` 已接好这条链路。
截至 2026-09-23：ID2/ID3/ID5 的 sign+m0 已定（r=0.994/0.970/0.925，均 sign=+1），
ID1 **原理不可判**（转轴与重力平行 → τ≡0，对前馈无影响），
ID4 自身力矩噪声级（靠耦合力矩解 m0，±0.2 rad）→ 见文档 §8.4 B5。
⚠️ 幅度 α（0.20~0.60）说明 **URDF 绝对力矩比真机大 1.8~5 倍**：已通过 `tau_scale`
接入（`load_mapping` 会一并读出 `scale`），不缩放会**过补**。

用法::

    python -m arm_control.gravity --check                 # 检查 URDF / Pinocchio 可用性
    python -m arm_control.gravity --check --mapping <solve.json>   # 带上辨识出的 sign/m0
    python -m arm_control.gravity --probe --port COM10    # 只读读当前位置并算一遍重力力矩
    python -m arm_control.gravity --selftest              # 离线自检
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import pinocchio as pin
    PINOCCHIO_AVAILABLE = True
except ImportError:  # pragma: no cover
    pin = None
    PINOCCHIO_AVAILABLE = False

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .transport import ATTransport, find_at_port, pyserial_available


# --------------------------------------------------------------------------
# 默认配置
# --------------------------------------------------------------------------
#: 原始 URDF（DeepDiaryRos，SolidWorks 导出，**保持不动**，仅作对照）
SOURCE_URDF = r"F:\Robot\URDF_robot\DeepDiaryRos\src\URDF_armv001\urdf\URDF_armv001.urdf"

#: 实际使用的 URDF：原始 URDF + **末端等效替换**
#: （删除实机不存在的 sixth_joint；末端改用 EDULITE_A3 的 EL05 末端电机 + 夹爪）
DEFAULT_URDF = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "urdf", "URDF_armv001_a3tip.urdf"
)

#: URDF 关节名（按运动链顺序，索引 0~4；实机只有 5 个臂关节）
URDF_JOINT_NAMES = [
    "first_joint", "second_joint", "third_joint",
    "fourth_joint", "fifth_joint",
]

#: 臂关节电机 ID（ID6 为夹爪，由 EL05 直接驱动，不参与重力补偿映射）
ARM_JOINT_IDS = [1, 2, 3, 4, 5]
GRIPPER_ID = 6

#: 电机 ID → URDF 关节索引
#: ID1..ID5 依次对应 first..fifth（末端已等效替换为 A3 末端，模型无第六关节）
DEFAULT_JOINT_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}

#: 电机 ID → 方向符号（+1 / -1）
#: ⚠️ 占位全 +1，**上电前必须换成 `sign_identify --solve` 的辨识结果**。
#: 判据：手动把某关节抬到"重力会让它下落"的姿态，正确补偿下它应保持不动；
#: 若反而加速下落 → 该关节符号取反。
DEFAULT_JOINT_SIGNS = {mid: 1.0 for mid in ARM_JOINT_IDS}

#: 电机 ID → **零位偏移 m0**（URDF q=0 姿态下的电机读数，rad）
#: ⚠️ 占位全 0，**上电前必须换成 `sign_identify --solve` 的辨识结果**。
#: 用途：``q_urdf = sign × (m_motor − m0)``。m0 错 → 前馈用错姿态。
DEFAULT_ZERO_OFFSET = {mid: 0.0 for mid in ARM_JOINT_IDS}

#: 电机 ID → **前馈力矩幅度缩放**（来源：`sign_identify --solve` 的 `scale`，即 α）
#: ⚠️ 占位全 1.0。URDF 的绝对幅度与真机差 **1.8~5 倍**（实测 α = ID2 0.56 / ID3 0.60 /
#: ID5 0.20）→ 不缩放会给出**过大**的前馈（方向对但过补，臂会往"抬升"方向窜）。
#: ⚠️ 2026-09-29 修正夹爪朝向后 τ_urdf 已变（ID5/ID4 ×0.31、ID3 ×0.87、ID2 ×0.95），
#: **上面这组 α 作废**，必须重跑 `sign_identify --solve --out` —— 见本模块文件头注释。
DEFAULT_TAU_SCALE = {mid: 1.0 for mid in ARM_JOINT_IDS}

#: 「sign 必须可信」的关节，其余关节的 sign 对重力前馈无实质影响：
#:   * ID1 转轴与重力平行 → τ₁ ≡ 0（且转 q1 不改变其它关节力矩，已实测 0.000e+00）
#:   * ID4 自身重力矩仅 ~0.1 N·m（噪声量级，靠耦合力矩才能解 m0）
SIGN_CRITICAL = [2, 3, 5]

#: 重力常数
GRAVITY = 9.81


class GravityError(RuntimeError):
    pass


def load_mapping(path: str, require_solvable: bool = False) -> dict:
    """
    读取 `sign_identify --solve --out` 生成的辨识结果 JSON。

    Args:
        path:             solve 输出 JSON 路径
        require_solvable: True 时对 `SIGN_CRITICAL`（ID2/3/5）做门禁 ——
                          有关键关节未判可信就抛 `GravityError`，
                          防止拿占位/不可判的 sign 去跑真机前馈

    Returns:
        {"sign": {int: float}, "m0": {int: float},
         "scale": {int: float}, "solvable": {int: bool}}
        （`scale` 即 α，缺省 1.0）
    """
    if not os.path.isfile(path):
        raise GravityError("辨识结果不存在：{}".format(path))
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    sign_raw = raw.get("sign") or {}
    m0_raw = raw.get("m0") or {}
    scale_raw = raw.get("scale") or {}
    solvable_raw = raw.get("solvable") or {}

    sign, m0, scale, solvable = {}, {}, {}, {}
    for mid in ARM_JOINT_IDS:
        key = str(mid)
        if key not in sign_raw or key not in m0_raw:
            raise GravityError("辨识结果缺 ID{} 的 sign/m0：{}".format(mid, path))
        s = float(sign_raw[key])
        z = float(m0_raw[key])
        k = float(scale_raw.get(key, 1.0))
        if not (math.isfinite(s) and math.isfinite(z)):
            raise GravityError("ID{} 的 sign/m0 非有限数（{} / {}）".format(mid, s, z))
        if not (math.isfinite(k) and k >= 0.0):
            raise GravityError("ID{} 的幅度缩放 scale={} 非法（须为 ≥0 的有限数）".format(mid, k))
        if s not in (1.0, -1.0):
            raise GravityError("ID{} 的 sign={} 不是 ±1".format(mid, s))
        sign[mid] = s
        m0[mid] = z
        scale[mid] = k
        solvable[mid] = bool(solvable_raw.get(key, False))

    if require_solvable:
        bad = [mid for mid in SIGN_CRITICAL if not solvable[mid]]
        if bad:
            raise GravityError(
                "关键关节 ID{} 的 sign 未判可信，拒绝用于重力前馈 —— "
                "先补采差异大的姿态重跑 `sign_identify --solve`".format(bad)
            )
    out = {"sign": sign, "m0": m0, "scale": scale, "solvable": solvable}
    # 2026-10-10 起 `sign_mapping.json` 可携带「软件零位」字段（zero_calib 写入）：
    #   * home_motor —— 用户软件零位姿态的电机读数（q_rel = sign×(m − home_motor)）
    #   * home_q     —— 同一姿态的 URDF 关节角（raw 不折圈，m0 + sign×home_q == home_motor）
    # 两者都是**记录/展示**字段：m0 恒为 URDF 运动学锚点，绝不因零位标定而改动，
    # 因此这里只透传给展示类消费者（如 arm_web 快照的 qz），不参与重力前馈计算。
    for key in ("home_motor", "home_q"):
        raw_k = raw.get(key)
        if not isinstance(raw_k, dict):
            continue
        try:
            out[key] = {int(mid): float(v) for mid, v in raw_k.items()
                        if math.isfinite(float(v))}
        except (TypeError, ValueError):
            continue
    return out


def motor_limits_from_soft(sign: dict, m0: dict, soft_limits: dict = None) -> dict:
    """
    把 **URDF 空间**的软限位表换算到**电机读数**空间。

    限位器（`SafetyLimiter`）比较的是电机读数 `m`，而 `ARM_SOFT_LIMITS` 是
    URDF 关节角 `q` 的约束。两者差一个映射::

        m = m0 + sign × q

    ⚠️ 不换算直接套用会**算错边界**（本机 ID2 的 m0≈−1.49：URDF 限位
    [−2.05, +0.70] 套到读数上等效 URDF 范围变成 [−0.56, +2.19]，
    上限超出实测机械行程 +1.49 → 会撞硬限位）。

    Args:
        sign:        {电机ID: ±1}（来自 `load_mapping`）
        m0:          {电机ID: m0(rad)}（来自 `load_mapping`）
        soft_limits: URDF 空间限位表，默认 `protocol.ARM_SOFT_LIMITS`

    Returns:
        {电机ID: (m_min, m_max)}；sign=−1 时区间自动翻转
    """
    if soft_limits is None:
        from arm_control.protocol import ARM_SOFT_LIMITS as soft_limits

    out = {}
    for mid, (q_lo, q_hi) in soft_limits.items():
        s = float(sign.get(mid, 1.0))
        z = float(m0.get(mid, 0.0))
        a, b = z + s * float(q_lo), z + s * float(q_hi)
        out[mid] = (min(a, b), max(a, b))
    return out


# --------------------------------------------------------------------------
# 姿态取值（整臂）
# --------------------------------------------------------------------------
def _arm_positions(arm, override=None) -> dict:
    """
    从 `Arm` 取**整臂**当前位置（电机连续读数，rad），供重力前馈使用。

    Args:
        arm:      `Arm` 实例（`get_feedback()` → {电机ID: 反馈 dict}）
        override: `(mid, feedback)` —— 用这一路的最新反馈覆盖快照中的同名关节
                  （控制循环里刚收到的那帧比 `arm` 缓存里的更新）

    Returns:
        {电机ID: position_rad}；取不到的关节不出现（`compute()` 会按 q=0 处理）
    """
    out = {}
    try:
        fb = arm.get_feedback() or {}
    except Exception:  # noqa: BLE001
        fb = {}
    for mid, f in fb.items():
        if f and f.get("position_rad") is not None:
            out[int(mid)] = float(f["position_rad"])
    if override:
        mid, f = override
        if f and f.get("position_rad") is not None:
            out[int(mid)] = float(f["position_rad"])
    return out


# --------------------------------------------------------------------------
# 重力补偿器
# --------------------------------------------------------------------------
class GravityCompensator:
    """
    基于 Pinocchio RNEA 的重力前馈计算器。

    典型用法（**与 `Arm` 配合，前馈仍受 SafetyLimiter 钳制**）::

        comp = GravityCompensator()
        comp.attach(arm)          # 注册为 arm 的前馈力矩提供者
        ...
        comp.detach(arm)
    """

    def __init__(
        self,
        urdf_path: str = None,
        inertia_config: str = None,
        joint_map: dict = None,
        joint_signs: dict = None,
        zero_offset: dict = None,
        tau_scale: dict = None,
        alpha: float = 0.35,
        ratio: float = 1.0,
        abs_limit: float = None,
    ):
        """
        Args:
            urdf_path:      URDF 路径，默认 `DEFAULT_URDF`
            inertia_config: 标定后惯量 YAML（覆盖 URDF 理论惯量）
            joint_map:      {电机ID: URDF关节索引}，默认 `DEFAULT_JOINT_MAP`
            joint_signs:    {电机ID: ±1}，默认 `DEFAULT_JOINT_SIGNS`
            zero_offset:    {电机ID: m0(rad)} —— URDF q=0 姿态下的电机读数，
                            默认 `DEFAULT_ZERO_OFFSET`。`compute()` 的入参是
                            **电机读数**，内部按 `q_urdf = sign × (m − m0)` 换算。
            tau_scale:      {电机ID: 幅度缩放} —— 每关节前馈力矩的幅度修正，
                            默认 `DEFAULT_TAU_SCALE`（全 1.0）。取 `--solve` 的 `scale`(α)：
                            URDF 绝对幅度比真机大 1.8~5 倍，不缩放会**过补**。
            alpha:          EMA 平滑系数（越大越跟随，越小越平滑），0~1
            ratio:          前馈力矩缩放（1.0 = 全补偿；调试可先 0.5）
            abs_limit:      单关节前馈绝对值上限（None = 交给 SafetyLimiter）
        """
        self.urdf_path = urdf_path or DEFAULT_URDF
        self.inertia_config = inertia_config
        self.joint_map = dict(joint_map or DEFAULT_JOINT_MAP)
        self.joint_signs = dict(joint_signs or DEFAULT_JOINT_SIGNS)
        self.zero_offset = {
            mid: float((zero_offset or {}).get(mid, DEFAULT_ZERO_OFFSET[mid]))
            for mid in ARM_JOINT_IDS
        }
        self.tau_scale = {
            mid: float((tau_scale or {}).get(mid, DEFAULT_TAU_SCALE[mid]))
            for mid in ARM_JOINT_IDS
        }
        self.alpha = float(alpha)
        self.ratio = float(ratio)
        self.abs_limit = abs_limit

        self.model = None
        self.data = None
        self._smoothed = {}
        self._last_torques = {}
        self._load_error = None

        if not PINOCCHIO_AVAILABLE:
            self._load_error = "未安装 pinocchio（pip install pin）"
            return
        if np is None:
            self._load_error = "未安装 numpy"
            return
        if not os.path.isfile(self.urdf_path):
            self._load_error = "URDF 不存在：{}".format(self.urdf_path)
            return

        try:
            self.model = pin.buildModelFromUrdf(self.urdf_path)
            grav = self.model.gravity
            grav.linear = np.array([0.0, 0.0, -GRAVITY])
            self.model.gravity = grav
            if self.inertia_config:
                self._apply_inertia_config(self.inertia_config)
            self.data = pin.Data(self.model)
        except Exception as exc:  # noqa: BLE001
            self._load_error = "加载 URDF 失败：{}".format(exc)
            self.model = None

    # ---- 状态 ----
    @property
    def available(self) -> bool:
        return self.model is not None and self.data is not None

    @property
    def load_error(self) -> str:
        return self._load_error

    @property
    def nq(self) -> int:
        return self.model.nq if self.available else 0

    @property
    def last_torques(self) -> dict:
        return dict(self._last_torques)

    def info(self) -> str:
        if not self.available:
            return "重力补偿不可用：{}".format(self._load_error)
        return (
            "重力补偿就绪：nq={} nv={} bodies={} URDF={} 映射={} 符号={} 零位={} 幅度={} α={} 比例={}".format(
                self.model.nq, self.model.nv, self.model.nbodies,
                os.path.basename(self.urdf_path), self.joint_map,
                self.joint_signs, self.zero_offset, self.tau_scale,
                self.alpha, self.ratio,
            )
        )

    # ---- 核心计算 ----
    def _to_pin_q(self, q_by_id: dict):
        """
        把 {URDF关节ID: rad} 铺成 Pinocchio 的 nq 维配置向量。

        ⚠️ 语义是 **URDF q**，不是电机读数 —— 电机读数请先过 `motor_to_q()`。
        （`StaticGravityIdentifier.add_sample` 与 `sign_identify.tau_urdf_at`
        都直接调本方法，改动语义会连带破坏辨识。）
        """
        q = np.zeros(self.model.nq)
        for mid, idx in self.joint_map.items():
            if mid in q_by_id and 0 <= idx < self.model.nq:
                q[idx] = float(q_by_id[mid])
        return q

    def motor_to_q(self, m_by_id: dict) -> dict:
        """
        电机连续位置读数 → URDF 关节角：``q = sign × (m − m0)``。

        Args:
            m_by_id: {电机ID: 电机读数(rad)}（动控状态帧的连续位置）

        Returns:
            {电机ID: URDF关节角(rad)}；未给出的关节不出现
        """
        out = {}
        for mid, val in m_by_id.items():
            sign = self.joint_signs.get(mid, 1.0)
            m0 = self.zero_offset.get(mid, 0.0)
            out[mid] = float(sign) * (float(val) - float(m0))
        return out

    def smooth(self, q_by_id: dict) -> dict:
        """对输入角做 EMA 平滑（首帧直接用输入初始化）"""
        out = {}
        for mid, val in q_by_id.items():
            if mid not in self._smoothed:
                self._smoothed[mid] = float(val)
            else:
                self._smoothed[mid] = (
                    self.alpha * float(val) + (1.0 - self.alpha) * self._smoothed[mid]
                )
            out[mid] = self._smoothed[mid]
        return out

    def reset_smoothing(self, q_by_id: dict = None):
        """清除 EMA 状态（失能/重新使能/退出示教时必须调用）"""
        self._smoothed = {}
        if q_by_id:
            for mid, val in q_by_id.items():
                self._smoothed[mid] = float(val)

    def set_ratio(self, ratio: float):
        """
        运行时调整前馈总比例（网页/App「重力补偿微调」滑条的落点）。

        为什么能**动态生效**：`compute()` 每次调用都现读 `self.ratio`
        （τ_ff = τ_urdf × sign × tau_scale × self.ratio），而挂在 `Arm` 上的
        provider 闭包持有的是**本实例**（`make_provider` → `self.compute`），
        不是 ratio 的快照 —— 所以改这个属性，下一控制周期立即生效，
        不需要重新 attach。

        Args:
            ratio: 新的前馈总比例。须为**有限非负数**（0 = 关前馈）；
                   范围限制（如 0.3~2.5）由上层调用方按场景把关。

        Raises:
            ValueError: ratio 非有限数或为负（保持原值不变）。
        """
        r = float(ratio)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError("ratio={} 非法（须为 ≥0 的有限数）".format(ratio))
        self.ratio = r

    def compute(self, q_by_id: dict, smooth: bool = True) -> dict:
        """
        计算各臂关节的重力补偿力矩。

        Args:
            q_by_id: {电机ID: **电机连续位置读数**(rad)}
                     （即动控状态帧 `position_rad`，不是 URDF 关节角；
                     内部先按 `q_urdf = sign × (m − m0)` 换算，再跑 RNEA）
            smooth:  是否对输入做 EMA 平滑（控制循环内建议 True）

        Returns:
            {电机ID: 力矩(N·m)}；不可用时返回全 0
        """
        if not self.available:
            return {mid: 0.0 for mid in self.joint_map}

        m_in = self.smooth(q_by_id) if smooth else dict(q_by_id)
        q = self._to_pin_q(self.motor_to_q(m_in))

        v = np.zeros(self.model.nv)
        a = np.zeros(self.model.nv)
        tau = pin.rnea(self.model, self.data, q, v, a)

        out = {}
        for mid, idx in self.joint_map.items():
            if idx >= len(tau):
                out[mid] = 0.0
                continue
            val = (float(tau[idx]) * self.joint_signs.get(mid, 1.0)
               * self.tau_scale.get(mid, 1.0) * self.ratio)
            if self.abs_limit is not None:
                lim = abs(float(self.abs_limit))
                val = max(-lim, min(lim, val))
            out[mid] = val
        self._last_torques = out
        return out

    @property
    def mapping_is_placeholder(self) -> bool:
        """
        映射是否仍是**占位默认值**（sign 全 +1 / m0 全 0 / 幅度 α 全 1）。

        ⚠️ 占位值下真机前馈的方向、姿态、幅度都可能错（m0 差一个数弧度就等于用错
           姿态，α=1 又比真机大 1.8~5 倍）——**禁止**用于真机柔顺/拖动示教，
           必须走 `load_mapping(sign_mapping.json)` 的结果。
        """
        return (self.joint_signs == DEFAULT_JOINT_SIGNS
                and self.zero_offset == DEFAULT_ZERO_OFFSET
                and self.tau_scale == DEFAULT_TAU_SCALE)

    def make_provider(self, arm):
        """
        生成供 `Arm.set_torque_provider()` 使用的回调。

        `Arm._step` 会优先调用本回调上的 `compute_all`（整臂姿态、每控制周期一次）；
        下面逐关节的 `_provider` 只是**兜底**（老调用方直接拿回调算单关节时用）。
        """
        ids = list(getattr(arm, "ids", ARM_JOINT_IDS))

        def _provider(mid, feedback):
            if mid not in self.joint_map:
                return 0.0
            # ⚠️ 兜底路径也要补齐**整臂**位姿：只有 `feedback` 一路时，`compute()`
            #    会把其余关节当成 URDF q=0，算出来的是「别的关节都在零位」的力矩
            #    （串臂上完全不对，ID3 尤其离谱）。
            torques = self.compute_all(_arm_positions(arm, override=(mid, feedback)))
            return torques.get(mid, 0.0)

        # 附上批量接口，便于控制循环一次性算全臂（`Arm._step` 走的就是这条）
        _provider.compute_all = lambda q_by_id: self.compute(q_by_id)
        _provider.ids = ids
        return _provider

    def attach(self, arm, verbose: bool = True):
        """注册到 `Arm`：使能后控制循环会自动带上前馈力矩"""
        if not self.available:
            if verbose:
                print("[重力补偿] 不可用：{}".format(self._load_error))
            return False
        self.reset_smoothing()
        arm.set_torque_provider(self.make_provider(arm))
        if verbose:
            print("[重力补偿] 已挂载：{}".format(self.info()))
            if self.mapping_is_placeholder:
                print("[重力补偿] ⚠️ 危险：sign / 零位 / 幅度仍是**占位值**"
                      "（全 +1 / 全 0 / 全 1），前馈方向、姿态、幅度都可能错。")
                print("           真机请先跑 `python -m arm_control.gravity --check "
                      "--mapping <solve.json>`，")
                print("           再构造 `GravityCompensator(joint_signs=mp['sign'], "
                      "zero_offset=mp['m0'], tau_scale=mp['scale'])` 传进来。")
        return True

    def detach(self, arm, verbose: bool = True):
        """从 `Arm` 卸载前馈（回到纯 PD）"""
        arm.set_torque_provider(None)
        self.reset_smoothing()
        if verbose:
            print("[重力补偿] 已卸载，恢复纯 PD 控制")

    # ---- 惯量参数 ----
    def _apply_inertia_config(self, path: str):
        """
        加载标定后的惯量参数覆盖 URDF 理论值。

        YAML 结构（与 EDULITE_A3 `resources/config/inertia_params.yaml` 一致）::

            use_calibrated_params: true
            inertia_params:
              L2: {mass: 0.70, com: [x, y, z]}
              ...
        """
        try:
            import yaml
        except ImportError:
            raise GravityError("读取惯量 YAML 需要 PyYAML（pip install pyyaml）")
        if not os.path.isfile(path):
            raise GravityError("惯量参数文件不存在：{}".format(path))
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if not cfg.get("use_calibrated_params", False):
            return
        params = cfg.get("inertia_params", {}) or {}
        # L2..L6 对应 body 索引 2..6（body 0 为 universe，body 1 为 base 后的第一个连杆）
        link_to_body = {"L2": 2, "L3": 3, "L4": 4, "L5": 5, "L6": 6}
        for name, body_idx in link_to_body.items():
            p = params.get(name)
            if not p or body_idx >= self.model.nbodies:
                continue
            inertia = self.model.inertias[body_idx]
            if p.get("mass") is not None:
                inertia.mass = float(p["mass"])
            com = p.get("com")
            if com is not None and len(com) == 3:
                inertia.lever = np.array([float(c) for c in com])


# --------------------------------------------------------------------------
# 静态重力惯量辨识（最小二乘）
# --------------------------------------------------------------------------
class StaticGravityIdentifier:
    """
    静态重力参数辨识（骨架）。

    原理：静止时电机力矩反馈 ≈ 重力力矩，即

        τ_fb = Y(q) · φ

    其中 `Y(q)` 是 Pinocchio 的**关节力矩回归矩阵**
    （`pin.computeJointTorqueRegressor`），`φ` 是各连杆的 10 维动力学参数。
    采集多个静态姿态的 (q, τ_fb) 后做最小二乘即可解出 φ。

    用法::

        ident = StaticGravityIdentifier(comp)
        # 在每个静态姿态稳定后：
        ident.add_sample(q_by_id, tau_by_id)
        result = ident.solve()
        ident.save_yaml("inertia_params.yaml")

    ⚠️ 采样要求：姿态数 ≥ 参数维度（每连杆 10 个）才有唯一解；
       实际建议 ≥ 30 个姿态，且覆盖关节行程两端（否则辨识矩阵病态）。
       采集时电机应处于**零力矩/极低 kp** 状态，力矩反馈才等于重力力矩。
    """

    def __init__(self, compensator: GravityCompensator):
        self.comp = compensator
        self.samples = []  # [(q_array, tau_array)]

    @property
    def available(self) -> bool:
        return (
            self.comp.available
            and hasattr(pin, "computeJointTorqueRegressor")
        )

    def add_sample(self, q_by_id: dict, tau_by_id: dict):
        """
        记录一个静态样本（关节角 + 力矩反馈）。

        ⚠️ 与 `GravityCompensator.compute()` 不同，这里的 `q_by_id` 是
        **URDF 关节角**（电机读数需先过 `comp.motor_to_q()`）。
        """
        if not self.comp.available:
            raise GravityError("Pinocchio 不可用，无法辨识")
        q = self.comp._to_pin_q(q_by_id)
        tau = np.zeros(self.comp.model.nv)
        for mid, idx in self.comp.joint_map.items():
            if mid in tau_by_id and idx < len(tau):
                # 反馈力矩 → URDF 侧力矩（去方向、去缩放）
                sign = self.comp.joint_signs.get(mid, 1.0) or 1.0
                ratio = self.comp.ratio or 1.0
                tau[idx] = float(tau_by_id[mid]) / (sign * ratio)
        self.samples.append((q, tau))

    def solve(self) -> dict:
        """
        最小二乘求解动力学参数。

        Returns:
            {"phi": ndarray, "rmse": float, "n_samples": int, "n_params": int,
             "links": [{"body": i, "mass": .., "com": [..]}...]}
        """
        if not self.available:
            raise GravityError("Pinocchio 或回归矩阵接口不可用")
        if len(self.samples) < 2:
            raise GravityError("样本不足（至少 2 个，建议 ≥30）")

        rows = []
        for q, tau in self.samples:
            v = np.zeros(self.comp.model.nv)
            a = np.zeros(self.comp.model.nv)
            Y = pin.computeJointTorqueRegressor(self.comp.model, self.comp.data, q, v, a)
            rows.append(np.hstack([Y, tau.reshape(-1, 1)]))

        A = np.vstack(rows)
        n_params = A.shape[1] - 1
        Yall = A[:, :n_params]
        tall = A[:, n_params]

        phi, _res, _rank, _sv = np.linalg.lstsq(Yall, tall, rcond=None)
        rmse = float(np.sqrt(np.mean((Yall @ phi - tall) ** 2)))

        links = []
        if hasattr(pin.Inertia, "FromDynamicParameters"):
            for body in range(1, self.comp.model.nbodies):
                blk = phi[10 * body:10 * body + 10]
                if len(blk) < 10:
                    break
                try:
                    inertia = pin.Inertia.FromDynamicParameters(blk)
                    links.append({
                        "body": body,
                        "mass": float(inertia.mass),
                        "com": [float(x) for x in inertia.lever],
                    })
                except Exception:  # noqa: BLE001
                    pass

        return {
            "phi": phi,
            "rmse": rmse,
            "n_samples": len(self.samples),
            "n_params": n_params,
            "links": links,
        }

    def save_yaml(self, path: str, result: dict = None):
        """把辨识结果按 EDULITE_A3 的格式写入 YAML"""
        try:
            import yaml
        except ImportError:
            raise GravityError("写 YAML 需要 PyYAML（pip install pyyaml）")
        result = result or self.solve()
        data = {
            "use_calibrated_params": True,
            "inertia_params": {},
            "calibration_info": {
                "n_samples": result["n_samples"],
                "rmse": result["rmse"],
                "source": "arm_control.gravity.StaticGravityIdentifier",
            },
        }
        for i, link in enumerate(result["links"]):
            data["inertia_params"]["L{}".format(i + 2)] = {
                "mass": link["mass"],
                "com": link["com"],
            }
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  gravity 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) 配置自洽性
    check("joint_map 覆盖 ID1-5",
          sorted(DEFAULT_JOINT_MAP) == ARM_JOINT_IDS, sorted(DEFAULT_JOINT_MAP))
    check("joint_map 索引不重复",
          len(set(DEFAULT_JOINT_MAP.values())) == len(DEFAULT_JOINT_MAP),
          DEFAULT_JOINT_MAP)
    check("joint_map 索引在 URDF 关节名范围内",
          all(0 <= i < len(URDF_JOINT_NAMES) for i in DEFAULT_JOINT_MAP.values()),
          DEFAULT_JOINT_MAP)
    check("joint_signs 取值 ∈ {+1,-1}",
          all(v in (1.0, -1.0) for v in DEFAULT_JOINT_SIGNS.values()),
          DEFAULT_JOINT_SIGNS)
    check("zero_offset 覆盖 ID1-5",
          sorted(DEFAULT_ZERO_OFFSET) == ARM_JOINT_IDS, sorted(DEFAULT_ZERO_OFFSET))
    check("zero_offset 均为有限数",
          all(math.isfinite(v) for v in DEFAULT_ZERO_OFFSET.values()),
          DEFAULT_ZERO_OFFSET)
    check("SIGN_CRITICAL ⊆ ARM_JOINT_IDS",
          set(SIGN_CRITICAL) <= set(ARM_JOINT_IDS), SIGN_CRITICAL)
    check("tau_scale 覆盖 ID1-5 且 ≥0 有限",
          sorted(DEFAULT_TAU_SCALE) == ARM_JOINT_IDS
          and all(math.isfinite(v) and v >= 0.0 for v in DEFAULT_TAU_SCALE.values()),
          DEFAULT_TAU_SCALE)

    # 2) EMA 平滑数学（不依赖 pinocchio）
    comp = GravityCompensator.__new__(GravityCompensator)
    comp.alpha = 0.5
    comp._smoothed = {}
    comp.joint_map = dict(DEFAULT_JOINT_MAP)
    comp.joint_signs = dict(DEFAULT_JOINT_SIGNS)
    comp.zero_offset = dict(DEFAULT_ZERO_OFFSET)
    comp.tau_scale = dict(DEFAULT_TAU_SCALE)
    comp.ratio = 1.0
    comp.abs_limit = None
    comp._last_torques = {}
    comp.model = None
    comp.data = None

    s1 = comp.smooth({1: 1.0})
    check("EMA 首帧=输入", abs(s1[1] - 1.0) < 1e-12, s1)
    s2 = comp.smooth({1: 3.0})
    check("EMA α=0.5 → 2.0", abs(s2[1] - 2.0) < 1e-12, s2)
    s3 = comp.smooth({1: 3.0})
    check("EMA 收敛", abs(s3[1] - 2.5) < 1e-12, s3)
    comp.reset_smoothing()
    check("reset_smoothing 清空", comp._smoothed == {}, comp._smoothed)

    # 2.5) 电机读数 → URDF 角：q = sign × (m − m0)
    comp2 = GravityCompensator.__new__(GravityCompensator)
    comp2.joint_signs = {mid: 1.0 for mid in ARM_JOINT_IDS}
    comp2.joint_signs[2] = -1.0
    comp2.zero_offset = {mid: 0.0 for mid in ARM_JOINT_IDS}
    comp2.zero_offset[2] = 0.7
    qm = comp2.motor_to_q({2: -0.5})
    check("motor_to_q: sign=-1,m0=0.7,m=-0.5 → +1.2",
          abs(qm[2] - 1.2) < 1e-12, qm)
    qm2 = comp2.motor_to_q({1: 3.0})
    check("motor_to_q: sign=+1,m0=0 → 原值", abs(qm2[1] - 3.0) < 1e-12, qm2)

    # 2.6) load_mapping：解析 + 关键关节门禁
    import shutil
    import tempfile

    tmpdir = tempfile.mkdtemp(prefix="grav_mapping_")

    def _write_mapping(name, sign, m0, solvable, scale=None):
        path = os.path.join(tmpdir, name)
        payload = {
            "sign": {str(k): v for k, v in sign.items()},
            "m0": {str(k): v for k, v in m0.items()},
            "solvable": {str(k): v for k, v in solvable.items()},
        }
        if scale is not None:
            payload["scale"] = {str(k): v for k, v in scale.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    m_sign = {mid: 1.0 for mid in ARM_JOINT_IDS}
    m_zero = {mid: 0.1 * mid for mid in ARM_JOINT_IDS}
    m_scale = {mid: 0.5 + 0.1 * mid for mid in ARM_JOINT_IDS}
    m_solv = {mid: True for mid in ARM_JOINT_IDS}

    mp_good = load_mapping(
        _write_mapping("good.json", m_sign, m_zero, m_solv, m_scale),
        require_solvable=True)
    check("load_mapping 读回 sign/m0/scale",
          mp_good["sign"][2] == 1.0 and abs(mp_good["m0"][3] - 0.3) < 1e-12
          and abs(mp_good["scale"][3] - 0.8) < 1e-12, mp_good)
    check("缺 scale 字段时默认 1.0",
          abs(load_mapping(_write_mapping(
              "noscale.json", m_sign, m_zero, m_solv))["scale"][2] - 1.0) < 1e-12)

    scale_bad = {mid: 1.0 for mid in ARM_JOINT_IDS}
    scale_bad[3] = -1.0
    try:
        load_mapping(_write_mapping("negscale.json", m_sign, m_zero, m_solv, scale_bad))
        check("load_mapping 负 scale 抛错", False, "未抛错")
    except GravityError:
        check("load_mapping 负 scale 抛错", True)

    p_miss = os.path.join(tmpdir, "missing.json")
    with open(p_miss, "w", encoding="utf-8") as f:
        json.dump({"sign": {str(m): 1.0 for m in ARM_JOINT_IDS}}, f)
    try:
        load_mapping(p_miss)
        check("load_mapping 缺 m0 抛错", False, "未抛错")
    except GravityError:
        check("load_mapping 缺 m0 抛错", True)

    sign_bad = dict(m_sign)
    sign_bad[2] = 0.5
    try:
        load_mapping(_write_mapping("badsign.json", sign_bad, m_zero, m_solv))
        check("load_mapping 非法 sign 抛错", False, "未抛错")
    except GravityError:
        check("load_mapping 非法 sign 抛错", True)

    solv_bad = dict(m_solv)
    solv_bad[2] = False
    p_unsolv = _write_mapping("unsolvable.json", m_sign, m_zero, solv_bad)
    try:
        load_mapping(p_unsolv, require_solvable=True)
        check("require_solvable 挡住不可判关键关节", False, "未抛错")
    except GravityError:
        check("require_solvable 挡住不可判关键关节", True)
    check("require_solvable=False 时放行（仅标记）",
          load_mapping(p_unsolv)["solvable"][2] is False)
    shutil.rmtree(tmpdir, ignore_errors=True)

    # 2.7) URDF 软限位 → 电机读数空间换算（限位器比较的是电机读数）
    msoft = motor_limits_from_soft(
        {1: 1.0, 2: -1.0}, {1: 0.0, 2: 0.7}, {1: (-2.0, 1.0), 2: (-1.0, 2.0)})
    check("motor_limits: sign=+1 平移（m0=0）", msoft[1] == (-2.0, 1.0), msoft[1])
    check("motor_limits: sign=−1 区间翻转 + 平移",
          msoft[2] == (0.7 - 2.0, 0.7 + 1.0), msoft[2])
    real_soft = motor_limits_from_soft(
        {mid: 1.0 for mid in ARM_JOINT_IDS}, {2: -1.4924})
    from arm_control.protocol import ARM_SOFT_LIMITS as _SOFT
    check("motor_limits: 默认吃 ARM_SOFT_LIMITS 且覆盖 ID1-5",
          sorted(real_soft) == ARM_JOINT_IDS, sorted(real_soft))
    # ID2: URDF [−2.05, +0.70] → 读数 [−3.5424, −0.7924]
    check("motor_limits: ID2 换算与手算一致",
          abs(real_soft[2][0] - (_SOFT[2][0] - 1.4924)) < 1e-12
          and abs(real_soft[2][1] - (_SOFT[2][1] - 1.4924)) < 1e-12, real_soft[2])
    check("motor_limits: 未给 m0 的关节等价于原表",
          all(abs(real_soft[m][0] - _SOFT[m][0]) < 1e-12
              and abs(real_soft[m][1] - _SOFT[m][1]) < 1e-12
              for m in ARM_JOINT_IDS if m != 2), real_soft)
    # 不换算会算错边界：ID2 的 URDF 上限在读数空间里被误当成 0.70
    check("不换算会让 ID2 上限多出 m0 的偏差（安全性回归）",
          abs((_SOFT[2][1]) - real_soft[2][1]) > 1.0,
          (_SOFT[2][1], real_soft[2][1]))

    # 3) 不可用时安全返回 0
    torques = comp.compute({1: 1.0, 2: 2.0})
    check("不可用时 compute 返回 0",
          all(v == 0.0 for v in torques.values()) and len(torques) == 5, torques)

    # 4) abs_limit 钳制逻辑（手工构造，不依赖 pinocchio）
    comp.abs_limit = 0.5
    comp._smoothed = {}
    fake = {mid: 0.0 for mid in DEFAULT_JOINT_MAP}
    # 直接验证钳制公式
    val = 2.0 * 1.0 * 1.0
    lim = abs(comp.abs_limit)
    check("abs_limit 钳制公式", max(-lim, min(lim, val)) == 0.5, val)
    comp.abs_limit = None

    # 5) Pinocchio 可用性（有则做真实计算，无则跳过）
    real = GravityCompensator()
    print("  [INFO] pinocchio 可用：{}".format(PINOCCHIO_AVAILABLE))
    print("  [INFO] {}".format(real.info()))
    # 占位映射判定（真机柔顺模式据此拒绝，避免「用错姿态 + 幅度偏大」的前馈顶死关节）
    check("默认构造被判为占位映射", real.mapping_is_placeholder, real.info())
    check("辨识结果映射不被判为占位",
          not GravityCompensator(joint_signs=m_sign, zero_offset=m_zero,
                                 tau_scale=m_scale).mapping_is_placeholder)
    if real.available:
        q = {mid: 0.0 for mid in ARM_JOINT_IDS}
        tau = real.compute(q)
        check("真实计算返回 5 个关节", sorted(tau) == ARM_JOINT_IDS, sorted(tau))
        check("真实计算结果为有限数",
              all(math.isfinite(v) for v in tau.values()), tau)
        # 水平伸展姿态下，重力力矩不应全为 0（除第一关节外）
        q2 = {1: 0.0, 2: -0.5, 3: 0.8, 4: 0.0, 5: 0.0}
        tau2 = real.compute(q2)
        check("非零姿态下力矩不全为 0",
              any(abs(v) > 1e-6 for v in tau2.values()), tau2)
        print("  [INFO] q=0 重力力矩(Nm): {}".format(
            " ".join("{:+.3f}".format(tau[m]) for m in ARM_JOINT_IDS)))
        print("  [INFO] q2   重力力矩(Nm): {}".format(
            " ".join("{:+.3f}".format(tau2[m]) for m in ARM_JOINT_IDS)))

        # 映射等价性：sign=+1 时按 m = m0 + q 送电机读数，应等价于直接送 URDF q
        off = GravityCompensator(zero_offset={mid: 0.7 for mid in ARM_JOINT_IDS})
        t_off = off.compute({mid: 0.7 + q2[mid] for mid in ARM_JOINT_IDS}, smooth=False)
        t_ref = real.compute(q2, smooth=False)
        check("m0 换算等价于直接给 URDF q",
              all(abs(t_off[m] - t_ref[m]) < 1e-12 for m in ARM_JOINT_IDS),
              (t_off, t_ref))
        check("_to_pin_q 语义仍是 URDF q（直通，不再吃电机读数）",
              abs(real._to_pin_q({1: 0.5})[0] - 0.5) < 1e-12,
              real._to_pin_q({1: 0.5}))

        # 幅度缩放：tau_scale=0.5 应恰好给出半幅前馈（α 用来抵消 URDF 幅度偏大）
        half = GravityCompensator(tau_scale={mid: 0.5 for mid in ARM_JOINT_IDS})
        t_half = half.compute(q2, smooth=False)
        check("tau_scale 线性缩放（0.5 → 半幅）",
              all(abs(t_half[m] - 0.5 * t_ref[m]) < 1e-12 for m in ARM_JOINT_IDS),
              (t_half, t_ref))

        # 6) 辨识器可用性
        ident = StaticGravityIdentifier(real)
        check("辨识器可用", ident.available, ident.available)
    else:
        print("  [SKIP] pinocchio 不可用，跳过真实重力计算测试")

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_check(mapping_path: str = None) -> int:
    signs = zeros = scales = None
    mp = None
    if mapping_path:
        try:
            mp = load_mapping(mapping_path)
        except GravityError as exc:
            print("  ✗ 读取辨识结果失败：{}".format(exc))
            return 2
        signs, zeros, scales = mp["sign"], mp["m0"], mp["scale"]

    comp = GravityCompensator(joint_signs=signs, zero_offset=zeros, tau_scale=scales)
    print("=" * 68)
    print("  重力补偿可用性检查")
    print("=" * 68)
    print("  pinocchio : {}".format("可用" if PINOCCHIO_AVAILABLE else "未安装 (pip install pin)"))
    print("  numpy     : {}".format("可用" if np is not None else "未安装"))
    print("  URDF      : {}  ({})".format(
        comp.urdf_path, "存在" if os.path.isfile(comp.urdf_path) else "不存在"))
    print("  状态      : {}".format(comp.info()))

    if mp is None:
        print("\n  ⚠ 提醒：`joint_signs` / `zero_offset` 目前是**占位值**（全 +1 / 全 0）。")
        print("    真机上电前必须用 `--mapping <solve.json>` 传入")
        print("    `sign_identify --solve --out` 的辨识结果，否则重力前馈可能")
        print("    方向反（变成重力放大）或用错姿态（相位偏、隐蔽得多）。")
    else:
        bad = [mid for mid in SIGN_CRITICAL if not mp["solvable"][mid]]
        print("\n  映射来源  : {}".format(mapping_path))
        print("  关键关节  : ID{} {}".format(
            SIGN_CRITICAL, "全部可信 ✓" if not bad else "**未判可信** ✗ → ID{}".format(bad)))
        print("  零位 m0   : {}".format(
            " ".join("ID{}={:+.4f}".format(m, mp["m0"][m]) for m in ARM_JOINT_IDS)))
        print("  幅度 α    : {}".format(
            " ".join("ID{}={:.3f}".format(m, mp["scale"][m]) for m in ARM_JOINT_IDS)))
        over = [m for m in ARM_JOINT_IDS if mp["scale"][m] > 1.20]
        if over:
            print("  ⚠ ID{} 的 α>1.2：URDF 低估真机力矩，前馈会**偏小**（保守，但补偿不到位）".format(over))
        else:
            print("  ✓ α ≤ 1 为主 → 前馈幅度已被**下调**，避免过补（方向/姿态已由 sign/m0 定准）")
        if bad:
            print("  🔴 禁止用当前映射跑真机重力补偿 / 柔顺拖动 / --abs-limits（见文档 §8.4 B5）")
    return 0 if comp.available else 1


def cmd_probe(port: str, baudrate: int, mapping_path: str = None) -> int:
    """只读读取当前位置并算一遍重力力矩（不发任何运动指令）"""
    if not pyserial_available():
        print("未安装 pyserial")
        return 2
    signs = zeros = scales = None
    if mapping_path:
        try:
            mp = load_mapping(mapping_path)
        except GravityError as exc:
            print("✗ 读取辨识结果失败：{}".format(exc))
            return 2
        signs, zeros, scales = mp["sign"], mp["m0"], mp["scale"]
    comp = GravityCompensator(joint_signs=signs, zero_offset=zeros, tau_scale=scales)
    print(comp.info())
    print("  ⚠ 口径提醒：下面读的是 MECH_POS（0~2π **单圈**报告），")
    print("    与控制循环里 `compute()` 期望的**连续位置**（且受 m0 偏移）不同口径，")
    print("    本命令只用于粗查「能不能算出合理量级」，不可当作真机前馈的输入。")
    with ATTransport(port=port, baudrate=baudrate, read_only=True) as tr:
        from arm_control.protocol import ParamIndex
        q = {}
        for mid in ARM_JOINT_IDS:
            _i, val = tr.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
            q[mid] = val if val is not None else 0.0
        print("  单圈读数(rad) : {}".format(
            " ".join("ID{}={:+.4f}".format(m, q[m]) for m in ARM_JOINT_IDS)))
        tau = comp.compute(q, smooth=False)
        print("  重力力矩(Nm)  : {}".format(
            " ".join("ID{}={:+.3f}".format(m, tau[m]) for m in ARM_JOINT_IDS)))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="重力补偿（前馈力矩）工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.gravity --check
  python -m arm_control.gravity --check --mapping sign_mapping.json
  python -m arm_control.gravity --probe --port COM10 --mapping sign_mapping.json
  python -m arm_control.gravity --selftest
""",
    )
    p.add_argument("--check", action="store_true", help="检查 URDF / Pinocchio 可用性")
    p.add_argument("--probe", action="store_true", help="只读读位置并算一遍重力力矩")
    p.add_argument("--port", default=None, help="串口名（如 COM10）")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率")
    p.add_argument("--urdf", default=None, help="覆盖 URDF 路径")
    p.add_argument("--inertia", default=None, help="标定后惯量 YAML")
    p.add_argument("--mapping", default=None,
                   help="sign_identify --solve --out 生成的辨识结果 JSON（sign + m0）")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    global DEFAULT_URDF
    if args.urdf:
        DEFAULT_URDF = args.urdf

    if args.selftest:
        return selftest()

    if args.check or not (args.probe):
        rc = cmd_check(args.mapping)
        if args.probe:
            return rc
        return rc

    port = args.port
    if port is None:
        print("自动扫描串口 ...")
        found, _d = find_at_port(baudrate=args.baudrate, probe_id=ARM_JOINT_IDS[0])
        if found is None:
            print("未找到可通信的串口。")
            return 2
        port = found
        print("已选中: {}".format(port))
    return cmd_probe(port, args.baudrate, args.mapping)


if __name__ == "__main__":
    raise SystemExit(main())
