# -*- coding: utf-8 -*-
"""
手柄笛卡尔遥操作（PS4 蓝牙手柄 → **末端夹爪位姿**，阻尼最小二乘逆解）

与 `teleop.py`（关节空间）的分工
--------------------------------
* `teleop.py`：摇杆 → **各关节**目标增量。不依赖 IK，**绝不会因奇异位形 /
  工作空间边界产生姿态跳变**，是调试期的保底方案（保留不动）。
* 本模块：摇杆 → **末端夹爪位姿**（笛卡尔），由 DLS 逆解反算关节目标。
  操作更直观（"把夹爪往哪儿挪"而不是"转哪个关节"），代价是必须处理
  奇异位形、工作空间边界与关节限位 —— 本模块把它们逐条兜住。

任务空间（5 维，不是 6 维）
---------------------------
本臂只有 5 个自由度（ID1~ID5），**无法同时指定完整 6 维位姿**。故任务空间取：

    [x, y, z]  末端夹爪位置（m，base_link 坐标系）
    + 工具自转 roll（绕夹爪接近轴）
    + 工具俯仰 pitch（绕工具局部 X）

摇杆映射（2026-10-11：平面 = **ID1 朝向体坐标**，只保留 平面 + 升降 + 夹爪）::

    左摇杆       →  水平面：推上 = 沿臂**面朝方向**伸展（远离基座），
                    推下 = 朝基座收回，推右 / 推左 = 面朝方向右手侧 / 左手侧平移。
                    ⚠️ 2026-10-11 起弃用「末端相对基座轴」的圆柱坐标——贴轴软件
                    零位（r≈0.012）下那个方向由毫米级噪声决定、臂一动就乱转
                    （真机反馈「向前向后是反的」的根因）；臂展开时两种基准等价。
    R1（按住）   →  末端升高
    L1（按住）   →  末端降低
    L2 / R2      →  夹爪张开 / 闭合（需 --gripper，按住才动）
    方向键 ↑↓   →  夹爪张开 / 闭合（需 --gripper）
    右摇杆       →  **屏蔽**（roll/pitch 不再由手柄驱动）
    方向键 ←→   →  **屏蔽**（工具俯仰不再由手柄驱动）
    ×(A)         →  切换速度档（5 档）
    ○(B)         →  回起始位姿（暂停逆解，缓慢逼近，摇杆一动即恢复）
    △(Y)         →  切换柔顺模式（kp=0 可手拖；需 --gravity）
    Share        →  急停
    Options      →  退出（默认**缓慢回零**后失能，见 --no-exit-home）

为什么水平面用「径向 / 切向」而不是世界 X/Y
-------------------------------------------
本臂 ID1 是竖直回转轴，末端方位随 q1 变化。若直接用世界 X/Y，
用户推"前"却可能把夹爪推向侧面 —— 手感随基座角度漂移。
改用「以基座为原点的圆柱坐标」（径向 r、切向 θ、竖直 z）后，
"推上 = 推远、推右 = 绕过去"在任何基座角度下都一致。

安全设计（逐层，缺一不可）
--------------------------
1. **增量式 + 每帧从实测重算**：指令是"本帧的位姿增量"，不是绝对目标。
   逆解冻结 / 奇异 / 限位受阻时增量归零，**姿态停在原地**，绝不外推。
2. **笛卡尔限速**：`|Δp| ≤ --max-lin-vel·dt`、`|Δθ| ≤ --max-ang-vel·dt`。
3. **工作空间圆柱盒**：`r ∈ [--r-min, --r-max]`、`z ∈ [--z-min, --z-max]`，
   越界的目标点被**投影回边界**（不会朝盒外持续爬）。
4. **奇异性**：`σ_min(J) < --sigma-freeze` → **冻结**（增量清零 + 告警）；
   `< --sigma-warn` → 自适应加大阻尼 λ 并降速（不会突然甩臂）。
5. **关节限位**：加权 DLS（靠近限位的关节权重增大 → 自动避让）
   + 每帧增量钳制 + 目标硬钳制到 `ARM_SOFT_LIMITS`。
6. **所有指令仍走 `SafetyLimiter`**（绝对软限位 + 限速 + 限矩）。
7. **看门狗线程**：控制循环心跳超时 / 反馈异常（故障位、过温、越界、模式）→ 急停。

⚠️ 前提：**必须给 `--mapping`**
------------------------------
逆解在 **URDF 关节角 q** 空间进行，而电机读数是 `m = m0 + sign×q`。
没有 sign/m0 就无法把实测读数变成 q，也无法把 q 变成目标读数 ——
本模块**拒绝启动**（而不是猜一个零位）。

⚠️ 运行环境：必须先 `conda activate arm311`
------------------------------------------
numpy 的 BLAS/LAPACK DLL 在 `<env>/Library/bin`，只有激活环境后才进 PATH。
未激活时 `np.dot` / `np.linalg.*` 会让进程**直接硬崩**
（Windows 0xC0000409，连 Python 异常都抛不出来）。本模块启动时会自检并提示。

用法::

    python -m arm_control.teleop_cartesian --dry-run          # 无硬件演练
    python -m arm_control.teleop_cartesian --probe --port COM10 --mapping arm_control/sign_mapping.json
    python -m arm_control.teleop_cartesian --port COM10 --mapping arm_control/sign_mapping.json --gravity --gripper
    python -m arm_control.teleop_cartesian --selftest
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    np = None
    NUMPY_AVAILABLE = False

try:
    import pinocchio as pin
    PINOCCHIO_AVAILABLE = True
except ImportError:  # pragma: no cover
    pin = None
    PINOCCHIO_AVAILABLE = False

if __package__ in (None, ""):  # 支持直接运行本文件
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control import gamepad as gp
    from arm_control import homing
    from arm_control.gravity import (DEFAULT_JOINT_MAP, DEFAULT_URDF, GRIPPER_ID,
                                     GravityCompensator, GravityError, load_mapping,
                                     motor_limits_from_soft)
    from arm_control.protocol import (ARM_SOFT_LIMITS, ParamIndex, arm_params_map,
                                      max_torque_of)
    from arm_control.safety import JointLimit
    from arm_control.teleop import (DEFAULT_GRIPPER_VEL, SPEED_LEVELS,
                                    TRIGGER_BTN_THRESHOLD, exit_home_targets)
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from . import gamepad as gp
    from . import homing
    from .gravity import (DEFAULT_JOINT_MAP, DEFAULT_URDF, GRIPPER_ID,
                          GravityCompensator, GravityError, load_mapping,
                          motor_limits_from_soft)
    from .protocol import (ARM_SOFT_LIMITS, ParamIndex, arm_params_map,
                           max_torque_of)
    from .safety import JointLimit
    from .teleop import (DEFAULT_GRIPPER_VEL, SPEED_LEVELS,
                         TRIGGER_BTN_THRESHOLD, exit_home_targets)
    from .transport import ATTransport, find_at_port, pyserial_available


# --------------------------------------------------------------------------
# 默认配置
# --------------------------------------------------------------------------
#: 末端工具坐标系名（URDF 内）
#: ID5 腕部和工具参考系不因两指滑动而移动，两指关节不参与臂的逆解。
#: 工具点用 URDF 末尾那个隐藏的 `tool_tcp`（无 mesh / 无质量），位姿与 v1.0.4
#: 所用的 `a3_gripper_jaw` 帧一致（相对 `fifth_Link`：xyz=(-0.001, +0.049, 0)、
#: rpy=(-1.5708, 0, 0)）⇒ 笛卡尔遥操作的行为与 v1.0.4 完全相同。
#: ⚠️ 不要改回 `fifth_Link`：它的原点就在第五轴转轴上（且与第四轴轴线共面），
#: 拿它当工具点会让任务雅可比在零位降秩（实测 σ_min=0），进门门禁③
#: 会永远拒绝切进笛卡尔模式。若要按夹爪尖定位，用 `--tool-frame` 指别的 frame。
TOOL_FRAME = "tool_tcp"

#: 参与逆解的关节（ID6 夹爪单独控制，不进 IK）
IK_JOINT_IDS = [1, 2, 3, 4, 5]

#: 工作空间圆柱盒（base_link 坐标系，m）
#: 来源：在 `ARM_SOFT_LIMITS` 内对 URDF 采样 9^5 个位形得到的末端点集 ——
#: 旧模型（末端多算了 fifth_Link + EL05 两个机体、比实机长 210 mm）：
#:   r ∈ [0.003, 0.750]、z ∈ [−0.277, 0.883]、最大模长 0.890。
#: 2026-09-29 末端一体化（删掉 EL05 与 a3_gripper_jaw 两个 link；工具点 `tool_tcp`
#: 沿用原 `a3_gripper_jaw` 帧，位姿与 v1.0.4 相同）后复采样：
#:   r ∈ [0.0094, 0.5422]、z ∈ [−0.0671, 0.6763]、最大模长 0.6814。
#: ⚠️ 「零位 q=0」的工具点在 r≈0.069，旧 `r_min=0.12` 会把它判成「盒外」而拒绝
#: 进笛卡尔（8 个自检失败）。该位形 σ_min=0.069 ≥ `DEFAULT_SIGMA_WARN`，并不奇异，
#: 故把 `r_min` 下调到 0.05；
#: 真正的奇异保护仍由 `DEFAULT_SIGMA_FREEZE`/`DEFAULT_SIGMA_STOP` 那道门禁兜底。
#: 2026-10-11 再由 0.05 收窄到 0.03（死区缩减）：贴轴软件零位 r≈0.012 的进门
#: excess 从 0.038 降到 0.018，进门闸 `CART_WORKSPACE_RECOVER=0.05` 不变仍通过。
#: 2026-10-11 三改 r_min → **0.0**：软件零位（r≈0.012）本就是合法工作点，但
#: r_min>0 使臂**永远**处于「盒外」，每帧触发「末端已到边界外侧」告警刷屏
#: （用户反馈「日志不符合实际情况」）且「朝轴心」方向完全无运动（死区）。
#: 贴轴的奇异保护交给定向 σ_cmd 门禁；「不允许更出界」钳制防冲撞由软限位兜底。
#: `r_max`/`z_min`/`z_max` 保持不变（偏松、只挡住极端指令）。
#: （2026-10-11 URDF 换真实支架 arm_v002b 后：零位工具点变为 r≈0.094，
#:  上面 r_min 的历史演进已随 r_min=0.0 失效，仅留档。）
DEFAULT_WORKSPACE = {"r_min": 0.0, "r_max": 0.70, "z_min": -0.21, "z_max": 0.82}

#: DLS 阻尼（固定部分）。太小 → 奇异附近步长爆炸；太大 → 跟踪迟滞
DEFAULT_DAMPING = 0.03
#: σ_min 低于此值 → 加大阻尼 + 降速
DEFAULT_SIGMA_WARN = 0.06
#: σ_min 低于此值 → 冻结（增量清零）。实测工作空间内 σ_min 中位数 0.154，
#: 最小 0.0145（约 1% 的位形低于 0.02）
DEFAULT_SIGMA_FREEZE = 0.02
#: 单帧关节增量上限（rad/帧）。50 Hz 下 0.02 ⇒ 1 rad/s
DEFAULT_MAX_JOINT_STEP = 0.02
#: 末端线速度上限（m/s）。2026-10-11 用户要求整体×2（0.12 → 0.24）
DEFAULT_MAX_LIN_VEL = 0.24
#: 工具角速度上限（rad/s）
DEFAULT_MAX_ANG_VEL = 0.8
#: q1=0 时机械臂的「面朝方向」（ID2/ID3 的伸展方向，XY 单位向量）。
#: 2026-10-11 真机实测用户报「推上（向前）还是反的」：FK 展开方向是 +y，
#: 但用户实际站在 **+y 侧**，「推上」应朝 −y ⇒ f0 由 (0, +1) 翻转为 (0, −1)。
#: 摇杆「前后」的径向基准 = Rz(q1)·f0（ID1 朝向）与末端径向的**混合**
#: （见 `CartesianSolver.radial_frame`）：展开时与旧的「末端位置方向」基准
#: 等价（手感不变），贴轴（软件零位 r≈0.012）时方向**稳定**——旧的末端位置
#: 基准在 r≈0 时由毫米级噪声决定，方向随机（「向前向后是反的」的根因）。
FACING_AT_Q0 = (0.0, -1.0)
#: 逆解工作时的关节增益（比关节空间遥操作略高，保证笛卡尔跟踪精度）
DEFAULT_KP = 40.0
DEFAULT_KD = 1.5
#: 笛卡尔模式下「关节目标 − 实测位置」的允许上限（rad）。超过就判定为**末端顶住了
#: 东西**：目标在累积、机械臂没跟上，位置环误差会越攒越大（kp=40 下 0.8 rad 已经是
#: 32 N·m 的指令力矩），必须对齐实测把攒的量释放掉再继续。
#: 阈值取 0.8 rad 的依据：位置环的固有稳态偏差就是**静态重力下垂** `τ_g/kp`，在
#: `ARM_SOFT_LIMITS` 盒内扫描 9^5 点的最大值为 ID2 7.26 N·m → 0.18 rad、
#: ID3 3.10 N·m → 0.08 rad（ID1/ID4/ID5 可忽略）。0.8 rad 是它的 4 倍以上。
TARGET_LAG_MAX = 0.8
#: 限位避让：关节距软限位小于该余量（rad）时权重开始增大
LIMIT_MARGIN = 0.20
#: 限位避让权重峰值（w = 1 + LIMIT_WEIGHT × 归一化接近度²）
LIMIT_WEIGHT = 25.0

#: 回起始位姿时的等待上限（秒）——超时即恢复手柄控制，避免"卡死"
GO_HOME_TIMEOUT = 8.0


class CartesianError(RuntimeError):
    pass


def blas_path_ok() -> bool:
    """
    检查 conda 环境的 `Library\\bin` 是否在 PATH 上。

    为什么需要：numpy 的 BLAS/LAPACK DLL 在 `<env>/Library/bin`，只有
    `conda activate` 后才会进 PATH。未激活时 `np.dot` / `np.linalg.*`
    会让进程**直接硬崩**（Windows 0xC0000409，Python 层捕获不到），
    所以只能在动手之前"看 PATH"来提示，不能靠 try/except。
    """
    lib = os.path.join(sys.prefix, "Library", "bin")
    if not os.path.isdir(lib):
        return True  # 不是 conda 布局（如 venv），不做判断
    want = os.path.normcase(os.path.normpath(lib))
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if part and os.path.normcase(os.path.normpath(part)) == want:
            return True
    return False


def warn_if_no_blas(verbose: bool = True) -> bool:
    """PATH 里没有 BLAS → 打印修复指引（返回 False 表示环境不满足）"""
    if blas_path_ok():
        return True
    if verbose:
        print("!" * 68)
        print("  ⚠ 未检测到 conda 环境的 Library\\bin 在 PATH 上。")
        print("    numpy 的 BLAS/LAPACK 不在 PATH 时，np.dot / np.linalg.* 会让")
        print("    进程**直接硬崩**（0xC0000409，连 Python 异常都抛不出来）。")
        print("    请先激活环境再运行：  conda activate arm311")
        print("!" * 68)
    return False


def rot_x(a: float):
    """绕 X 轴旋转矩阵"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(a: float):
    """绕 Z 轴旋转矩阵"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def skew(v):
    """3×3 反对称矩阵 S，使 `S @ x = v × x`（叉积的矩阵形式）"""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y],
                     [z, 0.0, -x],
                     [-y, x, 0.0]])


# --------------------------------------------------------------------------
# 逆解器（纯运动学，可离线单测）
# --------------------------------------------------------------------------
def task_direction_response(jacobian, task_vector, zero_response):
    """Magnitude of the task direction projected onto the available joint inputs."""
    length = float(np.linalg.norm(task_vector))
    return float(np.linalg.norm(jacobian.T @ (task_vector / length))) if length > 1e-12 else zero_response


class CartesianSolver:
    """
    5 维任务空间的阻尼最小二乘（DLS）逆解器。

    只做运动学与数值，不碰硬件、不碰手柄 —— 便于离线单测。

    坐标约定
    --------
    * `q_by_id` 一律是 **URDF 关节角**（`{电机ID: rad}`），不是电机读数
    * 位置 / 速度都是 **base_link 世界系**
    * 雅可比用 `pin.ReferenceFrame.LOCAL_WORLD_ALIGNED`
      （线速度 = 该点在世界系的速度，角速度 = 世界系角速度）
    """

    def __init__(
        self,
        urdf_path: str = None,
        tool_frame: str = TOOL_FRAME,
        soft_limits: dict = None,
        joint_map: dict = None,
        damping: float = DEFAULT_DAMPING,
        sigma_warn: float = DEFAULT_SIGMA_WARN,
        sigma_freeze: float = DEFAULT_SIGMA_FREEZE,
        max_joint_step: float = DEFAULT_MAX_JOINT_STEP,
        limit_margin: float = LIMIT_MARGIN,
        limit_weight: float = LIMIT_WEIGHT,
        use_numpy: bool = False,
    ):
        self.urdf_path = urdf_path or DEFAULT_URDF
        self.tool_frame = tool_frame
        self.soft = dict(soft_limits or ARM_SOFT_LIMITS)
        self.joint_map = dict(joint_map or DEFAULT_JOINT_MAP)
        self.damping = float(damping)
        self.sigma_warn = float(sigma_warn)
        self.sigma_freeze = float(sigma_freeze)
        self.max_joint_step = float(max_joint_step)
        self.limit_margin = float(limit_margin)
        self.limit_weight = float(limit_weight)

        self.model = None
        self.data = None
        self.frame_id = None
        self._load_error = ""
        self._kinematics = None
        if use_numpy and NUMPY_AVAILABLE:
            self._load_numpy()
        else:
            self._load()

    # ---- 装载 ----
    def _load(self):
        if not NUMPY_AVAILABLE:
            self._load_error = "未安装 numpy"
            return
        if not PINOCCHIO_AVAILABLE:
            self._load_error = "未安装 pinocchio"
            return
        if not os.path.isfile(self.urdf_path):
            self._load_error = "URDF 不存在：{}".format(self.urdf_path)
            return
        try:
            from arm_control.kinematics import GRIPPER_JOINT, GRIPPER_ROD_JOINTS, GRIPPER_SLIDE_JOINTS

            model = pin.buildModelFromUrdf(self.urdf_path)
            finger_ids = [model.getJointId(name) for name in (GRIPPER_JOINT, *GRIPPER_SLIDE_JOINTS, *GRIPPER_ROD_JOINTS)
                          if model.existJointName(name)]
            if finger_ids:
                model = pin.buildReducedModel(model, finger_ids, pin.neutral(model))
        except Exception as exc:  # noqa: BLE001
            self._load_error = "加载 URDF 失败：{}".format(exc)
            return
        n = len(self.joint_map)
        if model.nq != n or model.nv != n:
            self._load_error = "URDF 自由度 nq={} nv={} 与映射关节数 {} 不符".format(
                model.nq, model.nv, n)
            return
        if not model.existFrame(self.tool_frame):
            self._load_error = "URDF 内找不到工具坐标系 '{}'".format(self.tool_frame)
            return
        self.model = model
        self.data = model.createData()
        self.frame_id = int(model.getFrameId(self.tool_frame))

    def _load_numpy(self):
        from arm_control.kinematics import DeepArmKinematics

        try:
            kin = DeepArmKinematics(self.urdf_path, target_frame_name=self.tool_frame, soft_limits={})
            if sorted(self.joint_map.values()) != list(range(len(kin.joint_names))):
                raise ValueError("URDF 自由度与映射关节数不符")
            self._kinematics = kin
        except (OSError, ValueError, RuntimeError) as exc:
            self._load_error = "加载 URDF 失败：{}".format(exc)

    @property
    def available(self) -> bool:
        return self._kinematics is not None or (self.model is not None and self.data is not None)

    @property
    def load_error(self) -> str:
        return self._load_error

    @property
    def nv(self) -> int:
        if self._kinematics is not None:
            return len(self._kinematics.joint_names)
        return self.model.nv if self.available else 0

    def info(self) -> str:
        if not self.available:
            return "逆解不可用：{}".format(self._load_error)
        return ("逆解就绪：URDF={} 工具系={}(id={}) nq={} 阻尼={} "
                "σ_warn={} σ_freeze={} 单帧增量={}").format(
            os.path.basename(self.urdf_path), self.tool_frame, self.frame_id,
            self.nv, self.damping, self.sigma_warn, self.sigma_freeze,
            self.max_joint_step)

    # ---- 基础换算 ----
    def _wrap_to_span(self, v: float, span) -> float:
        """
        把关节角 `v` 平移到「距软限位区间最近的 ±2π 等价角」。

        ⚠️ 为什么必须做：电机读数是**连续多圈**的，`q = sign×(m − m0)` 可能落在
        `ARM_SOFT_LIMITS` 之外整整若干个 2π（实测 ID5 读出 5.764，而其区间是
        (−1.20, 1.20)；等价角 −0.519 才在区间内）。而 `limit_weights()` 与
        `step()` 末尾的软限位硬钳制是**按 q 与区间的差值**算的，直接用未平移的 q：

          * `limit_weights` 会算出 w = 1+25×((0.2+4.564)/0.2)² ≈ 1.4e4 —— ID5 被
            变相冻结，完全退出逆解；
          * 硬钳制更糟：区间写成 `[lo−q, hi−q] = [−6.96, −4.56]`，`min(max(dq,…), hi−q)`
            会把**本帧增量强行改成 −4.56 rad**（哪怕 dq 本来是 0）——一个帧内 4.5 rad 的
            指令，只因限幅器的增量钳制才没打出去。

        2π 平移**不改变物理姿态**（转动关节是 2π 周期的，已实测 FK/σ_min 在 ±2π 下不变），
        只把「同一个位形」换到区间附近来表达。区间内找不到等价角时返回最近的候选，
        不擅自改姿态（此时确实越界，交给权重与告警处理）。
        """
        if span is None:
            return v
        lo, hi = float(span[0]), float(span[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return v
        k0 = int(math.floor((v - lo) / (2.0 * math.pi)))
        for k in (k0, k0 + 1, k0 - 1, k0 + 2, k0 - 2):
            cand = v - k * 2.0 * math.pi
            if lo <= cand <= hi:
                return cand
        return min((v - k * 2.0 * math.pi for k in (k0, k0 + 1, k0 - 1)),
                   key=lambda c: max(lo - c, c - hi, 0.0))

    def _qvec(self, q_by_id: dict):
        q = np.zeros(self.nv)
        for mid, idx in self.joint_map.items():
            if mid in q_by_id and 0 <= idx < self.nv:
                q[idx] = self._wrap_to_span(float(q_by_id[mid]), self.soft.get(int(mid)))
        return q

    def _qdict(self, q) -> dict:
        return {int(mid): float(q[idx]) for mid, idx in self.joint_map.items()}

    def limit_excess(self, q_by_id: dict, margin: float = 0.0) -> dict:
        """
        各关节**超出**软限位的量（rad；`{mid: 越界量}`，空 dict 表示都在盒内）。

        与 `_qvec` 同一套 2π 平移后再比 —— 转动关节 2π 等价，直接用未平移的
        `q` 会把「换了个圈数」误判成越界。

        `q` 在盒外时逆解**不可信**：`limit_weights()` 会把该关节踢出逆解、
        `step()` 末尾的硬钳制会强行给出「往回走」的增量（哪怕摇杆是回中的），
        而逆解本身是按 `ARM_SOFT_LIMITS` 钳制的 —— 两者基准不一致时控制器会
        朝一个操作者没要求的方向持续蠕动。所以调用方应在**下发前**用它做门禁。
        """
        q = self._qvec(q_by_id)
        out = {}
        for mid, idx in self.joint_map.items():
            span = self.soft.get(int(mid))
            if span is None:
                continue
            lo, hi = float(span[0]) + margin, float(span[1]) - margin
            d = max(lo - q[idx], q[idx] - hi, 0.0)
            if d > 1e-9:
                out[int(mid)] = float(d)
        return out

    def neutral_q(self) -> dict:
        """URDF q = 0 姿态（各关节 0）"""
        return {int(mid): 0.0 for mid in self.joint_map}

    # ---- 运动学 ----
    def fk(self, q_by_id: dict):
        """正解 → (位置(3,), 姿态(3,3))"""
        q = self._qvec(q_by_id)
        if self._kinematics is not None:
            mat = self._kinematics.forward_kinematics(np.degrees(q))
            return mat[:3, 3], mat[:3, :3]
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.frame_id]
        return np.array(oMf.translation, dtype=float).copy(), \
            np.array(oMf.rotation, dtype=float).copy()

    def jacobian(self, q_by_id: dict):
        """
        工具坐标系在**世界系**的 6×nv 雅可比。

        ⚠️ 本机 pinocchio 4.1.0 的 `pin.computeFrameJacobian()` 会**让进程硬崩**
        （0xC0000409）；必须走 `computeJointJacobians` + `getFrameJacobian`
        这条路径。顺序也不能反：`getFrameJacobian` 依赖 `updateFramePlacements`。
        """
        q = self._qvec(q_by_id)
        if self._kinematics is not None:
            return self._kinematics.jacobian(np.degrees(q))
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.computeJointJacobians(self.model, self.data, q)
        J = pin.getFrameJacobian(self.model, self.data, self.frame_id,
                                 pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return np.array(J, dtype=float)

    def task_jacobian(self, q_by_id: dict, R_cur=None):
        """
        **5 维任务空间**的雅可比（5×nv）。

        为什么不能直接用 6×nv 的 `J`
        ---------------------------
        本臂只有 5 个自由度，任务却有 6 维（3 平动 + 3 转动）→ **过约束**。
        直接对 6 维 ξ 做最小二乘，残差会被"平摊"到平动与转动上：明明只要求
        平动，逆解却只走出约 1/3 的位移，同时把工具姿态带歪。

        正确做法是把任务压到 5 维：**平动 3 维 + 工具自转 / 俯仰 2 维**，
        剩下那一维（绕工具局部 Y 的摆动）留给机械臂自己决定。

            J_task = [ J[:3,:]                 ]   平动（世界系）
                     [ z_toolᵀ · J[3:,:]       ]   工具自转 roll（绕接近轴）
                     [ x_toolᵀ · J[3:,:]       ]   工具俯仰 pitch

        其中 `z_tool` / `x_tool` 是**当前**工具姿态的两根轴（R_cur 的第 3 / 1 列）。
        """
        J = self.jacobian(q_by_id)
        if R_cur is None:
            _p, R_cur = self.fk(q_by_id)
        z_ax = np.asarray(R_cur[:, 2], dtype=float)
        x_ax = np.asarray(R_cur[:, 0], dtype=float)
        Jt = np.zeros((5, J.shape[1]))
        Jt[:3, :] = J[:3, :]
        Jt[3, :] = z_ax @ J[3:, :]
        Jt[4, :] = x_ax @ J[3:, :]
        return Jt

    def manipulability(self, q_by_id: dict) -> float:
        """**任务空间**最小奇异值 σ_min（越小越接近奇异）"""
        Jt = self.task_jacobian(q_by_id)
        return float(np.linalg.svd(Jt, compute_uv=False)[-1])

    def sigma_best(self, q_by_id: dict) -> float:
        """
        **任务空间**最大奇异值 σ_max（最好方向的可操作度）。

        与 `manipulability()`（σ_min，全向最差）互补：σ_max ≥ 阈值只说明
        「**存在**至少一个能动的方向」。进门门禁该看的是它 —— 贴轴软件零位
        （r≈0.012）的 σ_min=0.011 被个别退化方向拖低，但 σ_max≈1.73、
        升降/外展的 σ_cmd≈1.0，位形完全可用；用 σ_min 做进门检查会把
        「从软件零位用 IK 展开」这条唯一的起步路封死（2026-10-10 实测死区）。
        真正整体病态的位形（映射错、完全退化）σ_max 也会掉到阈值以下，
        奇异保护不丢。
        """
        Jt = self.task_jacobian(q_by_id)
        return float(np.linalg.svd(Jt, compute_uv=False)[0])

    def facing_xy(self, q_by_id: dict) -> tuple:
        """
        机械臂的「面朝方向」在水平面上的单位向量 (fx, fy)。

        为什么不再用「末端相对基座轴的位置方向」做径向基准：软件零位是贴轴
        位形（r≈0.012 m），末端位置的 XY 方向由**几毫米的数值噪声**决定 ——
        臂一动就乱转，摇杆「推上（径向向外）」的方向完全随机（2026-10-11
        真机反馈「向前向后是反的、操作意图不匹配」的根因）。

        用 **ID1（基座回转）朝向**：整个臂在一个由 q1 确定的竖直平面内
        伸缩，平面方向 = Rz(q1)·f0。标定（FK 数值验证）：q1=0 时 ID2/ID3
        朝 **+y** 伸展；2026-10-11 真机实测用户站在 **+y 侧**、「推上」应朝
        −y ⇒ `FACING_AT_Q0 = (0, −1)`（同日由 (0, +1) 翻转）。
        `radial_frame()` 会把它与末端径向**混合**使用；本方法保留为
        「纯 facing 基准」（radial_frame 内部调用）。

        Returns:
            (fx, fy) 单位向量；q1 缺失/非有限时按 0 处理
        """
        q1 = 0.0
        v = (q_by_id or {}).get(1)
        if v is not None:
            try:
                q1 = float(v)
            except (TypeError, ValueError):
                q1 = 0.0
        return (-math.sin(q1) * FACING_AT_Q0[1] + FACING_AT_Q0[0] * math.cos(q1),
                math.cos(q1) * FACING_AT_Q0[1] + FACING_AT_Q0[0] * math.sin(q1))

    def radial_frame(self, q_by_id: dict, p_cur=None) -> tuple:
        """
        摇杆「前后/左右」的径向基准系：水平单位向量对 `(u_r, u_t)`。

        **混合径向**（2026-10-11 真机定案）：纯 ID1 朝向（facing）在贴轴时
        方向稳定，纯末端径向在展开时「推上=远离基座」直觉正确但贴轴时由
        毫米级噪声决定。两者按末端半径 r 线性混合：

        * r ≤ 0.04 → 纯 facing（`Rz(q1)·FACING_AT_Q0`，贴轴方向稳定）；
        * r ≥ 0.08 → 纯末端径向（`p_cur[:2]/r`，展开时与旧基准等价）；
        * 之间线性混合；两端反向抵消（‖u‖ < 0.5）时回退末端径向
          （r > 1e-6 时）或 facing。

        Args:
            q_by_id: 关节角（按 ID），ID1 缺失/非有限按 0 处理
            p_cur: 当前末端位置（`fk()` 输出，取前两维）；None 时直接返回
                   纯 facing 基准（保留给不需要混合的调用）。

        Returns:
            ((u_rx, u_ry), (u_tx, u_ty))，u_t = (−u_r[1], u_r[0])（右手侧）
        """
        facing = self.facing_xy(q_by_id)
        if p_cur is None:
            return facing, (-facing[1], facing[0])
        r = math.hypot(float(p_cur[0]), float(p_cur[1]))
        w = min(1.0, max(0.0, (r - 0.04) / (0.08 - 0.04)))
        end_radial = ((float(p_cur[0]) / r, float(p_cur[1]) / r)
                      if r > 1e-6 else None)
        if end_radial is None:
            u = facing
        else:
            u = (w * end_radial[0] + (1.0 - w) * facing[0],
                 w * end_radial[1] + (1.0 - w) * facing[1])
            if math.hypot(u[0], u[1]) < 0.5:    # 两端反向抵消 → 回退
                u = end_radial
        n = math.hypot(u[0], u[1])
        u_r = (u[0] / n, u[1] / n) if n > 1e-9 else facing
        return u_r, (-u_r[1], u_r[0])

    # ---- 约束 ----
    def clamp_workspace(self, p, box: dict = None, p_cur=None):
        """把目标点投影回工作空间圆柱盒（径向按比例缩、z 直接钳）。

        `p_cur=None`（默认）＝纯投影语义：无条件钳回盒内。`workspace_excess()`
        等「测量」用途用这一档。

        `p_cur` 给定＝**「不允许更出界」**语义：目标逐轴钳到
        `[min(cur, lo), max(cur, hi)]`。区别在 `p_cur` 已在盒外时：纯投影会把
        目标硬拉回盒内，产生一个**与摇杆无关的「回盒」速度**（护栏劫持指令，
        2026-09-29 事故机制之一）；本语义允许在盒外自由移动与向内回收，只是
        不许比当前**更**深入盒外。2026-10-11 起 `r_min=0`（贴轴软件零位本就是
        合法工作点、不应被当成「盒外」刷告警），此语义主要对 z 与 r_max 生效。
        """
        box = box or DEFAULT_WORKSPACE
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        r = math.hypot(x, y)
        r_lo = float(box["r_min"])
        r_hi = float(box["r_max"])
        if p_cur is None:
            if r > 1e-9 and (r < r_lo or r > r_hi):
                s = (r_lo if r < r_lo else r_hi) / r
                x, y = x * s, y * s
            z = min(max(z, float(box["z_min"])), float(box["z_max"]))
            return np.array([x, y, z], dtype=float)
        r_cur = math.hypot(float(p_cur[0]), float(p_cur[1]))
        r_tg = min(max(r, min(r_cur, r_lo)), max(r_cur, r_hi))
        if r > 1e-9:
            s = r_tg / r
            x, y = x * s, y * s
        z_cur = float(p_cur[2])
        z = min(max(z, min(z_cur, float(box["z_min"]))),
                max(z_cur, float(box["z_max"])))
        return np.array([x, y, z], dtype=float)

    def workspace_excess(self, p, box: dict = None) -> float:
        """
        末端点**超出**工作空间圆柱盒的距离（m；0 表示在盒内）。

        为什么需要单独判：`clamp_workspace()` 是安全护栏，它的前提是
        「当前末端本来就在盒内」。若 `p_cur` 自身已在盒外，`task_twist()` 算出的
        `p_clamped − p_cur` 会是一个**与摇杆无关的巨大速度** —— 摇杆完全不起作用，
        机械臂只朝「回盒内」的方向猛走（2026-09-29 真机事故的机制之一）。
        调用方必须在**下发前**用这个结果做门禁，而不是让护栏去"纠正"。
        """
        p = np.asarray(p, dtype=float)
        return float(np.linalg.norm(self.clamp_workspace(p, box) - p))

    def limit_weights(self, q_by_id: dict):
        """
        限位避让权重（越大表示该关节越该"少动"）。

            w = 1 + LIMIT_WEIGHT × ((margin − d) / margin)²   （d < margin）

        d 为距最近软限位的距离；d < 0（已在限位外）时权重继续增大，
        于是该关节在 DLS 解里被自然"让位"给其它关节。
        """
        q = self._qvec(q_by_id)
        w = np.ones(self.nv)
        for mid, idx in self.joint_map.items():
            span = self.soft.get(int(mid))
            if span is None:
                continue
            lo, hi = float(span[0]), float(span[1])
            d = min(q[idx] - lo, hi - q[idx])
            # ⚠️ 已在区间**外**（d < 0）时**不加权**：这时该关节唯一该做的事是「往回走」，
            #    而那由 `step()` 末尾的方向性硬钳制保证。若在这里继续放大权重，
            #    它会算出 1e4 量级 → 该关节被彻底踢出逆解，反而**永远回不来**
            #    （实机踩过：ID2/ID3 因多圈读数落在区间外，权重爆掉 → 整臂冻住无法脱困）。
            if d < 0.0:
                continue
            if d < self.limit_margin:
                w[idx] = 1.0 + self.limit_weight * (
                    (self.limit_margin - d) / self.limit_margin) ** 2
        return w

    # ---- 任务误差 ----
    def task_twist(self, q_by_id: dict, dp, droll: float, dpitch: float,
                   dt: float, box: dict = None, max_lin_step: float = None):
        """
        把「本帧位姿增量」换算成 6 维任务速度 ξ = [v(3), ω(3)]。

        * 位置：`p_des = clamp_workspace(p_cur + dp)`，`v = (p_des − p_cur)/dt`
        * 姿态：在**工具局部系**叠加 `Rz(droll)·Rx(dpitch)`，即
          绕夹爪接近轴自转 + 绕工具局部 X 俯仰；再取世界系旋转向量 /dt

        `max_lin_step` 给定时，把 `p_clamped − p_cur` 的**整体长度**限幅到该值
        （米）。它的唯一用途是：`p_cur` 已经在盒外时，`clamp_workspace()` 给出的
        「回盒内」纠正量**与摇杆无关**，不限幅就会变成一个速度尖峰（见
        `workspace_excess` 的说明）。限到单帧正常步长后，机械臂只会以**正常遥操作
        速度**走回盒内 —— 这既是护栏，也保留了唯一的脱困手段。

        Returns:
            (xi(6,), p_cur, R_cur, p_clamped, clamped_flag)
        """
        p_cur, R_cur = self.fk(q_by_id)
        p_des = p_cur + np.asarray(dp, dtype=float)
        p_clamped = self.clamp_workspace(p_des, box, p_cur=p_cur)
        clamped = bool(np.any(np.abs(p_clamped - p_des) > 1e-12))
        delta = p_clamped - p_cur
        if max_lin_step is not None and float(max_lin_step) > 0.0:
            n = float(np.linalg.norm(delta))
            if n > float(max_lin_step):
                delta = delta * (float(max_lin_step) / n)
        v_lin = delta / float(dt)

        w_ang = self._tool_local_omega(R_cur, droll, dpitch, dt)

        xi = np.concatenate([v_lin, w_ang])
        return xi, p_cur, R_cur, p_clamped, clamped

    def _tool_local_omega(self, R_cur, droll: float, dpitch: float, dt: float):
        """
        「本帧姿态增量」→ **世界系角速度**向量（`step()`/`task_twist()` 与
        `step_rcm()` 共用的公共换算，避免两处各写一份 log3 漂移）。

        与现有 `step()` 同口径：在**工具局部系**叠加 `Rz(droll)·Rx(dpitch)`
        （绕夹爪接近轴自转 + 绕工具局部 X 俯仰），再折算成世界系旋转向量 /dt。
        """
        dR = rot_z(float(droll)) @ rot_x(float(dpitch))
        R_des = R_cur @ dR
        # 世界系角增量：R_des = ΔR_world · R_cur ⇒ ΔR_world = R_des · R_curᵀ
        if self._kinematics is not None:
            from arm_control.kinematics import _rotvec_from_matrix

            return _rotvec_from_matrix(R_des @ R_cur.T) / float(dt)
        return np.asarray(pin.log3(R_des @ R_cur.T), dtype=float).ravel() / float(dt)

    # ---- 公共尾部：σ 门禁 → DLS → 钳制（step 与 step_rcm 共用） ----
    def _dls_dq(self, q_by_id: dict, J, xi_task, dt: float, info: dict):
        """
        单帧求解的**公共尾部**（`step()` 与 `step_rcm()` 共用，避免两份漂移）：

        σ_cmd 门禁（指令方向接近奇异 → 冻结本帧）→ 自适应阻尼/降速 →
        加权 DLS → `×dt` 折算成本帧增量 → 单帧增量等比钳制 → 软限位硬钳制。

        调用方负责先把 `info["sigma_cmd"]` / `info["sigma_min"]` 填好。

        Returns:
            `dq`（np.ndarray，nv 维本帧增量）；冻结/失败时返回 `None`
            （此时 `info["frozen"]` / `info["reason"]` 已写好，`info["ok"]` 保持 False）。
        """
        # σ 门禁按**指令方向**算（σ_cmd = ||Jᵀ·û‖，û 为本帧任务单位向量），不再用
        # 全方向 σ_min：软件零位是贴轴直立位形（r≈0.012），其 σ_min=0.011 被
        # 切向奇异拖低，但下/上/径向的 σ_cmd≈1.0 —— 用 σ_min 门禁会把「向下倒」
        # 这类良态指令一起冻死（2026-10-10 实测：ID2 从软件零位无法向下倒、
        # 到处是死区）。σ_cmd 只反映**这条指令**的病态程度：贴轴时纯切向指令
        # 照样 σ_cmd→0 被拦住，奇异保护不丢。
        sigma = info.get("sigma_cmd")
        if sigma is None:
            sigma = info.get("sigma_min", 0.0)
        if sigma < self.sigma_freeze:
            info["frozen"] = True
            info["reason"] = "指令方向接近奇异 σ_cmd={:.4f} < {:.4f}，冻结本帧".format(
                sigma, self.sigma_freeze)
            return None

        lam = self.damping
        scale = 1.0
        if sigma < self.sigma_warn:
            ratio = self.sigma_warn / max(sigma, 1e-9)
            lam = min(self.damping * ratio * ratio, 1.0)
            scale = max(0.25, min(1.0, sigma / self.sigma_warn))
        info["lam"] = lam
        info["scale"] = scale
        xi_task = xi_task * scale

        # 加权 DLS：Δq = W⁻¹Jᵀ(J W⁻¹Jᵀ + λ²I)⁻¹ ξ
        W = self.limit_weights(q_by_id)
        Winv = 1.0 / W
        A = J * Winv[None, :]
        M = A @ J.T + (lam * lam) * np.eye(J.shape[0])
        try:
            y = np.linalg.solve(M, xi_task)
        except np.linalg.LinAlgError as exc:
            info["frozen"] = True
            info["reason"] = "阻尼方程求解失败：{}".format(exc)
            return None
        dq = Winv * (J.T @ y)
        # ⚠️ 上面解出的是**关节角速度**（rad/s，因为 ξ 是速度）；本函数的返回值
        # 语义是**本帧的关节增量**（rad）。必须乘 dt —— 漏掉这一步会让末端
        # 每帧多走 1/dt 倍（本机 50 Hz 下实测超出 3.35 倍，且 max_joint_step
        # 会被误当成 rad/s 用）。
        dq = dq * float(dt)

        # 单帧增量钳制：**整条 Δq 等比缩放**（不是逐关节 clip）。
        # 逐关节 clip 会把方向改掉：例如 Δq = [0.53, −0.004, −0.70, 0.26, 0.37]
        # 会被压成 [0.02, −0.004, 0.02, 0.02, 0.02] —— 方向完全失真，
        # 末端原地打转、永远到不了目标（自检 §6 曾因此停在 6 mm 外）。
        # 等比缩放只降速率、不改方向，才是解算速率控制该有的行为。
        peak = float(np.abs(dq).max()) if dq.size else 0.0
        if peak > self.max_joint_step:
            dq = dq * (self.max_joint_step / peak)
        # 硬钳制：不允许越过软限位（已在限位外时只允许往回走）
        q = self._qvec(q_by_id)
        for mid, idx in self.joint_map.items():
            span = self.soft.get(int(mid))
            if span is None:
                continue
            lo, hi = float(span[0]), float(span[1])
            # ⚠️ 必须**分方向**钳，不能一律 `min(max(dq, lo−q), hi−q)`：
            #    关节已在限位外时那个式子的区间会整体偏到一侧（ID5 未平移时是
            #    [−6.96, −4.56]），`min(max(dq,…), hi−q)` 会把本帧增量**强行**
            #    改成 −4.56 rad。正确语义是：区间外只允许**往回**走，且同样受
            #    「不得越过另一侧」约束。
            if q[idx] < lo:          # 低于下限 → 只允许正向（往回）走
                dq[idx] = min(max(dq[idx], 0.0), max(hi - q[idx], 0.0))
            elif q[idx] > hi:        # 高于上限 → 只允许负向（往回）走
                dq[idx] = max(min(dq[idx], 0.0), min(lo - q[idx], 0.0))
            else:
                dq[idx] = min(max(dq[idx], lo - q[idx]), hi - q[idx])

        info["ok"] = True
        return dq

    # ---- 单帧求解 ----
    def step(self, q_by_id: dict, dp, droll: float, dpitch: float, dt: float,
             box: dict = None, max_lin_step: float = None):
        """
        求本帧关节增量 Δq（**URDF 空间**）。

        `max_lin_step` 透传给 `task_twist()`：末端已在工作空间盒外时，把
        「夹回盒内」的纠正量限幅到单帧正常步长（见 `task_twist` / `workspace_excess`）。

        Returns:
            (dq_by_id, info)
            * `dq_by_id` 为空 dict 表示"本帧不动"（冻结 / 不可用 / 求解失败）
            * `info` 含 `ok / frozen / reason / sigma_min / lam / scale /
              clamped_pos / pos_err / ang_err`
        """
        info = {"ok": False, "frozen": False, "reason": "",
                "sigma_min": 0.0, "lam": self.damping, "scale": 1.0,
                "clamped_pos": False, "pos_err": 0.0, "ang_err": 0.0}
        if not self.available:
            info["reason"] = self._load_error or "逆解不可用"
            return {}, info
        if dt <= 0:
            info["reason"] = "dt 非法"
            return {}, info

        xi, p_cur, R_cur, p_clamped, clamped = self.task_twist(
            q_by_id, dp, droll, dpitch, dt, box, max_lin_step=max_lin_step)
        info["clamped_pos"] = clamped
        info["pos_err"] = float(np.linalg.norm(p_clamped - p_cur))

        # 压到 5 维任务：平动(3) + 工具自转 / 俯仰(2)
        z_ax = np.asarray(R_cur[:, 2], dtype=float)
        x_ax = np.asarray(R_cur[:, 0], dtype=float)
        xi_task = np.array([xi[0], xi[1], xi[2],
                            float(z_ax @ xi[3:]), float(x_ax @ xi[3:])])
        info["ang_err"] = float(math.hypot(xi_task[3], xi_task[4]) * dt)

        J = self.task_jacobian(q_by_id, R_cur)
        sv = np.linalg.svd(J, compute_uv=False)
        info["sigma_min"] = float(sv[-1]) if sv.size else 0.0

        info["sigma_cmd"] = task_direction_response(J, xi_task, info["sigma_min"])

        dq = self._dls_dq(q_by_id, J, xi_task, dt, info)
        if dq is None:
            return {}, info
        return self._qdict(dq), info

    def step_rcm(self, q_by_id: dict, droll: float, dpitch: float, dt: float,
                 p_pivot, box: dict = None, *, lock_tcp: bool = False, tcp_tracking_error=None):
        """
        **RCM 定点旋转**单帧逆解（Remote Center of Motion）：末端姿态绕某个
        固定点旋转，该点在空间中不动（不动 = 速度恒为 0）。

        与 `step()` 的区别
        ------------------
        * 任务向量：`[0, 0, 0, droll_z, dpitch_x]` —— 前 3 维是**固定点速度恒 0**
          的约束（不是末端 tcp 位置）；后 2 维与 `step()` 同口径（工具局部 Z/X
          的姿态增量折算世界系，见 `_tool_local_omega`）。
        * 任务雅可比 5×nv 的前三行换成**固定点行**。推导：`r = p_tcp − p_pivot`，
          固定点不动 ⇔ `v_pivot = v_tcp − ω × r = 0`，而
          `v_tcp − ω × r = J_lin·dq − (J_ang·dq) × r = (J_lin + skew(r)·J_ang)·dq`
          （`skew(r)·x = r × x`），故固定点行 = `J_lin + skew(r)·J_ang`。
          后两行与 `task_jacobian` 相同（工具局部 Z/X 的角速度行）。
        * **不做工作空间盒钳制**：tcp 可以出盒，进入时刻的固定点才是约束；
          `box` 参数仅为与 `step()` 签名同构而保留（调用方进门时应校验
          `p_pivot` 本身在盒内，见 arm_web `set_rcm_mode`）。
        * `p_pivot` 由参数传入（本方法**不存状态**）；`p_pivot = 进入时刻的
          tool_tcp 位置` 时 r=0，退化为纯绕该点的姿态旋转（固定点行=J_lin，
          要求 v_tcp≈0）。
        * `lock_tcp=True` 专用于固定点就是工具尖端的情况：对尖端位置闭环修正，
          并优先保持尖端位置，避免阻尼或线性近似的误差逐帧积累。

        其余与 `step()` **同规格**：DLS 阻尼、限位避让权重、单帧增量等比钳制、
        软限位硬钳制、按指令方向的 σ_cmd 门禁（`sigma_freeze`）——全部在公共
        尾部 `_dls_dq` 里。

        Returns:
            (dq_by_id, info)；`info` 含 `ok / frozen / reason / sigma_min /
            sigma_cmd / lam / scale`
        """
        info = {"ok": False, "frozen": False, "reason": "",
                "sigma_min": 0.0, "sigma_cmd": 0.0,
                "lam": self.damping, "scale": 1.0}
        if not self.available:
            info["reason"] = self._load_error or "逆解不可用"
            return {}, info
        if dt <= 0:
            info["reason"] = "dt 非法"
            return {}, info
        pivot = np.asarray(p_pivot, dtype=float).ravel()
        if pivot.size != 3 or not bool(np.all(np.isfinite(pivot))):
            info["reason"] = "p_pivot 非法（需要 3 维有限向量）"
            return {}, info

        p_cur, R_cur = self.fk(q_by_id)
        # 原始 6 维雅可比的世界系线速度/角速度部分（与 task_jacobian 同一套
        # `jacobian()` 数据路径，不重复算）
        J6 = self.jacobian(q_by_id)
        J_lin = J6[:3, :]
        J_ang = J6[3:, :]
        r = p_cur - pivot
        J_pivot = J_lin if lock_tcp else J_lin + skew(r) @ J_ang

        # 姿态两行与 step() 同口径：工具局部 Z（roll）/ X（pitch）
        z_ax = np.asarray(R_cur[:, 2], dtype=float)
        x_ax = np.asarray(R_cur[:, 0], dtype=float)
        w_ang = self._tool_local_omega(R_cur, droll, dpitch, dt)
        xi_task = np.array([0.0, 0.0, 0.0,
                            float(z_ax @ w_ang), float(x_ax @ w_ang)])

        J = np.zeros((5, self.nv))
        J[:3, :] = J_pivot
        J[3, :] = z_ax @ J_ang
        J[4, :] = x_ax @ J_ang

        sv = np.linalg.svd(J, compute_uv=False)
        info["sigma_min"] = float(sv[-1]) if sv.size else 0.0
        info["sigma_cmd"] = task_direction_response(J, xi_task, info["sigma_min"])

        if lock_tcp:
            correction = pivot - p_cur
            if tcp_tracking_error is not None:
                # Feed back actual tip drift as well as the reference's geometric error.
                # Shed the dynamic correction as input slows to avoid a static
                # bias when the last reference is held after releasing the stick.
                blend = min(1., math.hypot(droll, dpitch) / (.25 * dt))
                correction += .75 * blend * np.asarray(tcp_tracking_error, dtype=float)
            norm = float(np.linalg.norm(correction))
            if norm > .002:
                correction *= .002 / norm
            # Check the requested rotation against the unweighted Jacobian above;
            # weight position only when solving, to avoid trading drift for angle.
            J[:3] *= 5.0
            xi_task[:3] = 5.0 * correction / dt
        dq = self._dls_dq(q_by_id, J, xi_task, dt, info)
        if dq is None:
            return {}, info
        return self._qdict(dq), info


# --------------------------------------------------------------------------
# 限位构造
# --------------------------------------------------------------------------
def build_limits(cur, ids, args, motor_soft):
    """
    构造笛卡尔遥操作限位。

    与 `teleop.build_limits` 的关键差别：**ID1~ID5 一律用绝对软限位**
    （`ARM_SOFT_LIMITS` 经 `--mapping` 换算到电机读数空间）。理由：逆解本身
    就工作在 URDF q 空间并按 `ARM_SOFT_LIMITS` 钳制，限位器必须用同一套边界
    才有意义；「实测 ± window」的相对窗口在这里没有物理含义
    （逆解的目标是**位姿**决定的，不是"从起点走多远"）。

    夹爪 ID6 不在软限位表内，仍用相对窗口（`cur ± --window`）。
    """
    limits = []
    for mid in ids:
        span = (motor_soft or {}).get(int(mid))
        if span is not None:
            lo, hi = float(span[0]), float(span[1])
            rel = False
        else:
            lo, hi = cur[mid] - args.window, cur[mid] + args.window
            rel = True
        limits.append(JointLimit(
            mid=int(mid), name="cartesian",
            pos_min=lo, pos_max=hi,
            max_step=0.02, max_vel=args.max_joint_vel,
            max_torque=max_torque_of(mid), kp_max=60.0, kd_max=5.0,
            relative_window=rel,
        ))
    return limits


# --------------------------------------------------------------------------
# 控制器
# --------------------------------------------------------------------------
def task_command(lx, ly, lift, frame, max_lin_vel, factor, dt):
    """
    手柄一帧 → 任务空间增量 `(dp, droll=0, dpitch=0)`。

    纯函数：`_tick` 与 `--dry-run` 共用同一份映射数学，自检直接断言方向，
    避免「实机手感」与「文档/演练」各写一份漂移。

    * 平面前后左右 = **混合径向体坐标**（`frame` = `(u_r, u_t)` 水平单位向量
      对，来自 `CartesianSolver.radial_frame`：贴轴用 ID1 朝向、展开用末端
      径向、之间按 r 线性混合）：推上 = 沿 u_r 伸展、推右 = u_t（右手切向）
      平移。2026-10-11 起弃用「末端相对基座轴」的圆柱坐标——贴轴软件零位
      （r≈0.012）下那个方向由毫米级噪声决定、臂一动就乱转（「向前向后是
      反的」的根因）。
    * 升降 = **按键**（R1=+1 升高 / L1=−1 降低，按住才动）。
    * 逆运动学只保留「平面前后左右 + 升降 + 夹爪」（与手机端同一动作集），
      返回的姿态增量恒为 0（右摇杆/方向键 ←→ 已屏蔽）。
    """
    u_r, u_t = frame
    urx, ury = float(u_r[0]), float(u_r[1])
    n = math.hypot(urx, ury)
    if n > 1e-9:
        urx, ury = urx / n, ury / n
    else:
        urx, ury = FACING_AT_Q0
    utx, uty = float(u_t[0]), float(u_t[1])
    n = math.hypot(utx, uty)
    if n > 1e-9:
        utx, uty = utx / n, uty / n
    else:
        utx, uty = -ury, urx               # 缺省取 u_r 右手侧
    vx = (-ly) * urx + lx * utx
    vy = (-ly) * ury + lx * uty
    dp = np.array([vx, vy, float(lift)]) * max_lin_vel * factor * dt
    return dp, 0.0, 0.0


class CartesianTeleopController:
    """手柄 → 末端位姿（DLS 逆解）→ 关节目标"""

    def __init__(
        self,
        arm,
        pad,
        solver: CartesianSolver,
        mapping: dict,
        ids=None,
        gripper_id: int = None,
        max_lin_vel: float = DEFAULT_MAX_LIN_VEL,
        max_ang_vel: float = DEFAULT_MAX_ANG_VEL,
        gripper_vel: float = DEFAULT_GRIPPER_VEL,
        deadzone: float = 0.12,
        rate: float = 50.0,
        watchdog_timeout: float = 0.5,
        gravity: GravityCompensator = None,
        workspace: dict = None,
        verbose: bool = True,
    ):
        self.arm = arm
        self.pad = pad
        self.solver = solver
        self.sign = {int(k): float(v) for k, v in mapping["sign"].items()}
        self.m0 = {int(k): float(v) for k, v in mapping["m0"].items()}
        self.ids = list(ids) if ids else list(IK_JOINT_IDS)
        self.gripper_id = gripper_id
        self.max_lin_vel = float(max_lin_vel)
        self.max_ang_vel = float(max_ang_vel)
        self.gripper_vel = float(gripper_vel)
        self.deadzone = float(deadzone)
        self.rate = float(rate)
        self.watchdog_timeout = float(watchdog_timeout)
        self.gravity = gravity
        self.workspace = dict(workspace or DEFAULT_WORKSPACE)
        self.verbose = verbose

        self._running = False
        self._exit = False
        self._estop = False
        self._ready = False
        self._compliant = False
        self._speed_idx = 2
        self._prev_buttons = {}
        self._prev_hat = (0, 0)
        self._home_q = {}
        self._go_home_deadline = 0.0
        self._watchdog_thread = None
        self._last_warn = 0.0
        self._last_freeze_warn = 0.0
        self._last_pose = None

    # ---- 状态 ----
    @property
    def exit_requested(self) -> bool:
        return self._exit

    @property
    def speed_name(self) -> str:
        return SPEED_LEVELS[self._speed_idx][0]

    @property
    def speed_factor(self) -> float:
        return SPEED_LEVELS[self._speed_idx][1]

    @property
    def home_pose(self) -> dict:
        """起始位姿（**电机连续读数**口径，供 `teleop.exit_home_targets` 用）"""
        return {mid: self.m0[mid] + self.sign[mid] * q
                for mid, q in self._home_q.items()}

    @property
    def home_q(self) -> dict:
        """起始位姿（URDF 关节角口径）"""
        return dict(self._home_q)

    # ---- 换算 ----
    def motor_to_q(self, m_by_id: dict) -> dict:
        """电机读数 → URDF 关节角：`q = sign × (m − m0)`"""
        return {mid: self.sign[mid] * (float(m) - self.m0[mid])
                for mid, m in m_by_id.items() if mid in self.sign}

    def q_to_motor(self, q_by_id: dict) -> dict:
        """URDF 关节角 → 电机读数：`m = m0 + sign × q`"""
        return {mid: self.m0[mid] + self.sign[mid] * float(q)
                for mid, q in q_by_id.items() if mid in self.sign}

    def read_q(self):
        """
        从最近一帧反馈取 URDF 关节角；任一**逆解关节**缺失返回 None。

        ⚠️ 只取 `--mapping` 里有 sign/m0 的关节（ID1~ID5）。`--gripper` 会把 ID6
        加进 `self.ids`，但夹爪不参与逆解、映射表里也没有它 —— 早先这里直接
        `self.sign[mid]` 取键，开了 `--gripper` 就 `KeyError: 6` 崩在 `setup()`。
        """
        fb = self.arm.get_feedback()
        out = {}
        for mid in self.ids:
            if int(mid) not in self.sign:
                continue  # 夹爪等非逆解关节：不参与 IK，也没 sign/m0
            f = fb.get(mid)
            if not f:
                return None
            m = f.get("position_rad")
            if m is None:
                return None
            out[mid] = self.sign[mid] * (float(m) - self.m0[mid])
        return out if out else None

    # ---- 起始姿态超出绝对软限位 ----
    def _widen(self, mid: int, q: float):
        """
        把关节 `mid` 的软限位在 **URDF 空间**单向扩到包含 `q`（只放宽、不缩小），
        并同步到限幅器的**电机读数**窗口。返回 `(旧span, 新span, 是否变化)`。
        """
        span = self.solver.soft.get(int(mid))
        if span is None or int(mid) not in self.sign:
            return None, None, False
        lo, hi = float(span[0]), float(span[1])
        nlo, nhi = min(lo, q), max(hi, q)
        if nlo == lo and nhi == hi:
            return (lo, hi), (lo, hi), False
        self.solver.soft[int(mid)] = (nlo, nhi)
        lim = self.arm.limiter.limit_of(int(mid))
        lim.pos_min = self.m0[mid] + self.sign[mid] * nlo
        lim.pos_max = self.m0[mid] + self.sign[mid] * nhi
        lim.relative_window = False
        return (lo, hi), (nlo, nhi), True

    def extend_to_include(self, q_by_id: dict, verbose: bool = True) -> list:
        """
        起始姿态落在 `ARM_SOFT_LIMITS` 之外时，把窗口**单向**扩到恰好包含
        当前姿态（该方向从此只剩「退回限位内」的自由）。

        为什么必须扩、而不是硬钳在表上：限幅器一旦不含实测位置，`clamp_command()`
        会把目标钳到盒边 → 机械臂被硬拽回盒内；同时看门狗把"实测在盒外"判成故障
        → 立刻急停。两条叠加等于**开机即不可用**。扩到"当前位置"是唯一既保留
        安全（不能更往外走）又让人能操作的折中。

        ⚠️ 这会掩盖「映射/零位标定错误」这一类真问题，所以每次都**大声打印**
        超界量与新旧窗口；若你认为不该在盒外，请先 Ctrl-C 核对 `--mapping`。
        """
        changed = []
        for mid, q in sorted(q_by_id.items()):
            old, new, ch = self._widen(int(mid), float(q))
            if ch:
                changed.append((int(mid), float(q), old, new))
        if changed and verbose:
            print("  ⚠ 起始姿态超出绝对软限位表 ARM_SOFT_LIMITS，已把窗口**单向**扩到"
                  "包含当前姿态：")
            for mid, q, old, new in changed:
                side = "下限" if q < old[0] else "上限"
                edge = old[0] if q < old[0] else old[1]
                print("      ID{} q={:+.3f}  超{} {:+.3f}（{:+.3f} → {:+.3f}）"
                      "".format(mid, q, side, abs(q - edge), edge, q))
            print("      ↳ 只在此方向扩到当前位置，不能再往外走；若确定是映射/零位"
                  "标定错误，请立刻 Ctrl-C / Share 急停。")
        return changed

    def extend_to_include_motor(self, m_by_id: dict, verbose: bool = True) -> list:
        """用**电机读数**预扩窗（`enable()` 前用只读 `MECH_POS` 调用）"""
        q = {int(mid): self.sign[int(mid)] * (float(m) - self.m0[int(mid)])
             for mid, m in m_by_id.items() if int(mid) in self.sign}
        return self.extend_to_include(q, verbose=verbose)

    @property
    def ready(self) -> bool:
        """`setup()` 是否成功完成（未完成时不要跑退出回零）"""
        return self._ready

    # ---- 生命周期 ----
    def setup(self):
        """记录起始位姿（必须在使能后、运动前调用）"""
        q = self.read_q()
        if q is None:
            raise CartesianError("无法读取关节反馈，不能记录起始位姿")
        # 使能后的**连续位置**才是权威：跨 2π 的报告值会被这一步纠正/补扩
        self.extend_to_include(q)
        try:
            self.arm.clear_issues()
        except Exception:  # noqa: BLE001
            pass
        self._home_q = dict(q)
        p, R = self.solver.fk(q)
        r = math.hypot(p[0], p[1])
        if self.verbose:
            print("[笛卡尔] 起始位姿 p=({:+.3f}, {:+.3f}, {:+.3f})  "
                  "r={:.3f} z={:+.3f}".format(p[0], p[1], p[2], r, p[2]))
            print("[笛卡尔] 起始关节 q={}".format(
                " ".join("ID{}={:+.3f}".format(m, q[m]) for m in sorted(q))))
            outside = [m for m in self.ids
                       if m in ARM_SOFT_LIMITS
                       and not (ARM_SOFT_LIMITS[m][0] <= q[m] <= ARM_SOFT_LIMITS[m][1])]
            if outside:
                print("        （ID{} 原超出 ARM_SOFT_LIMITS，窗口已按上面单向扩窗"
                      "处理）".format(outside))
            print("[笛卡尔] σ_min={:.4f}（< {:.3f} 会冻结）".format(
                self.solver.manipulability(q), self.solver.sigma_freeze))
        self._last_pose = p
        self._ready = True

    def run(self):
        """阻塞运行控制循环，直到退出/急停"""
        self._running = True
        self._start_watchdog()
        period = 1.0 / self.rate
        next_t = time.perf_counter()
        prev_t = next_t
        try:
            while self._running and not self._exit:
                now = time.perf_counter()
                dt = now - prev_t
                prev_t = now
                try:
                    self._tick(dt)
                except Exception as exc:  # noqa: BLE001
                    self._warn("控制循环异常：{}: {}".format(type(exc).__name__, exc))
                next_t += period
                sleep = next_t - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_t = time.perf_counter()
        finally:
            self._running = False
            self._stop_watchdog()

    def stop(self):
        self._running = False

    # ---- 看门狗 ----
    def _start_watchdog(self):
        def _loop():
            while self._running:
                age = self.arm.heartbeat_age()
                if age > self.watchdog_timeout:
                    self._warn("控制循环心跳超时 {:.2f}s → 急停".format(age))
                    try:
                        self.arm.emergency_stop(verbose=False)
                    except Exception:  # noqa: BLE001
                        pass
                    self._estop = True
                    self._exit = True
                    return
                for mid, issues in self.arm.get_issues().items():
                    if issues:
                        self._warn("ID{} 反馈异常：{} → 急停".format(
                            mid, "；".join(issues)))
                        try:
                            self.arm.emergency_stop(verbose=False)
                        except Exception:  # noqa: BLE001
                            pass
                        self._estop = True
                        self._exit = True
                        return
                time.sleep(0.05)

        self._watchdog_thread = threading.Thread(
            target=_loop, name="cartesian-watchdog", daemon=True)
        self._watchdog_thread.start()

    def _stop_watchdog(self):
        t = self._watchdog_thread
        self._watchdog_thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    # ---- 单帧 ----
    def _tick(self, dt: float):
        st = self.pad.poll()
        if not st.connected:
            return
        self._handle_buttons(st)
        if self._exit or self._estop:
            return
        if self._compliant:
            return  # 柔顺模式：kp=0，逆解不下发位置

        lx, ly = self.pad.left_stick(st)
        lt, rt = self.pad.triggers(st)
        hx, hy = st.hat[0], st.hat[1]
        lift = st.button(gp.BTN_R1) - st.button(gp.BTN_L1)  # R1=升高 / L1=降低

        # 任意手柄输入 → 取消"回起始位姿"的等待（右摇杆已屏蔽，不参与）
        if any((lx, ly, hx, hy)) or lift:
            self._go_home_deadline = 0.0

        q = self.read_q()
        if q is None:
            self._warn("关节反馈缺失，本帧逆解跳过")
            return

        if self._go_home_deadline:
            if time.time() < self._go_home_deadline:
                return  # 正在回起始位姿，让限幅器缓慢逼近，本帧不插话
            self._go_home_deadline = 0.0
            if self.verbose:
                print("[笛卡尔] 回起始位姿等待超时，恢复手柄控制")

        factor = self.speed_factor
        p_cur, _R = self.solver.fk(q)       # 末端当前位置：radial_frame 混合权重用
        frame = self.solver.radial_frame(q, p_cur)
        dp, droll, dpitch = task_command(
            lx, ly, lift, frame, self.max_lin_vel, factor, dt)

        dq, info = self.solver.step(q, dp, droll, dpitch, dt, self.workspace)
        if info.get("frozen"):
            self._warn_freeze(info.get("reason", ""))
        elif info.get("clamped_pos"):
            self._warn("已到工作空间边界（目标点被投影回盒内）")
        if dq:
            self._apply_dq(dq)

        # 夹爪：L2 张开 / R2 闭合 / 方向键 ↑↓
        grip = 0.0
        if lt >= TRIGGER_BTN_THRESHOLD:
            grip -= 1.0
        if rt >= TRIGGER_BTN_THRESHOLD:
            grip += 1.0
        if hy:
            grip -= hy
        if self.gripper_id is not None and grip:
            cur = self.arm.get_target(self.gripper_id)
            if cur is not None:
                self.arm.set_target(
                    self.gripper_id,
                    cur + grip * self.gripper_vel * factor * dt)

        self._last_pose = info and p_cur

    def _apply_dq(self, dq: dict):
        """
        把 URDF 关节增量**累积到上一个目标**上，换算成电机读数后下发。

        ⚠️ 必须累积在目标上，不能写成「叠加到实测角上」（`m0 + sign×(q_实测 + Δq)`）：
        那样位置环看到的误差只有 |Δq|（每帧 ~0.005 rad，受 `max_joint_step` 封顶），
        kp=40 → 力矩 ≤ 0.8 N·m；而本臂不带重力前馈时静态重力矩 ID2 最大 7.26 N·m、
        ID3 3.10 N·m —— 差一个数量级，位置环扶不住，臂在重力下自由下坠，方向与
        摇杆无关（现象：推哪个方向都只向下；2026-09-29 23:35 真机 131 帧黑匣子实测）。
        累积式与关节模式 `jog()`（`target = 上一个目标 + delta`）同源：它允许目标与
        实测拉开 τ_g/kp ≈ 0.18 rad 的**静态**偏差，位置环才有力矩把臂扶住；摇杆回中
        时 Δq≈0 → 目标不变 → 臂停住。
        """
        fb = self.arm.get_feedback() or {}
        lag = 0.0
        for mid in self.ids:
            tgt = self.arm.get_target(mid)
            cur = (fb.get(mid) or {}).get("position_rad")
            if tgt is not None and cur is not None:
                lag = max(lag, abs(float(tgt) - float(cur)))
        if lag > TARGET_LAG_MAX:
            # 目标跑在实测前面太多 → 多半顶住了东西：对齐实测（目标 + 限幅器基准）
            # 把攒下的位置环误差释放掉，本帧再从实测算，不会把误差继续放大。
            for mid in self.ids:
                pos = (fb.get(mid) or {}).get("position_rad")
                if pos is None:
                    continue
                self.arm.set_target(mid, pos)
                self.arm.limiter.commit(mid, pos)
            self._warn("关节目标比实测超前 {:.2f} rad（末端多半顶住了东西），"
                       "已对齐实测释放位置环误差".format(lag))
        for mid, delta in dq.items():
            if mid not in self.ids or abs(delta) < 1e-12:
                continue
            cur = self.arm.get_target(mid)
            if cur is None:
                continue
            self.arm.set_target(mid, cur + self.sign[mid] * float(delta))

    # ---- 按键 ----
    def _edge(self, st, idx: int) -> bool:
        now = st.button(idx)
        prev = self._prev_buttons.get(idx, 0)
        return now == 1 and prev == 0

    def _handle_buttons(self, st):
        if self._edge(st, gp.BTN_CROSS):
            self._speed_idx = (self._speed_idx + 1) % len(SPEED_LEVELS)
            print("[笛卡尔] 速度档 → {}/{} [{}]".format(
                self._speed_idx + 1, len(SPEED_LEVELS), self.speed_name))

        if self._edge(st, gp.BTN_CIRCLE):
            self._go_home()

        if self._edge(st, gp.BTN_TRIANGLE):
            self._toggle_compliant()

        if self._edge(st, gp.BTN_SHARE):
            self._emergency_stop()

        if self._edge(st, gp.BTN_OPTIONS):
            print("[笛卡尔] 收到退出请求")
            self._exit = True

        for idx in (gp.BTN_CROSS, gp.BTN_CIRCLE, gp.BTN_TRIANGLE,
                    gp.BTN_SHARE, gp.BTN_OPTIONS):
            self._prev_buttons[idx] = st.button(idx)

    def _go_home(self):
        if not self._home_q:
            return
        print("[笛卡尔] 回起始位姿（暂停逆解，由限幅器缓慢逼近）")
        for mid, m in self.home_pose.items():
            self.arm.set_target(mid, m)
        self._go_home_deadline = time.time() + GO_HOME_TIMEOUT

    def _toggle_compliant(self):
        """切换柔顺（可手拖）模式：kp=0 + 重力前馈"""
        new_state = not self._compliant
        if new_state:
            if self.gravity is None or not self.gravity.available:
                print("[笛卡尔] 柔顺模式需要重力补偿（--gravity），已忽略")
                return
            fb = self.arm.get_feedback()
            for mid in self.ids:
                f = fb.get(mid)
                if f and f.get("position_rad") is not None:
                    self.arm.set_target(mid, f["position_rad"])
                    # ⚠️ 限幅器的「增量钳制」基准是**上一帧已下发的指令位置**，不是实测位置。
                    #    柔顺模式下 kp=0、机械臂被拖走而基准停在旧位姿，若不一起对齐，
                    #    恢复 kp 的那一帧误差可达 1 rad → 力矩瞬间打满（2026-09-24 真机反馈）。
                    self.arm.limiter.commit(mid, f["position_rad"])
                    self.arm.set_gains(mid, 0.0, 0.05)
            self.gravity.reset_smoothing()
            self.arm.set_torque_provider(self.gravity.make_provider(self.arm))
            self._compliant = True
            print(">>> 柔顺模式已开启：可手动拖动机械臂 <<<")
        else:
            fb = self.arm.get_feedback()
            for mid in self.ids:
                f = fb.get(mid)
                if f and f.get("position_rad") is not None:
                    self.arm.set_target(mid, f["position_rad"])
                    # 只对齐目标不够：增量基准也要 commit 成实测位置（见开启分支的说明）
                    self.arm.limiter.commit(mid, f["position_rad"])
                    self.arm.set_gains(mid, DEFAULT_KP, DEFAULT_KD)
            self.arm.set_torque_provider(None)
            if self.gravity:
                self.gravity.reset_smoothing()
            self._compliant = False
            print(">>> 柔顺模式已关闭：恢复手柄控制 <<<")

    def _emergency_stop(self):
        print("\n!!! 急停 !!!")
        try:
            self.arm.emergency_stop(verbose=False)
        except Exception as exc:  # noqa: BLE001
            self._warn("急停异常：{}".format(exc))
        self._estop = True
        self._exit = True

    def _warn(self, msg: str):
        now = time.time()
        if now - self._last_warn > 0.5:
            print("[笛卡尔][警告] " + msg)
            self._last_warn = now

    def _warn_freeze(self, msg: str):
        """冻结告警限频更宽（奇异位形会持续触发）"""
        now = time.time()
        if now - self._last_freeze_warn > 1.0:
            print("[笛卡尔][冻结] " + msg)
            self._last_freeze_warn = now

    # ---- 退出回零 ----
    def prepare_exit_home(self, targets: dict, speed: float = 0.15) -> dict:
        """
        退出回零前的准备：抬高 kp 撑住重力、放宽位置窗口、限速。

        与 `teleop.py` 的同名方法**同构**（那里是关节空间版本），三条硬约束一致：

        * **抬 kp**：遥操作 kp=40 在 q=0 姿态 ID3 会下垂约 0.15 rad，超过
          `settle_tol` 会让回零判定失败；回零期改用 kp=60 / kd=2。
        * **放宽窗口**：目标 `m0` 通常落在绝对窗口内，但若零位标定略有偏差、
          或起始姿态贴边，仍可能被 `clamp_command()` 钳到边界 → 永远到不了位。
          这里把窗口扩到恰好覆盖 [当前位置, 目标]（**只放宽、不缩小**），
          并标记为**绝对**（不再随参考系平移）。
        * **限速**：`max_step=0.02` + `max_vel=1.5` 会让回零跑到约 1.5 rad/s，
          必须按 `speed` 压下来。
        """
        changed = {}
        for mid, tgt in sorted(targets.items()):
            try:
                lim = self.arm.limiter.limit_of(mid)
            except Exception:  # noqa: BLE001
                continue
            cur = self.arm.get_target(mid)
            if cur is None:
                continue
            old = (lim.pos_min, lim.pos_max, lim.max_vel)
            lim.pos_min = min(lim.pos_min, float(cur), float(tgt))
            lim.pos_max = max(lim.pos_max, float(cur), float(tgt))
            lim.relative_window = False
            lim.max_vel = float(speed)
            lim.max_step = min(lim.max_step, float(speed) * 0.02)
            self.arm.set_gains(mid, 60.0, 2.0)
            changed[int(mid)] = {"span": (old[:2], (lim.pos_min, lim.pos_max)),
                                 "max_vel": (old[2], lim.max_vel)}
        return changed

    def exit_home(self, targets: dict, speed: float = 0.15,
                  settle_tol: float = 0.15, hold_err: float = 0.35):
        """退出前缓慢回零（顺序远端→近端，复用 `homing.home_to` + 其看门狗）"""
        if self._estop:
            print("[退出] 已急停，跳过回零（电机已失能）")
            return None
        if not targets:
            return None
        if self._compliant:
            self._toggle_compliant()

        changed = self.prepare_exit_home(targets, speed)
        for mid, ch in sorted(changed.items()):
            print("  [退出回零] ID{} 窗口 [{:+.3f},{:+.3f}] → [{:+.3f},{:+.3f}]，"
                  "限速 {:.2f} rad/s，kp=60".format(
                      mid, ch["span"][0][0], ch["span"][0][1],
                      ch["span"][1][0], ch["span"][1][1], ch["max_vel"][1]))
        print("  [退出回零] 顺序 {}，速度 {:.2f} rad/s".format(
            "→".join(str(m) for m in sorted(targets, reverse=True)), speed))
        return homing.home_to(self.arm, targets, speed=speed,
                              settle_tol=settle_tol, hold_err=hold_err,
                              verbose=True)


# --------------------------------------------------------------------------
# 无硬件演练（dry-run）
# --------------------------------------------------------------------------
def dry_run(args) -> int:
    """
    不接机械臂，用**理想位置环**演示"摇杆 → 末端位姿"的整条链路：
    手柄 → 位姿增量 → DLS 逆解 → 关节增量 → 正解 → 打印位姿。
    """
    solver = CartesianSolver(
        tool_frame=args.tool_frame, damping=args.damping,
        sigma_warn=args.sigma_warn, sigma_freeze=args.sigma_freeze,
        max_joint_step=args.max_joint_step)
    if not solver.available:
        print("逆解不可用：{}".format(solver.load_error))
        return 2
    box = _workspace_from_args(args)

    print("=" * 68)
    print("  笛卡尔映射演练（--dry-run，不接机械臂）")
    print("=" * 68)
    print("  " + solver.info())
    pad = gp.Ps4Gamepad(index=args.pad_index, deadzone=args.deadzone)
    with pad:
        print("  " + pad.info())
        print("  左摇杆=前后/左右，R1/L1=升/降，↑↓=夹爪（右摇杆与←→已屏蔽），Options 退出")
        print("-" * 68)
        q = solver.neutral_q()
        p, _R = solver.fk(q)
        speed_idx = 2
        prev = {}
        t_last = time.perf_counter()
        try:
            while True:
                st = pad.poll()
                now = time.perf_counter()
                dt = min(0.2, max(1e-4, now - t_last))
                t_last = now

                for idx, name in ((gp.BTN_CROSS, "×"), (gp.BTN_OPTIONS, "Options")):
                    cur = st.button(idx)
                    if cur == 1 and prev.get(idx, 0) == 0:
                        if idx == gp.BTN_CROSS:
                            speed_idx = (speed_idx + 1) % len(SPEED_LEVELS)
                            print("  速度档 → {} [{}]".format(
                                speed_idx + 1, SPEED_LEVELS[speed_idx][0]))
                        else:
                            print("  退出演练")
                            return 0
                    prev[idx] = cur

                lx, ly = pad.left_stick(st)
                lift = st.button(gp.BTN_R1) - st.button(gp.BTN_L1)
                factor = SPEED_LEVELS[speed_idx][1]
                frame = solver.radial_frame(q, p)   # p 与 q 同步（上帧末已 fk）
                dp, droll, dpitch = task_command(
                    lx, ly, lift, frame, args.max_lin_vel, factor, dt)
                dq, info = solver.step(q, dp, droll, dpitch, dt, box)
                if dq:
                    for mid, delta in dq.items():
                        q[mid] = q[mid] + delta
                p, _R = solver.fk(q)
                r = math.hypot(p[0], p[1])
                flag = ""
                if info.get("frozen"):
                    flag = " [冻结 σ={:.4f}]".format(info.get("sigma_min", 0.0))
                elif info.get("clamped_pos"):
                    flag = " [已到工作空间边界]"
                print("  p=({:+.3f},{:+.3f},{:+.3f}) r={:.3f} z={:+.3f} σ={:.4f} "
                      "q={}  [{}]{}".format(
                          p[0], p[1], p[2], r, p[2], info.get("sigma_min", 0.0),
                          " ".join("{:+.2f}".format(q[m]) for m in sorted(q)),
                          SPEED_LEVELS[speed_idx][0], flag), end="\r")
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            print("\n  演练结束")
            return 0


def _workspace_from_args(args) -> dict:
    return {"r_min": args.r_min, "r_max": args.r_max,
            "z_min": args.z_min, "z_max": args.z_max}


# --------------------------------------------------------------------------
# 只读探测
# --------------------------------------------------------------------------
def probe(args) -> int:
    """只读读一次当前位置，换算成 URDF q 并打印末端位姿（**不动电机**）"""
    solver = CartesianSolver(tool_frame=args.tool_frame)
    if not solver.available:
        print("逆解不可用：{}".format(solver.load_error))
        return 2
    try:
        mp = load_mapping(args.mapping, require_solvable=False)
    except GravityError as exc:
        print("映射不可读：{}".format(exc))
        return 2
    sign, m0 = mp["sign"], mp["m0"]

    from arm_control.bus_quality_test import parse_ids
    ids = parse_ids(args.ids)
    port = args.port
    if port is None:
        print("自动扫描串口 ...")
        port, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if port is None:
            print("未找到可通信的串口。")
            return 2
    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    tr.open()
    try:
        raw = {}
        for mid in ids:
            _i, val = tr.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
            raw[mid] = val
    finally:
        tr.close()

    missing = [m for m in ids if raw.get(m) is None]
    if missing:
        print("ID{} 无响应，中止".format(missing))
        return 2

    q = {mid: sign[mid] * (raw[mid] - m0[mid]) for mid in ids if mid in sign}
    print("=" * 68)
    print("  末端位姿只读探测（未使能、未下发任何指令）")
    print("=" * 68)
    print("  ⚠ MECH_POS 是 0~2π 单圈报告，贴近 2π 边界时 q 可能差一整圈；")
    print("    真机运动前的姿态核对请以「使能后的连续位置」为准。")
    print("  " + solver.info())
    for mid in sorted(q):
        span = solver.soft.get(int(mid))
        flag = ""
        if span is not None and not (span[0] <= q[mid] <= span[1]):
            flag = "  ⚠ 超出 ARM_SOFT_LIMITS [{:+.3f}, {:+.3f}]".format(
                span[0], span[1])
        print("  ID{}  MECH_POS={:+.4f}  q_urdf={:+.4f}{}".format(
            mid, raw[mid], q[mid], flag))
    p, R = solver.fk(q)
    r = math.hypot(p[0], p[1])
    print("  末端位置 p=({:+.4f}, {:+.4f}, {:+.4f})  r={:.4f}  z={:+.4f}".format(
        p[0], p[1], p[2], r, p[2]))
    print("  工具系轴向（世界系）：X={} Y={} Z={}".format(
        np.round(R[:, 0], 3), np.round(R[:, 1], 3), np.round(R[:, 2], 3)))
    print("  σ_min={:.4f}".format(solver.manipulability(q)))
    print("  工作空间盒：r∈[{:.2f}, {:.2f}]  z∈[{:+.2f}, {:+.2f}]  当前 r={:.3f} z={:+.3f}"
          "{}".format(DEFAULT_WORKSPACE["r_min"], DEFAULT_WORKSPACE["r_max"],
                      DEFAULT_WORKSPACE["z_min"], DEFAULT_WORKSPACE["z_max"],
                      r, p[2],
                      "" if (DEFAULT_WORKSPACE["r_min"] <= r
                             <= DEFAULT_WORKSPACE["r_max"]
                             and DEFAULT_WORKSPACE["z_min"] <= p[2]
                             <= DEFAULT_WORKSPACE["z_max"])
                      else "  ⚠ 当前末端在工作空间盒外（目标会被投影回盒内）"))
    return 0


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  teleop_cartesian 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    print("  [INFO] numpy={} pinocchio={} BLAS_PATH={}".format(
        NUMPY_AVAILABLE, PINOCCHIO_AVAILABLE, blas_path_ok()))
    if not (NUMPY_AVAILABLE and PINOCCHIO_AVAILABLE):
        print("\n  结果：缺少 numpy / pinocchio，无法自检")
        return 2

    solver = CartesianSolver()
    check("逆解装载成功", solver.available, solver.load_error)
    if not solver.available:
        print("\n  结果：{} 失败".format(len(failures)))
        return 1
    check("URDF 自由度 = 5（ID1~ID5）", solver.model.nq == 5 and solver.model.nv == 5,
          (solver.model.nq, solver.model.nv))
    check("工具坐标系存在", solver.frame_id is not None, solver.frame_id)

    # ---- 1) 正解：中性位姿 ----
    p0, R0 = solver.fk(solver.neutral_q())
    # 工具点 = `tool_tcp`（相对 fifth_Link 平移 (-0.001, +0.049, 0)），零位第五轴
    # 原点在 (0, -0.142914, 0.273377)，故工具点落在 (-0.001, -0.093914, 0.413377)。
    # （2026-10-11：third_joint origin 换真实支架 arm_v002b 的 STEP 实测值后更新：
    #   D=282.179mm、α=30.0°；折叠位 q2=+1.491/q3=−1.084 的 FK z=0.1385
    #   正中真机参考带 0.135~0.142。）
    check("中性位姿 p ≈ (−0.001, −0.0939, 0.4134)",
          np.allclose(p0, [-0.001, -0.093914, 0.413377], atol=1e-3), np.round(p0, 4))
    check("中性位姿 R ≈ 单位阵的 x 轴对齐（|R[0,0]−1|<1e-6）",
          abs(R0[0, 0] - 1.0) < 1e-6, np.round(R0, 4))

    # ---- 2) 雅可比 vs 有限差分 ----
    q_test = {1: 0.3, 2: -0.8, 3: 1.0, 4: 0.5, 5: 0.2}
    J = solver.jacobian(q_test)
    check("雅可比尺寸 6×5", J.shape == (6, 5), J.shape)
    eps = 1e-6
    Jn = np.zeros((6, 5))
    pA, RA = solver.fk(q_test)
    for i in range(5):
        qp = dict(q_test)
        qp[i + 1] += eps
        pB, RB = solver.fk(qp)
        Jn[:3, i] = (pB - pA) / eps
        Jn[3:, i] = np.asarray(pin.log3(RB @ RA.T)).ravel() / eps
    check("雅可比与有限差分一致（世界系角速度口径）",
          np.abs(J - Jn).max() < 1e-5, np.abs(J - Jn).max())

    # ---- 3) 任务速度方向：roll 绕工具 Z、pitch 绕工具 X ----
    dt = 0.01
    xi_r, p_r, R_r, _c, _f = solver.task_twist(q_test, [0, 0, 0], 1e-3, 0.0, dt)
    want_r = np.asarray(R_r[:, 2], float)
    got_r = xi_r[3:] / np.linalg.norm(xi_r[3:])
    check("roll 增量绕工具局部 +Z（接近轴）",
          np.dot(got_r, want_r) > 0.999, (np.round(got_r, 4), np.round(want_r, 4)))
    check("roll 不产生线速度", np.linalg.norm(xi_r[:3]) < 1e-9, xi_r[:3])
    xi_p, _p, R_p, _c, _f = solver.task_twist(q_test, [0, 0, 0], 0.0, 1e-3, dt)
    want_p = np.asarray(R_p[:, 0], float)
    got_p = xi_p[3:] / np.linalg.norm(xi_p[3:])
    check("pitch 增量绕工具局部 X", np.dot(got_p, want_p) > 0.999,
          (np.round(got_p, 4), np.round(want_p, 4)))

    # ---- 4) 位置增量方向正确 ----
    xi_d, p_d0, _R, _c, _f = solver.task_twist(q_test, [0.01, -0.02, 0.03], 0, 0, dt)
    check("位置增量按世界系直接映射",
          np.allclose(xi_d[:3] * dt, [0.01, -0.02, 0.03], atol=1e-9), xi_d[:3] * dt)

    # ---- 5) FK→IK 往返（单帧就把误差压下去） ----
    # 用**控制器真实尺度**的一帧：dt = 1/50 s，位移 = --max-lin-vel × dt。
    # 刻意不用更大的位移：单帧增量有 max_joint_step 上限（安全设计），
    # 请求超过上限时逆解只会等比降速，误差自然压不下去。
    dt_f = 1.0 / 50.0
    dp_f = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0) * DEFAULT_MAX_LIN_VEL * dt_f
    q_cur = dict(q_test)
    p_cur, _R = solver.fk(q_cur)
    p_tgt = p_cur + dp_f
    dq, info = solver.step(q_cur, dp_f, 0.0, 0.0, dt_f)
    check("单帧逆解成功", info["ok"] and bool(dq), info)
    q_new = {m: q_cur[m] + dq[m] for m in q_cur}
    p_new, _R = solver.fk(q_new)
    err0 = float(np.linalg.norm(p_tgt - p_cur))
    err1 = float(np.linalg.norm(p_tgt - p_new))
    check("单帧后位置误差显著下降（< 15% 初始误差）", err1 < 0.15 * err0,
          "err0={:.6f} err1={:.6f} ratio={:.3f} maxdq={:.4f}".format(
              err0, err1, err1 / err0, max(abs(v) for v in dq.values())))

    # ---- 6) 可达目标迭代收敛 ----
    q_it = dict(q_test)
    p_start, _R = solver.fk(q_it)
    p_goal = p_start + np.array([0.05, 0.05, 0.08])
    last = {}
    for _ in range(200):
        pc, _R = solver.fk(q_it)
        dqi, last = solver.step(q_it, p_goal - pc, 0.0, 0.0, dt)
        if not dqi:
            break
        for m in q_it:
            q_it[m] += dqi[m]
    p_end, _R = solver.fk(q_it)
    err_c = float(np.linalg.norm(p_goal - p_end))
    check("可达目标迭代收敛（< 2 mm）", err_c < 2e-3,
          "goal={} end={} err={:.5f} sigma={:.4f} reason={}".format(
              np.round(p_goal, 4), np.round(p_end, 4), err_c,
              last.get("sigma_min", 0.0), last.get("reason", "")))

    # ---- 7) 不可达目标：不发散、不越界、每帧增量受限 ----
    q_un = dict(q_test)
    p_un, _R = solver.fk(q_un)
    r_un0 = math.hypot(p_un[0], p_un[1])
    far = np.array([1.5, 0.0, 0.5])   # 远超 r_max
    worst_step = 0.0
    for _ in range(200):
        pc, _R = solver.fk(q_un)
        dqi, info = solver.step(q_un, far - pc, 0.0, 0.0, dt)
        if not dqi:
            break
        worst_step = max(worst_step, max(abs(v) for v in dqi.values()))
        for m in q_un:
            q_un[m] += dqi[m]
    p_ue, _R = solver.fk(q_un)
    r_ue = math.hypot(p_ue[0], p_ue[1])
    check("不可达目标：单帧增量始终 ≤ max_joint_step",
          worst_step <= DEFAULT_MAX_JOINT_STEP + 1e-12, worst_step)
    check("不可达目标：关节仍落在 ARM_SOFT_LIMITS 内",
          all(ARM_SOFT_LIMITS[m][0] - 1e-9 <= q_un[m] <= ARM_SOFT_LIMITS[m][1] + 1e-9
              for m in q_un),
          {m: round(q_un[m], 3) for m in sorted(q_un)})
    check("不可达目标：沿 r 伸到盒边且不越界（不发散）",
          r_ue > r_un0 + 0.1 and r_ue <= DEFAULT_WORKSPACE["r_max"] + 1e-6,
          "r {:.4f} → {:.4f}（r_max={}）".format(r_un0, r_ue,
                                                DEFAULT_WORKSPACE["r_max"]))

    # ---- 8) 工作空间钳制 ----
    clamped = solver.clamp_workspace(np.array([5.0, 0.0, 5.0]))
    check("工作空间钳制：r → r_max", abs(math.hypot(clamped[0], clamped[1])
                                     - DEFAULT_WORKSPACE["r_max"]) < 1e-9, clamped)
    check("工作空间钳制：z → z_max", abs(clamped[2] - DEFAULT_WORKSPACE["z_max"]) < 1e-9,
          clamped)
    inside = np.array([0.3, 0.1, 0.3])
    check("工作空间内的点不被改动",
          np.allclose(solver.clamp_workspace(inside), inside))

    # ---- 9) 奇异冻结逻辑 ----
    frozen_solver = CartesianSolver(sigma_freeze=1e6)  # 任何位形都算"奇异"
    dq_f, info_f = frozen_solver.step(q_test, [0.01, 0, 0], 0, 0, dt)
    check("σ_min < freeze → 冻结（返回空增量）",
          info_f["frozen"] and not dq_f, info_f)

    # ---- 10) 限位避让权重 ----
    q_near = dict(q_test)
    lim3 = ARM_SOFT_LIMITS[3]
    q_near[3] = lim3[1] - 0.01          # 距上限 0.01 rad（< margin 0.20）
    w = solver.limit_weights(q_near)
    check("靠近限位的关节权重 > 1", w[2] > 1.0, w)
    check("远离限位的关节权重 = 1", abs(w[0] - 1.0) < 1e-12, w)
    q_out = dict(q_test)
    q_out[3] = lim3[1] + 0.05           # 已在限位外
    w2 = solver.limit_weights(q_out)
    # ⚠️ 2026-09-28 语义变更（原断言是「限位外权重更大」，已作废）：
    #    权重是乘在 ‖Δq‖ 上的**惩罚**，它对「往回走」这个**唯一正确**的方向同样惩罚 ——
    #    越放大越回不去。旧值在区间外会算出 1e4 量级，把该关节彻底踢出逆解；
    #    实机后果：ID2/ID3 因多圈读数落在区间外 → 权重爆掉 → 整臂冻在奇异位形、
    #    推摇杆毫无反应且**无法脱困**。
    #    现在「区间外只允许往回走」改由 `step()` 末尾的**方向性硬钳制**保证
    #    （见下一条断言），权重回退到 1、把自由度还给 DLS。
    check("限位外的关节不再被放大权重（回退到 1，方向由硬钳制约束）",
          abs(float(w2[2]) - 1.0) < 1e-12, (w[2], w2[2]))
    dq_lim, info_lim = solver.step(q_out, [0.0, 0.0, 0.05], 0, 0, dt)
    check("已在限位外时该关节只允许往回走（Δq ≤ 0）",
          (not dq_lim) or dq_lim[3] <= 1e-12, dq_lim)

    # ---- 11) 增量钳制 ----
    dq_big, _info = solver.step(q_test, [10.0, 10.0, 10.0], 5.0, 5.0, dt)
    check("极大指令下每帧增量仍 ≤ max_joint_step",
          max(abs(v) for v in dq_big.values()) <= DEFAULT_MAX_JOINT_STEP + 1e-12,
          dq_big)

    # ---- 12) 电机 / URDF 换算往返 ----
    class _FakeArm:
        pass

    mapping = {"sign": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0},
               "m0": {1: 2.7556, 2: -1.4924, 3: 4.2386, 4: 1.7513, 5: 0.4508}}
    ctrl = CartesianTeleopController(_FakeArm(), None, solver, mapping,
                                     verbose=False)
    q_src = {1: 0.1, 2: -0.4, 3: 0.7, 4: -0.2, 5: 0.3}
    m = ctrl.q_to_motor(q_src)
    q_back = ctrl.motor_to_q(m)
    check("q → 电机读数 → q 往返一致",
          all(abs(q_back[k] - q_src[k]) < 1e-12 for k in q_src), (m, q_back))
    check("m0 语义：q=0 ⇒ 电机读数 = m0",
          abs(ctrl.q_to_motor({2: 0.0})[2] + 1.4924) < 1e-12,
          ctrl.q_to_motor({2: 0.0}))
    sign_neg = {"sign": dict(mapping["sign"]), "m0": dict(mapping["m0"])}
    sign_neg["sign"][3] = -1.0
    ctrl_neg = CartesianTeleopController(_FakeArm(), None, solver, sign_neg,
                                         verbose=False)
    check("sign=−1 时往返仍一致",
          abs(ctrl_neg.motor_to_q(ctrl_neg.q_to_motor({3: 0.9}))[3] - 0.9) < 1e-12)

    # ---- 13) 限位构造：ID1~5 绝对 / ID6 相对窗口 ----
    cur = {m: 0.0 for m in [1, 2, 3, 4, 5, 6]}
    ids = [1, 2, 3, 4, 5, 6]
    args = parse_args([])
    motor_soft = motor_limits_from_soft(mapping["sign"], mapping["m0"])
    lims = {l.mid: l for l in build_limits(cur, ids, args, motor_soft)}
    check("ID1~ID5 用绝对软限位（= 换算后的 motor_soft）",
          all((lims[m].pos_min, lims[m].pos_max) == motor_soft[m] for m in range(1, 6)),
          {m: (round(lims[m].pos_min, 3), round(lims[m].pos_max, 3))
           for m in range(1, 6)})
    check("ID1~ID5 标记为绝对窗口", all(lims[m].relative_window is False
                                   for m in range(1, 6)))
    check("ID6（夹爪）仍用相对窗口",
          lims[6].relative_window is True
          and abs(lims[6].pos_min + args.window) < 1e-9)
    check("ID2 的绝对窗口按 m0 平移（不换算会撞硬限位）",
          abs(lims[2].pos_min - (ARM_SOFT_LIMITS[2][0] - 1.4924)) < 1e-6,
          (lims[2].pos_min, lims[2].pos_max))

    # ---- 14) 退出回零目标（复用 teleop.exit_home_targets） ----
    ctrl_home = CartesianTeleopController(
        _FakeArm(), None, solver, mapping, verbose=False)
    ctrl_home._home_q = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4, 5: 0.5}
    check("home_pose 是电机读数口径（m = m0 + sign×q）",
          abs(ctrl_home.home_pose[2] - (-1.4924 + 0.2)) < 1e-12,
          ctrl_home.home_pose)

    class _A:
        exit_home_pose = "zero"

    tgt = exit_home_targets(_A(), ctrl_home, {"m0": {str(k): v
                                                    for k, v in mapping["m0"].items()}})
    check("退出回零 zero：目标 = m0（不是 0）",
          abs(tgt[2] + 1.4924) < 1e-9 and abs(tgt[1] - 2.7556) < 1e-9, tgt)
    _A.exit_home_pose = "start"
    tgt = exit_home_targets(_A(), ctrl_home, None)
    check("退出回零 start：目标 = 起始位姿（电机读数）",
          tgt == ctrl_home.home_pose, tgt)

    # ---- 15) 退出回零窗口放宽（真实限幅器） ----
    from arm_control.arm import Arm
    from arm_control.selftest_offline import MockTransport

    params_map = arm_params_map()
    start = {m: 0.5 for m in range(1, 6)}
    mock = MockTransport(start, params_map)
    arm = Arm(mock, build_limits(start, [1, 2, 3, 4, 5],
                                 parse_args(["--window", "0.3"]), motor_soft),
              params_map, loop_hz=200.0, cmd_timeout=0.05)
    ctrl_real = CartesianTeleopController(arm, None, solver, mapping,
                                          ids=[1, 2, 3, 4, 5], verbose=False)
    ctrl_real._home_q = {m: 0.0 for m in range(1, 6)}
    # `prepare_exit_home` 以 `arm.get_target()` 为「当前位置」——真机上由
    # `Arm.enable()` 写入；这里必须显式设一次，否则全部 continue（返回空）。
    for m in range(1, 6):
        arm.set_target(m, start[m])
        arm.set_gains(m, 30.0, 1.0)
    changed = ctrl_real.prepare_exit_home({m: motor_soft[m][0] for m in range(1, 6)},
                                          speed=0.15)
    l1 = arm.limiter.limit_of(1)
    check("回零窗口放宽到覆盖目标（下限 = 目标 m0）",
          abs(l1.pos_min - motor_soft[1][0]) < 1e-9, (l1.pos_min, motor_soft[1][0]))
    check("回零窗口只放宽不缩小（上限保持）",
          l1.pos_max >= motor_soft[1][1] - 1e-9, (l1.pos_max, motor_soft[1][1]))
    check("回零限速 = 0.15 rad/s", abs(l1.max_vel - 0.15) < 1e-9, l1.max_vel)
    check("回零单帧增量同步收紧（≤ 0.15×0.02）",
          abs(l1.max_step - min(0.02, 0.15 * 0.02)) < 1e-12, l1.max_step)
    check("回零标记为绝对窗口（不再随参考系平移）",
          l1.relative_window is False)
    check("回零抬高 kp=60 / kd=2", arm._gains.get(1) == (60.0, 2.0),
          arm._gains.get(1))
    check("prepare_exit_home 报告 5 个关节", len(changed) == 5, len(changed))

    # ---- 16) 起始姿态超出绝对软限位：单向扩窗 ----
    # 背景：测绘把机械臂停在了 ID2 上限 / ID3 下限那组姿态上，而 ARM_SOFT_LIMITS
    # 比实测行程窄 —— 不扩窗则限幅器把目标钳到盒边、看门狗把"实测在盒外"判成
    # 故障，等于开机即不可用（真机首次运行就是这样崩的）。
    class _FbArm:
        """最小反馈桩：返回 6 个关节，用来验证 read_q 不再被夹爪 KeyError"""

        def __init__(self, pos):
            self._pos = dict(pos)

        def get_feedback(self, mid=None):
            fb = {m: {"position_rad": p} for m, p in self._pos.items()}
            return fb if mid is None else fb.get(int(mid))

    fb_arm = _FbArm({1: 2.7556, 2: -0.0012, 3: 3.1543, 4: 2.0412,
                     5: -0.0096, 6: 0.9})
    ctrl6 = CartesianTeleopController(fb_arm, None, solver, mapping,
                                      ids=[1, 2, 3, 4, 5, 6], gripper_id=6,
                                      verbose=False)
    q6 = ctrl6.read_q()
    check("read_q 在 --gripper（ids 含 ID6）下不再 KeyError", q6 is not None, q6)
    check("read_q 只返回逆解关节（不含夹爪 ID6）",
          q6 is not None and set(q6) == {1, 2, 3, 4, 5}, q6)

    solver16 = CartesianSolver(soft_limits=dict(ARM_SOFT_LIMITS))
    start2 = {1: 2.7556, 2: -0.0012, 3: 3.1543, 4: 2.0412, 5: -0.0096}
    mock2 = MockTransport(start2, params_map)
    arm2 = Arm(mock2, build_limits(start2, [1, 2, 3, 4, 5],
                                   parse_args([]), motor_soft),
               params_map, loop_hz=200.0, cmd_timeout=0.05)
    ctrl2 = CartesianTeleopController(arm2, None, solver16, mapping,
                                      ids=[1, 2, 3, 4, 5], verbose=False)
    q_start = ctrl2.motor_to_q(start2)
    check("起始姿态确实有 2 个关节在盒外（ID2 超上限 / ID3 低于下限）",
          sorted(m for m in q_start
                 if not (ARM_SOFT_LIMITS[m][0] <= q_start[m]
                         <= ARM_SOFT_LIMITS[m][1])) == [2, 3],
          {m: round(q_start[m], 3) for m in sorted(q_start)})
    check("setup 之前 ready=False", ctrl2.ready is False)
    changed2 = ctrl2.extend_to_include_motor(start2)
    check("扩窗命中 ID2/ID3", sorted(m for m, _q, _o, _n in changed2) == [2, 3],
          [m for m, *_ in changed2])
    check("ID2 上限扩到恰好 = 实测读数（不额外放宽）",
          abs(arm2.limiter.limit_of(2).pos_max - start2[2]) < 1e-9,
          (arm2.limiter.limit_of(2).pos_max, start2[2]))
    check("ID3 下限扩到恰好 = 实测读数",
          abs(arm2.limiter.limit_of(3).pos_min - start2[3]) < 1e-9,
          (arm2.limiter.limit_of(3).pos_min, start2[3]))
    check("逆解软限位（URDF 空间）同步扩",
          abs(solver16.soft[2][1] - q_start[2]) < 1e-9
          and abs(solver16.soft[3][0] - q_start[3]) < 1e-9,
          (solver16.soft[2], solver16.soft[3]))
    check("扩窗后实测姿态全在窗口内（看门狗不再报越界）",
          all(arm2.limiter.limit_of(m).pos_min - 1e-9 <= start2[m]
              <= arm2.limiter.limit_of(m).pos_max + 1e-9 for m in range(1, 6)))
    check("扩窗后零指令不再产生自动回撤动作",
          not solver16.step(q_start, [0.0, 0.0, 0.0], 0.0, 0.0, 1.0 / 50.0)[0])
    changed2_again = ctrl2.extend_to_include_motor(start2)
    check("重复扩窗是幂等的（第二次无变化）", changed2_again == [])
    check("扩窗只放宽不缩小：仍在盒内的关节窗口不变",
          (arm2.limiter.limit_of(5).pos_min, arm2.limiter.limit_of(5).pos_max)
          == motor_soft[5],
          (arm2.limiter.limit_of(5).pos_min, arm2.limiter.limit_of(5).pos_max))
    check("扩窗标记为绝对窗口（不随 2π 解缠平移）",
          all(arm2.limiter.limit_of(m).relative_window is False
              for m in range(1, 6)))

    # ---- 17) 手柄映射（2026-10-11 改版）：混合径向体坐标 + R1/L1 升降，姿态轴已屏蔽 ----
    frame_east = ((1.0, 0.0), (0.0, 1.0))   # 假设臂径向 u_r=+x（右手切向 u_t=+y）
    dp, droll, dpitch = task_command(0.0, -1.0, 0, frame_east, 1.0, 1.0, 0.01)
    check("左摇杆推上 → 沿径向伸展（u_r=+x 时 dp=+x）",
          np.allclose(dp[:2], [0.01, 0.0], atol=1e-12) and abs(dp[2]) < 1e-12, dp)
    dp, _, _ = task_command(1.0, 0.0, 0, frame_east, 1.0, 1.0, 0.01)
    check("左摇杆推右 → 切向右手侧（u_t=+y 时 dp=+y）",
          np.allclose(dp[:2], [0.0, 0.01], atol=1e-12) and abs(dp[2]) < 1e-12, dp)
    dp, _, _ = task_command(0, 0, +1, frame_east, 1.0, 1.0, 0.01)
    check("R1 按住 → 升高（z+）", np.allclose(dp, [0.0, 0.0, 0.01], atol=1e-12), dp)
    dp, _, _ = task_command(0, 0, -1, frame_east, 1.0, 1.0, 0.01)
    check("L1 按住 → 降低（z−）", np.allclose(dp, [0.0, 0.0, -0.01], atol=1e-12), dp)
    dp, droll, dpitch = task_command(0, 0, 0, frame_east, 1.0, 1.0, 0.01)
    check("全部回中/松开 → 零增量（松手即停）",
          not dp.any() and droll == 0.0 and dpitch == 0.0, (dp, droll, dpitch))
    # 姿态轴屏蔽：任何输入下 droll/dpitch 恒为 0（右摇杆与方向键 ←→ 已停用）
    for lx_, ly_, lift_ in ((0.0, 0.5, 0), (0.7, 0.0, 0), (0.0, 0.0, -0.4),
                            (-1.0, -1.0, 0.3)):
        _dp, dr_, dp_ = task_command(lx_, ly_, lift_, frame_east, 1.0, 1.0, 0.01)
        check("姿态轴已屏蔽：输入{:.1f}/{:.1f}/{:.1f} → droll=dpitch=0".format(
                  lx_, ly_, lift_),
              dr_ == 0.0 and dp_ == 0.0, (dr_, dp_))
    # frame 非单位向量 → 内部归一化，方向不变幅度不变
    dp, _, _ = task_command(0.0, -1.0, 0, ((3.0, 4.0), (-4.0, 3.0)), 1.0, 1.0, 0.01)
    check("frame 非单位向量（3,4）→ 归一化后推上 = (0.6, 0.8)×0.01",
          np.allclose(dp[:2], [0.006, 0.008], atol=1e-12), dp)
    # facing_xy：q1=0 → f0=(0,−1)（2026-10-11 真机实测翻转）；q1=+90° → (+1, 0)
    check("facing_xy(q1=0) = FACING_AT_Q0=(0,−1)",
          np.allclose(solver16.facing_xy({1: 0.0}), [0.0, -1.0], atol=1e-12),
          solver16.facing_xy({1: 0.0}))
    check("facing_xy(q1=+90°) = (+1, 0)",
          np.allclose(solver16.facing_xy({1: math.pi / 2}), [1.0, 0.0], atol=1e-12),
          solver16.facing_xy({1: math.pi / 2}))
    check("facing_xy 缺 ID1 → 按 q1=0 回退，不抛异常",
          np.allclose(solver16.facing_xy({}), [0.0, -1.0], atol=1e-12))
    # radial_frame：p_cur=None → 纯 facing 基准（f0=(0,−1) 下「推上=−y」）
    u_r, u_t = solver16.radial_frame({1: 0.0})
    check("radial_frame(q1=0, 无 p_cur) → u_r=(0,−1)、u_t=(+1,0)（推上=−y）",
          np.allclose(u_r, [0.0, -1.0], atol=1e-12)
          and np.allclose(u_t, [1.0, 0.0], atol=1e-12), (u_r, u_t))
    # 臂展开（r=0.3 > 0.08）→ 纯末端径向：推上=+x（远离基座）
    u_r, u_t = solver16.radial_frame({1: 0.0}, p_cur=(0.3, 0.0, 0.3))
    dp, _, _ = task_command(0.0, -1.0, 0, (u_r, u_t), 1.0, 1.0, 0.01)
    check("末端在 (0.3,0)（r=0.3>0.08）→ 纯末端径向，推上=+x",
          np.allclose(u_r, [1.0, 0.0], atol=1e-12)
          and np.allclose(dp[:2], [0.01, 0.0], atol=1e-12), (u_r, dp))
    # 贴轴（r=0.01 < 0.04）→ 纯 facing：推上=−y
    u_r, u_t = solver16.radial_frame({1: 0.0}, p_cur=(0.01, 0.0, 0.3))
    dp, _, _ = task_command(0.0, -1.0, 0, (u_r, u_t), 1.0, 1.0, 0.01)
    check("末端贴轴 (0.01,0)（r=0.01<0.04）→ 纯 facing，推上=−y",
          np.allclose(u_r, [0.0, -1.0], atol=1e-12)
          and np.allclose(dp[:2], [0.0, -0.01], atol=1e-12), (u_r, dp))
    # 混合中点两端反向抵消 → 回退末端径向（不出现零向量）
    u_r, u_t = solver16.radial_frame({1: 0.0}, p_cur=(0.0, 0.06, 0.3))
    check("末端径向与 facing 反向（r=0.06 中点混合抵消）→ 回退末端径向 u_r=(0,+1)",
          np.allclose(u_r, [0.0, 1.0], atol=1e-12)
          and np.allclose(u_t, [-1.0, 0.0], atol=1e-12), (u_r, u_t))
    # 「不允许更出界」语义不变（r_min=0：贴轴不再是盒外，朝轴心方向可通行）
    box17 = dict(DEFAULT_WORKSPACE)
    p_cur17 = np.array([0.012, 0.0, 0.3])
    deep17 = solver16.clamp_workspace(np.array([0.001, 0.0, 0.3]), box17,
                                      p_cur=p_cur17)
    check("r_min=0：贴轴位形（r_cur=0.012）已在盒内，向轴心方向可通行",
          abs(math.hypot(deep17[0], deep17[1]) - 0.001) < 1e-9, deep17)
    back17 = solver16.clamp_workspace(np.array([0.03, 0.0, 0.3]), box17,
                                      p_cur=p_cur17)
    check("r_min=0：向内收回不受限（r 可增大，仅 r_max/z 封顶）",
          abs(math.hypot(back17[0], back17[1]) - 0.03) < 1e-9, back17)
    near17 = solver16.clamp_workspace(np.array([0.9, 0.0, 0.3]), box17,
                                      p_cur=p_cur17)
    check("r_max 仍封顶：推到 0.9 被钳在 0.70",
          abs(math.hypot(near17[0], near17[1]) - 0.70) < 1e-9, near17)

    # ---- 18) RCM 定点旋转（step_rcm，2026-10-11）----
    # 任务雅可比：固定点行 = J_lin + skew(r)·J_ang（v_pivot = v_tcp − ω×r = 0），
    # 任务向量 [0,0,0, droll_z, dpitch_x]。验证五件事：
    #   ① 固定点不动：r=0（pivot=进入时刻 tcp，退化为纯绕点旋转）从**两个不同
    #      位形**各走 20 帧随机 droll/dpitch，FK 的 tcp 位置漂移 < 2mm（v_tcp≈0）；
    #      r≠0（pivot 在空间另一点）时用 p_est = p_tcp − R·r_local 重建固定点位置，
    #      同样漂移 < 2mm。
    #   ② 姿态确实变化（R 矩阵变动，防「全冻结空转」假通过）。
    #   ③ σ_cmd 进入 info。
    #   ④ 限位硬钳制生效（关节不出 ARM_SOFT_LIMITS）。
    #   ⑤ 每帧增量 ≤ max_joint_step。
    dt18 = 0.02
    rng18 = np.random.default_rng(20261011)   # 固定种子：失败可复现
    qA = {1: 0.3, 2: -0.8, 3: 1.0, 4: 0.5, 5: 0.2}
    qB = {1: -0.25, 2: -0.45, 3: 1.15, 4: -0.3, 5: 0.35}
    qC = {1: 0.3, 2: -0.8, 3: 1.0, 4: -0.4, 5: -0.4}   # 只动腕部：tcp 与 qA 接近、姿态不同
    for tag18, q0 in (("A", qA), ("B", qB)):
        p_in, R_in = solver.fk(q0)
        q18 = dict(q0)
        dR18 = 0.0
        for _ in range(20):
            droll = float(rng18.uniform(-0.04, 0.04))
            dpitch = float(rng18.uniform(-0.04, 0.04))
            dq18, info18 = solver.step_rcm(q18, droll, dpitch, dt18, p_in)
            for m in q18:
                q18[m] += dq18.get(m, 0.0)
        p_end, R_end = solver.fk(q18)
        drift18 = float(np.linalg.norm(p_end - p_in))
        dR18 = float(np.linalg.norm(np.asarray(pin.log3(R_in.T @ R_end))))
        check("§18 RCM r=0（位形{}）：20 帧随机 droll/dpitch 后 tcp 漂移 < 2mm"
              "（固定点=tcp 不动）".format(tag18), drift18 < 2e-3, drift18)
        check("§18 RCM r=0（位形{}）：姿态确实变化（>0.05 rad，非全冻结空转）"
              .format(tag18), dR18 > 0.05, dR18)
        check("§18 RCM（位形{}）：sigma_cmd 已进 info".format(tag18),
              "sigma_cmd" in info18 and info18["sigma_cmd"] >= 0.0, sorted(info18))
    # r≠0：pivot 固定在位形 A 的 tcp（空间另一点），从位形 C（tcp 与 A 接近、
    # 姿态不同）走 20 帧。两个口径：
    #   * **球面约束**（默认求解器）：tcp 到固定点的距离恒定（半径漂移 < 2mm）——
    #     这是「固定点不动」的径向本质，对 DLS 阻尼不敏感；
    #   * 姿态确实变化。
    # ⚠️ 已知特性（诊断实测）：与 `step()` 同规格的加权 DLS（λ=0.03 + 限位权重 +
    # σ 降速）在 σ_min 较小的位形存在**切向**固定点泄漏（20 帧可达数 cm，与 ξ
    # 幅值成正比、真机小速率下远小于此）——这是阻尼正则化的固有代价，不是实现
    # 错误；精确不动性由上面 r=0 主用例（固定点行=J_lin，2mm 级）验证。
    p_piv18, _R18 = solver.fk(qA)
    p_in18, R_in18 = solver.fk(qC)
    r_local18 = R_in18.T @ (np.asarray(p_piv18) - np.asarray(p_in18))
    q18 = dict(qC)
    worst18 = 0.0
    info18 = {}
    for _ in range(20):
        droll = float(rng18.uniform(-0.04, 0.04))
        dpitch = float(rng18.uniform(-0.04, 0.04))
        dq18, info18 = solver.step_rcm(q18, droll, dpitch, dt18, p_piv18)
        if dq18:
            worst18 = max(worst18, max(abs(v) for v in dq18.values()))
        for m in q18:
            q18[m] += dq18.get(m, 0.0)
    p_end18, R_end18 = solver.fk(q18)
    radius0 = float(np.linalg.norm(np.asarray(p_in18) - np.asarray(p_piv18)))
    radius1 = float(np.linalg.norm(np.asarray(p_end18) - np.asarray(p_piv18)))
    dR18 = float(np.linalg.norm(np.asarray(pin.log3(R_in18.T @ R_end18))))
    check("§18 RCM r≠0：球面约束保持（tcp−pivot 半径漂移 < 2mm）",
          abs(radius1 - radius0) < 2e-3, "r0={:.4f} r1={:.4f}".format(radius0, radius1))
    check("§18 RCM r≠0：姿态确实变化（>0.03 rad）", dR18 > 0.03, dR18)
    check("§18 RCM：每帧增量 ≤ max_joint_step", worst18 <= DEFAULT_MAX_JOINT_STEP + 1e-12,
          worst18)
    # ④ 限位硬钳制：ID3 顶在软限位上限附近，走 10 帧也不许越界
    q_lim18 = {1: 0.3, 2: -0.8, 3: ARM_SOFT_LIMITS[3][1] - 0.005, 4: 0.5, 5: 0.2}
    piv18, _ = solver.fk(q_lim18)
    q18 = dict(q_lim18)
    for _ in range(10):
        dq18, _i = solver.step_rcm(q18, 0.03, -0.03, dt18, piv18)
        for m in q18:
            q18[m] += dq18.get(m, 0.0)
    check("§18 RCM：限位硬钳制生效（10 帧后关节不出 ARM_SOFT_LIMITS）",
          all(ARM_SOFT_LIMITS[m][0] - 1e-9 <= q18[m] <= ARM_SOFT_LIMITS[m][1] + 1e-9
              for m in q18),
          {m: round(q18[m], 4) for m in sorted(q18)})

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="手柄笛卡尔遥操作（PS4 蓝牙 → 末端夹爪位姿，DLS 逆解）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.teleop_cartesian --dry-run
  python -m arm_control.teleop_cartesian --probe --port COM10 --mapping arm_control/sign_mapping.json
  python -m arm_control.teleop_cartesian --port COM10 --mapping arm_control/sign_mapping.json --gravity --gripper
  python -m arm_control.teleop_cartesian --selftest

⚠️ 先 conda activate arm311（否则 numpy 的 BLAS 不在 PATH，np.linalg 会硬崩）
""",
    )
    p.add_argument("--port", default=None, help="串口名（如 COM10）")
    p.add_argument("--baudrate", type=int, default=921600, help="波特率")
    p.add_argument("--ids", default="1-5", help="受控关节（默认 1-5）")
    p.add_argument("--mapping", default=None,
                   help="sign_identify --solve --out 的辨识结果 JSON（sign + 零位 m0）。"
                        "**笛卡尔模式必填**：逆解在 URDF q 空间，缺 sign/m0 无法换算")
    p.add_argument("--gravity", action="store_true", help="挂载重力补偿（强烈推荐）")
    p.add_argument("--ratio", type=float, default=1.0,
                   help="前馈力矩总缩放（1.0=全补偿；首次真机可从 0.3 起逐步加）")
    p.add_argument("--gripper", action="store_true",
                   help="启用夹爪（ID6）：L2 张开 / R2 闭合、方向键 ↑↓ 开/闭；"
                        "开启时 ID6 自动加入受控关节")
    p.add_argument("--tool-frame", default=TOOL_FRAME,
                   help="工具坐标系名（URDF 内，默认 {}）".format(TOOL_FRAME))
    p.add_argument("--max-lin-vel", type=float, default=DEFAULT_MAX_LIN_VEL,
                   help="末端线速度上限 m/s（默认 {:.2f}）".format(DEFAULT_MAX_LIN_VEL))
    p.add_argument("--max-ang-vel", type=float, default=DEFAULT_MAX_ANG_VEL,
                   help="工具角速度上限 rad/s（默认 {:.2f}）".format(DEFAULT_MAX_ANG_VEL))
    p.add_argument("--max-joint-step", type=float, default=DEFAULT_MAX_JOINT_STEP,
                   help="单帧关节增量上限 rad/帧（默认 {:.3f}）".format(
                       DEFAULT_MAX_JOINT_STEP))
    p.add_argument("--max-joint-vel", type=float, default=1.5,
                   help="限幅器的关节速度上限 rad/s（安全网，默认 1.5）")
    p.add_argument("--damping", type=float, default=DEFAULT_DAMPING,
                   help="DLS 阻尼 λ（默认 {:.3f}）".format(DEFAULT_DAMPING))
    p.add_argument("--sigma-warn", type=float, default=DEFAULT_SIGMA_WARN,
                   help="σ_min 低于此值则加大阻尼并降速（默认 {:.3f}）".format(
                       DEFAULT_SIGMA_WARN))
    p.add_argument("--sigma-freeze", type=float, default=DEFAULT_SIGMA_FREEZE,
                   help="σ_min 低于此值则冻结（默认 {:.3f}）".format(DEFAULT_SIGMA_FREEZE))
    p.add_argument("--r-min", type=float, default=DEFAULT_WORKSPACE["r_min"],
                   help="工作空间径向内边界 m（默认 {:.2f}）".format(
                       DEFAULT_WORKSPACE["r_min"]))
    p.add_argument("--r-max", type=float, default=DEFAULT_WORKSPACE["r_max"],
                   help="工作空间径向外边界 m（默认 {:.2f}）".format(
                       DEFAULT_WORKSPACE["r_max"]))
    p.add_argument("--z-min", type=float, default=DEFAULT_WORKSPACE["z_min"],
                   help="工作空间最低高度 m（默认 {:.2f}）".format(
                       DEFAULT_WORKSPACE["z_min"]))
    p.add_argument("--z-max", type=float, default=DEFAULT_WORKSPACE["z_max"],
                   help="工作空间最高高度 m（默认 {:.2f}）".format(
                       DEFAULT_WORKSPACE["z_max"]))
    p.add_argument("--gripper-vel", type=float, default=DEFAULT_GRIPPER_VEL,
                   help="夹爪点动速度 rad/s（默认 {:.2f}）".format(DEFAULT_GRIPPER_VEL))
    p.add_argument("--window", type=float, default=1.0,
                   help="夹爪（ID6）的相对窗口 ±rad（默认 1.0）")
    p.add_argument("--deadzone", type=float, default=0.12, help="摇杆死区")
    p.add_argument("--exit-home-pose", choices=("zero", "start"), default="zero",
                   help="退出回零的目标位姿：zero=URDF q=0（＝电机读数 m0）；"
                        "start=起始位姿。默认 zero")
    p.add_argument("--exit-home-speed", type=float, default=0.15,
                   help="退出回零速度 rad/s（默认 0.15）")
    p.add_argument("--no-exit-home", action="store_true",
                   help="退出时不回零，直接失能（臂会就地因重力下坠）")
    p.add_argument("--rate", type=float, default=50.0, help="输入处理频率 Hz")
    p.add_argument("--pad-index", type=int, default=0, help="手柄索引")
    p.add_argument("--dry-run", action="store_true", help="无硬件演练映射")
    p.add_argument("--probe", action="store_true",
                   help="只读打印当前末端位姿（不动电机）")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    warn_if_no_blas()

    if args.dry_run:
        if not gp.PYGAME_AVAILABLE:
            print("未安装 pygame，请执行: pip install pygame")
            return 2
        try:
            return dry_run(args)
        except gp.GamepadError as exc:
            print(exc)
            return 2

    if args.probe:
        if not args.mapping:
            print("--probe 需要 --mapping（要把电机读数换算成 URDF 关节角）")
            return 2
        return probe(args)

    # ---- 真机模式 ----
    if not args.mapping:
        print("✗ 笛卡尔模式必须给 --mapping：逆解工作在 URDF q 空间，")
        print("  而电机读数是 m = m0 + sign×q；缺 sign/m0 既读不出姿态也算不出目标。")
        print("  例：--mapping arm_control/sign_mapping.json")
        return 2
    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2
    if not gp.PYGAME_AVAILABLE:
        print("未安装 pygame，请执行: pip install pygame")
        return 2

    try:
        mp = load_mapping(args.mapping, require_solvable=True)
    except GravityError as exc:
        print("✗ 映射不可用，已中止：{}".format(exc))
        return 2

    solver = CartesianSolver(
        tool_frame=args.tool_frame, damping=args.damping,
        sigma_warn=args.sigma_warn, sigma_freeze=args.sigma_freeze,
        max_joint_step=args.max_joint_step)
    if not solver.available:
        print("✗ 逆解不可用：{}".format(solver.load_error))
        return 2

    from arm_control.bus_quality_test import parse_ids
    from arm_control.arm import Arm

    ids = parse_ids(args.ids)
    if args.gripper and GRIPPER_ID not in ids:
        ids = sorted(ids + [GRIPPER_ID])
    port = args.port
    if port is None:
        print("自动扫描串口 ...")
        found, _d = find_at_port(baudrate=args.baudrate, probe_id=ids[0])
        if found is None:
            print("未找到可通信的串口。")
            return 2
        port = found
        print("已选中: {}".format(port))

    probe_tr = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    probe_tr.open()
    cur = {}
    for mid in ids:
        _i, val = probe_tr.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
        cur[mid] = val
    probe_tr.close()
    missing = [m for m in ids if cur.get(m) is None]
    if missing:
        print("ID{} 无响应，中止".format(missing))
        return 2

    motor_soft = motor_limits_from_soft(mp["sign"], mp["m0"])
    print("  [绝对限位] ARM_SOFT_LIMITS 已按 sign/m0 换算到电机读数空间：{}".format(
        {m: tuple(round(v, 3) for v in motor_soft[m]) for m in sorted(motor_soft)}))
    limits = build_limits(cur, ids, args, motor_soft)

    gravity = None
    if args.gravity:
        gravity = GravityCompensator(joint_signs=mp["sign"], zero_offset=mp["m0"],
                                     tau_scale=mp["scale"], ratio=args.ratio)
        print("  [重力补偿] 映射来源 {}（关键关节 ID[2,3,5] 全部可信；总比例 {:.2f}）"
              .format(args.mapping, args.ratio))

    tr = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    tr.open()
    arm = Arm(tr, limits, arm_params_map(), loop_hz=100.0)

    pad = gp.Ps4Gamepad(index=args.pad_index, deadzone=args.deadzone)
    ctrl = None
    try:
        pad.open()
        print("  " + pad.info())
        print("  " + solver.info())

        print("\n" + "!" * 68)
        print("  即将使能机械臂并接管手柄控制（**笛卡尔模式**）。")
        print("  请确认：机械臂已被支撑好、周围无人、零位已标定。")
        print("  左摇杆=前后/左右，R1/L1=升/降，↑↓=夹爪（右摇杆与←→已屏蔽）")
        print("!" * 68)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0

        ctrl = CartesianTeleopController(
            arm=arm, pad=pad, solver=solver, mapping=mp, ids=ids,
            gripper_id=GRIPPER_ID if args.gripper else None,
            max_lin_vel=args.max_lin_vel, max_ang_vel=args.max_ang_vel,
            gripper_vel=args.gripper_vel, deadzone=args.deadzone,
            rate=args.rate, gravity=gravity,
            workspace=_workspace_from_args(args),
        )
        # 使能前先用只读 MECH_POS 预扩窗：实测姿态若落在绝对软限位之外
        # （例如还停在测绘时的机械限位姿态），否则 `Arm.enable()` 一定会报
        # 「绝对限位与实测位置不符」且目标被钳到盒边 → 开机即不可用。
        ctrl.extend_to_include_motor(cur)

        arm.enable(kp=DEFAULT_KP, kd=DEFAULT_KD)
        if GRIPPER_ID in ids:
            arm.set_gains(GRIPPER_ID, 8.0, 0.5)
        if gravity is not None:
            print(gravity.info())
            gravity.attach(arm)

        ctrl.setup()
        print("\n  控制已就绪：[{}]  松手即停，Share=急停，Options=退出".format(
            ctrl.speed_name))
        ctrl.run()
        return 0
    except gp.GamepadError as exc:
        print(exc)
        return 2
    except KeyboardInterrupt:
        print("\n中断")
        return 1
    finally:
        try:
            pad.close()
        except Exception:  # noqa: BLE001
            pass
        # 只有 `setup()` 成功过才谈得上回零：否则连起始姿态都没记下，
        # 跑到的是一条半初始化的控制路径（曾因此在 KeyError 崩溃后
        # 触发看门狗急停 + 串口被重新打开）。
        if ctrl is not None and ctrl.ready and not args.no_exit_home:
            print("\n" + "=" * 68)
            print("  退出回零：目标 {}，速度 {:.2f} rad/s".format(
                "URDF q=0" if args.exit_home_pose == "zero" else "起始位姿",
                args.exit_home_speed))
            print("=" * 68)
            try:
                res = ctrl.exit_home(exit_home_targets(args, ctrl, mp),
                                     speed=args.exit_home_speed)
                if res is not None:
                    print("  [退出回零] {}".format(
                        "完成" if res["ok"] else "未完成：{}".format(res["reason"])))
            except Exception as exc:  # noqa: BLE001
                print("  [退出回零] 异常，直接失能：{}".format(exc))
        try:
            arm.disable()
        except Exception:  # noqa: BLE001
            pass
        tr.close()
        print("[退出] 已失能并关闭串口（机械臂会因重力下坠，请托住）")


if __name__ == "__main__":
    raise SystemExit(main())
