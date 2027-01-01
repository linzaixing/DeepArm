# -*- coding: utf-8 -*-
"""
六轴机械臂网页控制工具 —— FastAPI 后端

职责
----
把 `arm_control` 包（Arm / SafetyLimiter / gravity / teaching）与 `camera.py`
包成一个浏览器可用的控制台：

  * **REST**：静态页、串口列表、配置、相机单帧抓拍
  * **WebSocket `/ws`**：状态流（10~20Hz）+ 全部控制指令
  * **`/video.mjpg`**：服务端 OpenCV 的 MJPEG 相机流（浏览器 `<img>` 直显）

安全设计（与命令行工具同源）
----------------------------
1. 所有关节指令都经过 `SafetyLimiter`：软限位 → 单帧增量钳制 → 限速 →
   前馈力矩 → kp/kd 上限。网页只是「提议」，限幅器才是「决定」。
2. 软限位：**真机 = 实测机械全行程**（`protocol.ARM_MOTOR_LIMITS`，电机读数空间，
   来自用户手拖到两端的实测值，无需零位标定/方向映射）；**仿真 = 虚拟位姿 ± window**
   （仿真 q 以 0 起算，真机读数表不含 0，套用会立刻越界）。
   旧的「实测位姿 ± window」相对窗口会把行程人为砍半，已只保留为**可选收窄**。
3. 使能前必须由前端 `confirm()` 二次确认；急停按钮永远可见。
4. **仿真模式**（`mode="sim"`）走同一套 `SafetyLimiter`，可在机械臂不在
   身边时把全部交互、限幅、看门狗跑通。

用法::

    python -m arm_web.run                       # 打开 http://localhost:8010
    python -m arm_web.app                       # 同上
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import math
import os
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# BLAS PATH 自修复 —— ⚠️ 必须在 `import numpy / pinocchio`（下面的 arm_control.*）之前跑
# ---------------------------------------------------------------------------
# conda 环境的 BLAS/LAPACK DLL 在 `<env>/Library/bin`，只有 `conda activate` 之后才会
# 进 PATH。用 `<env>\python.exe -m arm_web.run` 直接启动时它**不在** PATH 上 ——
# `teleop_cartesian.blas_path_ok()` 随即返回 False，全套逆运动学与抓取下降会被**整体
# 拒绝**（实测踩过：驱动下降时日志只有一句「BLAS 不在 PATH，逆解会让进程硬崩」，
# 用户看到的却是「逆运动学还没做完」）。这里自己把该目录前置进 PATH，
# 让**任何**启动方式都成立，不依赖调用方记得 `conda activate`。
_BLAS_DIR = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_BLAS_DIR):
    _cur = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    _key = os.path.normcase(os.path.normpath(_BLAS_DIR))
    if _key not in [os.path.normcase(os.path.normpath(p)) for p in _cur]:
        os.environ["PATH"] = os.pathsep.join([_BLAS_DIR] + _cur)
        try:
            os.add_dll_directory(_BLAS_DIR)   # Python 3.8+ 加载扩展模块 DLL 的正规入口
        except (AttributeError, OSError):
            pass                             # 非 Windows / 已加载过：PATH 已够

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from arm_control.camera import CV2_AVAILABLE, UsbCamera
from arm_control.gravity import GravityCompensator, GravityError, load_mapping
from arm_control.protocol import (
    ARM_MAX_TORQUE, ARM_MOTOR_LIMITS, ParamIndex, arm_params_map,
    max_torque_of,
)
from arm_control.safety import JointLimit
from arm_control.local_control import LocalControlGuard
from arm_control.teaching import TeachError, plan_trajectory, prepare_replay
from arm_control.transport import (
    ATTransport,
    list_serial_ports,
    pyserial_available,
)
from arm_control.voice import QwenClient, VoiceController, execute_intent, handle_text
from arm_control.vision import (
    DEFAULT_MIN_AREA,
    DEFAULT_MORPH_KSIZE,
    DEFAULT_PRESET,
    CV2_AVAILABLE as VISION_CV2_AVAILABLE,
    build_range,
    detect_target,
)

from .grasp import GRIP_KD, GRIP_KP, CameraPixelSource, GraspRunner, SyntheticScene
from arm_control.kinematics import GRIPPER_TIP_FRAME
from arm_control.mujoco_arm import MujocoGravityCompensator, create_sim_arm

if CV2_AVAILABLE:  # pragma: no cover - 取决于环境
    import cv2
    import numpy as np

STATIC_DIR = Path(__file__).resolve().parent / "static"
TRAJ_DIR = Path(__file__).resolve().parent / "trajectories"

#: URDF 模型与 mesh 资源目录（`arm_control/urdf`，内含 `URDF_armv001_a3tip.urdf`
#: 与 `meshes/*.stl`）。网页仿真窗口在前端解析这份 URDF 做正运动学渲染，
#: 所以后端把整个目录只读挂到 `/urdf`（URDF 里的 `meshes/xxx.stl` 用相对路径，
#: 挂载点下自然解析为 `/urdf/meshes/xxx.stl`）。
URDF_DIR = Path(__file__).resolve().parent.parent / "arm_control" / "urdf"

#: 本机已辨识好的 sign/m0/scale（`sign_identify --solve --out` 的产物）。
#: 真机连接时客户端没给映射路径就回退到它 —— 否则 `_mapping` 退化成占位值
#: （sign 全 +1 / m0 全 0），`_cart_mapping_ok()` 永远不通过，表现为
#: 「标定明明做完了，却怎么也进不了笛卡尔（逆运动学）」。
#: 同一份映射还被 `_motor_to_q()` 用来算 3D 视窗的关节角，所以正/逆运动学天然一致。
DEFAULT_MAPPING_FILE = Path(__file__).resolve().parent.parent / "arm_control" / "sign_mapping.json"

# --------------------------------------------------------------------------
# 关节与默认参数
# --------------------------------------------------------------------------
JOINT_NAMES = {
    1: "ID1 底座回转",
    2: "ID2 大臂",
    3: "ID3 小臂",
    4: "ID4 腕部回转",
    5: "ID5 腕部俯仰",
    6: "ID6 夹爪",
}
ARM_IDS = [1, 2, 3, 4, 5]
GRIPPER_ID = 6

#: 仿真模式的软限位半宽（±rad）；同时是「保守窗口」输入框的默认值。
#: ⚠️ 真机**不再**用它做默认限位（那是把行程砍半的老行为），
#:    真机默认走实测全行程 `build_measured_limits()`。
DEFAULT_WINDOW = 0.6
DEFAULT_KP = 30.0
DEFAULT_KD = 1.0
DEFAULT_MAX_VEL = 0.5    # rad/s
DEFAULT_MAX_STEP = 0.02  # rad/帧
DEFAULT_MAX_TORQUE = 3.0 # N·m，仅作未知关节的兜底（实际按关节取 protocol.ARM_MAX_TORQUE）
DEFAULT_KP_MAX = 60.0
DEFAULT_KD_MAX = 5.0


def _replay_gains(mid, kp, kd):
    """
    回放时**逐关节**的增益：夹爪（ID6）用它自己的位置环增益。

    夹爪是单圈物理行程关节，`kp=30` 会把它顶在机械限位上（`kp_max=60` 拦不住）。
    轨迹里现在含夹爪的采样（见 `start_teaching` 的 `record_ids`），回放必须把
    「臂关节的 kp/kd」和「夹爪的 GRIP_KP/GRIP_KD」分开，不能一把套。
    """
    if int(mid) == GRIPPER_ID:
        return GRIP_KP, GRIP_KD
    return float(kp), float(kd)


STREAM_HZ_SIM = 20.0
STREAM_HZ_HW = 10.0      # 真机串口半双工，反馈频率压低

#: 「先回零再失能」的到位判据：各关节与回位目标的最大偏差（rad）。
#: 取得比正常 PD 稳态误差宽一些 —— 夹爪顶在机械死点时稳定误差 ≈0.02 rad，
#: 判据卡太紧会让夹爪永远等不到「到位」，白白拖满超时。
HOME_DISABLE_TOL = 0.06
#: 「先回零再失能」等待到位的最长时间（s）。限速 0.5 rad/s 下够走 4 rad；
#: 超时**不取消失能**，只告警后照常失能（按钮语义是「收工断电」，不能因为
#: 某个关节顶在限位上就到不了位、导致按了没反应）。
HOME_DISABLE_TIMEOUT = 8.0

#: 笛卡尔「接近奇异」告警的**加密倍数**：只有 σ_min 比上次告警时再低到
#: `上次 × 这个倍数` 以下，才值得再报一条（避免停在同一个坏位形上刷屏）。
#: 见 `cart_jog` 里的说明。
CART_WORSEN_RATIO = 0.75

#: 笛卡尔「拒绝下发」的 σ_min 下限。低于它时任务雅可比已接近秩亏：逆解给出的
#: 关节方向基本由数值噪声决定，**操作者的输入方向已经失去意义**，此时下发等于
#: 让机械臂按不可预测的方向走（2026-09-29 真机事故：σ_min=0.0000 时仍以
#: scale=0.25 下发，末端磕碎夹爪把手）。
#: 与 `teleop_cartesian.DEFAULT_SIGMA_FREEZE`（0.02）同值 —— 区别是**不冻结整帧**
#: （冻结是死锁，见 `_cart_get_solver` 的说明），而是每帧拒绝下发 + 告诉用户
#: 「先用关节模式把臂展开」。这是本项目早就定论的「折叠位不适合笛卡尔遥操作」。
CART_SIGMA_STOP = 0.02

#: 笛卡尔模式下「关节目标 − 实测位置」的允许上限（rad）。超过就判定为**末端顶住了
#: 东西**：目标在累积、机械臂没跟上，位置环误差会越攒越大（kp=30 下 0.8 rad 已经是
#: 24 N·m 的指令力矩），必须把攒的量释放掉（对齐实测）再继续。
#: 阈值取 0.8 rad 的依据：本臂**静态重力下垂**就是位置环的固有稳态偏差
#: `τ_g/kp`，在 `ARM_SOFT_LIMITS` 盒内扫描 9^5 点的最大值为 ID2 7.26 N·m → 0.242 rad、
#: ID3 3.10 N·m → 0.103 rad（ID1/ID4/ID5 可忽略）。0.8 rad 是它的 3 倍以上，
#: 正常操作绝不会触发；一旦触发就只能是卡住/顶住。
CART_TARGET_LAG_MAX = 0.8

#: 进笛卡尔时判定「关节已在软限位盒外」的容差（rad）。只留数值/编码器噪声的余量：
#: 贴着边界并不拒绝（那是 `limit_weights` 的活儿），越界才拒绝。
CART_GATE_MARGIN = 0.02

#: 笛卡尔**每帧**允许的「末端已在工作空间盒外」的容差（m）。小于它 → 不算越界，
#: 只是**带限幅地收回盒内**（见 `_cart_tick` 门禁①）；大于它才整帧拒绝。
#:
#: 阈值依据：机械臂正常工作时每帧步长 = `lin_vel×factor×dt` ≤ 0.24×1.0×0.05 = 12 mm
#: （2026-10-11 lin_vel 整体×2 后仍是 12 mm < 50 mm），
#: 所以「刚蹭出边界」的超出量必然 ≤ 12 mm；而 50 mm 以上只可能来自 sign/m0 映射错
#: （真机根本不在这个位形上）——那种情况逆解方向本身就不可信，必须拒绝。
CART_WORKSPACE_RECOVER = 0.05

#: RCM 定点旋转模式下 droll/dpitch 的角速度上限（rad/s，2026-10-11 定案 ±1.0）。
#: 复用 `ang_vel` 概念（笛卡尔的 `DEFAULT_MAX_ANG_VEL`=0.8 是同源口径）；
#: 定点旋转只有姿态在动（无平动），单轴取整 1.0 手感更好。
#: 客户端（App/网页）按 `轴值 × RCM_ANG_VEL × factor × dt` 生成每帧角增量，
#: 服务端 `_rcm_tick` 还会**再钳一次**（客户端限速不可信）。
RCM_ANG_VEL = 1.0

#: 扩窗在进门容差之外**额外多给的抖动余量**（rad）：使能后重力会让关节微垂
#: （零点几 mrad），扩窗边界只留 margin 时，`limit_excess` 的余量恰好被消耗
#: 光，微小抖动就报「越界 0.000 被拒」（2026-10-11 真机日志实录）——多留
#: 10 mrad 给抖动，门禁的容差语义不受影响。
CART_WIDEN_EXTRA = 0.01

#: 把「实测机械全行程」换算成 URDF q 空间软限位时，两侧各内缩的安全余量（rad）。
#:
#: 为什么 IK 求解器的软限位要用**实测全行程**（`ARM_MOTOR_LIMITS`），而不是那张
#: 保守表 `ARM_SOFT_LIMITS`：那张表按「URDF ∩ config.yaml − 0.1」生成、自述为
#: 「调试期保守初值，真机核实机械限位后应以实测为准」，并以「零点已标定」为前提。
#: 本臂 2026-10-12 换真实几何 + 重辨识 m0 后，它与实测全行程在 q 空间**两侧都对不上**：
#:   * 比实测**更紧**的一侧：ID2 上限 0.70（实测 1.216）、ID3 下限 −0.40（实测 −0.978）、
#:     ID5 ±1.20（实测 ±1.45/1.55）—— 把明明可达的位形用「保护锁」挡住；
#:   * 比实测**更松**的一侧：ID1 下限 −3.04（实测 −2.744）、ID4 上限 2.30（实测 2.075）
#:     —— 让逆解把目标规划到真机到不了的地方，限幅器一夹就变成「目标超前实测」的迟滞。
#: 这正是 2026-10-13 用户反馈的「有些位置明明可以到达但有保护锁到不了 / 动作和意图
#: 不很匹配」。改用「实测全行程 − 0.1」（沿用本工程 `joint_limit_margin` 的约定）后，
#: 求解器软限位与真机限幅器（`build_measured_limits`，同一张 `ARM_MOTOR_LIMITS`）
#: 边界**完全一致**，量纲同源，不再互相打架。
CART_SOFT_MARGIN = 0.10

#: 笛卡尔黑匣子的环形缓冲长度（帧）。前端 20 Hz 下发 ⇒ 600 帧 ≈ 最近 30 s，
#: 足够覆盖一次事故的完整过程（2026-09-29 那次因为一个量都没记，事后无法复盘）。
CART_BB_FRAMES = 600
#: 黑匣子落盘目录
CART_BB_DIR = Path(__file__).resolve().parent / "logs"
#: 回放黑匣子的环形缓冲长度（帧）。回放 100 Hz 迭代 ⇒ 600 帧 ≈ 6 s 轨迹，
#: 覆盖一次「生成并执行」的起播接入段（2026-10-14 两次失控都发生在这段，
#: 而回放模式此前**完全不落盘**，事后无法复盘）。
REPLAY_BB_FRAMES = 600

# ---- 电机温度报警（用户 2026-09-28 要求：>60 ℃ 自动弹窗）----
#: 报警阈值（℃）：任一电机（含夹爪 ID6）温度达到它就**主动推一条弹窗事件**。
#: ⚠️ 与 `JointLimit.temp_max = 80` 不是一回事：80 是臂侧安全上限（超过只是记进
#:    issues 列表），60 是用户要的「该关注了，停下来看看」的提醒线。
TEMP_ALARM_C = 60.0
#: 解除阈值（℃）：必须**降回它以下**才算恢复 —— 滞后带的作用是防止温度在 60 附近
#: 抖动时反复弹窗（ISS 报警的常规做法）。
TEMP_CLEAR_C = 55.0
#: 温度巡检周期（s）：温度是慢变量，1 Hz 足够，不必跟着 100 Hz 控制环跑
TEMP_CHECK_PERIOD = 1.0

# ---- 手柄振动提醒（用户 2026-10-15 要求：温度报警长震、急停短震）----
#: 温度**超过**阈值时的手柄振动时长（ms）—— 用户要「时间比较长的一次振动」，
#: 定长 5 s：不随温度是否恢复而延长，避免长时间高温把手柄电量耗尽。
TEMP_RUMBLE_MS = 5000
#: 急停时的手柄振动时长（ms）—— 用户要「短促一次」，0.4 s 强震足够被感知又不误事。
ESTOP_RUMBLE_MS = 400

# ---- 真机连接探测的韧性参数（2026-10-08 实测新增）----
#: 打开串口后**先握手**的重试次数 / 单次等待（s）。
#: ⚠️ 为什么必须有：CH340 这类 UART 桥接片在**打开串口的瞬间** DTR/RTS 会翻转，
#:    其内部 MCU 需要一点时间就绪；这段窗口内发出去的帧会**全部丢掉**，表现成
#:    「6 个电机全部无应答 —— 总线整体不通」，把排查方向引到线材/电源上去。
#:    实测证据（同一台机器、同一个适配器、同一个口）：带握手+重试的体检工具
#:    `python -m arm_control.transport` 探到 6/6 应答，而原先「打开就开探、
#:    且只探一轮」的 `_connect_hardware` 报全静默。
CONNECT_HANDSHAKE_RETRIES = 3
CONNECT_HANDSHAKE_TIMEOUT = 0.4
#: 逐 ID 扫描的整轮数：一轮里只要有电机没答，隔 `CONNECT_SWEEP_GAP` 整轮重扫。
#: 取 3 轮的依据：开机竞态通常一轮内自愈；真硬件故障时 3 轮全静默才报错，
#: 最坏耗时 ≈ 3×7×0.3 + 2×0.12 ≈ 6.5 s，一次性动作可以接受。
CONNECT_SWEEP_ROUNDS = 3
#: 整轮重扫之间的间隔（s）
CONNECT_SWEEP_GAP = 0.12

#: 语音「抓取」意图的等待上限（s）：伺服本身有 20s 总超时，这里必须留出余量，
#: 否则 `_ask` 会先超时抛出，用户看到「执行异常」而不是伺服自己的中止原因。
VOICE_GRAB_TIMEOUT = 30.0
#: 下降步长（m）—— 勾选「对准后下降并闭合」时用
GRAB_DESCEND_M = 0.02

# ---- 重力补偿微调（2026-10-13：URDF 末端修正后 α 未重辨识，柔顺下坠的现场手段）----
#: 滑条允许范围。下限 0.3 保留「明显减力排查」的余地；上限 2.5 时 ID3 最大前馈
#: ≈7.7 N·m 会被 max_torque=6.5 钳住（SafetyLimiter 兜底，不会过载）。
GRAVITY_RATIO_MIN = 0.3
GRAVITY_RATIO_MAX = 2.5

# ---- 夹爪闭合抓取检测（2026-10-13：IK 模式闭合夹爪后自动判定是否夹到物体）----
#: 监控总时长上限（s）：夹爪限速 2.0 rad/s 走满 1.71 行程约 1s，留足富余
GRASP_DETECT_TIMEOUT = 3.0
#: 轮询 ID6 反馈的周期（s）
GRASP_POLL_DT = 0.02
#: 判定「已稳定」所需的持续时间（s）：位置波动持续小于它才算停稳
GRASP_STABLE_WINDOW = 0.4
#: 「已稳定」的位置波动阈值（rad）：连续该时长内每拍变化都小于它
GRASP_STABLE_EPS = 0.003
#: 到达 close 目标的判定容差（rad）：pos ≥ target − 0.02 视为到达全闭合
GRASP_CLOSE_MARGIN = 0.02
#: 稳定位置低于它 = 没到全闭合 = 夹到了东西（rad；机械死点 ≈1.689）
GRASP_POS_FULL = 1.55
#: 过程扭矩超过它 = 夹到了东西（N·m）：空行程扭矩只有噪声量级，
#: 夹住物体时 kp=GRIP_KP 的压紧力矩远超它
GRASP_TORQUE_NM = 0.30

#: 判定夹到物体后的**保持力**增益：抓住物体 = 电机持续堵转，kp=GRIP_KP 全力
#: 保持会持续大电流发热（真机实测夹着物体十几秒后 ID6 到 64℃，触发驱动过温
#: 断电）。保持模式把 kp 减半以抑制发热；夹持力不足时用户重新开合即恢复满
#: 保持力（`gripper()` 的 open/close/set 都带 kp=GRIP_KP 下发，见下文）。
GRIP_HOLD_KP = GRIP_KP * 0.5

MAX_LOG_LINES = 200


def _r(value, nd: int = 3):
    """
    安全取整：None 原样返回，便于前端区分「无数据」；**NaN / ±Inf 也返回 None**。

    ⚠️ 后者是硬要求：`json.dumps` 不接受非有限浮点（抛
    `ValueError: Out of range float values are not JSON compliant`）。
    `Arm.heartbeat_age()` 在控制环启动前会返回 `inf`（`_last_heartbeat` 初值为 0），
    而「已连接真机但尚未使能」正是最常见的状态 —— 一旦快照里带上 `inf`，
    `/api/state` 变 500、状态推送循环被异常杀死，前端再也收不到 `state`，
    `syncButtons()` 永不执行 → **「使能」按钮永久禁用**（2026-09-23 真机故障根因）。
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _sanitize(obj):
    """
    递归把**非有限浮点**（NaN/±Inf）换成 None，其它类型原样保留。

    为什么必须有它：`json.dumps` 默认 `allow_nan=True`，遇到 `inf` 不会报错，而是写出
    **裸 `Infinity`** —— 这不是合法 JSON，**浏览器 `JSON.parse` 会直接抛错**，前端
    `catch { return }` 静默丢弃整帧 → 界面永久冻结、按钮点不动、且没有任何报错
    （2026-09-23 用 P0/P2 实验证实，见 `机械臂项目_信息汇总.md` §9）。
    所以广播路径必须 `allow_nan=False` + 本函数兜底清洗，双保险。
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def build_limits(center: dict, window: float, ids=None) -> list:
    """
    以 `center`（实测位姿）为基准构造 ±window 的保守软限位。

    ⚠️ **仿真专用**：仿真臂的虚拟 q 以 0 起算，而实测电机读数带零位偏移
       （如 ID5 全行程 5.1~8.1 根本不含 0），真机表套到仿真上会立刻越界并跳变。
       真机请用 `build_measured_limits()`。

    ⚠️ **夹爪 ID6 例外，仿真也用真机行程 `ARM_MOTOR_LIMITS[6]`（0~1.71）**：
       夹爪的读数是**单圈物理行程**（不跨圈、无零位偏移），仿真没有理由用别的值。
       用 `center ± window` 会得到 `[-0.6, +0.6]` —— 行程只有 1.2 rad（真机 1.71），
       还会跑到负值（真机不可能），用户看到的就是「夹爪开合大小不对、没到最大位置」。
    """
    out = []
    for mid in (list(ids) if ids else sorted(center)):
        if int(mid) == GRIPPER_ID:
            span = ARM_MOTOR_LIMITS.get(GRIPPER_ID)
            if span is not None:
                # 夹爪 ID6 单独 ×4：2026-10-11 用户要求夹爪开合提速（臂关节不动）
                out.append(JointLimit(
                    mid=GRIPPER_ID,
                    name=JOINT_NAMES.get(GRIPPER_ID, "ID{}".format(GRIPPER_ID)),
                    pos_min=float(span[0]),
                    pos_max=float(span[1]),
                    max_step=DEFAULT_MAX_STEP * 4,
                    max_vel=DEFAULT_MAX_VEL * 4,   # 0.5 → 2.0 rad/s
                    max_torque=max_torque_of(GRIPPER_ID, DEFAULT_MAX_TORQUE),
                    kp_max=DEFAULT_KP_MAX,
                    kd_max=DEFAULT_KD_MAX,
                    pos_margin=0.05,
                    relative_window=False,   # 与真机一致：绝对行程
                    multi_turn=False,        # 单圈行程，不参与 2π 平移
                ))
                continue
        c = float(center[mid])
        out.append(JointLimit(
            mid=mid,
            name=JOINT_NAMES.get(mid, "ID{}".format(mid)),
            pos_min=c - window,
            pos_max=c + window,
            max_step=DEFAULT_MAX_STEP,
            max_vel=DEFAULT_MAX_VEL,
            max_torque=max_torque_of(mid, DEFAULT_MAX_TORQUE),
            kp_max=DEFAULT_KP_MAX,
            kd_max=DEFAULT_KD_MAX,
            pos_margin=0.05,
        ))
    return out


def build_measured_limits(ids=None) -> list:
    """
    **真机默认**限位：用实测机械全行程（`protocol.ARM_MOTOR_LIMITS`）构造**绝对**软限位。

    为什么不沿用「实测位姿 ± window」的相对窗口：那会把行程人为砍掉一半。
    2026-09-24 真机实测：ID3 使能位姿 3.814，±0.6 后下界卡在 3.214，
    用户报「ID3 只能到 3.214 就不能再小了」，而机械其实还能走到 3.1。

    ⚠️ 表里是**电机读数**，与 `SafetyLimiter` 的比较对象（反馈 `position_rad`）
       同一坐标系，所以**直接可用，无需 m0/sign 换算**。
    """
    out = []
    for mid in (list(ids) if ids else sorted(ARM_MOTOR_LIMITS)):
        span = ARM_MOTOR_LIMITS.get(int(mid))
        if span is None:
            continue
        # 夹爪 ID6 单独 ×4：2026-10-11 用户要求夹爪开合提速（0.5 → 2.0 rad/s）
        gripper_x4 = (int(mid) == GRIPPER_ID)
        out.append(JointLimit(
            mid=int(mid),
            name=JOINT_NAMES.get(mid, "ID{}".format(mid)),
            pos_min=float(span[0]),
            pos_max=float(span[1]),
            max_step=DEFAULT_MAX_STEP * (4 if gripper_x4 else 1),
            max_vel=DEFAULT_MAX_VEL * (4 if gripper_x4 else 1),
            max_torque=max_torque_of(mid, DEFAULT_MAX_TORQUE),
            kp_max=DEFAULT_KP_MAX,
            kd_max=DEFAULT_KD_MAX,
            pos_margin=0.05,
            relative_window=False,   # 绝对限位：不随起始位姿平移
            multi_turn=(int(mid) != GRIPPER_ID),   # 夹爪是单圈行程，不做 2π 平移
        ))
    return out


def cart_soft_limits_from_motor(sign: dict, m0: dict,
                               margin: float = CART_SOFT_MARGIN) -> dict:
    """
    把**实测机械全行程**（电机读数空间的 `ARM_MOTOR_LIMITS`）换算成 URDF q 空间软限位表，
    供 `CartesianSolver(soft_limits=...)` 使用，两侧各内缩 `margin`。

    换算与 `_motor_to_q` 同一约定：`q = sign×(m − m0)`。这样求解器软限位与真机限幅器
    （`build_measured_limits`，同一张 `ARM_MOTOR_LIMITS`）**边界一致、量纲同源**，
    不再出现「求解器能规划到、真机到不了」或反之的互相打架（见 `CART_SOFT_MARGIN` 注释）。

    夹爪 ID6 不参与逆解（`IK_JOINT_IDS` 只含 ID1~ID5），缺 sign/m0 的关节跳过。
    """
    out = {}
    for mid, span in ARM_MOTOR_LIMITS.items():
        mid = int(mid)
        if mid == GRIPPER_ID:
            continue
        # 键兼容 int / str（`load_mapping` 已转 int，但直接读 JSON 时是 str）——
        # 与 `zero_calib.py` 的 `sign.get(int(mid), sign.get(str(mid)))` 同一写法。
        s = sign.get(mid, sign.get(str(mid)))
        z = m0.get(mid, m0.get(str(mid)))
        if s is None or z is None:
            continue
        s = float(s)
        qa = s * (float(span[0]) - float(z))
        qb = s * (float(span[1]) - float(z))
        lo, hi = (qa, qb) if qa <= qb else (qb, qa)
        if hi - lo > 2.0 * margin:      # 行程太窄时不内缩，避免把区间缩成空
            lo, hi = lo + margin, hi - margin
        out[mid] = (lo, hi)
    return out


def placeholder_jpeg(msg: str = "") -> bytes:
    """无相机时生成的占位帧（纯 ASCII，OpenCV 不支持中文绘制）"""
    if not CV2_AVAILABLE:
        return b""
    img = np.full((480, 640, 3), 22, dtype=np.uint8)
    cv2.putText(img, "NO CAMERA", (188, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (110, 110, 110), 2, cv2.LINE_AA)
    if msg:
        cv2.putText(img, msg[:70], (20, 285),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


# --------------------------------------------------------------------------
# 手柄振动提醒
# --------------------------------------------------------------------------
class _GamepadRumble:
    """温度报警 / 急停时的手柄振动（由**服务端**通过 pygame/SDL 直接驱动手柄）。

    ⚠️ 为什么放在服务端而不是网页前端：Chrome 的 Gamepad Haptic API 依赖
       `navigator.getGamepads()` 暴露手柄，而本机这台 PS4 手柄（非 XInput 设备）
       在 Windows 上**根本不出现在该列表里**（2026-10-15 实测 `pads` 为空），
       所以前端路线走不通；改用 pygame/SDL（`arm_control.gamepad.Ps4Gamepad`）
       直接驱动 —— 已在同一手柄上实测振动可用。

    ⚠️ **只做提醒，绝不参与控制**：手柄没插 / 没装 pygame / 被别的进程独占时
       静默降级（只打印一次提示），报警与急停逻辑本身不受任何影响。
    """

    def __init__(self):
        self._pad = None
        self._cancel = threading.Event()
        self._warned = False

    def _ensure(self):
        """惰性打开手柄（首次使用时才 import pygame 并打开设备）"""
        if self._pad is not None:
            return self._pad
        try:
            from arm_control.gamepad import Ps4Gamepad
            pad = Ps4Gamepad()
            pad.open()
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                self._warned = True
                print("[振动] 手柄不可用，本次会话关闭振动提醒：{}".format(exc))
            return None
        self._pad = pad
        print("[振动] 手柄已就绪：{}".format(pad.name))
        return pad

    def play(self, low: float, high: float, duration_ms: int) -> bool:
        """非阻塞地振动 duration_ms；会**打断**上一次尚未结束的振动。"""
        pad = self._ensure()
        if pad is None:
            return False
        self._cancel.set()                      # 停掉上一次
        cancel = threading.Event()
        self._cancel = cancel
        threading.Thread(target=self._run, args=(pad, low, high, duration_ms, cancel),
                         name="gp-rumble", daemon=True).start()
        return True

    def _run(self, pad, low, high, duration_ms, cancel):
        try:
            pad.rumble_for(low, high, duration_ms, cancel=cancel)
        except Exception as exc:  # noqa: BLE001
            print("[振动] 振动失败：{}".format(exc))


# --------------------------------------------------------------------------
# 管理器
# --------------------------------------------------------------------------
class ArmWebManager:
    """持有机械臂 / 相机 / 示教器 / WebSocket 客户端，并负责状态广播"""

    #: 两路相机的名字：wrist=装在机械臂上（抓取对准用），global=全局视野（发现目标用）
    CAM_KINDS = ("wrist", "global")

    def __init__(self):
        self.arm = None
        self.mode = None            # "sim" | "hardware" | None
        self.transport = None
        # ⚠️ 同一 index 不能被同一进程打开两次（第二次必然失败），
        #    所以两路配成同一索引时第二路会被拒绝并给出明确原因。
        self.cameras = {"wrist": None, "global": None}
        self.camera_errors = {"wrist": "", "global": ""}
        # ⚠️ 相机是**后台**打开的（见 `_open_cameras`）：`cv2.VideoCapture` 在 MSMF
        #    下打开某些摄像头要几十秒（真机实测：腕部 #1 2 s，全局 #0 **40 s**），
        #    若在 connect() 里等它，「点连接」会一直转圈。世代号用于作废过期任务：
        #    断开/重连时 +1，旧任务醒来发现自己过期就立刻把相机释放掉。
        self._cam_gen = 0
        self._cam_task = None
        self._camera_index_locks = {}
        self._camera_slot_locks = {kind: asyncio.Lock() for kind in self.CAM_KINDS}
        self._connection_lock = asyncio.Lock()
        # ⚠️ 抓帧串行锁（每路一把）：OpenCV 的 VideoCapture 不是线程安全的，
        #    而同一路相机会被 MJPEG 流、单帧抓拍、视觉检测**同时**读 ——
        #    P2 起检测会以 10~20Hz 轮询，与 20Hz 的 MJPEG 形成持续并发读，
        #    并发 read 可能打乱驱动内部状态（返回 False/花屏），
        #    直接表现为「检测时有时无」。所有读帧都必须走下面两个加锁的口。
        self._cam_read_locks = {k: threading.Lock() for k in self.CAM_KINDS}
        self.gravity = None

        self.clients = set()
        self.teacher = None
        self._replay_thread = None
        self._replay_stop = threading.Event()
        self._replay_admission = asyncio.Lock()
        self._home_waiting = False
        self._voice_pending = {}
        self._voice_epoch = 0
        #: 回放/规划执行黑匣子：最近若干帧的「轨迹目标 q / 限幅器基准 / 实测」。
        #: 回放线程写入、回放结束时整体落盘（与笛卡尔黑匣子同一目录 logs/）。
        self._replay_bb = collections.deque(maxlen=REPLAY_BB_FRAMES)
        #: 示教逐帧黑匣子（`logs/teach_bb_*.json`）。回放/关节模式早年没有黑匣子，
        #: 2026-10-14 失控后无法逐帧复盘；示教这条链同样会「恢复 kp 的那一帧猛冲」，
        #: 所以要先把它记下来。
        self._teach_bb = collections.deque(maxlen=REPLAY_BB_FRAMES)

        # ---- 运动轨迹规划（2026-10-14）：用户标记若干途经点，自动规划路线并执行 ----
        #: 已捕获的途经点列表，每项 `{"q":[...], "ids":[...], "label":str, "t":str}`。
        #: `q` 取自实测反馈 `position_rad`（与示教轨迹**同一口径**），捕获顺序即途经顺序；
        #: 规划/执行复用示教轨迹 JSON schema 与既有回放链（save→list_traj→replay）。
        self._plan_points = []

        self._compliant = False
        self._window = DEFAULT_WINDOW
        self._kp = DEFAULT_KP
        self._kd = DEFAULT_KD
        self._home = {}

        # ---- 笛卡尔（逆运动学）模式：默认**绝不**开启，只能由前端显式切换 ----
        #: 当前是否处于笛卡尔模式（False = 关节/正运动学）
        self._cart_mode = False
        #: 正在进入笛卡尔模式（set_cart_mode(on=True) 置位，进门成功/失败都清除）。
        #: 快照带 `cart_entering` 下发，表示正在校验实测位姿并接管。
        #: 期间 cart_mode 仍是 False —— 手机端若只看 cart_mode 会以为「点了没反应/
        #: 结束时广播最终模式与校验结果。
        self._cart_entering = False
        #: 惰性构造的逆解器 + 限速/工作空间参数（连接时清空，避免跨连接复用）
        self._cart_solver = None
        self._cart_cfg = None
        #: 进入笛卡尔模式时固化的 sign/m0（电机读数 ↔ URDF 关节角：q = sign×(m−m0)）
        self._cart_sign = {}
        self._cart_m0 = {}
        #: 逆解告警节流（接近奇异/无反馈不能每帧刷屏）
        self._cart_warn_t = 0.0
        self._cart_sigma_info_t = 0.0
        self._cart_error = ""
        #: σ_min 告警阈值（由解出来的 solver 填）；低于它只**告警**不阻断
        self._cart_sigma_warn = 0.06
        #: 上一次「接近奇异」告警时的 σ_min（用于只在变差时再报，避免刷屏）
        self._cart_warn_sigma = None
        #: 上一次「已拒绝下发」时的量化指标（σ_min 或工作空间超出量，供两个门禁共用）
        self._cart_block_at = None
        #: 上一次「已拒绝下发」的门禁类别（"singular" / "workspace" / ""）——
        #: 两类门禁的指标方向相反（σ 越小越糟、超出量越大越糟），换类必须重新报一次；
        #: 也为「指标缺失时只在换类时报」提供依据（否则会 20Hz 刷屏）。
        self._cart_block_kind = ""
        #: 笛卡尔黑匣子：最近若干帧的完整输入/中间量/输出。
        #: 2026-09-29 真机事故（末端磕碎夹爪把手）事后无法复盘，就是因为这些量
        #: 一个都没记 —— 只靠日志看不出「逆解到底看到了什么位姿、算出了什么 Δq」。
        self._cart_bb = collections.deque(maxlen=CART_BB_FRAMES)

        # ---- RCM 定点旋转模式（2026-10-11）：与笛卡尔互斥 ----
        #: 当前是否处于 RCM 模式（False = 关节 / 笛卡尔）
        self._rcm_mode = False
        #: 进 RCM 时记录的固定点（base_link 世界系 `[x, y, z]`，米；= 进入时刻的
        #: tool_tcp 位置，即夹爪尖端）。退出 RCM / 断开 / 失能 / 急停时清空。
        #: 求解器本体不存状态（`step_rcm` 每帧由参数传入），这里只是会话级的锚点。
        self._rcm_pivot = None
        self._rcm_solver = None

        # ---- 电机温度报警 ----
        #: 当前处于报警态的电机 id 集合（含 ID6）。**只在集合发生变化时才推事件**，
        #: 所以它同时也是防刷屏的依据：温度不降回 TEMP_CLEAR_C 以下就不会再报。
        self._temp_alarm_ids = set()
        #: 上次温度巡检的时刻
        self._temp_check_t = 0.0
        #: 手柄振动提醒（温度报警长震 / 急停短震）；惰性打开手柄，不可用时静默降级
        self._gp_rumble = _GamepadRumble()

        # ---- 视觉伺服（P3）----
        #: 抓取互斥：同一时刻只允许一次伺服，否则两个闭环会互相抢关节
        self._grab_busy = False
        #: 抓取中止标志：急停 / 失能 / 断开 / 切柔顺 时立即置位，伺服每一轮都查它
        self._grab_stop = threading.Event()
        #: 夹爪闭合抓取检测协程（`gripper("close")` 起的监控任务，持引用防 GC）。
        #: 只读 ID6 反馈、绝不下发指令，与视觉抓取的互斥不冲突。
        self._grasp_task = None
        #: 电机读数 ↔ URDF 关节角的映射 `{"sign": {...}, "m0": {...}}`；
        #: 真机必须来自 `--mapping`（否则无法把关节角换算到 URDF 空间做下降），
        #: 仿真是恒等映射（虚拟 q 本来就以 0 起算）。
        self._mapping = None

        self._logs = []
        self._lock = threading.Lock()

        self._prev_loop_count = 0
        self._prev_loop_t = time.perf_counter()
        self._loop_hz = 0.0

        self._last_heartbeat = 0.0
        self._warned_no_client = False

        # 推送自检计数（远程操作者据此判断「服务端活着 / 状态流没死」，见 snapshot()["push"]）
        self._push_frames = 0
        self._push_errors = 0
        self._loop_errors = 0
        self._last_push_t = 0.0

    # ------------------------------------------------------------ 基础
    @property
    def connected(self) -> bool:
        return self.arm is not None

    @property
    def enabled(self) -> bool:
        return bool(self.arm is not None and self.arm.is_enabled)

    # ---- 相机（双路）----
    @staticmethod
    def _kind(kind: str) -> str:
        """归一化相机路名：非法值一律回落 wrist（保证旧调用点行为不变）"""
        return kind if kind in ArmWebManager.CAM_KINDS else "wrist"

    def cam(self, kind: str = "wrist"):
        """取某一路相机实例（未打开时返回 None）"""
        return self.cameras.get(self._kind(kind))

    def cam_error(self, kind: str = "wrist") -> str:
        """取某一路的错误文案"""
        return self.camera_errors.get(self._kind(kind), "")

    def read_frame(self, kind: str = "wrist", warmup: int = 0):
        """加锁读一帧 BGR → `(ok, frame)`（相机未打开时 `(False, None)`）"""
        with self._cam_read_locks[self._kind(kind)]:
            cam = self.cam(kind)
            if cam is None or not cam.is_open:
                return False, None
            return cam.read(warmup=warmup)

    def read_frame_jpeg(self, kind: str = "wrist", quality: int = 80,
                        warmup: int = 0):
        """加锁读一帧并编码 JPEG → `bytes` 或 `None`"""
        with self._cam_read_locks[self._kind(kind)]:
            cam = self.cam(kind)
            if cam is None or not cam.is_open:
                return None
            return cam.grab_jpeg(quality=quality, warmup=warmup)

    @property
    def camera(self):
        """向后兼容：默认指腕部相机（`/video.mjpg`、`/api/camera/snapshot` 的默认口）"""
        return self.cameras["wrist"]

    @property
    def camera_error(self) -> str:
        """向后兼容：默认指腕部相机的错误文案"""
        return self.camera_errors["wrist"]

    def _note_error(self, msg: str):
        """只记录不广播（供 broadcast/stream_loop 内部使用，避免递归调用）"""
        line = "{}  [{}] {}".format(time.strftime("%H:%M:%S"), "ERROR", msg)
        print(line)
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > MAX_LOG_LINES:
                del self._logs[:MAX_LOG_LINES // 2]

    def encode(self, msg: dict):
        """
        序列化为**浏览器可解析**的 JSON 文本；无法序列化时返回 None。

        统一入口：广播与 WS 首帧都必须走这里，避免某条路径漏掉 `allow_nan=False`
        而把裸 `Infinity` 发给浏览器（会被 `JSON.parse` 拒绝、整帧静默丢弃）。
        """
        try:
            return json.dumps(msg, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            self._push_errors += 1
            try:
                text = json.dumps(_sanitize(msg), ensure_ascii=False, allow_nan=False)
                self._note_error("状态含非有限数值，已清洗后送出：{}".format(exc))
                return text
            except (TypeError, ValueError) as exc2:
                self._note_error("状态无法序列化，本帧丢弃：{}".format(exc2))
                return None

    async def broadcast(self, msg: dict):
        if not self.clients:
            return
        text = self.encode(msg)
        if text is None:
            return
        self._push_frames += 1
        self._last_push_t = time.time()
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def log(self, level: str, msg: str):
        line = "{}  [{}] {}".format(time.strftime("%H:%M:%S"), level.upper(), msg)
        print(line)
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > MAX_LOG_LINES:
                del self._logs[:MAX_LOG_LINES // 2]
        await self.broadcast({"type": "log", "level": level, "msg": msg})

    # ------------------------------------------------------------ 快照
    def _teaching_state(self) -> str:
        if self.teacher is None:
            return "idle"
        return str(self.teacher.state).strip().lower()

    def _rec_snapshot(self) -> dict:
        t = self.teacher
        if t is None:
            return {"state": "idle", "n": 0, "duration": 0.0, "notes": ""}
        samples = list(getattr(t, "samples", []) or [])
        dur = float(samples[-1].get("t", 0.0)) if samples else 0.0
        return {
            "state": self._teaching_state(),
            "n": len(samples),
            "duration": _r(dur, 2),
            "notes": getattr(t, "notes", "") or "",
        }

    def _cam_info(self, kind: str) -> dict:
        kind = self._kind(kind)
        cam = self.cameras.get(kind)
        if cam is None or not cam.is_open:
            return {"available": False, "index": None,
                    "width": 0, "height": 0, "msg": self.camera_errors.get(kind, "")}
        a = cam.actual
        return {"available": True, "index": cam.index,
                "width": int(a.get("width", 0)), "height": int(a.get("height", 0)),
                "msg": ""}

    def _camera_snapshot(self) -> dict:
        """
        相机状态。

        ⚠️ 顶层字段保持「腕部相机」口径 —— 单相机时代的旧前端与回归用例
           只看顶层 `available`，改了会破坏兼容；两路详情放在 wrist/global 子对象里。
        """
        snap = dict(self._cam_info("wrist"))
        snap["wrist"] = self._cam_info("wrist")
        snap["global"] = self._cam_info("global")
        return snap

    def snapshot(self) -> dict:
        snap = {
            "type": "state",
            "connected": self.connected,
            "mode": self.mode or "none",
            "enabled": self.enabled,
            "stop_state": getattr(self.arm, "stop_state", "idle"),
            "running": bool(self.arm is not None and self.arm.is_running),
            "loop_count": int(self.arm.loop_count) if self.arm is not None else 0,
            "loop_hz": _r(self._loop_hz, 1),
            # 控制环时序统计（H3 排查）：环周期/单周期耗时分位数 + 前端帧间隔估计。
            # 真机 `Arm` 有 `timing_stats()`；SimArm 无 → null。
            "timing": (getattr(self.arm, "timing_stats", lambda: None)()
                       if self.arm is not None else None),
            "heartbeat_age": (_r(self.arm.heartbeat_age(), 3)
                              if self.arm is not None else None),
            "compliant": self._compliant,
            # 重力补偿微调滑条的回显：前端据此同步滑条位置（连接后/重连后不丢）
            "gravity_ratio": (_r(self.gravity.ratio, 3)
                              if self.gravity is not None else None),
            "cart_mode": self._cart_mode,
            "cart_entering": self._cart_entering,
            # RCM 定点旋转（2026-10-11）：与 cart_mode 互斥；rcm_pivot 是进入
            # 时刻的固定点（无 RCM 会话时为 None），App/网页据此显示模式高亮态。
            "rcm_mode": self._rcm_mode,
            "rcm_pivot": (list(self._rcm_pivot) if self._rcm_pivot else None),
            "teaching": self._teaching_state(),
            "window": _r(self._window),
            "kp": _r(self._kp),
            "kd": _r(self._kd),
            "joints": [],
            "gripper": None,
            "errors": list(self._logs[-40:]),
            "rec": self._rec_snapshot(),
            "plan": self._plan_snapshot(),
            # 回放（示教轨迹 / 规划轨迹共用同一条链）是否在跑：前端据此高亮停止态
            "replaying": bool(self._replay_thread is not None),
            #: 当前运动权限持有者（示教 / 回放 / 抓取 / 笛卡尔 / RCM / 柔顺 / 无）。
            #: 服务端**唯一权威**；前端据此禁用冲突按钮（只是辅助，硬保护在服务端）。
            "motion": self._motion_owner(),
            "camera": self._camera_snapshot(),
            # 推送自检：远程操作者据此判断「服务端活着 / 状态流没死」。
            # age = 距上一次成功推送的秒数，本字段本身就是一帧推送的产物，
            # 所以前端只要看到 age 在变，就证明链路在活。
            "push": {
                "frames": self._push_frames,
                "errors": self._push_errors,
                "loop_errors": self._loop_errors,
                "age": (_r(time.time() - self._last_push_t, 2)
                        if self._last_push_t else None),
            },
        }
        if self.arm is None:
            return snap

        fb = self.arm.get_feedback()
        tg = self.arm.get_target()
        issues = self.arm.get_issues()
        limiter = self.arm.limiter
        # 只读派生量：给 App 的 URDF 视窗用来做运动仿真（见 _motor_to_q）。
        q_map = self._motor_to_q(fb)
        # 用户软件零位相对角（App 关节面板的「零位参考系」展示，见 _motor_to_qz）
        qz_map = self._motor_to_qz(fb)

        for mid in ARM_IDS:
            if mid not in limiter:
                continue
            lim = limiter.limit_of(mid)
            f = fb.get(mid) or {}
            snap["joints"].append({
                "id": mid,
                "name": JOINT_NAMES.get(mid, "ID{}".format(mid)),
                "pos": _r(f.get("position_rad")),
                "q": _r(q_map.get(mid)),
                "qz": _r(qz_map.get(mid)),
                "vel": _r(f.get("velocity_rad_s")),
                "torque": _r(f.get("torque_nm")),
                "temp": _r(f.get("temperature_c"), 1),
                "target": _r(tg.get(mid)),
                "command": _r(limiter.last_command(mid)),
                "lo": _r(lim.pos_min),
                "hi": _r(lim.pos_max),
                "issues": list(issues.get(mid, [])),
                "faults": list(f.get("faults", []) or []),
            })

        if GRIPPER_ID in limiter:
            f = fb.get(GRIPPER_ID) or {}
            snap["gripper"] = {
                "id": GRIPPER_ID,
                "pos": _r(f.get("position_rad")),
                "target": _r(tg.get(GRIPPER_ID)),
                "command": _r(limiter.last_command(GRIPPER_ID)),
                "torque": _r(f.get("torque_nm")),
                # 与 ID1–ID5 同源的字段：夹爪是同一次使能的普通关节，
                # 温度/故障也要能像关节那样被看到（避免「没使能」的误判）。
                "temp": _r(f.get("temperature_c"), 1),
                "issues": list(issues.get(GRIPPER_ID, [])),
                "faults": list(f.get("faults", []) or []),
                "lo": _r(limiter.limit_of(GRIPPER_ID).pos_min),
                "hi": _r(limiter.limit_of(GRIPPER_ID).pos_max),
            }
        return snap

    # ------------------------------------------------------------ 连接
    async def open_camera(self, index: int, kind: str = "wrist", *, generation=None):
        generation = self._cam_gen if generation is None else generation
        if generation != self._cam_gen:
            return
        index = int(index)
        kind = self._kind(kind)
        lock = self._camera_index_locks.setdefault(index, asyncio.Lock())
        async with self._camera_slot_locks[kind], lock:
            await self._open_camera(index, kind, generation)

    async def _open_camera(self, index, kind, generation):
        """
        打开某一路相机。

        ⚠️ 同一 index 在同一进程内不能被打开两次（第二次必然失败），
           所以两路配成同一索引时直接拒绝第二路，并说清原因 —— 否则
           用户只会看到「打开失败（被占用或不存在）」，排查方向完全错。
        """
        kind = self._kind(kind)
        if generation != self._cam_gen:
            return
        await self.close_camera(kind)
        if generation != self._cam_gen:
            return
        if not CV2_AVAILABLE:
            self.camera_errors[kind] = "未安装 opencv-python"
            await self.broadcast({"type": "camera", **self._camera_snapshot()})
            return

        other = "global" if kind == "wrist" else "wrist"
        oc = self.cameras.get(other)
        if oc is not None and oc.is_open and oc.index == int(index):
            self.camera_errors[kind] = (
                "相机 #{} 已被「{}」占用（同一相机不能双开），本路未打开".format(index, other))
            await self.log("warn", self.camera_errors[kind])
            await self.broadcast({"type": "camera", **self._camera_snapshot()})
            return

        cam = UsbCamera(index=int(index))
        err = ""
        opening = asyncio.create_task(asyncio.to_thread(cam.open))
        try:
            ok = await asyncio.shield(opening)
        except asyncio.CancelledError:
            with suppress(Exception):
                await opening
            await asyncio.to_thread(cam.close)
            raise
        except Exception as exc:  # noqa: BLE001
            ok = False
            err = "{}: {}".format(type(exc).__name__, exc)
        if not ok or generation != self._cam_gen:
            await asyncio.to_thread(cam.close)
            if generation != self._cam_gen:
                return
            self.camera_errors[kind] = err or "相机 #{} 打开失败（被占用或不存在）".format(index)
            await self.log("warn", "相机不可用（{}）：{}".format(kind, self.camera_errors[kind]))
        else:
            self.cameras[kind] = cam
            self.camera_errors[kind] = ""
            await self.log("info", "相机已打开（{}）：{}".format(kind, cam.info()))
        await self.broadcast({"type": "camera", **self._camera_snapshot()})

    async def close_camera(self, kind: str = None):
        """关闭相机；`kind=None` 关闭全部两路"""
        kinds = list(self.CAM_KINDS) if kind is None else [self._kind(kind)]
        detached = []
        for k in kinds:
            cam = self.cameras.get(k)
            self.cameras[k] = None
            self.camera_errors[k] = ""
            if cam is not None:
                detached.append((k, cam))
        for k, cam in detached:
            await asyncio.to_thread(self._close_detached_camera, k, cam)

    def _close_detached_camera(self, kind, cam):
        with self._cam_read_locks[kind]:
            cam.close()

    async def _open_cameras(self, camera_index: int, camera_index2: int = None, *, generation):
        """
        后台打开相机（**不阻塞连接**）。

        两路独立打开：任一路失败都只记日志，不阻断连接（与单相机时代行为一致）。
        ⚠️ **并行**打开：单路 `cv2.VideoCapture` 在「索引不存在」或「后端回退」时会
           卡住好几秒（Windows 下 DSHOW 失败还要再试 MSMF），串行等待会让「连接」
           看起来像死掉、全局画面迟迟不出现。真机实测：MSMF 打开内置摄像头 **40 s**。
        """
        if generation != self._cam_gen:
            return
        # 先把「正在打开…」告诉前端：否则占位帧上什么都不写，用户不知道是在等还是坏了
        kinds = (["wrist"] if camera_index2 is None else
                 (["wrist", "global"] if int(camera_index2) != int(camera_index)
                  else ["wrist"]))
        for k in kinds:
            self.camera_errors[k] = "正在打开相机 #{}…".format(
                camera_index if k == "wrist" else camera_index2)
        await self.broadcast({"type": "camera", **self._camera_snapshot()})
        if camera_index2 is None:
            await self.open_camera(camera_index, "wrist", generation=generation)
        elif int(camera_index2) == int(camera_index):
            await self.open_camera(camera_index, "wrist", generation=generation)
            await self.open_camera(camera_index2, "global", generation=generation)
        else:
            await asyncio.gather(self.open_camera(camera_index, "wrist", generation=generation),
                                 self.open_camera(camera_index2, "global", generation=generation))

    async def connect(self, mode: str, port: str, baudrate: int, camera_index: int,
                      camera_index2: int = None, mapping: str = None, ratio: float = 1.0):
        if self._connection_lock.locked():
            await self.log("warn", "连接状态正在变更，请稍后重试")
            return
        async with self._connection_lock:
            await self._connect(mode, port, baudrate, camera_index, camera_index2, mapping, ratio)

    async def _connect(self, mode, port, baudrate, camera_index, camera_index2, mapping, ratio):
        if self.connected:
            await self.log("warn", "已连接，请先断开")
            return
        # 重力映射先校验：柔顺/示教依赖它，映射不合格就别开串口
        gravity = None
        self._mapping = None
        if mode == "hardware":
            # 客户端显式给了路径就以它为准（不可用则硬失败，用户明确要求了）；
            # 没给就回退到本机默认的 sign_mapping.json —— 让「标定做完 = 能进逆运动学」成立。
            explicit = bool(mapping)
            path = mapping or (
                str(DEFAULT_MAPPING_FILE) if DEFAULT_MAPPING_FILE.is_file() else "")
            mp = None
            if path:
                try:
                    mp = load_mapping(path, require_solvable=True)
                except GravityError as exc:
                    if explicit:
                        await self.log("error", "重力映射不可用：{}（柔顺/示教将被拒绝）".format(exc))
                        return
                    await self.log("warn", "默认重力映射不可用：{} —— 已改用占位值"
                                           "（柔顺/示教会被拒绝）".format(exc))
            if mp is not None:
                gravity = GravityCompensator(joint_signs=mp["sign"], zero_offset=mp["m0"],
                                             tau_scale=mp["scale"], ratio=float(ratio))
                # 同一份映射也供视觉伺服用：下降要把电机读数换算成 URDF 关节角
                self._mapping = {"sign": {m: float(mp["sign"][m]) for m in ARM_IDS
                                          if m in mp["sign"]},
                                 "m0": {m: float(mp["m0"][m]) for m in ARM_IDS
                                        if m in mp["m0"]},
                                 # 软件零位（zero_calib 2026-10-10 起写入）：
                                  # 供快照显示相对软件零位的关节角；m0 仍是 URDF 锚点。
                                 "home_motor": dict(mp.get("home_motor") or {}),
                                 "home_q": dict(mp.get("home_q") or {})}
                await self.log("info", "重力映射已加载（{}）：{}（关键关节可信，总比例 {:.2f}）"
                               .format("客户端指定" if explicit else "服务端默认", path,
                                       ratio))
            else:
                gravity = GravityCompensator(ratio=float(ratio))
                await self.log("warn", "未指定重力映射，使用占位值（全 +1 / 全 0 / 全 1）——"
                                       "柔顺/示教会被拒绝；请填「重力映射 JSON」"
                                       "（本机已有辨识结果：arm_control/sign_mapping.json）")
        else:
            # 仿真：位置本来就以虚拟 q=0 起算，不套用真机的零位偏移
            self._mapping = {"sign": {m: 1.0 for m in ARM_IDS},
                             "m0": {m: 0.0 for m in ARM_IDS}}

        if mode == "hardware":
            if not pyserial_available():
                await self.log("error", "未安装 pyserial，无法连接真机")
                return
            opening = asyncio.create_task(asyncio.to_thread(self._connect_hardware, port, baudrate))
            try:
                self.transport, self.arm = await asyncio.shield(opening)
            except asyncio.CancelledError:
                with suppress(Exception):
                    transport, _ = await opening
                    await asyncio.to_thread(transport.close)
                raise
            except Exception as exc:  # noqa: BLE001
                await self.log("error", "真机连接失败：{}: {}".format(
                    type(exc).__name__, exc))
                return
            self.mode = "hardware"
            await self.log("info", "真机已连接：{} @ {}".format(
                self.transport.port, baudrate))
            await self.log("info", "软限位 = 实测机械全行程（电机读数）：" + " ".join(
                "ID{}[{:.2f},{:.2f}]".format(m, *ARM_MOTOR_LIMITS[m])
                for m in sorted(ARM_MOTOR_LIMITS)))
        else:
            center = {mid: 0.0 for mid in ARM_IDS + [GRIPPER_ID]}
            self.arm = create_sim_arm(build_limits(center, DEFAULT_WINDOW), loop_hz=100.0)
            gravity = (MujocoGravityCompensator(ratio) if self.arm.engine == "mujoco"
                       else GravityCompensator(ratio=float(ratio)))
            self.mode = "sim"
            await self.log("info", f"仿真模式已连接（{self.arm.engine}）")

        self._home = {}
        self._compliant = False
        # 新会话：清空温度报警态，否则「上次已报过、这次不再报」会让刚连上/刚刷新的
        # 浏览器看不到那条已经存在的过热告警（电机还是热的，人却不知道）。
        self._temp_alarm_ids = set()
        self._temp_check_t = 0.0
        self.gravity = gravity
        self._window = DEFAULT_WINDOW
        self._kp = DEFAULT_KP
        self._kd = DEFAULT_KD
        self._prev_loop_count = 0
        self._prev_loop_t = time.perf_counter()
        # 新连接：笛卡尔模式必须回到默认的关节模式，并丢弃上一连接的逆解器
        self._cart_mode = False
        self._rcm_mode = False
        self._rcm_pivot = None
        self._cart_solver = None
        self._cart_cfg = None
        self._cart_block_at = None
        self._cart_block_kind = ""
        self._cart_bb.clear()          # 新会话：上一连接的黑匣子已落盘，缓冲清空
        # 新连接使用新的标志；旧抓取任务仍持有已取消的标志。
        self._grab_stop = threading.Event()
        self._grab_busy = False
        self._cam_gen += 1
        self._camera_slot_locks = {kind: asyncio.Lock() for kind in self.CAM_KINDS}
        self._cam_task = asyncio.create_task(
            self._open_cameras(camera_index, camera_index2, generation=self._cam_gen))
        await self.broadcast(self.snapshot())

    def _connect_hardware(self, port: str, baudrate: int):
        """（阻塞）探测各电机在线 → 建**实测全行程**绝对限位 → 建 Arm。在 worker 线程中调用。"""
        probe = ATTransport(port=port, baudrate=baudrate, read_only=True)
        probe.open()
        try:
            # ⚠️ 先握手，把「适配器刚被打开、内部 MCU 还没就绪」这段窗口熬过去。
            #    不做这一步的话，开探的第一轮整轮丢帧，会被报成「总线整体不通」。
            #    返回值只进诊断文案：False 并不代表一定连不上（后面还有整轮重扫）。
            adapter_alive = probe.handshake(retries=CONNECT_HANDSHAKE_RETRIES,
                                            timeout=CONNECT_HANDSHAKE_TIMEOUT)

            # ⚠️ 这里读到的 MECH_POS 是 **0~2π 单圈报告**，只用来确认「电机在线」，
            #    **不能**拿来当限位中心（与反馈 position_rad / 实测全行程表不同一圈）。
            # ⚠️ 必须**探完全部**再报错：只报第一个失败的 ID 时，「全总线静默」和
            #    「某一个电机坏了」在日志里长得一模一样，用户没法判断该查电源还是
            #    查一根线（实测踩过：连了十几次只看到「ID1 无响应」）。
            # ⚠️ 重扫的是**整轮**而不是「单个 ID 重试」：开探丢帧是整条链路的现象，
            #    整轮重扫一次就能覆盖全部 ID，也不会把总耗时乘以 7。
            silent = []
            for sweep in range(CONNECT_SWEEP_ROUNDS):
                silent = []
                for mid in ARM_IDS + [GRIPPER_ID]:
                    _idx, val = probe.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
                    if val is None:
                        silent.append(mid)
                if not silent:
                    break
                if sweep + 1 < CONNECT_SWEEP_ROUNDS:
                    time.sleep(CONNECT_SWEEP_GAP)
        finally:
            probe.close()

        if silent:
            if len(silent) == len(ARM_IDS) + 1:
                # 把「系统里真实存在的串口」列出来 —— 2026-10-08 那次故障就是端口号
                # 从 COM12 漂成 COM15、而客户端仍传旧号（口能打开却探不到电机），
                # 旧文案只让人去查线材/电源，方向被完全带偏。
                try:
                    avail = "、".join(dev for dev, _desc in list_serial_ports()) or "（一个都没有）"
                except Exception:  # noqa: BLE001
                    avail = "（读取失败）"
                raise RuntimeError(
                    "{} @ {} 上 6 个电机**全部无应答**（已自动整轮重扫 {} 轮；握手自检：{}）。"
                    "排查顺序：① **串口号是否已变** —— 拔插 USB 口后 CH340 会换号，"
                    "本机当前可用串口：{}（请在客户端重新选口；建议在设备管理器的"
                    "「端口设置 → 高级」里把 CH340 的 COM 号固定下来）；"
                    "② 机械臂电源是否已开；③ USB-CAN 适配器的 CAN_H/CAN_L 是否接好；"
                    "④ 波特率是否为 {}；⑤ 适配器是否被上一次非正常退出卡死"
                    "（拔插一次 USB 即可复位）。也可用 `python -m arm_control.transport` "
                    "做链路体检（只读，不改电机状态）".format(
                        port, baudrate, CONNECT_SWEEP_ROUNDS,
                        "适配器有应答" if adapter_alive else "适配器也无应答",
                        avail, baudrate))
            raise RuntimeError(
                "{} @ {} 上 ID{} 无响应（其余电机有应答）—— 查该电机的接线/供电/ID"
                .format(port, baudrate, "/".join(str(m) for m in silent)))

        tr = ATTransport(port=port, baudrate=baudrate, read_only=False)
        try:
            tr.open()
            arm = _make_hardware_arm(tr, build_measured_limits(), arm_params_map())
        except Exception:
            tr.close()
            raise
        return tr, arm

    async def disconnect(self):
        async with self._connection_lock:
            await self._disconnect()

    async def _disconnect(self):
        self._invalidate_voice()
        # 先掐伺服：断开过程中机械臂对象会消失，正在跑的闭环必须立刻停手
        self._grab_stop.set()
        self._cancel_grasp_monitor()
        await self.stop_replay()
        await self.stop_teaching(save=False)
        # 断开前落盘黑匣子（此时 arm 仍在，`_cart_bb_append` 记的 target 才拿得到）
        await self._cart_bb_dump("disconnect")
        if self.arm is not None:
            try:
                await asyncio.to_thread(self.arm.disable)
            except Exception:  # noqa: BLE001
                await self.log("error", "[STOP_UNCONFIRMED] 断开前停止异常；保留连接以便核对")
                return
            if getattr(self.arm, "stop_state", "idle") == "unconfirmed":
                await self.log("error", "[STOP_UNCONFIRMED] 停止发送失败；保留连接以便核对")
                return
        if self.transport is not None:
            try:
                await asyncio.to_thread(self.transport.close)
            except Exception:  # noqa: BLE001
                pass
        self.transport = None
        self.arm = None
        self.mode = None
        self.gravity = None
        self._home = {}
        self._compliant = False
        self._cart_mode = False
        self._rcm_mode = False
        self._rcm_pivot = None
        self._cart_solver = None
        self._cart_cfg = None
        # 断开 → 下次连接算新会话，温度报警态一并清空（见 connect 里的说明）
        self._temp_alarm_ids = set()
        self._temp_check_t = 0.0
        # 作废还在后台打开相机的任务（它可能正卡在 MSMF 的 40 s 里），
        # 否则它醒来后会把相机挂回 `self.cameras` —— 断开却仍占着摄像头。
        self._cam_gen += 1
        await self.close_camera()
        await self.log("info", "已断开")
        await self.broadcast(self.snapshot())

    # ------------------------------------------------------------ 使能/安全
    async def enable(self, kp: float, kd: float, window: float):
        if self.arm is None:
            await self.log("warn", "未连接，无法使能")
            return
        if self.arm.is_enabled:
            await self.log("warn", "已使能")
            return
        self._kp = float(kp)
        self._kd = float(kd)
        try:
            pos = await asyncio.to_thread(
                self.arm.enable, None, self._kp, self._kd, 0.2, False)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "使能失败：{}: {}".format(type(exc).__name__, exc))
            return
        # ⚠️ 使能后**必须逐个核对**：只要有一个电机没真正进入使能态（无反馈 / 故障位），
        #    就是「部分使能」—— 有的关节顶住、有的关节瘫着，整臂姿态完全不可预期
        #    （真机风险：看上去使能成功，一动才发现某个关节根本没出力）。
        #    任一失败 → **立即撤销使能并中止**，绝不带着残缺状态继续工作。
        bad = self._enable_health(sorted(pos))
        if bad:
            try:
                await asyncio.to_thread(self.arm.disable)
            except Exception as exc:  # noqa: BLE001
                await self.log("error", "使能中止时失能异常：{}: {}".format(
                    type(exc).__name__, exc))
            await self.log("error", "使能失败，已中止（已撤销使能）：" + "；".join(bad)
                                  + "。请检查该电机供电/通讯/故障位后重试")
            await self.broadcast(self.snapshot())
            return
        self._home = dict(pos)
        # 每次使能都当作新一轮温度巡检：巡检只在 enabled 时跑，失能期间发生的变化
        # （比如温度掉回 45℃）不会被观察到，留着旧的报警集合会导致「再热起来也不报」。
        self._temp_alarm_ids = set()
        self._temp_check_t = 0.0
        await self.log("info", "已使能 {} 个关节（ID1–ID5 + 夹爪 ID6，同一控制环）kp={} kd={}；"
                               "起始位姿 {}（位置控制会**锁住当前位姿**，要手拖请勾「柔顺模式」）".format(
                                   len(pos), self._kp, self._kd,
                                   " ".join("ID{}={:+.3f}".format(m, pos[m]) for m in sorted(pos))))
        await self._log_joint_health(sorted(pos))
        if window and abs(float(window) - self._window) > 1e-9:
            await self.set_window(window)
        await self.broadcast(self.snapshot())

    async def _log_joint_health(self, ids):
        """
        使能后逐关节报一次健康状态（**含夹爪 ID6**），把「夹爪到底使能了没有」变成可核对的事实。

        以前只有一句「已使能」，若某个电机没真正进入使能态（无反馈 / 故障位），
        用户只能从「拖不动/拖得动」去猜 —— 夹爪最容易被误判成「没使能」。
        ⚠️ 现在 `enable()` 已经**先**用 `_enable_health` 把坏电机拦下来并中止，
        所以这里只会打印「全绿」的那一行状态。
        """
        fb = self.arm.get_feedback() if self.arm is not None else {}
        parts = []
        for mid in ids:
            f = fb.get(mid) or {}
            pos = f.get("position_rad")
            temp = f.get("temperature_c")
            parts.append("ID{}=--".format(mid) if pos is None else
                         "ID{}={:+.3f}{}".format(
                             mid, pos, "" if temp is None else "({:.0f}℃)".format(temp)))
        await self.log("info", "使能后状态：" + " ".join(parts))

    def _enable_health(self, ids) -> list:
        """
        逐个核对电机是否**真正进入使能态**（有位置反馈、且没有故障位）。

        Returns:
            描述字符串列表；**空列表 = 全部正常**。任一非空即视为「部分使能」，
            必须撤销使能并中止（见 `enable()`）。
        """
        fb = self.arm.get_feedback() if self.arm is not None else {}
        bad = []
        for mid in ids:
            f = fb.get(mid) or {}
            if f.get("position_rad") is None:
                bad.append("ID{} 无反馈".format(mid))
                continue
            faults = list(f.get("faults") or [])
            if faults:
                bad.append("ID{} 故障位 {}".format(mid, faults))
        return bad

    async def _check_temp_alarm(self, now: float):
        """
        电机温度巡检：任一电机（**含夹爪 ID6**）温度升到 `TEMP_ALARM_C` 就推一条
        `temp_alarm` 事件，前端据此**自动弹窗**。

        与 σ_min 告警同一条防刷屏思路 —— **只在状态发生变化时推**：
        - 某电机刚越过阈值（不在报警集合里）→ 推一条 `level="alarm"`；
        - 报警中的电机降到 `TEMP_CLEAR_C` 以下 → 移出集合，全都恢复时推一条
          `level="clear"`（让前端把横幅撤掉）。
        温度在 60 附近抖动时因为滞后带（60/55）不会来回弹窗。

        ⚠️ **只提醒，不动机器**：温度不是急停条件（80 ℃ 才是臂侧硬上限，且由
           `JointLimit.temp_max` 记进 issues 列表）。自动降速/失能会让正在夹持的
           工件掉落，那是比过热更危险的事，所以这里不擅自介入控制。
        """
        if self.arm is None or now - self._temp_check_t < TEMP_CHECK_PERIOD:
            return
        self._temp_check_t = now

        fb = self.arm.get_feedback()
        if not fb:
            return
        hot, temps = {}, {}
        for mid in list(ARM_IDS) + [GRIPPER_ID]:
            t = (fb.get(mid) or {}).get("temperature_c")
            if t is None:
                continue
            try:
                t = float(t)
            except (TypeError, ValueError):
                continue
            temps[mid] = t
            if t >= TEMP_ALARM_C:
                hot[mid] = t

        newly = sorted(m for m in hot if m not in self._temp_alarm_ids)
        # 恢复：必须降到解除阈值以下，且在报警集合里
        recovered = sorted(m for m in self._temp_alarm_ids
                           if m not in hot and temps.get(m, TEMP_ALARM_C) < TEMP_CLEAR_C)

        if newly:
            self._temp_alarm_ids |= set(hot)
            # 手柄长震（用户要「较长的一次振动」）：在**广播/播报之前**先起振，
            # 让触觉提醒尽量与前端 TTS 同时到达。只提醒，不动机器。
            self._gp_rumble.play(1.0, 1.0, TEMP_RUMBLE_MS)
            detail = "、".join("{} = {:.1f}℃".format(
                JOINT_NAMES.get(m, "ID{}".format(m)), hot[m])
                for m in sorted(hot))
            text = "电机温度报警：{}，已超过 {:.0f}℃ —— 请降低负载或暂停使用，并检查散热".format(
                detail, TEMP_ALARM_C)
            await self.log("warn", text)
            await self.broadcast({
                "type": "temp_alarm", "level": "alarm", "threshold": TEMP_ALARM_C,
                "ids": sorted(hot), "temps": {str(m): round(t, 1) for m, t in hot.items()},
                "text": text,
            })
        elif recovered:
            self._temp_alarm_ids -= set(recovered)
            if not self._temp_alarm_ids:
                await self.log("info", "电机温度已恢复：{} 已降到 {:.0f}℃ 以下".format(
                    "、".join("ID{}".format(m) for m in recovered), TEMP_CLEAR_C))
                # 这里**不再推 clear 事件**：前端那条常驻横幅是由每一帧状态里的
                # temp 直接算出来的（见 `updateTempBanner`），温度一降就自己消失，
                # 比依赖一条可能丢掉的「恢复」事件更可靠。事件只负责弹窗。

    async def disable(self):
        self._invalidate_voice()
        if self.arm is None:
            return
        self._grab_stop.set()
        self._cancel_grasp_monitor()
        await self.stop_replay()
        await self.stop_teaching(save=False)
        try:
            await asyncio.to_thread(self.arm.disable)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "失能失败：{}".format(exc))
            return
        self._compliant = False
        self._cart_mode = False
        self._rcm_mode = False
        self._rcm_pivot = None
        # 失能也属于「可能出事」的时间点：把笛卡尔黑匣子落盘备查
        await self._cart_bb_dump("disable")
        status = getattr(self.arm, "stop_state", "idle")
        if status == "unconfirmed":
            await self.log("error", "[STOP_UNCONFIRMED] 失能指令发送失败；请现场确认")
        elif status == "requested":
            await self.log("warn", "已发送失能请求，驱动停稳尚未确认")
        else:
            await self.log("warn", "仿真已失能")
        await self.broadcast(self.snapshot())

    async def estop(self):
        self._invalidate_voice()
        if self.arm is None:
            return
        self._grab_stop.set()
        self._cancel_grasp_monitor()
        self._replay_stop.set()
        # 手柄短震（用户要「短促一次」）：放在所有 await 之前，尽快给出触觉反馈
        self._gp_rumble.play(1.0, 1.0, ESTOP_RUMBLE_MS)
        try:
            await asyncio.to_thread(self.arm.emergency_stop, False)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "急停异常：{}".format(exc))
        await self.stop_replay()
        self._compliant = False
        self._cart_mode = False
        self._rcm_mode = False
        self._rcm_pivot = None
        # 急停是最典型的「可能出事」时间点：先落盘黑匣子，再收尾
        await self._cart_bb_dump("estop")
        # ⚠️ 示教器必须走 `stop_teaching` 正式收掉（join 录制线程 + 状态归位）：
        #    旧代码这里直接 `self.teacher = None`，正在录制的线程会变成**孤儿**，
        #    急停后仍在往轨迹缓冲里写数据（与 `disable()` 的行为也不一致）。
        await self.stop_teaching(save=False)
        status = getattr(self.arm, "stop_state", "idle")
        if status == "unconfirmed":
            await self.log("error", "[STOP_UNCONFIRMED] 急停指令发送失败；请立即切断电源并核对机械臂状态")
        else:
            await self.log("warn", "急停：已请求停止控制并发送失能指令；请核对机械臂状态")
        await self.broadcast(self.snapshot())

    async def set_window(self, window: float):
        """以**当前实测位姿**为中心，在实测全行程内收窄出一个 ±window 的保守子窗口

        ⚠️ 真机默认就是实测全行程（`build_measured_limits`），本操作只做**收窄**：
           绝对限位下取「中心±window」与「实测行程」的交集，永远不会超出机械行程，
           所以误点也不会把行程永久缩小到不可恢复（重连即恢复全行程）。
        """
        if self.arm is None:
            return
        if not math.isfinite(window) or self._motion_owner() not in ("idle", "cart", "rcm"):
            await self.log("warn", "活动窗口无效，或当前任务不允许调整窗口")
            return
        window = max(0.05, min(3.0, float(window)))
        arm = self.arm
        fb = arm.get_feedback()
        ids = [mid for mid in arm.limiter.ids if arm.limiter.limit_of(mid).multi_turn]
        fresh = getattr(arm, "fresh_positions", None)
        positions = fresh(ids) if fresh else {mid: (fb.get(mid) or {}).get("position_rad") for mid in ids}
        windows, model_windows = {}, {}
        for mid in ids:
            pos = positions.get(mid)
            if pos is None or not math.isfinite(pos):
                await self.log("error", "ID{} 无有效反馈，拒绝重建全部窗口".format(mid))
                return
            lim = arm.limiter.limit_of(mid)
            lo, hi = float(pos) - window, float(pos) + window
            if not lim.relative_window:
                lo, hi = max(lo, lim.pos_min), min(hi, lim.pos_max)
                if not (lo < hi and lo <= pos <= hi):
                    await self.log("warn", "ID{} 实测超出当前行程，保持全部原限位".format(mid))
                    return
            if getattr(arm, "engine", None) == "mujoco" and lim.relative_window:
                model_windows[mid] = (lo, hi)
            else:
                windows[mid] = (lo, hi)
        if model_windows and not arm.set_joint_windows(model_windows):
            await self.log("warn", "仿真活动窗口无交集，保持全部原限位")
            return
        if windows:
            with arm._lock:
                for mid, (lo, hi) in windows.items():
                    lim = arm.limiter.limit_of(mid)
                    lim.pos_min, lim.pos_max = lo, hi
                    last = arm.limiter.last_command(mid)
                    if last is not None and not lo <= last <= hi:
                        arm.limiter.commit(mid, positions[mid])
        self._window = window
        await self.log("info", "活动窗口已收窄：当前位姿 ±{:.3f} rad（不超过实测全行程）".format(window))
        await self.broadcast(self.snapshot())

    # ------------------------------------------------------------ 关节控制
    def _invalidate_voice(self):
        self._voice_epoch += 1
        self._voice_pending.clear()

    async def set_target(self, mid, pos, *, owner=None):
        if self._home_waiting or not self._require_enabled():
            await self.log("warn", "未使能，指令被忽略")
            return
        current = self._motion_owner()
        if current != (owner or "idle") or (owner == "grab" and self._grab_stop.is_set()):
            await self.log("warn", f"[MOTION_BUSY] {current} 状态下拒绝写入关节目标")
            return
        self._write_target(mid, pos)

    def set_target_batch(self, rows):
        if not self._require_enabled():
            return {"accepted": False, "code": "NOT_ENABLED"}
        if self._motion_owner() != "idle":
            return {"accepted": False, "code": "MOTION_BUSY"}
        arm = self.arm
        if not isinstance(rows, list) or not 1 <= len(rows) <= len(arm.limiter.ids):
            return {"accepted": False, "code": "INVALID_TARGETS"}
        targets = {}
        for row in rows:
            if not isinstance(row, dict):
                return {"accepted": False, "code": "INVALID_TARGETS"}
            mid, pos = row.get("id"), row.get("pos")
            if type(mid) is not int or mid not in arm.limiter:
                return {"accepted": False, "code": "UNKNOWN_JOINT"}
            if mid in targets:
                return {"accepted": False, "code": "DUPLICATE_JOINT", "joint_id": mid}
            try:
                if type(pos) not in (int, float) or not math.isfinite(pos):
                    raise ValueError("invalid position")
            except (ValueError, OverflowError):
                return {"accepted": False, "code": "INVALID_POSITION", "joint_id": mid}
            targets[mid] = float(pos)
        code, mid = arm.submit_position_targets(targets, .25)
        return {"accepted": code == "ACCEPTED", "code": code, "joint_id": mid}

    def _write_target(self, mid, pos):
        """Local write primitive; external callers must go through set_target."""
        mid = int(mid)
        value = float(pos)
        if not math.isfinite(value):
            raise ValueError("关节目标必须是有限数")
        self.arm.set_target(mid, value)

    def _increment_target(self, mid, delta):
        target = self.arm.get_target(mid)
        if target is None:
            return
        delta = float(delta)
        if not math.isfinite(delta):
            raise ValueError("关节增量必须是有限数")
        limit = self.arm.limiter.limit_of(mid)
        base = min(limit.pos_max, max(limit.pos_min, target))
        self.arm.set_target(mid, min(limit.pos_max, max(limit.pos_min, base + delta)))

    async def jog(self, mid, delta):
        if not self.enabled:
            return
        # 瞬时指令闸门：示教 / 回放 / 抓取正在进行时不许插一脚（会抢同一批关节）
        if not await self._require_no_owner("点动"):
            return
        if self._motion_owner() in ("cart", "rcm"):
            await self.log("warn", "末端控制模式下不接受单关节增量，请先切回关节模式")
            return
        mid = int(mid)
        # ⚠️ 柔顺模式下**所有**关节 kp=0，位置指令不产生任何位置力矩 —— 旧版这里是
        #    **静默无反应**（用户实测「柔顺后手柄控不了 ID1–ID5，而夹爪能动」，因为
        #    `gripper()` 显式带 kp=GRIP_KP 覆盖了 0）。手柄要点动就说明用户要电动
        #    控制：先无扰动退出柔顺（目标与增量基准都对齐实测，不会猛冲）再点动，
        #    绝不能让摇杆静默失效。
        if self._compliant:
            await self.log("info", "检测到手柄点动，自动退出柔顺模式并接管位置控制")
            await self.set_compliant(False)
            if self._compliant:      # 退出失败（无反馈）→ 不点动，避免假动作
                return
        if self._motion_owner() != "idle" or not self.enabled:
            return
        try:
            self._increment_target(mid, delta)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "点动失败 ID{}：{}".format(mid, exc))

    async def home(self, *, reserve_until_arrival=False):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法回位")
            return
        if not self._home:
            await self.log("warn", "未记录起始位姿")
            return
        # 瞬时指令闸门：示教 / 回放 / 抓取正在进行时不许回位（它们会在逐帧改写目标，
        # 回位永远到不了位，且两股指令互斗）。
        if not await self._require_no_owner("回位"):
            return
        # 同 `jog()`：柔顺模式下 kp=0，回位指令同样**静默无效**（目标动了但不出力）。
        # 回位是明确的「把臂开回起点」意图 → 自动退出柔顺。
        if self._compliant:
            await self.log("info", "检测到回位指令，自动退出柔顺模式并接管位置控制")
            await self.set_compliant(False)
            if self._compliant:
                return
        # 笛卡尔模式下每帧 `_cart_tick` 都会把各关节目标重写为「当前实测位姿」，
        # 回位会被它逐帧抹掉 → 先切回关节模式（内部是无扰动对齐）。
        # RCM 同理（`rcm_jog` 帧也在改目标），一并先退出。
        if self._cart_mode:
            await self.set_cart_mode(False)
            if self._cart_mode:
                return
        if self._rcm_mode:
            await self.set_rcm_mode(False)
            if self._rcm_mode:
                return
        if self._motion_owner() != "idle" or not self.enabled:
            return False
        for mid, pos in self._home.items():
            try:
                limits = self.arm.limiter.limit_of(mid)
                if not limits.pos_min <= pos <= limits.pos_max:
                    raise ValueError(f"ID{mid} 回位目标不在当前限位内")
            except Exception as exc:
                await self.log("warn", f"[HOME_LIMIT] {exc}")
                return False
        if reserve_until_arrival and any(self.arm.limiter.last_command(mid) is None for mid in self._home):
            await self.log("warn", "[HOME_FEEDBACK] 缺少可用于撤回回位的下发基准")
            return False
        for mid, pos in self._home.items():
            try:
                self.arm.set_target(mid, pos)
            except Exception as exc:
                await self.log("error", f"[HOME_TARGET] {exc}")
                return False
        if reserve_until_arrival:
            self._home_waiting = True
            self._cancel_grasp_monitor()
            return True
        await self.log("info", "回起始位姿（由限幅器缓慢逼近）")
        return True

    async def home_disable(self):
        """
        「所有电机先回零再失能」：仅在实测确认到位后失能。

        与 `disable()` 直接断电的区别：直接失能时臂可能停在任意位姿、靠重力下坠；
        先回位再断电，落点就是使能时那个**已知/被托住**的位姿，更安全。

        判据与超时见 `HOME_DISABLE_TOL` / `HOME_DISABLE_TIMEOUT`。
        """
        if self.arm is None:
            await self.log("warn", "未连接，无法回零失能")
            return
        if not self.enabled or self._home_waiting:
            await self.log("warn", "未使能，忽略「先回零再失能」")
            return
        # 回位期间任何还在改写目标的自动化（回放/示教/抓取）都必须先停 ——
        # 否则它们会逐帧把目标写回去，回位永远到不了位。
        self._grab_stop.set()
        await self.stop_replay()
        await self.stop_teaching(save=False)
        arm = self.arm
        if not await self.home(reserve_until_arrival=True):
            return
        try:
            deadline = time.monotonic() + HOME_DISABLE_TIMEOUT
            while self.enabled and arm is self.arm and time.monotonic() < deadline:
                err = self._home_error()
                if err is not None and err <= HOME_DISABLE_TOL:
                    await self.disable()
                    return
                await asyncio.sleep(0.05)
            if self.enabled and arm is self.arm:
                for mid in self._home:
                    last = arm.limiter.last_command(mid)
                    limit = arm.limiter.limit_of(mid)
                    if last is not None and limit.pos_min <= last <= limit.pos_max:
                        arm.set_target(mid, last)
                await self.log("warn", "[HOME_UNCONFIRMED] 未确认回位，取消失能并撤回回位目标")
        finally:
            self._home_waiting = False

    def _home_error(self):
        """各关节「实测位置 − 回位目标」的最大绝对值（rad）；拿不到反馈返回 None"""
        fb = self.arm.get_feedback() if self.arm is not None else {}
        fresh = getattr(self.arm, "fresh_positions", None)
        positions = fresh(self._home) if fresh else {mid: (f or {}).get("position_rad") for mid, f in fb.items()}
        worst = 0.0
        for mid, pos in self._home.items():
            cur = positions.get(mid)
            if cur is None or not math.isfinite(float(cur)):
                return None
            velocity = (fb.get(mid) or {}).get("velocity_rad_s")
            if velocity is None or not math.isfinite(velocity) or abs(velocity) > .05:
                return None
            worst = max(worst, abs(float(cur) - float(pos)))
        return worst

    async def set_gains(self, kp: float, kd: float):
        if self.arm is None or not self.enabled or self._motion_owner() != "idle":
            await self.log("warn", "[MOTION_BUSY] 仅在使能且空闲时允许调整臂关节增益")
            return
        kp, kd = float(kp), float(kd)
        ids = [mid for mid in ARM_IDS if mid in self.arm.limiter]
        if not ids or not all(0 < kp <= self.arm.limiter.limit_of(mid).kp_max
                              and 0 <= kd <= self.arm.limiter.limit_of(mid).kd_max for mid in ids):
            await self.log("warn", "[GAIN_LIMIT] 臂关节增益超范围")
            return
        feedback = self.arm.get_feedback()
        if self.mode == "hardware":
            positions = self.arm.fresh_positions(ids)
            feedback = {mid: {"position_rad": pos} for mid, pos in positions.items()}
        positions = {mid: (feedback.get(mid) or {}).get("position_rad") for mid in ids}
        if any(pos is None or not self.arm.limiter.limit_of(mid).pos_min
               <= pos <= self.arm.limiter.limit_of(mid).pos_max for mid, pos in positions.items()):
            await self.log("warn", "[GAIN_FEEDBACK] 缺少健康实测位置，拒绝调整增益")
            return
        if not self._align_targets(feedback, ids, strict=True):
            await self.log("warn", "[GAIN_FEEDBACK] 无法对齐实测位置，拒绝调整增益")
            return
        self._kp, self._kd = kp, kd
        for mid in ids:
            self.arm.set_gains(mid, kp, kd)
        await self.log("info", "增益已更新 kp={} kd={}".format(self._kp, self._kd))

    async def set_gravity_ratio(self, ratio):
        """
        「重力补偿微调」滑条：运行时缩放柔顺模式的重力前馈总比例。

        背景：当前 α（sign_mapping.json 的 scale）是 2026-09-23 用**修正前** URDF
        辨识的，2026-09-29 末端朝向修正后 τ_urdf 已变而 α 未重辨识 → 前馈系统性
        偏小（ID2 欠 ~5% / ID3 欠 ~12% / ID4、ID5 欠 ~69%），柔顺下 kp=0 全靠前馈
        顶重力，于是「任意位置无法悬停、自身重力抵消不掉（下坠）」。
        本滑条是**现场应急手段**：下坠 → 调大、上飘 → 调小；根治必须重跑
        `python -m arm_control.sign_identify --record` + `--solve --out` 重新辨识 α。

        校验：有限数且在 [GRAVITY_RATIO_MIN, GRAVITY_RATIO_MAX] 内，非法原样拒绝
        （不改动当前值），避免一条坏消息把柔顺模式的前馈打到危险幅度。
        """
        if self.gravity is None:
            await self.log("warn", "未连接（无重力补偿器），gravity_ratio 被忽略")
            return
        try:
            r = float(ratio)
        except (TypeError, ValueError):
            await self.log("warn", "gravity_ratio={!r} 不是数字，已拒绝".format(ratio))
            return
        if not math.isfinite(r) or not (GRAVITY_RATIO_MIN <= r <= GRAVITY_RATIO_MAX):
            await self.log("warn", "gravity_ratio={} 超出允许范围 [{}, {}]，已拒绝".format(
                ratio, GRAVITY_RATIO_MIN, GRAVITY_RATIO_MAX))
            return
        old = self.gravity.ratio
        self.gravity.set_ratio(r)   # compute() 每周期现读 self.ratio → 下一拍生效
        await self.log("info", "重力补偿微调：{:.2f} → {:.2f}（柔顺下坠→调大，上飘→调小；"
                               "根治请重跑 sign_identify 重新辨识）".format(old, r))
        await self.broadcast(self.snapshot())

    def _align_targets(self, fb, ids, strict: bool = False) -> bool:
        """
        把各关节目标对齐到**实测位置**，并同步限幅器的「上一帧指令」基准。

        ⚠️ 只 `set_target` 是**不够**的 —— 这正是「关掉柔顺瞬间失控、力矩很大」的根因：
        [SafetyLimiter.clamp_command] 除位置软限位外还有一道**增量钳制**
        （每帧最多 `min(max_step, max_vel×dt)`，默认 0.02 rad / 0.5 rad/s），
        它的基准 `_last_cmd` 是**上一帧已下发的指令位置**，不是实测位置。
        柔顺模式下 kp=0，机械臂被手拖走，而 `_last_cmd` 一直停在**进入柔顺那一刻**的位姿；
        退出时若只改 target，恢复 kp=30 的那一帧里电机算的是
        「指令位置(旧位姿) − 实际位置(被拖走)」，误差可达 1 rad，且受 0.5 rad/s 增量上限
        卡住要好几秒才追平 → 力矩持续打满、机械臂被猛地拽回（很危险）。
        把 `_last_cmd` 一起 commit 成实测位置，首帧误差才是 0（无扰动切换 / bumpless transfer）。

        Returns: 是否全部对齐成功；`strict=True` 时有一个关节没反馈就立刻返回 False
                 （宁可不切也不能带着陈旧基准恢复增益）。
        """
        ids = list(ids)
        positions = {mid: (fb.get(mid) or {}).get("position_rad") for mid in ids}
        valid = {mid: pos for mid, pos in positions.items()
                 if pos is not None and math.isfinite(float(pos))}
        ok = len(valid) == len(ids)
        if strict and not ok:
            return False
        for mid, pos in valid.items():
            self.arm.set_target(mid, pos)
            self.arm.limiter.commit(mid, pos)
        return ok

    # ------------------------------------------------------------ 运动权限（模块互斥）
    #
    # 2026-10-14 23:02 事故定案：**同一批关节被两个模块同时下发指令 = 失控**。
    # 当时是「轨迹规划回放还在跑 → 进示教 → 点保存」，回放线程仍逐帧 `set_target`
    # 而示教线程逐帧把 kp 写 0 ⇒ 目标在跑、增益为 0；保存时恢复 kp 的下一帧，
    # 回放仍在往轨迹点下发 ⇒ 机械臂自己启动。旧代码对此**没有任何互斥**：
    # `start_teaching` 不停回放、不退笛卡尔/柔顺、不停抓取。
    #
    # 正确做法不是加一堆 if，而是**单一运动权限**：任何会驱动关节的模式入口，
    # 先进同一道门。

    #: 运动权限持有者的中文名（日志 / 前端提示共用）
    MOTION_NAMES = {
        "teach": "示教录制", "replay": "回放/规划执行", "grab": "视觉抓取",
        "cart": "笛卡尔模式", "rcm": "定点旋转", "compliant": "柔顺模式",
        "home": "回位并失能", "idle": "无",
    }

    def _motion_owner(self) -> str:
        """
        当前**实际**持有运动权限的模块。

        ⚠️ **派生**而非另存一份状态 —— 上次失控的根因就是「标志说没跑、线程还在
        改写目标」（两份真相不同步）。这里只读现存的权威来源：
        `teacher.is_active` / `_replay_thread` / `_grab_busy` / `_compliant` /
        `_rcm_mode` / `_cart_mode`。优先级按「谁最强势」排。
        """
        if self._home_waiting:
            return "home"
        if self.teacher is not None and self.teacher.is_active:
            return "teach"
        if self._replay_thread is not None:
            return "replay"
        if self._grab_busy:
            return "grab"
        if self._compliant:
            return "compliant"
        if self._rcm_mode:
            return "rcm"
        if self._cart_mode:
            return "cart"
        return "idle"

    async def _take_motion(self, who: str, what: str) -> str:
        """
        进入会驱动关节的模式前取得运动权限（同一时刻只允许一个持有者）。

        Returns:
            `""` = 放行；非空 = **拒绝原因**（已同时写进日志，前端会看到）。

        规则：
        * 无人持有 / 已是自己 → 放行；
        * 持有者是**可视活动**（示教录制 / 回放 / 抓取）→ **拒绝**，绝不静默停掉。
          旧版 `replay()` 会静默 `stop_teaching(save=False)`，把用户录了半天的动作
          直接扔掉（遗留 H3）；
        * 持有者是**被动模式**（柔顺 / 笛卡尔 / RCM）→ 沿用本仓既有惯例「先无扰动
          退出、再接管位置控制」（与 `jog` / `home` / 回放进门同一条规则），
          退出失败则拒绝。
        """
        cur = self._motion_owner()
        if cur == who or cur == "idle":
            return ""
        name = self.MOTION_NAMES.get(cur, cur)
        if cur == "teach":
            st = self._teaching_state()
            if st in ("recording", "paused"):
                reason = "{}被拒绝：正在示教录制（{}），请先「停止并保存」".format(what, st)
                await self.log("warn", reason)
                return reason
            await self.log("info", "{}：先收掉尚未开始的示教状态".format(what))
            await self.stop_teaching(save=False)
        elif cur in ("replay", "grab", "home"):
            reason = "{}被拒绝：正在「{}」，请先停止它再切换".format(what, name)
            await self.log("warn", reason)
            return reason
        else:
            await self.log("info", "{}：先无扰动退出「{}」并接管位置控制".format(what, name))
            if cur == "compliant":
                await self.set_compliant(False)
            elif cur == "rcm":
                await self.set_rcm_mode(False)
            elif cur == "cart":
                await self.set_cart_mode(False)
        left = self._motion_owner()
        if left not in ("idle", who):
            reason = "{}被拒绝：「{}」未能停干净，仍持有运动权限".format(
                what, self.MOTION_NAMES.get(left, left))
            await self.log("error", reason)
            return reason
        return ""

    async def _require_no_owner(self, what: str) -> bool:
        """
        瞬时指令（点动 / 回位）的闸门：示教或回放 / 抓取期间**拒绝**。

        它们是一次性改目标，不会"接管位置控制"，所以不走 `_take_motion`
        （那会去停掉别人）；但也不能在别人正在驱动同一批关节时插进去。
        """
        cur = self._motion_owner()
        if cur in ("idle", "compliant", "cart", "rcm"):
            return True
        await self.log("warn", "{}被忽略：当前正在「{}」".format(
            what, self.MOTION_NAMES.get(cur, cur)))
        return False

    async def set_compliant(self, on: bool):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法切换柔顺模式")
            return
        on = bool(on)
        if on == self._compliant:
            return
        if on:
            # 运动权限：进柔顺会接管关节（kp=0），示教录制 / 回放 / 抓取期间不许进
            # —— 否则「回放还在发目标 + kp 被归零」= 臂在重力下瘫软着走轨迹。
            _reason = await self._take_motion("compliant", "进入柔顺模式")
            if _reason:
                return
        # 切柔顺会把 kp 归零、目标改成实测位置：视觉伺服的闭环基础被破坏，
        # 必须先把正在跑的伺服掐掉（否则它还在按 J 算增量，纯属白动）。
        self._grab_stop.set()
        fb = self.arm.get_feedback()
        ids = list(self.arm.limiter.ids)
        if on:
            if self.gravity is None or not self.gravity.available:
                await self.log(
                    "warn",
                    "柔顺模式需要重力补偿（pinocchio + 惯量参数），当前不可用，已拒绝。"
                    "强行 kp=0 会让机械臂因重力下坠。")
                return
            # ⚠️ 占位映射（sign 全 +1 / m0 全 0 / α 全 1）在真机上会给出**方向对不上、
            #    幅度还大 1.8~5 倍**的前馈 —— 实测表现就是「某些关节被顶死、某些拖不动」。
            #    kp 已归零，电机完全听前馈的，宁可不进柔顺也不能用错映射。
            if self.mode == "hardware" and self.gravity.mapping_is_placeholder:
                await self.log(
                    "warn",
                    "柔顺模式需要**已辨识**的重力映射：当前用的是占位值（sign 全 +1 / "
                    "零位全 0 / 幅度全 1），前馈会算错姿态与幅度（关节被顶死/拖不动），已拒绝。"
                    "请在「重力映射 JSON」填 arm_control/sign_mapping.json 后重新连接。")
                return
            # 柔顺模式会接管关节（kp=0），笛卡尔逆解不能再插话 —— 但**必须走
            # `set_cart_mode(False)` 正式退出**（无扰动对齐 + 日志 + 广播 + 黑匣子落盘），
            # 不能只写 `self._cart_mode = False`：那样前端仍显示笛卡尔模式，用户以为
            # 摇杆在控末端，后端实际已在做关节点动（2026-09-29 事故的直接诱因之一）。
            if self._cart_mode:
                await self.set_cart_mode(False)
                if self._cart_mode:
                    await self.log("error", "退出笛卡尔模式失败（关节无反馈），拒绝进入柔顺")
                    return
            if not self._align_targets(fb, ids, strict=True):
                await self.log("error", "ID 无反馈，拒绝进入柔顺")
                return
            for mid in ids:
                self.arm.set_gains(mid, 0.0, 0.05)
            self.gravity.reset_smoothing()
            self.arm.set_torque_provider(self.gravity.make_provider(self.arm))
            self._compliant = True
            await self.log("info", "柔顺模式已开启：可手动拖动机械臂")
        else:
            # ⚠️ 无扰动切换：目标**和限幅器增量基准**都要对齐实测位置，否则恢复
            #    kp=30 的一瞬间就会按「旧指令位置 − 被拖走的实际位置」猛拉（见 _align_targets）。
            if not self._align_targets(fb, ids, strict=True):
                await self.log("error", "ID 无反馈，暂不退出柔顺（否则恢复增益瞬间猛冲）")
                return
            self.arm.set_torque_provider(None)
            for mid in ids:
                self.arm.set_gains(mid, self._kp, self._kd)
            self._compliant = False
            await self.log("info", "柔顺模式已关闭：恢复位置控制")
        await self.broadcast(self.snapshot())

    # ------------------------------------------------------------ 笛卡尔（逆运动学）模式
    # 手柄 □(button 2) 在「关节（正运动学）」与「笛卡尔（逆运动学）」之间切换：
    #   * **默认永远是关节模式**，只有前端显式发 `set_cart_mode{on:true}` 才可能进入；
    #   * 笛卡尔模式下摇杆不再逐关节点动，而是把原始量发给后端，由本模块做
    #     「实测 q → 位姿增量 → DLS 逆解 → 各关节目标」；
    #   * 所有目标**仍然走 `arm.set_target`**（从而经 `SafetyLimiter` 限位/限速），
    #     逆解本身也按 `ARM_SOFT_LIMITS` 钳制，绝不绕过限幅器。

    def _cart_mapping_ok(self) -> bool:
        """当前连接是否有可用的 sign/m0（把电机读数 ↔ URDF 关节角互转），ID1~ID5 齐全"""
        mp = self._mapping or {}
        sign = mp.get("sign") or {}
        m0 = mp.get("m0") or {}
        return all(m in sign and m in m0 for m in ARM_IDS)

    def _motor_to_q(self, fb: dict) -> dict:
        """
        电机读数 → URDF 关节角：`q = sign×(m − m0)`（ID1~ID5）。

        只读、纯展示用途：App 的 URDF 3D 视窗需要真实关节角，服务端直接把它放进
        快照，App 就不必再维护一份 sign/m0 —— 两份映射一旦不同步，仿真动作会和
        真机不符。缺映射或读数缺失的关节直接不给该键（前端按「无仿真数据」处理）。
        """
        if not self._cart_mapping_ok():
            return {}
        mp = self._mapping
        out = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None:
                continue
            out[mid] = float(mp["sign"][mid]) * (float(m) - float(mp["m0"][mid]))
        return out

    def _motor_to_qz(self, fb: dict) -> dict:
        """
        电机读数 → **用户软件零位**相对关节角：`qz = sign×(m − home_motor)`（ID1~ID5）。

        与 `_motor_to_q`（URDF q）的区别：`home_motor` 是 zero_calib 标定的「软件
        零位姿态」电机读数（2026-10-10 起 m0 恢复为 URDF 运动学锚点、不再被零位
        标定覆盖），`qz=0` 即用户摆定的软件零位姿态 —— App 关节面板用 qz 显示
        「离软件零位多少」，与 App 仿真器的零位约定一致。映射里没有 home_motor
        （旧标定文件 / 占位映射）时返回 {}，前端按「无零位参考」处理。
        """
        mp = self._mapping or {}
        hm = mp.get("home_motor") or {}
        if not hm:
            return {}
        sign = mp.get("sign") or {}
        out = {}
        for mid in ARM_IDS:
            if mid not in hm or mid not in sign:
                continue
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None:
                continue
            out[mid] = float(sign[mid]) * (float(m) - float(hm[mid]))
        return out

    def _cart_get_solver(self):
        """
        惰性构造逆解器；不可用返回 None 并把原因写进 `self._cart_error`。

        与 `grasp._setup_fk` / `_urdf_solver` 同源：BLAS 不在 PATH 时
        `np.linalg.*` 会让进程**硬崩**（0xC0000409，抛不出异常），只能在动手前看 PATH。
        """
        if self._cart_solver is not None:
            return self._cart_solver
        try:
            from arm_control.teleop_cartesian import (
                DEFAULT_MAX_ANG_VEL, DEFAULT_MAX_LIN_VEL, DEFAULT_WORKSPACE,
                CartesianSolver, blas_path_ok,
            )
        except Exception as exc:  # noqa: BLE001
            self._cart_error = "逆解模块不可用：{}: {}".format(type(exc).__name__, exc)
            return None
        if not blas_path_ok():
            self._cart_error = ("BLAS 不在 PATH（numpy 求逆会让进程硬崩），"
                                "请从 conda 环境 arm311 启动服务")
            return None
        # ⚠️ `sigma_freeze=0`：**不在求解器里整帧冻结** —— 冻结是死锁：位形越差越动不了，
        #    而「动不了」正是离开差位形的唯一手段（实机踩过：停在 r≈0 的折叠位形上，
        #    日志每帧刷「接近奇异位形…冻结本帧」，无论怎么推摇杆都不动，
        #    用户只能切回关节模式手动挪臂）。
        #    这里改为**优雅降级**：`CartesianSolver` 本身的 DLS 阻尼（σ<σ_warn 时
        #    λ 按 ratio² 放大并封顶 1.0）+ ξ 降速到 0.25 + 单帧增量等比钳制 +
        #    软限位硬钳制 + `SafetyLimiter` 逐帧增量钳制，已经把近奇异处的增量
        #    压得又小又有界；「只动得了的方向动、动不了的方向不动」正是遥操作想要的。
        #    σ_warn 仍用于**告警**（见 `_cart_sigma_warn`）。
        # ⚠️ 但 σ < CART_SIGMA_STOP（0.02）时**必须拒绝下发**：那是任务雅可比秩亏的
        #    地步，逆解方向完全由数值噪声决定 —— 2026-09-29 的失控正是
        #    「σ_min=0.0000 之下仍以 scale≥0.25 照发」造成的。拒绝在 `_cart_tick`
        #    的门禁②里做（只拒绝本帧 + 给一条可执行的提示，不等于那个死锁式冻结）。
        # ⚠️ 软限位来源必须与真机限幅器同源，否则「求解器软限位」与「SafetyLimiter 硬限位」
        #    打架（2026-10-13 用户反馈「有保护锁到不了 / 动作和意图不匹配」的根因）：
        #      * 真机（hardware）：用实测全行程 `ARM_MOTOR_LIMITS` 经 sign/m0 换算到 q 空间，
        #        两侧内缩 `CART_SOFT_MARGIN` —— 与 `build_measured_limits` 同一张表、量纲同源；
        #      * 仿真（sim）：虚拟 q 以 0 起算、无零位偏移，沿用默认保守表 `ARM_SOFT_LIMITS`。
        soft = None
        if self.mode == "hardware" and self._cart_mapping_ok():
            mp = self._mapping or {}
            soft = cart_soft_limits_from_motor(mp["sign"], mp["m0"])
        solver = CartesianSolver(sigma_freeze=0.0, soft_limits=soft, use_numpy=self.mode == "sim")
        if not solver.available:
            self._cart_error = "逆解不可用：{}".format(solver.load_error)
            return None
        self._cart_solver = solver
        self._cart_sigma_warn = float(solver.sigma_warn)
        # 限速与工作空间盒直接取桌面遥操作的默认量级（r/z 圆柱盒，米的量级）
        self._cart_cfg = {"lin_vel": float(DEFAULT_MAX_LIN_VEL),
                          "ang_vel": float(DEFAULT_MAX_ANG_VEL),
                          "box": dict(DEFAULT_WORKSPACE)}
        self._cart_error = ""
        return solver

    def _cart_sigma_now(self):
        """
        当前位形的任务空间最小奇异值 σ_min（拿不到就返回 None）。

        σ_min 越小越接近奇异：在那个方向上「推摇杆也不动」。它**不阻断**遥操作
        （见 `_cart_get_solver` 的 sigma_freeze=0），只用来给用户一句可执行的反馈。
        """
        solver = self._cart_solver
        if solver is None or not self._cart_sign:
            return None
        fb = self.arm.get_feedback() if self.arm is not None else {}
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                return None
            q[mid] = self._cart_sign[mid] * (float(m) - self._cart_m0[mid])
        try:
            return float(solver.manipulability(q))
        except Exception:  # noqa: BLE001
            return None

    def _cart_widen_soft_to_pose(self, mp: dict) -> str:
        """
        进笛卡尔前的**单向扩窗**：当前位形超出 `ARM_SOFT_LIMITS`（折叠停靠位形
        是常态）时，把 `solver.soft` 表在该方向**单向**扩到「当前位姿 + 进门容差
        `CART_GATE_MARGIN`」（只放宽、不缩小；**绝不改 `ARM_SOFT_LIMITS` 常量**）。

        为什么多扩一个容差：`_cart_pose_gate` 的最终校验用
        `limit_excess(q, CART_GATE_MARGIN)`（要求离边界还有容差余量），只扩到
        恰好当前位置时余量为 0，仍会被容差判拒 —— 等于白扩。

        只动**求解器**软限位：真机限幅器窗口本来就是按 `ARM_MOTOR_LIMITS` 全
        机械行程建的绝对窗口（必然包含停靠读数），不需要也不应该动 —— 动了反而
        可能把「全行程」窗口缩窄到软限位附近。

        Returns:
            人类的扩窗说明（空串 = 无越界、未扩）
        """
        if self.mode != "sim":
            # A mismatched measured pose is not evidence that actual travel is safe.
            return ""
        solver = self._cart_solver
        if solver is None or self.arm is None or not self._cart_mapping_ok():
            return ""
        fb = self.arm.get_feedback()
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                return ""
            q[mid] = float(mp["sign"][mid]) * (float(m) - float(mp["m0"][mid]))
        excess = solver.limit_excess(q, 0.0)
        if not excess:
            return ""
        notes = []
        for mid in sorted(excess):
            span = solver.soft.get(int(mid))
            if span is None:
                continue
            lo, hi = float(span[0]), float(span[1])
            qv = float(q[mid])
            nlo = min(lo, qv - CART_GATE_MARGIN - CART_WIDEN_EXTRA)
            nhi = max(hi, qv + CART_GATE_MARGIN + CART_WIDEN_EXTRA)
            if nlo == lo and nhi == hi:
                continue
            solver.soft[int(mid)] = (nlo, nhi)
            if qv > hi:
                notes.append("ID{} q={:+.3f} 超上限 {:+.3f}（{:+.3f}→{:+.3f}）".format(
                    mid, qv, qv - hi, hi, nhi))
            else:
                notes.append("ID{} q={:+.3f} 超下限 {:+.3f}（{:+.3f}→{:+.3f}）".format(
                    mid, qv, lo - qv, lo, nlo))
        return "；".join(notes)

    def _cart_pose_gate(self, mp: dict) -> list:
        """
        进笛卡尔的「位形」门禁：当前位姿必须**本来就落在**安全盒内。

        两条依据（都直接对应 2026-09-29 真机事故「逆运动学运动失控磕碎夹爪把手」）：

        ① `q = sign×(m − m0)` 必须落在 `ARM_SOFT_LIMITS` 内。否则逆解是在一个
           真机并不存在的位形上算的：`fk()` 的位姿错 ⇒ 摇杆方向错；
           `step()` 末尾的软限位硬钳制还会强行让关节「往回走」（哪怕摇杆回中），
           且逆解本身按 `ARM_SOFT_LIMITS` 钳制、限幅器却按电机读数窗口钳制，
           两者基准不一致。**映射只做过重力前馈辨识（ID2 rmse≈13°、ID4 位移
           仅 0.13 rad）时，这一条就会把它拦住。**
           ⚠️ 这里是**最终校验**：折叠停靠位形（机械行程比软限位宽）已在进门
           前由 `_cart_widen_soft_to_pose` 单向扩窗放行；扩窗后仍越界只剩
           「映射/标定错」一种可能，必须拒。
        ② 由该位姿正解出的末端**不能深出**工作空间盒。`clamp_workspace` 已是
           「不允许更出界」语义（不会产生与摇杆无关的回收速度），所以这里与
           每帧门禁①同尺：超出 ≤ `CART_WORKSPACE_RECOVER`（贴轴软件零位
           excess≈0.018 的合法位形，r_min=0.03）放行，超得过多（多半是 sign/m0 映射错、
           真机根本不在这个位形上）才拒。
        ③ `σ_max ≥ CART_SIGMA_STOP`（`solver.sigma_best`，最好方向的可操作度）。
           ⚠️ 不能用全向 σ_min：贴轴软件零位 σ_min=0.011 被个别退化方向拖低，
           但升降/外展 σ_cmd≈1.0 完全可用 —— 用 σ_min 会把「从软件零位用 IK
           展开」这条唯一的起步路封死（2026-10-10 死区根因）。进门只要求
           「**存在**能动的方向」；真正整体病态的位形 σ_max 也会低于阈值，
           保护不丢。σ_min 仍用于进门后的告警（提示哪个方向推不动）。

        返回拒绝原因列表（空 = 放行）。
        """
        solver = self._cart_solver
        if solver is None or self.arm is None or not self._cart_cfg:
            return []
        fb = self.arm.get_feedback()
        fresh = getattr(self.arm, "fresh_positions", None)
        if fresh is not None:
            positions = fresh(self.arm.limiter.ids)
            if len(positions) != len(self.arm.limiter.ids):
                return ["关节反馈过期或驱动状态异常，无法接管"]
            for mid, position in positions.items():
                fb[mid] = dict(fb.get(mid) or {}, position_rad=position)
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                return ["ID{} 无反馈，无法校验当前位形".format(mid)]
            q[mid] = float(mp["sign"][mid]) * (float(m) - float(mp["m0"][mid]))
        excess = solver.limit_excess(q, CART_GATE_MARGIN)
        if excess:
            return ["当前位姿在软限位盒外（{}，容差 {:.2f} rad）：逆解方向不可信。"
                    "请先用关节模式把越界关节移回限位内；若移回后仍越界，说明 "
                    "sign/m0 只做了重力前馈辨识、没做运动学零位标定，需先补做标定"
                    .format("、".join("ID{} 越界 {:.3f}".format(k, v)
                                      for k, v in sorted(excess.items())),
                            CART_GATE_MARGIN)]
        try:
            p_cur, _R = solver.fk(q)
            we = solver.workspace_excess(p_cur, self._cart_cfg["box"])
        except Exception as exc:  # noqa: BLE001
            return ["正解失败：{}: {}".format(type(exc).__name__, exc)]
        if we > CART_WORKSPACE_RECOVER:
            return ["当前末端深出工作空间盒（超出 {:.3f} m > {:.2f}，r={:.3f} z={:+.3f}）："
                    "逆解方向不可信，多半是 sign/m0 映射/零位标定错。"
                    "请先用关节模式把末端移回安全区附近再切笛卡尔".format(
                        we, CART_WORKSPACE_RECOVER,
                        math.hypot(p_cur[0], p_cur[1]), p_cur[2])]
        # ③ σ_max：进门只要求「存在至少一个能动的方向」（见函数头 ③ 的说明）。
        #    全向 σ_min 在贴轴位形会被退化方向拖到 0.01 量级，不能当进门判据。
        try:
            sigma_best = float(solver.sigma_best(q))
        except Exception as exc:  # noqa: BLE001
            return ["σ_max 计算失败：{}: {}".format(type(exc).__name__, exc)]
        if sigma_best < CART_SIGMA_STOP:
            return ["当前位形整体接近奇异（σ_max={:.4f} < {:.2f}）：所有方向的可操作度"
                    "都低于阈值，逆解方向由数值噪声决定。多半是映射/标定错或位形完全"
                    "退化，请先用**关节模式**把机械臂展开再切回笛卡尔".format(
                        sigma_best, CART_SIGMA_STOP)]
        return []

    async def _ik_entry_gates(self, mode_name: str) -> list:
        """
        进逆解类模式（笛卡尔 / RCM 定点旋转）**共用**的门禁链。

        Returns:
            拒绝原因列表（空 = 放行）。

        门禁（次序即 `set_cart_mode` 原实现，逐条给出原因）：
        * 先「接管位置控制」：柔顺模式下 kp=0，任何位置指令都不产生力矩 ——
          凡是「下发位置指令」的新入口都必须先无扰动退出柔顺（jog/home/回放/
          笛卡尔同一条规则，这是该根因的第三次复发后定下的通用条款）。
        * 使能 / 非柔顺 / sign-m0 映射 / 逆解器可用。
        * 从当前实测位姿原位接管，不为切模式自动回软件零位。
        * 单向扩窗（折叠停靠位形是常态，见 `_cart_widen_soft_to_pose`）。
        * 位形门禁 `_cart_pose_gate`：软限位盒 + 工作空间盒 + σ_max。
          RCM 的固定点 = 当前 tcp，其「在盒内」由这里的②（工作空间超出量
          ≤ `CART_WORKSPACE_RECOVER`）一并保证 —— RCM 求解本身不做盒钳制。
        """
        if self.enabled and self._compliant:
            await self.log("info", "进入{}：自动退出柔顺模式并接管位置控制".format(mode_name))
            await self.set_compliant(False)
        mp = self._mapping or {}
        reasons = []
        if not self.enabled:
            reasons.append("未使能")
        elif self._compliant:
            # 只有上面的自动退出**也失败**了（关节无反馈）才会走到这里
            reasons.append("柔顺模式退出失败（关节无反馈，请检查连接）")
        if not self._cart_mapping_ok():
            reasons.append("缺少可用的 sign/m0 映射（请在「重力映射 JSON」填已辨识的 "
                           "sign_mapping.json 后重新连接）")
        if not reasons and self._cart_get_solver() is None:
            reasons.append(self._cart_error or "逆解不可用")
        if not reasons:
            widened = self._cart_widen_soft_to_pose(mp)
            if widened:
                await self.log(
                    "warn", "起始位形超出软限位表 ARM_SOFT_LIMITS（多为折叠停靠位形），"
                    "已把逆解软限位**单向**扩到当前位姿：{}。只放宽不缩小：该方向不能"
                    "再往外走；若怀疑映射/零位标定错，请立即急停".format(widened))
        if not reasons:
            reasons.extend(self._cart_pose_gate(mp))
        return reasons

    async def set_cart_mode(self, on: bool):
        """切换「关节（正运动学）」/「笛卡尔（逆运动学）」；任何门禁不满足都拒绝且保持关节模式"""
        on = bool(on)
        if self.arm is None:
            await self.log("warn", "未连接，无法切换到笛卡尔模式")
            self._cart_mode = False
            await self.broadcast(self.snapshot())
            return
        if on == self._cart_mode:
            return
        if not on:
            # 切回关节模式：目标**和限幅器增量基准**都对齐实测位置（无扰动切换）
            if not self._align_targets(self.arm.get_feedback(),
                                       list(self.arm.limiter.ids), strict=True):
                await self.log("error", "ID 无反馈，暂不切回关节模式（避免切换瞬间猛冲）")
                return
            self._cart_mode = False
            self._cart_block_at = None
            self._cart_block_kind = ""
            await self.log("info", "已切回关节（正运动学）模式：摇杆控制各关节")
            # 退出笛卡尔是「可能已有异常运动」的最近时间点：把黑匣子落盘备查
            await self._cart_bb_dump("exit_cart")
            await self.broadcast(self.snapshot())
            return

        # 运动权限：进笛卡尔会接管位置控制。`_ik_entry_gates` 只处理了柔顺，
        # 漏了示教录制 / 回放 / 抓取 —— 这里统一在进门最前面挡掉。
        _reason = await self._take_motion("cart", "进入笛卡尔模式")
        if _reason:
            return

        # Keep the pending flag while checking the measured pose and taking control.
        self._cart_entering = True
        await self.broadcast(self.snapshot())
        try:
            # ---- 门禁链与 RCM 共用（见 `_ik_entry_gates`）----
            reasons = await self._ik_entry_gates("笛卡尔模式")
            if reasons:
                await self.log("warn", "拒绝进入笛卡尔模式：{}（保持关节模式）".format(
                    "；".join(reasons)))
                self._cart_mode = False
                return

            # 切换前对齐：目标与增量基准都设成实测位置，保证切换瞬间误差为 0
            fb = self.arm.get_feedback() if self.enabled else {}
            if not self.enabled or self._motion_owner() not in ("idle", "rcm") or not self._align_targets(
                    fb, self.arm.limiter.ids, strict=True):
                await self.log("error", "ID 无反馈，拒绝进入笛卡尔模式（避免切换瞬间猛冲）")
                self._cart_mode = False
                return
            mp = self._mapping or {}
            self._cart_sign = {m: float(mp["sign"][m]) for m in ARM_IDS}
            self._cart_m0 = {m: float(mp["m0"][m]) for m in ARM_IDS}
            self._cart_mode = True
            # ---- 与 RCM 互斥：进笛卡尔自动退出定点旋转 ----
            # RCM 没有进门流程（无 entering 标志），直接清会话状态即可；
            # 快照由本函数 finally 的广播下发，前端看到 cart_mode=True 且 rcm_mode=False。
            if self._rcm_mode:
                self._rcm_mode = False
                self._rcm_pivot = None
                await self.log("info", "已退出定点旋转（RCM）模式：笛卡尔与 RCM 互斥")
            await self.log("info", "已进入笛卡尔（逆运动学）模式：摇杆控制末端位姿"
                                   "（线速度上限 {:.2f} m/s，角速度上限 {:.2f} rad/s）".format(
                                       self._cart_cfg["lin_vel"], self._cart_cfg["ang_vel"]))
            # 进门先量一次「离奇异有多远」，并把话说到可执行的程度 —— 否则用户只看到
            # 「推摇杆不动」，无从判断是坏了还是位形不行。
            sigma = self._cart_sigma_now()
            # 只有「进门就已经接近奇异」才算已告警过；进门时位形好 → 存 None，
            # 让 `cart_jog` 里第一次跌破阈值时能正常报出来（见那里的说明）。
            self._cart_warn_sigma = (sigma if (sigma is not None
                                              and sigma < self._cart_sigma_warn) else None)
            if sigma is not None:
                if sigma < self._cart_sigma_warn:
                    await self.log(
                        "warn", "⚠️ 当前位形接近奇异（σ_min={:.4f} < {:.2f}）：末端在**某个方向**上"
                                "推不动（不是坏了）。最典型的是末端停在底座回转轴线附近"
                                "（r≈0）。请先用关节模式把机械臂**展开**——让末端离底座轴线远一些、"
                                "臂别折在根部——再切回笛卡尔模式。".format(
                                    sigma, self._cart_sigma_warn))
                else:
                    await self.log("info", "当前位形可操作性好（σ_min={:.3f} ≥ {:.2f}）".format(
                        sigma, self._cart_sigma_warn))
        finally:
            # 无论进门成功、被拒还是中途异常：清除「进入中」并广播最终态
            # （成功 → cart_mode=True；被拒/异常 → cart_mode=False）。广播是安全的：
            # `encode` 失败返回 None、`broadcast` 内部逐客户端容错。
            self._cart_entering = False
            await self.broadcast(self.snapshot())

    async def set_rcm_mode(self, on: bool):
        """
        切换「定点旋转（RCM，Remote Center of Motion）」模式：末端姿态绕**进入时刻
        的夹爪尖端**（`tool_tcp`）旋转，该固定点在空间中不动。

        * 与笛卡尔互斥：进门先**正式**退出笛卡尔（无扰动对齐 + 黑匣子落盘），
          出门恢复关节模式。进笛卡尔也会自动退出 RCM（见 `set_cart_mode`）。
        * 门禁**复用进笛卡尔的那一套**（`_ik_entry_gates`：使能/非柔顺/映射/
          逆解器/扩窗/位形门禁）——固定点 = 当前 tcp，「在盒内」由位形
          门禁的工作空间闸一并保证（RCM 求解本身不做工作空间盒钳制：tcp 可以
          出盒，进入时刻的固定点才是约束）。
        * 进门成功记录 `self._rcm_pivot`（当前 FK 的 tool_tcp 位置）；之后每帧
          `rcm_jog` 把它传给 `CartesianSolver.step_rcm`。
        * 模式状态**完全以快照 `rcm_mode` 为准**：本方法只改状态机与日志，前端
          （App/网页）的开关回显跟快照走。
        """
        on = bool(on)
        if self.arm is None:
            await self.log("warn", "未连接，无法切换到定点旋转（RCM）模式")
            self._rcm_mode = False
            self._rcm_pivot = None
            await self.broadcast(self.snapshot())
            return
        if on == self._rcm_mode:
            return
        if not on:
            # 切回关节模式：目标与限幅器增量基准都对齐实测位置（无扰动切换）
            if not self._align_targets(self.arm.get_feedback(),
                                       list(self.arm.limiter.ids), strict=True):
                await self.log("error", "ID 无反馈，暂不退出定点旋转（避免切换瞬间猛冲）")
                return
            self._rcm_mode = False
            self._rcm_pivot = None
            self._cart_block_at = None
            self._cart_block_kind = ""
            await self.log("info", "已退出定点旋转（RCM）模式：恢复关节控制")
            # 退出 RCM 与退出笛卡尔同为「可能已有异常运动」的时间点：黑匣子落盘
            await self._cart_bb_dump("exit_rcm")
            await self.broadcast(self.snapshot())
            return

        # 运动权限：同笛卡尔（示教录制 / 回放 / 抓取期间拒绝进门）
        _reason = await self._take_motion("rcm", "进入定点旋转（RCM）模式")
        if _reason:
            return

        # ---- RCM 与笛卡尔互斥：先正式退出笛卡尔（含对齐与黑匣子落盘）----
        if self._cart_mode:
            await self.set_cart_mode(False)
            if self._cart_mode:
                await self.log("error", "退出笛卡尔模式失败，拒绝进入定点旋转（RCM）")
                return

        reasons = await self._ik_entry_gates("定点旋转（RCM）模式")
        if reasons:
            await self.log("warn", "拒绝进入定点旋转（RCM）模式：{}（保持关节模式）".format(
                "；".join(reasons)))
            self._rcm_mode = False
            self._rcm_pivot = None
            await self.broadcast(self.snapshot())
            return

        # 切换前对齐：目标与增量基准都设成实测位置，保证切换瞬间误差为 0
        if not self._align_targets(self.arm.get_feedback(),
                                   list(self.arm.limiter.ids), strict=True):
            await self.log("error", "ID 无反馈，拒绝进入定点旋转模式（避免切换瞬间猛冲）")
            self._rcm_mode = False
            await self.broadcast(self.snapshot())
            return
        mp = self._mapping or {}
        self._cart_sign = {m: float(mp["sign"][m]) for m in ARM_IDS}
        self._cart_m0 = {m: float(mp["m0"][m]) for m in ARM_IDS}
        # The simulated tip is the midpoint of the two distal jaw faces.
        # The hardware entry retains its existing calibrated control frame.
        solver = self._cart_solver
        if self.mode == "sim":
            solver = self._urdf_solver()
            if solver is None:
                await self.log("warn", "夹爪尖端运动学不可用，拒绝进入定点旋转")
                await self.broadcast(self.snapshot())
                return
        fb = self.arm.get_feedback()
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                await self.log("error", "ID{} 无反馈，拒绝进入定点旋转模式".format(mid))
                self._rcm_mode = False
                self._rcm_pivot = None
                await self.broadcast(self.snapshot())
                return
            q[mid] = self._cart_sign[mid] * (float(m) - self._cart_m0[mid])
        try:
            p_piv, _R = solver.fk(q)
            if solver.workspace_excess(p_piv, self._cart_cfg["box"]) > CART_WORKSPACE_RECOVER:
                raise ValueError("固定点超出工作空间")
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "定点旋转：正解固定点失败：{}: {}".format(
                type(exc).__name__, exc))
            self._rcm_mode = False
            self._rcm_pivot = None
            await self.broadcast(self.snapshot())
            return
        self._rcm_pivot = [float(p_piv[0]), float(p_piv[1]), float(p_piv[2])]
        self._rcm_solver = solver
        if self.mode == "sim":
            self._sync_rcm_sim_limits()
        self._rcm_mode = True
        await self.log("info", "已进入定点旋转（RCM）模式：固定点 p=({:+.3f}, {:+.3f}, {:+.3f})"
                               "（{}），摇杆/轮盘控制姿态绕它旋转（角速度上限 {:.2f} rad/s）".format(
                                    self._rcm_pivot[0], self._rcm_pivot[1],
                                    self._rcm_pivot[2], "模型两爪尖中心" if self.mode == "sim" else "工具参考点",
                                    RCM_ANG_VEL))
        await self.broadcast(self.snapshot())

    def _sync_rcm_sim_limits(self):
        for mid in ARM_IDS:
            lim = self.arm.limiter.limit_of(mid)
            self._rcm_solver.soft[mid] = tuple(sorted(
                self._cart_sign[mid] * (value - self._cart_m0[mid])
                for value in (lim.pos_min, lim.pos_max)))

    def _rcm_tick(self, droll, dpitch, dt, factor: float = 1.0) -> dict:
        """
        RCM 定点旋转单帧：读反馈 → `step_rcm` 逆解 → 经 `arm.set_target` 下发
        （目标累积，与 `_cart_tick` 同款「target += sign×Δq」——同理**绝不能**
        锚回实测，否则位置环只有 |Δq| 的误差、扶不住重力）。

        与 `_cart_tick` 同规格的部分：反馈缺失整帧跳过、dt/factor 校验、指令
        方向 σ_cmd < `CART_SIGMA_STOP` 拒绝下发（blocked="singular"，日志节流
        复用 `_cart_block_kind/_cart_block_at`）、目标超前 `CART_TARGET_LAG_MAX`
        时对齐实测释放误差。

        与 `_cart_tick` 的区别：
        * **不做工作空间盒钳制**：tcp 可以出盒，进入时刻的固定点才是约束；
        * 客户端已应用速度档，服务端再按该档限制合成角增量，不重复乘速度档；
        * 回中零帧（droll=dpitch=0）直接短路返回 ok：目标本来就不动，不求逆解
          —— 网页端 rcm 模式 30Hz 连发含零帧，逐帧求解是白算 SVD 还可能误触
          σ 告警。
        """
        out = {"ok": False, "frozen": False, "reason": ""}
        if not self._rcm_mode or self.arm is None or not self.enabled or self._compliant:
            out["reason"] = "当前不可用"
            return out
        solver = self._rcm_solver
        if solver is None or not self._rcm_pivot:
            out["reason"] = "逆解不可用（未记录固定点）"
            return out
        try:
            dt = float(dt)
            factor = float(factor)
            droll = float(droll)
            dpitch = float(dpitch)
        except (TypeError, ValueError):
            out["reason"] = "参数非法"
            return out
        if not (math.isfinite(dt) and 0.0 < dt <= 0.2
                and math.isfinite(droll) and math.isfinite(dpitch)):
            out["reason"] = "参数非法（dt/droll/dpitch 非有限或超界）"
            return out
        if not math.isfinite(factor):
            out["reason"] = "速度档必须是有限数"
            return out
        if self.mode == "sim":
            self._sync_rcm_sim_limits()
        step_max = RCM_ANG_VEL * dt * min(max(factor, 0.0), 1.0)
        # Normalize before computing the norm so huge finite inputs keep direction.
        peak = max(abs(droll), abs(dpitch))
        if peak:
            x, y = droll / peak, dpitch / peak
            magnitude = min(peak, step_max / math.hypot(x, y))
            droll, dpitch = x * magnitude, y * magnitude
        if abs(droll) < 1e-12 and abs(dpitch) < 1e-12:
            out["ok"] = True          # 回中零帧：目标不动，无需求解
            return out

        fb = self.arm.get_feedback()
        fresh = getattr(self.arm, "fresh_positions", None)
        if fresh is not None:
            positions = fresh(ARM_IDS)
            if len(positions) != len(ARM_IDS):
                out["reason"] = "关节反馈过期或驱动状态异常，本帧逆解跳过"
                return out
            fb = {mid: dict(fb.get(mid) or {}, position_rad=pos) for mid, pos in positions.items()}
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                out["reason"] = "关节反馈缺失，本帧逆解跳过"
                return out
            q[mid] = self._cart_sign[mid] * (float(m) - self._cart_m0[mid])
        out["q"] = {int(k): round(float(v), 5) for k, v in q.items()}
        lock_tcp = self.mode == "sim"
        tracking_error = None
        # Solve at the same commanded configuration the increment is applied
        # to. The measured feedback below still gates excess tracking lag.
        if lock_tcp:
            motor = {mid: self.arm.get_target(mid) for mid in ARM_IDS}
            if not all(value is not None and math.isfinite(value) for value in motor.values()):
                out["reason"] = "关节目标缺失，本帧逆解跳过"
                return out
            if max(abs(motor[mid] - float(fb[mid]["position_rad"])) for mid in ARM_IDS) > CART_TARGET_LAG_MAX:
                self._align_targets(fb, list(self.arm.limiter.ids), strict=False)
                out["reason"] = "定点旋转跟踪滞后，本帧已停止并对齐实测"
                return out
            q_ref = {mid: self._cart_sign[mid] * (motor[mid] - self._cart_m0[mid]) for mid in ARM_IDS}
        try:
            if lock_tcp:
                tip, _ = solver.fk(q)
                tracking_error = np.asarray(self._rcm_pivot) - tip
                q = q_ref
            dq, info = solver.step_rcm(q, droll, dpitch, dt, self._rcm_pivot, lock_tcp=lock_tcp,
                                       tcp_tracking_error=tracking_error)
        except Exception as exc:  # noqa: BLE001
            out["reason"] = "RCM 逆解失败：{}: {}".format(type(exc).__name__, exc)
            return out
        out.update({"ok": bool(info.get("ok")),
                    "frozen": bool(info.get("frozen")),
                    "reason": str(info.get("reason", "")),
                    "sigma_min": info.get("sigma_min"),
                    "sigma_cmd": info.get("sigma_cmd"),
                    "lam": info.get("lam"),
                    "scale": info.get("scale")})
        if info.get("frozen") or not dq:
            return out
        out["dq"] = {int(k): round(float(v), 6) for k, v in dq.items()}
        # ---- σ 门禁：与 `_cart_tick` 门禁②同规格（σ_cmd 低于下限拒绝下发）----
        sigma = info.get("sigma_cmd")
        if sigma is None:
            sigma = info.get("sigma_min")
        if sigma is not None and float(sigma) < CART_SIGMA_STOP:
            out["ok"] = False
            out["blocked"] = "singular"
            out["reason"] = ("指令方向接近奇异（σ_cmd={:.4f} < {:.2f}）：该方向已暂停"
                             "下发。请换个方向试试，或先切回关节模式").format(
                                 float(sigma), CART_SIGMA_STOP)
            return out
        if lock_tcp:
            # If one joint needs to slow down, slow the whole correction down.
            # Independent saturation would break the fixed-tip geometry.
            scale = 1.
            for mid in ARM_IDS:
                delta = self._cart_sign[mid] * dq.get(mid, 0.)
                if abs(delta) < 1e-12:
                    continue
                limit = self.arm.limiter.limit_of(mid)
                headroom = (limit.pos_max - motor[mid]) if delta > 0 else (motor[mid] - limit.pos_min)
                allowed = min(.50 * limit.max_vel * dt, headroom)
                scale = min(scale, max(0., allowed) / abs(delta))
            if scale < 1e-3:
                out.update(ok=False, reason="定点旋转已到达关节窗口边界，请试另一方向")
                return out
            dq = {mid: delta * scale for mid, delta in dq.items()}
        # 目标超前释放：与 cart 同款（顶住东西时先对齐实测再继续）
        lag = 0.0
        for mid in ARM_IDS:
            tgt = self.arm.get_target(mid)
            cur = (fb.get(mid) or {}).get("position_rad")
            if tgt is not None and cur is not None:
                lag = max(lag, abs(float(tgt) - float(cur)))
        if lag > CART_TARGET_LAG_MAX:
            self._align_targets(fb, list(self.arm.limiter.ids), strict=False)
            out["released_lag"] = round(float(lag), 4)
        for mid, delta in dq.items():
            mid = int(mid)
            if mid not in ARM_IDS or abs(float(delta)) < 1e-12:
                continue
            # 与 `jog()` / `_cart_tick` 一致：目标 = 上一个目标 + sign×Δq（累积式）
            self._increment_target(mid, self._cart_sign[mid] * float(delta))
        out["sent"] = True
        return out

    async def rcm_jog(self, droll, dpitch, dt, factor: float = 1.0):
        """定点旋转模式的一帧姿态输入（前端 30Hz 下发 droll/dpitch + dt + factor）"""
        if not self._rcm_mode:
            return
        try:
            info = self._rcm_tick(droll, dpitch, dt, factor)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "定点旋转单帧异常：{}: {}".format(
                type(exc).__name__, exc))
            return
        # 黑匣子复用（kind 区分 cart/rcm 帧）
        self._cart_bb_append({"droll": droll, "dpitch": dpitch}, dt, factor, info,
                             kind="rcm")
        if info.get("released_lag"):
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "定点旋转：关节目标比实测超前 {:.2f} rad（末端多半"
                                       "顶住了东西），已对齐实测释放位置环误差".format(
                                           float(info["released_lag"])))
        # σ 门禁拒绝：与 cart 同款「首次 + 恶化才报」的节流（复用同一对节流变量）
        blocked = str(info.get("blocked") or "")
        if blocked:
            s = (info.get("sigma_cmd") if info.get("sigma_cmd") is not None
                 else info.get("sigma_min"))
            key = None if s is None else float(s)
            worsen = (self._cart_block_kind != blocked
                      or self._cart_block_at is None
                      or (key is not None and key < self._cart_block_at * CART_WORSEN_RATIO))
            if not worsen:
                return
            self._cart_block_kind = blocked
            self._cart_block_at = key if key is not None else self._cart_block_at
            await self.log("warn", "定点旋转：" + str(info.get("reason")))
            return
        self._cart_block_kind = ""
        self._cart_block_at = None
        reason = str(info.get("reason") or "")
        if reason and not info.get("ok"):
            # 无反馈 / 求解失败等：节流告警（2s 一条，绝不每帧刷屏）
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "定点旋转：" + reason)

    def _cart_tick(self, axes: dict, dt: float, factor: float = 1.0) -> dict:
        """
        笛卡尔单帧：读反馈 → 算位姿增量 → DLS 逆解 → 经 `arm.set_target` 下发。

        返回 info（同 `CartesianSolver.step`，含 `ok/frozen/reason/sigma_min`）。
        任一前置条件不满足都返回 reason 且**不下发任何指令**（不抛异常）。
        """
        out = {"ok": False, "frozen": False, "reason": ""}
        if not self._cart_mode or self.arm is None or not self.enabled or self._compliant:
            out["reason"] = "当前不可用"
            return out
        solver = self._cart_solver
        if solver is None or not self._cart_cfg:
            out["reason"] = "逆解不可用"
            return out
        try:
            dt = float(dt)
            factor = float(factor)
        except (TypeError, ValueError):
            out["reason"] = "参数非法"
            return out
        if not math.isfinite(dt) or dt <= 0.0 or dt > 0.2:
            out["reason"] = "dt 非法（{!r}）".format(dt)
            return out
        factor = min(max(factor if math.isfinite(factor) else 1.0, 0.0), 1.0)

        def _axis(key):
            try:
                v = float((axes or {}).get(key, 0.0))
            except (TypeError, ValueError):
                return 0.0
            return v if math.isfinite(v) else 0.0

        lx, ly, rx, ry, hx = (_axis("lx"), _axis("ly"), _axis("rx"),
                              _axis("ry"), _axis("hx"))

        # 反馈 → URDF 关节角；任一关节缺反馈就整帧跳过（宁可不动）
        fb = self.arm.get_feedback()
        q = {}
        for mid in ARM_IDS:
            m = (fb.get(mid) or {}).get("position_rad")
            if m is None or not math.isfinite(float(m)):
                out["reason"] = "关节反馈缺失，本帧逆解跳过"
                return out
            q[mid] = self._cart_sign[mid] * (float(m) - self._cart_m0[mid])
        out["q"] = {int(k): round(float(v), 5) for k, v in q.items()}

        cfg = self._cart_cfg
        try:
            p_cur, _R = solver.fk(q)
        except Exception as exc:  # noqa: BLE001
            out["reason"] = "正解失败：{}: {}".format(type(exc).__name__, exc)
            return out
        # 黑匣子要的是「逆解**看到**的位姿」，所以记在 fk 之后、任何门禁之前
        out["p"] = [round(float(v), 5) for v in p_cur]
        # ---- 门禁①：工作空间「大错检测器」（超大越界才拒绝）----
        # `clamp_workspace` 已改为「不允许更出界」语义（p_cur 逐轴钳目标）：
        # 盒外时目标最多停在当前位形 —— 不再产生「与摇杆无关的巨大回收速度」。
        # 所以这条门禁只拦**大错**：excess 大到不像「刚蹭出边界」（多半是 sign/m0
        # 映射错、真机根本不在这个位形上）时逆解方向不可信，必须拒绝。
        #
        # ⚠️ 历史教训（2026-09-30）：曾因 p_cur 轻微越界（r=0.048 < 当时的
        #    r_min=0.05；2026-10-11 已收窄到 0.03）把之后全部 379 帧逐帧拒掉
        #    —— 「拒绝恰恰剥夺了离开坏区的唯一手段」，
        #    与 σ 冻结是同一类死锁。少量越界（< `CART_WORKSPACE_RECOVER`）放行：
        #    想回盒内就往里推、想出去也被 `clamp_workspace` 挡住，不会失控。
        excess = solver.workspace_excess(p_cur, cfg["box"])
        if excess > CART_WORKSPACE_RECOVER:
            out["reason"] = ("末端不在工作空间盒内（超出 {:.3f} m，实测 r={:.3f} z={:+.3f}）："
                             "已拒绝下发。多半是 sign/m0 只做了重力前馈辨识、"
                             "没做运动学零位标定 —— 请先用关节模式操作，并补做零位标定"
                             ).format(excess, math.hypot(p_cur[0], p_cur[1]), p_cur[2])
            out["blocked"] = "workspace"
            out["excess"] = round(float(excess), 5)   # 供 cart_jog 判断「是否继续恶化」
            return out
        # 水平面用「混合径向」（2026-10-11）：贴轴（r≤0.04）用 ID1 朝向（f0=(0,−1)，
        # 按用户实测「推上还是反的」翻转），展开（r≥0.08）用末端径向（永远=远离
        # 基座，意图正确），之间线性混合。旧版纯末端径向在贴轴时由毫米级噪声决定
        # 方向（随机反），纯 facing 在展开时可能与用户站位相反——混合各取所长。
        u_rx, u_ry = solver.radial_frame(q, p_cur)[0]
        u_tx, u_ty = -u_ry, u_rx
        vx = (-ly) * u_rx + lx * u_tx
        vy = (-ly) * u_ry + lx * u_ty
        scale = cfg["lin_vel"] * factor * dt
        dp = (vx * scale, vy * scale, -ry * scale)
        # 2026-10-10：逆运动学动作集统一为「平面前后左右 + 升降 + 夹爪」（手机端 /
        # PS4 端同一套），roll/pitch **不再由任何摇杆/方向键驱动** —— 协议里的
        # rx/hx 照读（黑匣子要记原始输入），但姿态增量恒按 0 下发。
        # 边界提示阈值 0.003 m：r_min=0 后零位（r≈0.012）已在盒内，excess 只在
        # 真正顶到 r_max/z 边界时才非零——亚毫米级噪声不再触发「边界外侧」告警。
        if excess > 0.003:
            out["workspace_edge"] = round(float(excess), 5)
        try:
            dq, info = solver.step(q, dp, 0.0, 0.0, dt, cfg["box"],
                                   max_lin_step=scale)
        except Exception as exc:  # noqa: BLE001
            out["reason"] = "逆解失败：{}: {}".format(type(exc).__name__, exc)
            return out
        out.update({"ok": bool(info.get("ok")),
                    "frozen": bool(info.get("frozen")),
                    "reason": str(info.get("reason", "")),
                    "sigma_min": info.get("sigma_min"),
                    "sigma_cmd": info.get("sigma_cmd")})
        if info.get("frozen") or not dq:
            return out
        out["dq"] = {int(k): round(float(v), 6) for k, v in dq.items()}
        # ---- 门禁②：**指令方向**的 σ 低于下限时**拒绝下发**（而不是冻结整帧）----
        # σ≈0 时任务雅可比在该方向上退化，逆解方向由数值噪声决定 —— 下发等于让
        # 机械臂按不可预测的方向走。这里只拒绝本帧 + 让 `cart_jog` 报一条可执行的
        # 提示，用户随时可以切回关节模式手动脱困（不会造成旧版整帧冻结死锁）。
        # ⚠️ 2026-10-10 改用**定向** σ_cmd = ‖J·û‖（指令方向单位向量经任务雅可比
        #    的输出幅度），不再用全方向 σ_min：贴轴位形下 σ_min 会被「切向奇异」
        #    拖到 0.01 量级，而推「下/上/径向」实际完全可行（σ_cmd≈1.0）—— 用
        #    σ_min 会把好端端的升降/前后误判成奇异，这正是「软件零位后 ID2 无法
        #    向下倒」的门禁成因。
        sigma = info.get("sigma_cmd")
        if sigma is None:
            sigma = info.get("sigma_min")
        if sigma is not None and float(sigma) < CART_SIGMA_STOP:
            out["ok"] = False
            out["blocked"] = "singular"
            out["reason"] = ("指令方向接近奇异（σ_cmd={:.4f} < {:.2f}）：该方向已暂停"
                             "下发。请换个方向试试，或先切回关节模式把机械臂展开"
                             "（让末端离开底座回转轴线、臂别折在根部）").format(
                                 float(sigma), CART_SIGMA_STOP)
            return out
        # ⚠️ 目标必须**累积**（`target += sign×Δq`），绝不能写成「实测 + Δq」——
        #    这是 2026-09-29 23:35「笛卡尔下所有按键都只向下运动」的根因。
        #
        #    写成「实测 + Δq」时，位置环看到的误差**只有 |Δq|**（每帧 ~0.005 rad，
        #    受 `max_joint_step`=0.02 封顶）⇒ 能拿到的力矩 ≤ kp×0.02 = 0.6 N·m。
        #    而本臂不带重力前馈（`set_torque_provider(None)`，非柔顺模式下不挂）
        #    时，静态重力矩是 ID2 最大 7.26 N·m、ID3 3.10 N·m —— 差一个数量级，
        #    位置环**根本扶不住**：臂在重力下自由下坠，方向与按哪个键无关，
        #    表现就是「所有按键都只向下」。
        #
        #    131 帧黑匣子（cart_bb_20260929_233531）实测佐证：|target−实测| 全程
        #    ≤ 0.013 rad（位置环上限 0.32 N·m），而该位形 ID2 的重力矩是 6.7~7.0 N·m；
        #    结果 ID2 掉了 0.237 rad、ID3 掉了 0.195 rad，末端 z 单调降 16 cm，
        #    且与摇杆输入无关（指令侧 ΣΔq 方向经离线复算完全正确、全 131 帧无门禁拒绝）。
        #
        #    累积式与关节模式 `jog()`（`target = 上一个目标 + delta`）同源：它允许
        #    目标与实测拉开 `τ_g/kp` ≈ 0.25 rad 的**静态**偏差，位置环才有力矩把臂
        #    扶住；摇杆回中时 Δq≈0 → 目标不变 → 臂停在那里。用完这段偏差后臂不再下坠。
        lag = 0.0
        for mid in ARM_IDS:
            tgt = self.arm.get_target(mid)
            cur = (fb.get(mid) or {}).get("position_rad")
            if tgt is not None and cur is not None:
                lag = max(lag, abs(float(tgt) - float(cur)))
        if lag > CART_TARGET_LAG_MAX:
            # 目标已经跑在实测前面 CART_TARGET_LAG_MAX 以上 → 末端多半顶住了东西。
            # 先把目标与限幅器基准都对齐实测（释放攒下的位置环误差），本帧再从实测算，
            # 于是这一帧退化成旧的「实测 + Δq」行为，绝不会把误差继续放大。
            self._align_targets(fb, list(self.arm.limiter.ids), strict=False)
            out["released_lag"] = round(float(lag), 4)
        for mid, delta in dq.items():
            mid = int(mid)
            if mid not in ARM_IDS or abs(float(delta)) < 1e-12:
                continue
            # 与关节模式 `jog()` 一致：目标 = 上一个目标 + sign×Δq（仍经限幅器下发）
            self._increment_target(mid, self._cart_sign[mid] * float(delta))
        out["sent"] = True
        return out

    async def cart_jog(self, axes: dict, dt: float, factor: float = 1.0):
        """笛卡尔模式下的一帧摇杆输入（前端 20Hz 下发 axes + dt + 速度档 factor）"""
        if not self._cart_mode:
            return
        try:
            info = self._cart_tick(axes, dt, factor)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "笛卡尔单帧异常：{}: {}".format(type(exc).__name__, exc))
            return
        self._cart_bb_append(axes, dt, factor, info)
        # 目标跑在实测前面太多（见 `CART_TARGET_LAG_MAX`）：已在本帧对齐并要求操作者
        # 检查是不是顶住了 —— 2s 节流，正常操作不会出现这条。
        if info.get("released_lag"):
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "笛卡尔：关节目标比实测超前 {:.2f} rad（末端多半"
                                       "顶住了东西），已对齐实测释放位置环误差".format(
                                           float(info["released_lag"])))
        # ---- 「已拒绝下发」的两类门禁：都只在**首次进入 + 继续恶化**时报一次 ----
        # 不用「2s 节流」：门禁触发时每帧的 reason 完全一样，按时间节流就会在
        # 同一个坏位形上每 2s 刷一条相同的 WARN（2026-09-28 用户反馈过「日志太吵」）。
        blocked = str(info.get("blocked") or "")
        if blocked:
            # 奇异门禁的恶化指标用 σ_cmd（门禁②的判据）；旧帧没有就用 σ_min 兜底
            s = (info.get("sigma_cmd") if info.get("sigma_cmd") is not None
                 else info.get("sigma_min"))
            e = info.get("excess")
            if blocked == "workspace":
                # 工作空间门禁：指标是「超出量」，**越大越糟**
                key = None if e is None else float(e)
                worsen = (self._cart_block_kind != blocked
                          or self._cart_block_at is None
                          or (key is not None and key > self._cart_block_at * CART_WORSEN_RATIO))
            else:
                # 奇异门禁：指标是 σ_cmd，**越小越糟**
                key = None if s is None else float(s)
                worsen = (self._cart_block_kind != blocked
                          or self._cart_block_at is None
                          or (key is not None and key < self._cart_block_at * CART_WORSEN_RATIO))
            if not worsen:
                return
            self._cart_block_kind = blocked
            self._cart_block_at = key if key is not None else self._cart_block_at
            await self.log("warn", "笛卡尔：" + str(info.get("reason")))
            return
        # 末端贴到（或刚蹭出）工作空间盒边界：本帧**没有拒绝**，只是目标被
        # 「不允许更出界」钳制（见 `_cart_tick` 门禁①）。这条日志是唯一的反馈
        # 渠道——否则操作者只会觉得「推某一边特别肉」，不知道为什么。
        # 阈值 0.003 + 2s 节流：r_min=0 后贴轴位形已在盒内，只有真正顶到
        # r_max/z 边界才触发。
        if info.get("workspace_edge"):
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "笛卡尔：末端已顶到工作空间边界（超出 {:.3f} m，"
                                       "该方向已停）——回退方向可继续移动".format(
                                           float(info["workspace_edge"])))
        self._cart_block_kind = ""
        self._cart_block_at = None
        reason = str(info.get("reason") or "")
        if reason and not info.get("ok"):
            # 无反馈 / 求解失败等：节流告警（2s 一条，绝不每帧刷屏）
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "笛卡尔：" + reason)
            return
        # 帧是发下去了，但位形可能已经很差 —— σ_min 跌破阈值时给一条**可执行**的提示。
        # ⚠️ 只提示、不阻断：σ 门禁本身已按**指令方向** σ_cmd 拦截危险指令，
        #    σ_min 低只说明「个别方向推不动」——在这台臂的贴轴/收拢位形是**常态**
        #    （2026-10-11 用户反馈：正常操作被刷屏「不符合实际情况」）。
        #    因此 2026-10-11 降级为 **INFO + 10s 节流**：不再是 WARN 级告警。
        sigma = info.get("sigma_min")
        if sigma is None or float(sigma) >= self._cart_sigma_warn:
            self._cart_warn_sigma = None
        else:
            s = float(sigma)
            last = self._cart_warn_sigma
            now = time.time()
            if now - self._cart_sigma_info_t >= 10.0 and (
                    last is None or s < last * CART_WORSEN_RATIO):
                self._cart_sigma_info_t = now
                self._cart_warn_sigma = s
                await self.log("info", "笛卡尔：当前位形部分方向可操作度低（σ_min={:.4f}）"
                                       "——个别方向推不动属正常，换个方向或先把臂展开".format(s))

    # ------------------------------------------------------------ 笛卡尔黑匣子
    def _cart_bb_append(self, axes, dt, factor, info, kind: str = "cart"):
        """
        记一帧黑匣子（只在内存里，环形缓冲，开销固定）。

        笛卡尔（`kind="cart"`）与 RCM 定点旋转（`kind="rcm"`，2026-10-11）**共用
        同一个缓冲**，`kind` 字段区分帧类型 —— 两类模式的异常运动要在同一份
        复盘文件里按时间序对上。

        记的是**逆解自己看到的量**（`q` / `p` / `σ_min` / `Δq`）与摇杆原始输入。
        复盘时才能区分「是位形算错了」还是「摇杆输入被忽略了」——
        2026-09-29 那次事故正是因为一个都没记，事后无法判断。
        """
        try:
            targets = ({mid: self.arm.get_target(mid) for mid in ARM_IDS}
                       if self.arm is not None else {})
        except Exception:  # noqa: BLE001
            targets = {}
        self._cart_bb.append({
            "t": round(time.time(), 3),
            "kind": kind,
            "axes": {k: round(float(v), 4) for k, v in (axes or {}).items()},
            "dt": round(float(dt), 4),
            "factor": round(float(factor), 4),
            "q": info.get("q"),
            "p": info.get("p"),
            "sigma_min": info.get("sigma_min"),
            "sigma_cmd": info.get("sigma_cmd"),
            "dq": info.get("dq"),
            "ok": bool(info.get("ok")),
            "blocked": str(info.get("blocked") or ""),
            "reason": str(info.get("reason") or ""),
            "target": {int(k): (None if v is None else round(float(v), 5))
                       for k, v in targets.items()},
        })

    async def _cart_bb_dump(self, tag: str):
        """
        把黑匣子落盘并清空缓冲。

        只在急停 / 退出笛卡尔模式 / 断开这三个点调用 —— 它们都紧跟在「可能出事」
        的操作之后，且都不在控制环路径上，写盘不影响实时性。
        """
        if not self._cart_bb:
            return
        frames = list(self._cart_bb)
        self._cart_bb.clear()
        try:
            CART_BB_DIR.mkdir(parents=True, exist_ok=True)
            path = CART_BB_DIR / "cart_bb_{}_{}.json".format(
                time.strftime("%Y%m%d_%H%M%S"), tag)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"tag": tag, "frames": frames}, f,
                          ensure_ascii=False, indent=1)
        except OSError as exc:
            await self.log("error", "笛卡尔黑匣子落盘失败：{}".format(exc))
            return
        await self.log("info", "笛卡尔黑匣子已落盘（{} 帧）：{}".format(
            len(frames), path))

    # ------------------------------------------------------------ 回放黑匣子
    def _replay_bb_append(self, t, ids, q):
        """
        记一帧回放黑匣子（内存环形缓冲，开销固定）。

        记的是**回放实际下发的轨迹目标 `q`** 与同一时刻的「实测 `meas` / 限幅器
        基准 `last` / 目标表 `tgt`」—— 复盘时才能判断是哪一帧开始目标 `q` 与
        限幅基准 `last` 脱节（那正是 kp 力矩被打满、机械臂猛拽的充要条件）。
        """
        try:
            fb = self.arm.get_feedback() if self.arm is not None else {}
            last = {mid: self.arm.limiter.last_command(mid) for mid in ids}
            tgt = {mid: self.arm.get_target(mid) for mid in ids}
        except Exception:  # noqa: BLE001
            fb, last, tgt = {}, {}, {}
        self._replay_bb.append({
            "t": round(time.time(), 3),
            "traj_t": round(float(t), 4),
            "q": {mid: float(v) for mid, v in zip(ids, q)},
            "meas": {mid: (fb.get(mid) or {}).get("position_rad") for mid in ids},
            "last": last,
            "tgt": tgt,
        })

    def _replay_bb_dump(self, tag: str):
        """
        把回放黑匣子落盘并清空缓冲。

        **同步**方法：由回放线程在结束时直接调用（不在控制环路径上，写盘不影响
        实时性）。目录与笛卡尔黑匣子相同（`logs/`），文件名前缀区分。
        """
        if not self._replay_bb:
            return
        frames = list(self._replay_bb)
        self._replay_bb.clear()
        try:
            CART_BB_DIR.mkdir(parents=True, exist_ok=True)
            path = CART_BB_DIR / "replay_bb_{}_{}.json".format(
                time.strftime("%Y%m%d_%H%M%S"), tag)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"tag": tag, "frames": frames}, f,
                          ensure_ascii=False, indent=1)
        except OSError as exc:
            print("[回放] 黑匣子落盘失败：{}".format(exc))
            return
        print("[回放] 黑匣子已落盘（{} 帧）：{}".format(len(frames), path))

    def _teach_bb_append(self, teacher):
        """
        示教逐帧黑匣子（由 `DragTeacher` 的采样线程每帧回调）。

        记 `meas` / 限幅器基准 `last` / 目标表 `tgt` / 位置环增益 `kp`。
        「示教与别的模块抢同一批关节」时的指纹是：`tgt` 与 `meas` 先分家，
        而 `kp` 在 0 与非 0 之间来回跳（示教线程写 0、别人写回）——
        这三条一起看才能判定到底是谁在驱动机器。
        同时记 `owner`（当时的运动权限持有者），直接回答「有没有第二个模块插进来」。
        """
        try:
            arm = self.arm
            if arm is None:
                return
            ids = list(teacher.record_ids)
            fb = arm.get_feedback()
            gn = arm.get_gains()
            self._teach_bb.append({
                "t": round(time.time(), 3),
                "state": str(teacher.state).strip().lower(),
                "owner": self._motion_owner(),
                "meas": {mid: (fb.get(mid) or {}).get("position_rad") for mid in ids},
                "last": {mid: arm.limiter.last_command(mid) for mid in ids},
                "tgt": {mid: arm.get_target(mid) for mid in ids},
                "kp": {mid: (gn.get(mid) or (None, None))[0] for mid in ids},
                "kd": {mid: (gn.get(mid) or (None, None))[1] for mid in ids},
            })
        except Exception:  # noqa: BLE001
            pass

    def _teach_bb_dump(self, tag: str):
        """把示教黑匣子落盘并清空（`stop_teaching` 的收尾路径调用）"""
        if not self._teach_bb:
            return
        frames = list(self._teach_bb)
        self._teach_bb.clear()
        try:
            CART_BB_DIR.mkdir(parents=True, exist_ok=True)
            path = CART_BB_DIR / "teach_bb_{}_{}.json".format(
                time.strftime("%Y%m%d_%H%M%S"), tag)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"tag": tag, "frames": frames}, f,
                          ensure_ascii=False, indent=1)
        except OSError as exc:
            print("[示教] 黑匣子落盘失败：{}".format(exc))
            return
        print("[示教] 黑匣子已落盘（{} 帧）：{}".format(len(frames), path))

    async def gripper(self, action: str, pos=None):
        if not self._require_enabled():
            await self.log("warn", "未使能，夹爪指令被忽略")
            return
        if GRIPPER_ID not in self.arm.limiter:
            await self.log("warn", "未配置夹爪（ID6）")
            return
        if self._motion_owner() in {"replay", "grab", "home"}:
            await self.log("warn", "[MOTION_BUSY] 当前任务正在控制夹爪")
            return
        cur = self.arm.get_target(GRIPPER_ID)
        if action == "open":
            target = self.arm.limiter.limit_of(GRIPPER_ID).pos_min
        elif action == "close":
            target = self.arm.limiter.limit_of(GRIPPER_ID).pos_max
        elif action == "set":
            if pos is None:
                await self.log("warn", "缺少 pos 参数")
                return
            target = float(pos)
        else:
            await self.log("warn", "未知夹爪动作：{}".format(action))
            return
        limit = self.arm.limiter.limit_of(GRIPPER_ID)
        if not limit.pos_min <= target <= limit.pos_max:
            await self.log("warn", "[GRIPPER_LIMIT] 夹爪目标无效或超出行程")
            return
        self._cancel_grasp_monitor()
        if cur is None:
            # 使能时 ID6 会和其他关节一起拿到目标（`Arm.enable` 首帧保护），正常不会走到这里；
            # 万一缺失，用实测位置补一个而不是**静默忽略** —— 「手柄按了没反应、日志什么都不说」
            # 正是最难查的形态。
            f = self.arm.get_feedback().get(GRIPPER_ID) or {}
            if f.get("position_rad") is None:
                await self.log("warn", "夹爪 ID6 无目标也无反馈，指令被忽略"
                                       "（请确认夹爪已随「使能」一起上电）")
                return
            self.arm.set_target(GRIPPER_ID, float(f["position_rad"]))
        # ⚠️ 必带 kp=GRIP_KP：`set_target` 带 kp 会**持久覆盖** ID6 增益 ——
        # 抓取监控判定夹到后会把 kp 降到 GRIP_HOLD_KP（堵转保持模式），任何
        # open/close/set 指令都经这里把夹爪恢复成满保持力（kp=8.0）。
        self.arm.set_target(GRIPPER_ID, target, kp=GRIP_KP, kd=GRIP_KD)
        # 只在**闭合**动作时做「是否夹到物体」检测（张开不检测）。
        # 监控协程只读 ID6 反馈、绝不下发目标（唯一例外：夹到后切保持增益，
        # 见 _monitor_gripper_grasp）—— 与视觉抓取的互斥（_grab_busy）不冲突；
        # 中途急停/失能/断开/切柔顺会置位 _grab_stop，监控立刻退出不播报。
        if action == "close":
            self._grasp_task = asyncio.create_task(
                self._monitor_gripper_grasp(target))
        await self.log("info", "夹爪 {} → {:+.3f} rad".format(action, target))

    def _cancel_grasp_monitor(self):
        if self._grasp_task is not None:
            self._grasp_task.cancel()
            self._grasp_task = None

    async def _monitor_gripper_grasp(self, target: float):
        """
        夹爪闭合动作的「是否夹到物体」检测（2026-10-13，IK/网页合爪共用）。

        判定流程（≤ `GRASP_DETECT_TIMEOUT` 秒，每 `GRASP_POLL_DT` 轮询一次 ID6）：
          1. **已稳定** = 连续 `GRASP_STABLE_WINDOW` 秒内位置每拍变化都
             < `GRASP_STABLE_EPS`，**或** 位置到达 close 目标（target − 0.02）；
             前者要求先离开起始位置（防止「还没动就判稳」把张开位当成稳定位）。
          2. 稳定后：**grasped = 稳定位置 < 1.55（没到全闭合）或 过程扭矩 > 0.30 N·m**。
          3. 整个窗口读不到任何反馈 → grasped=None（未知）。

        结果经 `grasp_result` 事件广播（App 据此 TTS 播报）+ 一条 info 日志。
        安全约束：**只读反馈**、不下发目标；唯一的增益例外 = 判定**夹到物体**后把
        ID6 kp 降到 GRIP_HOLD_KP 保持模式（抓住 = 电机持续堵转，满 kp 会持续大电流
        发热直至驱动过温断电）—— 任何 open/close/set 指令都经 `gripper()` 的
        `set_target(kp=GRIP_KP)` 自动恢复满保持力。与视觉抓取的互斥完全不冲突；
        监控期间 `_grab_stop` 新置位（急停/失能/断开/切柔顺/视觉抓取开始）立即
        静默退出。⚠️ 该标志是「一次性中止」语义（set 之后保持到下一次 grab() 才清），
        所以只认**监控开始之后的新置位**（上升沿），否则柔顺/急停用过的旧标志
        会让之后每一次正常合爪的检测都秒退、永不播报。
        """
        deadline = time.time() + GRASP_DETECT_TIMEOUT
        arm = self.arm
        target = float(target)
        stop_at_start = self._grab_stop.is_set()
        first_pos = None
        last_pos = None
        stable_since = None
        max_torque = 0.0
        got_any = False
        stable_pos = None
        reached = False
        hold = False   # 是否已切到保持增益（只有 grasped=True 才置位）

        while time.time() < deadline:
            if self._grab_stop.is_set() and not stop_at_start:
                return                      # 急停/失能/断开/切柔顺：放弃检测，不播报
            if arm is None or self.arm is not arm or not self.enabled or self._motion_owner() in {"grab", "replay", "home"}:
                return
            fb = (self.arm.get_feedback() or {}).get(GRIPPER_ID) or {}
            pos = fb.get("position_rad")
            if pos is not None:
                try:
                    pos = float(pos)
                except (TypeError, ValueError):
                    pos = None
            if pos is not None and math.isfinite(pos):
                got_any = True
                tq = fb.get("torque_nm")
                try:
                    tq = abs(float(tq)) if tq is not None else 0.0
                except (TypeError, ValueError):
                    tq = 0.0
                max_torque = max(max_torque, tq)
                if first_pos is None:
                    first_pos = last_pos = pos
                if not reached and pos >= target - GRASP_CLOSE_MARGIN:
                    stable_pos = pos
                    reached = True
                    break
                # 稳定判定只从「已离开起始位置」起算：闭合指令刚下发时夹爪还没动，
                # 若直接判稳会把张开位（<1.55）误报成「已夹到」。
                if abs(pos - first_pos) > GRASP_STABLE_EPS:
                    if last_pos is not None and abs(pos - last_pos) < GRASP_STABLE_EPS:
                        now = time.time()
                        if stable_since is None:
                            stable_since = now
                        elif now - stable_since >= GRASP_STABLE_WINDOW:
                            stable_pos = pos
                            break
                    else:
                        stable_since = None
                last_pos = pos
            await asyncio.sleep(GRASP_POLL_DT)

        if not got_any:
            grasped = None
            text = "夹爪闭合：无法判定（读不到 ID6 反馈）"
            level = "warn"
        else:
            if stable_pos is None:
                # 超时仍未稳定/未到达（夹爪还在慢动）：按最后读数给未知，避免瞎猜
                grasped = None
                text = "夹爪闭合：无法判定（{}s 内未稳定，最后位置 {}）".format(
                    GRASP_DETECT_TIMEOUT,
                    "{:.2f} rad".format(last_pos) if last_pos is not None else "未知")
                level = "warn"
            else:
                grasped = bool(stable_pos < GRASP_POS_FULL
                               or max_torque > GRASP_TORQUE_NM)
                if grasped:
                    # 抓住 = 电机持续堵转：kp=GRIP_KP 全力保持会持续大电流发热
                    #（真机实测十几秒后 ID6 64℃ → 驱动过温断电）。唯一的「不下发」
                    # 例外：切保持增益（kp 减半）压发热；夹持力不足时用户重新开合
                    #（gripper("open") 带 kp=GRIP_KP）即恢复满力。空夹爪不降。
                    self.arm.set_gains(GRIPPER_ID, GRIP_HOLD_KP, GRIP_KD)
                    hold = True
                    text = "已夹到物体：切换保持力模式（kp {}→{}，抑制堵转发热）".format(
                        GRIP_KP, GRIP_HOLD_KP)
                else:
                    text = ("夹爪闭合：未夹到物体（{}）".format(
                        "到达全闭合" if reached else
                        "稳定在 {:.2f} rad".format(stable_pos)))
                level = "info"
        await self.log(level, text)
        await self.broadcast({
            "type": "grasp_result", "grasped": grasped, "hold": hold,
            "pos": _r(stable_pos), "torque": _r(max_torque, 3),
            "text": text,
        })

    # ------------------------------------------------------------ 视觉伺服
    async def freeze(self):
        """把每个关节的目标冻到当前实测位置（位置模式下这等同于「停下来」）"""
        if self.arm is None:
            return
        arm = self.arm
        ids = list(arm.limiter.ids)
        fresh = getattr(arm, "fresh_positions", None)
        if fresh:
            positions = fresh(ids)
            if len(positions) != len(ids):
                await asyncio.to_thread(arm.emergency_stop, False)
                await self.log("error", "[TRAJ_FEEDBACK] 无完整实测位置，已请求软件急停")
                return
        else:
            positions = {mid: (f or {}).get("position_rad") for mid, f in arm.get_feedback().items()}
        for mid in ids:
            if arm is not self.arm or not self.enabled:
                break
            pos = positions.get(mid)
            if pos is not None and math.isfinite(pos):
                self._write_target(mid, pos)

    async def _close_gripper(self):
        """闭合夹爪（与 `gripper("close")` 同一套限幅与增益）"""
        if self.arm is None:
            raise RuntimeError("未连接机械臂")
        if not self.enabled:
            raise RuntimeError("机械臂未使能")
        if GRIPPER_ID not in self.arm.limiter:
            raise RuntimeError("未配置夹爪（ID6）")
        self.arm.set_target(GRIPPER_ID,
                            self.arm.limiter.limit_of(GRIPPER_ID).pos_max,
                            kp=GRIP_KP, kd=GRIP_KD)

    def _urdf_solver(self):
        """Use the modeled gripper tip in simulation, or the existing hardware reference."""
        try:
            from arm_control.teleop_cartesian import CartesianSolver, blas_path_ok
        except Exception as exc:  # noqa: BLE001
            self._note_error("逆解模块不可用，跳过下降：{}".format(exc))
            return None
        # BLAS 不在 PATH 时 np.linalg.* 会让进程**硬崩**（0xC0000409），连异常都
        # 抛不出来 —— 只能在动手之前看 PATH 判断（见 teleop_cartesian.blas_path_ok）。
        if not blas_path_ok():
            self._note_error("BLAS 不在 PATH，逆解会让进程硬崩，已跳过下降")
            return None
        solver = (CartesianSolver(tool_frame=GRIPPER_TIP_FRAME, use_numpy=True)
                  if self.mode == "sim" else CartesianSolver())
        if not solver.available:
            self._note_error("逆解不可用，跳过下降：{}".format(solver.load_error))
            return None
        return solver

    @staticmethod
    def _grab_fail(kind: str, reason: str) -> dict:
        """统一的「未开始」返回 —— 字段必须与 `GraspRunner` 的成功结果一致"""
        return {"ok": False, "reason": reason, "rounds": 0, "err_px": None,
                "converged": False, "descended_m": 0.0, "closed": False, "close_commanded": False,
                "travel": {}, "jac": None, "log": [], "ms": 0, "cam": kind}

    async def grab(self, cam="wrist", preset=None, hsv=None, min_area=None,
                   morph=None, tx=None, ty=None, descend_m=0.0,
                   close=True) -> dict:
        """
        视觉伺服对准 →（可选）下降 →（可选）合爪（P3）。

        安全闸门（次序即优先级，任一不过就**一步都不动**）
        --------------------------------------------------
        已连接 → 已使能 → 无其他抓取在跑（互斥）→ 有可用像素源。
        前端的「二次确认」是第 0 道闸门（在 UI 侧）。

        Args:
            cam: `wrist`（臂上，对准用）/ `global`；仿真模式下无意义
            preset / hsv / min_area / morph: 检测参数（与 `/api/vision/detect` 同口径）
            tx, ty: 对准点像素坐标；None 表示画面中心
            descend_m: 对准后再沿世界 −Z 下降多少米（0 = 不下降，只对准）
            close: 是否在最后闭合夹爪

        Returns:
            与 `GraspRunner.run()` 同构的 dict，另加 `cam` 字段。

        ⚠️ 所有关节增量都走 `set_target` → `SafetyLimiter`（软限位/限速/限矩），
           与手动操作完全同源；伺服只负责「提议」，限幅器才是「决定」。
        """
        kind = self._kind(cam)
        preset = DEFAULT_PRESET if preset in (None, "") else str(preset)
        min_area = DEFAULT_MIN_AREA if min_area is None else int(min_area)
        morph = DEFAULT_MORPH_KSIZE if morph is None else int(morph)
        hsv = dict(hsv or {})
        rng = build_range(preset,
                          h_min=hsv.get("h_min"), h_max=hsv.get("h_max"),
                          s_min=hsv.get("s_min"), s_max=hsv.get("s_max"),
                          v_min=hsv.get("v_min"), v_max=hsv.get("v_max"))

        # ---- 闸门 ----
        if self.arm is None:
            return self._grab_fail(kind, "未连接机械臂")
        if not self.enabled:
            return self._grab_fail(kind, "机械臂未使能 —— 视觉伺服会真的动，请先「使能」")
        if self._grab_busy:
            return self._grab_fail(kind, "已有一次视觉抓取在进行（互斥），请等它结束或按急停")
        arm, stop = self.arm, self._grab_stop
        # 运动权限：示教录制 / 回放期间不许起抓取（两股指令抢同一批关节）。
        # 柔顺 / 笛卡尔 / RCM 会被无扰动退出并接管位置控制（否则 set_joint 在
        # kp=0 下是静默假动作）。
        _reason = await self._take_motion("grab", "视觉抓取")
        if _reason:
            return self._grab_fail(kind, _reason)
        if (self._grab_busy or self._motion_owner() != "idle" or not self.enabled
                or arm is not self.arm or stop is not self._grab_stop):
            return self._grab_fail(kind, "[MOTION_BUSY] 运动状态已改变，拒绝抓取")
        if not VISION_CV2_AVAILABLE:
            return self._grab_fail(kind, "未安装 opencv-python/numpy，无法做视觉")

        # ---- 像素源 ----
        mp = self._mapping or {}
        solver = None
        if self.mode == "sim":
            # 仿真：没有相机，用 FK 投影出来的虚拟相机（只验证闭环逻辑）
            src = SyntheticScene(self.arm, model="auto",
                                 sign=mp.get("sign"), m0=mp.get("m0"))
            src_desc = "仿真（无相机）"
        else:
            cm = self.cam(kind)
            if cm is None or not cm.is_open:
                return self._grab_fail(
                    kind, "相机未打开（{}）".format(self.cam_error(kind) or "无相机"))
            if not mp:
                return self._grab_fail(
                    kind, "真机未加载重力映射（连接时填「重力映射 JSON」）："
                          "无法把关节角换算到 URDF 空间，视觉抓取不可用")
            # warmup=1：丢掉驱动里压着的上一帧，否则探针会测到「微动之前」的画面
            src = CameraPixelSource(lambda: self.read_frame(kind, warmup=1), kind)
            src_desc = "{} 路相机".format(kind)
        if float(descend_m) > 0 and solver is None:
            solver = self._urdf_solver()

        # ---- 互斥 + 中止标志 ----
        self._grab_busy = True

        def cancelled():
            return stop.is_set() or arm is not self.arm or stop is not self._grab_stop

        async def set_joint(mid, pos):
            if cancelled():
                raise RuntimeError("抓取会话已取消")
            await self.set_target(mid, pos, owner="grab")

        async def close_gripper():
            if cancelled():
                raise RuntimeError("抓取会话已取消")
            await self._close_gripper()

        try:
            stop.clear()
            await self.log("info", "视觉抓取开始（{}）：目标色={} 最小面积={} 对准点={} "
                                   "下降={}m 合爪={}".format(
                                       src_desc, preset, min_area,
                                       "画面中心" if tx is None or ty is None
                                       else "({:.0f},{:.0f})".format(tx, ty),
                                       descend_m, close))
            runner = GraspRunner(
                arm=arm,
                pixel_source=src,
                set_joint=set_joint,
                log=self.log,
                abort=cancelled,
                close_gripper=(close_gripper if close else None),
                solver=solver,
                sign=mp.get("sign"),
                m0=mp.get("m0"),
            )
            try:
                res = await runner.run(
                    rng, min_area=min_area, morph_ksize=morph,
                    aim=(None if (tx is None or ty is None) else (tx, ty)),
                    descend_m=float(descend_m), close=bool(close))
                if not res.get("ok") and arm is self.arm and stop is self._grab_stop and self.enabled:
                    await self.freeze()
            except Exception as exc:  # noqa: BLE001
                # 异常一律「冻结目标」而不是继续跑：位置模式下冻结 = 立刻停住
                await self.log("error", "视觉抓取异常：{}: {}".format(
                    type(exc).__name__, exc))
                try:
                    if arm is self.arm and stop is self._grab_stop and self.enabled:
                        await self.freeze()
                except Exception:  # noqa: BLE001
                    pass
                res = self._grab_fail(kind, "伺服异常：{}: {}".format(
                    type(exc).__name__, exc))
        finally:
            if stop is self._grab_stop:
                self._grab_busy = False

        res["cam"] = kind
        await self.log("info" if res.get("ok") else "warn",
                       "视觉抓取结束：{}（{} 轮，残余 {} px，{} ms）".format(
                           res.get("reason"), res.get("rounds"),
                           res.get("err_px"), res.get("ms")))
        return res

    # ------------------------------------------------------------ 示教
    async def start_teaching(self, label: str = ""):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法进入示教")
            return
        if (self.gravity is None or not self.gravity.available
                or (self.mode == "hardware" and self.gravity.mapping_is_placeholder)):
            await self.log("warn", "示教需要可用的重力补偿；真机还需已辨识的重力映射，已拒绝开启。")
            return
        # 运动权限：回放 / 抓取期间**拒绝**进示教。旧版这里不停回放 —— 回放线程
        # 仍逐帧 `set_target` 改目标，而示教线程逐帧把 kp 写 0 ⇒ 目标在跑、增益为 0，
        # 臂在重力下瘫软着「走」轨迹；点保存恢复 kp 的下一帧回放仍在发轨迹点，
        # 机械臂就会自己启动（2026-10-14 23:02 事故）。柔顺 / 笛卡尔 / RCM 会被
        # 无扰动退出并接管位置控制。
        _reason = await self._take_motion("teach", "进入示教")
        if _reason:
            return
        try:
            if self.teacher is None or not self.teacher.is_active:
                from arm_control.teaching import DragTeacher
                # `ids` = 示教**控制环**（每帧把增益写回 (0,kd) 的关节）；
                # `record_ids` = 写进轨迹的关节。夹爪 ID6 必须被**记录**（否则轨迹里
                # 没有它的状态、回放也复现不了开合），但**不能**进控制环，否则手柄
                # L2/R2 给它的合爪增益会被示教环每帧抹掉。
                _ctl_ids = list(ARM_IDS)
                _rec_ids = _ctl_ids + (
                    [GRIPPER_ID] if GRIPPER_ID in self.arm.limiter else [])
                self.teacher = DragTeacher(
                    arm=self.arm, gravity=self.gravity, ids=_ctl_ids,
                    record_ids=_rec_ids, out_dir=str(TRAJ_DIR), verbose=False,
                    # 逐帧黑匣子：示教这条链同样会「恢复 kp 的那一帧猛冲」，
                    # 出事时至少能逐帧复盘「谁在改写目标 / kp 是不是被写回」。
                    on_tick=self._teach_bb_append,
                )
                await asyncio.to_thread(self.teacher.start)
            await asyncio.to_thread(self.teacher.begin_record, label)
        except TeachError as exc:
            await self.log("error", "进入示教失败：{}".format(exc))
            return
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "进入示教异常：{}: {}".format(
                type(exc).__name__, exc))
            return
        try:
            for w in self.teacher.warnings():
                await self.log("warn", w)
        except Exception:  # noqa: BLE001
            pass
        # 夹爪也要一起放开：示教时 ID1–ID5 全部 kp=0（可手拖），若 ID6 仍被 kp=8
        # 顶住就是「点击示教后夹爪锁死无法运动」（真机反馈）—— 夹爪不该被独立对待。
        # ⚠️ **不能**把 ID6 塞进 `DragTeacher.ids`：示教控制环每帧都会把 `ids` 的增益
        #    写回 (0, kd)，那样手柄 L2/R2 想合爪抓取时会被立刻抹掉。这里只在进入示教
        #    时放开一次，之后 L2/R2 仍按 GRIP_KP/GRIP_KD 控制它。
        if GRIPPER_ID in self.arm.limiter:
            self.arm.set_gains(GRIPPER_ID, 0.0, 0.05)
            await self.log("info", "示教：夹爪 ID6 已同步放开（kp=0，可手拖；L2/R2 仍可控制）")
        await self.log("info", "示教记录已开始")
        await self.broadcast(self.snapshot())

    async def stop_teaching(self, save: bool = True):
        t = self.teacher
        if t is None:
            return
        path = None
        try:
            if save and self._teaching_state() in ("recording", "paused"):
                await asyncio.to_thread(t.stop_record)
                path = await asyncio.to_thread(t.save)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "保存示教轨迹失败：{}".format(exc))
        try:
            await asyncio.to_thread(t.stop)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "退出示教异常：{}".format(exc))
        self.teacher = None
        # 退出示教：**所有受控关节**都要无扰动地恢复位置控制 —— 先把目标与限幅器
        # 增量基准**一起**对齐实测位置（`_align_targets` 内部会 `limiter.commit`），
        # 再恢复各自的位置环增益（臂关节 `_kp/_kd`、夹爪 `GRIP_KP/GRIP_KD`）。
        # ⚠️ 只对齐夹爪是**不够**的：示教期间 ID1–5 的 kp=0，而限幅器增量基准
        #    `_last_cmd` 一直停在「进入示教那一刻」的位姿（示教环每帧只写增益、
        #    不更新目标，控制环便把目标钳到旧基准并一直停在那里）。若退出时不 commit
        #    基准，那么下一次恢复 kp 的那一帧里电机会按「旧基准位姿 − 被手拖走的实际
        #    位置」算出巨大误差 → 力矩打满、机械臂被**猛地拽回旧位姿**。
        #    2026-10-14 轨迹规划「生成并执行」失控即此路径（见 debug-trajectory-runaway.md）：
        #    进入示教时的位姿≈初始零位，故表现为「先回到初始零位再回放」。
        if self.arm is not None:
            ids = list(self.arm.limiter.ids)
            self._align_targets(self.arm.get_feedback(), ids, strict=False)
            for mid in ids:
                _k, _d = _replay_gains(mid, self._kp, self._kd)
                self.arm.set_gains(mid, _k, _d)
        # 示教黑匣子落盘（退出示教的收尾点：这里正是「恢复 kp 的那一帧」所在地）
        self._teach_bb_dump("save" if path else "nosave")
        if path:
            await self.log("info", "轨迹已保存：{}".format(os.path.basename(path)))
            await self.broadcast({"type": "traj_list",
                                  "files": self.list_traj()})
        await self.broadcast(self.snapshot())

    async def record_action(self, action: str, label: str = ""):
        # ⚠️ "start" 必须在 `self.teacher is None` 之前处理：第一次点「开始记录」时
        #    teacher **本来就是 None**（它正是由 `start_teaching()` 创建出来的），
        #    旧顺序会先撞上「当前不在示教状态，请先『开始记录』」直接 return ——
        #    于是状态永远停在 idle，按钮点了没反应。
        if action == "start":
            await self.start_teaching(label)
            return
        t = self.teacher
        if t is None:
            await self.log("warn", "当前不在示教状态，请先「开始记录」")
            return
        try:
            if action == "pause":
                await asyncio.to_thread(t.pause_record)
            elif action == "resume":
                await asyncio.to_thread(t.resume_record)
            elif action == "mark":
                await asyncio.to_thread(t.mark, label)
                await self.log("info", "已打标记：{}".format(label or "(无说明)"))
            elif action == "stop":
                await self.stop_teaching(save=True)
                return
            else:
                await self.log("warn", "未知记录动作：{}".format(action))
                return
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "示教操作失败：{}".format(exc))
        await self.broadcast(self.snapshot())

    # ------------------------------------------------------------ 回放
    def list_traj(self) -> list:
        out = []
        if not TRAJ_DIR.exists():
            return out
        for p in sorted(TRAJ_DIR.glob("*.json"), reverse=True):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    traj = json.load(f)
            except Exception:  # noqa: BLE001
                continue
            frame = traj.get("joint_frame", traj.get("frame"))
            task_type = (traj.get("task") or {}).get("type")
            hardware_replayable = (
                traj.get("unit") == "rad"
                and frame == "motor"
                and not traj.get("ik")
                and task_type not in {"moveL", "moveC"}
            )
            out.append({
                "name": p.name,
                "created": str(traj.get("created", "")),
                "n": len(traj.get("samples", []) or []),
                "ids": list(traj.get("ids", []) or []),
                "frame": frame,
                "hardware_replayable": hardware_replayable,
                "notes": str(traj.get("notes", "") or ""),
            })
        return out

    async def replay(self, filename: str, speed: float = 1.0, loop: int = 1):
        if self._replay_admission.locked():
            await self.log("warn", "[MOTION_BUSY] 已有回放请求在预检")
            return
        async with self._replay_admission:
            if self._replay_thread is not None:
                await self.log("warn", "[MOTION_BUSY] 回放尚未结束")
                return
            self._replay_stop.clear()
            await self._start_replay(filename, speed, loop)

    async def _start_replay(self, filename, speed, loop):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法回放")
            return
        path = TRAJ_DIR / os.path.basename(filename)
        if not path.exists():
            await self.log("error", "轨迹文件不存在：{}".format(filename))
            return
        arm = self.arm

        def current_limits():
            return tuple((lim.pos_min, lim.pos_max, lim.max_vel) for lim in arm.limiter.limits.values())

        limits_at_check = current_limits()
        try:
            from arm_control.teaching import DragTeacher
            traj = await asyncio.to_thread(DragTeacher.load, str(path))
            if self._replay_stop.is_set() or arm is not self.arm or not self._require_enabled():
                return
            ids, dense = await asyncio.to_thread(prepare_replay, arm, traj, speed=speed, loop=loop,
                                                 mapping=self._mapping)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "回放预检拒绝：{}".format(exc))
            return
        if self._replay_stop.is_set():
            return
        if arm is not self.arm or not self._require_enabled():
            await self.log("error", "[TRAJ_FEEDBACK] 回放对象或使能状态已改变")
            return
        # 运动权限：示教录制 / 抓取期间**拒绝**回放 —— 不再静默丢弃在录的示教。
        # 旧版这里是 `stop_teaching(save=False)`：用户录到一半点「生成并执行」，
        # 录好的动作被直接扔掉且毫无提示（遗留 H3）。现在改为显式拒绝 + 日志，
        # 用户能看见「请先停止并保存示教」。
        _reason = await self._take_motion("replay", "回放")
        if _reason:
            return

        # 同 `jog()` / `home()` / `set_cart_mode()`：回放是**电动运动**，柔顺模式下
        # kp=0 会让它「目标在变、臂不动」，却照报「开始回放」—— 静默假动作。
        # 凡是下发位置指令的入口都要先接管位置控制，这里也不例外。
        # ⚠️ 放在轨迹读取**成功之后**：文件不存在就没必要白白退出柔顺。
        if self._compliant:
            await self.log("info", "回放：自动退出柔顺模式并接管位置控制")
            await self.set_compliant(False)
            if self._compliant:      # 退出失败（无反馈）→ 不回放，避免假动作
                return

        if (self._replay_stop.is_set() or self._motion_owner() != "idle"
                or arm is not self.arm or not self._require_enabled()):
            return
        if current_limits() != limits_at_check:
            await self.log("warn", "[TRAJ_LIMIT] 预检期间活动窗口已改变，请重新发起回放")
            return
        self._replay_thread = threading.Thread(
            target=self._replay_worker,
            args=(arm, ids, dense, speed, loop, self._replay_stop),
            name="web-replay", daemon=True,
        )
        self._replay_thread.start()
        await self.log("info", "开始回放 {}（速度 ×{}，循环 {} 次）".format(
            filename, speed, loop))

    def _replay_worker(self, arm, ids, dense, speed: float, loop: int, stop: threading.Event):
        """
        回放线程。

        ⚠️ 目标变化仍由 `SafetyLimiter` 的增量钳制限速 —— 即使轨迹有突变
           也不会猛冲。这与 `DragTeacher.replay()` 的策略一致，但额外支持
           从网页侧随时中止（stop Event）。
        """
        started = settled = False
        tag = "stop"
        try:
            if arm is not self.arm or not arm.is_running or stop.is_set():
                return
            # 起播必须**无扰动**：先把目标与限幅器增量基准**一起**对齐当前实测位置，
            # 再恢复增益。否则若基准残留着旧位姿（刚退出示教 / 柔顺），恢复 kp 的那一帧
            # 会按「旧位姿 − 实际位置」算出巨大误差 → 力矩打满、机械臂被猛地拽走
            # （2026-10-14「生成并执行」失控）。对齐后，下面的播放循环会把目标从当前
            # 位姿**限速**（≤ SafetyLimiter.max_vel）平滑带到轨迹首点，不再瞬跳。
            #
            # ⚠️⚠️ 绝不回退到轨迹首点：若某关节反馈缺失却把限幅器基准 commit 成
            #     轨迹首点，就等于「基准=远点 + 恢复 kp」——正是上面这条失控的形态。
            #     缺反馈时**拒绝回放**（宁可不走，也不能带着错基准恢复增益）。
            fresh = getattr(arm, "fresh_positions", None)
            positions = (fresh(ids) if fresh else
                         {mid: f.get("position_rad") for mid, f in arm.get_feedback().items() if f})
            missing = [mid for mid in ids if positions.get(mid) is None or not math.isfinite(positions[mid])]
            if missing:
                print("[回放] 拒绝起播：ID{} 无实测反馈（拒绝用轨迹首点做限幅基准）"
                      .format(missing))
                return
            if fresh and any(abs(positions[mid] - q) > .02 for mid, q in zip(ids, dense[0][1])):
                print("[TRAJ_START] 预检后起始姿态改变，拒绝回放")
                return
            snap = []
            started = True
            for mid in ids:
                _k, _d = _replay_gains(mid, self._kp, self._kd)
                cur = float(positions[mid])
                arm.set_target(mid, cur, kp=_k, kd=_d)
                arm.limiter.commit(mid, cur)
                snap.append("ID{} meas={:.4f} prev={} tgt={:.4f} kp={} kd={}".format(
                    mid, cur, arm.limiter.last_command(mid),
                    arm.get_target(mid), _k, _d))
            print("[回放] 起播对齐（无扰动）: " + " | ".join(snap))
            if stop.wait(0.3):
                return
            if fresh:
                positions = fresh(ids)
                if any(mid not in positions or abs(positions[mid] - q) > .02
                       for mid, q in zip(ids, dense[0][1], strict=True)):
                    print("[TRAJ_START] 起播等待期间实测姿态改变，拒绝回放")
                    return

            for _ in range(max(1, loop)):
                t_prev = 0.0
                for t, q in dense:
                    if stop.is_set():
                        return
                    if not arm.is_running or arm is not self.arm:
                        return
                    dt = (t - t_prev) / max(0.05, speed)
                    t_prev = t
                    if dt > 0:
                        if stop.wait(dt):
                            return
                    if not arm.is_running or arm is not self.arm or stop.is_set():
                        return
                    if fresh and len(fresh(ids)) != len(ids):
                        arm.emergency_stop(verbose=False)
                        return
                    for i, mid in enumerate(ids):
                        arm.set_target(mid, q[i])
                    self._replay_bb_append(t, ids, q)
            # The control loop can still be chasing the last target after the
            # producer has sent its last frame. Retain motion ownership here.
            deadline = time.monotonic() + 5.0
            within_since = None
            while arm is self.arm and arm.is_running and not stop.is_set():
                now = time.monotonic()
                if now >= deadline:
                    tag = "settle_timeout"
                    print("[回放] 未确认末帧到位，撤回未完成目标")
                    break
                samples = arm.fresh_motion_feedback(ids)
                arrived = all(
                    mid in samples
                    and (p := samples[mid][0].get("position_rad")) is not None
                    and math.isfinite(p)
                    and abs(p - target) <= .02
                    and (v := samples[mid][0].get("velocity_rad_s")) is not None
                    and math.isfinite(v) and abs(v) <= .05
                    for mid, target in zip(ids, dense[-1][1], strict=True)
                )
                if arrived:
                    if within_since is None:
                        within_since = {mid: samples[mid][1] for mid in ids}
                    if all(samples[mid][1] - within_since[mid] >= .15 for mid in ids):
                        tag, settled = "settled", True
                        break
                else:
                    within_since = None
                stop.wait(.02)
        except Exception as exc:  # noqa: BLE001
            print("[回放] 异常：{}: {}".format(type(exc).__name__, exc))
        finally:
            try:
                if (started and not settled and arm is self.arm and arm.is_running
                        and not arm.hold_measured_positions(ids)):
                    arm.emergency_stop(verbose=False)
                self._replay_bb_dump(tag)
            finally:
                self._replay_thread = None

    async def stop_replay(self):
        self._replay_stop.set()
        th = self._replay_thread
        if th is None:
            return
        if th.is_alive():
            await asyncio.to_thread(th.join, 2.0)
        if th.is_alive():
            await self.log("error", "[STOP_UNCONFIRMED] 回放线程尚未退出；保留运动占用")
            return
        if self._replay_thread is th:
            self._replay_thread = None
        await self.log("info", "回放已结束发送；停止位置须以实测反馈为准")

    # ------------------------------------------------------------ 运动轨迹规划
    def _plan_snapshot(self) -> dict:
        return {
            "n": len(self._plan_points),
            "points": [dict(p) for p in self._plan_points],
        }

    def _plan_target_ids(self):
        """规划涉及的关节 ID：臂关节 +（存在则）夹爪 —— 与示教 `record_ids` 一致。"""
        ids = list(ARM_IDS)
        if self.arm is not None and GRIPPER_ID in self.arm.limiter:
            ids = ids + [GRIPPER_ID]
        return ids

    async def plan_capture(self, label: str = ""):
        """把**当前实测关节姿态**捕获为一个途经点（按捕获顺序作为途经顺序）。"""
        if not self._require_enabled():
            await self.log("warn", "未使能，无法捕获途经点")
            return
        if self.arm is None:
            return
        ids = self._plan_target_ids()
        fb = self.arm.get_feedback()
        q = []
        for mid in ids:
            f = fb.get(mid) or {}
            if f.get("position_rad") is None:
                await self.log("error", "ID{} 无反馈，捕获途经点失败".format(mid))
                return
            q.append(float(f["position_rad"]))
        self._plan_points.append({
            "q": [round(v, 6) for v in q],
            "ids": list(ids),
            "label": str(label or ""),
            "t": time.strftime("%H:%M:%S"),
        })
        await self.log("info", "已捕获途经点 #{}（{} 关节）".format(
            len(self._plan_points), len(ids)))
        await self.broadcast(self.snapshot())

    async def plan_clear(self):
        self._plan_points = []
        await self.log("info", "已清空途经点")
        await self.broadcast(self.snapshot())

    async def plan_delete(self, index):
        try:
            i = int(index)
        except (TypeError, ValueError):
            return
        if 0 <= i < len(self._plan_points):
            self._plan_points.pop(i)
            await self.log("info", "已删除途经点 #{}".format(i + 1))
            await self.broadcast(self.snapshot())

    def _plan_ids_consistent(self):
        """所有途经点的关节集合必须一致，否则无法用同一条轨迹表达。"""
        if not self._plan_points:
            return None
        ids = list(self._plan_points[0]["ids"])
        for p in self._plan_points:
            if list(p["ids"]) != ids:
                return None
        return ids

    def _build_plan_traj(self, cruise: float, smooth: bool, notes: str,
                         accel: float = 0.0, jerk: float = 0.0):
        ids = self._plan_ids_consistent()
        if ids is None:
            raise TeachError("途经点的关节集合不一致，无法规划（请清空后重新捕获）")
        pts = [{"q": p["q"], "label": p.get("label", "")}
               for p in self._plan_points]
        return plan_trajectory(pts, ids=ids, rate=100.0,
                               cruise_speed=float(cruise), smooth=bool(smooth),
                               notes=notes,
                               accel_limit=(float(accel) or None),
                               jerk_limit=(float(jerk) or None))

    def _save_plan_traj(self, traj) -> str:
        TRAJ_DIR.mkdir(parents=True, exist_ok=True)
        path = TRAJ_DIR / "plan_{}.json".format(time.strftime("%Y%m%d_%H%M%S"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(traj, f, ensure_ascii=False, indent=1)
        return str(path)

    async def plan_build(self, cruise: float = 0.5, smooth: bool = True,
                         notes: str = "", accel: float = 0.0, jerk: float = 0.0):
        """把途经点规划为轨迹并**保存**（只生成，不运动）。"""
        try:
            traj = self._build_plan_traj(cruise, smooth, notes, accel, jerk)
            path = await asyncio.to_thread(self._save_plan_traj, traj)
        except TeachError as exc:
            await self.log("error", "轨迹规划失败：{}".format(exc))
            return
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "轨迹规划异常：{}: {}".format(
                type(exc).__name__, exc))
            return
        await self.log("info", "轨迹规划完成：{} 途经点 → {} 采样点，已保存 {}".format(
            len(self._plan_points), len(traj["samples"]), os.path.basename(path)))
        if traj.get("dynamics"):
            d = traj["dynamics"]
            await self.log("info", "动力学限制：时间轴×{}，峰值 v={} a={} j={}".format(
                d.get("time_scale"), d.get("max_vel"), d.get("max_accel"),
                d.get("max_jerk")))
        await self.broadcast({"type": "traj_list", "files": self.list_traj()})
        await self.broadcast(self.snapshot())

    async def plan_run(self, cruise: float = 0.5, smooth: bool = True,
                       speed: float = 1.0, loop: int = 1,
                       accel: float = 0.0, jerk: float = 0.0):
        """规划并**立即回放执行**（先生成保存，再走既有回放链）。"""
        if self._replay_admission.locked():
            await self.log("warn", "[MOTION_BUSY] 已有回放请求在预检")
            return
        async with self._replay_admission:
            if self._replay_thread is not None:
                await self.log("warn", "[MOTION_BUSY] 回放尚未结束")
                return
            self._replay_stop.clear()
            await self._plan_run(cruise, smooth, speed, loop, accel, jerk)

    async def _plan_run(self, cruise, smooth, speed, loop, accel, jerk):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法执行规划轨迹")
            return
        arm = self.arm
        try:
            traj = self._build_plan_traj(cruise, smooth, "轨迹规划（执行）", accel, jerk)
            path = await asyncio.to_thread(self._save_plan_traj, traj)
        except TeachError as exc:
            await self.log("error", "轨迹规划失败：{}".format(exc))
            return
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "轨迹规划异常：{}: {}".format(
                type(exc).__name__, exc))
            return
        await self.broadcast({"type": "traj_list", "files": self.list_traj()})
        # 复用既有回放链（含限幅器限速、柔顺模式自动退出、可中途停止）
        if not self._replay_stop.is_set() and arm is self.arm and self.enabled:
            await self._start_replay(os.path.basename(path), speed, loop)

    # ------------------------------------------------------------ 状态流
    def _update_loop_hz(self):
        now = time.perf_counter()
        dt = now - self._prev_loop_t
        if dt <= 0.2:
            return
        cnt = int(self.arm.loop_count) if self.arm is not None else 0
        self._loop_hz = max(0.0, (cnt - self._prev_loop_count) / dt)
        self._prev_loop_count = cnt
        self._prev_loop_t = now

    async def stream_loop(self):
        """
        常驻状态推送循环。

        ⚠️ 两条硬约束（2026-09-23 实验证实后加固）：
        1. **永不退出**：旧版没有任何 try/except，`snapshot()`/`broadcast()` 里任何一个
           异常都会让这个 task 永久死掉，前端此后收不到 state 且无法自愈 —— 远程时
           表现为「界面冻结、按钮点不动、没有任何报错」。
        2. **未连接也要推帧**：旧版在 `self.arm is None` 时不推，前端只能收到 WS 首帧
           那一帧 —— 一旦这帧丢失（如含 `Infinity` 被 JSON.parse 拒绝），界面就永远停在
           初始状态。现在即使未连接也持续推，前端才有「链路在活」的判据。
        """
        while True:
            hz = STREAM_HZ_HW if self.mode == "hardware" else STREAM_HZ_SIM
            try:
                if self.clients:
                    if self.arm is not None:
                        self._update_loop_hz()
                    await self.broadcast(self.snapshot())
                    self._warned_no_client = False
                elif self.arm is not None and self.enabled:
                    # 浏览器掉线看门狗：位置保持在限位内是安全的，因此**不自动急停**，
                    # 只告警一次，提醒操作者确认现场状态。
                    if not self._warned_no_client:
                        self._warned_no_client = True
                        await self.log("warn", "浏览器已掉线，机械臂保持当前目标位置")
                # 温度巡检：**不依赖浏览器在线，也不依赖是否使能**。
                #   * 掉线时也该把报警记进日志环形缓冲，用户重新连上就能看到；
                #   * ⚠️ 原来这里还卡了 `and self.enabled` —— 于是「失能状态下过热」
                #     只会让**横幅**出现（横幅由每帧状态里的温度算出），而**弹窗**
                #     永远不出现（`temp_alarm` 事件压根不推）。真机 2026-09-29 实测：
                #     ID3 63℃、enabled=False，用户只看到横幅 + 日志，没有弹窗。
                if self.arm is not None:
                    await self._check_temp_alarm(time.time())
            except Exception as exc:  # noqa: BLE001
                self._loop_errors += 1
                self._note_error("状态推送异常（循环继续）：{}: {}".format(
                    type(exc).__name__, exc))
            await asyncio.sleep(1.0 / hz)

    async def handle_heartbeat(self):
        self._last_heartbeat = time.time()
        self._warned_no_client = False

    # ------------------------------------------------------------ 消息分发
    async def handle_message(self, msg: dict):
        mtype = msg.get("type")
        if mtype == "connect":
            await self.connect(
                mode=str(msg.get("mode", "sim")),
                port=(str(msg["port"]) if msg.get("port") else None),
                baudrate=int(msg.get("baudrate", 921600)),
                camera_index=int(msg.get("camera", 0)),
                camera_index2=(int(msg["camera2"]) if msg.get("camera2") is not None else None),
                mapping=(str(msg["mapping"]) if msg.get("mapping") else None),
                ratio=float(msg.get("ratio", 1.0)),
            )
        elif mtype == "disconnect":
            await self.disconnect()
        elif mtype == "enable":
            await self.enable(float(msg.get("kp", DEFAULT_KP)),
                              float(msg.get("kd", DEFAULT_KD)),
                              float(msg.get("window", self._window)))
        elif mtype == "disable":
            await self.disable()
        elif mtype == "estop":
            await self.estop()
        elif mtype == "set_target":
            mid, pos = msg.get("id"), msg.get("pos")
            if type(mid) is not int or type(pos) not in (int, float) or not math.isfinite(pos):
                await self.log("warn", "关节目标无效：必须提供整数关节 ID 和有限目标角度")
                return
            await self.set_target(mid, pos)
        elif mtype == "set_target_batch":
            return self.set_target_batch(msg.get("targets"))
        elif mtype == "jog":
            await self.jog(msg.get("id"), msg.get("delta", 0.0))
        elif mtype == "home":
            await self.home()
        elif mtype == "home_disable":
            await self.home_disable()
        elif mtype == "set_gains":
            await self.set_gains(float(msg.get("kp", self._kp)),
                                 float(msg.get("kd", self._kd)))
        elif mtype == "set_window":
            await self.set_window(float(msg.get("window", self._window)))
        elif mtype == "set_compliant":
            await self.set_compliant(bool(msg.get("on", False)))
        elif mtype == "set_gravity_ratio":
            await self.set_gravity_ratio(msg.get("ratio"))
        elif mtype == "set_cart_mode":
            await self.set_cart_mode(bool(msg.get("on", False)))
        elif mtype == "cart_jog":
            await self.cart_jog(msg.get("axes") or {}, msg.get("dt", 0.0),
                                msg.get("factor", 1.0))
        elif mtype == "set_rcm_mode":
            await self.set_rcm_mode(bool(msg.get("on", False)))
        elif mtype == "rcm_jog":
            await self.rcm_jog(msg.get("droll", 0.0), msg.get("dpitch", 0.0),
                               msg.get("dt", 0.0), msg.get("factor", 1.0))
        elif mtype == "gripper":
            await self.gripper(str(msg.get("action", "")), msg.get("pos"))
        elif mtype == "record":
            await self.record_action(str(msg.get("action", "")),
                                     str(msg.get("label", "")))
        elif mtype == "replay":
            await self.replay(str(msg.get("file", "")),
                              float(msg.get("speed", 1.0)),
                              int(msg.get("loop", 1)))
        elif mtype == "replay_stop":
            await self.stop_replay()
        elif mtype == "list_traj":
            await self.broadcast({"type": "traj_list", "files": self.list_traj()})
        elif mtype == "plan_capture":
            await self.plan_capture(str(msg.get("label", "")))
        elif mtype == "plan_clear":
            await self.plan_clear()
        elif mtype == "plan_delete":
            await self.plan_delete(msg.get("index"))
        elif mtype == "plan_build":
            await self.plan_build(float(msg.get("cruise", 0.5)),
                                  bool(msg.get("smooth", True)),
                                  str(msg.get("notes", "")),
                                  float(msg.get("accel", 0.0) or 0.0),
                                  float(msg.get("jerk", 0.0) or 0.0))
        elif mtype == "plan_run":
            await self.plan_run(float(msg.get("cruise", 0.5)),
                                bool(msg.get("smooth", True)),
                                float(msg.get("speed", 1.0)),
                                int(msg.get("loop", 1)),
                                float(msg.get("accel", 0.0) or 0.0),
                                float(msg.get("jerk", 0.0) or 0.0))
        elif mtype == "heartbeat":
            await self.handle_heartbeat()
        else:
            await self.log("error", "未知消息类型：{}".format(mtype))

    # ------------------------------------------------------------ 工具
    def _require_enabled(self) -> bool:
        return self.enabled

    async def shutdown(self):
        self._cam_gen += 1
        await self.stop_replay()
        if self.teacher is not None:
            try:
                await asyncio.to_thread(self.teacher.stop)
            except Exception:  # noqa: BLE001
                pass
            self.teacher = None
        if self.arm is not None:
            try:
                await asyncio.to_thread(self.arm.disable)
            except Exception:  # noqa: BLE001
                pass
        if self.transport is not None:
            try:
                await asyncio.to_thread(self.transport.close)
            except Exception:  # noqa: BLE001
                pass
        await self.close_camera()


class WebVoiceController(VoiceController):
    """
    把语音意图接到 `ArmWebManager`（复用 `arm_control.voice` 的白名单与校验）。

    ⚠️ `handle_text()` 是**同步**函数，而 manager 的方法全是协程。本类只会在
       工作线程里被调用（路由用 `asyncio.to_thread` 跑 `handle_text`），所以
       这里用 `run_coroutine_threadsafe` 把协程送回事件循环再等结果 —— 若在
       事件循环线程里直接 `.result()` 会自锁死。

    ⚠️ jog 的 delta 按**电机侧增量**下发（不做 sign 换算）：网页控制台的点动
       按钮本身就是电机增量语义，且 ID1/ID4 的方向映射尚未实机核对。
    """

    def __init__(self, manager: ArmWebManager, loop, timeout: float = 15.0,
                 cam: str = "wrist"):
        self.m = manager
        self.loop = loop
        self.timeout = float(timeout)
        #: 「抓取」意图用哪一路相机做伺服（`wrist` 装在臂上，是对准用的眼睛）
        self.cam = ArmWebManager._kind(cam)
        #: 最近一次意图是否「只回了话、没真动手」——决定返回给前端的 executed
        self.skipped = False

    def _ask(self, coro, timeout: float = None):
        """
        把协程送回事件循环执行并等结果（本类运行在工作线程里）。

        ⚠️ 视觉抓取要跑完整的探针 + 迭代（自带 20s 总超时），必须用更长的等待
           上限，否则 `_ask` 会先超时抛出，用户看到的是「执行异常」而不是伺服
           自己的中止原因。
        """
        t = self.timeout if timeout is None else float(timeout)
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(t)
        except TimeoutError:
            future.cancel()
            self.skipped = True
            raise RuntimeError("[VOICE_TIMEOUT] 动作超时，结果未知；停止后核对反馈") from None

    def _need_enabled(self, what: str) -> str:
        if not self.m.enabled:
            self.skipped = True
            return "机械臂未使能，无法{}".format(what)
        return ""

    # ---- 意图实现 ----
    def home(self):
        why = self._need_enabled("回位")
        if why:
            return why
        self._ask(self.m.home())
        return "已请求回起始位姿（由限幅器缓慢逼近）"

    def stop(self):
        if not self.m.enabled:
            self.skipped = True
            return "机械臂未使能，无需停止"
        self._ask(self._freeze())
        return "已停止（目标冻结在当前位置）"

    async def _freeze(self):
        """把每个关节的目标冻到当前实测位置（位置模式下这等同于停止）"""
        self.m._invalidate_voice()
        self.m._grab_stop.set()
        await self.m.stop_replay()
        if self.m._replay_thread is not None or self.m._motion_owner() in ("teach", "compliant", "cart", "rcm"):
            await self.m.estop()
            return
        await self.m.freeze()

    def estop(self):
        if not self.m.connected:
            self.skipped = True
            return "未连接，无法急停"
        self._ask(self.m.estop())
        return "已请求急停；请核对现场状态"

    def jog(self, joint, delta):
        why = self._need_enabled("点动")
        if why:
            return why
        self._ask(self.m.jog(int(joint), float(delta)))
        return "ID{} 已点动 {:+.3f} rad（经软限位/限速/限矩钳制）".format(joint, delta)

    def grip(self, direction):
        why = self._need_enabled("操作夹爪")
        if why:
            return why
        self._ask(self.m.gripper(direction))
        return "夹爪已{}".format("张开" if direction == "open" else "闭合")

    def grab(self, target):
        """
        语音「抓取」意图 → 真正的视觉伺服（对准 → 下降 → 合爪）。

        ⚠️ `target` 目前只是**语义**（「杯子」），伺服并不认识它：目标由**颜色
           阈值**决定（页面视觉卡片里的预设/取色）。所以这里必须把「用哪个颜色、
           哪一路相机」说清楚，否则用户会以为「说了杯子就会抓杯子」。
           下降与合爪默认都做（与页面「对准后下降并闭合」默认勾选一致）。
        """
        why = self._need_enabled("视觉抓取")
        if why:
            return why
        self.skipped = False      # 下面**真的**会动，不能再标成「没执行」
        res = self._ask(self.m.grab(cam=self.cam, descend_m=GRAB_DESCEND_M,
                                    close=True),
                        timeout=VOICE_GRAB_TIMEOUT)
        if res.get("ok"):
            return ("已对准并抓取（{}）：{} 轮，残余 {} px，下降 {} m"
                    .format(res.get("cam"), res.get("rounds"), res.get("err_px"),
                            res.get("descended_m")))
        self.skipped = True
        return "未完成视觉抓取：{}".format(res.get("reason"))

    def status(self):
        self.skipped = True
        if not self.m.connected:
            return "未连接"
        return self.m.arm.status_line()


class DryVoiceController(VoiceController):
    """
    干跑控制器（`dry_run=true`）：**只把意图翻译成一句「将执行：…」，绝不碰机械臂**。

    为什么需要：语音链路上有两处会「听错 / 理解错」——ASR 可能把「停下来」听成
    「抬起来」，LLM 也可能把描述性的话解析成 `jog`。而 `grab` 是**真的会动**的
    意图（探针 + 伺服 + 合爪），说错一次就会撞。所以前端先用 dry_run 拿到意图，
    让用户确认后再发第二次请求真正执行。

    ⚠️ 措辞必须与 `WebVoiceController` 一致 —— 否则用户在确认框里看到的和真正
       执行的不是同一件事，确认就失去意义。
    """

    def __init__(self, manager: ArmWebManager, cam: str = "wrist"):
        self.m = manager
        #: 干跑一律算「没执行」（前端据此不显示「已执行」）
        self.skipped = True
        self.cam = ArmWebManager._kind(cam)

    def _warn_disabled(self) -> str:
        """干跑不做拦截，只提示「真正执行时会被拒」——否则用户看不到意图长什么样"""
        if not self.m.enabled:
            return "　⚠️ 机械臂当前未使能，真正执行时会被拒绝"
        return ""

    def home(self):
        return "将执行：回起始位姿（限幅器缓慢逼近）" + self._warn_disabled()

    def stop(self):
        return "将执行：停止（目标冻结在当前实测位置）"

    def estop(self):
        return "将执行：急停（全部关节失能；未使能也可执行）"

    def jog(self, joint, delta):
        return "将执行：ID{} 点动 {:+.3f} rad（经软限位/限速/限矩钳制）{}".format(
            joint, delta, self._warn_disabled())

    def grip(self, direction):
        return "将执行：夹爪{}".format("张开" if direction == "open" else "闭合") \
            + self._warn_disabled()

    def grab(self, target):
        return ("将执行：视觉伺服抓取「{}」（用 {} 路相机；实际目标由页面视觉卡片的"
                "预设/取色阈值决定，语义描述不参与识别；对准后下降 {} m 并合爪）{}"
                .format(target or "未描述", self.cam, GRAB_DESCEND_M,
                        self._warn_disabled()))

    def status(self):
        return "将执行：查询状态（只读，不产生任何动作）"


def _make_hardware_arm(transport, limits, params_map):
    """延迟导入真机 `Arm`（避免仿真模式下也去 import 串口相关依赖）"""
    from arm_control.arm import Arm
    return Arm(transport, limits, params_map, loop_hz=100.0)


manager = ArmWebManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(manager.stream_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        await manager.shutdown()


app = FastAPI(title="六轴机械臂网页控制台", lifespan=lifespan)
app.add_middleware(LocalControlGuard)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
# URDF + mesh 资源（只读）—— 仿真窗口前端加载用；目录缺失时跳过，不影响其余功能
if URDF_DIR.is_dir():
    app.mount("/urdf", StaticFiles(directory=str(URDF_DIR)), name="urdf")


# ⚠️ 静态资源必须**每次重验证**：改完前端（style.css / app.js）后用户在页面里刷新却仍
#    看到旧样式，正是因为浏览器把旧文件放进启发式缓存直接复用（Starlette 的
#    `StaticFiles` 不发 `Cache-Control`）。`no-cache` 不是「不缓存」，而是「每次都用
#    ETag / Last-Modified 重验证」—— 文件没变返回 304，变了立刻拿到新版本。
@app.middleware("http")
async def _no_cache_static(request, call_next):
    resp = await call_next(request)
    path = request.url.path
    if path.startswith("/static/") or path == "/":
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    return resp


# --------------------------------------------------------------------------
# REST
# --------------------------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
async def api_config():
    return {
        "joint_names": {str(k): v for k, v in JOINT_NAMES.items()},
        "arm_ids": ARM_IDS,
        "gripper_id": GRIPPER_ID,
        "default_window": DEFAULT_WINDOW,
        "default_kp": DEFAULT_KP,
        "default_kd": DEFAULT_KD,
        "max_vel": DEFAULT_MAX_VEL,
        "max_step": DEFAULT_MAX_STEP,
        "max_torque": DEFAULT_MAX_TORQUE,
        "max_torque_by_id": {str(k): v for k, v in ARM_MAX_TORQUE.items()},
        "kp_max": DEFAULT_KP_MAX,
        "kd_max": DEFAULT_KD_MAX,
    }


@app.get("/api/state")
async def api_state():
    return manager.snapshot()


@app.get("/api/serial/ports")
async def api_serial_ports():
    # list_serial_ports() 返回 [(设备名, 描述), ...]，必须拆成对象再下发：
    # 直接把元组塞进 JSON 会变成嵌套数组，前端拼出的端口名会带上描述而打不开串口
    try:
        raw = list_serial_ports()
    except Exception as exc:  # noqa: BLE001
        return {"ports": [], "msg": str(exc)}
    ports = [{"device": dev, "description": desc or ""} for dev, desc in raw]
    return {"ports": ports}


@app.get("/api/trajectories")
async def api_trajectories():
    return {"files": manager.list_traj()}


@app.post("/api/voice_command")
async def api_voice_command(payload: dict):
    """
    语音 → 意图 → 安全执行（复用 `arm_control.voice` 的管线与白名单）。

    入参：`{audio_b64?, text?, api_key?, asr_model?, chat_model?, cam?, dry_run?}`
    返回：`{ok, transcript, intent, reply, executed, dry_run, timings}`（字段对齐 web_demo）

    ⚠️ 未连接机械臂时**一律拒绝**：没有硬件时唯一有意义的动作（急停）也无从执行，
       与其让用户以为「说一句话就能动」，不如明确说清前置条件。
    ⚠️ `dry_run=true`：走 `DryVoiceController`，**只解析意图并回一句「将执行：…」，
       不做任何动作**。前端用它做两阶段确认（先看清意图，再发第二次请求真执行）——
       ASR 与 LLM 都可能听错/理解错，而 `grab` 是真的会动。
    ⚠️ `cam=wrist|global`：`grab` 意图用哪一路相机做视觉伺服（非法值回落 wrist）。
    """
    dry_run = bool(payload.get("dry_run"))
    cam = ArmWebManager._kind(payload.get("cam") or "wrist")
    timings = {}
    t0 = time.perf_counter()

    def _fail(reply: str, transcript: str = "", intent=None):
        timings["total"] = round(time.perf_counter() - t0, 3)
        return {"ok": False, "transcript": transcript, "intent": intent,
                "reply": reply, "executed": False, "dry_run": dry_run,
                "timings": timings}

    if "confirmation" in payload:
        token = payload["confirmation"]
        if not isinstance(token, str):
            return _fail("[VOICE_CONFIRMATION] 确认无效")
        pending = manager._voice_pending.pop(token, None)
        if pending is None:
            return _fail("[VOICE_CONFIRMATION] 确认已失效或已使用，请重新预览")
        expires, owner, device, epoch, intent, transcript, cam = pending
        if (time.monotonic() > expires or device is not manager.arm or epoch != manager._voice_epoch
                or owner != manager._motion_owner()):
            return _fail("[VOICE_CONFIRMATION] 设备状态已改变，请重新预览", transcript, intent)
        ctl = WebVoiceController(manager, asyncio.get_running_loop(), cam=cam)
        intent, reply = await asyncio.to_thread(execute_intent, intent, ctl)
        return {"ok": intent["action"] != "reject", "transcript": transcript, "intent": intent,
                "reply": reply, "executed": intent["action"] != "reject" and not ctl.skipped,
                "dry_run": False, "timings": {"total": round(time.perf_counter() - t0, 3)}}

    api_key = str(payload.get("api_key") or "").strip() or os.environ.get(
        "QWEN_API_KEY", "")
    if not api_key:
        return _fail("未配置 API Key：请在页面填写，或设置环境变量 QWEN_API_KEY")
    if not manager.connected:
        return _fail("未连接机械臂（请先点「连接」），语音指令不执行")
    if not dry_run:
        return _fail("[VOICE_CONFIRMATION] 先预览意图，再提交一次性确认")
    device, epoch, owner = manager.arm, manager._voice_epoch, manager._motion_owner()

    transcript = str(payload.get("text") or "").strip()
    audio_b64 = str(payload.get("audio_b64") or "")
    if not transcript and not audio_b64:
        return _fail("没有收到音频，也没有文本")

    client = QwenClient(
        api_key=api_key,
        model=(str(payload["chat_model"]) if payload.get("chat_model") else None),
    )

    if not transcript:
        t_asr = time.perf_counter()
        try:
            wav = base64.b64decode(audio_b64)
        except Exception as exc:  # noqa: BLE001
            return _fail("音频不是合法 Base64：{}".format(exc))
        try:
            # ASR 是阻塞的网络调用，必须丢线程，否则 20Hz 状态推送会被卡住
            transcript = await asyncio.to_thread(
                client.transcribe, wav, payload.get("asr_model") or None)
        except Exception as exc:  # noqa: BLE001
            return _fail("语音识别失败：{}".format(exc))
        timings["asr"] = round(time.perf_counter() - t_asr, 3)

    t_chat = time.perf_counter()
    ctl = DryVoiceController(manager, cam=cam)
    try:
        intent, reply = await asyncio.to_thread(handle_text, transcript, client, ctl)
    except Exception as exc:  # noqa: BLE001
        return _fail("指令处理失败：{}".format(exc), transcript)
    timings["chat"] = round(time.perf_counter() - t_chat, 3)
    timings["total"] = round(time.perf_counter() - t0, 3)

    token = None
    if intent.get("action") != "reject":
        if device is not manager.arm or epoch != manager._voice_epoch or owner != manager._motion_owner():
            return _fail("[VOICE_CONFIRMATION] 设备状态已改变，请重新预览", transcript, intent)
        now = time.monotonic()
        pending = manager._voice_pending
        for key, item in list(pending.items()):
            if now > item[0]:
                pending.pop(key, None)
        if len(pending) >= 32:
            pending.pop(next(iter(pending)))
        token = secrets.token_urlsafe(20)
        pending[token] = (now + 30, owner, device, epoch, dict(intent), transcript, cam)
    await manager.log("info",
                      "语音「{}」→ {}：{}".format(
                          transcript, intent.get("action"), reply))
    return {"ok": True, "transcript": transcript, "intent": intent,
            "reply": reply, "executed": False, "dry_run": True, "confirmation": token,
            "timings": timings}


@app.get("/api/camera/snapshot")
async def api_camera_snapshot(cam: str = "wrist"):
    """单帧抓拍；`?cam=wrist|global` 选路，非法值回落 wrist（保持旧前端兼容）"""
    kind = ArmWebManager._kind(cam)
    data = None
    if manager.cam(kind) is not None and manager.cam(kind).is_open:
        try:
            # 走加锁口：与 MJPEG 流 / 视觉检测共用同一路相机，不能并发读（见 _cam_read_locks）
            data = await asyncio.to_thread(manager.read_frame_jpeg, kind, 90, 2)
        except Exception:  # noqa: BLE001
            data = None
    if data is None:
        data = await asyncio.to_thread(placeholder_jpeg, manager.cam_error(kind))
    if not data:
        return JSONResponse({"ok": False, "msg": "无相机可用"}, status_code=503)
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/vision/detect")
async def api_vision_detect(cam: str = "global", preset: str = DEFAULT_PRESET,
                            min_area: int = DEFAULT_MIN_AREA,
                            morph: int = DEFAULT_MORPH_KSIZE,
                            h_min: Optional[float] = None,
                            h_max: Optional[float] = None,
                            s_min: Optional[float] = None,
                            s_max: Optional[float] = None,
                            v_min: Optional[float] = None,
                            v_max: Optional[float] = None):
    """
    在当前帧上做颜色检测，**只返回结果，绝不调用任何运动方法**（P2 只显示不动手）。

    `?cam=wrist|global` 选路（非法值回落 wrist，与 `/video.mjpg` 同口径）；
    `preset=red|orange|yellow|green|blue` 选颜色；显式给了 `h_min/h_max/s_/v_`
    则用显式阈值（**preset 有值时优先于显式数值**，与 `vision.build_range` 一致）。

    返回 `{ok, cam, preset, found, cx, cy, bbox, area, ms, msg}`。
    ⚠️ 没检出目标是**正常结果**（`found=false` + HTTP 200），不是错误 —— 否则前端
       会把「桌面暂时没有目标」和「相机坏了」混为一谈。
    """
    kind = ArmWebManager._kind(cam)
    if not VISION_CV2_AVAILABLE:  # pragma: no cover - 取决于环境
        return JSONResponse(
            {"ok": False, "cam": kind, "found": False,
             "msg": "未安装 opencv-python/numpy，视觉检测不可用"}, status_code=503)
    if manager.cam(kind) is None or not manager.cam(kind).is_open:
        return JSONResponse(
            {"ok": False, "cam": kind, "found": False,
             "msg": manager.cam_error(kind) or "相机未打开"}, status_code=503)
    try:
        ok, frame = await asyncio.to_thread(manager.read_frame, kind)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"ok": False, "cam": kind, "found": False,
             "msg": "抓帧失败：{}".format(exc)}, status_code=503)
    if not ok or frame is None:
        return JSONResponse(
            {"ok": False, "cam": kind, "found": False,
             "msg": "抓帧失败（读不到图像）"}, status_code=503)

    rng = build_range(preset, h_min=h_min, h_max=h_max, s_min=s_min,
                      s_max=s_max, v_min=v_min, v_max=v_max)
    t0 = time.perf_counter()
    # 检测是纯 CPU 计算（~2ms），但仍丢线程：20Hz 状态推送不能被任何同步调用卡住
    det = await asyncio.to_thread(detect_target, frame, rng,
                                  int(min_area), int(morph))
    return {"ok": True, "cam": kind, "preset": str(preset), "found": det["found"],
            "cx": det["cx"], "cy": det["cy"],
            "bbox": list(det["bbox"]) if det["bbox"] else None,
            "area": det["area"],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
            "msg": ""}


@app.post("/api/vision/grab")
async def api_vision_grab(payload: dict):
    """
    视觉伺服对准 →（可选）下降 →（可选）合爪（P3）。**这是会真的动机械臂的接口。**

    入参：`{cam?, preset?, hsv?{h_min,h_max,s_min,s_max,v_min,v_max}, min_area?,
            morph?, tx?, ty?, descend_m?, close?}`
    返回：`manager.grab()` 的 dict（`{ok, reason, cam, rounds, err_px, converged,
          descended_m, closed, travel, jac, log, ms}`）

    ⚠️ **始终返回 HTTP 200**，用 `ok` 字段区分成败：未使能 / 目标丢失 / 超时 /
       触软限位都是**业务结果**而不是接口错误，前端按 `reason` 展示即可，
       不必再套一层 try。参数缺失/非法一律当「没给」，走默认值，不抛 422。
    ⚠️ 二次确认由**前端**负责（点按钮 → `confirm()`）；后端只把关「已连接 /
       已使能 / 无并发抓取」三道闸门（见 `ArmWebManager.grab`），
       以及 `SafetyLimiter` 的软限位/限速/限矩。
    """
    if not isinstance(payload, dict):
        payload = {}

    def _opt_num(key):
        """可选数值：空串/无法转数一律当「没给」（用服务端默认值），不让它变成 500"""
        v = payload.get(key)
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    hsv = payload.get("hsv")
    hsv = dict(hsv) if isinstance(hsv, dict) else {}
    min_area = _opt_num("min_area")
    morph = _opt_num("morph")
    tx = _opt_num("tx")
    ty = _opt_num("ty")
    descend_m = _opt_num("descend_m")
    close = payload.get("close")

    return await manager.grab(
        cam=payload.get("cam") or "wrist",
        preset=payload.get("preset"),
        hsv=hsv,
        min_area=(None if min_area is None else int(min_area)),
        morph=(None if morph is None else int(morph)),
        tx=tx, ty=ty,
        descend_m=(0.0 if descend_m is None else max(0.0, descend_m)),
        close=(True if close is None else bool(close)),
    )


@app.get("/video.mjpg")
async def video_mjpeg(cam: str = "wrist"):
    """MJPEG 流；`?cam=wrist|global` 选路，非法值回落 wrist（保持旧前端兼容）"""
    kind = ArmWebManager._kind(cam)

    async def gen():
        boundary = b"--frame\r\n"
        while True:
            data = None
            if manager.cam(kind) is not None and manager.cam(kind).is_open:
                try:
                    # 走加锁口：与单帧抓拍 / 视觉检测共用同一路相机
                    data = await asyncio.to_thread(manager.read_frame_jpeg, kind, 80)
                except Exception:  # noqa: BLE001
                    data = None
            if data is None:
                data = await asyncio.to_thread(placeholder_jpeg, manager.cam_error(kind))
            if data:
                yield (boundary
                       + b"Content-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            await asyncio.sleep(0.05)

    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# --------------------------------------------------------------------------
# WebSocket
# --------------------------------------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    manager.clients.add(ws)
    replay_request = None

    async def dispatch(msg):
        try:
            return await manager.handle_message(msg)
        except Exception as exc:  # noqa: BLE001
            await manager.log("error", f"处理 {msg.get('type')} 失败：{type(exc).__name__}: {exc}")

    try:
        # 首帧状态：序列化失败**不能**让连接立刻断掉（前端会陷入 2s 重连死循环），
        # 只跳过这一帧，后续 stream_loop 的推送仍会把界面救回来。
        try:
            first = manager.encode(manager.snapshot())
            if first is not None:
                await ws.send_text(first)
            else:
                await manager.log("error", "初始状态无法序列化，已跳过该帧（后续推送会补上）")
        except Exception as exc:  # noqa: BLE001
            await manager.log("error", "初始状态发送失败，已跳过：{}".format(exc))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await manager.log("error", "无效的 JSON 消息")
                continue
            if not isinstance(msg, dict):
                await manager.log("error", "控制消息必须是 JSON 对象")
                continue
            if msg.get("type") in {"replay", "plan_run"}:
                if replay_request is not None and not replay_request.done():
                    await manager.log("warn", "[MOTION_BUSY] 已有回放请求在预检")
                else:
                    # Keep receiving stop/estop from this same socket while
                    # admission waits for the offline preflight.
                    replay_request = asyncio.create_task(dispatch(msg))
                    await asyncio.sleep(0)
                continue
            result = await dispatch(msg)
            if msg.get("type") == "set_target_batch":
                await ws.send_json({"type": "target_batch_result", "request_id": msg.get("request_id"),
                                    **(result or {"accepted": False, "code": "COMMAND_ERROR"})})
            if (msg.get("type") in ("set_cart_mode", "set_rcm_mode")
                    and type(msg.get("request_id")) is int):
                # Reply only to the requesting browser; periodic state snapshots
                # may still show the previous mode while a request is queued.
                state = manager.snapshot()
                await ws.send_json({"type": "teleop_mode_result", "request_id": msg["request_id"],
                                    "cart_mode": state["cart_mode"], "rcm_mode": state["rcm_mode"]})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        # ⚠️ 客户端消失后 starlette 的 `receive_text()` 抛的是
        #   **RuntimeError('WebSocket is not connected. Need to call "accept" first.')**，
        #   而不是 `WebSocketDisconnect`（后者只在收到 close 帧的那一次抛出）。
        #   只捕获 WebSocketDisconnect 会让「浏览器刷新/掉线」变成一条
        #   `ERROR: Exception in ASGI application` 堆栈 —— 实测在「使能/重连」
        #   时终端会刷出这条吓人的报错，其实只是正常断开。
        if type(exc).__name__ != "RuntimeError":
            try:
                await manager.log("warn", "WebSocket 处理异常（连接已关闭）：{}: {}".format(
                    type(exc).__name__, exc))
            except Exception:  # noqa: BLE001 - 断线时日志失败不得再抛
                pass
    finally:
        manager.clients.discard(ws)
        if replay_request is not None and not replay_request.done():
            replay_request.cancel()
            with suppress(asyncio.CancelledError):
                await replay_request


def main() -> None:
    import uvicorn

    uvicorn.run("arm_web.app:app", host="127.0.0.1", port=8010,
                 reload=False, log_level="info", proxy_headers=False)


if __name__ == "__main__":
    main()
