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
import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from arm_control.camera import CV2_AVAILABLE, UsbCamera
from arm_control.gravity import GravityCompensator, GravityError, load_mapping
from arm_control.protocol import (
    ARM_MAX_TORQUE, ARM_MOTOR_LIMITS, ParamIndex, arm_params_map, max_torque_of,
)
from arm_control.safety import JointLimit
from arm_control.teaching import TeachError, resample_trajectory
from arm_control.transport import (
    ATTransport,
    find_at_port,
    list_serial_ports,
    pyserial_available,
)
from arm_control.voice import QwenClient, VoiceController, handle_text
from arm_control.vision import (
    DEFAULT_MIN_AREA,
    DEFAULT_MORPH_KSIZE,
    DEFAULT_PRESET,
    CV2_AVAILABLE as VISION_CV2_AVAILABLE,
    build_range,
    detect_target,
)

from .grasp import GRIP_KD, GRIP_KP, CameraPixelSource, GraspRunner, SyntheticScene
from .sim_arm import SimArm

if CV2_AVAILABLE:  # pragma: no cover - 取决于环境
    import cv2
    import numpy as np

STATIC_DIR = Path(__file__).resolve().parent / "static"
TRAJ_DIR = Path(__file__).resolve().parent / "trajectories"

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

#: 语音「抓取」意图的等待上限（s）：伺服本身有 20s 总超时，这里必须留出余量，
#: 否则 `_ask` 会先超时抛出，用户看到「执行异常」而不是伺服自己的中止原因。
VOICE_GRAB_TIMEOUT = 30.0
#: 下降步长（m）—— 勾选「对准后下降并闭合」时用
GRAB_DESCEND_M = 0.02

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

    ⚠️ **夹爪 ID6 例外，仿真也用真机行程 `ARM_MOTOR_LIMITS[6]`（0~1.7）**：
       夹爪的读数是**单圈物理行程**（不跨圈、无零位偏移），仿真没有理由用别的值。
       用 `center ± window` 会得到 `[-0.6, +0.6]` —— 行程只有 1.2 rad（真机 1.7），
       还会跑到负值（真机不可能），用户看到的就是「夹爪开合大小不对、没到最大位置」。
    """
    out = []
    for mid in (list(ids) if ids else sorted(center)):
        if int(mid) == GRIPPER_ID:
            span = ARM_MOTOR_LIMITS.get(GRIPPER_ID)
            if span is not None:
                out.append(JointLimit(
                    mid=GRIPPER_ID,
                    name=JOINT_NAMES.get(GRIPPER_ID, "ID{}".format(GRIPPER_ID)),
                    pos_min=float(span[0]),
                    pos_max=float(span[1]),
                    max_step=DEFAULT_MAX_STEP,
                    max_vel=DEFAULT_MAX_VEL,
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
        out.append(JointLimit(
            mid=int(mid),
            name=JOINT_NAMES.get(mid, "ID{}".format(mid)),
            pos_min=float(span[0]),
            pos_max=float(span[1]),
            max_step=DEFAULT_MAX_STEP,
            max_vel=DEFAULT_MAX_VEL,
            max_torque=max_torque_of(mid, DEFAULT_MAX_TORQUE),
            kp_max=DEFAULT_KP_MAX,
            kd_max=DEFAULT_KD_MAX,
            pos_margin=0.05,
            relative_window=False,   # 绝对限位：不随起始位姿平移
            multi_turn=(int(mid) != GRIPPER_ID),   # 夹爪是单圈行程，不做 2π 平移
        ))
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

        self._compliant = False
        self._window = DEFAULT_WINDOW
        self._kp = DEFAULT_KP
        self._kd = DEFAULT_KD
        self._home = {}

        # ---- 笛卡尔（逆运动学）模式：默认**绝不**开启，只能由前端显式切换 ----
        #: 当前是否处于笛卡尔模式（False = 关节/正运动学）
        self._cart_mode = False
        #: 惰性构造的逆解器 + 限速/工作空间参数（连接时清空，避免跨连接复用）
        self._cart_solver = None
        self._cart_cfg = None
        #: 进入笛卡尔模式时固化的 sign/m0（电机读数 ↔ URDF 关节角：q = sign×(m−m0)）
        self._cart_sign = {}
        self._cart_m0 = {}
        #: 逆解告警节流（奇异冻结/无反馈不能每帧刷屏）
        self._cart_warn_t = 0.0
        self._cart_error = ""

        # ---- 视觉伺服（P3）----
        #: 抓取互斥：同一时刻只允许一次伺服，否则两个闭环会互相抢关节
        self._grab_busy = False
        #: 抓取中止标志：急停 / 失能 / 断开 / 切柔顺 时立即置位，伺服每一轮都查它
        self._grab_stop = threading.Event()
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
        cam = self.cam(kind)
        if cam is None or not cam.is_open:
            return False, None
        with self._cam_read_locks[self._kind(kind)]:
            return cam.read(warmup=warmup)

    def read_frame_jpeg(self, kind: str = "wrist", quality: int = 80,
                        warmup: int = 0):
        """加锁读一帧并编码 JPEG → `bytes` 或 `None`"""
        cam = self.cam(kind)
        if cam is None or not cam.is_open:
            return None
        with self._cam_read_locks[self._kind(kind)]:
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
            "running": bool(self.arm is not None and self.arm.is_running),
            "loop_count": int(self.arm.loop_count) if self.arm is not None else 0,
            "loop_hz": _r(self._loop_hz, 1),
            "heartbeat_age": (_r(self.arm.heartbeat_age(), 3)
                              if self.arm is not None else None),
            "compliant": self._compliant,
            "cart_mode": self._cart_mode,
            "teaching": self._teaching_state(),
            "window": _r(self._window),
            "kp": _r(self._kp),
            "kd": _r(self._kd),
            "joints": [],
            "gripper": None,
            "errors": list(self._logs[-40:]),
            "rec": self._rec_snapshot(),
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

        for mid in ARM_IDS:
            if mid not in limiter:
                continue
            lim = limiter.limit_of(mid)
            f = fb.get(mid) or {}
            snap["joints"].append({
                "id": mid,
                "name": JOINT_NAMES.get(mid, "ID{}".format(mid)),
                "pos": _r(f.get("position_rad")),
                "vel": _r(f.get("velocity_rad_s")),
                "torque": _r(f.get("torque_nm")),
                "temp": _r(f.get("temperature_c"), 1),
                "target": _r(tg.get(mid)),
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
    async def open_camera(self, index: int, kind: str = "wrist"):
        """
        打开某一路相机。

        ⚠️ 同一 index 在同一进程内不能被打开两次（第二次必然失败），
           所以两路配成同一索引时直接拒绝第二路，并说清原因 —— 否则
           用户只会看到「打开失败（被占用或不存在）」，排查方向完全错。
        """
        kind = self._kind(kind)
        await self.close_camera(kind)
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
        try:
            ok = await asyncio.to_thread(cam.open)
        except Exception as exc:  # noqa: BLE001
            ok = False
            err = "{}: {}".format(type(exc).__name__, exc)
        if not ok:
            self.cameras[kind] = None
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
        for k in kinds:
            cam = self.cameras.get(k)
            self.cameras[k] = None
            self.camera_errors[k] = ""
            if cam is not None:
                await asyncio.to_thread(cam.close)

    async def _open_cameras(self, camera_index: int, camera_index2: int = None):
        """
        后台打开相机（**不阻塞连接**）。

        两路独立打开：任一路失败都只记日志，不阻断连接（与单相机时代行为一致）。
        ⚠️ **并行**打开：单路 `cv2.VideoCapture` 在「索引不存在」或「后端回退」时会
           卡住好几秒（Windows 下 DSHOW 失败还要再试 MSMF），串行等待会让「连接」
           看起来像死掉、全局画面迟迟不出现。真机实测：MSMF 打开内置摄像头 **40 s**。
        """
        gen = self._cam_gen
        # 先把「正在打开…」告诉前端：否则占位帧上什么都不写，用户不知道是在等还是坏了
        kinds = (["wrist"] if camera_index2 is None else
                 (["wrist", "global"] if int(camera_index2) != int(camera_index)
                  else ["wrist"]))
        for k in kinds:
            self.camera_errors[k] = "正在打开相机 #{}…".format(
                camera_index if k == "wrist" else camera_index2)
        await self.broadcast({"type": "camera", **self._camera_snapshot()})
        try:
            if camera_index2 is None:
                await self.log("info", "正在打开相机（腕部 #{}）…".format(camera_index))
                await self.open_camera(camera_index, "wrist")
                await self.close_camera("global")
            elif int(camera_index2) == int(camera_index):
                # 同一索引不能双开：走串行路径，让 open_camera 的占用检查给出明确原因
                await self.log("info", "正在打开相机（腕部 #{}）…".format(camera_index))
                await self.open_camera(camera_index, "wrist")
                await self.open_camera(camera_index2, "global")
            else:
                await self.log("info", "正在打开两路相机（腕部 #{} / 全局 #{}）…".format(
                    camera_index, camera_index2))
                await asyncio.gather(self.open_camera(camera_index, "wrist"),
                                     self.open_camera(camera_index2, "global"))
        finally:
            # 期间断开/重连过 → 本任务作废：把刚打开（或已在打开）的相机全部释放，
            # 否则会留下「已断开却仍占着摄像头」的僵尸句柄，下次打开必然失败。
            if gen != self._cam_gen:
                await self.close_camera(None)

    async def connect(self, mode: str, port: str, baudrate: int, camera_index: int,
                      camera_index2: int = None, mapping: str = None, ratio: float = 1.0):
        if self.connected:
            await self.log("warn", "已连接，请先断开")
            return
        # ⚠️ 相机**不在这里等**：MSMF 打开内置摄像头实测要 40 s，等它「点连接」会
        #    一直转圈。改成后台任务，两路画面各自就绪后由 `camera` 广播自己出现。
        self._cam_gen += 1
        # 必须持引用：`create_task` 的返回值若没人引用，任务可能被 GC 掉（Python 官方警告）
        self._cam_task = asyncio.create_task(
            self._open_cameras(camera_index, camera_index2))

        # 重力映射先校验：柔顺/示教依赖它，映射不合格就别开串口
        gravity = None
        self._mapping = None
        if mode == "hardware":
            if mapping:
                try:
                    mp = load_mapping(mapping, require_solvable=True)
                except GravityError as exc:
                    await self.log("error", "重力映射不可用：{}（柔顺/示教将被拒绝）".format(exc))
                    return
                gravity = GravityCompensator(joint_signs=mp["sign"], zero_offset=mp["m0"],
                                             tau_scale=mp["scale"], ratio=float(ratio))
                # 同一份映射也供视觉伺服用：下降要把电机读数换算成 URDF 关节角
                self._mapping = {"sign": {m: float(mp["sign"][m]) for m in ARM_IDS
                                          if m in mp["sign"]},
                                 "m0": {m: float(mp["m0"][m]) for m in ARM_IDS
                                        if m in mp["m0"]}}
                await self.log("info", "重力映射已加载：{}（关键关节可信，总比例 {:.2f}）"
                               .format(mapping, ratio))
            else:
                gravity = GravityCompensator(ratio=float(ratio))
                await self.log("warn", "未指定重力映射，使用占位值（全 +1 / 全 0 / 全 1）——"
                                       "柔顺/示教会被拒绝；请填「重力映射 JSON」"
                                       "（本机已有辨识结果：arm_control/sign_mapping.json）")
        else:
            # 仿真：位置本来就以虚拟 q=0 起算，不套用真机的零位偏移
            gravity = GravityCompensator(ratio=float(ratio))
            self._mapping = {"sign": {m: 1.0 for m in ARM_IDS},
                             "m0": {m: 0.0 for m in ARM_IDS}}

        if mode == "hardware":
            if not pyserial_available():
                await self.log("error", "未安装 pyserial，无法连接真机")
                return
            try:
                await asyncio.to_thread(self._connect_hardware, port, baudrate)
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
            self.arm = SimArm(build_limits(center, DEFAULT_WINDOW), loop_hz=100.0)
            self.mode = "sim"
            await self.log("info", "仿真模式已连接（无硬件，安全逻辑与真机同源）")

        self._home = {}
        self._compliant = False
        self.gravity = gravity
        self._window = DEFAULT_WINDOW
        self._kp = DEFAULT_KP
        self._kd = DEFAULT_KD
        self._prev_loop_count = 0
        self._prev_loop_t = time.perf_counter()
        # 新连接：笛卡尔模式必须回到默认的关节模式，并丢弃上一连接的逆解器
        self._cart_mode = False
        self._cart_solver = None
        self._cart_cfg = None
        # 新连接：清掉上一次连接留下的「抓取中止」标志（否则第一次抓取会立即被中止）
        self._grab_stop.clear()
        self._grab_busy = False
        await self.broadcast(self.snapshot())

    def _connect_hardware(self, port: str, baudrate: int):
        """（阻塞）探测各电机在线 → 建**实测全行程**绝对限位 → 建 Arm。在 worker 线程中调用。"""
        probe = ATTransport(port=port, baudrate=baudrate, read_only=True)
        probe.open()
        try:
            # ⚠️ 这里读到的 MECH_POS 是 **0~2π 单圈报告**，只用来确认「电机在线」，
            #    **不能**拿来当限位中心（与反馈 position_rad / 实测全行程表不同一圈）。
            for mid in ARM_IDS + [GRIPPER_ID]:
                _idx, val = probe.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
                if val is None:
                    raise RuntimeError("ID{} 无响应（检查接线/供电/ID）".format(mid))
        finally:
            probe.close()

        tr = ATTransport(port=port, baudrate=baudrate, read_only=False)
        tr.open()
        self.transport = tr
        self.arm = _make_hardware_arm(tr, build_measured_limits(), arm_params_map())

    async def disconnect(self):
        # 先掐伺服：断开过程中机械臂对象会消失，正在跑的闭环必须立刻停手
        self._grab_stop.set()
        await self.stop_replay()
        await self.stop_teaching(save=False)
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
        self.transport = None
        self.arm = None
        self.mode = None
        self.gravity = None
        self._home = {}
        self._compliant = False
        self._cart_mode = False
        self._cart_solver = None
        self._cart_cfg = None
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
        self._home = dict(pos)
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
        """
        fb = self.arm.get_feedback() if self.arm is not None else {}
        parts, bad = [], []
        for mid in ids:
            f = fb.get(mid) or {}
            pos = f.get("position_rad")
            temp = f.get("temperature_c")
            faults = list(f.get("faults") or [])
            if pos is None:
                bad.append("ID{} 无反馈".format(mid))
                parts.append("ID{}=--".format(mid))
                continue
            parts.append("ID{}={:+.3f}{}".format(
                mid, pos, "" if temp is None else "({:.0f}℃)".format(temp)))
            if faults:
                bad.append("ID{} 故障位 {}".format(mid, faults))
        await self.log("info", "使能后状态：" + " ".join(parts))
        if bad:
            await self.log("error", "有电机未正常进入使能态：" + "；".join(bad)
                                  + "（夹爪在「夹爪（ID6）」卡片可看到温度/故障）")

    async def disable(self):
        if self.arm is None:
            return
        self._grab_stop.set()
        await self.stop_replay()
        await self.stop_teaching(save=False)
        try:
            await asyncio.to_thread(self.arm.disable)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "失能失败：{}".format(exc))
            return
        self._compliant = False
        self._cart_mode = False
        await self.log("warn", "已失能 —— 机械臂会因重力下坠，请托住")
        await self.broadcast(self.snapshot())

    async def estop(self):
        if self.arm is None:
            return
        self._grab_stop.set()
        await self.stop_replay()
        try:
            await asyncio.to_thread(self.arm.emergency_stop, False)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "急停异常：{}".format(exc))
        self._compliant = False
        self._cart_mode = False
        # ⚠️ 示教器必须走 `stop_teaching` 正式收掉（join 录制线程 + 状态归位）：
        #    旧代码这里直接 `self.teacher = None`，正在录制的线程会变成**孤儿**，
        #    急停后仍在往轨迹缓冲里写数据（与 `disable()` 的行为也不一致）。
        await self.stop_teaching(save=False)
        await self.log("warn", "!!! 急停：已停止控制循环并失能所有关节 !!!")
        await self.broadcast(self.snapshot())

    async def set_window(self, window: float):
        """以**当前实测位姿**为中心，在实测全行程内收窄出一个 ±window 的保守子窗口

        ⚠️ 真机默认就是实测全行程（`build_measured_limits`），本操作只做**收窄**：
           绝对限位下取「中心±window」与「实测行程」的交集，永远不会超出机械行程，
           所以误点也不会把行程永久缩小到不可恢复（重连即恢复全行程）。
        """
        if self.arm is None:
            return
        window = max(0.05, min(3.0, float(window)))
        fb = self.arm.get_feedback()
        ids = list(self.arm.limiter.ids)
        for mid in ids:
            f = fb.get(mid) or {}
            pos = f.get("position_rad")
            if pos is None:
                await self.log("error", "ID{} 无反馈，拒绝重建窗口".format(mid))
                return
            lim = self.arm.limiter.limit_of(mid)
            if not lim.multi_turn:
                # 单圈行程关节（夹爪 ID6）：行程本身就是物理极限，没有「活动窗口」可言。
                # 若照收窄成「当前位姿 ±window」，`gripper("open"/"close")` 取的
                # pos_min/pos_max 就不再是 0/1.7 —— 真机反馈「夹爪开合大小不对、
                # 张不到最大位置」正是这个机制（`enable()` 会按 DEFAULT_WINDOW 收窄一次）。
                continue
            lo, hi = float(pos) - window, float(pos) + window
            if not lim.relative_window:
                # 绝对限位（实测全行程）：只在其内部收窄
                lo, hi = max(lo, lim.pos_min), min(hi, lim.pos_max)
                if lo > hi:
                    await self.log("warn", "ID{} 实测 {:+.3f} 不在行程 [{:+.3f},{:+.3f}] 内，"
                                           "保持原限位".format(mid, pos, lim.pos_min, lim.pos_max))
                    continue
            lim.pos_min, lim.pos_max = lo, hi
        self._window = window
        await self.log("info", "活动窗口已收窄：当前位姿 ±{:.3f} rad（不超过实测全行程）".format(window))
        await self.broadcast(self.snapshot())

    # ------------------------------------------------------------ 关节控制
    async def set_target(self, mid, pos):
        if not self._require_enabled():
            await self.log("warn", "未使能，指令被忽略")
            return
        mid = int(mid)
        try:
            self.arm.set_target(mid, float(pos))
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "设置目标失败 ID{}：{}".format(mid, exc))

    async def jog(self, mid, delta):
        if not self.enabled:
            return
        mid = int(mid)
        cur = self.arm.get_target(mid)
        if cur is None:
            return
        try:
            self.arm.set_target(mid, cur + float(delta))
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "点动失败 ID{}：{}".format(mid, exc))

    async def home(self):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法回位")
            return
        if not self._home:
            await self.log("warn", "未记录起始位姿")
            return
        for mid, pos in self._home.items():
            try:
                self.arm.set_target(mid, pos)
            except Exception:  # noqa: BLE001
                pass
        await self.log("info", "回起始位姿（由限幅器缓慢逼近）")

    async def set_gains(self, kp: float, kd: float):
        if self.arm is None:
            return
        self._kp = float(kp)
        self._kd = float(kd)
        for mid in self.arm.limiter.ids:
            try:
                self.arm.set_gains(mid, self._kp, self._kd)
            except Exception:  # noqa: BLE001
                pass
        await self.log("info", "增益已更新 kp={} kd={}".format(self._kp, self._kd))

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
        ok = True
        for mid in ids:
            pos = (fb.get(mid) or {}).get("position_rad")
            if pos is None:
                ok = False
                if strict:
                    return False
                continue
            self.arm.set_target(mid, pos)
            self.arm.limiter.commit(mid, pos)
        return ok

    async def set_compliant(self, on: bool):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法切换柔顺模式")
            return
        on = bool(on)
        if on == self._compliant:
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
            if not self._align_targets(fb, ids, strict=True):
                await self.log("error", "ID 无反馈，拒绝进入柔顺")
                return
            for mid in ids:
                self.arm.set_gains(mid, 0.0, 0.05)
            self.gravity.reset_smoothing()
            self.arm.set_torque_provider(self.gravity.make_provider(self.arm))
            # 柔顺模式会接管关节（kp=0），笛卡尔逆解不能再插话
            self._cart_mode = False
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
        solver = CartesianSolver()
        if not solver.available:
            self._cart_error = "逆解不可用：{}".format(solver.load_error)
            return None
        self._cart_solver = solver
        # 限速与工作空间盒直接取桌面遥操作的默认量级（r/z 圆柱盒，米的量级）
        self._cart_cfg = {"lin_vel": float(DEFAULT_MAX_LIN_VEL),
                          "ang_vel": float(DEFAULT_MAX_ANG_VEL),
                          "box": dict(DEFAULT_WORKSPACE)}
        self._cart_error = ""
        return solver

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
            await self.log("info", "已切回关节（正运动学）模式：摇杆控制各关节")
            await self.broadcast(self.snapshot())
            return

        # ---- 进入笛卡尔模式的门禁（逐条给出原因）----
        reasons = []
        if not self.enabled:
            reasons.append("未使能")
        elif self._compliant:
            reasons.append("柔顺模式中（kp=0，位置指令无意义）")
        if not self._cart_mapping_ok():
            reasons.append("缺少可用的 sign/m0 映射（请在「重力映射 JSON」填已辨识的 "
                           "sign_mapping.json 后重新连接）")
        if not reasons and self._cart_get_solver() is None:
            reasons.append(self._cart_error or "逆解不可用")
        if reasons:
            await self.log("warn", "拒绝进入笛卡尔模式：{}（保持关节模式）".format(
                "；".join(reasons)))
            self._cart_mode = False
            await self.broadcast(self.snapshot())
            return

        # 切换前对齐：目标与增量基准都设成实测位置，保证切换瞬间误差为 0
        if not self._align_targets(self.arm.get_feedback(),
                                   list(self.arm.limiter.ids), strict=True):
            await self.log("error", "ID 无反馈，拒绝进入笛卡尔模式（避免切换瞬间猛冲）")
            self._cart_mode = False
            await self.broadcast(self.snapshot())
            return
        mp = self._mapping or {}
        self._cart_sign = {m: float(mp["sign"][m]) for m in ARM_IDS}
        self._cart_m0 = {m: float(mp["m0"][m]) for m in ARM_IDS}
        self._cart_mode = True
        await self.log("info", "已进入笛卡尔（逆运动学）模式：摇杆控制末端位姿"
                               "（线速度上限 {:.2f} m/s，角速度上限 {:.2f} rad/s）".format(
                                   self._cart_cfg["lin_vel"], self._cart_cfg["ang_vel"]))
        await self.broadcast(self.snapshot())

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

        cfg = self._cart_cfg
        try:
            p_cur, _R = solver.fk(q)
        except Exception as exc:  # noqa: BLE001
            out["reason"] = "正解失败：{}: {}".format(type(exc).__name__, exc)
            return out
        # 水平面用「径向 / 切向」：推上 = 远离基座，推右 = 俯视逆时针（与桌面遥操作一致）
        r = math.hypot(p_cur[0], p_cur[1])
        if r > 1e-6:
            u_rx, u_ry = p_cur[0] / r, p_cur[1] / r
        else:
            u_rx, u_ry = 0.0, 1.0
        u_tx, u_ty = -u_ry, u_rx
        vx = (-ly) * u_rx + lx * u_tx
        vy = (-ly) * u_ry + lx * u_ty
        scale = cfg["lin_vel"] * factor * dt
        dp = (vx * scale, vy * scale, -ry * scale)
        ang = cfg["ang_vel"] * factor * dt
        try:
            dq, info = solver.step(q, dp, rx * ang, hx * ang, dt, cfg["box"])
        except Exception as exc:  # noqa: BLE001
            out["reason"] = "逆解失败：{}: {}".format(type(exc).__name__, exc)
            return out
        out.update({"ok": bool(info.get("ok")),
                    "frozen": bool(info.get("frozen")),
                    "reason": str(info.get("reason", "")),
                    "sigma_min": info.get("sigma_min")})
        if info.get("frozen") or not dq:
            return out
        for mid, delta in dq.items():
            mid = int(mid)
            if mid not in ARM_IDS or abs(float(delta)) < 1e-12:
                continue
            # 与桌面遥操作一致：目标 = m0 + sign×(实测 q + Δq)；仍经限幅器下发
            self.arm.set_target(mid, self._cart_m0[mid]
                                + self._cart_sign[mid] * (q[mid] + float(delta)))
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
        reason = str(info.get("reason") or "")
        if reason and not info.get("ok"):
            # 奇异冻结 / 无反馈等：节流告警（2s 一条，绝不每帧刷屏）
            now = time.time()
            if now - self._cart_warn_t >= 2.0:
                self._cart_warn_t = now
                await self.log("warn", "笛卡尔：" + reason)

    async def gripper(self, action: str, pos=None):
        if not self._require_enabled():
            await self.log("warn", "未使能，夹爪指令被忽略")
            return
        if GRIPPER_ID not in self.arm.limiter:
            await self.log("warn", "未配置夹爪（ID6）")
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
            await self.log("warn", "夹爪 ID6 无目标，已用实测位置 {:+.3f} 补设"
                                   .format(float(f["position_rad"])))
        self.arm.set_target(GRIPPER_ID, target, kp=GRIP_KP, kd=GRIP_KD)
        await self.log("info", "夹爪 {} → {:+.3f} rad".format(action, target))

    # ------------------------------------------------------------ 视觉伺服
    async def freeze(self):
        """把每个关节的目标冻到当前实测位置（位置模式下这等同于「停下来」）"""
        if self.arm is None:
            return
        fb = self.arm.get_feedback()
        for mid in list(self.arm.limiter.ids):
            pos = (fb.get(mid) or {}).get("position_rad")
            if pos is not None:
                await self.set_target(mid, pos)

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
        """构造 URDF 逆解器（下降用）；不可用返回 None 并记一条原因"""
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
        solver = CartesianSolver()
        if not solver.available:
            self._note_error("逆解不可用，跳过下降：{}".format(solver.load_error))
            return None
        return solver

    @staticmethod
    def _grab_fail(kind: str, reason: str) -> dict:
        """统一的「未开始」返回 —— 字段必须与 `GraspRunner` 的成功结果一致"""
        return {"ok": False, "reason": reason, "rounds": 0, "err_px": None,
                "converged": False, "descended_m": 0.0, "closed": False,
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
        if not VISION_CV2_AVAILABLE:
            return self._grab_fail(kind, "未安装 opencv-python/numpy，无法做视觉")

        # ---- 像素源 ----
        mp = self._mapping or {}
        solver = None
        if self.mode == "sim":
            # 仿真：没有相机，用 FK 投影出来的虚拟相机（只验证闭环逻辑）
            src = SyntheticScene(self.arm, model="auto",
                                 sign=mp.get("sign"), m0=mp.get("m0"))
            solver = src.solver      # FK 路径才有；linear 兜底时下面再建一个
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
        try:
            self._grab_stop.clear()   # 本次抓取自己的中止标志（上一次的遗留不算）
            await self.log("info", "视觉抓取开始（{}）：目标色={} 最小面积={} 对准点={} "
                                   "下降={}m 合爪={}".format(
                                       src_desc, preset, min_area,
                                       "画面中心" if tx is None or ty is None
                                       else "({:.0f},{:.0f})".format(tx, ty),
                                       descend_m, close))
            runner = GraspRunner(
                arm=self.arm,
                pixel_source=src,
                set_joint=lambda mid, pos: self.set_target(mid, pos),
                log=self.log,
                abort=self._grab_stop.is_set,
                close_gripper=(self._close_gripper if close else None),
                solver=solver,
                sign=mp.get("sign"),
                m0=mp.get("m0"),
            )
            try:
                res = await runner.run(
                    rng, min_area=min_area, morph_ksize=morph,
                    aim=(None if (tx is None or ty is None) else (tx, ty)),
                    descend_m=float(descend_m), close=bool(close))
            except Exception as exc:  # noqa: BLE001
                # 异常一律「冻结目标」而不是继续跑：位置模式下冻结 = 立刻停住
                await self.log("error", "视觉抓取异常，已冻结目标：{}: {}".format(
                    type(exc).__name__, exc))
                try:
                    await self.freeze()
                except Exception:  # noqa: BLE001
                    pass
                res = self._grab_fail(kind, "伺服异常：{}: {}".format(
                    type(exc).__name__, exc))
        finally:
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
            await asyncio.to_thread(t.stop)
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "退出示教异常：{}".format(exc))
        self.teacher = None
        # 退出示教：夹爪恢复位置控制 —— 必须**无扰动**地恢复（先把目标与限幅器增量
        # 基准对齐实测位置），否则 kp 从 0 回到 8 的瞬间会按「旧目标 − 被手拖走的
        # 实际位置」猛夹一下。
        if self.arm is not None and GRIPPER_ID in self.arm.limiter:
            self._align_targets(self.arm.get_feedback(), [GRIPPER_ID], strict=False)
            self.arm.set_gains(GRIPPER_ID, GRIP_KP, GRIP_KD)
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
            out.append({
                "name": p.name,
                "created": str(traj.get("created", "")),
                "n": len(traj.get("samples", []) or []),
                "ids": list(traj.get("ids", []) or []),
                "notes": str(traj.get("notes", "") or ""),
            })
        return out

    async def replay(self, filename: str, speed: float = 1.0, loop: int = 1):
        if not self._require_enabled():
            await self.log("warn", "未使能，无法回放")
            return
        path = TRAJ_DIR / os.path.basename(filename)
        if not path.exists():
            await self.log("error", "轨迹文件不存在：{}".format(filename))
            return
        try:
            from arm_control.teaching import DragTeacher
            traj = await asyncio.to_thread(DragTeacher.load, str(path))
        except Exception as exc:  # noqa: BLE001
            await self.log("error", "读取轨迹失败：{}".format(exc))
            return
        if self.teacher is not None and self.teacher.is_active:
            await self.stop_teaching(save=False)

        await self.stop_replay()
        self._replay_stop.clear()
        self._replay_thread = threading.Thread(
            target=self._replay_worker,
            args=(traj, float(speed), int(loop), self._replay_stop),
            name="web-replay", daemon=True,
        )
        self._replay_thread.start()
        await self.log("info", "开始回放 {}（速度 ×{}，循环 {} 次）".format(
            filename, speed, loop))

    def _replay_worker(self, traj, speed: float, loop: int, stop: threading.Event):
        """
        回放线程。

        ⚠️ 目标变化仍由 `SafetyLimiter` 的增量钳制限速 —— 即使轨迹有突变
           也不会猛冲。这与 `DragTeacher.replay()` 的策略一致，但额外支持
           从网页侧随时中止（stop Event）。
        """
        try:
            arm = self.arm
            ids = list(traj.get("ids") or ARM_IDS)
            dense = resample_trajectory(traj, rate=100.0, smooth=False)
            if not dense:
                return
            q_start = dense[0][1]
            for i, mid in enumerate(ids):
                _k, _d = _replay_gains(mid, self._kp, self._kd)
                arm.set_target(mid, q_start[i], kp=_k, kd=_d)
            if stop.wait(0.3):
                return

            for _ in range(max(1, loop)):
                t_prev = 0.0
                for t, q in dense:
                    if stop.is_set():
                        return
                    if not arm.is_running:
                        return
                    dt = (t - t_prev) / max(0.05, speed)
                    t_prev = t
                    if dt > 0:
                        if stop.wait(dt):
                            return
                    for i, mid in enumerate(ids):
                        arm.set_target(mid, q[i])
        except Exception as exc:  # noqa: BLE001
            print("[回放] 异常：{}: {}".format(type(exc).__name__, exc))
        finally:
            self._replay_thread = None

    async def stop_replay(self):
        if self._replay_thread is None:
            return
        self._replay_stop.set()
        th = self._replay_thread
        if th.is_alive():
            await asyncio.to_thread(th.join, 2.0)
        self._replay_thread = None
        await self.log("info", "回放已停止")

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
            await self.set_target(msg.get("id"), msg.get("pos", 0.0))
        elif mtype == "jog":
            await self.jog(msg.get("id"), msg.get("delta", 0.0))
        elif mtype == "home":
            await self.home()
        elif mtype == "set_gains":
            await self.set_gains(float(msg.get("kp", self._kp)),
                                 float(msg.get("kd", self._kd)))
        elif mtype == "set_window":
            await self.set_window(float(msg.get("window", self._window)))
        elif mtype == "set_compliant":
            await self.set_compliant(bool(msg.get("on", False)))
        elif mtype == "set_cart_mode":
            await self.set_cart_mode(bool(msg.get("on", False)))
        elif mtype == "cart_jog":
            await self.cart_jog(msg.get("axes") or {}, msg.get("dt", 0.0),
                                msg.get("factor", 1.0))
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
        elif mtype == "heartbeat":
            await self.handle_heartbeat()
        else:
            await self.log("error", "未知消息类型：{}".format(mtype))

    # ------------------------------------------------------------ 工具
    def _require_enabled(self) -> bool:
        return self.enabled

    async def shutdown(self):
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
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(t)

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
        await self.m.freeze()

    def estop(self):
        if not self.m.connected:
            self.skipped = True
            return "未连接，无法急停"
        self._ask(self.m.estop())
        return "!!! 已急停（全部关节失能）"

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
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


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

    api_key = str(payload.get("api_key") or "").strip() or os.environ.get(
        "QWEN_API_KEY", "")
    if not api_key:
        return _fail("未配置 API Key：请在页面填写，或设置环境变量 QWEN_API_KEY")
    if not manager.connected:
        return _fail("未连接机械臂（请先点「连接」），语音指令不执行")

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
    ctl = (DryVoiceController(manager, cam=cam) if dry_run
           else WebVoiceController(manager, asyncio.get_running_loop(), cam=cam))
    try:
        intent, reply = await asyncio.to_thread(handle_text, transcript, client, ctl)
    except Exception as exc:  # noqa: BLE001
        return _fail("指令处理失败：{}".format(exc), transcript)
    timings["chat"] = round(time.perf_counter() - t_chat, 3)
    timings["total"] = round(time.perf_counter() - t0, 3)

    executed = bool(not dry_run and intent.get("action") != "reject"
                    and not ctl.skipped)
    await manager.log("info" if (executed or dry_run) else "warn",
                      "语音「{}」→ {}：{}".format(
                          transcript, intent.get("action"), reply))
    return {"ok": True, "transcript": transcript, "intent": intent,
            "reply": reply, "executed": executed, "dry_run": dry_run,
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
            try:
                await manager.handle_message(msg)
            except Exception as exc:  # noqa: BLE001
                await manager.log("error", "处理 {} 失败：{}: {}".format(
                    msg.get("type"), type(exc).__name__, exc))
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


def main() -> None:
    import uvicorn

    uvicorn.run("arm_web.app:app", host="0.0.0.0", port=8010,
                reload=False, log_level="info")


if __name__ == "__main__":
    main()
