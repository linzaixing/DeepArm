# -*- coding: utf-8 -*-
"""
视觉伺服对准 + 抓取（P3）—— 像素源抽象 + 探针闭环 + 逐步中止

分工
----
* `arm_control.vision`：**纯函数**（检测 / 误差 / 探针 J / 步长解算），不碰硬件。
* 本模块：**闭环与时序**（探针 → 迭代 → 收敛 → 下降 → 合爪）与**像素源抽象**。
  真机的像素源是相机；仿真里是一个「用 URDF FK 把关节角投影成虚拟像素」的场景。
* `arm_web.app`：安全闸门（已使能 / 二次确认 / 互斥 / 急停 / 日志落库）。

为什么不做绝对标定
------------------
「像素 → 笛卡尔 → 逆解」需要手眼标定，本项目尚未做。这里改成**在线估计**：
每个关节做一次 0.02 rad 的微动探针，实测「像素位移 / 关节增量」得到图像雅可比
`J`，再用阻尼最小二乘解 `dq = -(JᵀJ+λI)⁻¹Jᵀe`。探针实测出来的 `J` **自带正确
符号**，正好绕过「自研臂关节方向映射尚未实机核对」这一不确定性。

⚠️ 仿真（`SyntheticScene`）只用来验证**闭环逻辑与安全分支**，不能验证成像、
   光照、以及真实相机安装方向下的符号关系 —— 那三项**必须真机确认**。

用法::
    python -m arm_web.run --selftest     # 含本模块的仿真闭环自检（不碰真机）
"""

from __future__ import annotations

import asyncio
import math
import time

from arm_control.vision import (
    COLOR_PRESETS,
    DEFAULT_MIN_AREA,
    DEFAULT_MORPH_KSIZE,
    detect_target,
    error_norm,
    estimate_jacobian,
    pixel_error,
    solve_step,
)

try:
    import cv2
    import numpy as np

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover - 取决于环境
    cv2 = None
    np = None
    CV2_AVAILABLE = False


# ---------------------------------------------------------------------------
# 参数（伺服）
# ---------------------------------------------------------------------------
#: 参与视觉伺服的关节 —— **绝不含 ID6（夹爪）**：夹爪不改变相机指向，
#: 把它放进 J 会引入一整列纯噪声，而且合爪动作会在对准过程中提前夹住。
SERVO_IDS = (1, 2, 3, 4, 5)
GRIPPER_ID = 6

#: 探针微动幅度（rad）与稳定等待（s）——「动一下 → 等到位 → 再看一眼」
PROBE_DQ = 0.02
SETTLE_S = 0.25

#: 收敛判据：误差范数 < 8 px **连续 2 帧**
TOL_PX = 8.0
CONVERGE_FRAMES = 2

#: 迭代上限与单步限制（单步的两级缩放都在 `vision.solve_step` 里）
MAX_ROUNDS = 25
MAX_DQ = 0.05
MAX_PX = 40.0
LAM = 0.05

#: 单关节累计行程上限（rad）—— 探针与迭代**都**计入
MAX_TRAVEL = 0.3
DESCENT_STEP_M = .004
DESCENT_MAX_STEPS = 32
#: 全流程超时（s）
TOTAL_TIMEOUT = 20.0
#: 目标连续丢失多少帧后中止
LOST_LIMIT = 3
#: 误差连续多少次不下降（余量 0.5 px）后中止
NO_IMPROVE_LIMIT = 3
IMPROVE_MARGIN = 0.5
#: 雅可比幅值下限（px/rad）：低于它说明探针几乎没测到位移，伺服无意义
MIN_J = 1.0

#: 夹爪闭合增益（与 `ArmWebManager.gripper("close")` 一致）
GRIP_KP = 8.0
GRIP_KD = 0.5


# ---------------------------------------------------------------------------
# 参数（仿真场景）
# ---------------------------------------------------------------------------
IMAGE_W, IMAGE_H = 640, 480
#: 虚拟相机在工具系 +Z 前方多远（m）
CAM_DIST = 0.35
#: 虚拟相机焦距（px）
FOCAL = 600.0
#: 虚拟物点在参考位姿下的像素偏移（相对画面中心）—— 让伺服「有活干」
OBJ_OFFSET = (60.0, -45.0)
#: 线性兜底模型的像素增益（px/rad）。
#: 取 600 而不是「焦距 × 距离 ≈ 210」是为了让 100 px 级的初始误差能在
#: `MAX_TRAVEL = 0.3 rad` 的行程上限内解完（210 px/rad 时 60 px 就要 0.29 rad）。
LINEAR_PX_PER_RAD = 600.0
#: 合成方块边长（px）
SYNTH_SIZE = 40


# ---------------------------------------------------------------------------
# 像素源
# ---------------------------------------------------------------------------
class PixelSource:
    """
    像素源抽象：把「真机相机」与「仿真场景」统一成同一套调用。

    * `read()` → `(ok, frame)`：取一帧 BGR（**阻塞**，调用方负责丢线程）
    * `snapshot(...)` → `(det, (w, h))`：取一帧并跑检测

    `det is None` 表示**连帧都没取到**（设备问题），与 `found=False`
    「取到了但没目标」（场景问题）必须区分 —— 前者要报相机，后者要报阈值。
    """

    kind = "?"

    def read(self):  # pragma: no cover - 抽象方法
        raise NotImplementedError

    def snapshot(self, hsv_range, min_area=DEFAULT_MIN_AREA,
                 morph_ksize=DEFAULT_MORPH_KSIZE):
        ok, frame = self.read()
        size = self._size_of(frame)
        if not ok or frame is None:
            return None, size
        return detect_target(frame, hsv_range, min_area, morph_ksize), size

    @staticmethod
    def _size_of(frame):
        shape = getattr(frame, "shape", None)
        if frame is None or shape is None:
            return (IMAGE_W, IMAGE_H)
        return (int(shape[1]), int(shape[0]))


class CameraPixelSource(PixelSource):
    """
    真机相机像素源：包一层 `ArmWebManager.read_frame`。

    ⚠️ `warmup=1`：先丢掉一帧陈旧图像再取 —— 相机驱动里往往还压着上一帧，
       不丢的话「动完关节立刻取帧」很可能拿到**微动之前**的画面，
       探针测出的 `dpx` 就成了 0，J 整列失真。
    """

    def __init__(self, read_fn, kind="wrist", warmup=1):
        self._read_fn = read_fn
        self.kind = str(kind)
        self.warmup = int(warmup)
        self.frames = 0

    def read(self):
        try:
            ok, frame = self._read_fn()
        except Exception:  # noqa: BLE001 - 相机断线/占用一律当取帧失败
            return False, None
        if ok and frame is not None:
            self.frames += 1
        return bool(ok and frame is not None), frame


class SyntheticScene(PixelSource):
    """
    仿真像素源：把 `SimArm` 的关节角投影成虚拟像素（**无相机、无图像传感器**）。

    两条路径
    --------
    * `"fk"`：`CartesianSolver` 正解出工具位姿 → 虚拟针孔相机（相机系 = 工具系，
      沿工具 Z 前移 `CAM_DIST`）→ 把固定在世界里的物点投影成像素。
      构造时用数值微分检查像素雅可比是否**秩满 2 且幅值可用**。
    * `"linear"`：内置线性模型（ID1 → +x、ID2 → +y，各 `LINEAR_PX_PER_RAD`），
       其余关节不动。FK 不可用时保底（URDF 缺失 / BLAS 不在
       PATH / 映射不可解 / 雅可比退化），保证离线环境也能验证闭环逻辑。
    * `"auto"`：先试 `"fk"`，失败退回 `"linear"`，原因写在 `note` 里并进伺服日志。

    ⚠️ 物点固定在**世界里**，相机随机械臂动 —— 所以读帧纯粹是
       「当前关节角 → 投影」，不需要任何物理仿真。
    """

    kind = "sim"

    def __init__(self, arm, model="auto", sign=None, m0=None, ids=None,
                 cam_dist=CAM_DIST, focal=FOCAL, width=IMAGE_W,
                 height=IMAGE_H, obj_offset=OBJ_OFFSET):
        self.arm = arm
        self.model = str(model or "auto").strip().lower()
        self.ids = [int(m) for m in (ids or SERVO_IDS)]
        self.sign = {int(m): float((sign or {}).get(m, 1.0)) for m in self.ids}
        self.m0 = {int(m): float((m0 or {}).get(m, 0.0)) for m in self.ids}
        self.cam_dist = float(cam_dist)
        self.focal = float(focal)
        self.width = int(width)
        self.height = int(height)
        self.obj_offset = (float(obj_offset[0]), float(obj_offset[1]))

        #: 实际生效的模型（"fk" / "linear"）与说明（写进伺服日志）
        self.mode = ""
        self.note = ""
        #: FK 路径下参考位姿处的像素雅可比（仅用于说明/自检，伺服仍走实测探针）
        self.jac = None
        self._solver = None
        self._p_obj = None
        self._lin_m0 = None
        self._hsv = None            # 最近一次 snapshot 的阈值（决定合成方块颜色）
        self._setup()

    # ------------------------------------------------------------ 构造
    @property
    def solver(self):
        """FK 路径下的逆解器（`linear` 兜底时为 None）—— 下降动作可直接复用"""
        return self._solver

    def _setup(self):
        if self.model in ("auto", "fk"):
            why = self._setup_fk()
            if not why:
                self.mode = "fk"
                self.note = "仿真成像：URDF FK → 虚拟针孔相机（参考位姿雅可比秩 2）"
                return
            self.note = "FK 仿真不可用（{}），退回内置线性像素模型".format(why)
        else:
            self.note = "仿真成像：内置线性像素模型（ID1→x / ID2→y）"
        self.mode = "linear"
        self._setup_linear()

    def _setup_linear(self):
        m0 = {}
        for mid in self.ids:
            v = self._read_motor(mid)
            m0[int(mid)] = 0.0 if v is None else float(v)
        self._lin_m0 = m0
        self.jac = None

    def _setup_fk(self):
        """尝试建立 FK 虚拟相机；返回空字符串表示成功，否则返回失败原因"""
        if not CV2_AVAILABLE:
            return "未安装 opencv-python/numpy"
        try:
            from arm_control.teleop_cartesian import CartesianSolver, blas_path_ok
        except Exception as exc:  # noqa: BLE001
            return "逆解模块不可用：{}: {}".format(type(exc).__name__, exc)
        # BLAS 不在 PATH 时 np.linalg.* 会让进程**硬崩**（0xC0000409），
        # 连异常都抛不出来 —— 只能在动手之前看 PATH 判断。
        if not blas_path_ok():
            return "BLAS 不在 PATH"
        solver = CartesianSolver(use_numpy=True)
        if not solver.available:
            return solver.load_error or "逆解不可用"
        q0 = self._read_q()
        if q0 is None:
            return "关节无反馈/无目标，无法定位"
        try:
            pc, Rc = self._cam_pose(solver, q0)
            p_obj = np.asarray(pc, float) + np.asarray(Rc, float) @ np.array(
                [self.obj_offset[0] * self.cam_dist / self.focal,
                 self.obj_offset[1] * self.cam_dist / self.focal,
                 self.cam_dist])
            if self._project(solver, q0, p_obj) is None:
                return "参考位姿下物点落在相机后方"
            J = self._numeric_jacobian(solver, q0, p_obj)
        except Exception as exc:  # noqa: BLE001
            return "FK 投影失败：{}: {}".format(type(exc).__name__, exc)
        if J is None:
            return "数值微分失败"
        if int(np.linalg.matrix_rank(J, tol=MIN_J)) < 2:
            return "参考位姿下像素雅可比秩不足 2"
        if float(np.abs(J).max()) < MIN_J:
            return "像素雅可比幅值过小（{:.3f} px/rad）".format(float(np.abs(J).max()))
        self._solver = solver
        self._p_obj = p_obj
        self.jac = J
        return ""

    # ------------------------------------------------------------ 关节读取
    def _read_motor(self, mid):
        """取某关节的电机读数（反馈优先 → 目标 → None）"""
        arm = self.arm
        if arm is None:
            return None
        try:
            f = (arm.get_feedback() or {}).get(int(mid)) or {}
        except Exception:  # noqa: BLE001
            return None
        v = f.get("position_rad")
        if v is not None:
            return float(v)
        try:
            t = arm.get_target(int(mid))
        except Exception:  # noqa: BLE001
            return None
        return None if t is None else float(t)

    def _read_q(self):
        """电机读数 → URDF 关节角 `q = sign × (m − m0)`；任一关节缺失返回 None"""
        out = {}
        for mid in self.ids:
            m = self._read_motor(mid)
            if m is None:
                return None
            out[int(mid)] = self.sign[int(mid)] * (m - self.m0[int(mid)])
        return out

    # ------------------------------------------------------------ FK 路径
    def _cam_pose(self, solver, q):
        """相机位姿：工具系沿 +Z 前移 cam_dist（相机看向工具 Z 方向）"""
        p, R = solver.fk(q)
        p = np.asarray(p, float)
        R = np.asarray(R, float)
        return p + R @ np.array([0.0, 0.0, self.cam_dist]), R

    def _project(self, solver, q, p_obj):
        """世界物点 → 像素；落在相机后方或画面外返回 None"""
        pc, Rc = self._cam_pose(solver, q)
        v = Rc.T @ (np.asarray(p_obj, float) - pc)
        if float(v[2]) <= 1e-3:
            return None
        cx = self.width / 2.0 + self.focal * float(v[0]) / float(v[2])
        cy = self.height / 2.0 + self.focal * float(v[1]) / float(v[2])
        if not (-SYNTH_SIZE <= cx <= self.width + SYNTH_SIZE
                and -SYNTH_SIZE <= cy <= self.height + SYNTH_SIZE):
            return None
        return (cx, cy)

    def _numeric_jacobian(self, solver, q, p_obj, eps=PROBE_DQ):
        px0 = self._project(solver, q, p_obj)
        if px0 is None:
            return None
        J = np.zeros((2, len(self.ids)), dtype=float)
        for k, mid in enumerate(self.ids):
            qp = dict(q)
            qp[int(mid)] = float(q[int(mid)]) + eps
            p = self._project(solver, qp, p_obj)
            if p is None:
                return None
            J[0, k] = (p[0] - px0[0]) / eps
            J[1, k] = (p[1] - px0[1]) / eps
        return J

    # ------------------------------------------------------------ 读取
    def _pixel(self):
        """当前目标像素位置；不可用返回 None"""
        if self.mode == "fk":
            q = self._read_q()
            if q is None:
                return None
            return self._project(self._solver, q, self._p_obj)
        m1 = self._read_motor(self.ids[0])
        m2 = self._read_motor(self.ids[1])
        if m1 is None or m2 is None:
            return None
        cx = (self.width / 2.0 + self.obj_offset[0]
              + LINEAR_PX_PER_RAD * (m1 - self._lin_m0[self.ids[0]]))
        cy = (self.height / 2.0 + self.obj_offset[1]
              + LINEAR_PX_PER_RAD * (m2 - self._lin_m0[self.ids[1]]))
        return (cx, cy)

    def _mid_bgr(self, hsv_range):
        """
        取阈值区间的中点色 → BGR，用来画合成方块。

        ⚠️ 画「区间中点色」意味着**仿真里必然能检出**（真实光照下完全可能检不出）。
           这是刻意的：仿真只验证闭环逻辑，成像问题必须真机确认。
        """
        rng = list(hsv_range or [])
        if not rng:
            return None
        try:
            lo, hi = rng[0]
            h = (int(lo[0]) + int(hi[0])) // 2
            s = (int(lo[1]) + int(hi[1])) // 2
            v = (int(lo[2]) + int(hi[2])) // 2
        except Exception:  # noqa: BLE001
            return None
        bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    def read(self):
        """合成一帧：深灰背景 + 目标方块（用最近一次 snapshot 的阈值着色）"""
        if not CV2_AVAILABLE:
            return False, None
        px = self._pixel()
        if px is None:
            return False, None
        bgr = self._mid_bgr(self._hsv or COLOR_PRESETS["red"])
        if bgr is None:
            return False, None
        img = np.full((self.height, self.width, 3), 40, np.uint8)
        x, y = int(round(px[0])), int(round(px[1]))
        half = SYNTH_SIZE // 2
        cv2.rectangle(img, (x - half, y - half), (x + half - 1, y + half - 1),
                      bgr, -1)
        return True, img

    def snapshot(self, hsv_range, min_area=DEFAULT_MIN_AREA,
                 morph_ksize=DEFAULT_MORPH_KSIZE):
        self._hsv = hsv_range
        return super().snapshot(hsv_range, min_area, morph_ksize)


# ---------------------------------------------------------------------------
# 伺服闭环
# ---------------------------------------------------------------------------
class GraspRunner:
    """
    一次「对准 → 下降 → 合爪」的完整流程。

    时序
    ----
    闸门自检 → 首帧检测（**没找到就中止，绝不能把「没找到」当成已对准**）
    → 探针（每关节 +PROBE_DQ 再回原位，两段都计入行程）→ 实测 J → 迭代 dq
    →（|e|<8 px 连续 2 帧即收敛）→ 按笛卡尔轴小幅下降 → 合爪

    中止条件（任一命中立即停手）
    ---------------------------
    目标丢失 > 3 帧、误差连续 3 次不降、预测步长越过软限位、单关节累计行程
    超 0.3 rad、迭代超 25 轮、总超时 20 s、外部中止（急停 / 失能 / 断开 / 停止）。

    ⚠️ 本类**不做**安全闸门的最终裁决：它只按注入的回调下发目标，真正的限幅
       永远是 `SafetyLimiter`（与手动操作同一套）。`app.grab()` 负责
       「已使能 / 二次确认 / 互斥 / 异常冻结 / 日志落库」。
    """

    def __init__(self, arm, pixel_source, set_joint, log=None, abort=None,
                 close_gripper=None, solver=None, sign=None, m0=None,
                 ids=None, settle=SETTLE_S):
        """
        Args:
            arm: 具备 `get_feedback/get_target/limiter/is_enabled` 的对象
            pixel_source: `PixelSource`
            set_joint: **异步**回调 `(mid, pos)`，把目标下发到机械臂
            log: **异步**回调 `(level, msg)`；None 表示不记录
            abort: **同步**回调 `()`；返回 True 表示外部要求中止
            close_gripper: **异步**回调 `()`，闭合夹爪（None 表示不合）
            solver: `CartesianSolver`（下降用）；None 表示跳过下降
            sign/m0: 电机读数 ↔ URDF 关节角的映射（下降用）
            ids: 参与伺服的关节（默认 ID1~ID5，**不含夹爪**）
        """
        self.arm = arm
        self.src = pixel_source
        self.set_joint = set_joint
        self.log = log
        self.abort = abort
        self.close_gripper = close_gripper
        self.solver = solver
        self.ids = [int(m) for m in (ids or SERVO_IDS)]
        self.sign = {int(m): float((sign or {}).get(m, 1.0)) for m in self.ids}
        self.m0 = {int(m): float((m0 or {}).get(m, 0.0)) for m in self.ids}
        self.settle = float(settle)
        self.logs = []

    # ------------------------------------------------------------ 工具
    def _result(self, **kw):
        out = {"ok": False, "reason": "", "rounds": 0, "err_px": None,
               "converged": False, "descended_m": 0.0, "closed": False, "close_commanded": False,
               "travel": {}, "jac": None, "log": list(self.logs), "ms": 0}
        out.update(kw)
        return out

    async def _say(self, msg, level="info"):
        self.logs.append(msg)
        if self.log is not None:
            try:
                await self.log(level, msg)
            except Exception:  # noqa: BLE001 - 日志失败绝不能影响安全流程
                pass

    def _stop_reason(self):
        """外部中止 / 失能检查 → 非空表示必须立刻停手"""
        if self.abort is not None:
            try:
                if self.abort():
                    return "收到中止请求（急停/失能/断开/停止）"
            except Exception as exc:  # noqa: BLE001
                return "中止检查异常：{}".format(exc)
        if self.arm is None:
            return "机械臂对象已不存在（可能已断开）"
        if not getattr(self.arm, "is_enabled", False):
            return "机械臂已失能"
        return ""

    async def _frame(self, hsv_range, min_area, morph):
        return await asyncio.to_thread(self.src.snapshot, hsv_range, min_area,
                                       morph)

    @staticmethod
    def _jac_list(J):
        return [[round(float(v), 2) for v in row] for row in J]

    # ------------------------------------------------------------ 探针
    async def _probe(self, det, travel, hsv_range, min_area, morph, t0, timeout):
        """
        逐关节微动 + 回原位，实测像素位移。

        **两段（去 + 回）都计入单关节行程**，否则来回跑 25 轮后累计行程会失控。
        回原位后重新取参考质心：机械臂在回程里可能没完全回到原位（限速/摩擦），
        用回程后的实测位置当下一轮参考更不容易累积偏差。
        """
        probes = []
        ref = (float(det["cx"]), float(det["cy"]))
        for mid in self.ids:
            why = self._stop_reason()
            if why:
                return probes, why
            if time.perf_counter() - t0 > float(timeout):
                return probes, "探针阶段已超过总超时 {:.1f}s".format(timeout)
            if travel[mid] + 2.0 * PROBE_DQ > MAX_TRAVEL:
                return probes, "ID{} 的探针行程将超过 {:.2f} rad 上限".format(
                    mid, MAX_TRAVEL)
            try:
                base = self.arm.get_target(mid)
            except Exception as exc:  # noqa: BLE001
                return probes, "读取 ID{} 目标失败：{}".format(mid, exc)
            if base is None:
                await self._say("ID{} 无目标基准，跳过探针（该通道 J 记为 0）".format(mid),
                                "warn")
                continue
            base = float(base)

            await self.set_joint(mid, base + PROBE_DQ)
            travel[mid] += PROBE_DQ
            await asyncio.sleep(self.settle)
            det_a, _ = await self._frame(hsv_range, min_area, morph)

            await self.set_joint(mid, base)
            travel[mid] += PROBE_DQ
            await asyncio.sleep(self.settle)
            det_b, _ = await self._frame(hsv_range, min_area, morph)

            if det_b is not None and det_b.get("found"):
                ref = (float(det_b["cx"]), float(det_b["cy"]))
            if det_a is None or not det_a.get("found"):
                await self._say("ID{} 探针期间目标丢失，该通道按 0 计入 J".format(mid),
                                "warn")
                continue
            dpx = (det_a["cx"] - ref[0], det_a["cy"] - ref[1])
            probes.append({"dq": {int(mid): PROBE_DQ}, "dpx": dpx})
            await self._say("探针 ID{} {:+.3f} rad → 像素位移 ({:+.1f}, {:+.1f})"
                            .format(mid, PROBE_DQ, dpx[0], dpx[1]))
        return probes, ""

    # ------------------------------------------------------------ 下降
    def _descent_state(self):
        fresh = getattr(self.arm, "fresh_positions", None)
        fb = self.arm.get_feedback() or {}
        measured = (fresh(self.ids) if fresh else
                    {m: (fb.get(m) or {}).get("position_rad") for m in self.ids})
        q = {}
        for mid in self.ids:
            m = measured.get(mid)
            if m is None or not math.isfinite(m):
                raise ValueError("ID{} 无有效反馈，不能验证下降".format(mid))
            q[mid] = self.sign[mid] * (float(m) - self.m0[mid])
        pos, _ = self.solver.fk(q)
        pos = np.asarray(pos, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError("下降末端位置反馈无效")
        return measured, q, pos

    async def _descend(self, distance_m, travel, t0, timeout):
        """Reach the measured height with bounded, checked Cartesian steps."""
        solver = self.solver
        if solver is None or not getattr(solver, "available", False):
            return 0.0, "逆解不可用，跳过下降"
        if not math.isfinite(distance_m) or not 0 < distance_m <= DESCENT_STEP_M * DESCENT_MAX_STEPS:
            return 0.0, "下降距离超出本次动作预算"
        deadline = t0 + float(timeout)
        lateral_limit = max(.001, .10 * distance_m)
        overshoot_limit = max(.0007, .10 * distance_m)
        descended = 0.0

        def stop_reason():
            return self._stop_reason() or ("下降超过总超时" if time.perf_counter() >= deadline else "")

        why = stop_reason()
        if why:
            return descended, why

        try:
            measured, q, pos = self._descent_state()
            origin = pos.copy()
            for _ in range(DESCENT_MAX_STEPS):
                why = stop_reason()
                if why:
                    return descended, why
                remaining = distance_m - descended
                if remaining <= min(.0007, .10 * distance_m):
                    return checked_descent(origin, pos, distance_m), ""
                dp = np.r_[origin[:2] - pos[:2], -min(DESCENT_STEP_M, remaining)]
                dq, info = solver.step(q, dp, 0.0, 0.0, dt=1.0)
                if not info.get("ok") or not dq:
                    return descended, "下降逆解未出解：{}".format(info.get("reason") or "无有效增量")
                if info.get("clamped_pos"):
                    return descended, "下降目标超出工作空间盒，已中止"
                estimated, _ = solver.fk({mid: q[mid] + dq.get(mid, 0.) for mid in self.ids})
                predicted = float(pos[2] - estimated[2])
                if not np.all(np.isfinite(estimated)) or predicted < min(.0001, .2 * remaining):
                    return descended, "[DESCENT_NOT_REACHED] 预检未得到足够的向下位移"
                if (np.linalg.norm(estimated[:2] - origin[:2]) > lateral_limit
                        or origin[2] - estimated[2] > distance_m + overshoot_limit):
                    return descended, "下降预检超出垂直路径容差，已中止"

                targets = {}
                for mid in self.ids:
                    old = self.arm.get_target(mid)
                    if old is None or not math.isfinite(old) or abs(old - measured[mid]) > .02:
                        return descended, "ID{} 下降前目标与实测未对齐".format(mid)
                    target = measured[mid] + self.sign[mid] * dq.get(mid, 0.)
                    lim = self.arm.limiter.limit_of(mid)
                    moved = max(abs(target - old), abs(target - measured[mid]))
                    if travel[mid] + moved > MAX_TRAVEL:
                        return descended, "ID{} 下降累计行程超过限制".format(mid)
                    if not lim.pos_min <= target <= lim.pos_max:
                        return descended, "ID{} 下降目标越过软限位".format(mid)
                    targets[mid] = (target, moved)
                for mid, (target, moved) in targets.items():
                    why = stop_reason()
                    if why:
                        return descended, why
                    await self.set_joint(mid, target)
                    travel[mid] += moved

                settle_until = min(deadline, time.perf_counter() + max(self.settle, .4))
                while time.perf_counter() < settle_until:
                    why = stop_reason()
                    if why:
                        return descended, why
                    await asyncio.sleep(min(.025, max(0., settle_until - time.perf_counter())))
                why = stop_reason()
                if why:
                    return descended, why
                measured, q, new_pos = self._descent_state()
                descended = max(0., float(origin[2] - new_pos[2]))
                if (np.linalg.norm(new_pos[:2] - origin[:2]) > lateral_limit
                        or descended > distance_m + overshoot_limit):
                    return descended, "实测超出垂直下降路径，禁止合爪"
                if pos[2] - new_pos[2] < .25 * predicted:
                    return descended, "[DESCENT_NOT_REACHED] 实测未取得本段下降进展，禁止合爪"
                pos = new_pos
            return descended, "[DESCENT_NOT_REACHED] 已用完下降分段预算，禁止合爪"
        except (ValueError, RuntimeError) as exc:
            return descended, str(exc)

    # ------------------------------------------------------------ 主流程
    async def run(self, hsv_range, min_area=DEFAULT_MIN_AREA,
                  morph_ksize=DEFAULT_MORPH_KSIZE, aim=None, descend_m=0.0,
                  close=True, tol_px=TOL_PX, max_rounds=MAX_ROUNDS,
                  timeout=TOTAL_TIMEOUT):
        t0 = time.perf_counter()
        travel = {int(m): 0.0 for m in self.ids}

        def _elapsed():
            return time.perf_counter() - t0

        def _out():
            return {m: round(v, 4) for m, v in sorted(travel.items())}

        def _ms():
            return int((time.perf_counter() - t0) * 1000)

        # ---- 闸门自检 ----
        why = self._stop_reason()
        if why:
            return self._result(reason="未开始：{}".format(why), travel=_out(), ms=_ms())
        if self.src is None:
            return self._result(reason="未开始：没有像素源", travel=_out(), ms=_ms())
        await self._say("起点：{}；伺服关节 {}".format(
            getattr(self.src, "note", "") or "真机相机",
            "/".join("ID{}".format(m) for m in self.ids)))

        # ---- 首帧：没找到目标就绝不能往下走 ----
        det, size = await self._frame(hsv_range, min_area, morph_ksize)
        if det is None:
            return self._result(reason="取帧失败（读不到图像）", travel=_out(), ms=_ms())
        if not det.get("found"):
            return self._result(
                reason="首帧未检出目标：不能把「没找到」当成「已对准」，已中止",
                travel=_out(), ms=_ms())
        aim = ((size[0] / 2.0, size[1] / 2.0) if aim is None
               else (float(aim[0]), float(aim[1])))
        e0 = pixel_error(det, aim)
        await self._say("首帧目标 ({:.0f},{:.0f})，对准点 ({:.0f},{:.0f})，初始误差 {:.1f} px"
                        .format(det["cx"], det["cy"], aim[0], aim[1], error_norm(e0)))

        # ---- 探针：实测图像雅可比 ----
        probes, why = await self._probe(det, travel, hsv_range, min_area,
                                        morph_ksize, t0, timeout)
        if why:
            return self._result(reason=why, err_px=round(error_norm(e0), 2),
                                travel=_out(), ms=_ms())
        J = estimate_jacobian(probes, self.ids)
        jac = self._jac_list(J)
        if not np.all(np.isfinite(J)) or float(np.abs(J).max()) < MIN_J:
            return self._result(
                reason="探针几乎测不到像素位移（|J|max={:.2f} px/rad < {:.0f}），"
                       "伺服无意义".format(float(np.abs(J).max()), MIN_J),
                err_px=round(error_norm(e0), 2), travel=_out(), jac=jac, ms=_ms())
        if int(np.linalg.matrix_rank(J, tol=MIN_J)) < 2:
            return self._result(
                reason="图像雅可比秩不足 2：当前位形下目标对关节不敏感，请换个姿态再试",
                err_px=round(error_norm(e0), 2), travel=_out(), jac=jac, ms=_ms())
        await self._say("图像雅可比（px/rad，列=ID{}）：{}".format(
            "/".join(str(m) for m in self.ids), jac))
        await self._say("探针后行程：{}".format(
            " ".join("ID{}={:.3f}".format(m, travel[m]) for m in self.ids)))

        # ---- 迭代逼近 ----
        rounds, converged, hits, lost = 0, False, 0, 0
        best_n, no_improve, last_n = None, 0, None
        while rounds < int(max_rounds):
            if _elapsed() > float(timeout):
                return self._result(reason="总超时 {:.1f}s，已中止".format(timeout),
                                    rounds=rounds, err_px=None, travel=_out(),
                                    jac=jac, ms=_ms())
            why = self._stop_reason()
            if why:
                return self._result(reason=why, rounds=rounds,
                                    err_px=None if last_n is None else round(last_n, 2),
                                    travel=_out(), jac=jac, ms=_ms())

            det, _s = await self._frame(hsv_range, min_area, morph_ksize)
            if det is None:
                return self._result(reason="取帧失败（读不到图像）", rounds=rounds,
                                    travel=_out(), jac=jac, ms=_ms())
            if not det.get("found"):
                lost += 1
                await self._say("第 {} 轮：目标丢失（{}/{}）".format(
                    rounds + 1, lost, LOST_LIMIT), "warn")
                rounds += 1
                if lost >= LOST_LIMIT:
                    return self._result(
                        reason="目标连续丢失 {} 帧，已中止（**不是已对准**）".format(lost),
                        rounds=rounds, travel=_out(), jac=jac, ms=_ms())
                await asyncio.sleep(self.settle)
                continue
            lost = 0

            e = pixel_error(det, aim)
            n = error_norm(e)
            last_n = n
            if n < float(tol_px):
                hits += 1
                rounds += 1
                await self._say("第 {} 轮：误差 {:.1f} px < {:.0f} px（达标 {}/{}）"
                                .format(rounds, n, tol_px, hits, CONVERGE_FRAMES))
                if hits >= CONVERGE_FRAMES:
                    converged = True
                    break
                await asyncio.sleep(self.settle)
                continue
            hits = 0

            if best_n is None or n < best_n - IMPROVE_MARGIN:
                best_n, no_improve = n, 0
            else:
                no_improve += 1
                if no_improve >= NO_IMPROVE_LIMIT:
                    return self._result(
                        reason="误差连续 {} 次不下降（当前 {:.1f} px），已中止"
                               .format(no_improve, n),
                        rounds=rounds, err_px=round(n, 2), travel=_out(),
                        jac=jac, ms=_ms())

            dq, info = solve_step(J, e, lam=LAM, max_dq=MAX_DQ, max_px=MAX_PX,
                                  ids=self.ids)
            if dq is None:
                return self._result(
                    reason="步长解算失败：{}".format(info.get("reason") or "未知"),
                    rounds=rounds, err_px=round(n, 2), travel=_out(),
                    jac=jac, ms=_ms())

            step = {}
            for k, mid in enumerate(self.ids):
                d = float(dq[k])
                if abs(d) < 1e-9:
                    continue
                cur = self.arm.get_target(mid)
                if cur is None:
                    return self._result(reason="ID{} 无目标基准".format(mid),
                                        rounds=rounds, travel=_out(), jac=jac, ms=_ms())
                step[mid] = (float(cur), d)
            if not step:
                return self._result(
                    reason="本步解出的增量≈0（目标对关节不敏感），已中止",
                    rounds=rounds, err_px=round(n, 2), travel=_out(), jac=jac, ms=_ms())
            for mid, (cur, d) in sorted(step.items()):
                lim = self.arm.limiter.limit_of(mid)
                nt = cur + d
                if nt < float(lim.pos_min) - 1e-9 or nt > float(lim.pos_max) + 1e-9:
                    return self._result(
                        reason="ID{} 下一步会越过软限位（{:.3f} ∉ [{:.3f},{:.3f}]），"
                               "已中止".format(mid, nt, lim.pos_min, lim.pos_max),
                        rounds=rounds, err_px=round(n, 2), travel=_out(),
                        jac=jac, ms=_ms())
                if travel[mid] + abs(d) > MAX_TRAVEL:
                    return self._result(
                        reason="ID{} 累计行程将超过 {:.2f} rad，已中止".format(
                            mid, MAX_TRAVEL),
                        rounds=rounds, err_px=round(n, 2), travel=_out(),
                        jac=jac, ms=_ms())

            rounds += 1
            await self._say("第 {} 轮：误差 {:.1f} px → 步长 {}（预测 {:} px）".format(
                rounds, n,
                " ".join("ID{}{:+.3f}".format(m, d) for m, (_c, d) in sorted(step.items())),
                info.get("pred_px")))
            for mid, (cur, d) in sorted(step.items()):
                await self.set_joint(mid, cur + d)
                travel[mid] += abs(d)
            await asyncio.sleep(self.settle)

        if not converged:
            return self._result(
                reason="迭代 {} 轮未收敛（残余 {} px）".format(
                    rounds, "NA" if last_n is None else round(last_n, 1)),
                rounds=rounds, err_px=None if last_n is None else round(last_n, 2),
                travel=_out(), jac=jac, ms=_ms())

        det_c, _s = await self._frame(hsv_range, min_area, morph_ksize)
        e_final = pixel_error(det_c, aim) if det_c else None
        err_final = error_norm(e_final)
        if (not det_c or not det_c.get("found") or err_final is None
                or not math.isfinite(err_final) or err_final >= float(tol_px)):
            return self._result(reason="最终图像未确认对准，已取消下降和合爪",
                                rounds=rounds, travel=_out(), jac=jac, ms=_ms())
        await self._say("已对准：{} 轮，残余 {} px，行程 {}".format(
            rounds, "NA" if err_final is None else round(err_final, 2),
            " ".join("ID{}={:.3f}".format(m, travel[m]) for m in self.ids)))
        base = dict(rounds=rounds, converged=True,
                    err_px=None if err_final is None else round(err_final, 2),
                    travel=_out(), jac=jac)

        # ---- 下降 ----
        descended = 0.0
        if float(descend_m) > 0:
            descended, why = await self._descend(float(descend_m), travel, t0, timeout)
            base["travel"] = _out()
            if why:
                return self._result(ok=False, reason="已对准但下降中止：{}".format(why),
                                    descended_m=round(descended, 4), ms=_ms(), **base)
            await self._say("已下降 {:.4f} m".format(descended))

        # ---- 合爪 ----
        close_commanded = False
        if close:
            why = self._stop_reason() or ("已超过总超时" if time.perf_counter() >= t0 + timeout else "")
            if why:
                return self._result(reason="已对准但合爪前被中止：{}".format(why),
                                    descended_m=round(descended, 4), ms=_ms(), **base)
            if self.close_gripper is None:
                return self._result(reason="已对准但未提供合爪回调", ms=_ms(), **base)
            try:
                await self.close_gripper()
                close_commanded = True
                await self._say("已提交合爪目标，实际夹爪状态需另行确认")
            except Exception as exc:  # noqa: BLE001
                return self._result(reason="合爪失败：{}: {}".format(
                    type(exc).__name__, exc), descended_m=round(descended, 4),
                    ms=_ms(), **base)

        return self._result(ok=True, reason="合爪目标已提交" if close_commanded else "完成",
                            descended_m=round(descended, 4), close_commanded=close_commanded,
                            closed=None if close_commanded else False, ms=_ms(), **base)


def checked_descent(before, after, requested):
    """Refuse closure if measured contact height or lateral alignment is unknown."""
    delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if delta.shape != (3,) or not np.all(np.isfinite(delta)) or not math.isfinite(requested) or requested <= 0:
        raise ValueError("[DESCENT_NOT_REACHED] 无有效下降测量")
    distance = -float(delta[2])
    dz_tolerance = max(.0007, .10 * requested)
    if distance <= 0 or abs(distance - requested) > dz_tolerance:
        raise ValueError(f"[DESCENT_NOT_REACHED] 实测下降 {distance:.4f} m，目标 {requested:.4f} m；禁止合爪")
    if np.linalg.norm(delta[:2]) > max(.001, .10 * requested):
        raise ValueError("[DESCENT_LATERAL] 实测横向偏移超差；禁止合爪")
    return distance


__all__ = ["CameraPixelSource", "GraspRunner", "PixelSource", "SyntheticScene"]
