# -*- coding: utf-8 -*-
"""
无标定视觉抓取 —— 目标检测 + 图像空间闭环（纯函数，可离线自检）

为什么不做绝对标定
------------------
「像素 → 笛卡尔 → 逆解」需要手眼标定（相机内参 + 机械臂外参），本项目尚未做。
所以这里只负责两件事，把标定换成**在线估计的图像雅可比**：

    J ≈ Δ像素 / Δ关节          # 对每个通道做一次小探针（微动）实测得到
    dq = -(JᵀJ + λI)⁻¹ Jᵀ e     # 阻尼最小二乘，闭式解，不需要标定

探针实测出来的 J **自带正确的符号** —— 微动方向与像素位移方向的真实几何关系被
直接测出来了，正好绕过「自研臂关节方向映射尚未实机核对」这一不确定性。

分工
----
* 本模块：**纯函数**，不碰硬件、不碰网络、不碰 SafetyLimiter。
* 闭环循环（探针、迭代、超时、中止）在调用方（`arm_web` 的伺服流程）里，
  所有关节增量都必须走同一套 `SafetyLimiter`。

用法::

    python -m arm_control.vision --selftest      # 合成帧离线自检（不出网、不动机械臂）
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import deque

try:
    import cv2
    import numpy as np

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover - 取决于环境
    cv2 = None
    np = None
    CV2_AVAILABLE = False


# ---------------------------------------------------------------------------
# 颜色阈值
# ---------------------------------------------------------------------------
#: 常用目标颜色的 HSV 区间（OpenCV 口径：H 0..179、S/V 0..255）
#: ⚠️ 红色在 H 轴上跨 0 环绕（既有 175~179 也有 0~10），**必须两段**，
#:    只写一段会漏掉一半红色物体（这个坑在自检里有专门用例）。
COLOR_PRESETS = {
    "red": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (179, 255, 255))],
    "orange": [((11, 90, 70), (22, 255, 255))],
    "yellow": [((23, 90, 70), (34, 255, 255))],
    "green": [((40, 70, 60), (85, 255, 255))],
    "blue": [((100, 80, 60), (130, 255, 255))],
}

DEFAULT_PRESET = "red"
DEFAULT_MIN_AREA = 200      # 小于这个面积的一律当噪声（像素²）
DEFAULT_MORPH_KSIZE = 5     # 开/闭运算核大小，去孤立噪点 + 补内部空洞


def normalize_range(hsv_range):
    """
    把「单区间」或「区间列表」统一成 `[(lo, hi), ...]`；非法输入返回 `[]`。

    lo / hi 均为 `(H, S, V)` 三元组。
    """
    if not hsv_range:
        return []
    rng = list(hsv_range)
    if len(rng) == 2 and all(isinstance(x, (tuple, list)) and len(x) == 3
                             for x in rng):
        return [((int(rng[0][0]), int(rng[0][1]), int(rng[0][2])),
                 (int(rng[1][0]), int(rng[1][1]), int(rng[1][2])))]
    out = []
    for item in rng:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            lo, hi = item
            if len(lo) == 3 and len(hi) == 3:
                out.append(((int(lo[0]), int(lo[1]), int(lo[2])),
                            (int(hi[0]), int(hi[1]), int(hi[2]))))
    return out


def make_range(h_min, h_max, s_min=90, s_max=255, v_min=70, v_max=255):
    """按显式数值构造单区间（返回区间列表，便于与 preset 统一处理）"""
    return [((int(h_min), int(s_min), int(v_min)),
             (int(h_max), int(s_max), int(v_max)))]


def build_range(preset=None, h_min=None, h_max=None, s_min=None, s_max=None,
                v_min=None, v_max=None):
    """按 preset 名或显式 HSV 数值构造区间列表（preset 优先，非法 preset 回落显式值）"""
    if preset:
        r = COLOR_PRESETS.get(str(preset).strip().lower())
        if r:
            return r
    return normalize_range(make_range(
        0 if h_min is None else h_min,
        179 if h_max is None else h_max,
        90 if s_min is None else s_min,
        255 if s_max is None else s_max,
        70 if v_min is None else v_min,
        255 if v_max is None else v_max))


# ---------------------------------------------------------------------------
# 检测
# ---------------------------------------------------------------------------
def hsv_mask(hsv_img, ranges, morph_ksize=DEFAULT_MORPH_KSIZE):
    """多段 HSV 阈值 → 二值掩膜（先开再闭：去孤立噪点、补目标内部空洞）"""
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv_img, np.array(lo, np.uint8), np.array(hi, np.uint8))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    if mask is None:
        mask = np.zeros(hsv_img.shape[:2], np.uint8)
    k = int(morph_ksize or 0)
    if k >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_target(frame_bgr, hsv_range, min_area=DEFAULT_MIN_AREA,
                  morph_ksize=DEFAULT_MORPH_KSIZE):
    """
    单帧目标检测（**纯函数，绝不调用任何运动接口**）。

    Returns:
        dict: `{found, cx, cy, area, bbox, mask}`；未找到时 `found=False`、
        `cx/cy/bbox/mask` 为 None、`area=0`。`bbox=(x, y, w, h)`。
    """
    empty = {"found": False, "cx": None, "cy": None, "area": 0.0,
             "bbox": None, "mask": None}
    if not CV2_AVAILABLE or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return dict(empty)
    ranges = normalize_range(hsv_range)
    if not ranges:
        return dict(empty)

    mask = hsv_mask(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV), ranges, morph_ksize)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return dict(empty)

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < float(min_area):
        return dict(empty)

    x, y, w, h = cv2.boundingRect(c)
    m = cv2.moments(c)
    if m["m00"] > 1e-6:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        # 退化情况（极细的线）质心会除零，退回外接框中心
        cx, cy = x + w / 2.0, y + h / 2.0
    return {"found": True, "cx": float(cx), "cy": float(cy), "area": area,
            "bbox": (int(x), int(y), int(w), int(h)), "mask": mask}


def image_center(frame_bgr):
    """图像中心（像素）—— 伺服默认把目标对到画面中心"""
    h, w = frame_bgr.shape[:2]
    return (w / 2.0, h / 2.0)


def pixel_error(det, target):
    """
    像素误差 `e = 当前质心 − 目标点`（x 向右为正、y 向下为正；单位像素）。

    ⚠️ 符号约定必须与 `solve_step` 一致：`solve_step` 解的是 `dq = -(JᵀJ+λI)⁻¹Jᵀe`，
       即让 `dpx = J·dq ≈ -e`；把 e 定义成「质心 − 目标」时，-e 正好是「指向目标」
       的方向，质心才会被拉向目标。若此处改成「目标 − 质心」，闭环会**发散**。

    未检到目标时返回 None（调用方必须据此中止，**不能拿 0 当「已对准」**）。
    """
    if not det or not det.get("found"):
        return None
    return (float(det["cx"]) - float(target[0]), float(det["cy"]) - float(target[1]))


def error_norm(e):
    """误差范数（像素）；e 为 None 时返回 None"""
    return None if e is None else float(math.hypot(e[0], e[1]))


def converged(det, target, tol_px=8.0):
    """
    单帧收敛判据 → `(是否收敛, 误差范数)`。

    「连续 2 帧达标」由伺服循环负责累计，这里只判当前帧。
    """
    n = error_norm(pixel_error(det, target))
    return bool(n is not None and n < float(tol_px)), n


# ---------------------------------------------------------------------------
# 图像雅可比与伺服步长
# ---------------------------------------------------------------------------
def estimate_jacobian(probes, ids):
    """
    由**探针实测**数据估计图像雅可比 J（2×n）。

    Args:
        probes: `[{"dq": {关节ID: 弧度增量}, "dpx": (dx, dy)}, ...]`
            每次探针只动一个关节，`dpx` 是该次微动引起的质心像素位移。
        ids: 参与伺服的关节 ID 序列（决定 J 的列顺序）

    Returns:
        `numpy.ndarray`，形状 (2, n)；未探到的通道整列为 0（该关节不动）。

    ⚠️ 只用实测位移，不做任何模型推导：微动方向与像素位移方向的符号关系由
       相机安装 + 机构几何真实决定，实测得到的 J 自带正确符号。
    """
    ids = list(ids)
    J = np.zeros((2, len(ids)), dtype=float)
    for k, mid in enumerate(ids):
        ratios = []
        for p in probes or []:
            dq = float((p.get("dq") or {}).get(mid, 0.0))
            if abs(dq) < 1e-9:
                continue
            dpx = p.get("dpx") or (0.0, 0.0)
            ratios.append((float(dpx[0]) / dq, float(dpx[1]) / dq))
        if ratios:
            J[0, k] = sum(r[0] for r in ratios) / len(ratios)
            J[1, k] = sum(r[1] for r in ratios) / len(ratios)
    return J


def solve_step(J, e, lam=0.05, max_dq=0.05, max_px=40.0, ids=None):
    """
    阻尼最小二乘求下一步关节增量：`dq = -(JᵀJ + λI)⁻¹ Jᵀ e`

    两级缩放**都必须有**，否则第一次迭代就可能大幅甩动：
      1. 单通道 `|dq| ≤ max_dq`（弧度）
      2. 预测像素位移 `|J·dq| ≤ max_px`

    Returns:
        `(dq_list, info)`；无解时 `dq_list=None`。`info` 含 `ok/reason/scale_dq/
        scale_px/pred_px`，可直接打进日志用于排查「为什么这一步没动」。
    """
    ids = list(range(np.shape(J)[1])) if ids is None else list(ids)
    J = np.asarray(J, dtype=float)
    e = np.asarray(e, dtype=float)
    if J.ndim != 2 or J.size == 0 or e.shape != (2,) or not np.all(np.isfinite(e)):
        return None, {"ok": False, "reason": "雅可比或误差无效"}

    n = J.shape[1]
    A = J.T @ J + float(lam) * np.eye(n)
    try:
        dq = -np.linalg.solve(A, J.T @ e)
    except np.linalg.LinAlgError:
        return None, {"ok": False, "reason": "JᵀJ+λI 不可解（建议加大 λ）"}
    if not np.all(np.isfinite(dq)):
        return None, {"ok": False, "reason": "解出非有限增量"}

    info = {"ok": True, "reason": "", "scale_dq": 1.0, "scale_px": 1.0,
            "pred_px": 0.0}
    m = float(np.max(np.abs(dq))) if dq.size else 0.0
    if max_dq and m > max_dq:
        info["scale_dq"] = float(max_dq) / m
        dq = dq * info["scale_dq"]

    pred = J @ dq
    p = float(math.hypot(pred[0], pred[1]))
    if max_px and p > max_px:
        info["scale_px"] = float(max_px) / p
        dq = dq * info["scale_px"]
        pred = J @ dq
        p = float(math.hypot(pred[0], pred[1]))
    info["pred_px"] = round(p, 2)
    return dq.tolist(), info


# ---------------------------------------------------------------------------
# 置信度 / 异常恢复 / 结果确认（对照报告 E07「视觉系统」）
# ---------------------------------------------------------------------------
#: 置信度 ≥ 该值才算「高」——首次锁定（acquire）必须达到它
DEFAULT_CONF_HIGH = 0.65
#: 已锁定之后，置信度 ≥ 该值即维持跟踪（滞回下限，防止边界抖动丢锁）
DEFAULT_CONF_LOW = 0.40
#: 连续丢帧不超过该数仍视为「跟踪中」（抖动容忍）
DEFAULT_MISS_TOLERANCE = 3
#: 连续丢帧达到该数 → 转入「搜索」态（调用方应发起重搜动作）
DEFAULT_SEARCH_AFTER = 6
#: 抓取确认：目标质心位移超过该像素数判为「被推走 / 未夹住」
DEFAULT_MOVE_PX = 25.0
#: 抓取确认：目标可见面积萎缩到该比例以下视为「被夹住遮挡」
DEFAULT_SHRINK_RATIO = 0.5


def sharpness(frame_bgr):
    """
    图像清晰度（Laplacian 方差）—— 模糊/失焦时急剧下降。

    用途：把「决策置信度」与「成像质量」绑在一起 —— 画面糊了，
    阈值检测的边界位置本身就不可信，应当降级而不是硬着头皮伺服。

    ⚠️ 该值**没有绝对物理量纲**，只能做**相对**比较（同一相机同一场景下，
    清晰帧应显著高于模糊帧）。跨相机/跨分辨率不可直接比较。
    """
    if not CV2_AVAILABLE or frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blob_confidence(det, frame_shape, min_area=DEFAULT_MIN_AREA, border_px=4,
                    sat_area_mult=8.0, high=DEFAULT_CONF_HIGH,
                    low=DEFAULT_CONF_LOW):
    """
    给单帧检测结果打一个 0..1 的**置信度分数**，并归入 `high/mid/low/none` 等级。

    分数 = 0.5·面积分 + 0.3·填充率 + 0.2·(1−贴边惩罚)：
      * 面积分：`min(1, area / (min_area·sat_area_mult))` —— 目标太小 = 质心噪声大
      * 填充率：`area / bbox面积` —— 越低说明轮廓越破碎（遮挡/多物体粘连）
      * 贴边：bbox 触到画面边界 `border_px` 以内 —— 目标可能被裁，质心会偏

    ⚠️ 任何一项缺陷（贴边 / 面积过小 / 填充率低）都会把等级**封顶到 mid**，
    即使总分很高也不给 `high`：缺陷是结构性的，不是靠总分能摊平的。

    Returns:
        `{score, level, parts, reason}`；`level ∈ {"high","mid","low","none"}`，
        `reason` 为缺陷描述（无缺陷时为空串）。
    """
    if not det or not det.get("found"):
        return {"score": 0.0, "level": "none", "parts": {}, "reason": "未检出"}
    h, w = int(frame_shape[0]), int(frame_shape[1])
    area = float(det.get("area") or 0.0)
    x, y, bw, bh = det.get("bbox") or (0, 0, 0, 0)

    area_score = min(1.0, area / max(1.0, float(min_area) * float(sat_area_mult)))
    bbox_area = float(max(1, int(bw) * int(bh)))
    fill = min(1.0, area / bbox_area)
    touch = bool(x <= border_px or y <= border_px
                 or (x + bw) >= (w - border_px) or (y + bh) >= (h - border_px))
    border_pen = 1.0 if touch else 0.0

    score = 0.5 * area_score + 0.3 * fill + 0.2 * (1.0 - border_pen)
    defects = []
    if touch:
        defects.append("贴边")
    if area_score < 0.3:
        defects.append("面积过小")
    if fill < 0.4:
        defects.append("填充率低")

    if defects:
        level = "low" if score <= low else "mid"
    elif score >= high:
        level = "high"
    elif score <= low:
        level = "low"
    else:
        level = "mid"
    return {"score": round(score, 4), "level": level,
            "parts": {"area": round(area_score, 4), "fill": round(fill, 4),
                      "border": border_pen},
            "reason": "、".join(defects)}


class DetectionTracker:
    """
    滑窗跟踪器 —— 用**滞回**（acquire 需 high、维持只需 low）滤掉检测抖动。

    为什么需要滞回：单帧检测在阈值边界会「有/无」闪烁。若直接拿单帧结果驱动
    伺服，机械臂会跟着噪声抖。滞回把「首次锁定」和「维持锁定」的门槛分开：
    锁定要连中 `min_hits` 帧高置信度；一旦锁定，只要置信度不低于 `low` 就维持。

    Args:
        window:    滑窗长度（帧）
        high/low:  高/低置信度阈值
        min_hits:  滑窗内至少累积多少「好帧」才首次锁定
    """

    def __init__(self, window=5, high=DEFAULT_CONF_HIGH, low=DEFAULT_CONF_LOW,
                 min_hits=2):
        self.window = max(1, int(window))
        self.high = float(high)
        self.low = float(low)
        self.min_hits = max(1, int(min_hits))
        self._win = deque(maxlen=self.window)
        self.tracked = False
        self.confirmed = 0
        self.dropped = 0
        self.last = None

    def update(self, item):
        """
        喂入一帧结果。`item` 为 `{"found": bool, "conf": 0..1}`（或含 `score` 键）。

        Returns:
            `{tracked, hits, window, good, acquired, lost}`
        """
        item = item or {}
        found = bool(item.get("found"))
        conf = float(item.get("conf", item.get("score", 0.0)) or 0.0)
        # 已锁定时门槛放宽到 low（滞回）
        good = bool(found and conf >= (self.low if self.tracked else self.high))
        self._win.append(good)
        hits = int(sum(self._win))
        was = self.tracked
        if not self.tracked and hits >= self.min_hits:
            self.tracked = True
        elif self.tracked and hits == 0:
            self.tracked = False
        if good:
            self.confirmed += 1
        else:
            self.dropped += 1
        self.last = item
        return {"tracked": self.tracked, "hits": hits, "window": len(self._win),
                "good": good, "acquired": (self.tracked and not was),
                "lost": (was and not self.tracked)}

    def reset(self):
        self._win.clear()
        self.tracked = False
        self.confirmed = 0
        self.dropped = 0
        self.last = None


class RecoveryMonitor:
    """
    目标「丢失 → 重搜 → 恢复」状态机（对照 E07 的「异常恢复」）。

    状态：
      * `tracking`   —— 目标在视野内（偶发丢帧在 `miss_tolerance` 内也仍算跟踪）
      * `lost`       —— 连续丢帧已超容忍，但还没到重搜阈值
      * `searching`  —— 连续丢帧达到 `search_after`，**调用方应发起重搜动作**

    `recovered` 是**一次性脉冲**：只在「重新出现的那一帧」为 True，
    之后回到常态 False —— 便于调用方「恢复即记一次」而不必自己沿沿检测。
    """

    def __init__(self, miss_tolerance=DEFAULT_MISS_TOLERANCE,
                 search_after=DEFAULT_SEARCH_AFTER):
        self.miss_tolerance = int(miss_tolerance)
        self.search_after = int(search_after)
        self.misses = 0
        self.state = "tracking"
        self.recoveries = 0

    def update(self, found):
        found = bool(found)
        prev = self.state
        recovered = False
        if found:
            recovered = (prev != "tracking")
            self.misses = 0
            self.state = "tracking"
            if recovered:
                self.recoveries += 1
        else:
            self.misses += 1
            if self.misses >= self.search_after:
                self.state = "searching"
            elif self.misses >= self.miss_tolerance:
                self.state = "lost"
            else:
                self.state = "tracking"
        return {"state": self.state, "prev": prev, "misses": self.misses,
                "should_search": (self.state == "searching"),
                "recovered": recovered}

    def reset(self):
        self.misses = 0
        self.state = "tracking"
        self.recoveries = 0


def grasp_result(visible_before, visible_after, gripper_closed, moved_px=0.0,
                 area_before=None, area_after=None, move_px_thresh=DEFAULT_MOVE_PX,
                 shrink_ratio=DEFAULT_SHRINK_RATIO):
    """
    从「夹爪闭合前后目标是否还在 / 有没有被推动 / 面积是否被遮挡」推断抓取结果。

    Returns:
        `{result, reason, detail}`；`result ∈ {"held","pushed","failed",
        "not_closed","unknown"}`：
          * `unknown`   —— 抓前就没看到目标，无法判定（**不能当成成功**）
          * `not_closed`—— 夹爪没闭合，未真正尝试
          * `held`      —— 抓后目标消失 **或** 可见面积萎缩过半（被夹爪/工件遮挡）⇒ 疑似夹住
          * `pushed`    —— 抓后目标仍在且质心位移 ≥ 阈值 ⇒ 被推走，没夹住
          * `failed`    —— 抓后目标原地不动 ⇒ 没夹住
    """
    if not visible_before:
        return {"result": "unknown", "reason": "抓前未检出目标", "detail": {}}
    if not gripper_closed:
        return {"result": "not_closed", "reason": "夹爪未闭合", "detail": {}}
    shrank = bool(area_before and area_after is not None
                  and float(area_after) <= float(shrink_ratio) * float(area_before))
    detail = {"moved_px": round(float(moved_px), 2),
              "area_before": area_before, "area_after": area_after,
              "shrank": shrank}
    if not visible_after:
        return {"result": "held", "reason": "抓后目标消失（被夹住/移出视野）",
                "detail": detail}
    if shrank:
        return {"result": "held", "reason": "抓后目标面积萎缩过半（被遮挡）",
                "detail": detail}
    if float(moved_px) >= float(move_px_thresh):
        return {"result": "pushed", "reason": "抓后目标被推离（位移超阈值）",
                "detail": detail}
    return {"result": "failed", "reason": "抓后目标原地未动", "detail": detail}


class GraspConfirmer:
    """
    抓取结果**复核器** —— 要求连续 `need` 次观测**一致**才给出结论。

    为什么需要：单帧的 `grasp_result` 受遮挡/抖动影响大，一次判定可能误报。
    要求「连续 N 次同结论」把偶发误判挡在门外；若连续 N 次互相矛盾，
    则结论为 `None`（**分歧即不确认**，交由调用方重试或人工介入）。
    """

    def __init__(self, need=2):
        self.need = max(1, int(need))
        self._seq = []
        self._verdict = None

    def observe(self, result):
        """喂入一次 `grasp_result` 输出（dict 或纯字符串）。返回当前结论（可能 None）"""
        r = result.get("result") if isinstance(result, dict) else str(result)
        self._seq.append(r)
        if len(self._seq) >= self.need:
            self._seq = self._seq[-self.need:]
            self._verdict = self._seq[-1] if len(set(self._seq)) == 1 else None
        return self._verdict

    def verdict(self):
        """当前结论；未满足连续一致要求时为 None"""
        return self._verdict

    def reset(self):
        self._seq = []
        self._verdict = None


def evaluate(frame_bgr, hsv_range, target=None, min_area=DEFAULT_MIN_AREA,
             morph_ksize=DEFAULT_MORPH_KSIZE, tracker=None, recovery=None,
             conf_high=DEFAULT_CONF_HIGH, conf_low=DEFAULT_CONF_LOW):
    """
    单帧「检测 + 置信度 + 跟踪 + 恢复状态」汇总（纯函数；tracker/recovery 由调用方持有）。

    Returns:
        `{det, conf, sharp, err, ok, track?, recovery?}`。`err`/`ok` 仅在给了
        `target` 时非 None；`track`/`recovery` 仅在传了对应对象时出现。
    """
    det = detect_target(frame_bgr, hsv_range, min_area=min_area,
                        morph_ksize=morph_ksize)
    shape = frame_bgr.shape[:2] if frame_bgr is not None else (0, 0)
    conf = blob_confidence(det, shape, min_area=min_area,
                           high=conf_high, low=conf_low)
    e = pixel_error(det, target) if target is not None else None
    ok = converged(det, target)[0] if target is not None else None
    out = {"det": det, "conf": conf, "sharp": round(sharpness(frame_bgr), 2),
           "err": e, "ok": ok}
    if tracker is not None:
        out["track"] = tracker.update({"found": det["found"],
                                       "conf": conf["score"]})
    if recovery is not None:
        out["recovery"] = recovery.update(det["found"])
    return out


# ---------------------------------------------------------------------------
# 叠加绘制（调试 / MJPEG 叠加用）
# ---------------------------------------------------------------------------
def draw_overlay(frame, det, target=None, tol_px=8.0, color=(0, 255, 0)):
    """
    把检测结果画到帧上（**原地修改并返回**）。`cv2.putText` 不支持中文，
    所以文字一律用 ASCII。用于 MJPEG 叠加或人工核对阈值是否选对。
    """
    if not CV2_AVAILABLE or frame is None:
        return frame
    if target is not None:
        tx, ty = int(target[0]), int(target[1])
        cv2.drawMarker(frame, (tx, ty), (0, 200, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.circle(frame, (tx, ty), int(tol_px), (0, 200, 255), 1)
    if det and det.get("found") and det.get("bbox"):
        x, y, w, h = det["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, (int(det["cx"]), int(det["cy"])), 4, color, -1)
        cv2.putText(frame, "px=({:.0f},{:.0f})".format(det["cx"], det["cy"]),
                    (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# 离线自检
# ---------------------------------------------------------------------------
def _synth_frame(w=640, h=480, color_bgr=(0, 0, 255), cx=400, cy=300,
                 size=120, bg=(40, 40, 40)):
    """合成一帧：深灰背景 + 一个实心方块（BGR）"""
    img = np.full((h, w, 3), 0, np.uint8)
    img[:, :] = bg
    x0, y0 = int(cx - size / 2), int(cy - size / 2)
    # ⚠️ cv2.rectangle 的两个角点是**闭区间**：写到 (x0+size, y0+size) 会得到
    # size+1 个像素，bbox 与面积都会差 1（自检的「真值」必须精确，否则会掩盖
    # 检测端真实的 ±1 偏差）。
    cv2.rectangle(img, (x0, y0), (x0 + size - 1, y0 + size - 1), color_bgr, -1)
    return img


def selftest():
    PASS, FAIL = "  [PASS]", "  [FAIL]"
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        # detail 可能是 dict/list/tuple，统一 str() 后再拼接（否则 TypeError）
        tail = ("  " + str(detail)) if detail != "" else ""
        print("{} {}{}".format(PASS if ok else FAIL, name, tail))
        return ok

    print("=" * 64)
    print("  vision 离线自检（合成帧，不接相机、不动机械臂）")
    print("=" * 64)
    if not CV2_AVAILABLE:
        print("  [SKIP] 未安装 opencv-python/numpy")
        return 0

    # ---- 区间构造 ----
    check("单区间自动包成列表",
          normalize_range(((0, 90, 70), (10, 255, 255)))
          == [((0, 90, 70), (10, 255, 255))])
    check("非法区间返回空", normalize_range("abc") == [] and normalize_range(None) == [])
    check("红色预设是两段（H 轴跨 0 环绕）",
          len(COLOR_PRESETS["red"]) == 2, COLOR_PRESETS["red"])
    check("preset 优先于显式数值",
          build_range("green", h_min=0, h_max=5) == COLOR_PRESETS["green"])
    check("未知 preset 回落显式数值",
          build_range("nope", h_min=3, h_max=9)
          == [((3, 90, 70), (9, 255, 255))])

    # ---- 检测：找到/中心/面积 ----
    frame = _synth_frame(color_bgr=(0, 0, 255), cx=400, cy=300, size=120)
    det = detect_target(frame, COLOR_PRESETS["red"])
    check("合成红色方块被检出", det["found"], det)
    check("质心与真值一致（±2px）",
          det["found"] and abs(det["cx"] - 400) <= 2 and abs(det["cy"] - 300) <= 2,
          (det.get("cx"), det.get("cy")))
    check("面积接近真值 120²（±10%）",
          abs(det["area"] - 14400) <= 1440, det["area"])
    check("bbox 尺寸正确",
          det["bbox"] is not None and det["bbox"][2] == 120 and det["bbox"][3] == 120,
          det["bbox"])

    # ---- 检测：零假阳性 ----
    empty = np.full((480, 640, 3), 40, np.uint8)
    d0 = detect_target(empty, COLOR_PRESETS["red"])
    check("空画面零假阳性", not d0["found"] and d0["cx"] is None, d0)

    rng = np.random.default_rng(7)
    noisy = np.full((480, 640, 3), 40, np.uint8)
    for _ in range(400):        # 撒 400 个孤立噪点（各 2x2 像素）
        x, y = int(rng.integers(0, 638)), int(rng.integers(0, 478))
        noisy[y:y + 2, x:x + 2] = (0, 0, 255)
    dn = detect_target(noisy, COLOR_PRESETS["red"])
    check("孤立噪点被形态学开运算清掉（零假阳性）",
          not dn["found"] or dn["area"] < 100, dn.get("area"))

    # ---- 检测：小目标被 min_area 过滤 ----
    small = _synth_frame(color_bgr=(0, 0, 255), cx=100, cy=100, size=10)
    check("小于 min_area 的目标被过滤",
          not detect_target(small, COLOR_PRESETS["red"],
                            min_area=DEFAULT_MIN_AREA)["found"])

    # ---- 检测：颜色区分（蓝方块不该被红阈值检出） ----
    blue = _synth_frame(color_bgr=(255, 0, 0), cx=300, cy=300, size=120)
    check("蓝方块不被红色阈值误检", not detect_target(blue, COLOR_PRESETS["red"])["found"])
    check("蓝方块可被蓝色阈值检出", detect_target(blue, COLOR_PRESETS["blue"])["found"])

    # ---- 误差与收敛 ----
    det_c = detect_target(_synth_frame(cx=320, cy=240), COLOR_PRESETS["red"])
    e = pixel_error(det_c, image_center(_synth_frame(cx=320, cy=240)))
    check("对准画面中心时误差≈0",
          e is not None and error_norm(e) < 2, e)

    det_off = detect_target(_synth_frame(cx=360, cy=240), COLOR_PRESETS["red"])
    e_off = pixel_error(det_off, (320.0, 240.0))
    check("误差 = 质心 − 目标（物体偏右 → ex>0）",
          e_off is not None and abs(e_off[0] - 40) <= 2 and abs(e_off[1]) <= 2, e_off)
    # 闭环方向性检查：e = 质心 − 目标，solve_step 让 J·dq ≈ −e（指向目标），
    # 所以「物体在右、目标在左」时 dq 必须把质心往左推 —— 这里用 J=[200,0;0,200]
    # 直接验证符号，防止 pixel_error 与 solve_step 的约定被单方面改掉。
    _J = np.array([[200.0, 0.0], [0.0, 200.0]])
    _dq, _i = solve_step(_J, e_off)
    check("闭环方向正确（物体偏右 → dx<0，往目标推）",
          _dq is not None and _dq[0] < 0 and abs(_dq[1]) < 0.01, _dq)
    ok_c, n_c = converged(det_off, (320.0, 240.0), tol_px=8.0)
    check("|e|=40 > 8px 判为未收敛", not ok_c and n_c > 39, n_c)
    ok_c2, _ = converged(det_off, (360.0, 240.0), tol_px=8.0)
    check("|e|≈0 < 8px 判为收敛", ok_c2)
    check("未检出时误差为 None（不能当成已对准）",
          pixel_error(d0, (320, 240)) is None
          and converged(d0, (320, 240))[0] is False)

    # ---- 图像雅可比估计 ----
    ids = [1, 2, 3]
    probes = [
        {"dq": {1: 0.02}, "dpx": (3.0, 0.0)},     # J[0,0]=150
        {"dq": {2: -0.02}, "dpx": (0.0, 2.0)},    # J[1,1]=-100
        {"dq": {3: 0.01}, "dpx": (-1.0, 0.0)},    # J[0,2]=-100
    ]
    J = estimate_jacobian(probes, ids)
    check("J 由探针实测得出（含正确符号）",
          abs(J[0, 0] - 150) < 1e-6 and abs(J[1, 1] + 100) < 1e-6
          and abs(J[0, 2] + 100) < 1e-6, J.tolist())
    check("未探到的通道整列为 0",
          abs(J[1, 0]) < 1e-9 and abs(J[0, 1]) < 1e-9)
    check("dpx 单位给成像素/弧度（不会把 dq 当像素）",
          np.allclose(estimate_jacobian([{"dq": {1: 1.0}, "dpx": (7.0, -2.0)}], [1]),
                      [[7.0], [-2.0]]))

    # ---- 伺服步长：必须真的减小误差 ----
    J2 = np.array([[150.0, 0.0], [0.0, -100.0]])
    e2 = np.array([40.0, -30.0])
    dq, info = solve_step(J2, e2, lam=0.05)
    check("solve_step 返回解与 info", dq is not None and info["ok"], info)
    e_new = e2 + J2 @ np.array(dq)
    check("一步之后误差范数下降",
          error_norm(e_new) < error_norm(e2),
          "{} → {}".format(round(error_norm(e2), 2), round(error_norm(e_new), 2)))
    check("单通道 |dq| 不超过 max_dq",
          max(abs(v) for v in dq) <= 0.05 + 1e-9, dq)
    check("预测像素位移不超过 max_px", info["pred_px"] <= 40.0 + 1e-9, info["pred_px"])

    dq_big, info_big = solve_step(np.array([[1000.0], [0.0]]), np.array([400.0, 0.0]))
    check("大步长被两级缩放拦住",
          dq_big is not None and abs(dq_big[0]) <= 0.05 + 1e-9
          and info_big["pred_px"] <= 40.0 + 1e-9,
          (dq_big, info_big))

    dq_zero, info_zero = solve_step(np.zeros((2, 3)), e2)
    check("J 全零时给零增量（不会乱动）",
          dq_zero is not None and all(abs(v) < 1e-9 for v in dq_zero), dq_zero)
    dq_bad, info_bad = solve_step(np.zeros((2, 3)), np.array([float("nan"), 0.0]))
    check("误差含 NaN 时拒绝出解", dq_bad is None and not info_bad["ok"], info_bad)

    # ---- 闭环可行性：线性像素模型下 20 组随机初值必须全部收敛 ----
    # 这是 P3「真机伺服」的数学前提：如果连纯线性模型都收敛不了，
    # 真机上更不可能 —— 所以必须在这里先证明。
    rng2 = np.random.default_rng(2026)
    Jc = np.array([[180.0, -40.0, 0.0], [30.0, 150.0, -60.0]])
    ok_cnt, worst = 0, 0.0
    for _ in range(20):
        q = np.zeros(3)
        tgt = rng2.uniform(-200, 200, 2)
        p = Jc @ q
        for _ in range(25):
            e_now = p - tgt      # e = 当前 − 目标（与 pixel_error 同约定）
            if error_norm(e_now) < 8.0:
                break
            dq_i, _i = solve_step(Jc, e_now, ids=[1, 2, 3])
            q = q + np.array(dq_i)
            p = Jc @ q            # 线性模型：像素 = J·q
        n_final = error_norm(p - tgt)
        worst = max(worst, n_final)
        if n_final < 8.0:
            ok_cnt += 1
    check("20 组随机初值在线性模型下 100% 收敛（|<8px|）",
          ok_cnt == 20, "{} / 20，最差残差 {:.2f}px".format(ok_cnt, worst))

    # ---- E07：清晰度 / 置信度分级 ----
    sharp = _synth_frame(cx=400, cy=300, size=120, color_bgr=(0, 0, 255))
    blur = cv2.GaussianBlur(sharp, (21, 21), 0)
    check("清晰帧的 Laplacian 方差显著高于模糊帧",
          sharpness(sharp) > sharpness(blur) and sharpness(blur) >= 0,
          (round(sharpness(sharp), 2), round(sharpness(blur), 2)))
    check("空帧清晰度为 0（不做无意义计算）", sharpness(None) == 0.0)

    det_h = detect_target(sharp, COLOR_PRESETS["red"])
    conf_h = blob_confidence(det_h, sharp.shape[:2])
    check("居中大目标的置信度为 high（无缺陷）",
          conf_h["level"] == "high" and conf_h["score"] >= DEFAULT_CONF_HIGH
          and conf_h["reason"] == "", conf_h)

    edge = _synth_frame(cx=60, cy=300, size=120, color_bgr=(0, 0, 255))
    conf_e = blob_confidence(detect_target(edge, COLOR_PRESETS["red"]),
                             edge.shape[:2])
    check("贴边目标被降级（贴边惩罚置起、等级不为 high）",
          conf_e["parts"].get("border") == 1.0 and "贴边" in conf_e["reason"]
          and conf_e["level"] != "high", conf_e)

    # L 形轮廓：bbox 很大但实际填充很少 → 填充率低（真实轮廓，非构造）
    frag = np.full((480, 640, 3), 40, np.uint8)
    frag[100:106, 100:160] = (0, 0, 255)
    frag[100:160, 100:106] = (0, 0, 255)
    det_f = detect_target(frag, COLOR_PRESETS["red"], morph_ksize=1)
    conf_f = blob_confidence(det_f, frag.shape[:2])
    check("破碎轮廓（L 形）被判「填充率低」",
          det_f["found"] and "填充率低" in conf_f["reason"]
          and conf_f["level"] != "high", conf_f)

    det_low = {"found": True, "area": 300.0, "bbox": (100, 100, 70, 70),
               "cx": 135.0, "cy": 135.0, "mask": None}
    conf_low = blob_confidence(det_low, (480, 640))
    check("面积过小 + 填充率低 → 置信度 low",
          conf_low["level"] == "low" and "面积过小" in conf_low["reason"]
          and "填充率低" in conf_low["reason"], conf_low)

    check("未检出时置信度为 none / 分数 0",
          blob_confidence(d0, empty.shape[:2])["level"] == "none"
          and blob_confidence(d0, empty.shape[:2])["score"] == 0.0)

    # ---- E07：跟踪滞回（acquire 需 high、维持只需 low） ----
    tk = DetectionTracker(window=5, min_hits=2)
    r1 = tk.update({"found": True, "conf": 0.9})
    r2 = tk.update({"found": True, "conf": 0.9})
    check("连续 2 帧高置信度才首次锁定（acquire）",
          not r1["tracked"] and r2["tracked"] and r2["acquired"], (r1, r2))
    r3 = tk.update({"found": True, "conf": 0.5})
    check("已锁定后中等置信度（≥low）仍维持跟踪（滞回）",
          r3["tracked"] and r3["good"], r3)

    tk2 = DetectionTracker(window=5, min_hits=2)
    for _ in range(4):
        r4 = tk2.update({"found": True, "conf": 0.5})
    check("未锁定时中等置信度无法 acquire（必须达 high）",
          not tk2.tracked and not r4["good"], r4)

    lost_ev = None
    for _ in range(5):
        lost_ev = tk.update({"found": False, "conf": 0.0})
    check("滑窗内全丢 → 掉锁（hits=0、lost 标志置起）",
          (not tk.tracked) and lost_ev["hits"] == 0 and lost_ev["lost"], lost_ev)

    # ---- E07：丢失 → 重搜 → 恢复 状态机 ----
    rec = RecoveryMonitor(miss_tolerance=3, search_after=6)
    rec.update(True)
    s1 = rec.update(False)
    check("丢帧在容忍范围内仍为 tracking",
          s1["state"] == "tracking" and s1["misses"] == 1, s1)
    for _ in range(2):
        s1 = rec.update(False)
    check("连续丢帧达容忍上限 → lost",
          s1["state"] == "lost" and s1["misses"] == 3, s1)
    for _ in range(3):
        s1 = rec.update(False)
    check("连续丢帧达 search_after → searching 且应发起重搜",
          s1["state"] == "searching" and s1["should_search"]
          and s1["misses"] == 6, s1)
    s2 = rec.update(True)
    s3 = rec.update(True)
    check("重新出现 → 一次性 recovered 脉冲并计数",
          s2["recovered"] and s2["state"] == "tracking"
          and not s3["recovered"] and rec.recoveries == 1, (s2, s3))

    # ---- E07：抓取结果确认 ----
    check("抓前未检出 → unknown（不能当成功）",
          grasp_result(False, False, True)["result"] == "unknown")
    check("夹爪未闭合 → not_closed",
          grasp_result(True, True, False)["result"] == "not_closed")
    check("抓后目标消失 → held",
          grasp_result(True, False, True)["result"] == "held")
    check("抓后面积萎缩过半 → held（被遮挡）",
          grasp_result(True, True, True, moved_px=2, area_before=10000,
                       area_after=3000)["result"] == "held")
    check("抓后目标位移超阈值 → pushed（被推走，未夹住）",
          grasp_result(True, True, True, moved_px=60, area_before=10000,
                       area_after=9500)["result"] == "pushed")
    check("抓后目标原地未动 → failed",
          grasp_result(True, True, True, moved_px=3, area_before=10000,
                       area_after=9000)["result"] == "failed")

    gc = GraspConfirmer(need=2)
    v1 = gc.observe(grasp_result(True, False, True))
    v2 = gc.observe(grasp_result(True, False, True))
    check("连续 2 次一致 → 结论确认",
          v1 is None and v2 == "held" and gc.verdict() == "held", (v1, v2))
    v3 = gc.observe(grasp_result(True, True, True, moved_px=60,
                                 area_before=1, area_after=1))
    check("相邻结论矛盾 → 不确认（verdict=None）",
          v3 is None and gc.verdict() is None, v3)
    gc.reset()
    check("reset 清空结论", gc.verdict() is None)

    # ---- E07：单帧汇总 ----
    tk3, rec3 = DetectionTracker(), RecoveryMonitor()
    ev = evaluate(sharp, COLOR_PRESETS["red"], target=(400.0, 300.0),
                  tracker=tk3, recovery=rec3)
    check("evaluate 汇总含 det/conf/sharp/err/ok/track/recovery",
          all(k in ev for k in ("det", "conf", "sharp", "err", "ok",
                                "track", "recovery"))
          and ev["det"]["found"] and ev["conf"]["level"] == "high"
          and ev["err"] is not None,
          {k: ev[k] for k in ("conf", "err", "ok", "sharp")})
    ev2 = evaluate(empty, COLOR_PRESETS["red"], target=(320.0, 240.0),
                   tracker=tk3, recovery=rec3)
    check("evaluate 未检出时 conf=none、err=None、recovery 计丢帧",
          ev2["conf"]["level"] == "none" and ev2["err"] is None
          and ev2["recovery"]["misses"] == 1, ev2["recovery"])

    # ---- 叠加绘制 ----
    d1 = detect_target(frame, COLOR_PRESETS["red"])
    before = frame.copy()
    out = draw_overlay(frame, d1, target=(320.0, 240.0))
    changed = int(np.count_nonzero(np.any(out != before, axis=2)))
    check("draw_overlay 真的画上了（像素有变化）", changed > 50, changed)
    nb = frame.copy()
    draw_overlay(frame, d0, target=None)
    check("未检出时不画框（只画目标准星）",
          int(np.count_nonzero(np.any(frame != nb, axis=2))) < 200)

    # ---- 检测耗时（计划要求 <5ms/帧 @640x480） ----
    f = _synth_frame(cx=400, cy=300)
    import time as _t
    t0 = _t.perf_counter()
    for _ in range(50):
        detect_target(f, COLOR_PRESETS["red"])
    ms = (_t.perf_counter() - t0) / 50 * 1000
    check("单帧检测耗时 < 10ms（目标 5ms）", ms < 10.0, "{:.2f} ms/帧".format(ms))

    total, passed = len(results), sum(results)
    print("\n  结果：{}/{} 通过{}".format(
        passed, total, "" if passed == total else "  ❌ 有失败项"))
    return 0 if passed == total else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="vision.py",
        description="无标定视觉抓取 —— 检测与伺服数学（纯函数）")
    p.add_argument("--selftest", action="store_true", help="离线自检（合成帧）")
    args = p.parse_args(argv)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())