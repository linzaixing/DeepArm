# -*- coding: utf-8 -*-
"""
生成**一比一（1:1）可打印**的标定板 PDF —— 棋盘格 / ChArUco

为什么要「一比一」
----------------
标定精度直接取决于**打印出来的方格边长是否真的是标称值**。绝大多数 PDF
阅读器/打印驱动默认「适应页面 / Fit to page」，会把 A4 内容缩到 96%、A3 缩到
95%…… 那样标出来的内参、手眼外参会整体**等比例失真**，而且肉眼看不出来。

所以本工具做三件事：
1. 页面尺寸 = 精确的 A4/A5（单位 mm → pt 换算，1 mm = 72/25.4 pt），不缩放；
2. 每张图上都印一把 **100.0 mm 校验尺** —— 打印后用直尺量，必须正好 100 mm，
   否则说明被缩放了，重打；
3. 棋盘格用**纯矢量矩形**绘制（绝对精确）；ChArUco 用 OpenCV `generateImage()`
   在 ~600 dpi 下光栅化（放置误差 < 0.04 mm），保证 marker 位型/朝向与 OpenCV
   检测器完全一致（自研绘制 marker 位图极易把旋转约定搞错）。

用法::

    python tools/make_calib_board.py                 # 生成全部标定板 PDF
    python tools/make_calib_board.py --out DIR       # 指定输出目录
    python tools/make_calib_board.py --selftest      # 只做几何/检测自检，不写 PDF
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

try:
    from reportlab.pdfgen import canvas as _canvas
    from reportlab.lib.units import mm as MM
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    REPORTLAB_AVAILABLE = True
except ImportError:  # pragma: no cover
    REPORTLAB_AVAILABLE = False

#: 默认输出目录（仓库内，便于随代码一起交付）
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "calib", "boards")

#: 常用纸张（mm，宽 × 高）
PAPER = {"A4": (210.0, 297.0), "A4L": (297.0, 210.0), "A5": (148.0, 210.0),
         "A5L": (210.0, 148.0)}

#: ChArUco 光栅化 dpi（决定方格边缘的量化误差；600 dpi ≈ 23.6 px/mm → <0.04 mm）
CHARUCO_DPI = 600


class BoardError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 板子定义
# ---------------------------------------------------------------------------
def board_specs():
    """
    返回三块标定板的规格（顺序即打印顺序）：

    * `charuco_main`  A4 竖版，5×7 格 / 格 30 mm / marker 22 mm —— **手眼主用板**
      （放桌面，eye-in-hand：机械臂带相机多姿态看它）
    * `chessboard_intr` A4 横版，9×6 **内角点**（10×7 格）/ 格 20 mm —— 内参加标定板
    * `charuco_eef`   A5 竖版，4×5 格 / 格 10 mm / marker 7 mm（外框仅 **40×50 mm**）
      —— **末端夹持板**（固定在夹爪上，eye-to-hand：全局相机固定不动看它）。
      右侧另印一条 **10×45 mm 夹持条**（虚线裁剪）：夹爪只夹这条细带，
      板体露在夹爪外，因此**板子尺寸不再受夹爪开口限制**。
    """
    d = "DICT_4X4_50"
    return [
        {"kind": "charuco", "name": "charuco_main", "paper": "A4",
         "squares": (5, 7), "square_mm": 30.0, "marker_mm": 22.0, "dict": d,
         "title": "DeepArm 手眼标定板（主用）"},
        {"kind": "chessboard", "name": "chessboard_intr", "paper": "A4L",
         "inner": (9, 6), "square_mm": 20.0,
         "title": "DeepArm 棋盘格（内参标定）"},
        {"kind": "charuco", "name": "charuco_eef", "paper": "A5",
         "squares": (4, 5), "square_mm": 10.0, "marker_mm": 7.0, "dict": d,
         "tab": (10.0, 45.0),
         "title": "DeepArm 末端夹持标定板（eye-to-hand）"},
    ]


def _dict_const(name):
    if not CV2_AVAILABLE:
        raise BoardError("未安装 opencv-python")
    if not hasattr(cv2, "aruco"):
        raise BoardError("当前 cv2 无 aruco 模块")
    return getattr(cv2.aruco, name)


def aruco_dict(name):
    return cv2.aruco.getPredefinedDictionary(_dict_const(name))


def board_outer_mm(spec):
    """板子的外框尺寸（mm）—— 打印时**必须**正好是这个尺寸"""
    if spec["kind"] == "charuco":
        sx, sy = spec["squares"]
        return (sx * spec["square_mm"], sy * spec["square_mm"])
    ix, iy = spec["inner"]
    return ((ix + 1) * spec["square_mm"], (iy + 1) * spec["square_mm"])


# ---------------------------------------------------------------------------
# 几何栅格化（供自检使用；与矢量绘制共用同一套公式）
# ---------------------------------------------------------------------------
def rasterize_chessboard(inner, square_mm, px_per_mm):
    """
    把棋盘格规格栅格化成 numpy 灰度图（黑=0、白=255）。

    与 PDF 里的矢量矩形**同一套格子判定**，所以自检验证的就是要打印的东西。
    """
    ix, iy = int(inner[0]), int(inner[1])
    cols, rows = ix + 1, iy + 1
    w = int(round(cols * square_mm * px_per_mm))
    h = int(round(rows * square_mm * px_per_mm))
    img = np.full((h, w), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:        # 左上角为黑
                x0 = int(round(c * square_mm * px_per_mm))
                x1 = int(round((c + 1) * square_mm * px_per_mm))
                y0 = int(round(r * square_mm * px_per_mm))
                y1 = int(round((r + 1) * square_mm * px_per_mm))
                img[y0:y1, x0:x1] = 0
    return img


def render_charuco(spec, dpi=CHARUCO_DPI):
    """用 OpenCV 生成 ChArUco 位图（返回灰度 ndarray 与 px/mm）"""
    dict_ = aruco_dict(spec["dict"])
    board = cv2.aruco.CharucoBoard(spec["squares"], spec["square_mm"],
                                   spec["marker_mm"], dict_)
    outer = board_outer_mm(spec)
    ppm = dpi / 25.4
    size = (int(round(outer[0] * ppm)), int(round(outer[1] * ppm)))  # (w, h)
    img = board.generateImage(size, marginSize=0, borderBits=1)
    return img, ppm, board


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def selftest():
    PASS, FAIL = "  [PASS]", "  [FAIL]"
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print("{} {}{}".format(PASS if ok else FAIL, name,
                               ("  " + str(detail)) if detail != "" else ""))
        return ok

    print("=" * 66)
    print("  make_calib_board 自检（几何 + 检测，不依赖打印机）")
    print("=" * 66)
    if not CV2_AVAILABLE:
        print("  [SKIP] 未安装 opencv-python")
        return 1

    # --- 纸张与 1:1 换算 ---
    check("A4 换算 = 595.28 x 841.89 pt",
          abs(PAPER["A4"][0] * 72 / 25.4 - 595.2756) < 1e-3
          and abs(PAPER["A4"][1] * 72 / 25.4 - 841.8898) < 1e-3)

    # --- 棋盘格：矢量规格栅格化后必须能被 SB 检测器找到，且角点数正确 ---
    for spec in [s for s in board_specs() if s["kind"] == "chessboard"]:
        ix, iy = spec["inner"]
        img = rasterize_chessboard(spec["inner"], spec["square_mm"], 10.0)
        ok, corners = cv2.findChessboardCornersSB(
            img, (ix, iy), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        check("棋盘格 {} 可被 findChessboardCornersSB 检出".format(spec["name"]),
              ok and corners is not None and len(corners) == ix * iy,
              "corners={}".format(None if corners is None else len(corners)))
        if ok and corners is not None:
            # 实测格子边长（像素）→ 还原到 mm，必须 ≈ 标称值。
            # ⚠️ findChessboardCornersSB 的角点**顺序**不保证行优先（方向随图案
            #    翻转），故不按顺序取 diff，而是取 x/y 各自去重排序后的相邻差中位数。
            pts = corners.reshape(-1, 2)
            # SB 会给出亚像素坐标（同一条格线附近散布 ±0.05 px），先四舍五入到整
            # 像素再去重，才能得到「每个格线一条唯一值」。
            xs = np.unique(np.round(pts[:, 0]).astype(int))
            ys = np.unique(np.round(pts[:, 1]).astype(int))
            if len(xs) < 2 or len(ys) < 2:
                check("棋盘格 {} 实测格距 ≈ 标称（±2%）".format(spec["name"]),
                      False, "坐标去重后不足以量测")
                continue
            sx = float(np.median(np.diff(xs))) / 10.0
            sy = float(np.median(np.diff(ys))) / 10.0
            check("棋盘格 {} 实测格距 ≈ 标称（±2%）".format(spec["name"]),
                  abs(sx - spec["square_mm"]) <= 0.02 * spec["square_mm"]
                  and abs(sy - spec["square_mm"]) <= 0.02 * spec["square_mm"],
                  "x={:.3f}mm y={:.3f}mm 标称={}mm".format(
                      sx, sy, spec["square_mm"]))

    # --- ChArUco：OpenCV 生成的板必须能被 CharucoDetector 找到正确数量的 marker/角点 ---
    for spec in [s for s in board_specs() if s["kind"] == "charuco"]:
        img, ppm, board = render_charuco(spec)
        outer = board_outer_mm(spec)
        check("ChArUco {} 位图尺寸 = 外框×dpi".format(spec["name"]),
              img.shape[1] == int(round(outer[0] * ppm))
              and img.shape[0] == int(round(outer[1] * ppm)),
              "{} px @ {:.1f}px/mm".format(img.shape, ppm))
        sx, sy = spec["squares"]
        det = cv2.aruco.CharucoDetector(board)
        ch_corners, ch_ids, m_corners, m_ids = det.detectBoard(img)
        # 期望数量直接取板自身定义（OpenCV CharucoBoard 的 marker 数与方格数
        # 不是简单 (sx-1)(sy-1) 关系，硬编码易错）：
        n_exp_m = len(board.getIds())
        n_exp_c = len(board.getChessboardCorners())
        check("ChArUco {} marker 数 = {}".format(spec["name"], n_exp_m),
              m_ids is not None and len(m_ids) == n_exp_m,
              "found={}".format(0 if m_ids is None else len(m_ids)))
        check("ChArUco {} 角点数 = {}".format(spec["name"], n_exp_c),
              ch_ids is not None and len(ch_ids) == n_exp_c,
              "found={}".format(0 if ch_ids is None else len(ch_ids)))
        check("ChArUco {} 角点数 = (sx-1)(sy-1) = {}".format(
            spec["name"], (sx - 1) * (sy - 1)),
              n_exp_c == (sx - 1) * (sy - 1), "board 定义={}".format(n_exp_c))

    total, passed = len(results), sum(results)
    print("\n  结果：{}/{} 通过{}".format(
        passed, total, "" if passed == total else "  ❌ 有失败项"))
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# PDF 绘制
# ---------------------------------------------------------------------------
#: 中文字体候选（本机 Windows 系统字体，按优先级；第三项为 .ttc 子字体索引）
CJK_FONT_CANDIDATES = [
    ("SimHei", r"C:\Windows\Fonts\simhei.ttf", None),
    ("MSYaHei", r"C:\Windows\Fonts\msyh.ttc", 0),
    ("SimSun", r"C:\Windows\Fonts\simsun.ttc", 0),
]


def _cjk_font():
    """
    注册并返回一个**内嵌**中文字体名。

    ⚠️ 优先用 Windows 真实 TTF/TTC（reportlab 会做子集内嵌，任何 PDF 阅读器都能
       正确显示）；`UnicodeCIDFont("STSong-Light")` 只是**不内嵌**的兜底 ——
       部分阅读器可能因缺少该 CID 字体而显示空白，故只在没有系统字体时使用。
    """
    for name, path, idx in CJK_FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            if idx is None:
                pdfmetrics.registerFont(TTFont(name, path))
            else:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=idx))
            return name
        except Exception:  # noqa: BLE001 - 换下一个候选
            continue
    try:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        return "STSong-Light"
    except Exception:  # noqa: BLE001
        return "Helvetica"


def _draw_ruler(c, x, y, width_mm=100.0, font="Helvetica"):
    """画一把 1:1 校验尺：0..width_mm，主刻度 10 mm 带数字，次刻度 1 mm"""
    c.setLineWidth(0.4)
    c.setStrokeColorRGB(0, 0, 0)
    c.line(x, y, x + width_mm * MM, y)
    c.line(x, y - 1.2 * MM, x, y + 3.0 * MM)                    # 左端
    for i in range(1, int(width_mm) + 1):
        xx = x + i * MM
        h = 3.0 * MM if i % 10 == 0 else (1.8 * MM if i % 5 == 0 else 1.0 * MM)
        c.line(xx, y, xx, y + h)
    c.line(x + width_mm * MM, y - 1.2 * MM, x + width_mm * MM, y + 3.0 * MM)
    c.setFont(font, 6.5)
    for i in range(0, int(width_mm) + 1, 10):
        c.drawCentredString(x + i * MM, y + 3.6 * MM, str(i))
    c.setFont(font, 7)
    c.drawString(x, y + 7.0 * MM,
                 "1:1 校验尺 —— 此线段实测必须正好 100.0 mm；若不是，说明打印被缩放，请重打")


def _draw_chessboard_vector(c, x, y, inner, square_mm):
    """纯矢量画棋盘格（原点在左下角，黑=左上下角起、rows 自下而上）"""
    ix, iy = int(inner[0]), int(inner[1])
    cols, rows = ix + 1, iy + 1
    c.setLineWidth(0)
    for r in range(rows):
        for col in range(cols):
            # 与 rasterize_chessboard 一致：以**顶行**为 r=0、(r+c) 偶数为黑；
            # PDF 原点在左下，故行号翻转（top row r → pdf row = rows-1-r）
            r_top = r
            if (r_top + col) % 2 == 0:
                c.setFillColorRGB(0, 0, 0)
            else:
                c.setFillColorRGB(1, 1, 1)
            px = x + col * square_mm * MM
            py = y + (rows - 1 - r_top) * square_mm * MM
            c.rect(px, py, square_mm * MM, square_mm * MM, stroke=0, fill=1)


def _draw_charuco_image(c, x, y, spec):
    """把 OpenCV 生成的 ChArUco 位图按**精确 mm**贴进 PDF"""
    img, _ppm, _board = render_charuco(spec)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise BoardError("ChArUco PNG 编码失败")
    outer = board_outer_mm(spec)
    c.drawImage(ImageReader(io.BytesIO(buf.tobytes())),
                x, y, width=outer[0] * MM, height=outer[1] * MM)


def charuco_counts(spec):
    """返回 (marker 数, 内角点数)——直接取 OpenCV 板自身定义，避免硬编码出错"""
    board = cv2.aruco.CharucoBoard(spec["squares"], spec["square_mm"],
                                   spec["marker_mm"], aruco_dict(spec["dict"]))
    return len(board.getIds()), len(board.getChessboardCorners())


def _info_lines(spec):
    if spec["kind"] == "charuco":
        sx, sy = spec["squares"]
        n_mark, n_corner = charuco_counts(spec)
        lines = [
            "类型：ChArUco（OpenCV aruco）",
            "字典：{}   检测器：cv2.aruco.CharucoDetector".format(spec["dict"]),
            "方格数：{} × {}   方格边长：{:.1f} mm   marker 边长：{:.1f} mm".format(
                sx, sy, spec["square_mm"], spec["marker_mm"]),
            "marker 数：{}   内角点数：{}（= ({} - 1)×({} - 1)）".format(
                n_mark, n_corner, sx, sy),
            "板外框（打印后实测）：{:.1f} × {:.1f} mm".format(*board_outer_mm(spec)),
        ]
        if spec.get("tab"):
            tw, tl = spec["tab"]
            lines += [
                "用途：eye-to-hand —— 全局相机固定不动，看夹在夹爪上的此板",
                "夹持条 {:.0f}×{:.0f} mm（右侧虚线框）：沿虚线裁下，夹爪只夹这条细带，".format(
                    tw, tl),
                "板体露在夹爪外 —— 故板子尺寸不受夹爪开口限制",
            ]
        return lines
    ix, iy = spec["inner"]
    return [
        "类型：棋盘格（Chessboard）",
        "内角点数 patternSize = ({}, {})（检测时传这个值）".format(ix, iy),
        "方格边长：{:.1f} mm   格子数：{} × {}".format(spec["square_mm"], ix + 1,
                                                       iy + 1),
        "板外框（打印后实测）：{:.1f} × {:.1f} mm".format(*board_outer_mm(spec)),
    ]


def make_pdf(spec, out_dir):
    """生成单张标定板 PDF，返回路径"""
    if not REPORTLAB_AVAILABLE:
        raise BoardError("未安装 reportlab（pip install reportlab pillow）")
    pw, ph = PAPER[spec["paper"]]
    font = _cjk_font()
    path = os.path.join(out_dir, "{}_{}.pdf".format(
        spec["name"], spec["paper"].lower()))
    os.makedirs(out_dir, exist_ok=True)

    c = _canvas.Canvas(path, pagesize=(pw * MM, ph * MM))
    c.setTitle(spec["title"])

    ox, oy = board_outer_mm(spec)
    lines = _info_lines(spec)
    n = len(lines)
    LINE_H = 4.2
    FOOTER = 5.0

    # --- 垂直排版（自顶向下三段：标题+校验尺 / 板 / 参数+页脚）---
    # 顶部带：标题基线 ph-6，校验尺基线 ph-20（刻度朝上到 ph-17，文字到 ph-13）
    ruler_y = ph - 20.0
    band_top = ruler_y - 3.0              # 校验尺文字（ph-13）上方留白
    by_max = band_top - oy                # 板顶不得超过顶部带
    by_min = FOOTER + 6.0 + n * LINE_H    # 板底下方需容纳 n 行参数
    by = max(by_min, min((ph - oy) / 2.0, by_max))
    if by_min > by_max:                   # 极端情况（板比页面还高）兜底居中
        by = (ph - oy) / 2.0

    bx = (pw - ox) / 2.0

    # 标题
    c.setFont(font, 11)
    c.setFillColorRGB(0, 0, 0)
    c.drawCentredString(pw / 2.0 * MM, (ph - 6.0) * MM, spec["title"])

    # 1:1 校验尺（放在顶部带，整幅水平居中，不与板/夹持条重叠）
    _draw_ruler(c, (pw - 100.0) / 2.0 * MM, ruler_y * MM, 100.0, font=font)

    # 板四周加一圈细定位框（便于裁剪/贴合，不影响图形）
    c.setLineWidth(0.2)
    c.setStrokeColorRGB(0.6, 0.6, 0.6)
    c.rect((bx - 2.0) * MM, (by - 2.0) * MM, (ox + 4.0) * MM, (oy + 4.0) * MM,
           stroke=1, fill=0)

    if spec["kind"] == "charuco":
        _draw_charuco_image(c, bx * MM, by * MM, spec)
    else:
        _draw_chessboard_vector(c, bx * MM, by * MM, spec["inner"], spec["square_mm"])

    # 末端夹持板的「夹持条」：与板右边缘相接的虚线矩形，裁剪后板+条连成一体，
    # 夹爪只夹这条细带 ⇒ 板子尺寸不再受夹爪开口限制。
    if spec.get("tab"):
        tw, tl = spec["tab"]
        tx0 = bx + ox
        ty0 = by + (oy - tw) / 2.0
        c.saveState()
        c.setDash(2.0, 2.0)
        c.setLineWidth(0.3)
        c.setStrokeColorRGB(0.35, 0.35, 0.35)
        c.rect(tx0 * MM, ty0 * MM, tl * MM, tw * MM, stroke=1, fill=0)
        c.restoreState()
        c.setFont(font, 6.5)
        c.setFillColorRGB(0, 0, 0)
        c.drawString(tx0 * MM, (ty0 - 4.0) * MM,
                     "夹持条 {:.0f}×{:.0f} mm：沿虚线裁剪，夹爪夹此细带".format(tw, tl))

    # 参数说明（板下方，自上而下）
    c.setFont(font, 7.5)
    c.setFillColorRGB(0, 0, 0)
    ty = by - 7.0
    for line in lines:
        c.drawString(bx * MM, ty * MM, line)
        ty -= LINE_H

    # 页脚
    c.setFont(font, 7)
    c.drawCentredString(pw / 2.0 * MM, FOOTER * MM,
                        "打印设置务必选择「实际大小 / 100%」，切勿选「适应页面 / Fit to page」")
    c.showPage()
    c.save()
    return path


def pdf_pagesize_pt(path):
    """从 PDF 原始字节解析 MediaBox，返回**页面宽高** (w, h) pt（不依赖额外库）"""
    with open(path, "rb") as f:
        raw = f.read()
    m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]",
                  raw)
    if not m:
        return None
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return (x1 - x0, y1 - y0)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="make_calib_board.py",
        description="生成一比一（1:1）可打印的标定板 PDF（棋盘格 / ChArUco）")
    p.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    p.add_argument("--selftest", action="store_true", help="只做几何/检测自检，不写 PDF")
    args = p.parse_args(argv)

    if args.selftest:
        return selftest()

    if not CV2_AVAILABLE or not REPORTLAB_AVAILABLE:
        print("缺少依赖：需要 opencv-python + reportlab + pillow")
        return 2

    print("输出目录：{}".format(os.path.abspath(args.out)))
    rc = 0
    for spec in board_specs():
        path = make_pdf(spec, args.out)
        want = tuple(v * 72 / 25.4 for v in PAPER[spec["paper"]])
        got = pdf_pagesize_pt(path)
        ok = got is not None and all(abs(a - b) < 0.5 for a, b in zip(got, want))
        outer = board_outer_mm(spec)
        print("  {}  纸张={}  页面={}  板外框={:.1f}x{:.1f}mm  {}".format(
            os.path.basename(path), spec["paper"],
            "OK" if ok else "异常({})".format(got), outer[0], outer[1],
            "" if ok else "❌"))
        if not ok:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
