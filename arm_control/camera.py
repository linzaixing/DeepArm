# -*- coding: utf-8 -*-
"""
USB 相机接口（OpenCV）—— 末端夹爪相机取流 / 抓帧

用途
----
末端电机轴上装了一颗**普通 USB 摄像头**，用于拍摄夹爪状态（辅助抓取定位、
抓取结果复核、AI 多模态指令）。本模块把 OpenCV 的调用收敛到一个类里，
供命令行工具与网页控制工具复用。

设计要点
--------
1. **设备枚举**：OpenCV 没有可靠的设备列表接口，只能按索引逐个试开。
   Windows 下走 `CAP_DSHOW`（DirectShow）打开更快、更稳；
   打开失败再退回默认后端 / `CAP_MSMF`。
2. **MJPG 优先**：USB2 带宽有限，用 MJPG 压缩才能在 640×480 下跑满 30fps
   （默认 YUY2 在 1280×720 时往往掉到 5~10fps）。
3. **懒加载 cv2**：未装 opencv-python 时模块仍可导入，
   只是 `available=False`，方便离线自检与在无相机环境跑其它功能。
4. **资源必释放**：`close()` / 上下文管理器保证句柄释放，
   否则再次打开同一索引会失败（"设备被占用"）。

用法::

    python -m arm_control.camera --list                    # 枚举可用相机
    python -m arm_control.camera --preview --index 0       # 预览窗口（按 q 退出）
    python -m arm_control.camera --snapshot out.jpg        # 抓一帧存盘
    python -m arm_control.camera --selftest                # 离线自检
"""

from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


#: 默认参数
DEFAULT_INDEX = 0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
DEFAULT_FOURCC = "MJPG"

#: Windows 下优先使用的后端（顺序即优先级）
WINDOWS_BACKENDS = ("CAP_DSHOW", "CAP_MSMF")
LINUX_BACKENDS = ("CAP_V4L2", "CAP_ANY")


class CameraError(RuntimeError):
    pass


def _backend_flag(name: str):
    """把后端名字转成 cv2 常量；不存在则返回 None"""
    if cv2 is None:
        return None
    return getattr(cv2, name, None)


def _candidate_backends(preferred: str = None):
    """返回待尝试的后端常量列表（按平台）"""
    names = []
    if preferred:
        names.append(preferred)
    if sys.platform.startswith("win"):
        names.extend(WINDOWS_BACKENDS)
    elif sys.platform.startswith("linux"):
        names.extend(LINUX_BACKENDS)
    # ⚠️ Windows 下 CAP_ANY 就是「让 OpenCV 自己挑」，最终仍落到 MSMF —— 前面已经
    #    试过 MSMF 失败时再试一遍只是**白白多卡几秒**（打不开的索引尤其明显），
    #    所以已经试过 MSMF 就跳过 CAP_ANY。
    if not (sys.platform.startswith("win") and _backend_flag("CAP_MSMF") is not None):
        names.append("CAP_ANY")
    out = []
    for n in names:
        flag = _backend_flag(n)
        if flag is not None and flag not in out:
            out.append(flag)
    return out


def fourcc_to_int(text: str) -> int:
    """把 'MJPG' 这类四字符编码转成 OpenCV 的整型 fourcc"""
    if cv2 is None:
        raise CameraError("未安装 opencv-python")
    text = (text or "").ljust(4)[:4]
    return cv2.VideoWriter_fourcc(*text)


def int_to_fourcc(value: int) -> str:
    """把 OpenCV 的整型 fourcc 还原成字符串"""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return "?"
    if v <= 0:
        return "?"
    chars = [chr((v >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)


# --------------------------------------------------------------------------
# 相机
# --------------------------------------------------------------------------
class UsbCamera:
    """
    USB 相机封装。

    ⚠️ 同一索引同一时刻只能被一个进程打开；打开失败最常见的原因是
       上一个进程没释放（`close()`）或被其它软件（相机 App / 浏览器）占用。
    """

    def __init__(
        self,
        index: int = DEFAULT_INDEX,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
        fourcc: str = DEFAULT_FOURCC,
        backend: str = None,
        autofocus: bool = None,
    ):
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self.backend_name = backend
        self.autofocus = autofocus

        self._cap = None
        self._actual = {}
        self._warn = []

    # ---- 状态 ----
    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def actual(self) -> dict:
        """实际生效的宽/高/帧率/fourcc（驱动可能不接受请求值）"""
        return dict(self._actual)

    def warnings(self) -> list:
        return list(self._warn)

    def info(self) -> str:
        if not self.is_open:
            return "相机 #{} 未打开".format(self.index)
        a = self._actual
        return "相机 #{} {}x{} @ {:.0f}fps {}".format(
            self.index, a.get("width", "?"), a.get("height", "?"),
            a.get("fps", 0), a.get("fourcc", "?"))

    # ---- 打开 / 关闭 ----
    def open(self) -> bool:
        if not CV2_AVAILABLE:
            raise CameraError("未安装 opencv-python，请执行: pip install opencv-python")
        if self.is_open:
            return True

        errors = []
        for flag in _candidate_backends(self.backend_name):
            cap = None
            try:
                cap = cv2.VideoCapture(self.index, flag)
            except Exception as exc:  # noqa: BLE001
                errors.append("flag={}: {}".format(flag, exc))
                continue
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                errors.append("flag={}: 打不开".format(flag))
                continue

            self._cap = cap
            self._configure()
            if self.is_open:
                return True
            # 配置后反而失效 → 释放换下一个后端
            cap.release()
            self._cap = None
            errors.append("flag={}: 配置后失效".format(flag))

        raise CameraError("打开相机 #{} 失败：{}".format(self.index, "；".join(errors)))

    def _configure(self):
        """设置分辨率 / 帧率 / 编码（顺序很重要：先设 fourcc 再设分辨率）"""
        cap = self._cap
        if self.fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, fourcc_to_int(self.fourcc))
            except Exception as exc:  # noqa: BLE001
                self._warn.append("设置 FOURCC 失败：{}".format(exc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # 减少驱动缓冲，降低延迟（对实时抓取很重要）
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            pass
        if self.autofocus is not None and hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
            try:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.autofocus else 0)
            except Exception:  # noqa: BLE001
                pass

        self._actual = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "fourcc": int_to_fourcc(cap.get(cv2.CAP_PROP_FOURCC)),
        }
        if self._actual["width"] != self.width or self._actual["height"] != self.height:
            self._warn.append(
                "驱动未接受请求分辨率 {}x{}，实际 {}x{}".format(
                    self.width, self.height,
                    self._actual["width"], self._actual["height"]))

    def close(self):
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()

    # ---- 取流 ----
    def read(self, warmup: int = 0):
        """
        读一帧。

        Args:
            warmup: 先丢弃前 N 帧（刚打开时前几帧常为空白/曝光未收敛）

        Returns:
            (ok, frame) —— frame 为 BGR ndarray，失败时 (False, None)
        """
        if not self.is_open:
            raise CameraError("相机未打开")
        frame = None
        for _ in range(max(0, int(warmup)) + 1):
            ok, frame = self._cap.read()
            if not ok:
                frame = None
        return (frame is not None), frame

    def grab_jpeg(self, quality: int = 80, warmup: int = 0):
        """
        抓一帧并编码成 JPEG 字节（适合直接塞进 HTTP / 多模态 API）。

        Returns:
            bytes 或 None（读帧失败）
        """
        ok, frame = self.read(warmup=warmup)
        if not ok:
            return None
        return encode_jpeg(frame, quality=quality)

    def snapshot(self, path: str, quality: int = 90, warmup: int = 2) -> str:
        """抓一帧存成图片文件，返回路径"""
        data = self.grab_jpeg(quality=quality, warmup=warmup)
        if data is None:
            raise CameraError("抓帧失败（读不到图像）")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path


def encode_jpeg(frame, quality: int = 80):
    """BGR ndarray → JPEG bytes"""
    if cv2 is None:
        raise CameraError("未安装 opencv-python")
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, buf = cv2.imencode(".jpg", frame, params)
    if not ok:
        return None
    return buf.tobytes()


# --------------------------------------------------------------------------
# 设备枚举
# --------------------------------------------------------------------------
def enumerate_cameras(max_index: int = 8, backend: str = None,
                      warmup: bool = False, verbose: bool = False) -> list:
    """
    逐个索引试开，返回可用相机列表。

    ⚠️ 注意：OpenCV 无法区分"真实相机"与"虚拟/占用设备"，
       某些索引能打开但读不到帧（返回空），故 `warmup=True` 时
       会额外尝试读一帧，只有读到图像的才算可用（更慢但更准）。

    Returns:
        [{"index": int, "width": int, "height": int, "fps": float,
          "fourcc": str, "readable": bool}, ...]
    """
    if not CV2_AVAILABLE:
        raise CameraError("未安装 opencv-python，请执行: pip install opencv-python")

    found = []
    for idx in range(int(max_index)):
        cam = UsbCamera(index=idx, backend=backend)
        try:
            cam.open()
        except CameraError:
            continue
        entry = {"index": idx}
        entry.update(cam.actual)
        if warmup:
            ok, _frame = cam.read(warmup=2)
            entry["readable"] = bool(ok)
        else:
            entry["readable"] = None
        found.append(entry)
        cam.close()
        if verbose:
            print("  #{:<3} {}x{} @ {:.0f}fps {} readable={}".format(
                idx, entry.get("width"), entry.get("height"),
                entry.get("fps", 0.0), entry.get("fourcc"), entry["readable"]))
    return found


def open_first_available(max_index: int = 8, **kwargs):
    """返回第一个能打开的相机（`UsbCamera` 实例，已打开）；找不到返回 None"""
    if not CV2_AVAILABLE:
        raise CameraError("未安装 opencv-python")
    for idx in range(int(max_index)):
        cam = UsbCamera(index=idx, **kwargs)
        try:
            cam.open()
        except CameraError:
            continue
        ok, _frame = cam.read(warmup=2)
        if ok:
            return cam
        cam.close()
    return None


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  camera 离线自检")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    print("  [INFO] opencv 可用：{}".format(CV2_AVAILABLE))
    print("  [INFO] numpy   可用：{}".format(np is not None))
    if not CV2_AVAILABLE:
        print("\n  未安装 opencv-python，跳过编解码测试（pip install opencv-python）")
        print("  结果：模块可导入，功能不可用")
        return 1

    # 1) fourcc 转换往返
    val = fourcc_to_int("MJPG")
    check("fourcc MJPG 往返", int_to_fourcc(val) == "MJPG", int_to_fourcc(val))
    check("fourcc 非法值 → '?'", int_to_fourcc(0) == "?", int_to_fourcc(0))

    # 2) 后端候选列表
    backs = _candidate_backends()
    check("后端候选非空", len(backs) > 0, backs)

    # 3) JPEG 编解码（用合成帧，不需要相机）
    frame = np.zeros((48, 64, 3), dtype="uint8")
    frame[:, :, 1] = 200  # 绿色
    data = encode_jpeg(frame, quality=80)
    check("encode_jpeg 返回字节", isinstance(data, (bytes, bytearray)) and len(data) > 0,
          type(data))
    check("JPEG 魔数 FFD8", bytes(data[:2]) == b"\xff\xd8", bytes(data[:2]).hex())
    check("JPEG 结尾 FFD9", bytes(data[-2:]) == b"\xff\xd9", bytes(data[-2:]).hex())
    decoded = cv2.imdecode(np.frombuffer(data, dtype="uint8"), cv2.IMREAD_COLOR)
    check("imdecode 尺寸一致", decoded is not None and decoded.shape == frame.shape,
          None if decoded is None else decoded.shape)

    # 4) 未打开时 read 应报错
    cam = UsbCamera(index=999)
    try:
        cam.read()
        check("未打开 read 报错", False, "未报错")
    except CameraError:
        check("未打开 read 报错", True)
    check("未打开 is_open=False", not cam.is_open)
    check("未打开 info 可读", "未打开" in cam.info(), cam.info())
    cam.close()  # 幂等，不应抛错
    check("close 幂等", True)

    # 5) 真实设备枚举（有相机才有结果，不算失败）
    try:
        cams = enumerate_cameras(max_index=4)
        print("  [INFO] 枚举到 {} 个可打开设备：{}".format(
            len(cams), [c["index"] for c in cams]))
    except CameraError as exc:
        print("  [INFO] 枚举跳过：{}".format(exc))

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_list(max_index: int, backend: str) -> int:
    if not CV2_AVAILABLE:
        print("未安装 opencv-python，请执行: pip install opencv-python")
        return 2
    print("=" * 68)
    print("  USB 相机枚举（逐个索引试开 + 试读一帧）")
    print("=" * 68)
    cams = enumerate_cameras(max_index=max_index, backend=backend,
                             warmup=True, verbose=True)
    if not cams:
        print("\n  未找到可用相机。")
        print("  排查：1) USB 是否插好  2) 是否被其它程序占用  3) 换个 --max-index")
        return 1
    usable = [c for c in cams if c.get("readable")]
    print("\n  可读帧的相机索引：{}".format([c["index"] for c in usable] or "无"))
    return 0 if usable else 1


def cmd_preview(index: int, width: int, height: int, fps: int, backend: str,
                seconds: float) -> int:
    if not CV2_AVAILABLE:
        print("未安装 opencv-python")
        return 2
    cam = UsbCamera(index=index, width=width, height=height, fps=fps, backend=backend)
    with cam:
        print(cam.info())
        for w in cam.warnings():
            print("  [警告] " + w)
        print("按 q 退出；--seconds 到点自动退出")
        t0 = time.time()
        n = 0
        t_last = t0
        while True:
            ok, frame = cam.read()
            if not ok:
                print("  读帧失败")
                break
            n += 1
            if time.time() - t_last >= 1.0:
                print("  {:.1f} fps".format(n / (time.time() - t_last)))
                n = 0
                t_last = time.time()
            cv2.imshow("arm_control.camera  (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if seconds > 0 and time.time() - t0 >= seconds:
                break
    cv2.destroyAllWindows()
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="USB 相机接口（OpenCV）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m arm_control.camera --list
  python -m arm_control.camera --preview --index 0
  python -m arm_control.camera --snapshot out.jpg --width 1280 --height 720
  python -m arm_control.camera --selftest
""",
    )
    p.add_argument("--list", action="store_true", help="枚举可用相机")
    p.add_argument("--preview", action="store_true", help="预览窗口")
    p.add_argument("--snapshot", default=None, help="抓一帧存到指定路径")
    p.add_argument("--index", type=int, default=DEFAULT_INDEX, help="相机索引（默认 0）")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="宽度")
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="高度")
    p.add_argument("--fps", type=int, default=DEFAULT_FPS, help="帧率")
    p.add_argument("--fourcc", default=DEFAULT_FOURCC, help="像素格式（默认 MJPG）")
    p.add_argument("--backend", default=None, help="强制后端（如 CAP_DSHOW）")
    p.add_argument("--max-index", type=int, default=8, help="枚举时最大索引")
    p.add_argument("--seconds", type=float, default=0.0, help="预览时长秒（0=手动退出）")
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.list:
        return cmd_list(args.max_index, args.backend)
    if args.preview:
        return cmd_preview(args.index, args.width, args.height, args.fps,
                           args.backend, args.seconds)
    if args.snapshot:
        if not CV2_AVAILABLE:
            print("未安装 opencv-python")
            return 2
        cam = UsbCamera(index=args.index, width=args.width, height=args.height,
                        fps=args.fps, fourcc=args.fourcc, backend=args.backend)
        with cam:
            print(cam.info())
            path = cam.snapshot(args.snapshot)
            print("已保存：{}".format(path))
        return 0
    parse_args(["--help"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
