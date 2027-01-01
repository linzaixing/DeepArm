# -*- coding: utf-8 -*-
"""
DeepArm WebSocket 薄客户端（后台线程 + 最新帧缓存）

职责
----
把 arm_web 的 `/ws` 控制面封装成「一个后台线程持续收帧、任意线程可取最新状态」
的对象，供 LeRobot 适配器在 `get_observation()` 里做**非阻塞**读取，在
`send_action()` 里做线程安全的下发。

设计要点
--------
1. **串口单属主**：本模块**只**走 `ws://127.0.0.1:8010`，绝不 import
   `arm_control.transport`（否则与 arm_web 抢串口）。
2. **asyncio 跑在独立线程**：`websockets` 是 asyncio 库，但 LeRobot 的
   `Robot` 接口是同步的；故在专用线程里 `run_until_complete`，跨线程发送用
   `run_coroutine_threadsafe`。这样单连接上收发并发不会互踩（库本身非线程安全）。
3. **只保留最新帧**：状态推送 10 Hz（真机），RL 侧只需最新值，用锁保护一个
   `dict` 即可，不排队、不积压。
4. **年龄可查**：`age()` 返回最新帧的年龄（秒），供安全看门狗判断链路是否停滞。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import Future
from uuid import uuid4

try:  # websockets >= 13 的新 asyncio 实现
    from websockets.asyncio.client import connect as _ws_connect
except ImportError:  # websockets <= 12 的旧实现
    from websockets import connect as _ws_connect  # type: ignore

try:
    from websockets.exceptions import ConnectionClosed
except ImportError:  # 兜底：极老版本
    ConnectionClosed = OSError  # type: ignore


class DeepArmWsError(RuntimeError):
    """WS 客户端层的错误（连接失败 / 已关闭 / 发送失败）"""


class DeepArmWsClient:
    """
    后台线程维护 latest-frame 的 arm_web WS 客户端。

    典型用法::

        c = DeepArmWsClient("ws://127.0.0.1:8010/ws")
        c.connect(wait_state=5.0)          # 阻塞直到收到第一帧 state
        c.send({"type": "enable", "kp": 20.0, "kd": 1.0, "window": 0.6})
        state = c.latest()                 # 非阻塞取最新帧
        ...
        c.close()
    """

    def __init__(self, url: str, connect_timeout: float = 5.0,
                 log_size: int = 300):
        self.url = str(url)
        self.connect_timeout = float(connect_timeout)

        self._loop = None
        self._thread = None
        self._ws = None

        self._lock = threading.Lock()
        self._latest = None
        self._latest_t = 0.0
        self._frames = 0
        self._logs = deque(maxlen=int(log_size))
        self._target_requests = {}

        self._ready = threading.Event()
        self._ready_error = None
        self._closed = False

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def connect(self, wait_state: float = 5.0):
        """
        启动后台线程并连接。

        Args:
            wait_state: 连接建立后，再等多久「收到第一帧 state」；<=0 表示不等
        Raises:
            DeepArmWsError: 连接失败或超时未收到 state
        """
        if self._thread is not None:
            raise DeepArmWsError("connect() 只能调用一次；请先 close()")
        self._ready.clear()
        self._ready_error = None
        with self._lock:
            self._latest = None
            self._latest_t = 0.0
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="deeparm-ws-client", daemon=True)
        self._thread.start()

        if not self._ready.wait(timeout=self.connect_timeout):
            self.close()
            raise DeepArmWsError(
                "连接 {} 超时（{} s）".format(self.url, self.connect_timeout))
        if self._ready_error is not None:
            error = self._ready_error
            self.close()
            raise DeepArmWsError("连接 {} 失败：{}".format(self.url, error))

        if wait_state and wait_state > 0:
            try:
                self.wait_state(wait_state)
            except DeepArmWsError:
                self.close()
                raise

    def close(self, timeout: float = 2.0):
        """关闭连接并回收线程"""
        self._closed = True
        ws = self._ws
        loop = self._loop
        if ws is not None and loop is not None:
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), loop).result(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive():
                raise DeepArmWsError("旧 WebSocket 线程尚未退出，拒绝重新连接")
        self._thread = None
        self._ws = None
        self._ready.clear()
        self._ready_error = None
        with self._lock:
            self._latest = None
            self._latest_t = 0.0

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------
    # 状态读取
    # ------------------------------------------------------------------
    def wait_state(self, timeout: float = 5.0) -> dict:
        """阻塞等待「收到至少一帧 state」，返回该帧；超时抛错。"""
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None:
                    return dict(self._latest)
            if self._ready_error is not None:
                raise DeepArmWsError("WS 已断开：{}".format(self._ready_error))
            time.sleep(0.02)
        raise DeepArmWsError("等待 state 帧超时（{} s）".format(timeout))

    def latest(self):
        """返回最新 state 帧（副本）或 None。**非阻塞**。"""
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def age(self) -> float:
        """最新帧的年龄（秒）；从未收到过返回 inf。"""
        with self._lock:
            if not self._latest_t:
                return float("inf")
            return time.time() - self._latest_t

    @property
    def frames(self) -> int:
        with self._lock:
            return self._frames

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._closed

    def logs(self, n: int = 50) -> list:
        with self._lock:
            return list(self._logs)[-int(n):]

    # ------------------------------------------------------------------
    # 下发
    # ------------------------------------------------------------------
    def send(self, msg: dict, timeout: float = 2.0):
        """线程安全地下发一条 JSON 消息。"""
        ws = self._ws
        loop = self._loop
        if ws is None or loop is None or self._closed:
            raise DeepArmWsError("WS 未连接，无法下发：{}".format(msg.get("type")))
        payload = json.dumps(msg, allow_nan=False)
        try:
            asyncio.run_coroutine_threadsafe(ws.send(payload), loop).result(timeout)
        except Exception as exc:  # noqa: BLE001
            raise DeepArmWsError("下发失败 {}：{}: {}".format(
                msg.get("type"), type(exc).__name__, exc))

    def request_targets(self, targets, timeout: float = 2.0) -> dict:
        """Send one batch and wait for its admission receipt (not arrival)."""
        request_id = uuid4().hex
        result = Future()
        with self._lock:
            self._target_requests[request_id] = result
        try:
            self.send({"type": "set_target_batch", "request_id": request_id,
                       "targets": [{"id": int(mid), "pos": float(pos)} for mid, pos in targets.items()]},
                      timeout=timeout)
            return result.result(timeout=timeout)
        except TimeoutError as exc:
            raise DeepArmWsError("未收到关节批量回执；是否受理未知，请核对当前目标") from exc
        finally:
            with self._lock:
                self._target_requests.pop(request_id, None)

    # ------------------------------------------------------------------
    # 内部：asyncio 主循环（跑在后台线程）
    # ------------------------------------------------------------------
    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as exc:  # noqa: BLE001
            self._ready_error = "{}: {}".format(type(exc).__name__, exc)
        finally:
            self._ready.set()
            try:
                self._loop.close()
            except Exception:  # noqa: BLE001
                pass

    async def _main(self):
        try:
            ws = await _ws_connect(
                self.url, open_timeout=self.connect_timeout, max_size=16 * 1024 * 1024)
        except Exception as exc:  # noqa: BLE001
            self._ready_error = "{}: {}".format(type(exc).__name__, exc)
            return
        self._ws = ws
        self._ready.set()
        try:
            if self._closed:
                await ws.close()
                return
            async for raw in ws:
                if self._closed:
                    break
                self._handle(raw)
        except ConnectionClosed:
            pass
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._logs.append("{} 接收异常：{}: {}".format(
                    time.strftime("%H:%M:%S"), type(exc).__name__, exc))
        finally:
            self._ws = None
            with self._lock:
                self._latest = None
                self._latest_t = 0.0

    def _handle(self, raw):
        if isinstance(raw, (bytes, bytearray)):
            return  # 二进制帧（如 JPEG）本客户端不处理
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        kind = data.get("type")
        if kind == "state":
            with self._lock:
                self._latest = data
                self._latest_t = time.time()
                self._frames += 1
        elif kind == "log":
            with self._lock:
                self._logs.append(str(data.get("msg", "")))
        elif kind == "target_batch_result" and isinstance(data.get("request_id"), str):
            with self._lock:
                pending = self._target_requests.get(data["request_id"])
                if pending is not None and not pending.done():
                    pending.set_result(data)
        else:
            # traj_list / camera / grasp_result / temp_alarm 等：仅记日志
            with self._lock:
                self._logs.append("recv {}".format(kind))


# --------------------------------------------------------------------------
# 相机取帧（HTTP，不走 WS）
# --------------------------------------------------------------------------
def fetch_camera(cam_url: str, cam: str = "global", timeout: float = 2.0) -> bytes:
    """
    取一帧 JPEG 字节。

    Args:
        cam_url: 形如 ``http://127.0.0.1:8010/api/camera/snapshot``
        cam: ``"wrist"`` | ``"global"``
    Raises:
        DeepArmWsError: HTTP 失败或超时
    """
    url = "{}?cam={}".format(cam_url, cam)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, OSError) as exc:
        raise DeepArmWsError("取相机帧失败 {}：{}".format(url, exc))
