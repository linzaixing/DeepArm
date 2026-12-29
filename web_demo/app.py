"""
FastAPI backend for the rs-00 motor web demo.
rs-00 电机网页 demo 后端

Exposes:
    GET  /                  -> static index.html
    GET  /api/status        -> current backend snapshot
    POST /api/connect       -> connect backend (hardware or simulator)
    POST /api/disconnect    -> disconnect backend
    WS   /ws                -> bidirectional control + streamed feedback

WebSocket protocol (JSON):

  client -> server:
    {"type": "connect", "hardware": false, "channel": "can0",
     "motor_id": 1, "model": "rs-00"}
    {"type": "disconnect"}
    {"type": "enable"}
    {"type": "disable"}
    {"type": "set_mode", "mode": 0}
    {"type": "control", "params": {...}}      # params depend on current mode
    {"type": "start_demo", "demo": "mit_sine", "params": {...}}
    {"type": "stop_demo"}
    {"type": "emergency_stop"}
    {"type": "start_stream"}
    {"type": "stop_stream"}

  server -> client:
    {"type": "feedback", "t": ..., ...status}
    {"type": "status", ...status}
    {"type": "log", "level": "info|warn|error", "msg": "..."}
    {"type": "demo_started", "demo": "..."}
    {"type": "demo_finished", "demo": "..."}
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import base64
import json
import math
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .motor_interface import (
    KD_LIMIT,
    KP_LIMIT,
    MODE_CURRENT,
    MODE_CSP,
    MODE_MIT,
    MODE_PP,
    MODE_VELOCITY,
    POS_LIMIT,
    TORQUE_LIMIT,
    VEL_LIMIT,
    create_backend,
    list_serial_ports,
)
from .simulator import MODE_NAMES

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Stream feedback at this rate when active.
STREAM_HZ = 50.0
# High-rate control loop for demo trajectories.
DEMO_HZ = 100.0

# --------------------------------------------------------------------------
# "两只老虎" (Frère Jacques) — note frequencies & score
# --------------------------------------------------------------------------
# Equal-temperament frequencies (Hz) for C major, 4th octave.
NOTE_FREQS: dict[str, float] = {
    # Low octave (for motor music — keeps freq < 262 Hz so 1 kHz
    # control rate gives ≥ 3.8 samples/cycle → accurate pitch).
    "C3": 130.81, "D3": 146.83, "E3": 164.81, "F3": 174.61,
    "G3": 196.00, "A3": 220.00, "Bb3": 233.08, "B3": 246.94,
    # Mid octave
    "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23,
    "G4": 392.00, "A4": 440.00, "B4": 493.88, "C5": 523.25,
    "rest": 0.0,
}
# Score: (note name, beats). 1 beat = 1 quarter note.
TWO_TIGERS_SCORE: list[tuple[str, float]] = [
    # 两只老虎，两只老虎
    ("C4", 1), ("D4", 1), ("E4", 1), ("C4", 1),
    ("C4", 1), ("D4", 1), ("E4", 1), ("C4", 1),
    # 跑得快，跑得快
    ("E4", 1), ("F4", 1), ("G4", 2),
    ("E4", 1), ("F4", 1), ("G4", 2),
    # 一只没有耳朵，一只没有尾巴
    ("G4", 0.5), ("A4", 0.5), ("G4", 0.5), ("F4", 0.5), ("E4", 1), ("C4", 1),
    ("G4", 0.5), ("A4", 0.5), ("G4", 0.5), ("F4", 0.5), ("E4", 1), ("C4", 1),
    # 真奇怪，真奇怪
    ("D4", 1), ("G3", 1), ("C4", 2),
    ("D4", 1), ("G3", 1), ("C4", 2),
]

# 《山风山风等等我》— 万海东 (高潮/副歌部分)
# 简谱来源：用户对照琴魂网简谱校正，调号 1=C, 4/4拍, J=94
# 演奏低一个八度 (C3-C4) 以确保 1kHz 控制率下音调准确
MOUNTAIN_WIND_SCORE: list[tuple[str, float]] = [
    # === 第一段副歌 ===
    # 山风山风等等我: 6 6 6 6 2 2 5 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("A3", 0.5),
    ("D3", 0.5), ("D3", 0.5), ("G3", 0.5), ("G3", 0.5),
    # 带我去山那头: 5 3 3 5 7 6 0
    ("G3", 0.5), ("E3", 0.5), ("E3", 0.5), ("G3", 0.5),
    ("B3", 1), ("A3", 0.5), ("rest", 0.5),
    # 看看外面的世界: 6 6 6 6 1' 6 5 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("A3", 0.5),
    ("C4", 0.5), ("A3", 0.5), ("G3", 0.5), ("G3", 0.5),
    # 山河多锦绣: 5 5 3 2 3 0 3
    ("G3", 0.5), ("G3", 0.5), ("E3", 0.5), ("D3", 0.5),
    ("E3", 0.5), ("rest", 0.5), ("E3", 1),
    # 和夕阳并肩走: 6 6 6 3 2 0 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("E3", 0.5),
    ("D3", 0.5), ("rest", 0.5), ("G3", 1),
    # 往事挥着手: 3 5 2 1 6 0
    ("E3", 0.5), ("G3", 0.5), ("D3", 0.5), ("C3", 0.5),
    ("A3", 1), ("rest", 1),
    # 我想任性要一回自由: 6 5 6 1' 2 7 7 7
    ("A3", 0.5), ("G3", 0.5), ("A3", 0.5), ("C4", 0.5),
    ("D3", 0.5), ("B3", 0.5), ("B3", 0.5), ("B3", 0.5),
    ("A3", 2),

    # === 第二段副歌 ===
    # 山风山风等等我: 6 6 6 6 2 2 5 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("A3", 0.5),
    ("D3", 0.5), ("D3", 0.5), ("G3", 0.5), ("G3", 0.5),
    # 带我去山那头: 5 3 3 5 7 6 0
    ("G3", 0.5), ("E3", 0.5), ("E3", 0.5), ("G3", 0.5),
    ("B3", 1), ("A3", 0.5), ("rest", 0.5),
    # 听听外面的故事: 6 6 6 6 1' 6 5 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("A3", 0.5),
    ("C4", 0.5), ("A3", 0.5), ("G3", 0.5), ("G3", 0.5),
    # 岁月多温柔: 5 5 3 2 3 0 3
    ("G3", 0.5), ("G3", 0.5), ("E3", 0.5), ("D3", 0.5),
    ("E3", 0.5), ("rest", 0.5), ("E3", 1),
    # 和月亮醉个酒: 6 6 6 3 2 0 5
    ("A3", 0.5), ("A3", 0.5), ("A3", 0.5), ("E3", 0.5),
    ("D3", 0.5), ("rest", 0.5), ("G3", 1),
    # 跟狂风不回头: 3 5 2 1 6 0
    ("E3", 0.5), ("G3", 0.5), ("D3", 0.5), ("C3", 0.5),
    ("A3", 1), ("rest", 1),
    # 把人生苦乐活通透: 6 5 6 1' 2 7 7 7
    ("A3", 0.5), ("G3", 0.5), ("A3", 0.5), ("C4", 0.5),
    ("D3", 0.5), ("B3", 0.5), ("B3", 0.5), ("B3", 0.5),
    ("A3", 2),
]

from typing import List, Tuple

# 《小村庄月弯弯》— 晚月moon (副歌/高潮部分)
# 调号 1=C, 4/4拍, BPM≈70
# 简谱映射: 低音5→G3 6→A3 7→B3 | 中音1→C4 2→D4 3→E4 | 0→休止
# 注: E4=330Hz 在 1kHz 控制率下约 3 个采样点，音色稍粗但音高准确
MOON_VILLAGE_SCORE: List[Tuple[str, float]] = [
    # === 副歌（高潮） ===
    # 小村庄月弯弯小河流水声潺潺: 2 1 6 1 [6] 5 6 7 1 7 6 5 6 6
    ("D4", 0.5), ("C4", 0.5), ("A3", 0.5), ("C4", 0.5),
    ("A3", 0.5),
    ("G3", 0.5), ("A3", 0.5), ("B3", 0.5),
    ("C4", 0.5), ("B3", 0.5), ("A3", 0.5), ("G3", 0.5),
    ("A3", 0.5), ("A3", 1.5),

    # 风轻扬云舒卷我家就在山那边: 6 6 3 3 2 1 2 3 5 6 3 2 2 3 3
    ("A3", 0.5), ("A3", 0.5), ("E4", 0.5), ("E4", 0.5),
    ("D4", 0.5), ("C4", 0.5), ("D4", 0.5), ("E4", 0.5),
    ("G3", 0.5), ("A3", 0.5), ("E4", 0.5), ("D4", 0.5),
    ("D4", 0.5), ("E4", 0.5), ("E4", 1.0),

    # 那片金色的麦田在记忆里浮现: 3 2 2 1 6 2 1 [6] 2 1 7 1 7 6 5 6
    ("E4", 0.5), ("D4", 0.5), ("D4", 0.5), ("C4", 0.5),
    ("A3", 0.5), ("D4", 0.5), ("C4", 0.5),
    ("A3", 0.5),
    ("D4", 0.5), ("C4", 0.5), ("B3", 0.5), ("C4", 0.5),
    ("B3", 0.5), ("A3", 0.5), ("G3", 0.5), ("A3", 0.5),

    # 田野的虫鸣声唤醒我的童年: 3 6 6 5 3 2 2 1 2 3 5 2 3
    ("E4", 0.5), ("A3", 0.5), ("A3", 0.5), ("G3", 0.5),
    ("E4", 0.5), ("D4", 0.5), ("D4", 0.5), ("C4", 0.5),
    ("D4", 0.5), ("E4", 0.5), ("G3", 0.5), ("D4", 0.5),
    ("E4", 2.0),
]

# 《超级玛丽》地面主题曲 (Super Mario Bros. Overworld Theme)
# 作曲: 近藤浩治 (Koji Kondo), C大调, 4/4拍, BPM≈200
# 原曲音域 G4-A5 (392-880Hz)，降八度到 G3-A4 (196-440Hz)
# 需 control_hz=2000 以确保 A4=440Hz 有 4.5 个采样点 (1000Hz 仅 2.3 个)
# 简谱映射: 低音3→E3 5→G3 6→A3 7→B3 b7→Bb3 | 中音1→C4 2→D4 3→E4 4→F4 5→G4 6→A4
MARIO_SCORE: List[Tuple[str, float]] = [
    # === 标志性开头: E5 E5 (rest) E5 C5 E5 G5 (rest) G4 (rest) ===
    ("E4", 0.5), ("E4", 0.25), ("rest", 0.25),
    ("E4", 0.5), ("C4", 0.25), ("E4", 0.5),
    ("G4", 0.75), ("rest", 0.25),
    ("G3", 0.75), ("rest", 0.25),
    # === 第二段: C5 G4 E4 A4 B4 Bb4 A4 G4 E5 G5 A5 F5 G5 ===
    ("C4", 0.25), ("G3", 0.25), ("E3", 0.5),
    ("A3", 0.25), ("B3", 0.25), ("Bb3", 0.25), ("A3", 0.25),
    ("G3", 0.25), ("E4", 0.25), ("G4", 0.25), ("A4", 0.25),
    ("F4", 0.25), ("G4", 0.25),
    # === 第三段: E5 C5 D5 B4 (hold) ===
    ("E4", 0.25), ("C4", 0.25), ("D4", 0.25), ("B3", 0.75),
    # === 重复第二段 ===
    ("C4", 0.25), ("G3", 0.25), ("E3", 0.5),
    ("A3", 0.25), ("B3", 0.25), ("Bb3", 0.25), ("A3", 0.25),
    ("G3", 0.25), ("E4", 0.25), ("G4", 0.25), ("A4", 0.25),
    ("F4", 0.25), ("G4", 0.25),
    # === 重复第三段 ===
    ("E4", 0.25), ("C4", 0.25), ("D4", 0.25), ("B3", 0.75),
    # === 结尾: G4 E4 D4 E4 C4 (hold) ===
    ("G3", 0.25), ("E3", 0.25), ("D3", 0.25), ("E3", 0.25),
    ("C3", 1.0),
]


class BackendManager:
    """Holds the current backend and orchestrates streaming / demo loops."""

    def __init__(self) -> None:
        self.backend = None
        self.clients: set[WebSocket] = set()
        self._stream_task: asyncio.Task | None = None
        self._demo_task: asyncio.Task | None = None
        self._streaming = False
        self._t0 = time.perf_counter()
        # Signal flag for stopping the music demo's inner control loop
        # (which runs in a worker thread and can't see asyncio.CancelledError).
        self._demo_stop_event = threading.Event()
        self._command_lock = asyncio.Lock()
        self._stop_lock = asyncio.Lock()
        self._connecting = False
        self._motion_epoch = 0
        self._stop_state = "idle"
        self._feedback_cache = None
        self._feedback_time = None
        self._feedback_sequence = 0
        self._voice_pending = {}
        self._voice_revision = 0

    # ---------------------------------------------------- helpers
    @property
    def connected(self) -> bool:
        return self.backend is not None and self.backend.is_connected

    def _snapshot(self) -> dict:
        age = None if self._feedback_time is None else time.monotonic() - self._feedback_time
        valid = self.connected and age is not None and age <= .75
        snap = dict.fromkeys(("position", "velocity", "torque", "temperature", "iq", "vbus", "pos_ref", "vel_ref"))
        if valid:
            snap.update(self._feedback_cache or {})
        mode = getattr(self.backend, "run_mode", None)
        snap.update(connected=self.connected, enabled=getattr(self.backend, "enabled", False), run_mode=mode,
                    mode_name=MODE_NAMES.get(mode, "未连接" if not self.connected else "未知"),
                    is_hardware=getattr(self.backend, "is_hardware", False), feedback_valid=bool(valid),
                    feedback_age_s=age, feedback_sequence=self._feedback_sequence)
        snap["t"] = time.perf_counter() - self._t0
        snap["streaming"] = self._streaming
        snap["stop_state"] = self._stop_state
        snap["demo_running"] = (
            self._demo_task is not None and not self._demo_task.done()
        )
        return snap

    async def status(self):
        """Read in a worker when the bus is idle; cached snapshots never poll it."""
        backend = self.backend
        if (not self.connected or self._command_lock.locked() or self._stop_lock.locked()
                or (self._demo_task is not None and not self._demo_task.done())):
            return self._snapshot()
        async with self._command_lock:
            try:
                sample = await self._demo_io(backend.read_status)
                if not all(type(sample.get(key)) in (float, int) and math.isfinite(sample[key])
                           for key in ("position", "velocity", "torque")):
                    raise ValueError("无有效位置、速度或力矩反馈")
            except Exception as exc:
                self._feedback_cache = self._feedback_time = None
                print(f"[warn] read_status failed: {exc}")
            else:
                if self.backend is backend:
                    self._feedback_cache, self._feedback_time = sample, time.monotonic()
                    self._feedback_sequence += 1
        return self._snapshot()

    def _invalidate_voice(self):
        self._voice_revision += 1
        self._voice_pending.clear()

    def _clear_feedback(self):
        self._feedback_cache = self._feedback_time = None

    async def _broadcast(self, message: dict) -> None:
        """Send a JSON message to every connected WebSocket client."""
        if not self.clients:
            return
        text = json.dumps(message, ensure_ascii=False)
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def _log(self, level: str, msg: str) -> None:
        print(f"[{level}] {msg}")
        await self._broadcast({"type": "log", "level": level, "msg": msg})

    # ---------------------------------------------------- connect
    async def connect(
        self, hardware: bool, channel: str, motor_id: int, model: str,
        interface: str = "socketcan", tty_baudrate: int = 921600,
    ) -> None:
        if self.backend is not None or self._connecting or self._stop_lock.locked():
            await self._log("warn", "后端已连接，请先断开")
            return
        self._connecting = True
        try:
            backend = await asyncio.to_thread(
                create_backend,
                use_hardware=hardware,
                channel=channel,
                motor_id=motor_id,
                model=model,
                interface=interface,
                tty_baudrate=tty_baudrate,
            )
            await asyncio.to_thread(backend.connect)
            self.backend = backend
            self._clear_feedback()
            self._invalidate_voice()
            self._stop_state = "idle"
        except Exception as exc:
            await self._log("error", f"连接失败: {exc}")
            return
        finally:
            self._connecting = False
        if backend.is_hardware:
            extra = f"interface={interface}, channel={channel}"
            if interface in ("slcan", "robstride_at"):
                extra += f", tty_baudrate={tty_baudrate}"
            await self._log("info", f"已连接 (真机) model={model} id={motor_id}, {extra}")
        else:
            await self._log("info", f"已连接 (仿真器) model={model} id={motor_id}")
        await self._broadcast({"type": "status", **await self.status()})

    async def disconnect(self) -> None:
        if self._connecting or self.backend is None:
            return
        async with self._stop_lock:
            self._motion_epoch += 1
            if not await self.stop_demo():
                return
            self.stop_stream()
            async with self._command_lock:
                if self.backend is None or not await self._disable_backend():
                    return
                try:
                    await self._demo_io(self.backend.disconnect)
                except Exception as exc:
                    await self._log("error", f"断开失败: {exc}")
                    return
                self.backend = None
                self._clear_feedback()
        await self._log("info", "已断开")
        await self._broadcast({"type": "status", **self._snapshot()})

    # ---------------------------------------------------- control
    async def enable(self) -> None:
        if not self._require() or not self._manual_allowed(self.backend, self._motion_epoch):
            await self._log("warn", "[MOTION_BLOCKED] 未连接、正在停止或上次停止未确认")
            return
        backend, epoch = self.backend, self._motion_epoch
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                async with self._command_lock:
                    if not self._manual_allowed(backend, epoch):
                        return
                    await self._demo_io(backend.enable)
                    self._invalidate_voice()
                    self._clear_feedback()
                if epoch != self._motion_epoch:
                    return
                self._stop_state = "idle"
                await self._log("info", "电机已使能")
                await self._broadcast({"type": "status", **self._snapshot()})
                return
            except Exception as exc:
                if attempt < max_retries:
                    await self._log("warn", f"使能失败(第{attempt}次): {exc}，重试中…")
                    await asyncio.sleep(0.5)
                else:
                    await self._log("error", f"使能失败(已重试{max_retries}次): {exc}")

    async def disable(self) -> None:
        await self.emergency_stop()

    async def set_mode(self, mode: int) -> None:
        if not self._require() or self._stop_lock.locked() or self._stop_state == "unconfirmed":
            return
        backend, epoch = self.backend, self._motion_epoch
        try:
            async with self._command_lock:
                if not self._manual_allowed(backend, epoch):
                    return
                await self._demo_io(backend.set_run_mode, mode)
                self._invalidate_voice()
                self._clear_feedback()
        except Exception as exc:
            await self._log("error", f"切换模式失败: {exc}")
            return
        await self._log("info", f"切换到模式 {mode} ({MODE_NAMES.get(mode, '?')})")
        await self._broadcast({"type": "status", **self._snapshot()})

    async def control(self, params: dict) -> None:
        """Apply a single control command for the current run mode."""
        if not self._require():
            return
        if not self.backend.enabled:
            await self._log("warn", "电机未使能，命令被忽略")
            return
        backend, epoch = self.backend, self._motion_epoch
        try:
            async with self._command_lock:
                if not self._manual_allowed(backend, epoch) or not backend.enabled:
                    return
                await self._demo_io(self._apply_control, backend, backend.run_mode, params)
        except Exception as exc:
            await self._log("error", f"控制命令失败: {exc}")

    def _manual_allowed(self, backend, epoch):
        return (self.backend is backend and self._motion_epoch == epoch
                and not self._stop_lock.locked() and self._stop_state != "unconfirmed"
                and (self._demo_task is None or self._demo_task.done()))

    def _apply_control(self, b, mode: int, params: dict) -> None:
        if mode == MODE_MIT:
            b.write_operation_frame(
                position=float(params.get("position", 0.0)),
                kp=float(params.get("kp", 0.0)),
                kd=float(params.get("kd", 0.0)),
                velocity=float(params.get("velocity", 0.0)),
                torque=float(params.get("torque", 0.0)),
            )
        elif mode == MODE_PP:
            b.move_to_position_pp(
                position=float(params.get("position", 0.0)),
                velocity_max=params.get("vel_max"),
                acceleration=params.get("acc_set"),
            )
        elif mode == MODE_CSP:
            b.move_to_position_csp(
                position=float(params.get("position", 0.0)),
                velocity_limit=params.get("limit_spd"),
            )
        elif mode == MODE_VELOCITY:
            b.set_target_velocity(
                velocity=float(params.get("velocity", 0.0)),
                acceleration=params.get("acc_rad"),
                current_limit=params.get("limit_cur"),
            )
        elif mode == MODE_CURRENT:
            b.set_target_current(iq=float(params.get("iq", 0.0)))

    async def _disable_backend(self) -> bool:
        backend = self.backend
        try:
            await self._demo_io(backend.disable)
            if backend.enabled:
                raise RuntimeError("驱动仍报告使能")
        except Exception as exc:
            self._stop_state = "unconfirmed"
            await self._log("error", f"[STOP_UNCONFIRMED] 失能未确认：{exc}")
            return False
        self._stop_state = "disabled"
        return True

    async def emergency_stop(self) -> bool:
        async with self._stop_lock:
            self._motion_epoch += 1
            self._stop_state = "stopping"
            self._clear_feedback()
            self.stop_stream()
            drained = await self.stop_demo()
            if self.backend is None:
                self._stop_state = "idle"
                return False
            try:
                # Bound waiting for any previous command, not the lifetime of
                # the new synchronous disable write itself.
                await asyncio.wait_for(self._command_lock.acquire(), timeout=2)
            except TimeoutError:
                stopped = False
                self._stop_state = "unconfirmed"
                await self._log("error", "[STOP_UNCONFIRMED] 仍有总线命令在执行")
            else:
                try:
                    stopped = await self._disable_backend()
                finally:
                    self._command_lock.release()
            if not drained:
                self._stop_state = "unconfirmed"
            if stopped and drained:
                await self._log("warn", "紧急停止：失能应答已收到")
                await self._broadcast({"type": "demo_finished"})
            if stopped and drained:
                await self._broadcast({"type": "status", **self._snapshot()})
            else:
                await self._broadcast({"type": "stop_unconfirmed", "stop_state": "unconfirmed"})
            return stopped and drained

    async def ping(self) -> None:
        """Probe the motor with a GET_DEVICE_ID frame to verify the link."""
        if not self._require():
            await self._log("warn", "未连接，无法 ping")
            return
        ok = await asyncio.to_thread(self.backend.ping)
        if ok:
            await self._log("info", "Ping 成功：电机已响应")
        else:
            await self._log("error", "Ping 失败：电机无响应，请检查 COM 口 / 波特率 / ID / 接线 / 供电")
        await self._broadcast({"type": "ping", "ok": ok})

    # ---------------------------------------------------- streaming
    def start_stream(self) -> None:
        if self._streaming:
            return
        self._streaming = True
        self._stream_task = asyncio.create_task(self._stream_loop())

    def stop_stream(self) -> None:
        self._streaming = False
        if self._stream_task and not self._stream_task.done():
            self._stream_task.cancel()
            self._stream_task = None

    async def _stream_loop(self) -> None:
        # Hardware backends need a much slower poll rate: each read_status()
        # sends 5 CAN request-response cycles, and the motor needs time to
        # reply. The simulator can easily handle 50 Hz.
        if self.backend is not None and getattr(self.backend, "is_hardware", False):
            period = 1.0 / 10.0  # 10 Hz for real hardware
        else:
            period = 1.0 / STREAM_HZ  # 50 Hz for simulator
        while self._streaming:
            try:
                if self.backend is not None and self.backend.is_connected:
                    snap = await self.status()
                    snap["t"] = time.perf_counter() - self._t0
                    snap["type"] = "feedback"
                    snap["streaming"] = True
                    snap["demo_running"] = (
                        self._demo_task is not None
                        and not self._demo_task.done()
                    )
                    await self._broadcast(snap)
            except Exception as exc:
                await self._log("error", f"流式反馈异常: {exc}")
            await asyncio.sleep(period)

    # ---------------------------------------------------- demos
    async def _demo_io(self, call, *args):
        work = asyncio.create_task(asyncio.to_thread(call, *args))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            # A cancelled coroutine is not a cancelled synchronous bus write.
            with suppress(Exception):
                await work
            raise

    async def start_demo(self, demo: str, params: dict, *, voice_revision=None) -> bool:
        if not self._require() or self._stop_lock.locked() or self._stop_state == "unconfirmed":
            return False
        backend, epoch = self.backend, self._motion_epoch
        async with self._command_lock:
            if (not self._manual_allowed(backend, epoch) or not backend.enabled
                    or (voice_revision is not None and self._voice_revision != voice_revision)):
                await self._log("warn", "[MOTION_BLOCKED] 演示仍占用设备、已停止或电机未使能")
                return False
            self._stream_was_running = self._streaming
            if self._streaming:
                self.stop_stream()
            self._demo_stop_event.clear()
            self._invalidate_voice()
            self._clear_feedback()
            self._demo_task = asyncio.create_task(self._run_demo(demo, params))
        await self._broadcast({"type": "demo_started", "demo": demo})
        return True

    async def stop_demo(self) -> bool:
        self._invalidate_voice()
        was_stopping = self._demo_stop_event.is_set()
        self._demo_stop_event.set()
        task = self._demo_task
        if task is not None and not task.done():
            if not was_stopping:
                task.cancel()
            done, _ = await asyncio.wait([task], timeout=2)
            if not done:
                self._stop_state = "unconfirmed"
                await self._log("error", "[STOP_UNCONFIRMED] 演示写入未退出，保留运动占用")
                return False
        if self._demo_task is task:
            self._demo_task = None
        return self._stop_state != "unconfirmed"

    async def _run_demo(self, demo: str, params: dict) -> None:
        period = 1.0 / DEMO_HZ
        try:
            if demo == "mit_sine":
                await self._demo_mit_sine(params, period)
            elif demo == "mit_step":
                await self._demo_mit_step(params, period)
            elif demo == "csp_sine":
                await self._demo_csp_sine(params, period)
            elif demo == "velocity_step":
                await self._demo_velocity_step(params)
            elif demo == "current_step":
                await self._demo_current_step(params)
            elif demo == "pp_tour":
                await self._demo_pp_tour(params)
            elif demo == "music":
                await self._demo_music(params, TWO_TIGERS_SCORE, "两只老虎")
            elif demo == "music_mountain_wind":
                await self._demo_music(params, MOUNTAIN_WIND_SCORE, "山风山风等等我")
            elif demo == "music_moon_village":
                await self._demo_music(params, MOON_VILLAGE_SCORE, "小村庄月弯弯")
            elif demo == "music_mario":
                await self._demo_music(params, MARIO_SCORE, "超级玛丽")
            elif demo == "grip_control":
                await self._demo_grip_control(params)
            elif demo == "grip_release":
                await self._run_grip_release()
            else:
                await self._log("error", f"未知演示: {demo}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._log("error", f"演示异常: {exc}")
        finally:
            # zero out force-producing targets before exiting the demo
            if not self._stop_lock.locked():
                try:
                    if self.backend is not None and self.backend.enabled:
                        await self._safe_zero()
                except Exception as exc:
                    self._stop_state = "unconfirmed"
                    await self._log("error", f"[STOP_UNCONFIRMED] 演示收尾失败：{exc}")
            if self._stop_state != "unconfirmed" and not self._stop_lock.locked():
                await self._broadcast({"type": "demo_finished"})
                if self.clients:
                    await self._broadcast({"type": "status", **self._snapshot()})
            # Resume the streaming loop if it was active before the demo.
            if getattr(self, "_stream_was_running", False) and not self._stop_lock.locked():
                self._stream_was_running = False
                self.start_stream()

    async def _safe_zero(self) -> None:
        mode = self.backend.run_mode
        if mode == MODE_MIT:
            # Send a zero-torque MIT frame holding the current position.
            # Use write_and_read so the status response is consumed
            # atomically — a bare read_operation_frame would time out
            # because the motor only replies to a control frame.
            pos, _, _, _ = await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                pos, 0.0, 0.0, 0.0, 0.0,
            )
        elif mode == MODE_VELOCITY:
            await self._demo_io(self.backend.set_target_velocity, 0.0)
        elif mode == MODE_CURRENT:
            await self._demo_io(self.backend.set_target_current, 0.0)
        elif mode in (MODE_PP, MODE_CSP):
            if not await self._disable_backend():
                raise RuntimeError("位置模式未确认失能")

    # ---- demo trajectories ----
    async def _demo_mit_sine(self, params: dict, period: float) -> None:
        amp = float(params.get("amplitude", 0.5))
        freq = float(params.get("frequency", 0.5))
        kp = float(params.get("kp", 20.0))
        kd = float(params.get("kd", 1.0))
        duration = float(params.get("duration", 6.0))
        amp = min(amp, POS_LIMIT)

        # Prime the motor with a zero-torque MIT frame to obtain the
        # current position. read_operation_frame alone would time out
        # because the motor only emits a status frame in response to a
        # control frame.
        start_pos, _, _, _ = await self._demo_io(
            self.backend.write_and_read_operation_frame,
            0.0, 0.0, 0.0, 0.0, 0.0,
        )
        loop_start = time.perf_counter()
        await self._log("info", f"MIT 正弦轨迹: A={amp} rad, f={freq} Hz, kp={kp}, kd={kd}")
        while True:
            t = time.perf_counter() - loop_start
            if t >= duration:
                break
            omega = 2.0 * math.pi * freq
            pos_ref = start_pos + amp * math.sin(omega * t)
            vel_ref = amp * omega * math.cos(omega * t)
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                pos_ref, kp, kd, vel_ref, 0.0,
            )
            await asyncio.sleep(period)

    async def _demo_mit_step(self, params: dict, period: float) -> None:
        target = float(params.get("position", 1.0))
        kp = float(params.get("kp", 20.0))
        kd = float(params.get("kd", 1.0))
        duration = float(params.get("duration", 4.0))
        target = max(-POS_LIMIT, min(POS_LIMIT, target))

        # Prime the motor to get the current position (see _demo_mit_sine).
        start_pos, _, _, _ = await self._demo_io(
            self.backend.write_and_read_operation_frame,
            0.0, 0.0, 0.0, 0.0, 0.0,
        )
        await self._log(
            "info",
            f"MIT 阶跃响应: {start_pos:+.3f} -> {target:+.3f} rad, kp={kp}, kd={kd}",
        )
        loop_start = time.perf_counter()
        while True:
            t = time.perf_counter() - loop_start
            if t >= duration:
                break
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                target, kp, kd, 0.0, 0.0,
            )
            await asyncio.sleep(period)

    async def _demo_csp_sine(self, params: dict, period: float) -> None:
        amp = float(params.get("amplitude", 0.5))
        freq = float(params.get("frequency", 0.5))
        limit_spd = params.get("limit_spd")
        duration = float(params.get("duration", 6.0))
        amp = min(amp, POS_LIMIT)

        snap = await self._demo_io(self.backend.read_status)
        start_pos = snap["position"]
        if limit_spd is not None:
            await self._demo_io(
                self.backend.move_to_position_csp, start_pos, float(limit_spd)
            )
        loop_start = time.perf_counter()
        await self._log("info", f"CSP 正弦轨迹: A={amp} rad, f={freq} Hz")
        while True:
            t = time.perf_counter() - loop_start
            if t >= duration:
                break
            pos_ref = start_pos + amp * math.sin(2.0 * math.pi * freq * t)
            await self._demo_io(self.backend.move_to_position_csp, pos_ref)
            await asyncio.sleep(period)

    async def _demo_velocity_step(self, params: dict) -> None:
        steps = params.get("steps", [(3.0, 2.0), (-3.0, 2.0), (0.0, 1.0)])
        acc = params.get("acc_rad")
        cur = params.get("limit_cur")
        await self._log("info", f"速度阶跃: {steps}")
        for vel, dwell in steps:
            await self._demo_io(
                self.backend.set_target_velocity, float(vel), acc, cur
            )
            await asyncio.sleep(float(dwell))

    async def _demo_current_step(self, params: dict) -> None:
        steps = params.get("steps", [(0.3, 1.5), (0.0, 1.0), (-0.3, 1.5), (0.0, 1.0)])
        await self._log("info", f"电流阶跃: {steps}")
        for iq, dwell in steps:
            await self._demo_io(self.backend.set_target_current, float(iq))
            await asyncio.sleep(float(dwell))

    async def _demo_pp_tour(self, params: dict) -> None:
        waypoints = params.get("waypoints", [1.0, -1.0, 0.5, 0.0])
        vel_max = params.get("vel_max")
        acc_set = params.get("acc_set")
        dwell = float(params.get("dwell", 1.5))
        await self._log("info", f"PP 多点巡航: {waypoints}")
        for wp in waypoints:
            await self._demo_io(
                self.backend.move_to_position_pp,
                float(wp), vel_max, acc_set,
            )
            await asyncio.sleep(dwell)

    # ---- gripper force control ----
    # 闭合方向为正（向 +1.5 rad），最大开合位置通过物理探测找到
    GRIPPER_CLOSE_POS = 1.4   # rad, max close travel from zero point
    GRIPPER_OPEN_KD = 0.8     # Kd for opening (velocity mode)
    GRIPPER_CLOSE_KP = 5.0    # Kp for closing (compliant grasp)
    GRIPPER_CLOSE_KD = 0.5    # Kd for closing
    # 50°/s = 0.873 rad/s
    GRIPPER_VEL = 1.746       # rad/s, uniform open/close speed (100°/s)
    GRIPPER_STEP = 0.022      # rad per step (closing)
    GRIPPER_DELAY = 0.025     # 40 Hz
    GRIPPER_HOLD_KD = 3.0     # Kd for release — higher damping for smooth open
    GRIPPER_SEARCH_TIMEOUT = 3.0
    GRIPPER_HOLD_TIMEOUT = 8.0
    GRIPPER_HOLD_TORQUE_LIMIT = 1.0

    async def _demo_grip_control(self, params: dict) -> None:
        """Force-controlled gripper grab.

        Phase 1 — Find max-open (zero point):
            Move toward the open direction (negative) until the position
            stops changing for several consecutive steps → mechanical
            limit reached → record as zero point.

        Phase 2 — Uniform-speed close & grasp:
            From the zero point, advance the target at a fixed step
            rate toward +1.7 rad. When torque exceeds the threshold,
            the gripper has grabbed an object → hold position.
        """
        kp = float(params.get("kp", self.GRIPPER_CLOSE_KP))
        kd = float(params.get("kd", self.GRIPPER_CLOSE_KD))
        torque_threshold = float(params.get("torque_threshold", 0.3))
        if not math.isfinite(torque_threshold) or not .1 <= torque_threshold <= self.GRIPPER_HOLD_TORQUE_LIMIT:
            raise ValueError("[GRIP_PARAMETERS] 夹持阈值须在 0.1–1.0 Nm 内")
        if not math.isfinite(kd) or not 0 < kd <= self.GRIPPER_HOLD_KD:
            raise ValueError("[GRIP_PARAMETERS] 夹爪阻尼超范围")
        delay = self.GRIPPER_DELAY

        # Ensure MIT mode.
        if self.backend.run_mode != MODE_MIT:
            await self._demo_io(self.backend.set_run_mode, MODE_MIT)
            await self._log("info", "切换到 MIT 模式")

        # ============================================================
        # Phase 1: Find max-open position (zero point)
        # — velocity mode: kp=0, kd>0, vel=-GRIPPER_VEL → motor spins
        #   toward open at 50°/s regardless of current position. Detect
        #   stall (position stops changing) = reached mechanical limit.
        # ============================================================
        await self._log("info", "🦾 寻找最大开合位置…")
        prev_pos = 999.0
        stall_count = 0
        zero_pos = 0.0

        deadline = time.monotonic() + self.GRIPPER_SEARCH_TIMEOUT
        while True:
            if self._demo_stop_event.is_set():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("[GRIP_TIMEOUT] 未找到开合基准")

            pos, vel, _, _ = await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0,           # position target (irrelevant — kp=0)
                0.0,           # kp = 0 → pure velocity control
                self.GRIPPER_HOLD_KD,
                -self.GRIPPER_VEL,  # velocity toward open
                0.0,
            )

            await self._broadcast({
                "type": "grip_progress",
                "position": pos,
                "target": 0.0,
                "torque": 0.0,
                "phase": "calibrating",
            })

            if abs(pos - prev_pos) < 0.003:
                stall_count += 1
            else:
                stall_count = 0
            prev_pos = pos

            if stall_count >= 5:
                zero_pos = pos
                break

            await asyncio.sleep(delay)

        if self._demo_stop_event.is_set():
            return

        await self._log(
            "info",
            f"🦾 最大开合位置找到: {zero_pos:.3f} rad → 设为零点",
        )

        # ============================================================
        # Phase 1.5: Stop — send vel=0 to decelerate from open speed
        # ============================================================
        for _ in range(5):
            if self._demo_stop_event.is_set():
                return
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                zero_pos, 0.0, kd, 0.0, 0.0,
            )
            await asyncio.sleep(delay)

        # ============================================================
        # Phase 2: Velocity-mode close — kp=0, vel=+GRIPPER_VEL
        # Detect grasp by position stall (motor hits object → pos stops
        # changing), same principle as zero-point detection.
        # ============================================================
        await self._log("info", "🦾 匀速闭合抓取…")
        warmup = 5  # skip acceleration phase (~0.125 s)
        step_count = 0
        stall_count = 0
        grabbed = False
        grab_pos = 0.0
        grab_torque = 0.0
        prev_close_pos = 999.0  # for position-stall detection

        deadline = time.monotonic() + self.GRIPPER_SEARCH_TIMEOUT
        while True:
            if self._demo_stop_event.is_set():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("[GRIP_TIMEOUT] 闭合未确认")

            pos, vel, torque, _ = await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0,               # position (irrelevant — kp=0)
                0.0,               # kp = 0 → pure velocity control
                kd,                # kd for damping
                self.GRIPPER_VEL,  # velocity toward close
                0.0,
            )

            await self._broadcast({
                "type": "grip_progress",
                "position": pos,
                "target": 0.0,
                "torque": torque,
                "phase": "grasping",
            })

            step_count += 1
            if not all(math.isfinite(value) for value in (pos, vel, torque)):
                raise RuntimeError("[GRIP_FEEDBACK] 夹爪反馈无效")
            if pos - zero_pos >= self.GRIPPER_CLOSE_POS - .025:
                break  # Mechanical closure is not evidence of a held object.

            # After warmup, detect grasp:
            #   1. Position stall (pos change < 0.003 rad) — hard contact
            #   2. Torque spike (torque >= threshold) — backup
            #   3. Velocity deficit (vel < 60% of command) — soft object
            #      being compressed: position keeps creeping and torque
            #      stays low, but the motor clearly lags the command
            if step_count > warmup:
                if step_count % 10 == 0:
                    await self._log(
                        "info",
                        f"  闭合中: pos={pos:.3f}, vel={vel:.3f}, "
                        f"torque={torque:.3f} Nm, stall={stall_count}",
                    )
                pos_stalled = abs(pos - prev_close_pos) < 0.003
                vel_slow = abs(vel) < self.GRIPPER_VEL * 0.6
                if (pos_stalled or vel_slow) and torque >= torque_threshold:
                    stall_count += 1
                else:
                    stall_count = 0
                prev_close_pos = pos

                if stall_count >= 3:
                    grabbed = True
                    grab_pos = pos
                    grab_torque = min(torque, self.GRIPPER_HOLD_TORQUE_LIMIT)
                    await self._log(
                        "info",
                        f"🦾 抓取成功! 位置={pos:.3f} rad "
                        f"(零点+{pos-zero_pos:.3f}), "
                        f"力矩={torque:.2f} Nm — 持续保持夹持力",
                    )
                    await self._broadcast({
                        "type": "grip_status",
                        "grabbed": True,
                        "position": grab_pos,
                        "torque": grab_torque,
                        "zero_pos": zero_pos,
                    })
                    # Enter hold loop: torque-hold mode — kp=0, vel=0,
                    # feedforward torque = grab_torque.  No position
                    # correction → no bounce-back.
                    deadline = time.monotonic() + self.GRIPPER_HOLD_TIMEOUT
                    while not self._demo_stop_event.is_set() and time.monotonic() < deadline:
                        await self._demo_io(
                            self.backend.write_and_read_operation_frame,
                            0.0,           # position (irrelevant — kp=0)
                            0.0,           # kp = 0 → no position correction
                            self.GRIPPER_CLOSE_KD,  # kd for damping
                            0.0,           # vel = 0 → stop closing
                            grab_torque,   # feedforward torque = detected grip force
                        )
                        await asyncio.sleep(delay)
                    if not self._demo_stop_event.is_set():
                        grabbed = False
                        await self._log("warn", "[GRIP_HOLD_ENDED] 保持预算结束，撤销夹持输出")
                    break

            # Fully closed without grabbing anything.
            if pos - zero_pos > self.GRIPPER_CLOSE_POS:
                break

            await asyncio.sleep(delay)

        if not grabbed:
            # Stop the motor — it's still executing the closing velocity.
            # Without this, the streaming loop's read_status() will keep
            # resending vel=GRIPPER_VEL, making proportional control
            # unresponsive.
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0, 0.0, kd, 0.0, 0.0,  # kp=0, vel=0, torque=0 → stop
            )
            await self._log("warn", "夹爪已完全闭合，未检测到物体")

        await self._broadcast({
            "type": "grip_status",
            "grabbed": grabbed,
            "failed": not grabbed,
            "position": grab_pos if grabbed else 0.0,
            "torque": grab_torque if grabbed else 0.0,
            "zero_pos": zero_pos,
        })

    async def grip_release(self, *, voice_revision=None) -> bool:
        if not self._require() or not self.backend.enabled or self._stop_lock.locked():
            return False
        epoch = self._motion_epoch
        if voice_revision is not None and voice_revision != self._voice_revision:
            return False
        # stop_demo itself invalidates the prior voice revision.
        next_revision = None if voice_revision is None else voice_revision + 1
        if await self.stop_demo() and self._motion_epoch == epoch:
            return await self.start_demo("grip_release", {}, voice_revision=next_revision)
        return False

    async def _run_grip_release(self):
        """Release is an owned demo so emergency stop can drain it too."""
        if self.backend.run_mode != MODE_MIT:
            await self._demo_io(self.backend.set_run_mode, MODE_MIT)

        # Read current position
        pos, vel, _, _ = await self._demo_io(
            self.backend.write_and_read_operation_frame,
            0.0, 0.0, 0.0, 0.0, 0.0,
        )

        await self._log("info", f"🦾 释放夹爪… 从 {pos:.3f} rad 速度模式打开")

        # Velocity mode: kp=0, vel=-0.873 (negative = open direction)
        # Move at 50°/s for 1.5 seconds → ~1.3 rad opening
        import time as _time
        release_start = _time.perf_counter()
        while _time.perf_counter() - release_start < 1.5:
            if self._demo_stop_event.is_set():
                break
            pos, _, _, _ = await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0,   # position (irrelevant — kp=0)
                0.0,   # kp = 0 (velocity mode)
                1.0,   # kd — damping
                -0.873,  # velocity toward open (50°/s)
                0.0,
            )
            await self._broadcast({
                "type": "grip_progress",
                "position": pos,
                "target": 0.0,
                "torque": 0.0,
                "phase": "releasing",
            })
            await asyncio.sleep(0.025)

        # Stop motor
        actual_pos, _, _, _ = await self._demo_io(
            self.backend.write_and_read_operation_frame,
            0.0, 0.0, 0.0, 0.0, 0.0,
        )

        await self._log("info", f"🦾 夹爪已释放 (位置={actual_pos:.3f} rad)")
        await self._broadcast({
            "type": "grip_status",
            "grabbed": False,
            "position": actual_pos,
            "torque": 0.0,
        })

    # ---- music demo ----
    async def _demo_music(
        self, params: dict,
        score: list[tuple[str, float]] | None = None,
        title: str = "两只老虎",
    ) -> None:
        """Play a melody by applying a sinusoidal torque at each note's frequency.

        Uses MIT mode with kp=0, kd=0 and a pure feed-forward torque sinusoid.
        The alternating torque vibrates the motor shaft / coils at the note's
        pitch, producing an audible tone — the same principle as driving a
        stepper motor at a stepped rate to make it sing.
        """
        if score is None:
            score = TWO_TIGERS_SCORE
        beat = float(params.get("beat", 0.5))        # seconds per quarter note
        amplitude = float(params.get("amplitude", 17.0))  # Nm, torque swing
        control_hz = float(params.get("control_hz", 1000.0))

        # Ensure we're in MIT mode (required for torque feed-forward).
        if self.backend.run_mode != MODE_MIT:
            await self._demo_io(self.backend.set_run_mode, MODE_MIT)
            await self._log("info", "切换到 MIT 模式")

        total = len(score)
        await self._log(
            "info",
            f"🎵 演奏: {title} ({total} 个音符, 节拍={beat}s, 幅度={amplitude}Nm)",
        )

        for i, (note, beats) in enumerate(score, 1):
            if self._demo_stop_event.is_set():
                break
            freq = NOTE_FREQS.get(note, 0.0)
            duration = beat * beats
            # Short silent gap between notes for clarity (staccato).
            gap = min(0.04, duration * 0.08)
            play_dur = duration - gap

            if freq > 0:
                await self._log(
                    "info",
                    f"  [{i:>2}/{total}] {note} "
                    f"({freq:>6.1f} Hz, {beats}拍)",
                )
            else:
                await self._log("info", f"  [{i:>2}/{total}] 休止 {beats}拍")

            # Play the note in a worker thread (high-rate control loop).
            await self._demo_io(
                self._play_note, freq, play_dur, amplitude, control_hz,
            )
            # Brief silence between notes.
            if gap > 0 and not self._demo_stop_event.is_set():
                await self._demo_io(
                    self._play_note, 0.0, gap, 0.0, control_hz,
                )

        # Silence the motor.
        try:
            await self._demo_io(
                self.backend.write_and_read_operation_frame,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
        except Exception:
            pass
        await self._log("info", "🎵 演奏结束")

    def _play_note(
        self, freq: float, duration: float,
        amplitude: float, control_hz: float,
    ) -> None:
        """Worker-thread routine: drive the motor with a sinusoidal torque
        at ``freq`` Hz for ``duration`` seconds.

        Runs entirely in a single thread (via ``asyncio.to_thread``) so the
        control rate is not gated by the asyncio event loop. Uses
        ``write_operation_frame`` (not ``write_and_read_operation_frame``)
        to maximise throughput — we don't need the status response while
        playing, and skipping the read roughly doubles the achievable
        control rate.

        Timing: Windows ``time.sleep`` has ~15 ms resolution, which is far
        too coarse for 1 kHz control.  We sleep until ~1 ms before the
        target tick, then busy-wait the remainder for sub-ms precision.
        """
        period = 1.0 / control_hz
        start = time.perf_counter()
        next_tick = start
        while not self._demo_stop_event.is_set():
            t = time.perf_counter() - start
            if t >= duration:
                break
            if freq > 0.0:
                tau = amplitude * math.sin(2.0 * math.pi * freq * t)
            else:
                tau = 0.0
            self.backend.write_operation_frame(0.0, 0.0, 0.0, 0.0, tau)
            next_tick += period
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0.002:
                # Sleep until ~1 ms before target, then busy-wait.
                time.sleep(sleep_for - 0.001)
            if sleep_for > 0:
                while time.perf_counter() < next_tick:
                    pass
            else:
                # Falling behind — resync to avoid a catch-up burst.
                next_tick = time.perf_counter()

    # ---------------------------------------------------- misc
    def _require(self) -> bool:
        return self.backend is not None and self.backend.is_connected


manager = BackendManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        manager.stop_stream()
        if manager.backend is not None and await manager.emergency_stop():
            await manager.disconnect()


app = FastAPI(title="Robstride rs-00 Web Demo", lifespan=lifespan)
from arm_control.local_control import LocalControlGuard

app.add_middleware(LocalControlGuard)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def api_status():
    return await manager.status()


@app.post("/api/connect")
async def api_connect(payload: dict):
    await manager.connect(
        hardware=bool(payload.get("hardware", False)),
        channel=payload.get("channel", "can0"),
        motor_id=int(payload.get("motor_id", 1)),
        model=payload.get("model", "rs-00"),
        interface=payload.get("interface", "socketcan"),
        tty_baudrate=int(payload.get("tty_baudrate", 921600)),
    )
    return manager._snapshot()


@app.get("/api/serial/ports")
async def api_serial_ports():
    """List available serial / COM ports for the connection picker."""
    return {"ports": list_serial_ports()}


@app.post("/api/ping")
async def api_ping():
    if not manager._require():
        return {"ok": False, "msg": "未连接"}
    ok = await asyncio.to_thread(manager.backend.ping)
    return {"ok": ok}


@app.post("/api/disconnect")
async def api_disconnect():
    await manager.disconnect()
    return manager._snapshot()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    manager.clients.add(ws)
    # send an initial status snapshot
    try:
        await ws.send_text(json.dumps({"type": "status", **manager._snapshot()}))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await manager._log("error", "无效的 JSON 消息")
                continue
            await handle_message(msg)
    except WebSocketDisconnect:
        pass
    finally:
        manager.clients.discard(ws)


async def handle_message(msg: dict) -> None:
    mtype = msg.get("type")
    if mtype == "connect":
        await manager.connect(
            hardware=bool(msg.get("hardware", False)),
            channel=msg.get("channel", "can0"),
            motor_id=int(msg.get("motor_id", 1)),
            model=msg.get("model", "rs-00"),
            interface=msg.get("interface", "socketcan"),
            tty_baudrate=int(msg.get("tty_baudrate", 921600)),
        )
    elif mtype == "disconnect":
        await manager.disconnect()
    elif mtype == "enable":
        await manager.enable()
    elif mtype == "disable":
        await manager.disable()
    elif mtype == "set_mode":
        await manager.set_mode(int(msg.get("mode", 0)))
    elif mtype == "control":
        await manager.control(msg.get("params", {}))
    elif mtype == "start_demo":
        await manager.start_demo(msg.get("demo", ""), msg.get("params", {}))
    elif mtype == "stop_demo":
        await manager.stop_demo()
    elif mtype == "emergency_stop":
        await manager.emergency_stop()
    elif mtype == "ping":
        await manager.ping()
    elif mtype == "start_stream":
        manager.start_stream()
    elif mtype == "stop_stream":
        manager.stop_stream()
    elif mtype == "grip_control":
        await manager.start_demo("grip_control", msg.get("params", {}))
    elif mtype == "grip_release":
        await manager.grip_release()
    else:
        await manager._log("error", f"未知消息类型: {mtype}")


# expose limits for an endpoint the frontend can read
@app.get("/api/limits")
async def api_limits():
    return {
        "model": "rs-00",
        "pos": POS_LIMIT,
        "vel": VEL_LIMIT,
        "torque": TORQUE_LIMIT,
        "kp": KP_LIMIT,
        "kd": KD_LIMIT,
        "modes": [
            {"mode": MODE_MIT, "name": MODE_NAMES[MODE_MIT]},
            {"mode": MODE_PP, "name": MODE_NAMES[MODE_PP]},
            {"mode": MODE_VELOCITY, "name": MODE_NAMES[MODE_VELOCITY]},
            {"mode": MODE_CURRENT, "name": MODE_NAMES[MODE_CURRENT]},
            {"mode": MODE_CSP, "name": MODE_NAMES[MODE_CSP]},
        ],
    }


# --------------------------------------------------------------------------
# AI voice + vision command (阿里 DashScope 平台)
# --------------------------------------------------------------------------
# 流程（MCP 工具调用模式）:
#   1. 前端录音(WAV) + 相机抓帧 → POST /api/ai_command
#   2. 阿里 qwen3-asr 语音识别 → 文本
#   3. qwen3.7-flash（多模态，带图/纯文本均可）从注册的"工具"中选择动作:
#        - gripper_grab   → 现有自动抓取接口 manager.start_demo("grip_control")
#        - gripper_release→ 现有释放接口 manager.grip_release()
#   4. 返回识别文本 / 动作 / 模型回复（前端语音播报）
DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
AI_CHAT_MODEL = "qwen3.7-flash"
AI_ASR_MODEL = "qwen3-asr-flash"

AI_SYSTEM_PROMPT = """你是机械夹爪语音助手。用户会给你一条语音指令（转写文本），可能附带一张相机画面。
可用的动作工具（与 MCP tool 定义同构）：
- gripper_grab: 自动抓取 —— 夹爪自动寻找零点并闭合抓取物体。当用户说"抓取/夹住/拿/闭合抓取"等。
- gripper_release: 释放夹爪 —— 打开夹爪放下物体。当用户说"释放/打开/松开/放下"等。
- none: 不执行任何动作。指令含糊或与夹爪无关时选择此项。
只输出一个 JSON 对象（不要多余文字）：
{"action": "gripper_grab|gripper_release|none", "reply": "简短的中文回复(20字内)"}"""


async def _qwen_asr(api_key: str, audio_bytes: bytes, model: str = AI_ASR_MODEL) -> str:
    """阿里 qwen3-asr 语音识别：WAV 音频 → 文本（多模态对话接口）"""
    import httpx

    audio_b64 = base64.b64encode(audio_bytes).decode()
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{DASHSCOPE_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": f"data:audio/wav;base64,{audio_b64}",
                                    "format": "wav",
                                },
                            }
                        ],
                    }
                ],
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


async def _ai_chat(api_key: str, user_content: list | str, model: str = AI_CHAT_MODEL) -> str:
    """大模型对话（DashScope 兼容模式）：多模态，图像与纯文本统一走同一模型"""
    import httpx

    async with httpx.AsyncClient(timeout=45) as client:
        r = await client.post(
            f"{DASHSCOPE_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                # 关闭深度思考（qwen3 系列默认开，会多花数秒）
                "enable_thinking": False,
                "messages": [
                    {"role": "system", "content": AI_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def _parse_ai_action(raw: str) -> tuple[str, str]:
    """从模型输出解析动作与回复（容忍 markdown 代码块包裹）"""
    text = raw.strip()
    if "```" in text:
        # 剥离 ```json ... ``` 包裹
        for seg in text.split("```"):
            seg = seg.strip()
            if seg.startswith("json"):
                seg = seg[4:]
            if "{" in seg:
                text = seg
                break
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            action = str(obj.get("action", "none")).strip()
            if action not in ("gripper_grab", "gripper_release", "none"):
                action = "none"
            return action, str(obj.get("reply", "")).strip()
        except json.JSONDecodeError:
            pass
    return "none", "指令解析失败，请重试"


@app.post("/api/ai_command")
async def api_ai_command(payload: dict):
    """Preview an intent, then admit only the same, once-confirmed action."""
    if "confirmation" in payload:
        token = payload["confirmation"]
        pending = manager._voice_pending.pop(token, None) if isinstance(token, str) else None
        if pending is None:
            return {"ok": False, "executed": False, "reply": "[VOICE_CONFIRMATION] 确认无效或已使用"}
        expires, backend, revision, action, transcript = pending
        if (time.monotonic() >= expires or backend is not manager.backend or revision != manager._voice_revision
                or not manager.connected or not backend.enabled or manager._stop_lock.locked()):
            return {"ok": False, "executed": False, "reply": "[VOICE_CONFIRMATION] 设备状态已改变，请重新预览"}
        if action == "gripper_grab":
            admitted = await manager.start_demo("grip_control", {"torque_threshold": .5, "kp": 5.},
                                                voice_revision=revision)
        else:
            admitted = await manager.grip_release(voice_revision=revision)
        return {"ok": bool(admitted), "accepted": bool(admitted), "executed": False,
                "transcript": transcript, "action": action,
                "reply": "已受理，等待动作结果" if admitted else "[MOTION_BLOCKED] 设备拒绝动作"}
    if payload.get("dry_run") is not True:
        return {"ok": False, "executed": False, "reply": "[VOICE_CONFIRMATION] 请先预览再确认"}
    backend, revision = manager.backend, manager._voice_revision
    api_key = str(payload.get("api_key") or "").strip() or os.environ.get(
        "DASHSCOPE_API_KEY", ""
    )
    if not api_key:
        return {"ok": False, "reply": "未配置 DashScope API Key"}

    # 模型名可由前端传入（默认 qwen3.7-flash / qwen3-asr-flash）
    chat_model = str(payload.get("chat_model") or "").strip() or AI_CHAT_MODEL
    asr_model = str(payload.get("asr_model") or "").strip() or AI_ASR_MODEL

    timings = {}  # 各环节耗时（秒），用于定位慢点
    t0 = time.perf_counter()

    # 1) 语音识别（可选 —— 前端也可直接传文本）
    audio_b64 = payload.get("audio_b64")
    transcript = str(payload.get("text") or "").strip()
    if not transcript and audio_b64:
        try:
            audio = base64.b64decode(audio_b64)
            t_asr = time.perf_counter()
            transcript = await _qwen_asr(api_key, audio, asr_model)
            timings["asr"] = round(time.perf_counter() - t_asr, 2)
        except Exception as exc:
            return {"ok": False, "reply": f"语音识别失败: {exc}"}
    if not transcript:
        return {"ok": False, "reply": "没有识别到语音内容"}

    # 2) 组装多模态消息（相机帧 + 指令文本）
    image_b64 = payload.get("image_b64")
    if image_b64:
        content = [
            {"type": "image_url", "image_url": {
                "url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "text", "text": f"语音指令: {transcript}"},
        ]
    else:
        content = f"语音指令: {transcript}"

    # 3) 大模型决策
    try:
        t_chat = time.perf_counter()
        raw = await _ai_chat(api_key, content, chat_model)
        timings["chat"] = round(time.perf_counter() - t_chat, 2)
    except Exception as exc:
        return {"ok": False, "reply": f"模型调用失败: {exc}"}
    action, reply = _parse_ai_action(raw)

    token = None
    if action != "none":
        if (backend is not manager.backend or revision != manager._voice_revision or not manager.connected
                or not backend.enabled or manager._stop_lock.locked()):
            return {"ok": False, "executed": False, "reply": "[VOICE_CONFIRMATION] 设备未就绪或状态已改变"}
        now = time.monotonic()
        for key, item in list(manager._voice_pending.items()):
            if item[0] <= now:
                del manager._voice_pending[key]
        if len(manager._voice_pending) >= 16:
            del manager._voice_pending[next(iter(manager._voice_pending))]
        token = secrets.token_urlsafe(20)
        manager._voice_pending[token] = (now + 30, backend, revision, action, transcript)
    timings["total"] = round(time.perf_counter() - t0, 2)
    return {
        "ok": True,
        "transcript": transcript,
        "action": action,
        "executed": False,
        "confirmation": token,
        "reply": reply,
        "timings": timings,
    }


def main() -> None:
    """Run with uvicorn when executed as `python -m web_demo.app`."""
    import uvicorn

    uvicorn.run("web_demo.app:app", host="127.0.0.1", port=8000,
                reload=False, proxy_headers=False)


if __name__ == "__main__":
    main()
