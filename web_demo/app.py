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
import json
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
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


class BackendManager:
    """Holds the current backend and orchestrates streaming / demo loops."""

    def __init__(self) -> None:
        self.backend = None
        self.clients: set[WebSocket] = set()
        self._stream_task: asyncio.Task | None = None
        self._demo_task: asyncio.Task | None = None
        self._streaming = False
        self._t0 = time.perf_counter()

    # ---------------------------------------------------- helpers
    @property
    def connected(self) -> bool:
        return self.backend is not None and self.backend.is_connected

    def _snapshot(self) -> dict:
        if self.backend is None:
            return {
                "connected": False,
                "enabled": False,
                "run_mode": None,
                "mode_name": "未连接",
                "position": 0.0,
                "velocity": 0.0,
                "torque": 0.0,
                "temperature": 0.0,
                "iq": 0.0,
                "vbus": 0.0,
                "pos_ref": 0.0,
                "vel_ref": 0.0,
                "is_hardware": False,
                "streaming": self._streaming,
                "demo_running": self._demo_task is not None
                and not self._demo_task.done(),
            }
        try:
            snap = self.backend.read_status()
        except Exception as exc:
            # Motor communication failed (timeout, port error, etc.).
            # Report the backend as connected but with zeroed values so
            # the UI stays responsive instead of crashing.
            print(f"[warn] read_status failed: {exc}")
            snap = {
                "connected": self.backend.is_connected,
                "enabled": getattr(self.backend, "enabled", False),
                "run_mode": getattr(self.backend, "run_mode", 0),
                "mode_name": "通信异常",
                "position": 0.0,
                "velocity": 0.0,
                "torque": 0.0,
                "temperature": 0.0,
                "iq": 0.0,
                "vbus": 0.0,
                "pos_ref": 0.0,
                "vel_ref": 0.0,
                "is_hardware": getattr(self.backend, "is_hardware", False),
            }
        snap["t"] = time.perf_counter() - self._t0
        snap["streaming"] = self._streaming
        snap["demo_running"] = (
            self._demo_task is not None and not self._demo_task.done()
        )
        return snap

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
        if self.connected:
            await self._log("warn", "后端已连接，请先断开")
            return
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
        except Exception as exc:
            await self._log("error", f"连接失败: {exc}")
            return
        self.backend = backend
        if backend.is_hardware:
            extra = f"interface={interface}, channel={channel}"
            if interface in ("slcan", "robstride_at"):
                extra += f", tty_baudrate={tty_baudrate}"
            await self._log("info", f"已连接 (真机) model={model} id={motor_id}, {extra}")
        else:
            await self._log("info", f"已连接 (仿真器) model={model} id={motor_id}")
        await self._broadcast({"type": "status", **self._snapshot()})

    async def disconnect(self) -> None:
        await self.stop_demo()
        self.stop_stream()
        if self.backend is None:
            return
        try:
            await asyncio.to_thread(self.backend.disconnect)
        except Exception as exc:
            await self._log("error", f"断开失败: {exc}")
        self.backend = None
        await self._log("info", "已断开")
        await self._broadcast({"type": "status", **self._snapshot()})

    # ---------------------------------------------------- control
    async def enable(self) -> None:
        if not self._require():
            return
        try:
            await asyncio.to_thread(self.backend.enable)
        except Exception as exc:
            await self._log("error", f"使能失败: {exc}")
            return
        await self._log("info", "电机已使能")
        await self._broadcast({"type": "status", **self._snapshot()})

    async def disable(self) -> None:
        if not self._require():
            return
        try:
            await asyncio.to_thread(self.backend.disable)
        except Exception as exc:
            await self._log("error", f"失能失败: {exc}")
            return
        await self._log("info", "电机已失能")
        await self._broadcast({"type": "status", **self._snapshot()})

    async def set_mode(self, mode: int) -> None:
        if not self._require():
            return
        try:
            await asyncio.to_thread(self.backend.set_run_mode, mode)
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
        mode = self.backend.run_mode
        try:
            await asyncio.to_thread(self._apply_control, mode, params)
        except Exception as exc:
            await self._log("error", f"控制命令失败: {exc}")

    def _apply_control(self, mode: int, params: dict) -> None:
        b = self.backend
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

    async def emergency_stop(self) -> None:
        await self.stop_demo()
        if self.backend is None:
            return
        try:
            await asyncio.to_thread(self.backend.disable)
        except Exception:
            pass
        await self._log("warn", "紧急停止：电机已失能")
        await self._broadcast({"type": "status", **self._snapshot()})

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
                    snap = await asyncio.to_thread(self.backend.read_status)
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
    async def start_demo(self, demo: str, params: dict) -> None:
        if not self._require():
            return
        await self.stop_demo()
        if not self.backend.enabled:
            await self._log("warn", "电机未使能，无法启动演示")
            return
        # Pause the streaming loop during demos. The streaming loop polls
        # motor parameters at 10 Hz over the half-duplex serial bus, and
        # each poll flushes the receive buffer — which would discard the
        # OPERATION_STATUS frame the motor sends back after every MIT
        # control frame, causing "No response from the motor".
        self._stream_was_running = self._streaming
        if self._streaming:
            self.stop_stream()
        self._demo_task = asyncio.create_task(self._run_demo(demo, params))
        await self._broadcast({"type": "demo_started", "demo": demo})

    async def stop_demo(self) -> None:
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
            try:
                await self._demo_task
            except (asyncio.CancelledError, Exception):
                pass
        self._demo_task = None
        await self._broadcast({"type": "demo_finished"})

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
            else:
                await self._log("error", f"未知演示: {demo}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._log("error", f"演示异常: {exc}")
        finally:
            # zero out force-producing targets before exiting the demo
            try:
                if self.backend is not None and self.backend.enabled:
                    await self._safe_zero()
            except Exception:
                pass
            await self._broadcast({"type": "demo_finished"})
            # Resume the streaming loop if it was active before the demo.
            if getattr(self, "_stream_was_running", False):
                self._stream_was_running = False
                self.start_stream()

    async def _safe_zero(self) -> None:
        mode = self.backend.run_mode
        if mode == MODE_MIT:
            # Send a zero-torque MIT frame holding the current position.
            # Use write_and_read so the status response is consumed
            # atomically — a bare read_operation_frame would time out
            # because the motor only replies to a control frame.
            pos, _, _, _ = await asyncio.to_thread(
                self.backend.write_and_read_operation_frame,
                0.0, 0.0, 0.0, 0.0, 0.0,
            )
            await asyncio.to_thread(
                self.backend.write_and_read_operation_frame,
                pos, 0.0, 0.0, 0.0, 0.0,
            )
        elif mode == MODE_VELOCITY:
            await asyncio.to_thread(self.backend.set_target_velocity, 0.0)
        elif mode == MODE_CURRENT:
            await asyncio.to_thread(self.backend.set_target_current, 0.0)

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
        start_pos, _, _, _ = await asyncio.to_thread(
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
            await asyncio.to_thread(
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
        start_pos, _, _, _ = await asyncio.to_thread(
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
            await asyncio.to_thread(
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

        snap = await asyncio.to_thread(self.backend.read_status)
        start_pos = snap["position"]
        if limit_spd is not None:
            await asyncio.to_thread(
                self.backend.move_to_position_csp, start_pos, float(limit_spd)
            )
        loop_start = time.perf_counter()
        await self._log("info", f"CSP 正弦轨迹: A={amp} rad, f={freq} Hz")
        while True:
            t = time.perf_counter() - loop_start
            if t >= duration:
                break
            pos_ref = start_pos + amp * math.sin(2.0 * math.pi * freq * t)
            await asyncio.to_thread(self.backend.move_to_position_csp, pos_ref)
            await asyncio.sleep(period)

    async def _demo_velocity_step(self, params: dict) -> None:
        steps = params.get("steps", [(3.0, 2.0), (-3.0, 2.0), (0.0, 1.0)])
        acc = params.get("acc_rad")
        cur = params.get("limit_cur")
        await self._log("info", f"速度阶跃: {steps}")
        for vel, dwell in steps:
            await asyncio.to_thread(
                self.backend.set_target_velocity, float(vel), acc, cur
            )
            await asyncio.sleep(float(dwell))

    async def _demo_current_step(self, params: dict) -> None:
        steps = params.get("steps", [(0.3, 1.5), (0.0, 1.0), (-0.3, 1.5), (0.0, 1.0)])
        await self._log("info", f"电流阶跃: {steps}")
        for iq, dwell in steps:
            await asyncio.to_thread(self.backend.set_target_current, float(iq))
            await asyncio.sleep(float(dwell))

    async def _demo_pp_tour(self, params: dict) -> None:
        waypoints = params.get("waypoints", [1.0, -1.0, 0.5, 0.0])
        vel_max = params.get("vel_max")
        acc_set = params.get("acc_set")
        dwell = float(params.get("dwell", 1.5))
        await self._log("info", f"PP 多点巡航: {waypoints}")
        for wp in waypoints:
            await asyncio.to_thread(
                self.backend.move_to_position_pp,
                float(wp), vel_max, acc_set,
            )
            await asyncio.sleep(dwell)

    # ---------------------------------------------------- misc
    def _require(self) -> bool:
        return self.backend is not None and self.backend.is_connected


manager = BackendManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # on shutdown: stop loops, disconnect
    manager.stop_stream()
    if manager._demo_task and not manager._demo_task.done():
        manager._demo_task.cancel()
    if manager.backend is not None:
        try:
            await asyncio.to_thread(manager.backend.disconnect)
        except Exception:
            pass


app = FastAPI(title="Robstride rs-00 Web Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def api_status():
    return manager._snapshot()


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
    await ws.send_text(json.dumps({"type": "status", **manager._snapshot()}))
    try:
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


def main() -> None:
    """Run with uvicorn when executed as `python -m web_demo.app`."""
    import uvicorn

    uvicorn.run("web_demo.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
