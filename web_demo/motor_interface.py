"""
Motor backend abstraction for the web demo.
电机后端抽象层

Provides a single `MotorBackend` protocol the web app talks to, with two
implementations:

* `SimulatorBackend`  — pure-Python physics simulator (always available).
* `HardwareBackend`   — wraps the real `RobstrideDynamics.RobstrideBus`
  over SocketCAN. Only available on Linux with `python-can` installed.

`create_backend()` picks the implementation based on the `use_hardware` flag
and falls back to the simulator (with a warning) when the SDK / CAN bus is
unavailable.
"""

from __future__ import annotations

import math
import threading
from typing import Protocol, runtime_checkable

from .simulator import (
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
    SimulatorBackend,
)


@runtime_checkable
class MotorBackend(Protocol):
    """Uniform control surface used by the web app."""

    is_connected: bool
    is_hardware: bool
    run_mode: int
    enabled: int  # actually bool, kept as attribute

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def enable(self) -> None: ...
    def disable(self) -> None: ...
    def set_run_mode(self, mode: int) -> None: ...

    # MIT (mode 0)
    def write_operation_frame(
        self, position: float, kp: float, kd: float,
        velocity: float = 0.0, torque: float = 0.0,
    ) -> None: ...
    def read_operation_frame(self) -> tuple[float, float, float, float]: ...
    def write_and_read_operation_frame(
        self, position: float, kp: float, kd: float,
        velocity: float = 0.0, torque: float = 0.0,
    ) -> tuple[float, float, float, float]: ...

    # PP (mode 1)
    def move_to_position_pp(
        self, position: float,
        velocity_max: float | None = None, acceleration: float | None = None,
    ) -> None: ...
    # CSP (mode 5)
    def move_to_position_csp(
        self, position: float, velocity_limit: float | None = None,
    ) -> None: ...
    # Velocity (mode 2)
    def set_target_velocity(
        self, velocity: float,
        acceleration: float | None = None, current_limit: float | None = None,
    ) -> None: ...
    # Current (mode 3)
    def set_target_current(self, iq: float) -> None: ...

    def ping(self) -> bool: ...
    def read_status(self) -> dict: ...


class HardwareBackend:
    """
    Adapter that exposes the same interface as `SimulatorBackend` but talks
    to a real Robstride motor via `RobstrideBus`.

    Because the real bus is identified by a motor name (e.g. "joint_1"), this
    adapter hard-codes a single motor for the demo.
    """

    MOTOR_NAME = "joint_1"

    def __init__(
        self,
        channel: str = "can0",
        motor_id: int = 0x01,
        model: str = "rs-00",
        interface: str = "socketcan",
        tty_baudrate: int = 921600,
    ) -> None:
        # Imported lazily so the simulator path never requires python-can.
        from robstride_dynamics import Motor, ParameterType, RobstrideBus

        self._ParameterType = ParameterType
        self._bus = RobstrideBus(
            channel=channel,
            motors={self.MOTOR_NAME: Motor(id=motor_id, model=model)},
            interface=interface,
            tty_baudrate=tty_baudrate,
        )
        # Serial bus is half-duplex: the streaming loop (read_status) and
        # control commands (enable / write / etc.) must not interleave.
        self._lock = threading.Lock()
        self._run_mode = MODE_MIT
        self._model = model
        self._interface = interface
        # Cache of the last MIT command (pos, kp, kd, vel, torque) so
        # read_status() can re-send it to obtain a fresh OPERATION_STATUS
        # frame without changing the motor's setpoint.
        self._mit_last_cmd = (0.0, 0.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------ life
    @property
    def is_connected(self) -> bool:
        return self._bus.is_connected

    @property
    def is_hardware(self) -> bool:
        return True

    @property
    def run_mode(self) -> int:
        return self._run_mode

    @property
    def enabled(self) -> bool:
        # The real bus does not expose enabled-state; track it locally.
        return getattr(self, "_enabled", False)

    def connect(self) -> None:
        with self._lock:
            self._bus.connect()

    def disconnect(self) -> None:
        with self._lock:
            if self.is_connected:
                self._bus.disconnect(disable_torque=False)

    # ------------------------------------------------------ control
    def enable(self) -> None:
        with self._lock:
            self._bus.enable(self.MOTOR_NAME)
            self._enabled = True

    def disable(self) -> None:
        with self._lock:
            self._bus.disable(self.MOTOR_NAME)
            self._enabled = False

    def set_run_mode(self, mode: int) -> None:
        if mode not in (MODE_MIT, MODE_PP, MODE_VELOCITY, MODE_CURRENT, MODE_CSP):
            raise ValueError(f"Invalid run_mode: {mode}")
        with self._lock:
            # Mode switch must happen while disabled (per RobStride manual).
            if getattr(self, "_enabled", False):
                self._bus.disable(self.MOTOR_NAME)
                self._enabled = False
                self._bus.set_run_mode(self.MOTOR_NAME, mode)
                self._run_mode = mode
                self._bus.enable(self.MOTOR_NAME)
                self._enabled = True
            else:
                self._bus.set_run_mode(self.MOTOR_NAME, mode)
                self._run_mode = mode

    # ------------------------------------------------------ MIT
    def write_operation_frame(
        self, position: float, kp: float, kd: float,
        velocity: float = 0.0, torque: float = 0.0,
    ) -> None:
        with self._lock:
            self._bus.write_operation_frame(
                motor=self.MOTOR_NAME, position=position, kp=kp, kd=kd,
                velocity=velocity, torque=torque,
            )
            self._mit_last_cmd = (position, kp, kd, velocity, torque)

    def read_operation_frame(self) -> tuple[float, float, float, float]:
        with self._lock:
            return self._bus.read_operation_frame(self.MOTOR_NAME)

    def write_and_read_operation_frame(
        self, position: float, kp: float, kd: float,
        velocity: float = 0.0, torque: float = 0.0,
    ) -> tuple[float, float, float, float]:
        # Atomic write-then-read under a single lock acquisition so the
        # streaming loop cannot flush the MIT status response between
        # the write and the read.
        with self._lock:
            self._bus.write_operation_frame(
                motor=self.MOTOR_NAME, position=position, kp=kp, kd=kd,
                velocity=velocity, torque=torque,
            )
            self._mit_last_cmd = (position, kp, kd, velocity, torque)
            return self._bus.read_operation_frame(self.MOTOR_NAME)

    # ------------------------------------------------------ PP
    def move_to_position_pp(
        self, position: float,
        velocity_max: float | None = None, acceleration: float | None = None,
    ) -> None:
        with self._lock:
            self._bus.move_to_position_pp(
                motor=self.MOTOR_NAME, position=position,
                velocity_max=velocity_max, acceleration=acceleration,
            )

    # ------------------------------------------------------ CSP
    def move_to_position_csp(
        self, position: float, velocity_limit: float | None = None,
    ) -> None:
        with self._lock:
            self._bus.move_to_position_csp(
                motor=self.MOTOR_NAME, position=position, velocity_limit=velocity_limit,
            )

    # ------------------------------------------------------ Velocity
    def set_target_velocity(
        self, velocity: float,
        acceleration: float | None = None, current_limit: float | None = None,
    ) -> None:
        with self._lock:
            self._bus.set_target_velocity(
                motor=self.MOTOR_NAME, velocity=velocity,
                acceleration=acceleration, current_limit=current_limit,
            )

    # ------------------------------------------------------ Current
    def set_target_current(self, iq: float) -> None:
        with self._lock:
            self._bus.set_target_current(motor=self.MOTOR_NAME, iq=iq)

    # ------------------------------------------------------ status
    def ping(self) -> bool:
        """Send a GET_DEVICE_ID frame and check the motor responds."""
        try:
            with self._lock:
                resp = self._bus.read_id(self.MOTOR_NAME, timeout=0.5)
            return resp is not None
        except Exception:
            return False

    def read_status(self) -> dict:
        from .simulator import MODE_NAMES

        PT = self._ParameterType
        try:
            mode_name = MODE_NAMES[self._run_mode]
        except KeyError:
            mode_name = f"mode {self._run_mode}"

        # In MIT mode the motor reports its full state (position, velocity,
        # torque, temperature) via the OPERATION_STATUS frame that follows
        # every OPERATION_CONTROL frame. Reading those values through
        # READ_PARAMETER is unreliable on the half-duplex serial bus:
        # each parameter-read transmit flushes the buffered status frame,
        # and the two traffic types starve each other so reads time out
        # and return 0 (which is why the torque curve stays flat).
        #
        # Fix: re-send the last MIT command (identical setpoint → no
        # behavioural change for the motor) and read the status response.
        if self._run_mode == MODE_MIT and getattr(self, "_enabled", False):
            pos_cmd, kp_cmd, kd_cmd, vel_cmd, torque_cmd = self._mit_last_cmd
            try:
                with self._lock:
                    self._bus.write_operation_frame(
                        motor=self.MOTOR_NAME, position=pos_cmd, kp=kp_cmd,
                        kd=kd_cmd, velocity=vel_cmd, torque=torque_cmd,
                    )
                    m_pos, m_vel, m_torque, m_temp = self._bus.read_operation_frame(
                        self.MOTOR_NAME
                    )
            except Exception:
                # Motor didn't respond — fall through to parameter reads
                # so the UI still gets a (zeroed) snapshot.
                m_pos = m_vel = m_torque = m_temp = 0.0
            # iq ≈ torque / Kt  (Kt = TORQUE_LIMIT / 23 A for rs-00)
            kt = TORQUE_LIMIT / 23.0
            return {
                "connected": self.is_connected,
                "enabled": self.enabled,
                "run_mode": self._run_mode,
                "mode_name": mode_name,
                "position": m_pos,
                "velocity": m_vel,
                "torque": m_torque,
                "temperature": m_temp,
                "iq": m_torque / kt if kt else 0.0,
                "vbus": 48.0,
                "pos_ref": pos_cmd,
                "vel_ref": vel_cmd,
                "is_hardware": True,
            }

        # Non-MIT modes: use parameter reads (READ_PARAMETER). Each read is
        # a separate CAN request-response cycle; catch individually so one
        # failure doesn't prevent reporting the others.
        def _safe_read(param, default=0.0):
            try:
                return float(self._bus.read(self.MOTOR_NAME, param))
            except Exception:
                return default

        with self._lock:
            pos = _safe_read(PT.MECHANICAL_POSITION)
            vel = _safe_read(PT.MECHANICAL_VELOCITY)
            torque = _safe_read(PT.MEASURED_TORQUE)
            iq = _safe_read(PT.IQ_FILTERED)
            vbus = _safe_read(PT.VBUS, 48.0)

        return {
            "connected": self.is_connected,
            "enabled": self.enabled,
            "run_mode": self._run_mode,
            "mode_name": mode_name,
            "position": pos,
            "velocity": vel,
            "torque": torque,
            "temperature": 30.0,
            "iq": iq,
            "vbus": vbus,
            "pos_ref": 0.0,
            "vel_ref": 0.0,
            "is_hardware": True,
        }


def create_backend(
    use_hardware: bool = False,
    channel: str = "can0",
    motor_id: int = 0x01,
    model: str = "rs-00",
    interface: str = "socketcan",
    tty_baudrate: int = 921600,
) -> MotorBackend:
    """
    Build a backend. When `use_hardware` is True we try to construct a real
    `RobstrideBus`; if the SDK or CAN bus is unavailable we fall back to the
    simulator and surface a warning so the user knows the demo is virtual.

    For the Robstride USB-CAN module on Windows pass
    ``interface="robstride_at"`` and ``channel="COM9"`` (the serial port),
    with ``tty_baudrate=921600`` (the module's default UART baudrate).
    """
    if use_hardware:
        try:
            return HardwareBackend(
                channel=channel, motor_id=motor_id, model=model,
                interface=interface, tty_baudrate=tty_baudrate,
            )
        except Exception as exc:  # pragma: no cover - hardware path
            print(
                f"[motor_interface] Could not init hardware backend ({exc}); "
                "falling back to simulator."
            )
    return SimulatorBackend(motor_id=motor_id)


def list_serial_ports() -> list[dict]:
    """Return a list of available serial / COM ports for the frontend picker.

    Uses ``pyserial``'s ``list_ports`` if available; returns an empty list
    when pyserial is not installed.
    """
    try:
        import serial.tools.list_ports as list_ports
    except Exception:
        return []
    ports = []
    for p in list_ports.comports():
        ports.append({
            "device": p.device,
            "description": p.description,
            "hwid": p.hwid,
        })
    return ports


# Re-export limit constants for the frontend / app layer.
__all__ = [
    "MotorBackend",
    "HardwareBackend",
    "SimulatorBackend",
    "create_backend",
    "list_serial_ports",
    "MODE_MIT", "MODE_PP", "MODE_VELOCITY", "MODE_CURRENT", "MODE_CSP",
    "POS_LIMIT", "VEL_LIMIT", "TORQUE_LIMIT", "KP_LIMIT", "KD_LIMIT",
]
