"""
Motor physics simulator for the rs-00 web demo.
rs-00 电机物理仿真器

This module is intentionally self-contained: it does NOT import the
`robstride_dynamics` package (which pulls in `python-can` / SocketCAN and is
Linux-only). Instead it mirrors the high-level control surface of
`RobstrideBus` so the web demo can run on any platform without real hardware.

The physics model is a simple second-order output-shaft system
(J * ddot{pos} = tau_motor - b * dot{pos} - friction) driven by the
appropriate control law for each run mode:

    mode 0  MIT   : tau = clip(kp*(pos_ref - pos) + kd*(vel_ff - vel) + tau_ff)
    mode 1  PP    : trapezoidal profile planner -> position loop
    mode 2  Vel   : velocity loop with acc / current limit
    mode 3  Cur   : tau = Kt * iq_ref  (no velocity feedback)
    mode 5  CSP   : streamed position with velocity clamp

Constants for rs-00 are copied from `robstride_dynamics/table.py` so the
scaling matches the real motor.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# rs-00 scaling constants (mirrored from robstride_dynamics/table.py)
# ---------------------------------------------------------------------------
MODEL = "rs-00"
POS_LIMIT = 4 * math.pi          # rad,  ±12.566
VEL_LIMIT = 50.0                 # rad/s, ±50
TORQUE_LIMIT = 17.0              # Nm,   ±17
KP_LIMIT = 500.0                 # Nm/rad
KD_LIMIT = 5.0                   # Nm/(rad/s)

# Output-shaft dynamics (tuned so that kp/kd tuning produces visibly different
# step responses — underdamped vs. overdamped — at the example gains).
INERTIA = 0.05                   # kg·m²
DAMPING = 0.02                   # Nm·s/rad  (viscous)
COULOMB_FRICTION = 0.05          # Nm
KT = TORQUE_LIMIT / 23.0         # Nm/A  (iq range ±23 A -> torque ±17 Nm)
AMBIENT_TEMP = 30.0              # °C

# Run modes (match robstride_dynamics.bus.RobstrideBus.set_run_mode)
MODE_MIT = 0
MODE_PP = 1
MODE_VELOCITY = 2
MODE_CURRENT = 3
MODE_CSP = 5
VALID_MODES = (MODE_MIT, MODE_PP, MODE_VELOCITY, MODE_CURRENT, MODE_CSP)

MODE_NAMES = {
    MODE_MIT: "MIT 运控模式",
    MODE_PP: "PP 位置模式",
    MODE_VELOCITY: "速度模式",
    MODE_CURRENT: "电流模式",
    MODE_CSP: "CSP 同步位置模式",
}


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class _PPProfile:
    """Trapezoidal profile state for PP mode."""
    start_pos: float = 0.0
    target_pos: float = 0.0
    vel_max: float = 5.0
    acc: float = 10.0
    t0: float = 0.0
    # precomputed segments
    t_accel: float = 0.0
    t_cruise: float = 0.0
    t_total: float = 0.0
    peak_vel: float = 0.0
    direction: float = 1.0
    ready: bool = False

    def plan(self, start: float, target: float, vel_max: float, acc: float) -> None:
        vel_max = max(1e-3, abs(vel_max))
        acc = max(1e-3, abs(acc))
        distance = target - start
        direction = 1.0 if distance >= 0 else -1.0
        distance_abs = abs(distance)

        t_accel = vel_max / acc
        d_accel = 0.5 * acc * t_accel * t_accel

        if 2.0 * d_accel > distance_abs:
            # triangular profile
            t_accel = math.sqrt(distance_abs / acc)
            peak_vel = acc * t_accel
            t_cruise = 0.0
            t_total = 2.0 * t_accel
        else:
            # trapezoidal profile
            peak_vel = vel_max
            d_cruise = distance_abs - 2.0 * d_accel
            t_cruise = d_cruise / vel_max
            t_total = 2.0 * t_accel + t_cruise

        self.start_pos = start
        self.target_pos = target
        self.vel_max = vel_max
        self.acc = acc
        self.direction = direction
        self.t_accel = t_accel
        self.t_cruise = t_cruise
        self.t_total = t_total
        self.peak_vel = peak_vel
        self.t0 = time.perf_counter()
        self.ready = True

    def sample(self, now: float) -> tuple[float, float]:
        """Return (pos_ref, vel_ref) at elapsed time `now`."""
        if not self.ready:
            return self.target_pos, 0.0
        t = now - self.t0
        if t <= 0:
            return self.start_pos, 0.0
        a = self.acc
        d = self.direction
        if t < self.t_accel:
            # accelerating
            vel = a * t
            pos = 0.5 * a * t * t
        elif t < self.t_accel + self.t_cruise:
            # cruising
            vel = self.peak_vel
            pos = 0.5 * a * self.t_accel * self.t_accel + self.peak_vel * (t - self.t_accel)
        elif t < self.t_total:
            # decelerating
            td = t - self.t_accel - self.t_cruise
            vel = self.peak_vel - a * td
            pos = (
                0.5 * a * self.t_accel * self.t_accel
                + self.peak_vel * self.t_cruise
                + self.peak_vel * td
                - 0.5 * a * td * td
            )
        else:
            return self.target_pos, 0.0
        return self.start_pos + d * pos, d * vel


class SimulatorBackend:
    """
    High-level motor backend backed by a physics simulator.

    Exposes the same control surface the web app needs, independent of the
    real `RobstrideBus`. A background thread integrates the dynamics at a
    fixed dt so state evolves continuously regardless of how often the app
    polls it.
    """

    def __init__(self, motor_id: int = 0x01) -> None:
        self.motor_id = motor_id
        self._lock = threading.Lock()

        # connection / state
        self._connected = False
        self._enabled = False
        self._run_mode: int = MODE_MIT

        # mechanical state (output shaft)
        self._pos = 0.0
        self._vel = 0.0
        self._torque = 0.0
        self._temp = AMBIENT_TEMP

        # targets / params per mode
        self._iq_ref = 0.0           # mode 3
        self._spd_ref = 0.0          # mode 2
        self._acc_rad = 20.0         # mode 2 acceleration
        self._limit_cur = 23.0       # mode 2 current limit (A)
        self._loc_ref = 0.0          # mode 1 / 5 position target
        self._limit_spd = 8.0        # mode 5 velocity limit
        self._vel_max = 5.0          # mode 1 profile vel
        self._acc_set = 10.0         # mode 1 profile acc
        self._loc_kp = 200.0         # position loop kp (PP/CSP drive gains)
        self._spd_kp = 2.0           # position loop velocity gain

        # MIT per-frame command (mode 0)
        self._mit_pos = 0.0
        self._mit_vel = 0.0
        self._mit_torque = 0.0
        self._mit_kp = 0.0
        self._mit_kd = 0.0
        # most recent commanded reference (for plotting reference vs. actual)
        self._pos_ref = 0.0
        self._vel_ref = 0.0

        self._pp = _PPProfile()

        # bus voltage (cosmetic)
        self._vbus = 48.0

        # physics thread
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._dt = 0.001  # 1 kHz physics

    # ------------------------------------------------------------------ life
    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_hardware(self) -> bool:
        return False

    def connect(self) -> None:
        if self._connected:
            raise Exception("Simulator already connected")
        self._connected = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._physics_loop, name="motor-sim", daemon=True
        )
        self._thread.start()

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._enabled = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._connected = False

    # --------------------------------------------------------------- control
    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False
        # zero out force-producing targets so the shaft coasts to rest
        self._mit_kp = 0.0
        self._mit_kd = 0.0
        self._mit_torque = 0.0
        self._iq_ref = 0.0

    def set_run_mode(self, mode: int) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid run_mode: {mode}")
        with self._lock:
            self._run_mode = mode
            # reset profile / references on mode switch
            self._pp.ready = False
            self._pos_ref = self._pos
            self._vel_ref = 0.0

    @property
    def run_mode(self) -> int:
        return self._run_mode

    @property
    def enabled(self) -> bool:
        return self._enabled

    # --------------------------------------------------------- MIT (mode 0)
    def write_operation_frame(
        self,
        position: float,
        kp: float,
        kd: float,
        velocity: float = 0.0,
        torque: float = 0.0,
    ) -> None:
        with self._lock:
            self._mit_pos = _clip(position, -POS_LIMIT, POS_LIMIT)
            self._mit_vel = _clip(velocity, -VEL_LIMIT, VEL_LIMIT)
            self._mit_torque = _clip(torque, -TORQUE_LIMIT, TORQUE_LIMIT)
            self._mit_kp = _clip(kp, 0.0, KP_LIMIT)
            self._mit_kd = _clip(kd, 0.0, KD_LIMIT)
            self._pos_ref = self._mit_pos
            self._vel_ref = self._mit_vel

    def read_operation_frame(self) -> tuple[float, float, float, float]:
        with self._lock:
            return self._pos, self._vel, self._torque, self._temp

    def write_and_read_operation_frame(
        self,
        position: float,
        kp: float,
        kd: float,
        velocity: float = 0.0,
        torque: float = 0.0,
    ) -> tuple[float, float, float, float]:
        # Same atomic write-then-read contract as HardwareBackend.
        # The simulator has no bus contention, but we keep the API
        # uniform so the demo code doesn't need to special-case backends.
        self.write_operation_frame(position, kp, kd, velocity, torque)
        return self.read_operation_frame()

    # --------------------------------------------------------- PP (mode 1)
    def move_to_position_pp(
        self,
        position: float,
        velocity_max: float | None = None,
        acceleration: float | None = None,
    ) -> None:
        with self._lock:
            if velocity_max is not None:
                self._vel_max = _clip(abs(velocity_max), 0.1, VEL_LIMIT)
            if acceleration is not None:
                self._acc_set = _clip(abs(acceleration), 0.1, 500.0)
            target = _clip(position, -POS_LIMIT, POS_LIMIT)
            self._loc_ref = target
            self._pp.plan(self._pos, target, self._vel_max, self._acc_set)

    # -------------------------------------------------------- CSP (mode 5)
    def move_to_position_csp(
        self,
        position: float,
        velocity_limit: float | None = None,
    ) -> None:
        with self._lock:
            if velocity_limit is not None:
                self._limit_spd = _clip(abs(velocity_limit), 0.1, VEL_LIMIT)
            self._loc_ref = _clip(position, -POS_LIMIT, POS_LIMIT)
            self._pos_ref = self._loc_ref
            self._vel_ref = 0.0

    # ----------------------------------------------------- Velocity (mode 2)
    def set_target_velocity(
        self,
        velocity: float,
        acceleration: float | None = None,
        current_limit: float | None = None,
    ) -> None:
        with self._lock:
            if current_limit is not None:
                self._limit_cur = _clip(abs(current_limit), 0.1, 23.0)
            if acceleration is not None:
                self._acc_rad = _clip(abs(acceleration), 0.1, 500.0)
            self._spd_ref = _clip(velocity, -VEL_LIMIT, VEL_LIMIT)
            self._pos_ref = self._pos
            self._vel_ref = self._spd_ref

    # ----------------------------------------------------- Current (mode 3)
    def set_target_current(self, iq: float) -> None:
        with self._lock:
            self._iq_ref = _clip(iq, -23.0, 23.0)
            self._pos_ref = self._pos
            self._vel_ref = 0.0

    # ------------------------------------------------------------- status
    def ping(self) -> bool:
        """Always alive in the simulator."""
        return self._connected

    def read_status(self) -> dict:
        """Snapshot of the full motor state for the frontend."""
        with self._lock:
            return {
                "connected": self._connected,
                "enabled": self._enabled,
                "run_mode": self._run_mode,
                "mode_name": MODE_NAMES[self._run_mode],
                "position": self._pos,
                "velocity": self._vel,
                "torque": self._torque,
                "temperature": self._temp,
                "iq": self._torque / KT if KT else 0.0,
                "vbus": self._vbus,
                "pos_ref": self._pos_ref,
                "vel_ref": self._vel_ref,
                "is_hardware": False,
            }

    # ----------------------------------------------------------- physics
    def _physics_loop(self) -> None:
        last = time.perf_counter()
        while not self._stop_event.is_set():
            now = time.perf_counter()
            dt = now - last
            last = now
            # clamp dt to avoid instability on hiccups
            dt = min(dt, 0.005)
            self._step(dt)
            # sleep to target rate
            sleep_for = self._dt - (time.perf_counter() - now)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _step(self, dt: float) -> None:
        with self._lock:
            mode = self._run_mode
            enabled = self._enabled
            pos = self._pos
            vel = self._vel

            if not enabled:
                # coasting: only damping + friction act on the shaft
                tau = 0.0
            else:
                tau = self._compute_torque(mode, pos, vel, dt)

            # saturate torque
            tau = _clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)

            # friction (viscous + coulomb with smooth sign)
            coulomb = COULOMB_FRICTION * math.tanh(vel * 10.0)
            acc = (tau - DAMPING * vel - coulomb) / INERTIA

            # integrate (semi-implicit Euler)
            vel += acc * dt
            # clamp velocity to hard limit
            vel = _clip(vel, -VEL_LIMIT, VEL_LIMIT)
            pos += vel * dt

            # soft position limit: bounce off the mechanical ends
            if pos > POS_LIMIT:
                pos = POS_LIMIT
                if vel > 0:
                    vel = -vel * 0.3
            elif pos < -POS_LIMIT:
                pos = -POS_LIMIT
                if vel < 0:
                    vel = -vel * 0.3

            self._pos = pos
            self._vel = vel
            self._torque = tau

            # temperature model: heat from Joule/torque losses, cool to ambient
            heat = 0.02 * (tau * tau) / (TORQUE_LIMIT * TORQUE_LIMIT)
            cool = 0.01 * (self._temp - AMBIENT_TEMP)
            self._temp += (heat - cool) * dt
            self._temp = _clip(self._temp, AMBIENT_TEMP, 90.0)

    def _compute_torque(self, mode: int, pos: float, vel: float, dt: float) -> float:
        if mode == MODE_MIT:
            # MIT impedance control with feed-forward
            tau = (
                self._mit_kp * (self._mit_pos - pos)
                + self._mit_kd * (self._mit_vel - vel)
                + self._mit_torque
            )
            return tau

        if mode == MODE_CURRENT:
            # direct torque from iq
            return KT * self._iq_ref

        if mode == MODE_VELOCITY:
            # velocity loop: track spd_ref with acc + current limit
            vel_err = self._spd_ref - vel
            tau_limit = self._limit_cur * KT
            # proportional velocity gain
            tau_cmd = vel_err * (self._loc_kp * 0.5)
            # enforce acceleration limit by clamping delta torque
            max_dtau = self._acc_rad * INERTIA
            tau_cmd = _clip(tau_cmd, self._torque - max_dtau, self._torque + max_dtau)
            tau_cmd = _clip(tau_cmd, -tau_limit, tau_limit)
            return tau_cmd

        if mode == MODE_PP:
            # follow trapezoidal profile, then hold position
            now = time.perf_counter()
            pos_ref, vel_ref = self._pp.sample(now)
            self._pos_ref = pos_ref
            self._vel_ref = vel_ref
            tau = self._loc_kp * (pos_ref - pos) + self._spd_kp * (vel_ref - vel)
            return tau

        if mode == MODE_CSP:
            # streamed position with velocity clamp
            raw_vel = self._loc_kp * (self._loc_ref - pos)
            vel_ref = _clip(raw_vel, -self._limit_spd, self._limit_spd)
            self._pos_ref = self._loc_ref
            self._vel_ref = vel_ref
            # track the clamped velocity reference
            tau = self._loc_kp * 0.1 * (self._loc_ref - pos) + self._spd_kp * 5.0 * (vel_ref - vel)
            return tau

        return 0.0
