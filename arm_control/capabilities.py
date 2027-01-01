"""Joint and kinematics operations independent of transport or application tasks."""

import math
import time
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Protocol

import numpy as np

from .kinematics import ARM_JOINT_NAMES, BASE_FRAME, TOOL_FRAME, URDF_PATH, DeepArmKinematics, KinematicsError
from .protocol import ARM_MOTOR_LIMITS
from .safety import JointLimit, SafetyLimiter, default_limits
from .mujoco_arm import create_sim_arm
from .motion import CONTROL_HZ, FEEDBACK_MAX_AGE_S, STANDARD_MOTION

ARM_IDS = tuple(range(1, 6))
GRIPPER_ID = 6


def submit_joint_command(backend, targets):
    """Validate and submit an absolute batch in the selected backend's frame."""
    batch = {}
    for mid, position in targets:
        if type(mid) is not int or mid not in backend.limiter:
            return {"accepted": False, "code": "UNKNOWN_JOINT"}
        if mid in batch:
            return {"accepted": False, "code": "DUPLICATE_JOINT", "joint_id": mid}
        if not _finite(position):
            return {"accepted": False, "code": "INVALID_POSITION", "joint_id": mid}
        batch[mid] = float(position)
    if not batch:
        return {"accepted": False, "code": "EMPTY_TARGETS"}
    code, rejected_id = backend.submit_position_targets(batch, FEEDBACK_MAX_AGE_S)
    if code != "ACCEPTED":
        return {"accepted": False, "code": code, "joint_id": rejected_id}
    return {"accepted": True, "code": code, "targets": _targets(batch.items())}


class JointBackend(Protocol):
    """Positions use URDF radians for arm joints and motor radians for ID6.

    An adapter with native motor coordinates must convert both feedback and
    commands here. Validate and submit each batch under the same ownership lock.
    """

    is_simulator: bool
    is_enabled: bool
    is_running: bool
    limiter: SafetyLimiter

    def joint_samples(self, ids): ...
    def submit_position_targets(self, targets, max_feedback_age_s): ...


class ArmCapabilities:
    def __init__(self, backend: JointBackend, kinematics=None, *, arm_frame='urdf'):
        self.backend = backend
        self.kinematics = kinematics
        self.arm_frame = arm_frame

    def joint_status(self, joint_ids=None):
        """Read feedback in the command frame: URDF for the arm, motor for the gripper."""
        ids = self.backend.limiter.ids if joint_ids is None else list(joint_ids)
        if not ids or any(type(mid) is not int or mid not in self.backend.limiter for mid in ids):
            return {"ok": False, "code": "UNKNOWN_JOINT"}
        if len(set(ids)) != len(ids):
            return {"ok": False, "code": "DUPLICATE_JOINT"}
        rows = []
        read_batch = getattr(self.backend, 'motion_sample_batch', None)
        if read_batch is None:
            samples = self.backend.joint_samples(ids)
            now = getattr(self.backend, "feedback_clock", time.monotonic)()
            motion = None
        else:
            samples, now, motion = read_batch(ids)
        for mid in ids:
            feedback, stamp, target, issues = samples[mid]
            limit = self.backend.limiter.limit_of(mid)
            age = None if stamp is None else now - stamp[1]
            valid = (self.backend.is_running and age is not None and 0 <= age <= FEEDBACK_MAX_AGE_S
                     and not issues and _finite(feedback.get("position_rad")))
            row = {key: feedback.get(key) if valid and _finite(feedback.get(key)) else None
                   for key in ("position_rad", "velocity_rad_s", "torque_nm", "temperature_c")}
            rows.append({"id": mid, "frame": "motor" if mid == GRIPPER_ID else self.arm_frame, **row,
                         "target_rad": target if _finite(target) else None, "feedback_valid": bool(valid),
                         "feedback_age_s": age, "feedback_timestamp_unix_s": None if stamp is None else stamp[0],
                         "faults": feedback.get("faults") if stamp is not None else None, "issues": issues,
                         "limits_rad": [limit.pos_min, limit.pos_max], "max_velocity_rad_s": limit.max_vel})
        result = {"ok": True, "hardware": not self.backend.is_simulator,
                  "enabled": self.backend.is_enabled, "joints": rows}
        if motion is not None:
            if not all(row['feedback_valid'] and row['velocity_rad_s'] is not None for row in rows):
                motion = {**motion, 'settled_duration_s': 0., 'stop_confirmed': None}
                if motion['state'] == 'settled':
                    motion['state'] = 'executing'
            result['motion'] = motion
        return result

    def motion_status(self, ids=None):
        return self.backend.motion_status(ids)

    def cancel_motion(self):
        cancel = getattr(self.backend, 'cancel_motion', None)
        code = cancel() if cancel is not None else 'UNSUPPORTED'
        return {'accepted': code == 'CANCELLED', 'code': code}

    def advance_until_settled(self, ids, max_ticks, *, after_tick=None):
        """Drive a stepped controller to a measured stop, or report timeout."""
        if type(max_ticks) is not int or max_ticks < 1:
            raise ValueError('max_ticks must be a positive integer')
        ids = tuple(ids)
        if not ids or len(set(ids)) != len(ids) or any(mid not in self.backend.limiter for mid in ids):
            raise ValueError('Expected unique controlled joints')
        for _ in range(max_ticks):
            self.backend.advance(1, after_tick=after_tick)
            status = self.motion_status(ids)
            if status['stop_confirmed'] or status['state'] == 'faulted':
                return status
        return {**status, 'timed_out': True}

    def joint_command(self, targets: Iterable[tuple[int, float]]):
        """Submit finite, absolute positions without interpreting application goals."""
        return submit_joint_command(self.backend, targets)

    def forward_kinematics(self, angles_rad):
        if self.kinematics is None:
            return {"ok": False, "code": "KINEMATICS_UNAVAILABLE"}
        try:
            pose = self.kinematics.forward_kinematics(_arm_degrees(angles_rad))
        except (KinematicsError, TypeError, ValueError, OverflowError) as exc:
            return {"ok": False, "code": "FK_INPUT", "detail": str(exc)}
        return {"ok": True, "base_frame": BASE_FRAME, "tool_frame": TOOL_FRAME, "pose": pose.tolist()}

    def inverse_kinematics(self, pose, seed_rad, require_orientation=False):
        if self.kinematics is None:
            return {"converged": False, "code": "KINEMATICS_UNAVAILABLE"}
        try:
            result = self.kinematics.solve_ik(_arm_degrees(seed_rad), pose,
                                              require_orientation=require_orientation)
        except (KinematicsError, TypeError, ValueError, OverflowError) as exc:
            return {"converged": False, "code": "IK_INPUT", "detail": str(exc)}
        data = {"converged": result.converged, "base_frame": BASE_FRAME, "tool_frame": TOOL_FRAME,
                "position_error_m": result.position_error_m if _finite(result.position_error_m) else None,
                "orientation_error_rad": result.orientation_error_rad if _finite(result.orientation_error_rad) else None}
        if result.converged:
            data["targets"] = _targets(zip(ARM_IDS, np.radians(result.joint_positions_deg)))
        else:
            data["code"] = "IK_NOT_CONVERGED"
        return data


def _finite(value):
    try:
        return (isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value))
    except OverflowError:
        return False


def _arm_degrees(angles):
    if len(angles) != len(ARM_IDS) or not all(_finite(angle) for angle in angles):
        raise ValueError("expected five finite URDF angles in radians (ID1–ID5)")
    return np.degrees(angles)


def _targets(items):
    return [{"id": mid, "position_rad": float(value)} for mid, value in items]


def build_simulation_capabilities(*, stepped=False, profile=STANDARD_MOTION, engine=None, scene_setup=None):
    """Build and enable a simulation with the shared reference and tracking profile."""
    limits = default_limits(ARM_IDS)
    kin = DeepArmKinematics(URDF_PATH, target_frame_name=TOOL_FRAME, joint_names=ARM_JOINT_NAMES,
                            soft_limits={name: (lim.pos_min, lim.pos_max) for name, lim in zip(ARM_JOINT_NAMES, limits)})
    for name, lim in zip(ARM_JOINT_NAMES, limits):
        lim.pos_min, lim.pos_max = kin.limits[name]
        if lim.mid == 2:
            lim.max_vel = profile.shoulder_velocity
    lo, hi = ARM_MOTOR_LIMITS[GRIPPER_ID]
    limits.append(JointLimit(GRIPPER_ID, "gripper", lo, hi, max_step=.08, max_vel=profile.gripper_velocity,
                             relative_window=False, multi_turn=False))
    backend = create_sim_arm(limits, loop_hz=CONTROL_HZ, stepped=stepped, engine=engine, scene_setup=scene_setup,
                             reference_acceleration=profile.acceleration(lim.mid for lim in limits))
    try:
        backend.enable(kd=profile.arm_kd if backend.engine == 'mujoco' else 1.,
                       settle=0. if stepped else .05, verbose=False)
        if profile.gripper_gains is not None:
            backend.set_gains(GRIPPER_ID, *profile.gripper_gains)
        caps = ArmCapabilities(backend, kin)
        deadline = time.monotonic() + .5
        while time.monotonic() < deadline:
            if all(row["feedback_valid"] for row in caps.joint_status()["joints"]):
                return caps
            time.sleep(.01)
        raise RuntimeError('Simulation did not publish healthy initial feedback')
    except BaseException:
        backend.disable()
        raise


@contextmanager
def simulation_capabilities(**options):
    caps = build_simulation_capabilities(**options)
    try:
        yield caps
    finally:
        caps.backend.disable()
