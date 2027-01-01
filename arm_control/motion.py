"""One motion session per controller; no simulator or API dependencies."""

import math
from dataclasses import dataclass

from .joint_reference import JointReference

CONTROL_HZ = 100.
FEEDBACK_MAX_AGE_S = .25


@dataclass(frozen=True)
class MotionProfile:
    arm_acceleration: float = 2.
    shoulder_acceleration: float = 2.
    shoulder_velocity: float = .5
    gripper_acceleration: float = 8.
    gripper_velocity: float = 2.
    arm_kd: float = 4.
    gripper_gains: tuple[float, float] | None = None

    def acceleration(self, ids):
        return {mid: (self.gripper_acceleration if mid == 6 else self.shoulder_acceleration if mid == 2
                      else self.arm_acceleration) for mid in ids}


STANDARD_MOTION = MotionProfile()
CARRY_MOTION = MotionProfile(shoulder_acceleration=.75, shoulder_velocity=.24, gripper_velocity=1.7,
                             arm_kd=5., gripper_gains=(8., .5))


class MotionSession:
    """Reference generation and arrival evidence under the owner's control lock."""

    settle_window_s = .15

    def __init__(self, limits, period, acceleration=None, *, position_tolerance=.025, velocity_tolerance=.01,
                 require_applied=True):
        self.limits, self.period, self.acceleration = limits, period, acceleration
        self.position_tolerance, self.velocity_tolerance = position_tolerance, velocity_tolerance
        self.require_applied = require_applied
        self.reset()

    def reset(self, goals=None, *, state='idle'):
        self.goals = dict(goals or {})
        self._reference = (JointReference(self.goals, self.limits, self.acceleration, self.period)
                           if self.goals and self.acceleration is not None else None)
        self.state, self.elapsed = state, 0.
        self._since = {}
        self._latest = {}

    def accept(self, goals):
        if goals != self.goals or self.state in ('idle', 'cancelled', 'faulted'):
            changed = (set(self.goals) ^ set(goals)) | {mid for mid in goals if goals[mid] != self.goals.get(mid)}
            for mid in changed:
                self._since.pop(mid, None)
                self._latest.pop(mid, None)
            self.goals, self.state = dict(goals), 'executing'
            self.elapsed = self.duration()

    def references(self, goals, dt):
        if goals != self.goals:
            self.accept(goals)
        if self._reference is None:
            return {mid: (goal, 0.) for mid, goal in goals.items()}
        return self._reference.advance(goals, min(dt, .05))

    def observe(self, feedback, timestamps, issues, applied, now):
        for mid, goal in self.goals.items():
            stamp = timestamps.get(mid)
            stamp = stamp[1] if stamp else None
            row = feedback.get(mid) or {}
            p, v = row.get('position_rad', math.nan), row.get('velocity_rad_s', math.nan)
            if (stamp is None or not 0 <= now - stamp <= FEEDBACK_MAX_AGE_S or issues.get(mid)
                    or p is None or v is None or not math.isfinite(p) or not math.isfinite(v)
                    or (self.require_applied and (applied.get(mid) is None or abs(applied[mid] - goal) > 1e-9))
                    or abs(p - goal) > self.position_tolerance or abs(v) > self.velocity_tolerance):
                self._since.pop(mid, None)
                self._latest.pop(mid, None)
            elif mid not in self._latest or stamp > self._latest[mid]:
                if mid not in self._latest or stamp - self._latest[mid] > FEEDBACK_MAX_AGE_S:
                    self._since[mid] = stamp
                self._latest[mid] = stamp
        self.elapsed = self.duration(now=now)
        if self.state not in ('cancelled', 'faulted', 'idle'):
            self.state = 'settled' if self.elapsed + 1e-9 >= self.settle_window_s else 'executing'

    def duration(self, ids=None, *, now=None):
        ids = tuple(self.goals if ids is None else ids)
        if not ids or any(mid not in self._since or (now is not None and now - self._latest[mid] > FEEDBACK_MAX_AGE_S)
                          for mid in ids):
            return 0.
        return round(min(self._latest[mid] - self._since[mid] for mid in ids), 12)

    def status(self, now, *, active=True, ids=None):
        duration = self.duration(ids, now=now) if active else 0.
        state = self.state if active or self.state in ('cancelled', 'faulted') else 'idle'
        if state == 'settled' and self.duration(now=now) + 1e-9 < self.settle_window_s:
            state = 'executing'
        return {'state': state, 'settled_duration_s': duration,
                'stop_confirmed': True if active and duration + 1e-9 >= self.settle_window_s else None}
