"""Synchronized, velocity- and acceleration-limited joint references for simulation."""

import math

OPEN_RUA_MUJOCO_ACCELERATION = {1: 2., 2: 2., 3: 2., 4: 2., 5: 2., 6: 8.}


class JointReference:
    """Trapezoidal scalar progress along a joint-space segment, including triangular moves."""

    def __init__(self, start, limits, acceleration, period):
        self._position = start
        self._limits = limits
        self._acceleration = acceleration
        self._period = period
        self._goal = start
        self._start = start
        self._delta = {}
        self._time = 0.
        self._brake = None
        self._blend = None
        self._velocity = dict.fromkeys(start, 0.)
        self._speed = {mid: min(limits[mid].max_vel, limits[mid].max_step / period) for mid in start}

    def _begin(self, goal):
        self._goal = goal
        self._start = self._position
        self._delta = {mid: value - self._start[mid] for mid, value in goal.items()
                       if value != self._start[mid]}
        self._time = 0.
        if not self._delta:
            return
        speed = min(self._speed[mid] / abs(delta) for mid, delta in self._delta.items())
        self._a = min(self._acceleration[mid] / abs(delta) for mid, delta in self._delta.items())
        self._v = min(speed, math.sqrt(self._a))
        self._ramp = self._v / self._a
        self._duration = 1. / self._v + self._ramp

    def _progress(self):
        if self._time < self._ramp:
            return .5 * self._a * self._time**2, self._a * self._time
        remaining = max(0., self._duration - self._time)
        if remaining <= self._ramp:
            return 1. - .5 * self._a * remaining**2, self._a * remaining
        return self._v * (self._time - .5 * self._ramp), self._v

    def advance(self, goal, dt):
        if goal != self._goal and self._brake is None:
            if not any(self._velocity.values()):
                self._begin(goal)
            elif self._try_blend(goal):
                self._goal, self._time, self._delta = goal, 0., {}
            else:
                self._brake = (self._position, self._velocity)
                self._blend, self._time = None, 0.
        if self._brake is not None:
            start, velocity = self._brake
            # The previous bounded reference could stop inside the limits;
            # maximum-deceleration braking can only use less travel.
            stop = {mid: abs(v) / self._acceleration[mid] for mid, v in velocity.items()}
            end = max(stop.values())
            self._time += dt
            braking = {}
            for mid, v in velocity.items():
                t = min(self._time, stop[mid])
                final_v = v * (1. - t / stop[mid]) if v else 0.
                braking[mid] = (start[mid] + .5 * (v + final_v) * t, final_v)
            sample = self._output(braking)
            if self._time < end:
                return sample
            dt = self._time - end
            self._brake = None
            self._begin(goal)

        self._time += dt
        if self._blend is not None:
            duration, coefficients = self._blend
            t = self._time
            if t < duration - 1e-12:
                return self._output({mid: (p + t * (v + t * (b + t * c)), v + t * (2*b + t * 3*c))
                                     for mid, (p, v, b, c) in coefficients.items()})
            self._blend = None
        if self._delta:
            if self._time < self._duration - 1e-12:
                progress, speed = self._progress()
                return self._output({mid: (p + progress * self._delta.get(mid, 0.),
                                           speed * self._delta.get(mid, 0.)) for mid, p in self._start.items()})
            self._delta = {}
        return self._output({mid: (value, 0.) for mid, value in self._goal.items()})

    def _output(self, sample):
        self._position = {mid: pos for mid, (pos, _) in sample.items()}
        self._velocity = {mid: vel for mid, (_, vel) in sample.items()}
        return sample

    def _try_blend(self, goal):
        """Splice to a moving waypoint only if the entire cubic respects the limits."""
        axes = [(mid, p, self._velocity[mid], goal[mid] - p) for mid, p in self._position.items()]
        duration = max(self._period, *(abs(d) / self._speed[mid] for mid, _, _, d in axes))
        for _ in range(28):
            coefficients = {}
            for mid, p, v, d in axes:
                lim = self._limits[mid]
                # Bounding the Bézier position hull also rules out soft-limit crossings.
                if not lim.pos_min <= p + v * duration / 3. <= lim.pos_max:
                    break
                b = (3. * d / duration - 2. * v) / duration
                c = (v - 2. * d / duration) / duration**2
                if max(abs(2. * b), abs(2. * b + 6. * c * duration)) > self._acceleration[mid]:
                    break
                peak_t = -b / (3. * c) if c else 0.
                if 0. < peak_t < duration and abs(v + peak_t * b) > self._speed[mid]:
                    break
                coefficients[mid] = (p, v, b, c)
            else:
                self._blend = (duration, coefficients)
                return True
            duration *= 1.18
        return False
