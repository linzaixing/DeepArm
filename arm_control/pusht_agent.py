"""Feedback-driven PushT task, independent of the source of observations."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

Point = tuple[float, float]
Pose = tuple[float, float, float]
# DeepArm's acceptance threshold, independent of the upstream reward and termination flag.
SUCCESS_COVERAGE = 0.99


@dataclass(frozen=True)
class Observation:
    index: int
    pose: Pose
    coverage: float
    quality: float  # higher is closer to the desired pose, including before overlap

    def valid(self) -> bool:
        return (self.index >= 0 and len(self.pose) == 3
                and all(isfinite(v) for v in (*self.pose, self.coverage, self.quality))
                and 0.0 <= self.coverage <= 1.0)


@dataclass(frozen=True)
class Push:
    side: int
    approach: tuple[Point, ...]  # last point is also the withdrawal target
    end: Point


class Backend(Protocol):
    def observe(self) -> Observation | None: ...
    def plan(self, excluded_sides: frozenset[int]) -> Push | None: ...
    def execute(self, push: Push) -> None: ...


@dataclass(frozen=True)
class Step:
    push: Push
    observed: Observation | None


@dataclass(frozen=True)
class RunResult:
    reason: str
    initial: Observation | None
    final: Observation | None
    steps: tuple[Step, ...]

    @property
    def success(self) -> bool:
        return self.reason == "goal_reached"


def run_task(backend: Backend, *, max_pushes: int = 20) -> RunResult:
    """Dispatch one push at a time, using only fresh evidence to assess success."""
    if max_pushes < 1:
        raise ValueError("max_pushes must be positive")

    initial = backend.observe()
    if initial is None or not initial.valid():
        return RunResult("invalid_observation", None, None, ())

    current = initial
    steps = []
    excluded: set[int] = set()
    stalled = 0
    best = current.quality
    while True:
        if current.coverage >= SUCCESS_COVERAGE:
            reason = "goal_reached"
            break
        if len(steps) == max_pushes:
            reason = "no_progress" if stalled or excluded else "push_budget_exhausted"
            break
        push = backend.plan(frozenset(excluded))
        if push is None:
            reason = "no_progress" if stalled or excluded else "no_feasible_push"
            break

        backend.execute(push)
        observed = backend.observe()
        if observed is None or not observed.valid():
            steps.append(Step(push, None))
            reason = "invalid_observation"
            break
        if observed.index <= current.index:
            steps.append(Step(push, None))
            reason = "stale_observation"
            break
        steps.append(Step(push, observed))
        current = observed

        if current.quality > best + 0.002:
            best = current.quality
            stalled = 0
            excluded.clear()
        else:
            stalled += 1
            if stalled == 2:
                excluded.add(push.side)
                stalled = 0

    return RunResult(reason, initial, current, tuple(steps))
