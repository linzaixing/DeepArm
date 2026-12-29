"""Inspect a PushT image and try or execute exactly one caller-chosen push."""

import argparse
from contextlib import contextmanager
import json
import os
from dataclasses import asdict, dataclass
from math import cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
import tempfile

import cv2
import numpy as np
from shapely.geometry import Point as ShapePoint
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .pusht_agent import SUCCESS_COVERAGE, Push
from .pusht_sim import (
    SCENARIOS,
    Simulation,
    _block_is_stable,
    _block_polygon,
    _execute_push,
    _in_bounds,
    _local_polygon,
    _pose,
    _reachable_corners,
    _route_to,
    _set_poses,
)


@dataclass(frozen=True)
class Choice:
    side: int
    fraction: float  # 0 at A, 1 at B on the selected edge
    angle: float  # degrees clockwise from the inward normal in the displayed image
    distance: float  # units of travel past nominal contact on the 512x512 board


def _outline_for(env, body):
    local = unary_union([_local_polygon(s) for s in env.block.shapes])
    return [tuple(body.local_to_world(p)) for p in orient(local, sign=1.0).exterior.coords]


def _edges(env):
    loop = _outline_for(env, env.block)
    return list(zip(loop, loop[1:]))


def _one_push(sim, choice):
    values = (choice.fraction, choice.angle, choice.distance)
    if (not all(isfinite(value) for value in values) or not 0 <= choice.fraction <= 1
            or not -60 <= choice.angle <= 60 or not 0 < choice.distance <= 52):
        raise ValueError("expected fraction in [0, 1], angle in [-60, 60], and distance in (0, 52]")
    edges = _edges(sim.env)
    if not 0 <= choice.side < len(edges):
        raise ValueError("unknown contact edge")

    (ax, ay), (bx, by) = edges[choice.side]
    dx, dy = bx - ax, by - ay
    length = hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    angle = radians(choice.angle)
    ux, uy = nx * cos(angle) - ny * sin(angle), nx * sin(angle) + ny * cos(angle)
    x, y = ax + choice.fraction * dx, ay + choice.fraction * dy
    start = x - ux * (sim.radius + 11.0), y - uy * (sim.radius + 11.0)
    end = x + ux * (choice.distance - sim.radius), y + uy * (choice.distance - sim.radius)
    pusher = tuple(sim.env.agent.position)
    block = _block_polygon(sim.env)
    obstacle = block.buffer(sim.radius + 1.0)
    if obstacle.contains(ShapePoint(pusher)) or not all(map(_in_bounds, (start, end))):
        return None
    outline = block.buffer(sim.radius + 5.0, join_style="mitre")
    corners = [p for p in list(outline.exterior.coords)[:-1] if _in_bounds(p)]
    route = _route_to(start, _reachable_corners(pusher, corners, obstacle), obstacle)
    return Push(choice.side, route, end) if route else None


def _table(env, revision, coverage, *, forecast=False):
    x, y, angle = _pose(env)
    gx, gy, ga = env.goal_pose
    return {
        "revision": revision,
        "block": {"x": x, "y": y, "angle_deg": degrees(angle)},
        "goal": {"x": float(gx), "y": float(gy), "angle_deg": degrees(ga)},
        "pusher": list(env.agent.position),
        "coverage": float(coverage) if coverage is not None else None,
        "success": bool(not forecast and coverage is not None and coverage >= SUCCESS_COVERAGE),
    }


class VisualSession:
    def __init__(self, scenario, events=()):
        self.scenario = scenario
        self.sim = Simulation(scenario)
        self.events = list(events)
        for event in self.events:
            if event["kind"] == "push":
                move = event["waypoints"]
                self.sim.execute(Push(move["side"], tuple(tuple(p) for p in move["approach"]), tuple(move["end"])))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sim.__exit__(*exc)

    def observe(self):
        sample = self.sim.observe()
        return _table(self.sim.env, self.sim.revision, sample.coverage if sample else None)

    def _checked_push(self, revision, choice):
        current = self.observe()
        if revision != current["revision"]:
            raise ValueError(f"stale revision; observe revision {current['revision']}")
        if current["coverage"] is None or current["success"]:
            raise ValueError("the scene is unstable or the task is already complete")
        return _one_push(self.sim, choice)

    def try_push(self, revision, choice, note="", image=None, *, record=True):
        push = self._checked_push(revision, choice)
        result = {"feasible": False, "predicted": None}
        if push is not None:
            shadow = self.sim.shadow
            shadow.reset(seed=0)
            _set_poses(shadow, tuple(self.sim.env.agent.position), _pose(self.sim.env))
            approach_ok, contacts = _execute_push(shadow, push)
            clearance = _block_polygon(shadow).distance(ShapePoint(tuple(shadow.agent.position)))
            if approach_ok and contacts and clearance > self.sim.radius and _block_is_stable(shadow):
                observation = _table(shadow, revision, shadow.measure_coverage(), forecast=True)
                observation["would_reach_goal"] = observation["coverage"] >= SUCCESS_COVERAGE
                result = {"feasible": True, "predicted": observation}
                if image:
                    _render(shadow, observation, image, label="PREVIEW (not executed)")
        if record:
            self.events.append({"kind": "try", "revision": revision, "choice": asdict(choice), "note": note, **result})
        return result

    def push(self, revision, choice, note="", *, checkpoint=None, record=True):
        push = self._checked_push(revision, choice)
        if push is None:
            raise ValueError("requested approach or target is unreachable; no push dispatched")
        prior_contacts = self.sim.push_contacts
        self.sim.execute(push, checkpoint=checkpoint)
        observed = self.observe()
        if record:
            self.events.append({"kind": "push", "revision": revision, "choice": asdict(choice), "note": note,
                                "waypoints": asdict(push), "contacts": self.sim.push_contacts - prior_contacts,
                                "observed": observed})
        return observed

    def report(self):
        return {"scenario": self.scenario, "pushes": self.sim.revision,
                "trials": sum(event["kind"] == "try" for event in self.events),
                "current": self.observe(), "events": self.events}


def render_frame(env, observation, *, label="OBSERVATION"):
    frame = np.full((750, 750, 3), 250, dtype=np.uint8)
    scale, offset = 1.35, 30

    def point(xy):
        return tuple(round(value * scale + offset) for value in xy)

    def polygon(body):
        return np.asarray([point(p) for p in _outline_for(env, body)], dtype=np.int32)

    for i in range(0, 513, 64):
        cv2.line(frame, point((i, 0)), point((i, 512)), (226, 226, 226))
        cv2.line(frame, point((0, i)), point((512, i)), (226, 226, 226))
    cv2.rectangle(frame, point((5, 5)), point((506, 506)), (105, 105, 105), 1)
    block = polygon(env.block)
    target = env.get_goal_pose_body(env.goal_pose)
    goal = polygon(target)
    cv2.fillPoly(frame, [block], (80, 115, 226), lineType=cv2.LINE_AA)
    cv2.polylines(frame, [goal], True, (28, 150, 42), 3, cv2.LINE_AA)
    cv2.circle(frame, point(tuple(env.agent.position)), round(15 * scale), (220, 108, 24), -1, cv2.LINE_AA)
    for side, ((ax, ay), (bx, by)) in enumerate(_edges(env)):
        dx, dy = bx - ax, by - ay
        size = hypot(dx, dy)
        a = point((ax + 0.18 * dx, ay + 0.18 * dy))
        b = point((ax + 0.80 * dx, ay + 0.80 * dy))
        cv2.arrowedLine(frame, a, b, (46, 36, 40), 1, cv2.LINE_AA, tipLength=0.25)
        x, y = point(((ax + bx) / 2 + 10 * dy / size, (ay + by) / 2 - 10 * dx / size))
        cv2.circle(frame, (x, y), 9, (235, 248, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, str(side), (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (30, 30, 30), 1, cv2.LINE_AA)

    coverage = observation["coverage"]
    progress = "unknown" if coverage is None else f"{coverage:.3%}"
    lines = [f"{label} | rev {observation['revision']} | coverage {progress}",
             "Orange: current T | Green: goal | Blue: pusher | Arrows: A to B", "X points right; Y points down"]
    for y, text in zip((24, 706, 731), lines):
        cv2.putText(frame, text, (43, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (35, 35, 35), 1, cv2.LINE_AA)
    return frame


def _render(env, observation, output, *, label="OBSERVATION"):
    if not cv2.imwrite(str(output), render_frame(env, observation, label=label)):
        raise ValueError(f"could not save image: {output}")


@contextmanager
def _session_lock(session_path: Path):
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX fallback
        yield
        return
    session_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = session_path.with_name(session_path.name + ".lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path, help="local action journal file")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("scenario", choices=SCENARIOS)
    start.add_argument("--image", type=Path)
    commands.add_parser("observe").add_argument("--image", type=Path)
    commands.add_parser("report")
    for name in ("try", "push"):
        command = commands.add_parser(name)
        command.add_argument("--revision", required=True, type=int)
        command.add_argument("--side", required=True, type=int)
        command.add_argument("--fraction", required=True, type=float)
        command.add_argument("--angle", required=True, type=float, help="degrees clockwise from the inward normal")
        command.add_argument("--distance", required=True, type=float)
        command.add_argument("--note", default="")
        command.add_argument("--image", type=Path)
    args = parser.parse_args()

    try:
        with _session_lock(args.session):
            if args.command == "start":
                if args.session.exists():
                    raise ValueError("session already exists; use a new journal path")
                saved = {"scenario": args.scenario, "events": []}
            else:
                saved = json.loads(args.session.read_text())
            with VisualSession(**saved) as session:
                if args.command == "report":
                    result = session.report()
                elif args.command in ("start", "observe"):
                    result = session.observe()
                    result["edges"] = _edges(session.sim.env)
                else:
                    choice = Choice(args.side, args.fraction, args.angle, args.distance)
                    if args.command == "try":
                        result = session.try_push(args.revision, choice, args.note, args.image)
                    else:
                        result = session.push(args.revision, choice, args.note)
                if args.command in ("start", "observe", "push") and args.image:
                    _render(session.sim.env, result, args.image)
                if args.command in ("start", "try", "push"):
                    payload = json.dumps({"scenario": session.scenario, "events": session.events}, allow_nan=False)
                    fd, tmp_name = tempfile.mkstemp(prefix=args.session.name + ".", suffix=".tmp",
                                                    dir=str(args.session.parent))
                    tmp_path = Path(tmp_name)
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as f:
                            f.write(payload)
                        tmp_path.replace(args.session)
                    except BaseException:
                        tmp_path.unlink(missing_ok=True)
                        raise
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
