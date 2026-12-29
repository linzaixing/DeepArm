"""Headless CPU PushT demo using the official gym-pusht 0.1.8 physics."""

import argparse
import json
from dataclasses import asdict
from math import cos, dist, hypot, pi, remainder, sin, tau

import numpy as np
from gym_pusht.envs.pusht import PushTEnv, pymunk_to_shapely
from shapely.geometry import LineString, Point as ShapePoint, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .pusht_agent import SUCCESS_COVERAGE, Observation, Point, Pose, Push, run_task

SCENARIOS: dict[str, tuple[Point, Pose]] = {
    "translation": ((382.0, 309.0), (286.0, 277.0, pi / 4)),
    "rotation": ((376.0, 290.0), (270.0, 267.0, 0.23)),
}


def _in_bounds(point: Point) -> bool:
    # The environment's walls begin five units in from the border; the pusher has radius 15.
    return all(23.0 <= coord <= 489.0 for coord in point)


def _visible(a: Point, b: Point, obstacle) -> bool:
    return a == b or LineString((a, b)).relate_pattern(obstacle, "F********")


RouteTable = dict[Point, tuple[float, tuple[Point, ...]]]


def _reachable_corners(start: Point, corners: list[Point], obstacle) -> RouteTable:
    """Shortest paths to the clearance outline, reused for all contact candidates."""
    paths = {start: (0.0, ())}
    remaining = set(corners)
    active = start
    while True:
        distance, route = paths[active]
        for corner in sorted(remaining):
            d = distance + dist(active, corner)
            if (corner not in paths or d < paths[corner][0]) and _visible(active, corner, obstacle):
                paths[corner] = (d, (*route, corner))
        active = min((corner for corner in sorted(remaining) if corner in paths),
                     key=lambda corner: paths[corner][0], default=None)
        if active is None:
            return paths
        remaining.remove(active)


def _route_to(target: Point, paths: RouteTable, obstacle) -> tuple[Point, ...]:
    if obstacle.covers(ShapePoint(target)):
        return ()
    feasible = ((distance + dist(point, target), (*route, target))
                for point, (distance, route) in paths.items() if _visible(point, target, obstacle))
    return min(feasible, key=lambda item: item[0], default=(0.0, ()))[1]


def _pose(env: PushTEnv) -> Pose:
    return env.block.position.x, env.block.position.y, env.block.angle


def _block_polygon(env: PushTEnv):
    return orient(unary_union(pymunk_to_shapely(env.block, env.block.shapes).geoms), sign=1.0)


def _local_polygon(shape):
    return Polygon([tuple(v) for v in shape.get_vertices()])


def _quality(pose: Pose, goal: Pose, coverage: float) -> float:
    xy_error = dist(pose[:2], goal[:2])
    angle_error = abs(remainder(pose[2] - goal[2], tau))
    return coverage - xy_error / 150.0 - angle_error * 0.20


def _set_poses(env: PushTEnv, pusher: Point, block: Pose) -> None:
    # Assign angle before position: rotating the body shifts the reported origin around its CoG.
    env.block.angle = block[2]
    env.block.position = block[:2]
    env.agent.position = pusher
    for body in (env.block, env.agent):
        body.velocity = (0, 0)
        body.angular_velocity = 0
        env.space.reindex_shapes_for_body(body)


class _RolloutEnv(PushTEnv):
    def _get_coverage(self):
        # Only a completed candidate is scored; skip polygon intersection on internal ticks.
        return 0.0

    def measure_coverage(self):
        return super()._get_coverage()


def _drive(env: PushTEnv, target: Point, ticks: int, checkpoint=None) -> int:
    action = np.asarray(target, dtype=np.float32)
    contacts = 0
    for _ in range(ticks):
        if checkpoint is not None:
            checkpoint()
        # Step the bare physics environment across gym-pusht's 95% threshold.
        # DeepArm judges the stable, uncovered view only after withdrawal.
        contacts += env.step(action)[-1]["n_contacts"]
    return contacts


def _execute_push(env: PushTEnv, push: Push, checkpoint=None) -> tuple[bool, int]:
    for waypoint in push.approach:
        if _drive(env, waypoint, 7, checkpoint):
            return False, 0  # unintended contact on the way to the start
    contacts = _drive(env, push.end, 6, checkpoint)
    _drive(env, push.approach[-1], 9, checkpoint)
    return True, contacts


class Simulation:
    """Implement the task backend without loading models, devices, or a display."""

    def __init__(self, scenario: str):
        pusher, block = SCENARIOS[scenario]
        self.env = PushTEnv(obs_type="state")
        self.shadow = _RolloutEnv(obs_type="state")
        self.env.reset(seed=0)
        _set_poses(self.env, pusher, block)
        self.goal = tuple(float(v) for v in self.env.goal_pose)
        self.radius = next(iter(self.env.agent.shapes)).radius
        self.revision = 0
        self.push_contacts = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.env.close()
        self.shadow.close()

    def touching_block(self) -> bool:
        return _block_polygon(self.env).distance(ShapePoint(tuple(self.env.agent.position))) <= self.radius

    def observe(self) -> Observation | None:
        if self.touching_block() or not _block_is_stable(self.env):
            return None
        pose = _pose(self.env)
        coverage = float(np.clip(self.env._get_coverage(), 0.0, 1.0))
        return Observation(self.revision, pose, coverage, _quality(pose, self.goal, coverage))

    def plan(self, excluded_sides: frozenset[int]) -> Push | None:
        env = self.env
        pusher, pose = tuple(env.agent.position), _pose(env)
        block = _block_polygon(env)
        # Use local-frame edges so side IDs stay attached to the object as it rotates.
        local = unary_union([_local_polygon(s) for s in env.block.shapes])
        points = [tuple(env.block.local_to_world(v)) for v in orient(local, sign=1.0).exterior.coords]
        # The actual obstacle for a circular pusher has rounded corners. The
        # wider mitered outline below provides convenient path waypoints only.
        obstacle = block.buffer(self.radius + 1.0)
        if obstacle.contains(ShapePoint(pusher)):
            return None
        outline = block.buffer(self.radius + 5.0, join_style="mitre")
        corners = [v for v in list(outline.exterior.coords)[:-1] if _in_bounds(v)]
        paths = _reachable_corners(pusher, corners, obstacle)
        best_push, best_score = None, (False, float("-inf"))
        travels = (5.0, 11.0, 21.0, 36.0, 51.0)
        if env._get_coverage() >= 0.90:
            # Small contact displacements avoid overshooting the goal during alignment.
            travels = tuple(step * 0.25 for step in range(1, 20)) + travels
        for side, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
            if side in excluded_sides:
                continue
            dx, dy = bx - ax, by - ay
            norm = hypot(dx, dy)
            if norm < 1e-6:
                continue
            nx, ny = -dy / norm, dx / norm  # inward for a counterclockwise outline
            for fraction in (0.19, 0.5, 0.81):
                x, y = ax + fraction * dx, ay + fraction * dy
                for angle in (0.0, -0.4, 0.4):
                    ux = nx * cos(angle) - ny * sin(angle)
                    uy = nx * sin(angle) + ny * cos(angle)
                    clearance = self.radius + 11.0
                    approach = x - ux * clearance, y - uy * clearance
                    if not _in_bounds(approach):
                        continue
                    route = _route_to(approach, paths, obstacle)
                    if not route:
                        continue
                    for travel in travels:
                        end = x + ux * (travel - self.radius), y + uy * (travel - self.radius)
                        if not _in_bounds(end):
                            continue
                        push = Push(side, route, end)
                        score = self._predict(pusher, pose, push)
                        if score is not None and score > best_score:
                            best_score, best_push = score, push
        return best_push

    def _predict(self, pusher: Point, pose: Pose, push: Push) -> tuple[bool, float] | None:
        shadow = self.shadow
        shadow.reset(seed=0)
        _set_poses(shadow, pusher, pose)
        approached, contacts = _execute_push(shadow, push)
        if not approached or not contacts:
            return None
        block = _block_polygon(shadow)
        pusher_clearance = block.distance(ShapePoint(tuple(shadow.agent.position)))
        if pusher_clearance <= self.radius + 1.0:
            return None
        if not _block_is_stable(shadow):
            return None
        coverage = shadow.measure_coverage()
        return coverage >= SUCCESS_COVERAGE, _quality(_pose(shadow), self.goal, coverage)

    def execute(self, push: Push, *, checkpoint=None) -> None:
        try:
            _, contacts = _execute_push(self.env, push, checkpoint)
            self.push_contacts += contacts
        finally:
            # A partly executed move also invalidates the caller's old observation.
            self.revision += 1


def _block_is_stable(env: PushTEnv) -> bool:
    return env.block.velocity.length <= 1.0 and abs(env.block.angular_velocity) <= 0.05


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--max-pushes", type=int, default=20)
    parser.add_argument("--json", action="store_true", help="include the full observation and action trace")
    args = parser.parse_args()
    if args.max_pushes < 1:
        parser.error("--max-pushes must be positive")

    results = []
    total_pushes = 0
    for name in SCENARIOS if args.scenario == "all" else (args.scenario,):
        with Simulation(name) as sim:
            result = run_task(sim, max_pushes=args.max_pushes)
        pushes = len(result.steps)
        total_pushes += pushes
        results.append({"scenario": name, "success": result.success, "pushes": pushes, **asdict(result)})
        if not args.json:
            before = f"{result.initial.coverage:.2%}" if result.initial else "unknown"
            after = f"{result.final.coverage:.2%}" if result.final else "unknown"
            print(f"{name}: {before} -> {after} | pushes={pushes} | {result.reason}")
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        print(f"total: pushes={total_pushes}")
    return 0 if all(row["success"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
