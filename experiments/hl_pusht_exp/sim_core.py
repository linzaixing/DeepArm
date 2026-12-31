"""Self-contained headless gym-pusht evaluation, policy sandbox and parallel pool.

Physics constants and push geometry follow DeepArm's arm_control/pusht_sim.py so
results stay consistent with the repository's verified planner. Policies are pure
Python (only `math` allowed) and never touch simulator objects.
"""
from __future__ import annotations

import ast
import math
import random
import time
from dataclasses import dataclass
from math import cos, dist, hypot, remainder, sin, tau

import numpy as np
from gym_pusht.envs.pusht import PushTEnv, pymunk_to_shapely
from shapely.geometry import LineString, Point as ShapePoint, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

GOAL_THRESHOLD_LIT = 0.95
GOAL_THRESHOLD_STRICT = 0.99
EARLY_STOP_COV = 0.992
DEFAULT_MAX_PUSHES = 15

def _safe_import(name, *args, **kwargs):
    if name == "math":
        return math
    raise ImportError(f"import not allowed in policy sandbox: {name}")


SAFETY_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": range, "enumerate": enumerate, "zip": zip, "float": float,
    "int": int, "bool": bool, "round": round, "pow": pow, "divmod": divmod,
    "sorted": sorted, "any": any, "all": all, "list": list, "dict": dict,
    "tuple": tuple, "set": set, "print": lambda *a, **k: None,
    "isinstance": isinstance, "Exception": Exception, "ValueError": ValueError,
}

FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "input", "breakpoint", "exit",
    "quit", "memoryview", "bytearray", "type", "object", "super", "classmethod",
    "staticmethod", "property", "help", "dir", "id", "hash", "repr",
}

ALLOWED_IMPORTS = {"math"}


def validate_ast(tree: ast.Module, max_lines: int = 360, source: str = "") -> None:
    line_count = len(source.splitlines()) if source else 0
    if line_count > max_lines:
        raise ValueError(f"policy too long: {line_count} lines > {max_lines}")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            else:
                mods = [(node.module or "").split(".")[0]]
            for m in mods:
                if m not in ALLOWED_IMPORTS:
                    raise ValueError(f"forbidden import: {m}")
        elif isinstance(node, ast.While):
            raise ValueError("while loops are forbidden (bounded for loops only)")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__"):
                raise ValueError(f"dunder definition forbidden: {node.name}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_NAMES:
                raise ValueError(f"forbidden attribute: {node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "range":
                for arg in node.args:
                    if isinstance(arg, ast.Constant):
                        if abs(arg.value) > 500:
                            raise ValueError("range constant too large")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "policy" for n in tree.body):
        raise ValueError("module must define top-level policy(obs, history, params)")


def _parses(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def repair_syntax(code: str, max_rounds: int = 3) -> str | None:
    """Repair a small typo (usually one missing closing bracket) so the module parses again.

    Generic and condition-agnostic: only bracket characters are inserted, and the result must
    pass a full `ast.parse` of the whole module, so no semantic change can slip through silently.
    """
    if _parses(code):
        return code
    lines = code.split("\n")
    for _ in range(max_rounds):
        if _parses("\n".join(lines)):
            return "\n".join(lines)
        try:
            ast.parse("\n".join(lines))
        except SyntaxError as exc:
            bad = (exc.lineno or 1) - 1
        fixed = False
        for off in (0, -1, 1, -2, 2):
            i = bad + off
            if not (0 <= i < len(lines)):
                continue
            text = lines[i]
            positions = [len(text)] + [j for j, ch in enumerate(text) if ch in ":)]},"]
            for pos in sorted(set(positions), reverse=True):
                for add in (")", "]", "}", "))", "]]", "):"):
                    trial = list(lines)
                    trial[i] = text[:pos] + add + text[pos:]
                    if _parses("\n".join(trial)):
                        lines = trial
                        fixed = True
                        break
                if fixed:
                    break
            if fixed:
                break
        if not fixed:
            return None
    joined = "\n".join(lines)
    return joined if _parses(joined) else None


def load_policy(code: str, expected_params: dict | None = None):
    tree = ast.parse(code)
    validate_ast(tree, source=code)
    namespace = {"__builtins__": dict(SAFETY_BUILTINS), "math": math}
    exec(compile(tree, "<policy>", "exec"), namespace)
    fn = namespace.get("policy")
    if not callable(fn):
        raise ValueError("policy is not callable")
    defaults = namespace.get("DEFAULT_PARAMS")
    if defaults is not None and not isinstance(defaults, dict):
        raise ValueError("DEFAULT_PARAMS must be a dict")
    return fn, (dict(defaults) if defaults else None)


def _in_bounds(p) -> bool:
    return all(23.0 <= c <= 489.0 for c in p)


def _pose(env):
    return float(env.block.position.x), float(env.block.position.y), float(env.block.angle)


def _block_polygon(env):
    return orient(unary_union(pymunk_to_shapely(env.block, env.block.shapes).geoms), sign=1.0)


def _local_polygon(shape):
    return Polygon([tuple(v) for v in shape.get_vertices()])


def _block_edges(env):
    local = unary_union([_local_polygon(s) for s in env.block.shapes])
    return [tuple(env.block.local_to_world(v)) for v in orient(local, sign=1.0).exterior.coords][:-1]


def _local_vertices(env):
    local = unary_union([_local_polygon(s) for s in env.block.shapes])
    return tuple(tuple(round(c, 4) for c in v) for v in orient(local, sign=1.0).exterior.coords[:-1])


def _visible(a, b, obstacle) -> bool:
    return a == b or LineString((a, b)).relate_pattern(obstacle, "F********")


def _reachable_corners(start, corners, obstacle):
    paths = {start: (0.0, ())}
    remaining = set(corners)
    active = start
    while True:
        d0, route0 = paths[active]
        for corner in sorted(remaining):
            d = d0 + dist(active, corner)
            if (corner not in paths or d < paths[corner][0]) and _visible(active, corner, obstacle):
                paths[corner] = (d, (*route0, corner))
        active = min((c for c in sorted(remaining) if c in paths),
                     key=lambda c: paths[c][0], default=None)
        if active is None:
            return paths
        remaining.remove(active)


def _route_to(target, paths, obstacle):
    if obstacle.covers(ShapePoint(target)):
        return ()
    feasible = ((d + dist(p, target), (*r, target))
                for p, (d, r) in paths.items() if _visible(p, target, obstacle))
    return min(feasible, key=lambda it: it[0], default=(0.0, ()))[1]


def _block_is_stable(env) -> bool:
    return env.block.velocity.length <= 1.0 and abs(env.block.angular_velocity) <= 0.05


def _drive(env, target, ticks) -> tuple[int, int]:
    action = np.asarray(target, dtype=np.float32)
    contacts = 0
    for _ in range(ticks):
        contacts += int(env.step(action)[-1]["n_contacts"])
    return ticks, contacts


def make_obs(env, local_vertices, local_com):
    pose = _pose(env)
    poly = _block_polygon(env)
    c = poly.centroid
    pts = _world_ring(local_vertices, pose)
    # Inward edges (A->B CCW outline)
    edges = []
    for i in range(len(pts)):
        a = pts[i]
        b = pts[(i + 1) % len(pts)]
        edges.append(((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))
    return {
        "pose": pose,
        "com": (float(c.x), float(c.y)),
        "local_com": local_com,
        "goal": tuple(float(v) for v in env.goal_pose),
        "coverage": float(np.clip(env._get_coverage(), 0.0, 1.0)),
        "pusher": (float(env.agent.position.x), float(env.agent.position.y)),
        "edges": edges,
        "radius": float(next(iter(env.agent.shapes)).radius),
        "workspace": (23.0, 23.0, 489.0, 489.0),
    }


def _world_ring(local_vertices, pose):
    import math as m
    x, y, th = pose
    c, s = m.cos(th), m.sin(th)
    return [(x + c * vx - s * vy, y + s * vx + c * vy) for vx, vy in local_vertices]


def _validate_action(raw):
    if not isinstance(raw, dict):
        return None, "not_dict"
    try:
        side = int(raw["side"])
        frac = float(raw["fraction"])
        ang = float(raw["angle_deg"])
        trav = float(raw["travel"])
        ticks = float(raw.get("push_ticks", 8))
    except (KeyError, TypeError, ValueError):
        return None, "bad_fields"
    if not (0 <= side <= 7 and 0.0 <= frac <= 1.0 and -60.0 <= ang <= 60.0 and 0.5 <= trav <= 60.0):
        return None, "out_of_range"
    if not (3.0 <= ticks <= 30.0):
        return None, "bad_ticks"
    for v in (frac, ang, trav, ticks):
        if math.isnan(v) or math.isinf(v):
            return None, "nan"
    return (side, frac, ang, trav, int(round(ticks))), None


def run_episode_with_policy(policy_fn, env, initial_pose, initial_pusher, goal_pose,
                            seed, max_pushes=DEFAULT_MAX_PUSHES,
                            params=None, keep_trace=True):
    t_start = time.perf_counter()
    env.reset(seed=int(seed))
    # Explicit poses guarantee identical initial states across environments.
    env.block.angle = float(initial_pose[2])
    env.block.position = (float(initial_pose[0]), float(initial_pose[1]))
    env.agent.position = (float(initial_pusher[0]), float(initial_pusher[1]))
    for body in (env.block, env.agent):
        body.velocity = (0, 0)
        body.angular_velocity = 0
        env.space.reindex_shapes_for_body(body)
    env.goal_pose = np.asarray(goal_pose, dtype=np.float64)

    local_vertices = _local_vertices(env)
    local_poly = unary_union([_local_polygon(s) for s in env.block.shapes])
    local_poly_c = orient(unary_union(local_poly.geoms) if local_poly.geom_type == "MultiPolygon" else local_poly, sign=1.0).centroid
    local_com = (float(local_poly_c.x), float(local_poly_c.y))
    radius = float(next(iter(env.agent.shapes)).radius)

    history = []
    trace = []
    status_counts = {"ok": 0, "unreachable": 0, "out_of_bounds": 0,
                     "approach_contact": 0, "no_contact": 0, "policy_error": 0}
    physics_steps = 0
    cov_max = float(env._get_coverage())
    params = dict(params or {})
    n_pushes = 0
    error_msg = None

    for step_idx in range(max_pushes):
        obs = make_obs(env, local_vertices, local_com)
        cov_before = obs["coverage"]
        pose_before = obs["pose"]
        if cov_before >= EARLY_STOP_COV:
            break
        try:
            raw = policy_fn(obs, list(history), dict(params))
        except Exception as exc:
            error_msg = f"policy_exception: {type(exc).__name__}: {str(exc)[:160]}"
            status_counts["policy_error"] += 1
            n_pushes += 1
            break

        action, err = _validate_action(raw)
        if action is None:
            error_msg = f"invalid_action: {err}"
            status_counts["policy_error"] += 1
            n_pushes += 1
            history.append({"push": None, "status": "invalid_action", "approached": False,
                            "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            continue

        side, frac, ang_deg, travel, push_ticks = action
        pts = _block_edges(env)
        a, b = pts[side], pts[(side + 1) % len(pts)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        cx, cy = a[0] + frac * dx, a[1] + frac * dy
        ar = math.radians(ang_deg)
        ux, uy = nx * cos(ar) - ny * sin(ar), nx * sin(ar) + ny * cos(ar)
        clearance = radius + 11.0
        approach = (cx - ux * clearance, cy - uy * clearance)
        end = (cx + ux * (travel - radius), cy + uy * (travel - radius))

        block_poly = _block_polygon(env)
        obstacle = block_poly.buffer(radius + 1.0)
        if not _in_bounds(approach) or not _in_bounds(end) or obstacle.contains(ShapePoint(approach)):
            status_counts["out_of_bounds"] += 1
            n_pushes += 1
            history.append({"push": {"side": side, "fraction": round(frac, 3), "angle_deg": round(ang_deg, 1),
                                     "travel": round(travel, 1)},
                            "status": "out_of_bounds", "approached": False, "failure": "out_of_bounds",
                            "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            continue

        outline = block_poly.buffer(radius + 5.0, join_style="mitre")
        corners = [v for v in list(outline.exterior.coords)[:-1] if _in_bounds(v)]
        pusher_now = (float(env.agent.position.x), float(env.agent.position.y))
        paths = _reachable_corners(pusher_now, corners, obstacle)
        route = _route_to(approach, paths, obstacle)
        if not route:
            status_counts["unreachable"] += 1
            n_pushes += 1
            history.append({"push": {"side": side, "fraction": round(frac, 3), "angle_deg": round(ang_deg, 1),
                                     "travel": round(travel, 1)},
                            "status": "unreachable", "approached": False, "failure": "unreachable",
                            "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            continue

        n_pushes += 1
        steps_used = 0
        approach_contacts = 0
        for wp in route:
            st, cts = _drive(env, wp, 7)
            steps_used += st
            approach_contacts += cts
            if cts:
                break

        contacts = 0
        if approach_contacts == 0:
            st, contacts = _drive(env, end, push_ticks)
            steps_used += st
            st, c2 = _drive(env, approach, 9)
            steps_used += st
            contacts += c2
        # Let block settle and pusher stay clear at the approach standoff point.
        action_pt = np.asarray(approach, dtype=np.float32)
        for _ in range(14):
            env.step(action_pt)
            steps_used += 1
            if _block_is_stable(env):
                break

        physics_steps += steps_used
        pose_after = _pose(env)
        cov_after = float(np.clip(env._get_coverage(), 0.0, 1.0))
        cov_max = max(cov_max, cov_after)
        dtheta_deg = math.degrees(remainder(pose_after[2] - pose_before[2], tau))

        if approach_contacts:
            status_counts["approach_contact"] += 1
            tag = "approach_contact"
        elif contacts == 0:
            status_counts["no_contact"] += 1
            tag = "no_contact"
        else:
            status_counts["ok"] += 1
            tag = "ok"

        entry = {
            "push": {"side": side, "fraction": round(frac, 3), "angle_deg": round(ang_deg, 1),
                     "travel": round(travel, 2), "push_ticks": push_ticks},
            "approached": approach_contacts == 0 and contacts > 0,
            "status": tag,
            "contacts": contacts,
            "pose_before": tuple(round(v, 3) for v in pose_before),
            "pose_after": tuple(round(v, 3) for v in pose_after),
            "d_x": round(pose_after[0] - pose_before[0], 2),
            "d_y": round(pose_after[1] - pose_before[1], 2),
            "d_angle_deg": round(dtheta_deg, 2),
            "coverage_before": round(cov_before, 4),
            "coverage_after": round(cov_after, 4),
            "d_coverage": round(cov_after - cov_before, 4),
            "contact_point": (round(cx, 2), round(cy, 2)),
            "push_end": (round(end[0], 2), round(end[1], 2)),
        }
        history.append(entry)
        if keep_trace and len(trace) < 20:
            trace.append(entry)
        if cov_after >= EARLY_STOP_COV and _block_is_stable(env):
            break

    final_obs = make_obs(env, local_vertices, local_com)
    cov_final = final_obs["coverage"]
    goal = final_obs["goal"]
    pos_err = dist(final_obs["pose"][:2], goal[:2])
    ang_err_deg = abs(math.degrees(remainder(final_obs["pose"][2] - goal[2], tau)))
    return {
        "seed": int(seed),
        "coverage": round(cov_final, 5),
        "cov_max": round(cov_max, 5),
        "success_95": bool(cov_final >= GOAL_THRESHOLD_LIT),
        "success_99": bool(cov_final >= GOAL_THRESHOLD_STRICT),
        "pushes": n_pushes,
        "steps": physics_steps,
        "pos_err": round(pos_err, 2),
        "angle_err_deg": round(ang_err_deg, 2),
        "status_counts": status_counts,
        "error_msg": error_msg,
        "wall_s": round(time.perf_counter() - t_start, 4),
        "final_pose": [round(v, 2) for v in final_obs["pose"]],
        "pusher": [round(v, 1) for v in final_obs["pusher"]],
        "trace": trace,
        "initial_pose": list(initial_pose),
        "initial_pusher": list(initial_pusher),
        "goal": list(goal),
        "local_vertices": list(local_vertices),
    }


_WORKER_ENV = None


def _get_env():
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _WORKER_ENV = PushTEnv(obs_type="state")
        _WORKER_ENV.reset(seed=0)
    return _WORKER_ENV


def _eval_one(task):
    code, initial_pose, initial_pusher, goal_pose, seed, max_pushes, params, keep_trace, use_defaults = task
    try:
        fn, defaults = load_policy(code)
        p = defaults if (use_defaults and defaults is not None) else (params or {})
        env = _get_env()
        return run_episode_with_policy(fn, env, initial_pose, initial_pusher, goal_pose,
                                       seed, max_pushes=max_pushes, params=p, keep_trace=keep_trace)
    except Exception as exc:
        try:
            env = _get_env()
            lverts = list(_local_vertices(env))
            lcom = (0.0, 0.0)
        except Exception:
            lverts, lcom = [], (0.0, 0.0)
        return {"seed": int(seed), "coverage": 0.0, "cov_max": 0.0, "success_95": False,
                "success_99": False, "pushes": 0, "steps": 0, "pos_err": 999.0, "angle_err_deg": 180.0,
                "status_counts": {"policy_error": 1}, "error_msg": f"sandbox_load_error: {type(exc).__name__}: {exc}",
                "wall_s": 0.0, "trace": [], "initial_pose": list(initial_pose), "goal": list(goal_pose),
                "initial_pusher": list(initial_pusher), "local_vertices": lverts,
                "final_pose": list(initial_pose), "pusher": list(initial_pusher)}


def summarize(results, fitness_mode="strict"):
    n = len(results)
    covs = [r["coverage"] for r in results]
    s95 = sum(1 for r in results if r["success_95"]) / n
    s99 = sum(1 for r in results if r["success_99"]) / n
    mean_cov = sum(covs) / n
    mean_push = sum(r["pushes"] for r in results) / n
    succ_push = [r["pushes"] for r in results if r["success_99"]]
    mean_push_succ = sum(succ_push) / len(succ_push) if succ_push else None
    total_status = {}
    for r in results:
        for k, v in r.get("status_counts", {}).items():
            total_status[k] = total_status.get(k, 0) + v
    errors = [r["error_msg"] for r in results if r.get("error_msg")]
    fitness = 0.45 * mean_cov + 0.30 * s99 + 0.25 * s95 - 0.002 * mean_push
    return {
        "n": n,
        "fitness": round(fitness, 5),
        "mean_cov": round(mean_cov, 5),
        "success_95": round(s95, 5),
        "success_99": round(s99, 5),
        "mean_pushes": round(mean_push, 3),
        "mean_pushes_succ99": round(mean_push_succ, 3) if mean_push_succ is not None else None,
        "mean_pos_err": round(sum(r["pos_err"] for r in results) / n, 2),
        "mean_angle_err_deg": round(sum(r["angle_err_deg"] for r in results) / n, 2),
        "status_totals": total_status,
        "error_sample": errors[0] if errors else None,
        "policy_error_rate": round(len(errors) / n, 4),
    }


def generate_split_seeds(seed_count=48):
    """Precompute native gym-pusht initial states for disjoint seed ranges."""
    env = PushTEnv(obs_type="state")
    env.reset(seed=0)
    goal_default = tuple(float(v) for v in env.goal_pose)

    def native_states(seeds):
        out = []
        for s in seeds:
            env.reset(seed=int(s))
            out.append({
                "seed": int(s),
                "initial_pose": (float(env.block.position.x), float(env.block.position.y), float(env.block.angle)),
                "initial_pusher": (float(env.agent.position.x), float(env.agent.position.y)),
                "goal": goal_default,
            })
        return out

    # Random-goal shifted test set for goal generalization.
    rng = random.Random(98765)
    shift = []
    for s in range(40000, 40100):
        env.reset(seed=s)
        gx = goal_default[0] + rng.uniform(-45.0, 45.0)
        gy = goal_default[1] + rng.uniform(-45.0, 45.0)
        gth = goal_default[2] + rng.uniform(-0.8, 0.8)
        shift.append({
            "seed": s,
            "initial_pose": (float(env.block.position.x), float(env.block.position.y), float(env.block.angle)),
            "initial_pusher": (float(env.agent.position.x), float(env.agent.position.y)),
            "goal": (gx, gy, gth),
        })
    env.close()
    return {
        "train": native_states(range(10000, 10000 + 32)),
        "val": native_states(range(20000, 20000 + 32)),
        "test": native_states(range(30000, 30000 + seed_count)),
        "shift_goal": shift,
    }
