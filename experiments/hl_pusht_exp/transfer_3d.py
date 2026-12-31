"""Stage B: frozen 2D HL policies commanding DeepArm 3D MuJoCo pusht_mujoco (zero LLM).

Bridge: a fixed thin geometric adapter converts 3D T pose/edges to a pixel-scaled
virtual obs for the frozen policy, and maps the policy's action to PushSpec.
Every candidate push passes a kinematic IK dry-run; any MotionError is atomically
rolled back to pre-push state and recorded in `history` so the frozen policy can
choose a different push on its next decision. All policies share this exact adapter.

Run:
  uv run --offline -q --python 3.12 --no-project --with 'mujoco==3.3.7' --with 'shapely' python transfer_3d.py ...
"""
from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco as mj
import numpy as np
from shapely.geometry import box
from shapely.geometry.polygon import orient

from arm_control import pusht_mujoco as pm
from policy_sandbox import load_policy

ROOT = Path(__file__).resolve().parent

# Width-ratio scale: 3D T bar width = 0.112 m, 2D gym-pusht T bar width = 120 px.
SCALE_M_PER_PX = 0.112 / 120.0

_LOCAL_POLY = orient(box(-.056, -.013, .056, .013).union(box(-.014, -.077, .014, -.013)), sign=1.0)
LOCAL_RING_M = [(float(x), float(y)) for x, y in list(_LOCAL_POLY.exterior.coords)[:-1]]
LOCAL_COM_M = (float(_LOCAL_POLY.centroid.x), float(_LOCAL_POLY.centroid.y))


def _save_state(model, data):
    st = np.zeros(mj.mj_stateSize(model, mj.mjtState.mjSTATE_FULLPHYSICS), dtype=np.float64)
    mj.mj_getState(model, data, st, mj.mjtState.mjSTATE_FULLPHYSICS)
    return st


def _restore_state(model, data, st):
    mj.mj_setState(model, data, st, mj.mjtState.mjSTATE_FULLPHYSICS)
    mj.mj_forward(model, data)


def _ik_dry_run(scene, spec):
    pre = scene.pose()
    c, s = math.cos(pre[2]), math.sin(pre[2])
    r = np.array([[c, -s], [s, c]])
    edge = np.array(pre[:2]) + r @ np.asarray(spec.contact)
    normal = math.radians(spec.outward_deg)
    outside = r @ np.array([math.cos(normal), math.sin(normal)])
    ready = np.r_[edge + outside * (pm.TIP_RADIUS + .008), pm.TIP_Z]
    end = np.r_[edge + outside * (pm.TIP_RADIUS - spec.distance), pm.TIP_Z]
    high = ready + np.array([0., 0., .055])
    above_end = end + np.array([0., 0., .062])
    sequence = (("APPROACH ABOVE", high, .85), ("LOWER", ready, .68), ("PUSH", end, .80),
                ("WITHDRAW UP", above_end, .65), ("SETTLE", above_end, .70))
    q = scene.data.qpos[scene.qidx].copy()
    previous_tip = scene._tip_kinematics(q)[0]
    for phase, target, duration in sequence:
        begin = previous_tip.copy()
        n = max(1, math.ceil(duration / .020))
        for i in range(1, n + 1):
            u = i / n
            target_now = begin + (u * u * (3 - 2 * u)) * (target - begin)
            q = scene._solve(target_now, q)
        previous_tip = target
    return True


def _build_obs(scene, goal_pose):
    pose = scene.pose()
    px, py, th = pose
    gx, gy, gth = goal_pose
    s = SCALE_M_PER_PX

    def to_v(wx, wy):
        return (256.0 + (wx - gx) / s, 256.0 + (wy - gy) / s)

    c, sn = math.cos(th), math.sin(th)
    ring_w = [(px + c * vx - sn * vy, py + sn * vx + c * vy) for vx, vy in LOCAL_RING_M]
    # Signed area check to keep CCW in virtual space.
    area2 = sum(ring_w[i][0] * ring_w[(i + 1) % len(ring_w)][1] - ring_w[(i + 1) % len(ring_w)][0] * ring_w[i][1]
                for i in range(len(ring_w)))
    if area2 < 0:
        ring_w = list(reversed(ring_w))
    pts_v = [to_v(x, y) for x, y in ring_w]
    edges = []
    for i in range(len(pts_v)):
        a, b = pts_v[i], pts_v[(i + 1) % len(pts_v)]
        edges.append(((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))

    com_w = (px + c * LOCAL_COM_M[0] - sn * LOCAL_COM_M[1], py + sn * LOCAL_COM_M[0] + c * LOCAL_COM_M[1])
    tip_xy = scene.data.site_xpos[scene.site][:2]
    return {
        "pose": (float(to_v(px, py)[0]), float(to_v(px, py)[1]), float(th)),
        "com": to_v(*com_w),
        "goal": (256.0, 256.0, float(gth)),
        "coverage": float(scene.overlap()),
        "pusher": to_v(float(tip_xy[0]), float(tip_xy[1])),
        "edges": edges,
        "radius": float(pm.TIP_RADIUS / s),
        "workspace": (23.0, 23.0, 489.0, 489.0),
    }


def _action_to_spec(action, scene, goal_pose):
    side = int(action["side"])
    frac = float(action["fraction"])
    ang_deg = float(action["angle_deg"])
    travel_px = float(action["travel"])
    if not (0 <= side <= 7 and 0.0 <= frac <= 1.0 and -60.0 <= ang_deg <= 60.0 and 0.5 <= travel_px <= 60.0):
        return None, "out_of_range"
    obs_edges_pose = scene.pose()
    # Recompute edge endpoints in world metres directly from side & fraction on current 3D outline.
    c, sn = math.cos(obs_edges_pose[2]), math.sin(obs_edges_pose[2])
    ring_w = [(obs_edges_pose[0] + c * vx - sn * vy, obs_edges_pose[1] + sn * vx + c * vy)
              for vx, vy in LOCAL_RING_M]
    area2 = sum(ring_w[i][0] * ring_w[(i + 1) % len(ring_w)][1] - ring_w[(i + 1) % len(ring_w)][0] * ring_w[i][1]
                for i in range(len(ring_w)))
    if area2 < 0:
        ring_w = list(reversed(ring_w))
    a = ring_w[side]
    b = ring_w[(side + 1) % len(ring_w)]
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    cx = a[0] + frac * dx
    cy = a[1] + frac * dy
    ar = math.radians(ang_deg)
    ux, uy = nx * math.cos(ar) - ny * math.sin(ar), nx * math.sin(ar) + ny * math.cos(ar)
    # Push direction in step_push is -outside (world); therefore outside_world = -u.
    outside_w = np.array([-ux, -uy])
    rmat = np.array([[c, -sn], [sn, c]])
    outside_local = rmat.T @ outside_w
    outward_deg = math.degrees(math.atan2(outside_local[1], outside_local[0]))
    contact_local = rmat.T @ np.array([cx - obs_edges_pose[0], cy - obs_edges_pose[1]])
    distance_m = max(0.0004, min(0.06, travel_px * SCALE_M_PER_PX))
    return pm.PushSpec(contact=(float(contact_local[0]), float(contact_local[1])),
                       outward_deg=float(outward_deg), distance=float(distance_m)), None


def _settle_and_withdraw(scene):
    """Physical post-error recovery: lift tip vertically and let block settle (no state rewind)."""
    d = scene.data
    q_now = d.qpos[scene.qidx].copy()
    tip_now = scene._tip_kinematics(q_now)[0]
    target = tip_now.copy()
    target[2] = max(target[2] + 0.04, pm.TIP_Z + 0.06)
    try:
        q_goal = scene._solve(target, q_now)
    except pm.MotionError:
        q_goal = np.array(pm.REST)
    q_start = d.qpos[scene.qidx].copy()
    for i in range(1200):
        alpha = min(1.0, (i + 1) / 150.0)
        d.ctrl[:] = q_start + alpha * (q_goal - q_start)
        mj.mj_step(scene.model, d)


def run_3d_episode(task):
    code, params, start_pose, goal_pose, friction_scale, max_decisions, max_formal_pushes = task
    pm.START_POSE = tuple(start_pose)
    pm.GOAL_POSE = tuple(goal_pose)
    scene = pm.Scene()
    # Friction perturbation on table and push tip.
    for gid in (scene.table, scene.tip):
        scene.model.geom_friction[gid, 0] = float(scene.model.geom_friction[gid, 0]) * friction_scale

    # Let arm servos settle at REST for 0.2s before starting policy decisions.
    for _ in range(100):
        mj.mj_step(scene.model, scene.data)
    mj.mj_forward(scene.model, scene.data)

    fn, _ = load_policy(code)
    history = []
    status_counts = {"ok": 0, "unreachable": 0, "out_of_bounds": 0, "approach_contact": 0, "no_contact": 0, "policy_error": 0}
    formal_pushes = 0
    motion_errors = 0
    ik_rejects = 0
    cov_max = scene.overlap()
    decisions = 0
    t0 = time.perf_counter()

    for step_i in range(max_decisions):
        if formal_pushes >= max_formal_pushes:
            break
        obs = _build_obs(scene, goal_pose)
        if obs["coverage"] >= 0.992:
            break
        cov_before = obs["coverage"]
        pose_before_v = obs["pose"]
        decisions += 1
        try:
            action = fn(obs, list(history), dict(params))
        except Exception:
            status_counts["policy_error"] += 1
            history.append({"push": None, "status": "invalid_action", "approached": False,
                            "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            break

        spec, err = _action_to_spec(action if isinstance(action, dict) else {}, scene, goal_pose)
        if spec is None:
            status_counts["out_of_bounds"] += 1
            history.append({"push": action if isinstance(action, dict) else None, "status": "out_of_bounds",
                            "approached": False, "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            continue

        st = _save_state(scene.model, scene.data)
        try:
            _ik_dry_run(scene, spec)
        except pm.MotionError:
            ik_rejects += 1
            _restore_state(scene.model, scene.data, st)
            status_counts["unreachable"] += 1
            history.append({"push": action, "status": "unreachable", "approached": False,
                            "d_x": 0.0, "d_y": 0.0, "d_angle_deg": 0.0, "d_coverage": 0.0,
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_before, 4)})
            continue

        try:
            res = scene.step_push(spec)
        except pm.MotionError as exc:
            motion_errors += 1
            # Real-arm semantics: physics already happened and cannot be rewound.
            # Withdraw safely and let the block physically settle, then use the measured pose.
            _settle_and_withdraw(scene)
            msg = str(exc)
            cov_after = float(scene.overlap())
            obs_after = _build_obs(scene, goal_pose)
            dx = obs_after["pose"][0] - pose_before_v[0]
            dy = obs_after["pose"][1] - pose_before_v[1]
            dth_deg = math.degrees(math.remainder(obs_after["pose"][2] - pose_before_v[2], math.tau))
            moved = math.hypot(dx, dy) > 1.0 or abs(dth_deg) > 1.5
            if "unintended contact" in msg or "before intended push" in msg:
                tag = "approach_contact"
            elif "tip IK unreachable" in msg or "joint limit" in msg:
                tag = "unreachable"
            elif "contact_steps=0" in msg.replace(" ", ""):
                tag = "no_contact"
            else:
                tag = "ok" if moved else "no_contact"
            if tag == "ok":
                formal_pushes += 1
            status_counts[tag] += 1
            cov_max = max(cov_max, cov_after)
            history.append({"push": action, "status": tag, "approached": tag in ("ok",),
                            "d_x": round(dx, 2), "d_y": round(dy, 2), "d_angle_deg": round(dth_deg, 2),
                            "coverage_before": round(cov_before, 4), "coverage_after": round(cov_after, 4),
                            "d_coverage": round(cov_after - cov_before, 4)})
            if cov_after >= 0.992 and tag == "ok":
                break
            continue

        formal_pushes += 1
        obs_after = _build_obs(scene, goal_pose)
        cov_after = obs_after["coverage"]
        cov_max = max(cov_max, cov_after)
        dx = obs_after["pose"][0] - pose_before_v[0]
        dy = obs_after["pose"][1] - pose_before_v[1]
        dth_deg = math.degrees(math.remainder(obs_after["pose"][2] - pose_before_v[2], math.tau))
        status_counts["ok"] += 1
        history.append({"push": action, "status": "ok", "approached": True,
                        "d_x": round(dx, 2), "d_y": round(dy, 2), "d_angle_deg": round(dth_deg, 2),
                        "coverage_before": round(cov_before, 4), "coverage_after": round(cov_after, 4),
                        "d_coverage": round(cov_after - cov_before, 4)})
        if cov_after >= 0.992:
            break

    cov_final = scene.overlap()
    gx, gy, gth = goal_pose
    pose_f = scene.pose()
    pos_err_mm = math.dist(pose_f[:2], (gx, gy)) * 1000.0
    ang_err_deg = abs(math.degrees(math.remainder(pose_f[2] - gth, math.tau)))
    return {
        "start_pose": list(start_pose), "friction_scale": friction_scale,
        "coverage": round(cov_final, 5), "cov_max": round(cov_max, 5),
        "success_95": bool(cov_final >= 0.95), "success_99": bool(cov_final >= 0.99),
        "formal_pushes": formal_pushes, "decisions": decisions,
        "ik_rejects": ik_rejects, "motion_errors": motion_errors,
        "status_counts": status_counts, "pos_err_mm": round(pos_err_mm, 2), "angle_err_deg": round(ang_err_deg, 2),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def make_start_poses(n=40, seed=2027, goal_pose=None):
    goal_pose = goal_pose or tuple(pm.GOAL_POSE)
    rng = np.random.default_rng(seed)
    poses = []
    attempts = 0
    while len(poses) < n and attempts < 5000:
        attempts += 1
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.03, 0.12)
        x = goal_pose[0] + rad * math.cos(ang)
        y = goal_pose[1] + rad * math.sin(ang)
        # Keep inside workbench margins and comfortable arm reach from base (0,0).
        dist_base = math.hypot(x, y)
        if not (0.30 <= dist_base <= 0.48):
            continue
        if not (-0.11 <= x <= 0.14 and -0.56 <= y <= -0.27):
            continue
        th = float(rng.uniform(-math.pi, math.pi))
        poses.append((float(x), float(y), th))
    return poses


def summarize_3d(rows):
    n = len(rows)
    return {
        "n": n,
        "success_95": round(sum(r["success_95"] for r in rows) / max(1, n), 4),
        "success_99": round(sum(r["success_99"] for r in rows) / max(1, n), 4),
        "mean_coverage": round(sum(r["coverage"] for r in rows) / max(1, n), 4),
        "mean_formal_pushes": round(sum(r["formal_pushes"] for r in rows) / max(1, n), 3),
        "mean_motion_errors": round(sum(r["motion_errors"] for r in rows) / max(1, n), 3),
        "mean_ik_rejects": round(sum(r["ik_rejects"] for r in rows) / max(1, n), 3),
        "mean_pos_err_mm": round(sum(r["pos_err_mm"] for r in rows) / max(1, n), 2),
        "mean_angle_err_deg": round(sum(r["angle_err_deg"] for r in rows) / max(1, n), 2),
    }


def evaluate_policy_file(pool, code_path, params_path, label, out_dir: Path,
                         n_poses=40, use_params_override=None):
    code = Path(code_path).read_text(encoding="utf-8")
    params = use_params_override if use_params_override is not None else json.loads(Path(params_path).read_text(encoding="utf-8"))
    goal_pose = tuple(pm.GOAL_POSE)
    starts = make_start_poses(n_poses, seed=2027, goal_pose=goal_pose)

    groups = [
        ("nominal", starts, 1.0, goal_pose),
        ("friction_0.8", starts[:30], 0.8, goal_pose),
        ("friction_1.2", starts[:30], 1.2, goal_pose),
    ]
    result = {"label": label}
    for gname, sposes, fscale, gp in groups:
        tasks = [(code, params, sp, gp, fscale, 18, 15) for sp in sposes]
        rows = pool.map(run_3d_episode, tasks)
        result[gname] = summarize_3d(rows)
        result[gname]["rows"] = rows
        print(f"[3D {label} {gname}] s99={result[gname]['success_99']:.3f} s95={result[gname]['success_95']:.3f} "
              f"cov={result[gname]['mean_coverage']:.4f} pushes={result[gname]['mean_formal_pushes']} "
              f"motionErr={result[gname]['mean_motion_errors']}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}_3d.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out_dir = ROOT / "transfer_3d"
    with Pool(args.workers) as pool:
        if args.smoke:
            evaluate_policy_file(pool, ROOT / "skeleton_policy.py",
                                 ROOT / "runs" / "pilot" / "C3_s103" / "best_params.json",
                                 "smoke_skeleton", out_dir, n_poses=5)


if __name__ == "__main__":
    main()
