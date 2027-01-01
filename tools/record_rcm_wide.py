"""Plan and play wide fixed-tip sweeps on the five-axis DeepArm MuJoCo model."""

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from arm_control.kinematics import GRIPPER_TIP_FRAME
from arm_control.mujoco_arm import MujocoArm
from arm_control.safety import JointLimit, default_limits
from record_rcm_mujoco import BG, CARD, MARK, MEASURED, MUTED, TEXT, sphere

HZ = 100
START = np.array([0., -.00829786, 1.21913648, 1.26000843, -.03392199])
TILT_SEED = np.array([0., -.62518370, 1.77173698, .00588916, 1.06345644])
BASE_LO, BASE_HI = -2.90, 1.55
TILT_DEG = 48
AXES = np.eye(3)
HALF_RADIUS_M = .26


class PlannedArm(MujocoArm):
    """Offline path player: reference positions and velocities use the normal limiter/PD."""

    reference_velocity = np.zeros(5)

    def _position_references(self, targets, dt):
        return {mid: (p, float(self.reference_velocity[mid - 1]) if mid <= 5 else 0.)
                for mid, p in targets.items()}


def build_arm():
    limits = default_limits()
    limits.append(JointLimit(6, pos_min=0., pos_max=1.71, relative_window=False, multi_turn=False))
    return PlannedArm(limits, loop_hz=HZ, stepped=True)


class Geometry:
    def __init__(self, arm):
        self.model = arm.model
        self.data = mj.MjData(self.model)
        self.tip = self.model.body(GRIPPER_TIP_FRAME).id
        self.lo, self.hi = self.model.jnt_range[:5].copy().T
        self.lo += .04
        self.hi -= .04

    def pose(self, q):
        self.data.qpos[:5] = q
        mj.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.tip].copy(), self.data.xmat[self.tip].reshape(3, 3).copy()

    def clear(self, q):
        self.data.qpos[:5] = q
        mj.mj_forward(self.model, self.data)
        return all(c.dist >= -.00015 for c in self.data.contact)

    def jac4(self, q):
        self.pose(q)
        mj.mj_comPos(self.model, self.data)
        jp = np.zeros((3, self.model.nv))
        mj.mj_jacBody(self.model, self.data, jp, None, self.tip)
        return jp[:, 1:5]

    def fixed_path(self, seed, pivot, direction):
        """Continue the fixed-XYZ curve with base yaw frozen; stop at a guard."""
        path = [seed.copy()]
        tangent = direction * np.linalg.svd(self.jac4(seed))[2][-1]
        for _ in range(240):
            q = path[-1]
            step_dir = np.linalg.svd(self.jac4(q))[2][-1]
            tangent = step_dir if step_dir @ tangent > 0. else -step_dir
            guess = q[1:] + .025 * tangent
            if np.any(guess <= self.lo[1:]) or np.any(guess >= self.hi[1:]):
                break

            def residual(shape):
                p, _ = self.pose(np.r_[seed[0], shape])
                return np.r_[5. * (p - pivot), (shape - guess) @ tangent]

            out = least_squares(residual, guess, bounds=(self.lo[1:], self.hi[1:]), max_nfev=12, gtol=1e-9)
            candidate = np.r_[seed[0], out.x]
            if np.linalg.norm(out.fun) > 1e-5 or not self.clear(candidate):
                break
            path.append(candidate)
        return np.asarray(path)

    def fixed_axis(self, seed, pivot, axis, degrees):
        """Follow one world-axis rotation without jumping to another IK branch."""
        _, base = self.pose(seed)
        path = [seed.copy()]
        for angle in np.linspace(0., degrees, round(abs(degrees) / 2.) + 1)[1:]:
            desired = Rotation.from_rotvec(np.deg2rad(angle) * AXES[axis]).as_matrix() @ base

            def residual(q):
                p, r = self.pose(q)
                return np.r_[(p - pivot) / .3, Rotation.from_matrix(desired @ r.T).as_rotvec()]

            q = path[-1]
            sol = least_squares(residual, q, bounds=(np.maximum(self.lo, q - .25), np.minimum(self.hi, q + .25)),
                                max_nfev=24)
            if (np.linalg.norm(sol.fun[:3]) * .3 > .0005
                    or np.linalg.norm(sol.fun[3:]) > np.deg2rad(.75) or not self.clear(sol.x)):
                break
            path.append(sol.x)
        return np.asarray(path)


def stages(geometry):
    pivot, _ = geometry.pose(START)
    assert np.linalg.norm(pivot[:2]) < 1e-7
    plus, minus = (geometry.fixed_path(START, pivot, s) for s in (1, -1))
    profile = np.r_[minus[:0:-1], plus]
    ix = np.argmin(np.linalg.norm(profile - TILT_SEED, axis=1))
    assert ix > 30
    profile = profile[:ix + 1]
    first = profile[-1]
    x = geometry.fixed_axis(first, pivot, 0, TILT_DEG)
    assert len(x) == TILT_DEG // 2 + 1
    y = x.copy()
    y[:, 0] -= math.pi / 2  # A rotation of the entire arm about the same world Z axis.
    assert all(geometry.clear(q) for q in y)

    co1 = profile[::-1].copy()
    co1[:, 0] = np.linspace(first[0], BASE_LO, len(co1))
    co2 = profile.copy()
    co2[:, 0] = np.linspace(BASE_HI, y[0, 0], len(co2))
    z = np.vstack([co1[-1], co2[0]])
    return pivot, [
        ("WORLD X / OUT", 0, x), ("WORLD X / RETURN", 0, x[::-1]),
        ("FIVE-AXIS SWEEP", None, co1), ("WORLD Z / 255 DEG SWEEP", 2, z),
        ("FIVE-AXIS RETURN", None, co2), ("WORLD Y / OUT", 1, y), ("WORLD Y / RETURN", 1, y[::-1]),
    ]


def half_stages(geometry):
    high, _ = geometry.pose(START)
    pivot = np.array([0., -HALF_RADIUS_M, high[2] / 2.])
    # Seeds identify continuous branches found by sampled IK at this pivot.
    x0 = np.array([-.000099752, .077932013, .317447306, -.006988818, -.914582879])
    y0 = np.array([-.160395178, .252502886, -.013197393, -.6178944, -.429083909])
    z0 = np.array([-.439244927, .25513855, -.164788389, 1.481832968, .586569435])
    arc = np.array([
        y0,
        [-.180077143, -.009209231, .43859566, -.285970286, -1.11965607],
        [-.097766024, .149685068, .198006526, -.21462077, -.742127338],
        [-.029133685, .299375767, -.264602146, .197319648, .195350811],
        [-.287453617, .250889941, -.322445243, .746235803, .577348748],
        [-.478687748, .233303812, -.080313301, 1.740839007, .654416269],
        z0,
    ])

    def join(nodes):
        path = [nodes[0]]
        for a, b in zip(nodes[:-1], nodes[1:], strict=True):
            count = math.ceil(np.max(abs(a - b)) / .035)
            for ref in np.linspace(a, b, count + 1)[1:]:
                def residual(q):
                    p, _ = geometry.pose(q)
                    return np.r_[4. * (p - pivot), .012 * (q - ref)]

                fit = least_squares(residual, ref, bounds=(geometry.lo, geometry.hi), max_nfev=18, gtol=1e-9)
                if (np.linalg.norm(fit.fun[:3]) > .0004 or np.max(abs(fit.x - path[-1])) > .13
                        or not geometry.clear(fit.x)):
                    raise RuntimeError("The half-height branch could not be connected")
                path.append(fit.x)
            # Preserve continuity when concatenating with another planned stage.
            assert np.max(abs(path[-1] - b)) < 1e-4
            path[-1] = b
        return np.asarray(path)

    x = geometry.fixed_axis(x0, pivot, 0, -52)
    y = geometry.fixed_axis(y0, pivot, 1, 68)
    z = geometry.fixed_axis(z0, pivot, 2, -12)
    assert (len(x), len(y), len(z)) == (27, 35, 7)
    return pivot, [
        ("WORLD X / OUT", 0, x), ("WORLD X / RETURN", 0, x[::-1]),
        ("FIVE-AXIS TRANSFER", None, join([x0, y0])),
        ("WORLD Y / OUT", 1, y), ("WORLD Y / RETURN", 1, y[::-1]),
        ("FIVE-AXIS SWEEP", None, join(arc)),
        ("WORLD Z / OUT", 2, z), ("WORLD Z / RETURN", 2, z[::-1]),
    ]


def profile(q):
    arc = np.r_[0., np.cumsum(np.max(abs(np.diff(q, axis=0)), axis=1))]
    spline = CubicSpline(arc, q, axis=0)
    dense = np.linspace(0., arc[-1], 1001)
    peak = float(abs(spline(dense, 1)).max())
    n = max(1, math.ceil(HZ * 1.875 * arc[-1] * peak / .35))
    u = np.arange(1, n + 1) / n
    # Quintic time scaling keeps both velocity and acceleration zero at each end.
    s = (u**3 * (10 + u * (-15 + 6 * u))) * arc[-1]
    speed = (30 * u**2 * (1 - u)**2) * arc[-1] * HZ / n
    return spline(s), spline(s, 1) * speed[:, None]


def axis_metrics(rotations, axis):
    rel = rotations @ rotations[0].T
    j, k = (axis + 1) % 3, (axis + 2) % 3
    angle = np.unwrap(np.arctan2(rel[:, k, j] - rel[:, j, k], rel[:, j, j] + rel[:, k, k]))
    expected = Rotation.from_rotvec(angle[:, None] * AXES[axis]).as_matrix()
    off = Rotation.from_matrix(expected @ rel.transpose(0, 2, 1)).magnitude()
    return np.degrees(angle), np.degrees(off)


def scan_tilts(output):
    """Sample start postures for independent fixed-point X/Y 180-degree continuations."""
    geo = Geometry(build_arm())
    pivot, _ = geo.pose(START)
    plus, minus = (geo.fixed_path(START, pivot, s) for s in (1, -1))
    candidates = np.r_[minus[:0:-1], plus][2:-2:7]
    best = {}
    trials = 0
    for axis in (0, 1):
        best["XY"[axis]] = 0
        for shape in candidates:
            for yaw in (-2.88, -2.2, -math.pi / 2, -.78, 0., .78, 1.5):
                seed = shape.copy()
                seed[0] = yaw
                for direction in (-1, 1):
                    path = geo.fixed_axis(seed, pivot, axis, direction * 180)
                    trials += 1
                    best["XY"[axis]] = max(best["XY"[axis]], 2 * (len(path) - 1))
    evidence = {"pivot_m": pivot.tolist(), "trials": trials, "requested_deg": 180,
                "step_deg": 2, "position_tolerance_mm": .5, "orientation_tolerance_deg": .75,
                "longest_found_deg": best,
                "scope": "Sampled continuous branches at this pivot; not a global reachability proof"}
    (output / "axis-scan.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2), flush=True)


def scan_half_origin(output):
    """Probe the point directly below the original pivot and its horizontal clearance."""
    geo = Geometry(build_arm())
    high, _ = geo.pose(START)
    requested = high * np.array([1., 1., .5])
    rng = np.random.default_rng(1742)
    starts = np.r_[np.zeros((1, 5)), rng.uniform(geo.lo, geo.hi, (90, 5))]
    errors, radii = [], []
    for seed in starts:
        fit = least_squares(lambda q: geo.pose(q)[0] - requested, seed, bounds=(geo.lo, geo.hi),
                            gtol=1e-10, max_nfev=70)
        if geo.clear(fit.x):
            errors.append(float(np.linalg.norm(fit.fun)))
        fit = minimize(lambda q: np.dot(geo.pose(q)[0][:2], geo.pose(q)[0][:2]), seed,
                       bounds=list(zip(geo.lo, geo.hi)), method="SLSQP",
                       constraints={"type": "eq", "fun": lambda q: geo.pose(q)[0][2] - requested[2]},
                       options={"ftol": 1e-11, "maxiter": 65})
        p, _ = geo.pose(fit.x)
        if abs(p[2] - requested[2]) < 1e-6 and geo.clear(fit.x):
            radii.append(float(np.linalg.norm(p[:2] - requested[:2])))
    evidence = {
        "requested_pivot_m": requested.tolist(), "seed_count": len(starts),
        "closest_error_mm": min(errors) * 1000., "nearest_same_height_radius_found_mm": min(radii) * 1000.,
        "demonstrated_radius_mm": HALF_RADIUS_M * 1000.,
        "scope": "Sampled search with the same original joint bounds, 0.04 rad guard, and collision geometry",
    }
    (output / "half-height-search.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2), flush=True)


def replay(output, half_height=False):
    arm = build_arm()
    geo = Geometry(arm)
    pivot, phases = half_stages(geo) if half_height else stages(geo)
    prepared = []
    for label, axis, path in phases:
        q, vel = profile(path)
        if np.any(q < geo.lo) or np.any(q > geo.hi):
            raise RuntimeError(f"Preflight exceeded guarded joint travel: {label}")
        for v in q[::4]:
            p, _ = geo.pose(v)
            if np.linalg.norm(p - pivot) > .0006 or not geo.clear(v):
                raise RuntimeError(f"Preflight failed: {label}, {v}, offset {p - pivot}")
        prepared.append((label, axis, path[0], q, vel))

    for mid, v in enumerate(phases[0][2][0], 1):
        arm.preset(mid, v)
    arm.enable(kp=45., kd=3.5, settle=0., verbose=False)
    frames, reports = [], []
    try:
        for label, axis, start, q, v in prepared:
            assert max(abs(np.asarray(list(arm.get_target().values())[:5]) - start)) < 1e-5
            collected = []

            def sample(t, positions):
                p = arm.data.xpos[geo.tip].copy()
                r = arm.data.xmat[geo.tip].reshape(3, 3).copy()
                contact = min((c.dist for c in arm.data.contact), default=0.)
                collected.append((t, positions, p, r, contact, arm.data.qvel[:5].copy()))

            arm.frame_callback = sample
            sample(arm.data.time, arm.data.qpos.copy())
            for target, velocity in zip(q, v, strict=True):
                arm.reference_velocity = velocity
                for mid, value in enumerate(target, 1):
                    arm.set_target(mid, value)
                arm.advance(1)
            arm.reference_velocity = np.zeros(5)
            arm.advance(42)
            drift = 1000. * np.linalg.norm(np.array([f[2] for f in collected]) - pivot, axis=1)
            rotations = np.asarray([f[3] for f in collected])
            off = None
            if axis is not None:
                angle, off = axis_metrics(rotations, axis)
            else:
                turn = Rotation.from_matrix(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)).magnitude()
                angle = np.r_[0., np.cumsum(np.degrees(turn))]
            spans = np.degrees(np.ptp([f[1][:5] for f in collected], axis=0))
            simultaneously = sum(bool(np.all(abs(f[5]) > .02)) for f in collected) / HZ
            reports.append({"phase": label, "axis": None if axis is None else "XYZ"[axis],
                            "max_rotation_deg": float(abs(angle).max()), "end_rotation_deg": float(angle[-1]),
                            "peak_off_axis_deg": None if off is None else float(off.max()),
                            "max_tip_drift_mm": float(drift.max()), "joint_span_deg": spans.tolist(),
                            "all_five_moving_s": simultaneously})
            frames.extend((t, pos, p, d, float(a), label, contact)
                          for (t, pos, p, _, contact, _), d, a in zip(collected[1:], drift[1:], angle[1:], strict=True))
    finally:
        arm.frame_callback = None
        arm.disable()

    joint_spans = np.degrees(np.ptp([f[1][:5] for f in frames], axis=0))
    metrics = {"scope": "Offline planned path executed by MuJoCo physics, no payload",
               "pivot_m": pivot.tolist(), "control_samples": len(frames), "simulation_s": float(frames[-1][0]),
               "peak_tip_drift_mm": float(max(f[3] for f in frames)), "end_tip_drift_mm": float(frames[-1][3]),
               "minimum_contact_distance_m": float(min(f[6] for f in frames)),
               "joint_travel_span_deg": joint_spans.tolist(), "phases": reports}
    print(json.dumps(metrics, indent=2), flush=True)
    if half_height:
        for i, angle in ((0, 50.), (3, 65.), (6, 10.)):
            assert reports[i]["max_rotation_deg"] > angle and reports[i]["peak_off_axis_deg"] < 1., reports[i]
        compound = reports[5]
        assert min(compound["joint_span_deg"]) > 15. and compound["all_five_moving_s"] > 3., compound
        assert compound["end_rotation_deg"] > 180. and metrics["peak_tip_drift_mm"] < 1.5, metrics
    else:
        assert reports[3]["end_rotation_deg"] > 180. and reports[3]["peak_off_axis_deg"] < 1., metrics
        for i in (0, 5):
            assert reports[i]["max_rotation_deg"] > 46. and reports[i]["peak_off_axis_deg"] < 1., reports[i]
        for i in (2, 4):
            assert min(reports[i]["joint_span_deg"]) > 15., reports[i]
            assert reports[i]["all_five_moving_s"] >= .20, reports[i]
    assert metrics["minimum_contact_distance_m"] > -.00015 and metrics["peak_tip_drift_mm"] < 3., metrics
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (output / "trace.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sim_s", "phase", "tip_x_m", "tip_y_m", "tip_z_m", "drift_mm", "rotation_deg",
                         "id1_deg", "id2_deg", "id3_deg", "id4_deg", "id5_deg"])
        writer.writerows((t, label, *p, drift, angle, *np.degrees(q[:5]))
                         for t, q, p, drift, angle, label, _ in frames)
    return arm, pivot, frames, metrics


def render(arm, pivot, frames, stats, output, half_height=False, *, concept=False):
    m, d = arm.model, mj.MjData(arm.model)
    camera, options = arm.camera_view()
    camera.lookat[:] = [0, 0, .435]
    camera.distance = 1.66
    if half_height:
        camera.lookat[:] = [0., -.11, .295]
        camera.distance = 1.26
    camera.azimuth, camera.elevation = 118., -18.
    zoom, _ = arm.camera_view()
    zoom.lookat[:] = pivot
    zoom.distance = .55
    zoom.azimuth, zoom.elevation = 140., -15.
    if concept:
        camera.lookat[:] = [0.07, pivot[1], .28]
        camera.distance = .75
        zoom.distance = .39
    joint_data = np.degrees([f[1][:5] for f in frames])
    lo, hi = joint_data.min(axis=0), joint_data.max(axis=0)

    def picture(renderer, cam, radius):
        renderer.update_scene(d, cam, options)
        sphere(renderer.scene, pivot, radius, MARK)
        return renderer.render()

    def text(img, s, x, y, size=.55, color=TEXT, thick=1):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)

    with mj.Renderer(m, height=520, width=700) as scene, mj.Renderer(m, height=285, width=470) as inset, \
         subprocess.Popen([
             "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "1280x720", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-threads", "2",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(output / ("RCM-180-Gimbal-Concept.mp4" if concept else
                           "DeepArm-RCM-Half-Height-MuJoCo.mp4" if half_height else "DeepArm-RCM-Wide-MuJoCo.mp4")),
         ], stdin=subprocess.PIPE) as proc:
        for i in range(0, len(frames), 12):  # 100 Hz observed -> 25 fps playback at 3x.
            t, q, _p, drift, angle, label, _contact = frames[i]
            d.qpos[:] = q
            mj.mj_forward(m, d)
            canvas = np.full((720, 1280, 3), BG, np.uint8)
            cv2.rectangle(canvas, (28, 107), (760, 663), CARD, -1)
            cv2.rectangle(canvas, (778, 107), (1250, 663), CARD, -1)
            canvas[123:643, 44:744] = picture(scene, camera, .012)
            canvas[121:406, 779:1249] = picture(inset, zoom, .006)
            text(canvas, "DEEPARM  /  MUJOCO MOTION VERIFICATION", 31, 30, .52, MEASURED)
            text(canvas, "Three-axis wrist concept" if concept else
                 "Half-height fixed-tip rotation" if half_height else "Wide fixed-tip rotation",
                 29, 77, 1.14, TEXT, 2)
            text(canvas, label, 783, 45, .74, MARK, 2)
            text(canvas, f"t = {t:.2f}s  /  3x playback", 783, 72, .55, MUTED)
            text(canvas, "FIXED JAW CENTER  /  Z = 420.16 MM" if half_height else "ONE WORLD-FIXED JAW CENTER",
                 795, 146, .50, MARK)
            text(canvas, f"Tip offset  {drift:.2f} mm", 796, 435, .65, MARK, 2)
            text(canvas, f"{'Attitude arc' if label.startswith('FIVE') else 'Axis sweep'}  {angle:+.1f} deg",
                 1027, 435, .54, MEASURED, 1)
            labels = ("Ring Z", "Ring Y", "Ring X") if concept else ("Base", "Shoulder", "Elbow", "Wrist roll", "Wrist pitch")
            for j, joint in enumerate(labels):
                y = 477 + 34 * j
                x = 906 + round(210 * (joint_data[i, j] - lo[j]) / (hi[j] - lo[j]))
                text(canvas, f"{j+1}  {joint}", 796, y + 5, .47, TEXT)
                cv2.line(canvas, (906, y), (1116, y), MUTED, 1, cv2.LINE_AA)
                cv2.circle(canvas, (x, y), 5, MEASURED, -1, cv2.LINE_AA)
                text(canvas, f"{joint_data[i, j]:+6.1f} deg", 1132, y + 5, .45)
            cv2.rectangle(canvas, (30, 683), (1249, 689), CARD, -1)
            cv2.rectangle(canvas, (30, 683), (30 + round(1219 * t / stats["simulation_s"]), 689), MEASURED, -1)
            text(canvas, "Independent gimbal on fixed test fixture  /  notion only, not stock DeepArm" if concept else
                 "Actual physics states   /   planned path within existing joint limits   /   unloaded arm",
                 31, 709, .49, MUTED)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--half-height", action="store_true", help="Use the 420.16 mm fixed point")
    parser.add_argument("--scan", action="store_true", help="Also check sampled X/Y branches for 180 degrees")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    arm, pivot, frames, stats = replay(args.output, half_height=args.half_height)
    if args.scan:
        (scan_half_origin if args.half_height else scan_tilts)(args.output)
    if not args.no_video:
        render(arm, pivot, frames, stats, args.output, half_height=args.half_height)
