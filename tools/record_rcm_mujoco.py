"""Record the web RCM controller on real MuJoCo ticks, with measured tip drift."""

import argparse
import asyncio
import csv
import json
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import mujoco as mj
import numpy as np

from arm_control.kinematics import GRIPPER_TIP_FRAME, _rotvec_from_matrix
from arm_web import app as web

PHASES = (
    ("Capture pivot", 0., 0., 20),
    ("Roll out", .014, 0., 48), ("Hold roll", 0., 0., 16),
    ("Roll back", -.014, 0., 48), ("Hold center", 0., 0., 16),
    ("Pitch out", 0., .011, 65), ("Hold pitch", 0., 0., 16),
    ("Pitch back", 0., -.011, 65), ("Final hold", 0., 0., 28),
)
TICKS_PER_INPUT = 4
DT = .04
WIDTH, HEIGHT = 1280, 720
BG, CARD, TEXT = (12, 19, 29), (19, 29, 43), (228, 237, 244)
MUTED, MARK, MEASURED = (151, 171, 191), (255, 205, 93), (111, 241, 229)


async def drive(output):
    manager = web.ArmWebManager()
    factory = web.create_sim_arm

    def stepped(*args, **kwargs):
        return factory(*args, **kwargs, stepped=True, engine="mujoco")

    async def no_cameras(*args, **kwargs):
        pass

    with patch.object(web, "create_sim_arm", stepped), patch.object(manager, "_open_cameras", no_cameras):
        await manager.connect("sim", None, 921600, 99)
    arm = manager.arm
    try:
        await manager.enable(30., 1., .6)
        await manager.handle_message({"type": "set_rcm_mode", "on": True})
        if not manager.snapshot()["rcm_mode"]:
            raise RuntimeError("RCM did not enter")
        pivot = np.asarray(manager.snapshot()["rcm_pivot"])
        tip = arm.model.body(GRIPPER_TIP_FRAME).id
        r0 = arm.data.xmat[tip].reshape(3, 3).copy()
        frames, stages = [], []

        def sample(t, qpos):
            p = arm.data.xpos[tip].copy()
            rot = arm.data.xmat[tip].reshape(3, 3)
            drift = 1000. * np.linalg.norm(p - pivot)
            angle = math.degrees(np.linalg.norm(_rotvec_from_matrix(rot @ r0.T)))
            frames.append((t, qpos, phase, p, float(drift), angle))

        phase = PHASES[0][0]
        sample(0., arm.data.qpos.copy())
        arm.frame_callback = sample
        for phase, roll, pitch, count in PHASES:
            first = len(frames) - 1
            for i in range(count):
                # Taper the input at the ends of the sweep (release to zero).
                gain = min(1., i / 7, (count - 1 - i) / 7)
                gain = .5 - .5 * math.cos(math.pi * gain)
                await manager.handle_message({"type": "rcm_jog", "droll": roll * gain,
                                              "dpitch": pitch * gain, "dt": DT})
                if (roll or pitch) and gain > 1e-8:
                    last = manager._cart_bb[-1]
                    if not last["ok"] or not last["dq"]:
                        raise RuntimeError(f"{phase} at step {i}: {last}")
                arm.advance(TICKS_PER_INPUT)
            group = frames[first:]
            stages.append({"phase": phase, "start_s": group[0][0], "end_s": group[-1][0],
                           "peak_drift_mm": max(f[4] for f in group), "peak_angle_deg": max(f[5] for f in group)})
        arm.frame_callback = None
        stats = {
            "scope": "DeepArm web RCM, unloaded MuJoCo, 100 Hz measured control ticks",
            "pivot_m": pivot.tolist(), "frames_sampled": len(frames), "seconds_simulated": frames[-1][0],
            "peak_drift_mm": max(f[4] for f in frames), "end_drift_mm": frames[-1][4],
            "peak_angle_deg": max(f[5] for f in frames), "stages": stages,
        }
        assert stats["peak_drift_mm"] < 2.5 and stats["end_drift_mm"] < .5, stats
        for stage in stages:
            minimum = {"Roll out": 22., "Pitch out": 18.}.get(stage["phase"])
            if minimum is not None:
                assert stage["peak_angle_deg"] > minimum, stage
        with (output / "trace.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sim_s", "phase", "x_m", "y_m", "z_m", "tip_drift_mm", "rotation_deg"])
            writer.writerows((t, label, *p, drift, angle) for t, _, label, p, drift, angle in frames)
        return arm, pivot, r0, frames, stats
    finally:
        with patch.object(web, "CART_BB_DIR", output):
            await manager.disconnect()


def rgba(rgb):
    return np.r_[np.array(rgb) / 255., 1.].astype(np.float32)


def sphere(scene, pos, radius, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), pos,
                    np.eye(3).ravel(), rgba(color))
    scene.ngeom += 1


def line(scene, start, end, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                    np.eye(3).ravel(), rgba(color))
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_LINE, 3., start, end)
    scene.ngeom += 1


def render(arm, pivot, r0, frames, stats, output):
    model = arm.model
    data = mj.MjData(model)
    tip = model.body(GRIPPER_TIP_FRAME).id
    overview, options = arm.camera_view()
    overview.lookat[:] = [0., -.10, .215]
    overview.distance = .88
    closeup, _ = arm.camera_view()
    closeup.lookat[:] = pivot
    closeup.distance = .40
    closeup.azimuth = 154
    closeup.elevation = -12
    max_offset = np.maximum.accumulate([frame[4] for frame in frames])

    def view(renderer, camera, p, close=False):
        renderer.update_scene(data, camera, options)
        scene = renderer.scene
        sphere(scene, pivot, .004 if close else .007, MARK)
        if close:
            rot = data.xmat[tip].reshape(3, 3)
            line(scene, pivot, pivot + r0[:, 1] * .095, MUTED)
            line(scene, p, p + rot[:, 1] * .095, MEASURED)
        return renderer.render()

    def text(canvas, s, x, y, size, color=TEXT, thickness=1):
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)

    f = output / "DeepArm-RCM-MuJoCo.mp4"
    with mj.Renderer(model, height=520, width=704) as whole, mj.Renderer(model, height=320, width=472) as zoom, \
         subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast",
            "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(f),
         ], stdin=subprocess.PIPE) as encoder:
        for index in range(0, len(frames), 2):
            t, qpos, label, p, drift, angle = frames[index]
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            canvas = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
            cv2.rectangle(canvas, (28, 106), (768, 664), CARD, -1)
            cv2.rectangle(canvas, (788, 106), (1252, 450), CARD, -1)
            cv2.rectangle(canvas, (788, 466), (1252, 664), CARD, -1)
            canvas[128:648, 46:750] = view(whole, overview, p)
            canvas[118:438, 784:1256] = view(zoom, closeup, p, True)
            text(canvas, "DEEPARM   /   MOTION VERIFICATION", 32, 29, .52, MEASURED, 1)
            text(canvas, "Fixed-tip rotation", 30, 75, 1.3, TEXT, 2)
            text(canvas, label.upper(), 892, 40, .64, MARK, 2)
            text(canvas, f"t = {t:05.2f} s  /  0.5x playback", 892, 68, .59, MUTED)
            cv2.circle(canvas, (1020, 278), 15, MARK, 1, cv2.LINE_AA)
            cv2.drawMarker(canvas, (1020, 278), MARK, cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
            text(canvas, "ENLARGED TIP VIEW", 814, 147, .51, MUTED)
            text(canvas, "fixed point", 814, 416, .49, MARK)
            text(canvas, "reference", 938, 416, .49, MUTED)
            text(canvas, "measured orientation", 1060, 416, .49, MEASURED)
            text(canvas, "TIP OFFSET", 814, 506, .54, MUTED)
            text(canvas, "ROTATION", 1028, 506, .54, MUTED)
            text(canvas, f"{drift:.3f} mm", 813, 555, 1.03, MARK, 2)
            text(canvas, f"{angle:.1f} deg", 1027, 555, 1.03, MEASURED, 2)
            text(canvas, f"Peak to date  {max_offset[index]:.3f} mm", 814, 606, .61, TEXT)
            text(canvas, "World-fixed point at the captured tool tip", 814, 639, .5, MUTED)
            cv2.rectangle(canvas, (32, 687), (1248, 692), CARD, -1)
            cv2.rectangle(canvas, (32, 687), (32 + round(1216 * t / stats["seconds_simulated"]), 692), MEASURED, -1)
            text(canvas, "MuJoCo measured state  /  web RCM controller  /  unloaded arm", 32, 711, .49, MUTED)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    arm, pivot, r0, frames, stats = asyncio.run(drive(args.output))
    if not args.no_video:
        render(arm, pivot, r0, frames, stats, args.output)
    (args.output / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
