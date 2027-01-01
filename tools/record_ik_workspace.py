"""Record a continuous MuJoCo replay of the measured web Cartesian sweep."""

import argparse
import asyncio
from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess
from unittest.mock import patch

import cv2
import mujoco as mj
import numpy as np

from arm_control.mujoco_arm import MujocoArm
from arm_web import app as web
from measure_ik_sweep import DIRECTIONS, DT, IDS, STARTS, SWEEP_SECONDS, TICKS, bounds, contacts, mesh_extrema, moving_meshes
from record_rcm_mujoco import BG, CARD, MARK, MEASURED, MUTED, TEXT, sphere


FPS, STRIDE = 25, 12
WIDTH, HEIGHT = 1280, 720
REFERENCE = Path(__file__).resolve().parents[1] / 'docs/ik-sweep-mujoco.json'


def replay(reference):
    arm = MujocoArm(web.build_limits(dict.fromkeys(IDS + [6], 0.), web.DEFAULT_WINDOW), stepped=True)
    manager = web.ArmWebManager()
    manager.arm, manager.mode = arm, 'sim'
    manager._mapping = {'sign': dict.fromkeys(IDS, 1.), 'm0': dict.fromkeys(IDS, 0.)}
    tcp = arm.model.body('tool_tcp').id
    meshes = moving_meshes(arm)
    frames, stages = [], []
    label, mode = 'START / ENABLE POSE', 'hold'
    mesh_lo, mesh_hi, mesh_radius = np.full(3, np.inf), np.full(3, -np.inf), 0.

    def capture():
        nonlocal mesh_lo, mesh_hi, mesh_radius
        if hit := contacts(arm):
            raise RuntimeError(f'Model contact during {label}: {hit}')
        position = arm.data.xpos[tcp].copy()
        frames.append((arm.data.time, label, mode, arm.data.qpos.copy(), position))
        lo, hi, r = mesh_extrema(arm, meshes)
        mesh_lo, mesh_hi = np.minimum(mesh_lo, lo), np.maximum(mesh_hi, hi)
        mesh_radius = max(mesh_radius, r)
        return position

    def tick(count):
        for _ in range(count):
            arm.advance(1)
            capture()

    def transfer(target, caption):
        nonlocal label, mode
        manager._cart_mode = False
        label, mode = caption, 'transfer'
        source = np.array([arm.read_positions()[mid] for mid in IDS])
        target = np.asarray(target)
        n = math.ceil(100 * 1.875 * np.max(abs(target - source)) / .38)
        for i in range(1, n + 1):
            x = i / n
            s = x**3 * (10 + x * (-15 + 6*x))
            for mid, q in zip(IDS, source + s*(target - source), strict=True):
                arm.set_target(mid, q)
            tick(1)
        last_error = float('inf')
        for _ in range(450):
            pos = np.array([arm.read_positions()[mid] for mid in IDS])
            last_error = np.max(abs(pos - target))
            if last_error < 5e-5 and abs(arm.data.qvel[:5]).max() < 5e-4:
                break
            tick(1)
        else:
            raise RuntimeError(f'Transfer did not settle at sample pose: {caption}, error={last_error}, '
                               f'velocity={arm.data.qvel[:5]}')

    async def execute():
        nonlocal label, mode
        arm.enable(settle=0., verbose=False)
        start_positions = arm.get_target()
        assert all(start_positions[mid] == 0. for mid in IDS)
        capture()
        tick(65)
        for group, start in enumerate(STARTS, 1):
            for direction, (lx, ly, ry) in DIRECTIONS.items():
                transfer(start, f'REPOSITION / SAMPLE POSE {group}')
                label, mode = f'POSE {group} / {direction.upper()}', 'ik'
                first = len(frames)
                await manager.set_cart_mode(True)
                if not manager._cart_mode:
                    raise RuntimeError(f'Cartesian entry rejected at sample pose {group}')
                origin = capture()
                progress, stagnant, reason = 0., 0, 'time_budget'
                for _ in range(round(SWEEP_SECONDS / DT)):
                    before = frames[-1][4]
                    info = manager._cart_tick({'lx': lx, 'ly': ly, 'ry': ry}, DT, .5)
                    if not info.get('sent'):
                        reason = info.get('blocked') or info.get('reason') or 'command_rejected'
                        break
                    tick(TICKS)
                    point = frames[-1][4]
                    distance = math.dist(point, origin)
                    stagnant = 0 if distance - progress > .0005 or math.dist(point, before) > .0005 else stagnant + 1
                    progress = max(progress, distance)
                    if stagnant >= 30:
                        reason = 'no_progress_1.5s'
                        break
                stages.append({'sample_pose': group, 'direction': direction, 'stop': reason,
                               'start_s': frames[first][0], 'end_s': frames[-1][0], 'peak_travel_m': progress,
                               'tcp_bounds': bounds([r[4] for r in frames[first:]])})
                if reason == 'singular':
                    label, mode = f'POSE {group} / {direction.upper()} BLOCKED', 'hold'
                    tick(80)
        transfer(STARTS[0], 'RETURN / START POSE')
        label, mode = 'END / START POSE', 'hold'
        tick(110)
        return start_positions

    try:
        with patch.object(manager, 'log'):
            start_positions = asyncio.run(execute())
    finally:
        arm.disable()
    ik = bounds([p for _, _, mode, _, p in frames if mode == 'ik'])
    total = bounds([r[4] for r in frames])
    sides = reference['dynamic']['tcp_bounds']
    missing = {'min_xyz': np.maximum(0., np.subtract(ik['xyz_min_m'], sides['xyz_min_m'])).tolist(),
               'max_xyz': np.maximum(0., np.subtract(sides['xyz_max_m'], ik['xyz_max_m'])).tolist(),
               'max_radius': max(0., sides['radius_max_m'] - ik['radius_max_m']),
               'min_radius': max(0., ik['radius_min_m'] - sides['radius_min_m'])}
    metrics = {'start_joints_rad': start_positions, 'end_tcp_offset_m': math.dist(frames[0][4], frames[-1][4]),
               'simulation_s': frames[-1][0], 'model_contact_samples': 0,
               'sweeps': stages, 'stop_counts': dict(Counter(s['stop'] for s in stages)),
               'reference_bounds': sides, 'ik_tcp_bounds': ik, 'all_tcp_bounds': total,
               'missed_reference_extrema_m': missing,
               'moving_mesh_aabb_all_m': {'min_xyz': mesh_lo.tolist(), 'max_xyz': mesh_hi.tolist(),
                                         'radius_max_m': mesh_radius},
               'frame_stride_100hz': STRIDE, 'video_fps': FPS,
               'scope': 'One continuous unloaded MuJoCo run; sampled paths, not a filled 3-D volume.'}
    return arm, frames, metrics


def render(arm, frames, proof, output, *, title='Cartesian sweep from zero',
           legend='Teal: measured IK trace   Gray: reference bounds',
           footer='One continuous simulation  /  Empty gripper  /  Repositioning marked separately'):
    model, data = arm.model, mj.MjData(arm.model)
    camera, options = arm.camera_view()
    camera.lookat[:] = [0., -.04, .33]
    camera.distance, camera.azimuth, camera.elevation = 1.32, 132., -20.
    lo, hi = (np.asarray(proof['reference_bounds'][key]) for key in ('xyz_min_m', 'xyz_max_m'))
    all_lo, all_hi = (np.asarray(proof['all_tcp_bounds'][key]) for key in ('xyz_min_m', 'xyz_max_m'))
    span_lo, span_hi = np.minimum(lo, all_lo) - .015, np.maximum(hi, all_hi) + .015

    def text(img, value, x, y, scale=.52, color=TEXT, thickness=1):
        cv2.putText(img, value, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    points = np.array([f[4] for f in frames])
    masks = np.array([f[2] == 'ik' for f in frames])
    start_point = next(f[4] for f in frames if f[2] != 'reference')
    crop = (810, 119, 1236, 343), (810, 363, 1236, 587)
    projections = []
    for (x0, y0, x1, y1), (a, b, name) in zip(crop, ((0, 1, 'XY  /  TOP'), (1, 2, 'YZ  /  SIDE')), strict=True):
        s = min((x1-x0-44)/(span_hi[a]-span_lo[a]), (y1-y0-54)/(span_hi[b]-span_lo[b]))
        center = (span_hi + span_lo) / 2

        def project(p, a=a, b=b, s=s, x=(x0+x1)/2, y=(y0+y1+20)/2):
            return round(x+(p[a]-center[a])*s), round(y-(p[b]-center[b])*s)

        projections.append((project, name, x0, y0, x1, y1))

    with mj.Renderer(model, height=540, width=720) as renderer, subprocess.Popen([
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'fast',
            '-crf', '19', '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output),
    ], stdin=subprocess.PIPE) as encoder:
        trail = [np.full((HEIGHT, WIDTH, 3), CARD, dtype=np.uint8) for _ in projections]
        last = -1
        for i in sorted({*range(0, len(frames), STRIDE), len(frames)-1}):
            t, label, mode, q, pos = frames[i]
            data.qpos[:] = q
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera, options)
            sphere(renderer.scene, start_point, .006, MARK)
            sphere(renderer.scene, pos, .006, MEASURED)
            canvas = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
            canvas[119:659, 36:756] = renderer.render()
            for j, (project, name, x0, y0, x1, y1) in enumerate(projections):
                for k in range(max(1, last+1), i+1):
                    if masks[k] and masks[k-1]:
                        cv2.line(trail[j], project(points[k-1]), project(points[k]), MEASURED, 1, cv2.LINE_AA)
                canvas[y0:y1, x0:x1] = trail[j][y0:y1, x0:x1]
                cv2.rectangle(canvas, project(lo), project(hi), MUTED, 1, cv2.LINE_AA)
                cv2.circle(canvas, project(start_point), 4, MARK, -1, cv2.LINE_AA)
                cv2.circle(canvas, project(pos), 5, MEASURED, -1, cv2.LINE_AA)
                text(canvas, name, x0+12, y0+25, .52, MUTED)
            last = i
            text(canvas, 'DEEPARM   /   MUJOCO MOTION VERIFICATION', 36, 32, .55, MEASURED)
            text(canvas, title, 34, 84, 1.32, TEXT, 2)
            text(canvas, label, 810, 50, .56, MARK, 2)
            text(canvas, f'Sim clock {t:06.2f} s  /  {FPS*STRIDE/100:g}x playback', 810, 78, .55, MUTED)
            text(canvas, f'TCP [mm]  X {pos[0]*1000:+.1f}   Y {pos[1]*1000:+.1f}   Z {pos[2]*1000:+.1f}', 811, 614)
            text(canvas, legend, 811, 643, .47, MUTED)
            cv2.line(canvas, (36, 675), (1236, 675), CARD, 4)
            cv2.line(canvas, (36, 675), (36+round(1200*t/proof['simulation_s']), 675), MEASURED, 4)
            text(canvas, footer, 36, 704, .51, MUTED)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('FFmpeg failed to encode sweep')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    arm, trace, stats = replay(json.loads(REFERENCE.read_text()))
    (args.output / 'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')
    with (args.output / 'trace.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sim_s', 'stage', 'mode', 'tcp_x_m', 'tcp_y_m', 'tcp_z_m', *[f'joint_{i}_rad' for i in range(1, 7)]])
        writer.writerows((t, phase, mode, *p, *q[:6]) for t, phase, mode, q, p in trace)
    print(json.dumps({k: v for k, v in stats.items() if k != 'sweeps'}, indent=2), flush=True)
    if not args.no_video:
        render(arm, trace, stats, args.output / 'DeepArm-IK-Workspace-MuJoCo.mp4')


if __name__ == '__main__':
    main()
