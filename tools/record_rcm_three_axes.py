"""Scan both directions about each world axis at one MuJoCo gripper-tip pivot."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from record_rcm_wide import START, Geometry, axis_metrics, build_arm, half_stages, profile, render


STEP_DEG = 2
PIVOT_LIMIT_M = .003


def plan(geo):
    pivot, _ = geo.pose(START)
    assert np.linalg.norm(pivot[:2]) < 1e-7
    plus, minus = (geo.fixed_path(START, pivot, sign) for sign in (1, -1))
    branch = np.r_[minus[:0:-1], plus]
    best = None
    for index in range(0, len(branch), 2):
        q = branch[index]
        neg, pos = (geo.fixed_axis(q, pivot, 0, sign * 180.) for sign in (-1, 1))
        span = len(neg) + len(pos) - 2
        if best is None or span > best[0]:
            best = (span, index, neg, pos)
    _, i, xn, xp = best
    # On this axial pivot the base can yaw the same fixed-tip branch to
    # turn its world-X motion into world-Y without shifting the tip.
    shift = np.array([-math.pi/2, 0., 0., 0., 0.])
    yn, yp = xp + shift, xn + shift
    assert all(geo.clear(q) for q in np.r_[yn, yp])
    mid = branch[i].copy()
    yaw_lo, yaw_hi = geo.lo[0] + .003, geo.hi[0] - .003
    zlo, zhi = mid.copy(), mid.copy()
    zlo[0], zhi[0] = yaw_lo, yaw_hi
    def spin(a, b):
        return np.linspace(a, b, max(2, math.ceil(max(abs(b-a))/.025)+1))

    return pivot, [
        ('WORLD X / NEGATIVE', 0, xn), ('WORLD X / BACK', 0, xn[::-1]),
        ('WORLD X / POSITIVE', 0, xp), ('WORLD X / BACK', 0, xp[::-1]),
        ('TRANSFER TO Y / TIP FIXED', None, spin(mid, mid+shift)),
        ('WORLD Y / NEGATIVE', 1, yn), ('WORLD Y / BACK', 1, yn[::-1]),
        ('WORLD Y / POSITIVE', 1, yp), ('WORLD Y / BACK', 1, yp[::-1]),
        ('TRANSFER TO Z / TIP FIXED', None, spin(mid+shift, mid)),
        ('WORLD Z / NEGATIVE', 2, spin(mid,zlo)), ('WORLD Z / BACK', 2, spin(zlo,mid)),
        ('WORLD Z / POSITIVE', 2, spin(mid,zhi)), ('WORLD Z / BACK', 2, spin(zhi,mid)),
    ]


def plan_half(geo):
    pivot, base = half_stages(geo)
    phases = []
    for label, axis, path in base:
        if axis is None:
            phases.append((label, axis, path))
        elif label.endswith(' / OUT'):
            for sign, direction in ((-1, 'NEGATIVE'), (1, 'POSITIVE')):
                branch = geo.fixed_axis(path[0], pivot, axis, sign * 180.)
                if len(branch) < 2:
                    raise RuntimeError(f'No {direction.lower()} sweep about world {"XYZ"[axis]}')
                phases.extend(((f'WORLD {"XYZ"[axis]} / {direction}', axis, branch),
                               (f'WORLD {"XYZ"[axis]} / BACK', axis, branch[::-1])))
    return pivot, phases


def run(half_height=False):
    arm = build_arm()
    geo = Geometry(arm)
    pivot, phases = (plan_half if half_height else plan)(geo)
    for mid, value in enumerate(phases[0][2][0], 1):
        arm.preset(mid, value)
    arm.enable(kp=45., kd=3.5, settle=0., verbose=False)
    frames, stages = [], []
    worst_penetration = 0.
    try:
        for label, axis, path in phases:
            assert max(abs(np.array([arm.get_target(i) for i in range(1,6)]) - path[0])) < 1e-7
            sequence, velocity = profile(path)
            assert np.all(sequence >= geo.lo-1e-10) and np.all(sequence <= geo.hi+1e-10)
            for q in sequence[::3]:
                p, _ = geo.pose(q)
                assert geo.clear(q) and np.linalg.norm(p-pivot) < .00065, label
            positions, orientations, tip, contact = [], [], [], []
            start_time = float(arm.data.time)

            def capture():
                p = arm.data.xpos[geo.tip].copy()
                tip.append(p)
                positions.append(arm.data.qpos.copy())
                orientations.append(arm.data.xmat[geo.tip].reshape(3,3).copy())
                contact.append(min((float(c.dist) for c in arm.data.contact), default=0.))

            capture()
            for q, v in zip(sequence,velocity,strict=True):
                arm.reference_velocity = v
                for mid,value in enumerate(q, 1):
                    arm.set_target(mid,value)
                arm.advance(1)
                capture()
            arm.reference_velocity = np.zeros(5)
            for _ in range(36):
                arm.advance(1)
                capture()
            drift = 1000*np.linalg.norm(np.asarray(tip)-pivot, axis=1)
            worst_penetration = min(worst_penetration,min(contact))
            angle, off = axis_metrics(np.asarray(orientations), axis) if axis is not None else (np.zeros(len(tip)), None)
            assert max(drift) <= PIVOT_LIMIT_M*1000 and min(contact) >= -.00015, (label,max(drift),min(contact))
            if off is not None:
                assert max(off) < 1., (label,max(off))
            stages.append({'stage': label, 'signed_end_deg': float(angle[-1]),
                           'peak_off_axis_deg': None if off is None else float(max(off)),
                           'peak_tip_drift_mm': float(max(drift))})
            frames.extend((start_time+i*.01, q,p,float(drift[i]),float(angle[i]),label,contact[i])
                          for i,(q,p) in enumerate(zip(positions,tip,strict=True)) if i or not frames)
    finally:
        arm.disable()
    angles = {a: {d.lower(): next(x['signed_end_deg'] for x in stages if x['stage']==f'WORLD {a} / {d}')
                  for d in ('NEGATIVE','POSITIVE')} for a in 'XYZ'}
    return arm,pivot,frames,{'pivot_m': pivot.tolist(), 'simulation_s': frames[-1][0],
                            'peak_tip_drift_mm': max(f[3] for f in frames), 'minimum_contact_distance_m': worst_penetration,
                            'angles_deg': angles, 'stages': stages,
                            'scope': ('Position-fixed offline IK waypoint continuation at half height; all axes '
                                      'use 2-degree steps from selected reference postures with one shared pivot. '
                                      'Not a global optimum or three-axis joystick mode.' if half_height else
                                      'Position-fixed offline IK waypoint continuation; X/Y use 2-degree steps, same point '
                                      'with different orientation branches; not an exhaustive workspace optimum or '
                                      'three-axis joystick mode.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--half-height', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    arm,pivot,frames,stats=run(args.half_height)
    (args.output/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    with (args.output/'trace.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('sim_s','phase','tip_x_m','tip_y_m','tip_z_m','tip_drift_mm','angle_deg','contact_distance_m'))
        writer.writerows((t,label,*p,drift,angle,contact) for t,_,p,drift,angle,label,contact in frames)
    print(json.dumps(stats,indent=2,allow_nan=False),flush=True)
    render(arm,pivot,frames,stats,args.output,half_height=args.half_height)
    video = 'DeepArm-RCM-Half-Height-MuJoCo.mp4' if args.half_height else 'DeepArm-RCM-Wide-MuJoCo.mp4'
    gif = 'DeepArm-RCM-Half-Height-Three-Axes.gif' if args.half_height else 'DeepArm-RCM-Three-Axes.gif'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-i',str(args.output/video),
                    '-filter_complex_threads','1','-filter_complex',
                    'fps=8,scale=480:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
                    '-loop','0',str(args.output/gif)],check=True)


if __name__=='__main__':
    main()
