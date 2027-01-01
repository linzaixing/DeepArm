"""Compare archived folded calibration with a wide motion in the unchanged MuJoCo model."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from arm_control.kinematics import ARM_JOINT_NAMES, URDF_PATH, DeepArmKinematics
from arm_control.mujoco_arm import MujocoArm
from arm_control.safety import JointLimit
from arm_web.app import cart_soft_limits_from_motor
from measure_ik_sweep import IDS, bounds, contacts, inside_box, mesh_extrema, moving_meshes
from record_ik_workspace import render


ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_INITIAL_MOTOR = (2.7895, -.0003, 3.1626, 2.0651, 6.2680)  # Project summary, section 10.2(H).
MARGIN = .035
GRID = 9


def simulate():
    cfg = json.loads((ROOT / 'arm_control/sign_mapping.json').read_text())
    sign, m0 = ({int(i): v for i, v in cfg[key].items()} for key in ('sign', 'm0'))
    archived_motor = [cfg.get('initial_zero', dict(zip(map(str, IDS), ARCHIVED_INITIAL_MOTOR)))[str(i)] for i in IDS]
    folded = np.array([sign[i]*(v-m0[i]) for i, v in zip(IDS, archived_motor, strict=True)])
    home = np.array([sign[i]*(cfg['home_motor'][str(i)]-m0[i]) for i in IDS])
    limits = [JointLimit(i, pos_min=lo, pos_max=hi, relative_window=False)
              for i, (lo, hi) in cart_soft_limits_from_motor(sign, m0).items()]
    arm = MujocoArm(limits+[JointLimit(6, pos_min=0., pos_max=1.71, relative_window=False)], stepped=True)
    model, shadow = arm.model, mj.MjData(arm.model)
    tcp = model.body('tool_tcp').id
    effective_lo, effective_hi = np.array([(arm.limiter.limit_of(i).pos_min, arm.limiter.limit_of(i).pos_max)
                                           for i in IDS]).T
    lo, hi = effective_lo + MARGIN, effective_hi - MARGIN

    def at(q):
        shadow.qpos[:5] = q
        mj.mj_forward(model, shadow)
        return shadow.xpos[tcp].copy(), bool(any(c.dist <= 0. for c in shadow.contact))

    def passes(a, b):
        return all(not at(q)[1] for q in np.linspace(a, b, max(2, math.ceil(max(abs(b-a))/.015)+1)))

    initial_pos, initial_contact = at(folded)
    initial_pairs = sorted({tuple(sorted((model.body(int(model.geom_bodyid[c.geom1])).name,
                                          model.body(int(model.geom_bodyid[c.geom2])).name)))
                            for c in shadow.contact if c.dist <= 0.})
    idle = np.clip(folded, lo, hi)
    if initial_contact or not np.array_equal(idle, folded):
        parked = []
        for a, b in product(np.linspace(idle[1], home[1], 26), np.linspace(idle[2], home[2], 51)):
            q = idle.copy()
            q[1:3] = a, b
            if not at(q)[1]:
                parked.append(q)
        idle = next((q for q in sorted(parked, key=lambda q: np.linalg.norm(q-folded)) if passes(q, home)), None)
        if idle is None:
            raise RuntimeError('No verified folded substitute with a clear route to calibrated home')

    pts, states = [], []
    for q in product(*(np.linspace(a,b, GRID) for a,b in zip(lo,hi,strict=True))):
        p, hit = at(q)
        if not hit and inside_box(p):
            pts.append(p)
            states.append(np.asarray(q))
    pts = np.asarray(pts)
    ik = DeepArmKinematics(URDF_PATH, joint_names=ARM_JOINT_NAMES,
                           soft_limits=dict(zip(ARM_JOINT_NAMES, zip(lo, hi), strict=True)))
    phases = []
    for component, axis in enumerate('XYZ'):
        for direction in (-1, 1):
            for idx in np.argsort(-direction*pts[:, component], kind='stable'):
                seed = states[idx]
                goal = np.eye(4)
                goal[:3, 3] = pts[idx]
                # Resolve the position with a nearby interior seed to retain the
                # sampled configuration branch; preview the actual solved path.
                fit = ik.solve_ik(np.degrees(seed*.999+home*.001), goal,
                                  orientation_weight=0., position_tolerance=.0004)
                q = np.radians(fit.joint_positions_deg)
                if not fit.converged or not passes(home, q):
                    continue
                phases.append((f'PLANNED IK / {axis}{"+" if direction>0 else "-"}', q, pts[idx], fit.position_error_m))
                break
            else:
                raise RuntimeError(f'No connected IK target for {axis}/{direction}')

    frames, recorded = [], []
    mesh_lo, mesh_hi, mesh_rad = np.full(3, np.inf), np.full(3, -np.inf), 0.

    def capture(label, mode):
        nonlocal mesh_lo, mesh_hi, mesh_rad
        if hit := contacts(arm):
            raise RuntimeError(f'MuJoCo contact during {label}: {hit}')
        frames.append((arm.data.time, label, mode, arm.data.qpos.copy(), arm.data.xpos[tcp].copy()))
        a, b, r = mesh_extrema(arm, meshes)
        mesh_lo, mesh_hi, mesh_rad = np.minimum(a,mesh_lo), np.maximum(b,mesh_hi), max(mesh_rad,r)

    meshes = moving_meshes(arm)

    def advance(label, mode, count):
        for _ in range(count):
            arm.advance(1)
            capture(label, mode)

    def move(target, label, mode='transfer'):
        origin = np.array([arm.get_target(i) for i in IDS])
        assert passes(origin, target)
        n = max(1, math.ceil(100*1.875*max(abs(target-origin))/.43))
        for tick in range(1,n+1):
            u = tick/n
            p = u**3*(10+u*(-15+6*u))
            for i, q in zip(IDS, origin+p*(target-origin), strict=True):
                arm.set_target(i, q)
            advance(label, mode, 1)
        for _ in range(350):
            error = max(abs(arm.data.qpos[:5]-target))
            if error < .0001 and max(abs(arm.data.qvel[:5])) < .001:
                break
            advance(label, mode, 1)
        else:
            raise RuntimeError(f'Did not settle: {label}, {error}')

    try:
        for i, q in zip(IDS, idle, strict=True):
            arm.preset(i, q)
        arm.enable(kp=45., kd=3.5, settle=0., verbose=False)
        capture('SIM START / NEAR FOLDED', 'hold')
        advance('SIM START / NEAR FOLDED', 'hold', 90)
        move(home, 'UNFOLD / JOINT TRANSFER')
        for label, q, p, error in phases:
            move(q, label, 'ik')
            advance(label, 'ik', 25)
            recorded.append({'stage': label, 'target_tcp_m': p.tolist(), 'ik_error_m': error,
                             'measured_tcp_m': frames[-1][4].tolist(),
                             'tracking_error_m': math.dist(p, frames[-1][4])})
            move(home, 'RETURN / CALIBRATED HOME')
        move(idle, 'RETURN / NEAR FOLDED')
        advance('END / SAME SIM START', 'hold', 80)
    finally:
        arm.disable()

    ref_frames = [(0., 'ARCHIVED FOLD / MODEL REJECTS', 'reference', np.r_[folded,0.], initial_pos.copy())]*360
    cloud = bounds(list(pts))
    measured = bounds([f[4] for f in frames if f[2]=='ik'])
    stats = {'archived_initial_motor_rad': archived_motor, 'archived_initial_urdf_rad': folded.tolist(),
             'archived_initial_tcp_m': initial_pos.tolist(), 'archived_model_contacts': initial_pairs,
             'archived_initial_joint_range_excess_rad': (np.maximum(0., effective_lo-folded)+np.maximum(0.,folded-effective_hi)).tolist(),
             'simulated_safe_fold_urdf_rad': idle.tolist(), 'simulated_software_home_urdf_rad': home.tolist(),
             'joint_range_rad': list(zip(effective_lo.tolist(),effective_hi.tolist())),
             'joint_sampling_guard_rad': MARGIN, 'static_samples': GRID**5, 'valid_static_samples': len(pts),
             'reference_bounds': cloud, 'all_tcp_bounds': bounds([f[4] for f in frames]),
             'measured_planned_ik_bounds': measured, 'motion_contact_samples': 0,
             'end_tcp_offset_m': math.dist(frames[0][4],frames[-1][4]),
             'moving_mesh_aabb_m': {'min_xyz': mesh_lo.tolist(), 'max_xyz': mesh_hi.tolist(), 'radius_max_m': mesh_rad},
             'waypoints': recorded, 'simulation_s': frames[-1][0]}
    return arm, ref_frames+frames, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    arm, frames, proof = simulate()
    (args.output/'metrics.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    with (args.output/'trace.csv').open('w',newline='') as out:
        rows = csv.writer(out)
        rows.writerow(('sim_s','stage','mode','tcp_x_m','tcp_y_m','tcp_z_m',*[f'joint_{i}_rad' for i in range(1,7)]))
        rows.writerows((t,label,mode,*p,*q) for t,label,mode,q,p in frames if mode!='reference')
    print(json.dumps(proof,indent=2,allow_nan=False), flush=True)
    render(arm, frames, proof, args.output/'DeepArm-Calibrated-Workspace-MuJoCo.mp4',
           title='Wide sweep from near-folded start', legend='Teal: measured path to IK targets',
           footer='Archived fold shown statically  /  Motion starts at near-folded substitute  /  Planned sweep, not joystick')


if __name__ == '__main__':
    main()
