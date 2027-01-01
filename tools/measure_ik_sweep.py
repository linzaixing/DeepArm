"""Measure DeepArm's sampled reach and actual Cartesian jogging in MuJoCo."""

import argparse
import asyncio
import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arm_control.kinematics import ARM_JOINT_NAMES
from arm_control.mujoco_arm import MujocoArm
from arm_control.safety import default_limits
from arm_control.teleop_cartesian import DEFAULT_WORKSPACE
from arm_web import app as web


IDS = web.ARM_IDS
DT = .05
TICKS = 5
SWEEP_SECONDS = 8
STARTS = ((0., 0., 0., 0., 0.), (.35, -.30, .30, 0., 0.), (-.35, .25, .35, 0., 0.))
DIRECTIONS = {'outward': (0., -1., 0.), 'inward': (0., 1., 0.), 'left': (-1., 0., 0.),
              'right': (1., 0., 0.), 'up': (0., 0., -1.), 'down': (0., 0., 1.)}


def bounds(points):
    if not points:
        return None
    values = np.asarray(points)
    radius = np.linalg.norm(values[:, :2], axis=1)
    return {'xyz_min_m': values.min(axis=0).round(6).tolist(),
            'xyz_max_m': values.max(axis=0).round(6).tolist(),
            'radius_min_m': round(float(radius.min()), 6), 'radius_max_m': round(float(radius.max()), 6)}


def inside_box(p):
    r = math.hypot(*p[:2])
    return (DEFAULT_WORKSPACE['r_min'] <= r <= DEFAULT_WORKSPACE['r_max'] and
            DEFAULT_WORKSPACE['z_min'] <= p[2] <= DEFAULT_WORKSPACE['z_max'])


def contacts(arm):
    # MuJoCo has already applied the configured exclusions and collision masks.
    return sorted({tuple(sorted((arm.model.geom(int(c.geom1)).name or str(c.geom1),
                                 arm.model.geom(int(c.geom2)).name or str(c.geom2))))
                   for c in arm.data.contact if c.dist <= 0.})


def static_reach(arm, grid):
    tcp = arm.model.body('tool_tcp').id
    indices = [int(arm.model.jnt_qposadr[arm.model.joint(n).id]) for n in ARM_JOINT_NAMES]
    components = [np.linspace(arm.limiter.limit_of(i).pos_min, arm.limiter.limit_of(i).pos_max, grid)
                  for i in IDS]
    all_points, clear, inside, usable = [], [], [], []
    for q in itertools.product(*components):
        arm.data.qpos[indices] = q
        arm._mj.mj_forward(arm.model, arm.data)
        point = arm.data.xpos[tcp].copy()
        all_points.append(point)
        if inside_box(point):
            inside.append(point)
        if not contacts(arm):
            clear.append(point)
            if inside_box(point):
                usable.append(point)
    return {label: {'samples': len(points), 'bounds': bounds(points)} for label, points in
            (('joint_limits', all_points), ('inside_cartesian_box', inside),
             ('no_model_contact', clear), ('no_model_contact_inside_cartesian_box', usable))}


def moving_meshes(arm):
    from mujoco import mjtGeom

    model = arm.model
    out = []
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if not model.body_rootid[body] or model.body(body).name == 'base_link' or not model.geom_contype[geom]:
            continue
        if model.geom_type[geom] == mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            out.append((geom, model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])]))
        elif model.geom_type[geom] == mjtGeom.mjGEOM_BOX:
            out.append((geom, np.array(list(itertools.product((-1., 1.), repeat=3))) * model.geom_size[geom]))
    return out


def mesh_extrema(arm, meshes):
    values = [verts @ arm.data.geom_xmat[gid].reshape(3, 3).T + arm.data.geom_xpos[gid]
              for gid, verts in meshes]
    assert values, 'Expected moving collision meshes'
    points = np.concatenate(values, axis=0)
    return points.min(axis=0), points.max(axis=0), float(np.max(np.linalg.norm(points[:, :2], axis=1)))


async def dynamic_reach(arm):
    tcp = arm.model.body('tool_tcp').id
    meshes = moving_meshes(arm)
    records, all_points, mesh_low, mesh_high = [], [], [], []
    mesh_radius = 0.
    m = web.ArmWebManager()
    m.arm, m.mode = arm, 'sim'
    m._mapping = {'sign': dict.fromkeys(IDS, 1.), 'm0': dict.fromkeys(IDS, 0.),
                  'home_q': dict.fromkeys(IDS, 0.), 'home_motor': dict.fromkeys(IDS, 0.)}
    with patch.object(m, 'log'):
        for start in STARTS:
            for name, (lx, ly, ry) in DIRECTIONS.items():
                arm.disable()
                m._cart_mode = False
                for mid, q in zip(IDS, start, strict=True):
                    arm.preset(mid, q)
                arm.enable(settle=0., verbose=False)
                origin = arm.data.xpos[tcp].copy()
                row = {'start_q_rad': start, 'start_tcp_m': origin.tolist(), 'direction': name,
                       'mode_entered': False, 'stop': 'time_budget', 'contact_pairs': []}
                records.append(row)
                if hit := contacts(arm):
                    row.update(stop='contact_at_reset', contact_pairs=hit)
                    continue
                await m.set_cart_mode(True)
                row['mode_entered'] = m._cart_mode
                if not m._cart_mode:
                    row['stop'] = 'entry_rejected'
                    continue
                best_progress, stagnant = 0., 0
                points = [origin]
                alignments, noncommanded_radians = [], []
                start_orientation = arm.data.xmat[tcp].reshape(3, 3).copy()
                for _ in range(round(SWEEP_SECONDS/DT)):
                    before = arm.data.xpos[tcp].copy()
                    q = m._motor_to_q(arm.get_feedback())
                    u, v = m._cart_solver.radial_frame(q, before)
                    intended = np.array([(-ly) * u[0] + lx * v[0], (-ly) * u[1] + lx * v[1], -ry])
                    info = m._cart_tick({'lx': lx, 'ly': ly, 'ry': ry}, DT, .5)
                    if not info.get('sent'):
                        row['stop'] = info.get('blocked') or info.get('reason') or 'command_rejected'
                        break
                    for _ in range(TICKS):
                        arm.advance(1)
                        if hit := contacts(arm):
                            row.update(stop='observed_contact', contact_pairs=hit)
                            break
                        points.append(arm.data.xpos[tcp].copy())
                        lo, hi, r = mesh_extrema(arm, meshes)
                        mesh_low.append(lo)
                        mesh_high.append(hi)
                        mesh_radius = max(mesh_radius, r)
                    if hit:
                        break
                    delta = points[-1] - before
                    if (travel := np.linalg.norm(delta)) >= .001:
                        alignments.append(float(np.clip(intended @ delta / travel, -1., 1.)))
                    orientation = arm.data.xmat[tcp].reshape(3, 3)
                    noncommanded_radians.append(math.acos(float(np.clip(
                        (np.trace(orientation @ start_orientation.T)-1)/2, -1., 1.))))
                    progress = math.dist(points[-1], origin)
                    stagnant = 0 if progress - best_progress > .0005 or math.dist(points[-1], before) > .0005 else stagnant+1
                    best_progress = max(best_progress, progress)
                    if stagnant >= 30:
                        row['stop'] = 'no_progress_1.5s'
                        break
                all_points.extend(points)
                row.update(tcp_bounds=bounds(points), sampled_states=len(points),
                           direction_cosine_median=round(float(np.median(alignments)), 6) if alignments else None,
                           opposite_direction_frames=sum(a < 0. for a in alignments),
                           frames_with_1mm_travel=len(alignments),
                           max_orientation_change_deg=round(math.degrees(max(noncommanded_radians, default=0.)), 4),
                           peak_from_start_m=round(max(math.dist(p, origin) for p in points), 6))
    arm.disable()
    mesh = {'xyz_min_m': np.min(mesh_low, axis=0).round(6).tolist(),
            'xyz_max_m': np.max(mesh_high, axis=0).round(6).tolist(),
            'radius_max_m': round(mesh_radius, 6)} if mesh_low else None
    return {'sweeps': records, 'tcp_bounds': bounds(all_points), 'moving_collision_mesh_aabb': mesh}


def main(grid):
    limits = web.build_limits(dict.fromkeys(IDS + [6], 0.), web.DEFAULT_WINDOW)
    arm = MujocoArm(limits, stepped=True)
    try:
        actual = asyncio.run(dynamic_reach(arm))
        limits = web.build_limits(dict.fromkeys(IDS + [6], 0.), web.DEFAULT_WINDOW)
        full_limits = default_limits(IDS) + [limits[-1]]
        sampled = {}
        for name, config in (('web_default', limits), ('project_soft_limits', full_limits)):
            sampler = MujocoArm(config, stepped=True)
            sampled[name] = {'joint_limits_rad': {mid: [sampler.limiter.limit_of(mid).pos_min,
                                                       sampler.limiter.limit_of(mid).pos_max] for mid in IDS},
                             'reach': static_reach(sampler, grid)}
        return {'coordinate_frame': 'base_link', 'tcp': 'tool_tcp', 'grid_per_joint': grid,
                'default_cartesian_box_m': DEFAULT_WORKSPACE,
                'web_window_rad': web.DEFAULT_WINDOW, 'max_seconds_per_sweep': SWEEP_SECONDS,
                'web_speed_factor': .5, 'static': sampled, 'dynamic': actual}
    finally:
        arm.disable()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, default=9, choices=range(3, 12))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(main(args.grid), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
