"""DeepArm URDF-driven, CPU-only MuJoCo contact demo for PushT."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import box

from .protocol import ARM_MAX_TORQUE, ARM_SOFT_LIMITS
from .kinematics import (ARM_JOINT_NAMES, GRIPPER_JOINT, GRIPPER_ROD_JOINTS, GRIPPER_SLIDE_JOINTS,
                         load_kinematics, solve_dls)
from .mujoco_arm import GRIPPER_PAD_GEOMS, load_urdf_mjcf

TABLE_Z = 0.20
TIP_RADIUS = 0.009
BLOCK_HALF_Z = 0.013
TIP_Z = TABLE_Z + BLOCK_HALF_Z
START_POSE = (0.026, -0.390, -0.18)
GOAL_POSE = (0.018, -0.390, -0.65)
REST = (0.0, -0.60, 0.40, 0.0, 0.20)
BLOCK_RECTS = ((0.0, 0.0, .056, .013), (0.0, -.045, .014, .032))
DT = .002
GOAL_THRESHOLD = .99


class MotionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PushSpec:
    contact: tuple[float, float] = (.014, -.061)  # block-local contact point, in metres
    outward_deg: float = 0.0  # away from the block before contact, block-local
    distance: float = .030


# Selected by short physics trials for the fixed starting scene. Coordinates
# are relative to the newly measured block frame before each actual push.
ALIGNMENT = (
    PushSpec(),
    PushSpec((.014, -.06698), 21., .0045),
    PushSpec((-.056, .0104), 202., .003),
    PushSpec((.014, -.074), 15., .0023),
    PushSpec((-.056, -.011), 206., .00045),
    PushSpec((.014, -.074), 15., .00060),
    PushSpec((.0, -.077), -90., .00017),
)


def _xyz(values):
    return " ".join(str(float(value)) for value in values)


def _footprint(pose):
    x, y, angle = pose
    local = box(-.056, -.013, .056, .013).union(box(-.014, -.077, .014, -.013))
    return translate(rotate(local, angle, use_radians=True, origin=(0, 0)), x, y)


def _fixed_pusher_urdf(robot):
    """Preserve the original fixed wrist fixture for this contact benchmark."""
    for name in (GRIPPER_JOINT, *GRIPPER_SLIDE_JOINTS, *GRIPPER_ROD_JOINTS):
        joint = robot.find(f"joint[@name='{name}']")
        robot.remove(robot.find(f"link[@name='{joint.find('child').get('link')}']"))
        robot.remove(joint)
    wrist = robot.find("link[@name='fifth_Link']")
    inertia = wrist.find("inertial")
    inertia.find("origin").set("xyz", "0.000379122 -0.034707921 -0.000140295")
    inertia.find("mass").set("value", "1.077292")
    inertia.find("inertia").attrib.update(ixx="0.002524054", ixy="0.000018047", ixz="-0.000014035",
                                         iyy="0.000745614", iyz="0.000007687", izz="0.002976356")
    for role in ("visual", "collision"):
        wrist.remove(wrist.find(f"{role}[@name='gripper_housing_{role}']"))
        geom = ET.SubElement(wrist, role)
        ET.SubElement(geom, "origin", xyz="-0.001 -0.0565 0", rpy="1.5708 0 0")
        ET.SubElement(ET.SubElement(geom, "geometry"), "mesh", filename="meshes/jaw.stl")
        if role == "visual":
            ET.SubElement(ET.SubElement(geom, "material", name="orange"), "color", rgba="0.972549 0.529412 0.00392157 1")


def _model(start_pose=START_POSE, goal_pose=GOAL_POSE, *, grasped=False):
    model = load_urdf_mjcf(fixture_urdf=None if grasped else _fixed_pusher_urdf)
    ET.SubElement(model, "option", timestep=str(DT), integrator="implicitfast", iterations="60")
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "global", offwidth="720", offheight="540")
    ET.SubElement(visual, "headlight", ambient="0.40 0.40 0.40", diffuse="0.72 0.72 0.72")
    world = model.find("worldbody")
    ET.SubElement(world, "camera", name="table_observer", pos="0 -.415 .288",
                  orthographic="true", fovy=".405", xyaxes="1 0 0 0 1 0")
    arm = world.find("body")
    for link in arm.iter("body"):
        if link.find("joint") is not None:
            link.set("gravcomp", "1")
        for index, geom in enumerate(link.findall("geom")):
            pad = geom.get('name') in GRIPPER_PAD_GEOMS
            if not pad:
                geom.set("name", f"robot_{link.get('name')}_{index}")
            if geom.get("contype") != "0":
                geom.set("contype", "1")
                geom.set("conaffinity", "7")
                if pad:
                    geom.attrib.update(contype='17', friction='1.3 .01 .001', condim='4', priority='1',
                                       solref='.005 1', solimp='.98 .995 .001')
                    # Back the original, thin pad with a larger contact patch
                    # for the pen grip sleeve; leave exterior jaw collisions intact.
                    geom.attrib.update(size='.003 .012 .016', friction='1.7 .036 .002', condim='6',
                                       solref='.004 1', solimp='.995 .999 .001')
    wrist = arm.find(".//body[@name='fifth_Link']")
    # An explicit simulated fixture rigidly mounted on the wrist. Its tip is
    # deliberately not the legacy tool_tcp used by the teleoperation UI.
    y = -.17675 if grasped else -.168
    ET.SubElement(wrist, "site", name="push_center", pos=f"-.001 {y:.5f} -.116", size="0.001", rgba="0 0 0 0")
    tool = wrist
    origin = f'-.001 {y:.5f}'
    if grasped:
        tool = ET.SubElement(world, 'body', name='free_pen', pos='0 0 1')
        ET.SubElement(tool, 'freejoint', name='pen_free')
        origin = '0 0'
        ET.SubElement(tool, 'geom', name='pen_grip', type='box', pos='0 0 .006786', size='.016 .011 .014',
                      mass='.012', rgba='.30 .63 .93 1', group='2', contype='0', conaffinity='16')
        # Flat grip sleeve with shallow flanges, like a pen held in a clip.
        # The flanges limit roll of the long shaft against the outer jaw faces.
        for yy in (-.0145, .0145):
            ET.SubElement(tool, 'geom', name=f'pen_flange_{yy}', type='box', pos=f'0 {yy} .006786',
                          size='.019 .0012 .014', mass='.002', rgba='.24 .51 .79 1', group='2',
                          contype='0', conaffinity='16')
        stand = ET.SubElement(world, 'body', name='pen_stand', mocap='true', pos='0 0 -1')
        ET.SubElement(stand, 'geom', name='pen_support', type='box', size='.022 .022 .008',
                      rgba='.38 .49 .59 1', group='2', contype='32', conaffinity='8')
    ET.SubElement(tool, "geom", name="push_shaft", type="capsule", fromto=f"{origin} 0 {origin} -.108",
                   size="0.004", mass="0.016", rgba="0.12 0.19 0.28 1", group="2", contype="1" if not grasped else '0', conaffinity="6")
    ET.SubElement(tool, "geom", name="push_tip", type="sphere", size=str(TIP_RADIUS),
                   pos=f"{origin} -.116", mass="0.004", rgba="0.95 0.82 0.16 1",
                   group="2", contype="8", conaffinity="6" if not grasped else '38', friction="0.30 0.003 0.0002")
    ET.SubElement(world, "light", pos="-0.3 -0.7 1.2", dir="0.2 0.4 -1", diffuse="0.8 0.8 0.8")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .1", pos="0 0 -.012",
                  group="2", rgba="0.18 0.22 0.28 1", contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="workbench", type="box", size=".22 .20 .0175", pos="0 -.46 .1825",
                  group="2", rgba="0.74 0.77 0.79 1", contype="2", conaffinity="13",
                  friction="0.72 0.004 0.0002")
    for x in (-.19, .19):
        for y in (-.63, -.29):
            ET.SubElement(world, "geom", type="box", size=".014 .014 .0825", pos=_xyz((x, y, .0825)),
                          group="2", rgba="0.32 0.39 0.45 1", contype="0", conaffinity="0")
    block = ET.SubElement(world, "body", name="tee", pos=_xyz((*start_pose[:2], TABLE_Z + BLOCK_HALF_Z + .001)),
                           euler=_xyz((0, 0, start_pose[2])))
    ET.SubElement(block, "freejoint", name="tee_free")
    for i, (x, y, hx, hy) in enumerate(BLOCK_RECTS):
        ET.SubElement(block, "geom", name=f"tee_{i}", type="box", pos=_xyz((x, y, 0)),
                      size=_xyz((hx, hy, BLOCK_HALF_Z)), density="400", rgba="0.94 0.30 0.095 1",
                      group="2", contype="4", conaffinity="11", friction="0.46 0.001 0.0001")
    points = tuple(_footprint(goal_pose).exterior.coords)
    for start, end in zip(points, points[1:]):
        ET.SubElement(world, "geom", type="capsule", fromto=_xyz((*start, TABLE_Z + .0008, *end, TABLE_Z + .0008)),
                      size=".0012", group="2", rgba="0.08 0.63 0.29 1", contype="0", conaffinity="0")
    # The fixed base and its directly mounted rotating collar intentionally
    # overlap at the bearing. MuJoCo's parent filter does not exclude the weld
    # group attached to world, so make this one adjacent pair explicit.
    ET.SubElement(ET.SubElement(model, "contact"), "exclude", body1="base_link", body2="first_Link")
    actuators = ET.SubElement(model, "actuator")
    for index, name in enumerate(ARM_JOINT_NAMES, 1):
        joint = arm.find(f".//joint[@name='{name}']")
        lo, hi = map(float, joint.attrib["range"].split())
        qlo, qhi = ARM_SOFT_LIMITS[index]
        joint.set("range", _xyz((max(lo, qlo), min(hi, qhi))))
        joint.set("damping", ".12")
        joint.set("armature", ".018")
        torque = ARM_MAX_TORQUE[index]
        ET.SubElement(actuators, "position", name=f"servo_{index}", joint=name, kp="500", kv="24",
                      ctrllimited="true", ctrlrange=joint.get("range"), forcelimited="true",
                       forcerange=_xyz((-torque, torque)))
    if grasped:
        for name in (GRIPPER_JOINT, *GRIPPER_ROD_JOINTS, *GRIPPER_SLIDE_JOINTS):
            joint = arm.find(f".//joint[@name='{name}']")
            joint.attrib.update(armature='.0025' if name == GRIPPER_JOINT else '.0001',
                                damping='.055' if name == GRIPPER_JOINT else '.05')
        ET.SubElement(actuators, 'position', name='close_gripper', joint=GRIPPER_JOINT, kp='8', kv='.45',
                      forcelimited='true', forcerange='-.88 .88')
    return mj.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))


class Scene:
    def __init__(self, start_pose=START_POSE, goal_pose=GOAL_POSE, *, grasped=False):
        self.goal_pose = goal_pose
        self.grasped = grasped
        self.model = _model(start_pose, goal_pose, grasped=grasped)
        self.data = mj.MjData(self.model)
        self.ik_data = mj.MjData(self.model)
        joints = [self.model.joint(name).id for name in ARM_JOINT_NAMES]
        self.qidx = self.model.jnt_qposadr[joints]
        self.vidx = self.model.jnt_dofadr[joints]
        self.limits = self.model.jnt_range[joints]
        self.site = self.model.site("push_center").id
        self.tip = self.model.geom("push_tip").id
        self.tee = self.model.body("tee").id
        self.block_geoms = {self.model.geom(f"tee_{i}").id for i in range(len(BLOCK_RECTS))}
        self.arm_geoms = {i for i in range(self.model.ngeom) if
                          (self.model.geom(i).name.startswith("robot_") and self.model.geom_contype[i])
                          or self.model.geom(i).name == "push_shaft"}
        self.table = self.model.geom("workbench").id
        self.block_vel = self.model.joint("tee_free").dofadr[0]
        self.data.qpos[self.qidx] = REST  # initialize once before the rollout
        self.data.ctrl[:5] = REST
        mj.mj_forward(self.model, self.data)
        self.grip_steps = self.slip_peak_m = 0
        if grasped:
            self.pads = {self.model.geom(name).id for name in GRIPPER_PAD_GEOMS}
            self.pen = self.model.body('free_pen').id
            self.grip_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.pen
                               and self.model.geom(i).name.startswith(('pen_grip', 'pen_flange'))}
            self.wrist = self.model.body('fifth_Link').id
            self.support = self.model.body('pen_stand').mocapid[0]
            self.grip_ready = False

    def _tip_relative_to_wrist(self):
        d = self.data
        return (d.geom_xpos[self.tip] - d.xpos[self.wrist]) @ d.xmat[self.wrist].reshape(3, 3)

    def _pen_contact(self):
        touching = set()
        for c in self.data.contact:
            if c.dist <= 0 and self.grip_geoms.intersection((c.geom1, c.geom2)):
                touching.update((c.geom1, c.geom2))
        return self.pads <= touching

    def _track_grip(self):
        error = np.linalg.norm(self._tip_relative_to_wrist() - self.grip_reference)
        self.slip_peak_m = max(float(error), self.slip_peak_m)
        if not self._pen_contact() or error > .004:
            raise MotionError(f'pen grip lost or slipped ({error * 1000:.2f} mm): '
                              f'{(self._tip_relative_to_wrist() - self.grip_reference).round(4)}')
        self.grip_steps += 1

    def pick_pen(self, capture=None):
        """Close onto a free-standing pen on a small rest, then lift it by friction."""
        if not self.grasped or self.grip_ready:
            raise MotionError('pen pickup is only available once in the articulated scene')
        d = self.data
        pose = self._solve(np.array([-.115, -.550, .302]), d.qpos[self.qidx].copy())
        d.qpos[self.qidx] = pose  # initial arm placement before the rollout
        d.ctrl[:5] = pose
        mj.mj_forward(self.model, d)
        basis = d.xmat[self.wrist].reshape(3, 3)
        pen = d.joint('pen_free')
        pen.qpos[:3] = d.xpos[self.wrist] + basis @ [-.001, -.17675, 0.]
        pen.qpos[3:] = d.xquat[self.wrist]
        mj.mj_forward(self.model, d)
        d.mocap_pos[self.support] = d.geom_xpos[self.tip] - [0, 0, TIP_RADIUS + .008]
        nominal = np.array([-.001, -.17675, -.116])
        for i in range(420):
            d.ctrl[5] = min(1.71, max(0., i - 35) * .008)
            mj.mj_step(self.model, d)
            mj.mj_forward(self.model, d)
            if capture:
                capture(self, 'CLOSE JAWS', self._pen_contact())
        if not self._pen_contact():
            raise MotionError(f'no bilateral pen grip at closure; tip offset {(self._tip_relative_to_wrist() - nominal).round(4)}')
        self.grip_reference = self._tip_relative_to_wrist().copy()
        if np.linalg.norm(self.grip_reference - nominal) > .004:
            raise MotionError('pen seated outside nominal tool tolerance')
        self.grip_ready = True
        target = d.site_xpos[self.site].copy()
        for i in range(500):
            if i % 10 == 0:
                u = min(1., i / 380)
                pose = self._solve(target + [0, 0, .055 * u*u*(3-2*u)], pose)
                d.ctrl[:5] = pose
            mj.mj_step(self.model, d)
            mj.mj_forward(self.model, d)
            self._track_grip()
            if capture:
                capture(self, 'LIFT PEN', True)
        support = self.model.geom('pen_support').id
        if any(c.dist <= 0 and support in (c.geom1, c.geom2) for c in d.contact):
            raise MotionError('pen did not lift free of its support')
        d.mocap_pos[self.support, 2] = -1.  # remove the empty stand from the work area

    def _tip_kinematics(self, q):
        d = self.ik_data
        d.qpos[self.qidx] = q
        mj.mj_kinematics(self.model, d)
        mj.mj_comPos(self.model, d)
        p = d.site_xpos[self.site].copy()
        z = d.site_xmat[self.site].reshape(3, 3)[:, 2].copy()
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)
        mj.mj_jacSite(self.model, d, jp, jr, self.site)
        jz = np.cross(jr[:, self.vidx].T, z).T
        return p, z, np.vstack((jp[:, self.vidx], jz[:2]))

    def clear_camera(self, target, capture=None):
        d = self.data
        begin = d.site_xpos[self.site].copy()
        seed = d.qpos[self.qidx].copy()
        for tick in range(950):
            if tick % 10 == 0:
                u = min(1., tick / 800)
                seed = self._solve(begin + u*u*(3 - 2*u) * (np.asarray(target) - begin), seed)
                d.ctrl[:5] = seed
            mj.mj_step(self.model, d)
            mj.mj_forward(self.model, d)
            self._track_grip()
            contact, forbidden = self._contacts()
            if contact or forbidden:
                raise MotionError('unexpected contact while clearing camera')
            if capture:
                capture(self, 'CLEAR CAMERA', False)

    def audit_kinematics(self):
        kin = load_kinematics()
        tcp = self.model.body("tool_tcp").id
        errors = np.zeros(3)
        eps = 1e-6
        qcases = np.random.default_rng(73).uniform(self.limits[:, 0] * .75, self.limits[:, 1] * .75, (20, 5))
        for q in np.vstack((np.zeros(5), REST, qcases)):
            _, _, jac = self._tip_kinematics(q)
            expected = kin.forward_kinematics(np.degrees(q))
            errors[0] = max(errors[0], np.linalg.norm(self.ik_data.xpos[tcp] - expected[:3, 3]))
            errors[1] = max(errors[1], np.linalg.norm(self.ik_data.xmat[tcp].reshape(3, 3) - expected[:3, :3]))
            def point(x):
                p, z, _ = self._tip_kinematics(x)
                return np.r_[p, z[:2]]
            diff = np.column_stack([(point(q + v) - point(q - v)) / (2 * eps) for v in np.eye(5) * eps])
            errors[2] = max(errors[2], np.max(np.abs(diff - jac)))
        return dict(robot_hinges=len(self.qidx), fk_poses=len(qcases) + 2,
                    max_fk_position_error_m=errors[0], max_fk_rotation_matrix_error=errors[1],
                    max_tip_jacobian_error=errors[2])

    def _solve(self, target, seed):
        def evaluate(q):
            p, z, jac = self._tip_kinematics(q)
            error = np.r_[target - p, -z[:2]]
            distance = float(np.linalg.norm(error[:3]))
            return error, jac, (z[2] < 0, distance + .2 * (1 - z[2])), distance < .00012 and z[2] > .99999

        q = solve_dls(seed, (self.limits[:, 0] + .01, self.limits[:, 1] - .01),
                      evaluate, [1., 1., 1., .20, .20], damping=math.sqrt(1e-5),
                      iterations=45, max_step=.14, preserve_direction=True)
        error, _, _, reached = evaluate(q)
        if reached:
            return q
        raise MotionError(f"tip IK unreachable: {target.round(4)} (position error {np.linalg.norm(error[:3]):.4g} m)")

    def pose(self):
        d = self.data
        x, y = d.xpos[self.tee, :2]
        r = d.xmat[self.tee].reshape(3, 3)
        return float(x), float(y), math.atan2(r[1, 0], r[0, 0])

    def overlap(self):
        goal = _footprint(self.goal_pose)
        return float(_footprint(self.pose()).intersection(goal).area / goal.area)

    def _contacts(self):
        contact = False
        forbidden = []
        for sample in self.data.contact:
            if sample.dist > 0:
                continue
            first, second = int(sample.geom1), int(sample.geom2)
            pair = {first, second}
            if self.tip in pair and pair & self.block_geoms:
                contact = True
            elif self.grasped and pair & self.grip_geoms and pair & self.pads:
                continue
            elif pair & self.arm_geoms or self.tip in pair:
                forbidden.append((self.model.geom(first).name, self.model.geom(second).name))
        return contact, forbidden

    def step_push(self, spec, capture=None, *, prepare=False, observed_pose=None):
        """One bounded push; block position is never written during the rollout."""
        d = self.data
        if self.grasped and not self.grip_ready:
            raise MotionError('pen pickup must be confirmed before PushT')
        contact_steps = 0
        miss_before_contact = 0.0
        first_contact = None
        peak_push_tracking_error = 0.0
        max_joint_delta = 0.0
        peak_tracking_error = 0.0
        initial = np.array(self.pose())
        start_q = d.qpos[self.qidx].copy()
        previous_tip = self._tip_kinematics(start_q)[0]
        if capture:
            capture(self, "SETUP", False)

        def tick(phase, desired):
            nonlocal contact_steps, miss_before_contact, first_contact, max_joint_delta, peak_tracking_error, peak_push_tracking_error
            mj.mj_step(self.model, d)
            mj.mj_forward(self.model, d)
            if self.grasped:
                self._track_grip()
            contact, forbidden = self._contacts()
            if forbidden:
                raise MotionError(f"unintended contact during {phase}: {forbidden}")
            q = d.qpos[self.qidx]
            if np.any(q < self.limits[:, 0] - 1e-4) or np.any(q > self.limits[:, 1] + 1e-4):
                raise MotionError(f"joint limit exceeded during {phase}")
            max_joint_delta = max(max_joint_delta, float(np.max(np.abs(q - start_q))))
            if desired is not None:
                tracking_error = float(np.linalg.norm(d.site_xpos[self.site] - desired))
                peak_tracking_error = max(peak_tracking_error, tracking_error)
                if phase in ('LOWER', 'PUSH'):
                    peak_push_tracking_error = max(peak_push_tracking_error, tracking_error)
            if contact:
                contact_steps += 1
                if first_contact is None:
                    if phase != "PUSH":
                        raise MotionError(f"tip touched block during {phase}, before intended push")
                    first_contact = float(d.time)
            if first_contact is None:
                miss_before_contact = max(miss_before_contact, float(np.linalg.norm(np.array(self.pose()[:2]) - initial[:2])))
            if capture:
                capture(self, phase, contact)

        if prepare:
            for _ in range(150):
                tick("SETUP", None)
        pre = self.pose()
        initial_overlap = self.overlap()
        x, y, heading = pre if observed_pose is None else observed_pose
        c, s = math.cos(heading), math.sin(heading)
        r = np.array([[c, -s], [s, c]])
        edge = np.array([x, y]) + r @ spec.contact
        normal = math.radians(spec.outward_deg)
        outside = r @ [math.cos(normal), math.sin(normal)]
        ready = np.r_[edge + outside * (TIP_RADIUS + .008), TIP_Z]
        end = np.r_[edge + outside * (TIP_RADIUS - spec.distance), TIP_Z]
        if observed_pose is not None:
            ready[:2] += outside * .010
            if self.grasped:
                # Compensate the measured mounting offset of the free tool,
                # not the simulator's T-block pose. The wrist stays vertical.
                delta = d.geom_xpos[self.tip] - d.site_xpos[self.site]
                ready -= delta
                end -= delta
        high = ready + np.array([0., 0., .055])
        above_end = end + np.array([0., 0., .062])
        sequence = (("APPROACH ABOVE", high, .85), ("LOWER", ready, .68), ("PUSH", end, .80),
                     ("WITHDRAW UP", above_end, .65), ("SETTLE", above_end, .70))
        if observed_pose is not None:
            watch = np.r_[x, y - .145, TIP_Z + .095]
            sequence = (("APPROACH ABOVE", high, 1.20), ("LOWER", ready, .84), ("PUSH", end, 1.00),
                        ("WITHDRAW UP", above_end, .75),
                        ("CLEAR CAMERA", watch, 1.60), ("SETTLE", watch, .72))
        q = start_q
        for phase, target, duration in sequence:
            begin = previous_tip.copy()
            n = max(1, math.ceil(duration / .020))
            for i in range(1, n + 1):
                u = i / n
                target_now = begin + (u * u * (3 - 2 * u)) * (target - begin)
                q = self._solve(target_now, q)
                d.ctrl[:5] = q
                for _ in range(10):
                    tick(phase, target_now)
            previous_tip = target
        post = self.pose()
        coverage = self.overlap()
        settled = not self._contacts()[0] and np.linalg.norm(d.qvel[self.block_vel:self.block_vel + 6]) < .02
        tracking_ok = (peak_tracking_error <= .014 if observed_pose is None else
                       peak_push_tracking_error <= .014 and peak_tracking_error <= .024)
        if contact_steps == 0 or not settled or not tracking_ok:
            raise MotionError(f"missing contact, withdrawal, or tracking: {contact_steps=}, {settled=}, {peak_tracking_error=}")
        return dict(formal_pushes=1, initial_overlap=initial_overlap, final_overlap=coverage,
                    success=bool(settled and coverage >= GOAL_THRESHOLD), tip_contact_steps=contact_steps,
                    unintended_contact_steps=0, precontact_displacement_m=miss_before_contact,
                    first_contact_s=first_contact, block_translation_m=math.dist(pre[:2], post[:2]),
                    block_rotation_deg=math.degrees(math.remainder(post[2] - pre[2], math.tau)),
                    max_joint_motion_rad=max_joint_delta, peak_tip_tracking_error_m=peak_tracking_error,
                    peak_contact_phase_tracking_error_m=peak_push_tracking_error,
                    withdrawn_and_settled=bool(settled), simulation_seconds=float(d.time),
                    initial_pose=pre, final_pose=post)

    def demo(self, capture=None):
        return self.step_push(PushSpec(), capture, prepare=True)

    def align(self, capture=None):
        steps = []
        for index, action in enumerate(ALIGNMENT, 1):
            def capture_step(scene, phase, contact):
                capture(scene, f"{index}/{len(ALIGNMENT)}  {phase}", contact)

            step = self.step_push(action, capture_step if capture else None, prepare=index == 1)
            steps.append(step)
            if step["success"]:
                break
        before, after = steps[0]["initial_pose"], steps[-1]["final_pose"]
        return {**steps[-1], "initial_overlap": steps[0]["initial_overlap"], "initial_pose": before,
                "formal_pushes": len(steps), "tip_contact_steps": sum(step["tip_contact_steps"] for step in steps),
                "max_joint_motion_rad": max(step["max_joint_motion_rad"] for step in steps),
                "peak_tip_tracking_error_m": max(step["peak_tip_tracking_error_m"] for step in steps),
                "precontact_displacement_m": max(step["precontact_displacement_m"] for step in steps),
                "first_contact_s": steps[0]["first_contact_s"], "block_translation_m": math.dist(before[:2], after[:2]),
                "block_rotation_deg": math.degrees(math.remainder(after[2] - before[2], math.tau)), "steps": steps}


class Recorder:
    WIDTH = 1280
    HEIGHT = 524
    FPS = 25

    @staticmethod
    def _camera(lookat, distance, azimuth, elevation):
        camera = mj.MjvCamera()
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        return camera

    def __init__(self, scene, path):
        import cv2

        self.cv2 = cv2
        self.renderer = mj.Renderer(scene.model, height=480, width=640)
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0  # original meshes visible, duplicate collision hulls hidden
        self.side = self._camera([0., -.30, .225], .98, 142, -24)
        self.overhead = self._camera([.0, -.435, .20], .49, 90, -89.9)
        self.next_s = 0.0
        self.last = None
        self.encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{self.WIDTH}x{self.HEIGHT}", "-framerate", str(self.FPS), "-i", "-",
            "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def capture(self, scene, phase, contact):
        now = scene.data.time
        if now + 1e-8 < self.next_s:
            return
        self.next_s += 1.0 / self.FPS
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (15, 23, 33), dtype=np.uint8)
        for i, camera in enumerate((self.side, self.overhead)):
            self.renderer.update_scene(scene.data, camera, self.options)
            canvas[44:, i * 640:(i + 1) * 640, :] = self.renderer.render()
        cv = self.cv2
        cv.putText(canvas, f"DeepArm / 3D MuJoCo  |  {phase}", (14, 28), cv.FONT_HERSHEY_SIMPLEX,
                   .61, (226, 236, 247), 1, cv.LINE_AA)
        cv.putText(canvas, f"TOP VIEW  |  overlap {scene.overlap():.2%}  |  contact: {'YES' if contact else 'no'}",
                   (657, 28), cv.FONT_HERSHEY_SIMPLEX, .60, (226, 236, 247), 1, cv.LINE_AA)
        self.last = canvas.tobytes()
        self.encoder.stdin.write(self.last)

    def close(self, hold=False):
        try:
            if hold and self.last:
                for _ in range(self.FPS):
                    self.encoder.stdin.write(self.last)
        finally:
            try:
                self.encoder.stdin.close()
                if self.encoder.wait() != 0:
                    raise RuntimeError("FFmpeg could not encode the recording")
            finally:
                self.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="write a side-by-side MP4")
    parser.add_argument("--report", type=Path, help="write measured evidence as JSON")
    parser.add_argument("--single-push", action="store_true", help="only run the first contact check")
    args = parser.parse_args()
    scene = Scene()
    audit = scene.audit_kinematics()
    record = Recorder(scene, args.video) if args.video else None
    complete = False
    try:
        run = scene.demo if args.single_push else scene.align
        result = {"kinematics": audit, **run(record.capture if record else None)}
        complete = True
    finally:
        if record:
            record.close(hold=complete)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if args.single_push or result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
