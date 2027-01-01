"""URDF-backed six-channel simulation, using MuJoCo for dynamics and feedback."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

from .kinematics import ARM_JOINT_NAMES, GRIPPER_JOINT, GRIPPER_ROD_JOINTS, GRIPPER_SLIDE_JOINTS, URDF_PATH
from .protocol import ARM_MOTOR_LIMITS
from .sim_arm import AMBIENT_TEMP, PHYSICS_DT, SIM_TORQUE_LIMIT, SimArm

GRIPPER_PAD_GEOMS = ("gripper_left_pad", "gripper_right_pad")
GRIPPER_MAX_MOTOR_TORQUE_NM = .88


def gripper_linkage_pose(angle):
    """Planar crank geometry (matching the URDF) for consistent initialization."""
    radius, phase, length = .0295, .55, .059

    def endpoint(theta):
        return radius * math.cos(theta) + math.sqrt(length**2 - (radius * math.sin(theta))**2)

    travel = endpoint(phase) - endpoint(phase + angle)
    rod = math.asin(radius * math.sin(phase) / length) - angle - math.asin(radius * math.sin(phase + angle) / length)
    return {GRIPPER_JOINT: angle, **dict.fromkeys(GRIPPER_SLIDE_JOINTS, travel), **dict.fromkeys(GRIPPER_ROD_JOINTS, rod)}


def set_gripper_pose(data, motor_rad, velocity=0.):
    """Initialize the closed chain; forward dynamics never writes these joints directly."""
    lo, hi = ARM_MOTOR_LIMITS[6]
    angle = min(hi, max(lo, motor_rad))
    before = gripper_linkage_pose(angle - 1e-6) if velocity else None
    after = gripper_linkage_pose(angle + 1e-6) if velocity else None
    for name, value in gripper_linkage_pose(angle).items():
        joint = data.joint(name)
        joint.qpos[0] = value
        joint.qvel[0] = (after[name] - before[name]) / 2e-6 * velocity if velocity else 0.


class MujocoGravityCompensator:
    """Use simulated body gravity compensation instead of motor-side feedforward."""

    available = True

    def __init__(self, ratio=1.):
        self.set_ratio(ratio)

    def set_ratio(self, ratio):
        ratio = float(ratio)
        if not math.isfinite(ratio) or ratio < 0.:
            raise ValueError("Invalid simulation gravity compensation ratio")
        self.ratio = ratio

    def reset_smoothing(self):
        pass  # Native simulation has no encoder filter to reset.

    def make_provider(self, arm):
        if not isinstance(arm, MujocoArm):
            raise ValueError("Native gravity compensation requires MuJoCo")
        return self

    def compute_all(self, _positions):
        return {}  # MuJoCo applies the compensation to the bodies, not to the motors.


def load_urdf_mjcf(*, fixture_urdf=None):
    """Compile this repository's URDF and preserve fixed frames and visual meshes."""
    import mujoco as mj

    path = Path(URDF_PATH)
    urdf = ET.parse(path).getroot()
    if fixture_urdf is not None:
        fixture_urdf(urdf)
    ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler", strippath="false",
                  discardvisual="false", fusestatic="false")
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", str(path.parent / mesh.attrib["filename"]))
    spec = mj.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    spec.compile()
    root = ET.fromstring(spec.to_xml())
    # URDF is a tree: close each rod/slider pin joint in MuJoCo.
    if urdf.find(f"joint[@name='{GRIPPER_JOINT}']") is not None:
        equality = ET.SubElement(root, "equality")
        for side, sign in (("left", -1), ("right", 1)):
            rod = root.find(f".//body[@name='gripper_{side}_rod']")
            finger = root.find(f".//body[@name='gripper_{side}_finger']")
            rod_pin, slide_pin = f"{side}_rod_end", f"{side}_slide_pin"
            ET.SubElement(rod, "site", name=rod_pin, pos=".059 0 0", size=".0015", rgba=".85 .7 .32 1")
            ET.SubElement(finger, "site", name=slide_pin, pos=f"{sign * .08209897745772947} 0 .0465",
                          size=".0015", rgba=".85 .7 .32 1")
            ET.SubElement(equality, "connect", name=f"{side}_rod_pin", site1=rod_pin, site2=slide_pin,
                          solref=".004 1", solimp=".999 .9999 .001")
    return root


def _model(scene_setup=None):
    import mujoco as mj

    root = load_urdf_mjcf()
    ET.SubElement(root, "option", timestep=str(PHYSICS_DT), integrator="implicitfast")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="720", offheight="540")
    ET.SubElement(visual, "headlight", ambient="0.40 0.40 0.40", diffuse="0.72 0.72 0.72")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="-0.3 -0.7 1.2", dir="0.2 0.2 -1")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -.03", size="2 2 .1",
                  rgba="0.24 0.29 0.34 1", contype="2", conaffinity="0")
    for body in world.iter("body"):
        joint = body.find("joint")
        if joint is not None:
            body.set("gravcomp", "1")
            joint.set("armature", ".025" if joint.get("type") == "slide" else ".018")
            joint.set("damping", "2.0" if joint.get("type") == "slide" else ".12")
            if joint.get("name") == GRIPPER_JOINT:
                joint.set("armature", ".0025")
                joint.set("damping", ".055")
            elif joint.get("name") in GRIPPER_ROD_JOINTS:
                joint.set("armature", ".000025")
                joint.set("damping", ".004")
        for geom in body.findall("geom"):
            if geom.get("contype") != "0":
                geom.set("contype", "1")
                geom.set("conaffinity", "3")
                if geom.get("name") in GRIPPER_PAD_GEOMS:
                    geom.set("friction", "1.1 .006 .0002")
                    geom.set("condim", "4")
                    geom.set("priority", "1")
                    # The default soft contact allowed millimetres of penetration
                    # at a thin jaw; the tilted workpiece could then leave a pad.
                    geom.set("solref", ".005 1")
                    geom.set("solimp", ".98 .995 .001")
    ET.SubElement(ET.SubElement(root, "contact"), "exclude", body1="base_link", body2="first_Link")
    if scene_setup is not None:
        scene_setup(world)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class MujocoArm(SimArm):
    engine = "mujoco"

    def __init__(self, limits, loop_hz=100.0, *, stepped=False, motor_mapping=None,
                 reference_acceleration=None, scene_setup=None):
        import mujoco as mj

        self._mj = mj
        self.model = _model(scene_setup)
        self.data = mj.MjData(self.model)
        self._default_gravity_comp = self.model.body_gravcomp.copy()
        self._arm_comp_bodies = [int(self.model.jnt_bodyid[self.model.joint(name).id])
                                 for name in ARM_JOINT_NAMES]
        self.frame_callback = None
        self._remainder = 0.0
        mapping = motor_mapping or {}
        self._channels = {}
        self._joint_ranges = {}
        model_limits = []
        for limit in limits:
            mid = limit.mid
            if not 1 <= mid <= 6:
                raise ValueError(f"No MuJoCo joint for ID{mid}")
            joint = self.model.joint(GRIPPER_JOINT if mid == 6 else ARM_JOINT_NAMES[mid - 1]).id
            scale, offset = (1., 0.) if mid == 6 else mapping.get(mid, (1., 0.))
            if not math.isfinite(offset) or (mid != 6 and scale not in (-1., 1.)):
                raise ValueError(f"Invalid motor/model mapping for ID{mid}")
            lo, hi = sorted(float(bound) / scale + offset for bound in self.model.jnt_range[joint])
            self._joint_ranges[mid] = (joint, lo, hi)
            physical = replace(limit, pos_min=max(lo, limit.pos_min), pos_max=min(hi, limit.pos_max))
            if physical.pos_min >= physical.pos_max:
                raise ValueError(f"Empty model and control limit intersection for ID{mid}")
            self.model.jnt_range[joint] = sorted((scale * (physical.pos_min - offset),
                                                  scale * (physical.pos_max - offset)))
            q, v = int(self.model.jnt_qposadr[joint]), int(self.model.jnt_dofadr[joint])
            self._channels[mid] = (q, v, scale, offset)
            model_limits.append(physical)
        super().__init__(model_limits, loop_hz, stepped=stepped, reference_acceleration=reference_acceleration)
        for limit in model_limits:
            offset = self._channels[limit.mid][3]
            self.preset(limit.mid, min(limit.pos_max, max(limit.pos_min, offset)))

    def set_joint_window(self, mid, lo, hi):
        return self.set_joint_windows({mid: (lo, hi)})

    def set_joint_windows(self, windows):
        """Validate the complete change before updating control and model stops."""
        with self._lock:
            batch = []
            for mid, (lo, hi) in windows.items():
                joint, physical_lo, physical_hi = self._joint_ranges[mid]
                lo, hi = max(lo, physical_lo), min(hi, physical_hi)
                limit = self.limiter.limit_of(mid)
                if not (limit.relative_window and lo < hi):
                    return False
                batch.append((mid, joint, limit, lo, hi))
            for mid, joint, limit, lo, hi in batch:
                limit.pos_min, limit.pos_max = lo, hi
                _, _, scale, offset = self._channels[mid]
                self.model.jnt_range[joint] = sorted((scale * (lo - offset), scale * (hi - offset)))
                last = self.limiter.last_command(mid)
                if last is not None and not lo <= last <= hi:
                    self.limiter.commit(mid, min(hi, max(lo, self._q[mid])))
        return True

    def preset(self, mid, pos, vel=0.0):
        """Set model state for initialization and offline fixtures."""
        q, v, scale, offset = self._channels[int(mid)]
        with self._lock:
            self._q[mid], self._qd[mid] = float(pos), float(vel)
            self.data.qpos[q] = scale * (pos - offset)
            self.data.qvel[v] = scale * vel
            if mid == 6:
                set_gripper_pose(self.data, pos, vel)
            self._mj.mj_forward(self.model, self.data)

    def gripper_joints(self):
        with self._lock:
            return {name: float(self.data.joint(name).qpos[0])
                    for name in (GRIPPER_JOINT, *GRIPPER_SLIDE_JOINTS, *GRIPPER_ROD_JOINTS)}

    def emergency_stop(self, verbose=True):
        super().emergency_stop(verbose)
        with self._lock:
            self.data.qvel[:] = 0.0
            self.data.qfrc_applied[:] = 0.0
            self._mj.mj_forward(self.model, self.data)

    def camera_view(self):
        """A fixed viewer angle shared by snapshot and continuous recording."""
        camera = self._mj.MjvCamera()
        camera.lookat[:] = [0., -.17, .25]
        camera.distance = 1.14
        camera.azimuth = 135
        camera.elevation = -23
        options = self._mj.MjvOption()
        options.geomgroup[0] = 0  # Hide duplicate collision meshes.
        return camera, options

    def render_rgb(self):
        with self._lock, self._mj.Renderer(self.model, height=480, width=640) as renderer:
            camera, options = self.camera_view()
            renderer.update_scene(self.data, camera, options)
            return renderer.render().copy()

    def _integrate_batch(self, commands, dt):
        # Use one gravity compensation source. Web teaching supplies its own
        # feedforward, so do not apply the model's built-in arm compensation too.
        bodies = self._arm_comp_bodies
        provider = self._torque_provider
        if isinstance(provider, MujocoGravityCompensator):
            self.model.body_gravcomp[bodies] = self._default_gravity_comp[bodies] * provider.ratio
        else:
            self.model.body_gravcomp[bodies] = 0. if provider is not None else self._default_gravity_comp[bodies]
        total = self._remainder + min(max(0., dt), .05)
        steps = int((total + 1e-12) / self.model.opt.timestep)
        self._remainder = total - steps * self.model.opt.timestep
        for _ in range(steps):
            self.data.qfrc_applied[:] = 0.
            for mid, cmd in commands.items():
                q, v, scale, offset = self._channels[mid]
                position = self.data.qpos[q] / scale + offset
                velocity = self.data.qvel[v] / scale
                kd = cmd["kd"]
                if mid == 6:
                    # Velocity feedback is an explicit force. On the light rotor,
                    # large arm gains can reverse velocity on each physics tick.
                    # The reflected inertia is at least the rotor armature.
                    kd = min(kd, .8 * self.model.dof_armature[v] / self.model.opt.timestep)
                tau = cmd["kp"] * (cmd["pos"] - position) + kd * (cmd["vel"] - velocity) + cmd["torque"]
                # ID6 torque is applied only to the rotor; the linkage and
                # contact forces are solved together with the two passive slides.
                bound = GRIPPER_MAX_MOTOR_TORQUE_NM if mid == 6 else SIM_TORQUE_LIMIT
                self._tau[mid] = min(max(tau, -bound), bound) if self._enabled else 0.
                self.data.qfrc_applied[v] = self._tau[mid] * scale
            self._mj.mj_step(self.model, self.data)
        if steps:
            self._mj.mj_forward(self.model, self.data)
            if self.frame_callback is not None:
                self.frame_callback(float(self.data.time), self.data.qpos.copy())
        for mid, (q, v, scale, offset) in self._channels.items():
            self._q[mid] = float(self.data.qpos[q] / scale + offset)
            self._qd[mid] = float(self.data.qvel[v] / scale)
            heat = .02 * (self._tau[mid] / SIM_TORQUE_LIMIT) ** 2
            cool = .01 * (self._temp[mid] - AMBIENT_TEMP)
            self._temp[mid] = min(90., max(AMBIENT_TEMP, self._temp[mid] + (heat - cool) * dt))


def create_sim_arm(limits, loop_hz=100.0, *, stepped=False, engine=None, motor_mapping=None,
                   reference_acceleration=None, scene_setup=None):
    engine = engine or os.getenv("DEEPARM_SIM_ENGINE", "mujoco")
    if engine == "lightweight":
        if scene_setup is not None:
            raise ValueError('This scene requires MuJoCo')
        return SimArm(limits, loop_hz, stepped=stepped)
    if engine != "mujoco":
        raise ValueError(f"Unknown simulation engine: {engine}")
    return MujocoArm(limits, loop_hz, stepped=stepped, motor_mapping=motor_mapping,
                     reference_acceleration=reference_acceleration, scene_setup=scene_setup)
