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
from .kinematics import ARM_JOINT_NAMES, URDF_PATH, load_kinematics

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


def _model():
    path = Path(URDF_PATH)
    urdf = ET.parse(path).getroot()
    ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler", strippath="false",
                  discardvisual="false", fusestatic="false")
    for mesh in urdf.iter("mesh"):
        mesh.set("filename", str(path.parent / mesh.attrib["filename"]))
    spec = mj.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    spec.compile()
    model = ET.fromstring(spec.to_xml())
    ET.SubElement(model, "option", timestep=str(DT), integrator="implicitfast", iterations="60")
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "global", offwidth="720", offheight="540")
    ET.SubElement(visual, "headlight", ambient="0.40 0.40 0.40", diffuse="0.72 0.72 0.72")
    world = model.find("worldbody")
    arm = world.find("body")
    for link in arm.iter("body"):
        if link.find("joint") is not None:
            link.set("gravcomp", "1")
        for index, geom in enumerate(link.findall("geom")):
            geom.set("name", f"robot_{link.get('name')}_{index}")
            if geom.get("contype") != "0":
                geom.set("contype", "1")
                geom.set("conaffinity", "7")
    wrist = arm.find(".//body[@name='fifth_Link']")
    # An explicit simulated fixture held by the fixed jaw geometry. Its tip is
    # deliberately not the legacy tool_tcp used by the teleoperation UI.
    ET.SubElement(wrist, "geom", name="push_shaft", type="capsule", fromto="-0.001 -0.168 0 -0.001 -0.168 -0.108",
                  size="0.004", mass="0.016", rgba="0.12 0.19 0.28 1", group="2", contype="1", conaffinity="6")
    ET.SubElement(wrist, "geom", name="push_tip", type="sphere", size=str(TIP_RADIUS),
                  pos="-0.001 -0.168 -0.116", mass="0.004", rgba="0.95 0.82 0.16 1",
                  group="2", contype="8", conaffinity="6", friction="0.30 0.003 0.0002")
    ET.SubElement(wrist, "site", name="push_center", pos="-0.001 -0.168 -0.116", size="0.001", rgba="0 0 0 0")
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
    block = ET.SubElement(world, "body", name="tee", pos=_xyz((*START_POSE[:2], TABLE_Z + BLOCK_HALF_Z + .001)),
                          euler=_xyz((0, 0, START_POSE[2])))
    ET.SubElement(block, "freejoint", name="tee_free")
    for i, (x, y, hx, hy) in enumerate(BLOCK_RECTS):
        ET.SubElement(block, "geom", name=f"tee_{i}", type="box", pos=_xyz((x, y, 0)),
                      size=_xyz((hx, hy, BLOCK_HALF_Z)), density="400", rgba="0.94 0.30 0.095 1",
                      group="2", contype="4", conaffinity="11", friction="0.46 0.001 0.0001")
    points = tuple(_footprint(GOAL_POSE).exterior.coords)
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
    return mj.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))


class Scene:
    def __init__(self):
        self.model = _model()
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
        self.data.ctrl[:] = REST
        mj.mj_forward(self.model, self.data)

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
        q = np.asarray(seed, dtype=float).copy()
        weight = np.array([1., 1., 1., .20, .20])
        for _ in range(45):
            p, z, jac = self._tip_kinematics(q)
            error = np.r_[target - p, -z[:2]]
            if np.linalg.norm(error[:3]) < .00012 and z[2] > .99999:
                return q
            a = jac * weight[:, None]
            dq = a.T @ np.linalg.solve(a @ a.T + 1e-5 * np.eye(5), error * weight)
            q += dq * min(1., .14 / max(float(np.max(np.abs(dq))), 1e-9))
            q = np.clip(q, self.limits[:, 0] + .01, self.limits[:, 1] - .01)
        raise MotionError(f"tip IK unreachable: {target.round(4)} (position error {np.linalg.norm(error[:3]):.4g} m)")

    def pose(self):
        d = self.data
        x, y = d.xpos[self.tee, :2]
        r = d.xmat[self.tee].reshape(3, 3)
        return float(x), float(y), math.atan2(r[1, 0], r[0, 0])

    def overlap(self):
        goal = _footprint(GOAL_POSE)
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
            elif pair & self.arm_geoms or self.tip in pair:
                forbidden.append((self.model.geom(first).name, self.model.geom(second).name))
        return contact, forbidden

    def step_push(self, spec, capture=None, *, prepare=False):
        """One bounded push; block position is never written during the rollout."""
        d = self.data
        contact_steps = 0
        miss_before_contact = 0.0
        first_contact = None
        max_joint_delta = 0.0
        peak_tracking_error = 0.0
        initial = np.array(self.pose())
        start_q = d.qpos[self.qidx].copy()
        previous_tip = self._tip_kinematics(start_q)[0]
        if capture:
            capture(self, "SETUP", False)

        def tick(phase, desired):
            nonlocal contact_steps, miss_before_contact, first_contact, max_joint_delta, peak_tracking_error
            mj.mj_step(self.model, d)
            mj.mj_forward(self.model, d)
            contact, forbidden = self._contacts()
            if forbidden:
                raise MotionError(f"unintended contact during {phase}: {forbidden}")
            q = d.qpos[self.qidx]
            if np.any(q < self.limits[:, 0] - 1e-4) or np.any(q > self.limits[:, 1] + 1e-4):
                raise MotionError(f"joint limit exceeded during {phase}")
            max_joint_delta = max(max_joint_delta, float(np.max(np.abs(q - start_q))))
            if desired is not None:
                peak_tracking_error = max(peak_tracking_error, float(np.linalg.norm(d.site_xpos[self.site] - desired)))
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
        c, s = math.cos(pre[2]), math.sin(pre[2])
        r = np.array([[c, -s], [s, c]])
        edge = np.array(pre[:2]) + r @ spec.contact
        normal = math.radians(spec.outward_deg)
        outside = r @ [math.cos(normal), math.sin(normal)]
        ready = np.r_[edge + outside * (TIP_RADIUS + .008), TIP_Z]
        end = np.r_[edge + outside * (TIP_RADIUS - spec.distance), TIP_Z]
        high = ready + np.array([0., 0., .055])
        above_end = end + np.array([0., 0., .062])
        sequence = (("APPROACH ABOVE", high, .85), ("LOWER", ready, .68), ("PUSH", end, .80),
                    ("WITHDRAW UP", above_end, .65), ("SETTLE", above_end, .70))
        q = start_q
        for phase, target, duration in sequence:
            begin = previous_tip.copy()
            n = max(1, math.ceil(duration / .020))
            for i in range(1, n + 1):
                u = i / n
                target_now = begin + (u * u * (3 - 2 * u)) * (target - begin)
                q = self._solve(target_now, q)
                d.ctrl[:] = q
                for _ in range(10):
                    tick(phase, target_now)
            previous_tip = target
        post = self.pose()
        coverage = self.overlap()
        settled = not self._contacts()[0] and np.linalg.norm(d.qvel[self.block_vel:self.block_vel + 6]) < .02
        if contact_steps == 0 or not settled or peak_tracking_error > .014:
            raise MotionError(f"missing contact, withdrawal, or tracking: {contact_steps=}, {settled=}, {peak_tracking_error=}")
        return dict(formal_pushes=1, initial_overlap=initial_overlap, final_overlap=coverage,
                    success=bool(settled and coverage >= GOAL_THRESHOLD), tip_contact_steps=contact_steps,
                    unintended_contact_steps=0, precontact_displacement_m=miss_before_contact,
                    first_contact_s=first_contact, block_translation_m=math.dist(pre[:2], post[:2]),
                    block_rotation_deg=math.degrees(math.remainder(post[2] - pre[2], math.tau)),
                    max_joint_motion_rad=max_joint_delta, peak_tip_tracking_error_m=peak_tracking_error,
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
