"""Five repeatable, image-driven PushT trials on the DeepArm MuJoCo arm."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .pusht_mujoco import MotionError, PushSpec, Scene
from .pusht_rules import choose_push, fit_tee, silhouette_overlap

CASES = (
    ('01 / Diagonal transfer', (-.058, -.429, -.20), (.039, -.376, .30)),
    ('02 / Clockwise reorientation', (.063, -.360, 1.12), (-.037, -.436, .13)),
    ('03 / Counter-clockwise turn', (-.072, -.408, -.92), (.016, -.383, .32)),
    ('04 / Far-to-near transfer', (.073, -.463, -.36), (-.023, -.345, .47)),
    ('05 / Offset and reverse yaw', (.036, -.343, .75), (-.056, -.434, -.43)),
)


def camera(lookat, distance, azimuth, elevation, *, ortho=False):
    cam = mj.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation, cam.orthographic = distance, azimuth, elevation, int(ortho)
    return cam


class CameraObserver:
    def __init__(self, scene):
        self.render = mj.Renderer(scene.model, height=512, width=640)
        self.camera = 'table_observer'
        self.options = mj.MjvOption()
        self.options.geomgroup[0] = 0
        # The fixed orthographic camera's metric calibration is obtained
        # from its frustum, not from the object position or goal.
        self.render.update_scene(scene.data, self.camera, self.options)
        view = self.render.scene.camera[0]
        right = np.cross(view.forward, view.up)[:2].copy()
        up = view.up[:2].copy()
        origin = scene.model.cam_pos[scene.model.camera(self.camera).id, :2].copy()
        scale = (view.frustum_top - view.frustum_bottom) / 512

        def unproject(x, y):
            return origin + scale * ((x + .5 - 320)[:, None] * right + (256 - .5 - y)[:, None] * up)

        self.unproject = unproject

    def observe(self, scene):
        self.render.update_scene(scene.data, self.camera, self.options)
        return fit_tee(self.render.render(), self.unproject)

    def close(self):
        self.render.close()


def run_case(index, max_pushes, recorder=None):
    label, start, goal = CASES[index]
    scene = Scene(start, goal, grasped=True)
    obs = CameraObserver(scene)
    steps, errors, blocked = [], [], set()
    try:
        initial = scene.overlap()
        if recorder:
            recorder.start(scene, label)
        scene.pick_pen((lambda s, phase, contact: recorder.capture(s, phase, contact, 0)) if recorder else None)
        pose = obs.observe(scene)
        reason = 'push budget'
        for step in range(max_pushes):
            if silhouette_overlap(pose, goal) >= .994:
                reason = 'camera overlap threshold'
                break
            decision = choose_push(pose, goal, blocked)
            if decision is None:
                reason = 'no improving rule action'
                break
            key, contact, outward, travel = decision
            spec = PushSpec(contact, outward, travel)
            # A failed physical approach ends the episode; there is no rewind
            # or counterfactual rollout available to the planner.
            try:
                event = scene.step_push(spec, (lambda s, p, touch: recorder.capture(s, p, touch, step + 1))
                                        if recorder else None, observed_pose=pose)
            except MotionError as exc:
                reason = str(exc)
                errors.append(reason)
                break
            try:
                fresh = obs.observe(scene)
            except ValueError as exc:
                # When the tool or wrist obscures the block, move to the
                # calibrated inspection pose before asking for another image.
                try:
                    scene.clear_camera((-.13, -.565, .305),
                        (lambda s, p, touch: recorder.capture(s, p, touch, step + 1)) if recorder else None)
                    fresh = obs.observe(scene)
                except (ValueError, MotionError):
                    steps.append({'rule': list(key), 'observation_before': pose, **event})
                    reason = str(exc)
                    errors.append(reason)
                    break
            measured = scene.pose()  # evaluation only
            errors.append([math.dist(fresh[:2], measured[:2]),
                           abs(math.remainder(fresh[2] - measured[2], math.tau))])
            steps.append({'rule': list(key), 'observation_before': pose, 'observation_after': fresh, **event})
            if math.dist(pose[:2], fresh[:2]) < .0003 and abs(math.remainder(pose[2]-fresh[2], math.tau)) < .008:
                blocked.add(key)
            else:
                blocked.clear()
            pose = fresh
        final = scene.overlap()
        result = {'case': label, 'start_pose': start, 'goal_pose': goal, 'initial_overlap': initial,
                  'final_overlap': final, 'passed_95': final >= .95 and len(steps) > 0 and not isinstance(errors[-1], str),
                  'passed_99': final >= .99 and len(steps) > 0 and not isinstance(errors[-1], str),
                  'simulation_seconds': float(scene.data.time), 'camera_final_overlap': silhouette_overlap(pose, goal),
                  'bilateral_pen_contact_ticks': scene.grip_steps, 'pen_tip_peak_slip_mm': 1000 * scene.slip_peak_m,
                  'completed_pushes': len(steps), 'stop_reason': reason, 'steps': steps, 'observation_errors': errors}
        if recorder:
            recorder.finish(scene, result)
        return result
    finally:
        obs.close()
        if recorder:
            recorder.end_case()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, choices=range(1, 6))
    parser.add_argument('--max-pushes', type=int, default=20)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--gif', type=Path, help='join measured frames from the selected scenes into one GIF')
    args = parser.parse_args()
    if args.max_pushes < 1:
        parser.error('--max-pushes must be positive')
    indices = [args.case - 1] if args.case else range(5)
    recorder = None
    if args.gif:
        from .pusht_recording import FiveSceneRecorder

        recorder = FiveSceneRecorder(len(indices))
    results = [run_case(i, args.max_pushes, recorder) for i in indices]
    if recorder:
        recorder.save(args.gif, results)
    if args.report:
        args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for result in results:
        print({k: v for k, v in result.items() if k not in {'steps', 'observation_errors'}})


if __name__ == '__main__':
    main()
