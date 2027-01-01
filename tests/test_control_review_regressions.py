import asyncio
import importlib.util
import json
import math
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from arm_control.arm import Arm, ArmError
from arm_control.protocol import CommType, arm_params_map, uint_to_float
from arm_control.safety import JointLimit
from arm_control.selftest_offline import MockTransport
from arm_control.sim_arm import SimArm


class StopRegressionTests(unittest.TestCase):
    def test_delayed_control_calculation_cannot_write_after_emergency_stop(self):
        params = arm_params_map()
        link = MockTransport({1: 0.}, params)
        arm = Arm(link, [JointLimit(1)], params)
        self.addCleanup(arm.disable)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def provider(*_):
            entered.set()
            release.wait(5)
            return 0.

        arm.set_torque_provider(provider)
        arm.enable(settle=0, verbose=False)
        self.assertTrue(entered.wait(1))
        worker = arm._thread
        arm.emergency_stop(verbose=False)
        count = len(link.mit_frames)
        release.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(link.mit_frames), count)

    def test_partial_disable_cannot_stop_the_whole_control_loop(self):
        params = arm_params_map()
        link = MockTransport({1: 0., 2: 0.}, params)
        arm = Arm(link, [JointLimit(1), JointLimit(2)], params)
        self.addCleanup(arm.disable)
        arm.enable(settle=0, verbose=False)
        with self.assertRaises(ArmError):
            arm.disable([1])
        self.assertTrue(arm.is_running)
        self.assertFalse(any(frame['comm_type'] == CommType.DISABLE for frame in link.sent))

    def test_measured_hold_discards_stale_inflight_motion_calculation(self):
        params = arm_params_map()
        link = MockTransport({1: 0.}, params)
        arm = Arm(link, [JointLimit(1, max_vel=1.)], params)
        self.addCleanup(arm.disable)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        arm.enable(settle=.04, verbose=False)
        arm.set_target(1, .25)

        def provider(*_):
            entered.set()
            release.wait(2)
            return 0.

        arm.set_torque_provider(provider)
        self.assertTrue(entered.wait(1))
        self.assertTrue(arm.hold_measured_positions([1]))
        target = arm.get_target(1)
        prior = len(link.mit_frames)
        release.set()
        deadline = time.monotonic() + 1
        while len(link.mit_frames) == prior and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertGreater(len(link.mit_frames), prior)
        raw = struct.unpack_from('>H', link.mit_frames[prior]['payload'])[0]
        actual = uint_to_float(raw, params[1].p_min, params[1].p_max)
        self.assertAlmostEqual(actual, target, delta=.001)
        self.assertTrue(arm.is_running)


class WebRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_position_does_not_replace_current_target(self):
        from arm_control.sim_arm import SimArm
        from arm_web.app import ArmWebManager

        manager = ArmWebManager()
        manager.arm = SimArm([JointLimit(1)], stepped=True)
        self.addCleanup(manager.arm.disable)
        manager.arm.enable(verbose=False)
        manager.arm.set_target(1, .3)
        await manager.handle_message({'type': 'set_target', 'id': 1})
        self.assertEqual(manager.arm.get_target(1), .3)

    async def test_cartesian_entry_keeps_measured_pose_despite_calibrated_home(self):
        from unittest.mock import patch
        from arm_web import app as web

        manager = web.ArmWebManager()
        factory = web.create_sim_arm
        with patch.object(web, 'create_sim_arm', side_effect=lambda *a, **kw: factory(*a, stepped=True, **kw)), \
                patch.object(manager, '_open_cameras'):
            await manager.connect('sim', None, 921600, 99)
        self.addAsyncCleanup(manager.disconnect)
        manager.arm.preset(1, .35)
        await manager.enable(30., 1., .6)
        manager._mapping.update(home_motor=dict.fromkeys(web.ARM_IDS, 0.), home_q=dict.fromkeys(web.ARM_IDS, 0.))
        await manager.set_cart_mode(True)
        self.assertTrue(manager.snapshot()['cart_mode'])
        self.assertAlmostEqual(manager.arm.get_target(1), .35)

    async def test_missing_axis_feedback_leaves_all_windows_unchanged(self):
        from arm_web.app import ArmWebManager

        m = ArmWebManager()
        m.arm = SimArm([JointLimit(1), JointLimit(2)], stepped=True)
        self.addCleanup(m.arm.disable)
        m.arm.enable(verbose=False)
        original = m.arm.get_feedback()
        with patch.object(m.arm, 'get_feedback', return_value={1: original[1]}):
            await m.set_window(.20)
        self.assertEqual([m.arm.limiter.limit_of(i).pos_max for i in (1, 2)], [3.14, 3.14])
        await m.set_window(.20)
        self.assertEqual([m.arm.limiter.limit_of(i).pos_max for i in (1, 2)], [.20, .20])


class ReplayReviewRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from arm_web import app as web

        self.web = web
        self.m = web.ArmWebManager()
        self.m.arm = SimArm([JointLimit(1)], stepped=True)
        self.m.arm.enable(verbose=False)
        self.addCleanup(self.m.arm.disable)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(web, 'TRAJ_DIR', self.root))
        self.enterContext(patch.object(web, 'CART_BB_DIR', self.root))
        self.addAsyncCleanup(self.m.stop_replay)
        self.path = self.root / 'test.json'
        self.path.write_text(json.dumps({'version': 1, 'unit': 'rad', 'frame': 'motor', 'ids': [1],
                                        'samples': [{'t': 0., 'q': [0.]}, {'t': .04, 'q': [.12]}]}))

    def block_preflight(self):
        prepare = self.web.prepare_replay
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def blocked(*args, **kwargs):
            prepared = prepare(*args, **kwargs)
            entered.set()
            if not release.wait(3):
                raise RuntimeError('test did not release the preflight')
            return prepared

        self.enterContext(patch.object(self.web, 'prepare_replay', blocked))
        return entered, release

    async def test_stop_over_same_websocket_cancels_pending_preflight(self):
        from starlette.websockets import WebSocketDisconnect

        entered, release = self.block_preflight()
        received = asyncio.Queue()
        stopped = asyncio.Event()
        stop = self.m.stop_replay

        async def observed_stop():
            await stop()
            stopped.set()

        class Socket:
            async def accept(self): pass
            async def send_text(self, _): pass
            async def receive_text(self):
                msg = await received.get()
                if msg is None:
                    raise WebSocketDisconnect()
                return json.dumps(msg)

        self.enterContext(patch.object(self.web, 'manager', self.m))
        self.enterContext(patch.object(self.m, 'stop_replay', observed_stop))
        task = asyncio.create_task(self.web.websocket_endpoint(Socket()))
        try:
            received.put_nowait({'type': 'replay', 'file': self.path.name})
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            received.put_nowait({'type': 'replay_stop'})
            await asyncio.wait_for(stopped.wait(), 1)
            release.set()
            # Wait for the request to finish without disconnecting it first.
            async with asyncio.timeout(1):
                while self.m._replay_admission.locked():
                    await asyncio.sleep(.01)
            self.assertIsNone(self.m._replay_thread)
            self.assertEqual(self.m.arm.get_target(1), 0.)
        finally:
            release.set()
            received.put_nowait(None)
            await asyncio.wait_for(task, 2)

    async def test_window_change_after_preflight_does_not_run_a_stale_plan(self):
        entered, release = self.block_preflight()
        request = asyncio.create_task(self.m.replay(self.path.name))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await self.m.set_window(.05)
        finally:
            release.set()
            await asyncio.wait_for(request, 2)
        self.assertEqual(self.m.arm.limiter.limit_of(1).pos_max, .05)
        self.assertIsNone(self.m._replay_thread)
        self.assertEqual(self.m.arm.get_target(1), 0.)

    async def test_stop_during_plan_save_does_not_start_new_replay(self):
        entered, resume = threading.Event(), threading.Event()

        def save(_):
            entered.set()
            resume.wait(2)
            return str(self.path)

        self.m._plan_points = [{'ids': [1], 'q': [0.]}, {'ids': [1], 'q': [.12]}]
        with patch.object(self.m, '_save_plan_traj', save):
            request = asyncio.create_task(self.m.plan_run())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                await self.m.stop_replay()
            finally:
                resume.set()
                await asyncio.wait_for(request, 2)
        self.assertIsNone(self.m._replay_thread)
        self.assertEqual(self.m.arm.get_target(1), 0.)

    async def wait_final_target(self):
        async with asyncio.timeout(2):
            while self.m.arm.get_target(1) != .12:
                await asyncio.sleep(.01)

    async def test_stop_after_last_frame_withdraws_unreached_target(self):
        await self.m.replay(self.path.name)
        await self.wait_final_target()
        self.assertEqual(self.m._motion_owner(), 'replay')
        self.assertEqual(self.m.arm.read_positions()[1], 0.)
        self.m.arm.advance(8)  # Controller reference now leads the measured joint.
        arm = self.m.arm
        measured = arm.read_positions()[1]
        self.assertGreater(arm.limiter.last_command(1), measured)
        await self.m.stop_replay()
        self.assertIsNone(self.m._replay_thread)
        self.assertAlmostEqual(arm.get_target(1), measured)
        self.assertAlmostEqual(arm.limiter.last_command(1), measured)
        arm.advance(100)
        self.assertLess(arm.read_positions()[1], .04)

    async def test_replay_releases_ownership_after_measured_arrival(self):
        await self.m.replay(self.path.name)
        await self.wait_final_target()
        self.assertEqual(self.m._motion_owner(), 'replay')
        self.m.arm.advance(250)
        await asyncio.sleep(.20)  # A single in-tolerance sample is not sustained feedback.
        self.assertEqual(self.m._motion_owner(), 'replay')
        async with asyncio.timeout(2):
            while self.m._motion_owner() == 'replay':
                self.m.arm.advance(4)
                await asyncio.sleep(.02)
        self.assertAlmostEqual(self.m.arm.read_positions()[1], .12, delta=.02)
        self.assertEqual(self.m.arm.get_target(1), .12)


class ModelAndEnableReviewTests(unittest.TestCase):
    def test_replay_admission_rejects_jaw_base_overlap_missed_by_capsules(self):
        from arm_control.collision import SelfCollisionChecker
        from arm_control.teaching import TeachError, prepare_replay

        ids = [1, 2, 3, 4, 5, 6]
        colliding = [-1.60458, -.58295, -.66804, -.69002, -.72322, .68574]
        self.assertFalse(SelfCollisionChecker().check([math.degrees(q) for q in colliding[:5]])['collision'])
        mapping = {'sign': dict.fromkeys(ids, 1), 'm0': dict.fromkeys(ids, 0.)}
        params = arm_params_map()
        for pose in (colliding, [0.] * 6):
            with self.subTest(pose=pose):
                limits = [JointLimit(i, relative_window=False) for i in ids]
                arm = Arm(MockTransport(dict(zip(ids, pose)), params), limits, params)
                try:
                    arm.enable(settle=0, verbose=False)
                    traj = {'unit': 'rad', 'frame': 'motor', 'ids': ids,
                            'samples': [{'t': 0., 'q': pose}, {'t': .12, 'q': pose}]}
                    if pose is colliding:
                        with self.assertRaisesRegex(TeachError, 'TRAJ_COLLISION.*base_link.*gripper_left_finger'):
                            prepare_replay(arm, traj, mapping=mapping)
                    else:
                        traj['samples'][1]['q'] = [.02, 0., 0., 0., 0., 0.]
                        _, dense = prepare_replay(arm, traj, mapping=mapping)
                        self.assertAlmostEqual(dense[-1][1][0], .02)
                finally:
                    arm.disable()

    def test_failed_model_window_change_keeps_stops_and_software_limits(self):
        from arm_control.mujoco_arm import MujocoArm

        arm = MujocoArm([JointLimit(1), JointLimit(2)], stepped=True)
        original = arm.model.jnt_range.copy()
        self.assertFalse(arm.set_joint_windows({1: (-.2, .2), 2: (5., 6.)}))
        self.assertTrue((arm.model.jnt_range == original).all())
        self.assertGreater(arm.limiter.limit_of(1).pos_max, .2)
        self.assertTrue(arm.set_joint_windows({1: (-.2, .2), 2: (-.1, .1)}))
        self.assertEqual(arm.limiter.limit_of(1).pos_max, .2)

    def test_partially_enabled_sim_does_not_accept_batch_for_inactive_joint(self):
        arm = SimArm([JointLimit(1), JointLimit(2)], stepped=True)
        self.addCleanup(arm.disable)
        arm.enable([1], verbose=False)
        arm.advance(1)
        # An observable but inactive joint must not pass even with a healthy sample.
        with arm._lock:
            arm._feedback[2] = dict(arm._feedback[1], motor_id=2)
            arm._feedback_times[2] = arm._feedback_times[1]
        self.assertEqual(arm.submit_position_targets({1: .1, 2: .2}, .25), ('JOINT_NOT_ENABLED', 2))
        self.assertEqual(arm.get_target(), {1: 0.})
        self.assertEqual(arm.submit_position_targets({1: .1}, .25), ('ACCEPTED', None))

    def test_mock_transport_batch_with_axis_outside_window_does_not_change_targets(self):
        params = arm_params_map()
        arm = Arm(MockTransport({1: 0., 2: 0.}, params), [JointLimit(1), JointLimit(2)], params)
        self.addCleanup(arm.disable)
        arm.enable(settle=.04, verbose=False)
        old = arm.get_target()
        self.assertEqual(arm.submit_position_targets({1: .1, 2: 4.}, .25), ('JOINT_LIMIT', 2))
        self.assertEqual(arm.get_target(), old)
        self.assertEqual(arm.submit_position_targets({1: .1, 2: -.2}, .25), ('ACCEPTED', None))
        self.assertEqual(arm.get_target(), {1: .1, 2: -.2})


class GraspReviewRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_image_must_confirm_target_and_closure_is_only_commanded(self):
        import cv2
        import numpy as np
        from arm_web.grasp import CameraPixelSource, GraspRunner
        from arm_control.vision import build_range

        arm = SimArm([JointLimit(1), JointLimit(2), JointLimit(6, pos_min=0., pos_max=1.)], stepped=True)
        self.addCleanup(arm.disable)
        arm.enable(verbose=False)

        async def set_joint(mid, angle):
            arm.set_target(mid, angle)

        async def close():
            arm.set_target(6, 1.)

        for final in ('missing', 'off_center', 'aligned'):
            with self.subTest(final=final):
                arm.set_target(6, 0.)
                frames = 0

                def read_image():
                    nonlocal frames
                    frames += 1
                    img = np.zeros((120, 160, 3), dtype=np.uint8)
                    if frames >= 8 and final == 'missing':
                        return True, img
                    x = 80 + round(300 * arm.get_target(1))
                    y = 60 + round(300 * arm.get_target(2))
                    if frames >= 8 and final == 'off_center':
                        x += 20
                    cv2.rectangle(img, (x-8, y-8), (x+8, y+8), (0, 0, 255), -1)
                    return True, img

                runner = GraspRunner(arm, CameraPixelSource(read_image), set_joint,
                                     close_gripper=close, ids=[1, 2], settle=0.)
                result = await runner.run(build_range('red'), min_area=80)
                self.assertEqual(frames, 8, result)
                self.assertEqual(arm.read_positions()[6], 0.)
                if final == 'aligned':
                    self.assertTrue(result['ok'], result)
                    self.assertEqual(arm.get_target(6), 1.)
                    self.assertTrue(result['close_commanded'])
                    self.assertIsNone(result['closed'])
                else:
                    self.assertFalse(result['ok'], result)
                    self.assertIn('最终图像', result['reason'])
                    self.assertEqual(arm.get_target(6), 0.)

    async def test_exception_from_disconnected_grasp_does_not_freeze_new_arm(self):
        from arm_web import app as web

        m = web.ArmWebManager()
        m.mode = 'sim'
        m.arm = SimArm([JointLimit(1)], stepped=True)
        m.arm.enable(verbose=False)
        self.addCleanup(m.arm.disable)
        started, resume = asyncio.Event(), asyncio.Event()

        class BlockedRunner:
            def __init__(self, **_): pass

            async def run(self, *_args, **_kwargs):
                started.set()
                await resume.wait()
                raise RuntimeError('old camera unavailable')

        with patch.object(web, 'SyntheticScene'), patch.object(web, 'GraspRunner', BlockedRunner):
            request = asyncio.create_task(m.grab())
            try:
                await asyncio.wait_for(started.wait(), 1)
                await m.disconnect()
                m.arm = SimArm([JointLimit(1)], stepped=True)
                m.arm.enable(verbose=False)
                self.addCleanup(m.arm.disable)
                m.arm.set_target(1, .25)
            finally:
                resume.set()
                result = await asyncio.wait_for(request, 2)
        self.assertFalse(result['ok'])
        self.assertEqual(m.arm.get_target(1), .25)


class OpenRuaReviewRegressionTests(unittest.TestCase):
    def test_capture_keeps_frame_and_state_at_one_version_during_step(self):
        from concurrent.futures import ThreadPoolExecutor, wait

        import numpy as np
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import NativeCommand

        backend = DeepArmEnvironmentBackend()
        self.addCleanup(backend.close)
        reading, release, stepping = threading.Event(), threading.Event(), threading.Event()
        read_state = backend.read_state

        def blocked_read_state():
            state = read_state()
            if threading.current_thread().name.startswith('capture'):
                reading.set()
                if not release.wait(3):
                    raise RuntimeError('test did not release capture')
            return state

        def step():
            stepping.set()
            return backend.step_native(NativeCommand(values=[1, .1]))

        # Encode the live renderer's timeline as a pixel, independent of graphics drivers.
        with patch.object(backend, 'read_state', blocked_read_state), \
                patch.object(backend, '_render_scene', lambda _: np.full((1, 1, 3), backend._state_version, np.uint8)), \
                ThreadPoolExecutor(1, thread_name_prefix='capture') as capture_pool, \
                ThreadPoolExecutor(1, thread_name_prefix='step') as step_pool:
            pending = capture_pool.submit(backend.capture)
            try:
                self.assertTrue(reading.wait(1))
                movement = step_pool.submit(step)
                self.assertTrue(stepping.wait(1))
                wait([movement], timeout=.25)
            finally:
                release.set()
            observation = pending.result(2)
            self.assertTrue(movement.result(2).accepted)
        self.assertEqual(observation.state_version, 0)
        self.assertEqual(int(observation.cameras['front'].rgb[0, 0, 0]), observation.state_version)
        self.assertEqual(backend.read_state().state_version, 1)
        with self.assertRaises(KeyError):
            backend.capture(['front', 'unknown'])

    def test_joint_preview_rejects_same_out_of_range_target_as_execution(self):
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import JointCommand, JointTarget

        backend = DeepArmEnvironmentBackend()
        self.addCleanup(backend.close)
        command = JointCommand(arms={'arm': JointTarget(joints=[4., 0., 0., 0., 0.], gripper=1.)})
        self.assertEqual(backend.step_joints(command).diagnostics['reason'], 'JOINT_LIMIT')
        with self.assertRaisesRegex(ValueError, 'JOINT_LIMIT'):
            backend.preview_joints([command])

    def test_invalid_normalized_quaternion_rejected_without_advancing(self):
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import ArmCommand, Pose, PoseCommand

        backend = DeepArmEnvironmentBackend()
        self.addCleanup(backend.close)
        pose = Pose(position=(0., 0., 0.), quaternion=(1e200, 0., 0., 0.))
        try:
            result = backend.step_pose(PoseCommand(arms={'arm': ArmCommand(pose=pose, gripper=1.)}))
        except ZeroDivisionError:
            self.fail('Invalid pose raised instead of being rejected')
        self.assertFalse(result.accepted)
        self.assertEqual(result.state.native_steps, 0)


class WebSocketBatchReviewTests(unittest.TestCase):
    def test_target_batch_acknowledges_all_or_rejects_without_writing(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from arm_web import app as web

        spec = importlib.util.spec_from_file_location('deeparm_ws_review', Path(__file__).resolve().parents[1]
            / 'lerobot_robot_deeparm/lerobot_robot_deeparm/ws_client.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = FastAPI()
        app.websocket('/ws')(web.websocket_endpoint)
        manager = web.ArmWebManager()
        manager.arm = SimArm([JointLimit(1), JointLimit(2)], stepped=True)
        self.addCleanup(manager.arm.disable)
        manager.arm.enable(verbose=False)
        with patch.object(web, 'manager', manager), TestClient(app).websocket_connect('/ws') as ws:
            client = module.DeepArmWsClient('ws://unused')
            client._handle(ws.receive_text())  # initial state

            def exchange(msg, timeout):
                ws.send_json(msg)
                client._handle(ws.receive_text())

            with patch.object(client, 'send', exchange):
                rejected = client.request_targets({1: .1, 2: 4.})
                self.assertFalse(rejected['accepted'])
                self.assertEqual(rejected['code'], 'JOINT_LIMIT')
                self.assertEqual(manager.arm.get_target(), {1: 0., 2: 0.})
                manager._cart_mode = True
                self.assertEqual(client.request_targets({1: .1, 2: -.2})['code'], 'MOTION_BUSY')
                self.assertEqual(manager.arm.get_target(), {1: 0., 2: 0.})
                manager._cart_mode = False
                accepted = client.request_targets({1: .1, 2: -.2})
                self.assertTrue(accepted['accepted'])
                self.assertEqual(manager.arm.get_target(), {1: .1, 2: -.2})
