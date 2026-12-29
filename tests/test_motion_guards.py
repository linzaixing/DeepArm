import math
import threading
import time
import unittest

import numpy as np

from arm_control.arm import Arm, ArmError
from arm_control.cartesian_path import PathError, joint_to_task, move_l
from arm_control.protocol import CommType, arm_params_map
from arm_control.safety import JointLimit, SafetyLimiter, SafetyViolation
from arm_control.selftest_offline import MockTransport
from arm_control.teach_transform import load_kinematics
from arm_control.teaching import TeachError, prepare_replay, validate_motor_replay


def limit(mid):
    return JointLimit(mid=mid, name=str(mid), pos_min=-0.5, pos_max=0.5,
                      relative_window=False, multi_turn=True)


class EnableGuards(unittest.TestCase):
    def test_increment_limit_cannot_override_faulty_or_shrunken_absolute_limits(self):
        with self.assertRaisesRegex(SafetyViolation, "LIMIT_CONFIG"):
            SafetyLimiter([JointLimit(1, max_vel=float("nan"))])
        limiter = SafetyLimiter([limit(1)])
        limiter.commit(1, .4)
        limiter.limit_of(1).pos_max = .1
        with self.assertRaisesRegex(SafetyViolation, "LIMIT_ALIGNMENT"):
            limiter.clamp_command(1, .08, dt=.01)

    def make_arm(self, positions, cls=MockTransport):
        params = arm_params_map()
        transport = cls(positions, params)
        arm = Arm(transport, [limit(mid) for mid in positions], params, max_consecutive_errors=2)
        self.addCleanup(arm.disable)
        return arm, transport

    def test_misaligned_absolute_window_does_not_become_relative(self):
        arm, transport = self.make_arm({2: 1.8})
        with self.assertRaisesRegex(ArmError, "LIMIT_ALIGNMENT"):
            arm.enable(settle=0, verbose=False)
        self.assertFalse(arm.is_enabled)
        self.assertFalse(arm.is_running)
        self.assertFalse(arm.limiter.limit_of(2).relative_window)
        self.assertEqual(arm.limiter.limit_of(2).pos_min, -.5)
        self.assertIn(CommType.DISABLE, [row["comm_type"] for row in transport.sent])

    def test_missing_continuous_feedback_rolls_back_enable(self):
        class NoProbe(MockTransport):
            def request(self, *args, **kwargs):
                return None

        arm, transport = self.make_arm({2: 0.0}, NoProbe)
        with self.assertRaisesRegex(ArmError, "STARTUP_FEEDBACK"):
            arm.enable(settle=0, verbose=False)
        self.assertFalse(arm.is_enabled)
        self.assertIn(CommType.DISABLE, [row["comm_type"] for row in transport.sent])

    def test_partial_enable_send_failure_disables_all_attempted_axes(self):
        class FailedEnable(MockTransport):
            def send(self, command, mid, *args, **kwargs):
                super().send(command, mid, *args, **kwargs)
                if command == CommType.ENABLE and mid == 2:
                    raise OSError("simulated link failure")

        arm, transport = self.make_arm({1: 0., 2: 0.}, FailedEnable)
        with self.assertRaises(ArmError):
            arm.enable(settle=0, verbose=False)
        self.assertEqual({row["target_id"] for row in transport.sent if row["comm_type"] == CommType.DISABLE}, {1, 2})

    def test_control_loop_stops_after_live_feedback_is_lost(self):
        class Intermittent(MockTransport):
            drop = False

            def request(self, *args, **kwargs):
                return None if self.drop else super().request(*args, **kwargs)

        arm, transport = self.make_arm({2: 0.0}, Intermittent)
        arm.enable(settle=.02, verbose=False)
        transport.drop = True
        deadline = time.monotonic() + 0.5
        while arm.is_enabled and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(arm.is_enabled)
        self.assertFalse(arm.is_running)
        self.assertTrue(any("FEEDBACK_LOST" in x for x in arm.get_errors()))

    def test_stop_during_startup_does_not_restart_control(self):
        class PausedStartup(MockTransport):
            entered, proceed = threading.Event(), threading.Event()

            def request(self, *args, **kwargs):
                self.entered.set()
                self.proceed.wait(timeout=.5)
                return super().request(*args, **kwargs)

        arm, transport = self.make_arm({2: 0.0}, PausedStartup)
        errors = []

        def start():
            try:
                arm.enable(settle=0, verbose=False)
            except ArmError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=start)
        worker.start()
        self.assertTrue(transport.entered.wait(.5))
        arm.emergency_stop(verbose=False)
        transport.proceed.set()
        worker.join(.7)
        self.assertFalse(worker.is_alive())
        self.assertFalse(arm.is_running)
        self.assertIn("ENABLE_CANCELLED", errors[0])


class TrajectoryGuards(unittest.TestCase):
    def test_unreachable_move_cannot_return_playable_trajectory(self):
        kin = load_kinematics()
        start = kin.forward_kinematics([0]*5)
        end = start.copy()
        end[0, 3] += 1.2
        with self.assertRaisesRegex(PathError, "IK_NOT_CONVERGED"):
            move_l(start, end, [0]*5, kin=kin, rate=8)

    def test_joint_projection_rejects_missing_axis_and_honors_reordered_ids(self):
        kin = load_kinematics()
        q = [.1, -.3, .4, .5, -.2]
        with self.assertRaisesRegex(PathError, "TRAJ_JOINTS"):
            joint_to_task({"ids": [2, 3, 4, 5], "samples": [{"q": q[1:]}]}, kin)
        reordered = {"ids": [5, 3, 1, 2, 4], "samples": [{"q": [q[i] for i in [4, 2, 0, 1, 3]]}]}
        np.testing.assert_allclose(joint_to_task(reordered, kin)["poses"][0]["xyz"],
                                   kin.forward_kinematics(np.degrees(q))[:3, 3], atol=1e-6)

    def test_replay_rejects_urdf_frame_and_out_of_range_motor_targets(self):
        limiter = SafetyLimiter([limit(1)])
        traj = {"version": 1, "ids": [1], "unit": "rad", "frame": "urdf",
                "samples": [{"t": 0, "q": [0.]}, {"t": .5, "q": [0.1]}]}
        with self.assertRaisesRegex(TeachError, "TRAJ_FRAME"):
            validate_motor_replay(traj, limiter)
        traj["frame"] = "motor"
        self.assertEqual(validate_motor_replay(traj, limiter), [1])
        traj["samples"][1]["q"][0] = 0.55
        with self.assertRaisesRegex(TeachError, "TRAJ_LIMIT"):
            validate_motor_replay(traj, limiter)

    def test_joint_solver_uses_task_space_direction(self):
        from arm_control.teleop_cartesian import CartesianSolver, task_direction_response
        jacobian = np.array([[0., 0.], [.8, 0.]])
        self.assertEqual(task_direction_response(jacobian, np.array([1., 0.]), .0), 0.)
        self.assertAlmostEqual(task_direction_response(jacobian, np.array([0., 1.]), .0), .8)
        self.assertTrue(hasattr(CartesianSolver, "step_rcm"))

    def test_real_replay_preflight_rejects_a_known_colliding_pose(self):
        ids = [1, 2, 3, 4, 5]
        limits = [JointLimit(mid, pos_min=-2.5, pos_max=2.5, relative_window=False) for mid in ids]
        collides = [0., 1.1, -2., 0., 0.]
        params = arm_params_map()
        arm = Arm(MockTransport(dict(zip(ids, collides)), params), limits, params)
        self.addCleanup(arm.disable)
        arm.enable(settle=.04, verbose=False)
        traj = {"unit": "rad", "frame": "motor", "ids": ids,
                "samples": [{"t": 0, "q": collides}, {"t": .1, "q": collides}]}
        mapping = {"sign": dict.fromkeys(ids, 1), "m0": dict.fromkeys(ids, 0)}
        with self.assertRaisesRegex(TeachError, "TRAJ_COLLISION"):
            prepare_replay(arm, traj, mapping=mapping)
        # Preflight is read-only: the target is still the measured enable pose.
        self.assertAlmostEqual(arm.get_target(3), collides[2], places=3)


class WebAndGraspGuards(unittest.TestCase):
    def test_only_loopback_with_matching_browser_origin_can_write(self):
        from arm_control.local_control import control_peer_allowed

        self.assertTrue(control_peer_allowed("127.0.0.1", "localhost:8010", "http://localhost:8010"))
        self.assertTrue(control_peer_allowed("::1", "[::1]:8010", None))
        self.assertFalse(control_peer_allowed("10.0.0.5", "localhost:8010", None))
        self.assertFalse(control_peer_allowed("127.0.0.1", "localhost:8010", "http://other.example"))
        self.assertFalse(control_peer_allowed("127.0.0.1", "other.example:8010", None))

    def test_both_web_apps_enforce_the_hardware_control_middleware(self):
        from arm_control.local_control import LocalControlGuard
        from arm_web.app import app as control
        from web_demo.app import app as demo

        for app in (control, demo):
            self.assertIn(LocalControlGuard, [item.cls for item in app.user_middleware])

    def test_grasp_cannot_equate_partial_descent_with_arrival(self):
        from arm_web.grasp import checked_descent

        with self.assertRaisesRegex(ValueError, "DESCENT_NOT_REACHED"):
            checked_descent(np.zeros(3), np.array([0., 0., -.0053]), .020)
        with self.assertRaisesRegex(ValueError, "DESCENT_LATERAL"):
            checked_descent(np.zeros(3), np.array([.009, 0., -.020]), .020)
        self.assertTrue(math.isclose(checked_descent(np.zeros(3), np.array([0., 0., -.019]), .020), .019))
