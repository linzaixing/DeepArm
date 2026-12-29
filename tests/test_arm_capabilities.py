import math
import time
import unittest

import numpy as np

from arm_control.capabilities import ArmCapabilities, simulation_capabilities
from arm_control.safety import JointLimit
from arm_control.sim_arm import SimArm


class ArmCapabilityTests(unittest.TestCase):
    def setUp(self):
        self.sim = SimArm([JointLimit(1, pos_min=-.5, pos_max=.5), JointLimit(6, pos_min=0., pos_max=1.71)])
        self.tools = ArmCapabilities(self.sim)

    def test_commands_without_healthy_feedback_are_refused(self):
        self.assertEqual(self.tools.joint_command([(1, .1)])["code"], "NOT_ENABLED")
        self.sim.enable(settle=.04, verbose=False)
        self.addCleanup(self.sim.disable)
        self.sim.stop_loop()
        self.assertEqual(self.tools.joint_command([(1, .1)])["code"], "NOT_ENABLED")

    def test_batch_is_validated_before_any_target_changes(self):
        self.sim.enable(settle=.04, verbose=False)
        self.addCleanup(self.sim.disable)
        original = self.sim.get_target()
        cases = ([(1, .1), (6, -.2)], [(1, .1), (1, .2)], [(1, float("nan"))], [(2, .1)])
        for targets in cases:
            with self.subTest(targets=targets):
                self.assertFalse(self.tools.joint_command(targets)["accepted"])
                self.assertEqual(self.sim.get_target(), original)

    def test_missing_feedback_stays_unknown(self):
        joint = self.tools.joint_status([1])["joints"][0]
        self.assertFalse(joint["feedback_valid"])
        self.assertIsNone(joint["position_rad"])
        self.assertIsNone(joint["feedback_timestamp_unix_s"])

    def test_stale_feedback_prevents_new_commands_even_if_loop_is_enabled(self):
        self.sim.enable(settle=.04, verbose=False)
        self.addCleanup(self.sim.disable)
        # Stop generating samples but keep the lifecycle flags to exercise the
        # independent, per-axis freshness check deterministically.
        self.sim.stop_loop()
        with self.sim._lock:
            self.sim._feedback_times[1] = (1000., time.monotonic() - 5)
        self.sim._running = True
        self.assertEqual(self.tools.joint_command([(1, .1)])["code"], "FEEDBACK_UNAVAILABLE")
        self.assertFalse(self.tools.joint_status([1])["joints"][0]["feedback_valid"])

    def test_fk_applies_base_yaw_in_radians_and_preserves_position_units(self):
        with simulation_capabilities() as tools:
            zero = np.asarray(tools.forward_kinematics([0.] * 5)["pose"])
            yaw = np.asarray(tools.forward_kinematics([math.pi / 2, 0., 0., 0., 0.])["pose"])
            expected = [-zero[1, 3], zero[0, 3], zero[2, 3]]
            np.testing.assert_allclose(yaw[:3, 3], expected, atol=1e-9)
            solution = tools.inverse_kinematics(tools.forward_kinematics([.1, 0., 0., 0., 0.])["pose"], [0.] * 5)
            self.assertTrue(solution["converged"], solution)
            self.assertAlmostEqual(solution["targets"][0]["position_rad"], .1, places=2)
