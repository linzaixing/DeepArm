import math
import unittest

import numpy as np

from arm_control.kinematics import (
    ARM_JOINT_NAMES, URDF_PATH, DeepArmKinematics, _rot_axis, _rotvec_from_matrix, load_kinematics,
)


class KinematicsSolverTests(unittest.TestCase):
    def test_strict_orientation_reaches_nearby_known_poses(self):
        kin = load_kinematics()
        rng = np.random.default_rng(513)
        lo, hi = np.array([kin.limits[n] for n in kin.joint_names]).T
        for _ in range(32):
            goal = rng.uniform(lo * .65, hi * .65)
            seed = np.degrees(goal + rng.normal(0, .04, 5))
            with self.subTest(goal=goal):
                result = kin.solve_ik(seed, kin.forward_kinematics(np.degrees(goal)), require_orientation=True)
                self.assertTrue(result.converged, result)

    def test_soft_orientation_cannot_discard_valid_position(self):
        kin = load_kinematics()
        seed = np.degrees([.19, -.20, .32, .10, -.16])
        target = kin.forward_kinematics(seed)
        target[:3, :3] = _rot_axis([0, 1, 0], 1) @ target[:3, :3]
        result = kin.solve_ik(seed, target)
        self.assertTrue(result.converged, result)
        self.assertLessEqual(result.position_error_m, kin.pos_tol)

    def test_jacobian_columns_match_inputs_not_urdf_order(self):
        kin = DeepArmKinematics(URDF_PATH, joint_names=[*reversed(ARM_JOINT_NAMES), "gripper"])
        q = np.array([.12, -.08, .15, -.1, .17, .25])
        h = 1e-6

        def xyz(angles):
            return kin.forward_kinematics(np.degrees(angles))[:3, 3]

        reference = np.column_stack([(xyz(q + e*h) - xyz(q - e*h)) / (2*h) for e in np.eye(6)])
        np.testing.assert_allclose(kin.jacobian(np.degrees(q))[:3], reference, atol=1e-8)

    def test_near_half_turn_rotation_preserves_direction(self):
        angle = -math.pi + 5e-7
        np.testing.assert_allclose(_rotvec_from_matrix(_rot_axis([0, 0, 1], angle)), [0, 0, angle], atol=1e-9)
