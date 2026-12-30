import unittest

import numpy as np

from arm_control.capabilities import ArmCapabilities, simulation_capabilities
from arm_control.kinematics import ARM_JOINT_NAMES, load_kinematics
from arm_control.protocol import ARM_MOTOR_LIMITS
from arm_control.safety import JointLimit, default_limits


class MujocoArmTests(unittest.TestCase):
    def test_default_mcp_backend_runs_mujoco(self):
        with simulation_capabilities() as caps:
            self.assertEqual(getattr(caps.backend, "engine", None), "mujoco")
            self.assertTrue(all(row["feedback_valid"] for row in caps.joint_status()["joints"]))

    def test_stepped_model_moves_gripper_and_arm_and_freezes_between_commands(self):
        from arm_control.mujoco_arm import create_sim_arm

        sim = create_sim_arm([*default_limits(), JointLimit(6, "gripper", *ARM_MOTOR_LIMITS[6])], stepped=True)
        self.addCleanup(sim.disable)
        sim.enable(verbose=False)
        caps = ArmCapabilities(sim, load_kinematics())
        self.assertTrue(caps.joint_command([(1, .18), (6, .6)])["accepted"])
        initial = sim.data.qpos.copy()
        sim.advance(20)
        self.assertAlmostEqual(sim.data.time, .20)
        joint = sim.model.joint(ARM_JOINT_NAMES[0]).id
        gripper = sim.model.joint("sim_gripper").id
        self.assertGreater(sim.data.qpos[sim.model.jnt_qposadr[joint]], initial[sim.model.jnt_qposadr[joint]])
        self.assertGreater(sim.data.qpos[sim.model.jnt_qposadr[gripper]], initial[sim.model.jnt_qposadr[gripper]])
        feedback = caps.joint_status()["joints"]
        np.testing.assert_allclose(sim.data.xpos[sim.model.body("tool_tcp").id],
                                   np.array(caps.forward_kinematics([r["position_rad"] for r in feedback[:5]])["pose"])[:3, 3],
                                   atol=1e-8)
        self.assertAlmostEqual(sim.data.time, .20)

    def test_motor_frame_mapping_matches_the_urdf_pose(self):
        from arm_control.mujoco_arm import create_sim_arm

        q = [.15, -.20, .30, .10, -.12]
        mapping = {2: (-1., 1.5), 5: (1., 6.2)}
        limits = []
        for lim in default_limits():
            sign, offset = mapping.get(lim.mid, (1., 0.))
            lo, hi = sorted((sign * lim.pos_min + offset, sign * lim.pos_max + offset))
            limits.append(JointLimit(lim.mid, lim.name, lo, hi))
        sim = create_sim_arm(limits, stepped=True, motor_mapping=mapping)
        self.addCleanup(sim.disable)
        for mid, angle in enumerate(q, 1):
            sign, offset = mapping.get(mid, (1., 0.))
            sim.preset(mid, sign * angle + offset)
        sim.enable(verbose=False)
        expected = load_kinematics().forward_kinematics(np.degrees(q))[:3, 3]
        np.testing.assert_allclose(sim.data.xpos[sim.model.body("tool_tcp").id], expected, atol=1e-8)
