import unittest
from xml.etree import ElementTree as ET

import numpy as np

from arm_control.capabilities import ArmCapabilities, simulation_capabilities
from arm_control.kinematics import ARM_JOINT_NAMES, URDF_PATH, load_kinematics
from arm_control.protocol import ARM_MOTOR_LIMITS
from arm_control.safety import JointLimit, default_limits


class MujocoArmTests(unittest.TestCase):
    def test_gripper_has_original_meshes_and_two_slides_driven_by_rotary_motor(self):
        robot = ET.parse(URDF_PATH).getroot()
        slides = robot.findall("joint[@type='prismatic']")
        self.assertEqual(len(slides), 2, 'the gripper cannot be a single rigid moving mesh')
        rotor = robot.find("joint[@name='sim_gripper']")
        self.assertEqual(rotor.get('type'), 'revolute')
        for side in ('left', 'right'):
            rod = robot.find(f"joint[@name='gripper_{side}_rod_joint']")
            self.assertEqual(rod.get('type'), 'revolute')
            self.assertEqual(rod.find('parent').get('link'), rotor.find('child').get('link'))
        for piece in ('left', 'right', 'guide'):
            self.assertIsNotNone(robot.find(f".//visual/geometry/mesh[@filename='meshes/jaw_{piece}.stl']"))
        axes = [np.fromstring(joint.find('axis').get('xyz'), sep=' ') for joint in slides]
        np.testing.assert_allclose(axes[0], -axes[1])

    def test_id6_closes_both_fingers_symmetrically_and_keeps_the_tip_fixed(self):
        from arm_control.kinematics import GRIPPER_JOINT, GRIPPER_SLIDE_JOINTS
        from arm_control.mujoco_arm import GRIPPER_PAD_GEOMS, MujocoArm

        sim = MujocoArm([JointLimit(6, 'gripper', *ARM_MOTOR_LIMITS[6], max_vel=1.8)], stepped=True)
        self.addCleanup(sim.disable)
        sim.enable(kp=8., kd=.5, verbose=False)

        def measure():
            left, right = (sim.data.geom(name).xpos.copy() for name in GRIPPER_PAD_GEOMS)
            gap = abs(right[0] - left[0]) - .006
            return gap, (left + right) / 2

        open_gap, center = measure()
        tip = sim.data.body('gripper_tip').xpos.copy()
        self.assertAlmostEqual(open_gap, .097, delta=.0001)
        sim.set_target(6, ARM_MOTOR_LIMITS[6][1])
        sim.advance(200)
        closed_gap, closed_center = measure()
        self.assertAlmostEqual(closed_gap, .004, delta=.001)
        self.assertAlmostEqual(sim.data.joint(GRIPPER_JOINT).qpos[0], 1.71, delta=.01)
        for name in GRIPPER_SLIDE_JOINTS:
            self.assertAlmostEqual(sim.data.joint(name).qpos[0], .0465, delta=.0005)
            self.assertEqual(sim.data.joint(name).qfrc_applied[0], 0.)
        for side in ('left', 'right'):
            np.testing.assert_allclose(sim.data.site(f'{side}_rod_end').xpos,
                                       sim.data.site(f'{side}_slide_pin').xpos, atol=.0001)
        np.testing.assert_allclose(center, closed_center, atol=.0001)
        np.testing.assert_allclose(sim.data.body('gripper_tip').xpos, tip, atol=.0001)
        sim.set_target(6, 0.)
        sim.advance(200)
        self.assertAlmostEqual(measure()[0], open_gap, delta=.001)

    def test_free_block_is_lifted_by_both_pads_and_falls_when_released(self):
        from arm_control.grasp_mujoco import run_demo

        result = run_demo()
        self.assertTrue(result['success'], result)
        self.assertEqual([mid for mid, _ in result['motion_commands_mcp']], [6, 6, 2, 6])
        self.assertLess(result['hold_tip_span_m'], .001)
        self.assertLess(result['lift_overshoot_m'], .008)
        self.assertEqual(result['grasp_contacts'], ['gripper_left_pad', 'gripper_right_pad'])
        self.assertEqual(result['lift_contacts'], result['grasp_contacts'])
        self.assertGreater(result['lift_m'], .045)
        self.assertGreater(result['release_drop_m'], .04)
        self.assertEqual(result['release_contacts'], [])

    def test_mcp_carries_block_with_all_five_axes_and_releases_it_into_bin(self):
        from arm_control.grasp_mujoco import run_demo

        result = run_demo(sort=True)
        self.assertTrue(result['success'], result)
        self.assertTrue(result['landed_in_bin'])
        self.assertGreater(min(result['arm_joint_travel_deg']), 30.)
        self.assertEqual(result['carry_ticks_missing_bilateral_contact'], 0)
        self.assertEqual(result['unintended_arm_contact_ticks'], 0)
        self.assertLess(result['pre_release_tip_span_m'], .003)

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
