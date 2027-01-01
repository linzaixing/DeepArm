import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires MuJoCo")
class MuJoCoPushTests(unittest.TestCase):
    def test_live_linkage_lifts_free_pen_before_push(self):
        import mujoco as mj
        from arm_control.pusht_mujoco import Scene

        scene = Scene(grasped=True)
        joint = scene.model.joint('pen_free')
        self.assertEqual(joint.type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(scene.model.body_parentid[scene.pen], 0)
        self.assertEqual(scene.model.neq, 2)  # linkage pins only
        scene.pick_pen()
        self.assertTrue(scene._pen_contact())
        self.assertEqual(scene.grip_steps, 500)
        self.assertLess(scene.slip_peak_m, .001)

    def test_urdf_fk_and_tip_jacobian(self):
        from arm_control.pusht_mujoco import Scene

        scene = Scene()
        evidence = scene.audit_kinematics()
        self.assertEqual(evidence["robot_hinges"], 5)
        self.assertLess(evidence["max_fk_position_error_m"], 3e-6)
        self.assertLess(evidence["max_fk_rotation_matrix_error"], 3e-6)
        self.assertLess(evidence["max_tip_jacobian_error"], 2e-6)

    def test_t_moves_and_rotates_only_after_the_physical_tip_touches(self):
        from arm_control.pusht_mujoco import Scene

        result = Scene().demo()
        self.assertEqual(result["formal_pushes"], 1)
        self.assertGreater(result["tip_contact_steps"], 0)
        self.assertLess(result["precontact_displacement_m"], 0.001)
        self.assertGreater(result["block_translation_m"], 0.005)
        self.assertGreater(abs(result["block_rotation_deg"]), 5)
        self.assertEqual(result["unintended_contact_steps"], 0)
        self.assertTrue(result["withdrawn_and_settled"])
        self.assertGreater(result["final_overlap"], result["initial_overlap"])

    def test_alignment_finishes_above_99_percent_by_measured_contacts(self):
        from arm_control.pusht_mujoco import Scene

        result = Scene().align()
        self.assertTrue(result["success"])
        self.assertGreaterEqual(result["final_overlap"], .99)
        self.assertEqual(result["formal_pushes"], len(result["steps"]))
        self.assertGreater(result["formal_pushes"], 1)
        self.assertTrue(all(step["tip_contact_steps"] and step["withdrawn_and_settled"]
                            and not step["unintended_contact_steps"] for step in result["steps"]))
