import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arm_web import app as web


class WebSimModesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.enterContext(patch.object(web, "TRAJ_DIR", self.root / "takes"))
        self.enterContext(patch.object(web, "CART_BB_DIR", self.root / "logs"))
        self.enterContext(patch.dict("os.environ", {"DEEPARM_SIM_ENGINE": "mujoco"}))
        self.enterContext(patch("arm_control.gravity.PINOCCHIO_AVAILABLE", False))
        self.enterContext(patch("arm_control.teleop_cartesian.PINOCCHIO_AVAILABLE", False))
        self.m = web.ArmWebManager()
        self.addAsyncCleanup(self.m.disconnect)
        # Camera is independent of these controls; don't probe local hardware.
        with patch.object(self.m, "_open_cameras"):
            await self.m.connect("sim", None, 921600, 99)
        await self.m.enable(30., 1., .6)

    async def test_cartesian_and_rcm_move_with_default_simulation_dependencies(self):
        m = self.m
        await m.handle_message({"type": "set_cart_mode", "on": True})
        self.assertTrue(m.snapshot()["cart_mode"], m._cart_error)
        before = m.arm.get_target()
        await m.handle_message({"type": "cart_jog", "axes": {"lx": .75}, "dt": .05, "factor": .5})
        self.assertNotEqual(m.arm.get_target(), before)
        await m.handle_message({"type": "set_rcm_mode", "on": True})
        self.assertTrue(m.snapshot()["rcm_mode"])
        self.assertFalse(m.snapshot()["cart_mode"])
        before = m.arm.get_target()
        await m.handle_message({"type": "rcm_jog", "droll": 0.005, "dpitch": 0., "dt": .05})
        self.assertNotEqual(m.arm.get_target(), before)

    async def test_visual_grab_reaches_twenty_mm_before_closing(self):
        m = self.m
        report = await m.grab(descend_m=.020, close=True)
        self.assertTrue(report["ok"], report["reason"])
        self.assertTrue(report["converged"])
        self.assertAlmostEqual(report["descended_m"], .020, delta=.002)
        self.assertTrue(report["close_commanded"])
        self.assertIsNone(report["closed"])
        for _ in range(50):
            if m.arm.read_positions()[6] > 1.55:
                break
            await asyncio.sleep(.05)
        else:
            self.fail("The simulated jaw did not follow the verified closure command")

    async def test_abort_during_descent_reports_partial_motion_and_leaves_gripper_open(self):
        from arm_web.grasp import GraspRunner

        m = self.m
        measure = GraspRunner._descent_state
        reads = 0

        def abort_after_first_segment(runner):
            nonlocal reads
            state = measure(runner)
            reads += 1
            if reads == 2:
                m._grab_stop.set()
            return state

        with patch.object(GraspRunner, "_descent_state", abort_after_first_segment):
            report = await m.grab(descend_m=.020, close=True)
        self.assertFalse(report["ok"], report)
        self.assertGreater(report["descended_m"], .001)
        self.assertLess(report["descended_m"], .01)
        self.assertFalse(report["closed"])
        self.assertAlmostEqual(m.arm.get_target(6), 0., delta=.001)

    async def test_compliant_uses_model_gravity_and_holds_after_an_external_push(self):
        m = self.m
        arm = m.arm
        await m.jog(2, .20)
        for _ in range(60):
            fb = arm.get_feedback()
            if (abs(fb[2]["position_rad"] - .20) < .005
                    and max(abs(s["velocity_rad_s"]) for s in fb.values()) < .003):
                break
            await asyncio.sleep(.05)
        else:
            self.fail(f"Joint jog did not come to rest: {arm.read_positions()}")
        await m.set_compliant(True)
        self.assertTrue(m.snapshot()["compliant"])
        before = arm.read_positions()
        await asyncio.sleep(.25)
        self.assertLess(max(abs(arm.read_positions()[i] - x) for i, x in before.items()), .01)
        body = int(arm.model.jnt_bodyid[arm.model.joint("first_joint").id])
        try:
            with arm._lock:
                arm.data.xfrc_applied[body, 5] = .24
            await asyncio.sleep(.20)
        finally:
            with arm._lock:
                arm.data.xfrc_applied[body] = 0.
        await asyncio.sleep(.45)
        after = arm.read_positions()[1]
        self.assertGreater(abs(after - before[1]), .025)
        await m.set_compliant(False)
        await asyncio.sleep(.25)
        self.assertFalse(m.snapshot()["compliant"])
        self.assertAlmostEqual(arm.read_positions()[1], after, delta=.025)

    async def test_cartesian_at_joint_limit_reverses_without_unwinding_hidden_target(self):
        m = self.m
        lim = m.arm.limiter.limit_of(1)
        await m.set_target(1, lim.pos_max)
        await asyncio.sleep(1.6)
        await m.set_cart_mode(True)
        self.assertTrue(m.snapshot()["cart_mode"])
        start = m.arm.read_positions()[1]
        for _ in range(10):
            await m.cart_jog({"lx": 1.}, .05, .5)
        self.assertLessEqual(m.arm.get_target(1), lim.pos_max)
        await m.cart_jog({"lx": -1.}, .05, .5)
        self.assertLess(m.arm.get_target(1), start - .003)

    async def test_simulation_window_does_not_leave_a_hidden_physics_stop(self):
        m = self.m
        await m.set_window(1.0)
        self.assertGreater(m.arm.limiter.limit_of(1).pos_max, .85)
        await m.set_target(1, .76)
        for _ in range(52):
            if m.arm.read_positions()[1] > .70:
                break
            await asyncio.sleep(.05)
        else:
            self.fail(f"Joint hit a hidden physics stop at {m.arm.read_positions()[1]:.3f} rad")

    async def test_failed_teaching_save_still_stops_the_sampling_thread(self):
        m = self.m
        web.TRAJ_DIR.write_text("a file prevents creating the recording directory")
        await m.start_teaching("write failure rehearsal")
        teacher = m.teacher
        self.assertTrue(teacher.is_active)
        await asyncio.sleep(.12)
        self.assertGreater(teacher.sample_count, 1)
        try:
            await m.stop_teaching(save=True)
            self.assertFalse(teacher.is_active)
            self.assertIsNone(m.arm.get_torque_provider())
            self.assertGreater(m.arm.get_gains(1)[0], 0.)
            self.assertEqual(m.snapshot()["teaching"], "idle")
        finally:
            if teacher.is_active:
                await asyncio.to_thread(teacher.stop)


class RcmPhysicsTests(unittest.IsolatedAsyncioTestCase):
    async def test_rcm_uses_active_window_and_zero_speed_never_changes_targets(self):
        m = web.ArmWebManager()
        factory = web.create_sim_arm
        with patch.object(web, 'create_sim_arm', side_effect=lambda *a, **kw: factory(*a, stepped=True, **kw)), \
                patch.object(m, '_open_cameras'):
            await m.connect('sim', None, 921600, 99)
        self.addAsyncCleanup(m.disconnect)
        await m.enable(30., 1., .6)
        await m.set_rcm_mode(True)
        self.assertTrue(m._rcm_mode)
        with self.subTest('zero-speed commands do not move'):
            before = m.arm.get_target()
            m._rcm_tick(.01, 0., .04, factor=0.)
            self.assertEqual(m.arm.get_target(), before)
        with self.subTest('solver sees actual limits'):
            await m.set_window(.9)
            m._rcm_tick(0., 0., .04)
            for mid in web.ARM_IDS:
                lim = m.arm.limiter.limit_of(mid)
                self.assertEqual(m._rcm_solver.soft[mid], (lim.pos_min, lim.pos_max))

    async def test_pitch_moves_about_the_captured_tip_for_the_entire_sweep(self):
        import numpy as np
        from arm_control.kinematics import _rotvec_from_matrix

        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "CART_BB_DIR", Path(tmp)):
            m = web.ArmWebManager()
            factory = web.create_sim_arm

            def stepped(*args, **kwargs):
                return factory(*args, **kwargs, engine="mujoco", stepped=True)

            with patch.object(web, "create_sim_arm", stepped), patch.object(m, "_open_cameras"):
                await m.connect("sim", None, 921600, 99)
            try:
                arm = m.arm
                await m.enable(30., 1., .6)
                await m.set_rcm_mode(True)
                self.assertTrue(m._rcm_mode)
                pivot = np.asarray(m._rcm_pivot)
                jaw = arm.model.body("sim_jaw").id
                wrist = arm.model.body("fifth_Link").id
                geom = next(g for g in range(arm.model.ngeom) if arm.model.geom_bodyid[g] == jaw)
                mesh = arm.model.geom_dataid[geom]
                i = arm.model.mesh_vertadr[mesh]
                vertices = arm.model.mesh_vert[i:i + arm.model.mesh_vertnum[mesh]]
                world = vertices @ arm.data.geom_xmat[geom].reshape(3, 3).T + arm.data.geom_xpos[geom]
                basis = arm.data.xmat[wrist].reshape(3, 3)
                local = (world - arm.data.xpos[wrist]) @ basis
                ends = local[local[:, 1] <= local[:, 1].min() + .001]
                center = (ends.max(axis=0) + ends.min(axis=0)) / 2
                np.testing.assert_allclose(pivot, arm.data.xpos[wrist] + basis @ center, atol=1e-5)
                tip = arm.model.body("gripper_tip").id
                r0 = arm.data.xmat[tip].reshape(3, 3).copy()
                drift, angles = [], []

                def sample(_time, _qpos):
                    drift.append(np.linalg.norm(arm.data.xpos[tip] - pivot))
                    angles.append(np.linalg.norm(_rotvec_from_matrix(arm.data.xmat[tip].reshape(3, 3) @ r0.T)))

                arm.frame_callback = sample
                for direction in (1, -1):
                    for _ in range(55):
                        receipt = m._rcm_tick(0., direction * .013, .04)
                        self.assertTrue(receipt.get("sent"), receipt)
                        arm.advance(4)
                    arm.advance(60)
                self.assertGreater(max(angles), .27)
                self.assertLess(max(drift), .0025, f"peak drift: {max(drift) * 1000:.3f} mm")
                self.assertLess(drift[-1], .0008)
            finally:
                await m.disconnect()
