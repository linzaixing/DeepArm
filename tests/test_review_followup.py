import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from arm_control.arm import Arm
from arm_control.protocol import CommType, arm_params_map
from arm_control.safety import default_limits
from arm_control.selftest_offline import MockTransport
from arm_web.app import ArmWebManager, build_limits
from arm_web.sim_arm import SimArm


class ReviewFollowupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.manager = manager = ArmWebManager()
        manager.mode = "sim"
        manager.log = AsyncMock()
        center = dict.fromkeys(range(1, 7), 0.)
        manager.arm = SimArm(build_limits(center, .6), loop_hz=100.)
        await manager.enable(30., 1., .6)
        self.addCleanup(manager.arm.disable)

    async def test_gains_cannot_restore_stiffness_during_teaching_or_touch_gripper(self):
        m = self.manager
        m._compliant = True
        m.arm.set_gains(1, 0., .05)
        await m.set_gains(20., 1.)
        self.assertEqual(m.arm.get_gains(1)[0], 0.)
        m._compliant = False
        original = m.arm.get_gains(6)
        await m.set_gains(22., 1.)
        self.assertEqual(m.arm.get_gains(1)[0], 22.)
        self.assertEqual(m.arm.get_gains(6), original)

    async def test_gripper_cannot_interrupt_grab_and_new_move_cancels_old_monitor(self):
        m = self.manager
        m._grab_busy = True
        before = m.arm.get_target(6)
        await m.gripper("close")
        self.assertEqual(m.arm.get_target(6), before)
        m._grab_busy = False
        await m.gripper("close")
        old = m._grasp_task
        await m.gripper("open")
        await asyncio.sleep(0)
        self.assertTrue(old.cancelled())

    async def test_home_timeout_does_not_disable(self):
        m = self.manager
        m._home[1] = .4
        m.disable = AsyncMock()
        with patch("arm_web.app.HOME_DISABLE_TIMEOUT", .03):
            await m.home_disable()
        m.disable.assert_not_awaited()
        self.assertTrue(m.enabled)

    async def test_software_disabled_does_not_mean_drive_confirmed(self):
        class FailedStop(MockTransport):
            def send(self, command, *args, **kwargs):
                if command == CommType.DISABLE:
                    raise OSError("simulated link failure")
                return super().send(command, *args, **kwargs)

        params = arm_params_map()
        arm = Arm(FailedStop({1: .2}, params), default_limits([1]), params)
        self.manager.arm = arm
        self.manager.mode = "hardware"
        arm.enable(settle=.04, verbose=False)
        arm.disable()
        state = self.manager.snapshot()
        self.assertFalse(state["enabled"])
        self.assertEqual(state["stop_state"], "unconfirmed")
