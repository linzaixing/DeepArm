import unittest

import numpy as np

from arm_control.capabilities import ArmCapabilities, simulation_capabilities


class MotionSessionTests(unittest.TestCase):
    def test_feedback_not_polling_earns_settled_and_cancel_retires_old_goal(self):
        with simulation_capabilities(stepped=True) as api:
            self.assertTrue(api.joint_command([(1, .3)])['accepted'])
            api.backend.advance(15)
            before = api.joint_status([1])['motion']
            self.assertEqual(before['state'], 'executing')
            self.assertGreater(api.backend.limiter.last_command(1), 0.)
            self.assertLess(api.backend.limiter.last_command(1), .03)
            self.assertTrue(api.joint_command([(1, .3)])['accepted'])
            for _ in range(10):
                self.assertEqual(api.joint_status([1])['motion'], before)
            self.assertTrue(api.cancel_motion()['accepted'])
            goal = api.backend.get_target(1)
            self.assertNotEqual(goal, .3)
            api.backend.advance(250)
            result = api.joint_status([1])['motion']
            self.assertEqual(result['state'], 'cancelled')
            self.assertIs(result['stop_confirmed'], True)
            self.assertAlmostEqual(api.backend.read_positions()[1], goal, delta=.015)

    def test_one_backend_has_one_motion_session(self):
        with simulation_capabilities(stepped=True) as api:
            other = ArmCapabilities(api.backend)
            api.joint_command([(1, .1)])
            self.assertEqual(other.joint_status()['motion'], api.joint_status()['motion'])

    def test_invalid_feedback_cannot_leave_a_confirmed_stop_in_the_snapshot(self):
        with simulation_capabilities(stepped=True) as api:
            api.joint_command([(1, 0.)])
            api.backend.advance(15)
            self.assertIs(api.joint_status([1])['motion']['stop_confirmed'], True)
            with api.backend._lock:
                api.backend._feedback_times.pop(1)
            status = api.joint_status([1])
            self.assertFalse(status['joints'][0]['feedback_valid'])
            self.assertIsNone(status['motion']['stop_confirmed'])
            self.assertFalse(api.cancel_motion()['accepted'])
            self.assertEqual(api.joint_status([1])['motion']['state'], 'faulted')


class MotionAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_and_open_rua_use_the_same_sampled_synchronized_reference(self):
        from mcp.shared.memory import create_connected_server_and_client_session
        from uni_robot_agent.services.environment.contracts import NativeCommand

        from arm_control.mcp import create_server
        from arm_control.open_rua import DeepArmEnvironmentBackend

        rua = DeepArmEnvironmentBackend(step_settle_s=.1)
        self.addCleanup(rua.close)
        targets = [(1, .18), (3, -.09)]
        applied = lambda arm: [arm.limiter.last_command(mid) for mid, _ in targets]
        with simulation_capabilities(stepped=True) as api:
            async with create_connected_server_and_client_session(create_server(api)) as client:
                result = await client.call_tool('joint_command', {'targets': [
                    {'id': mid, 'position_rad': goal} for mid, goal in targets]})
                self.assertTrue(result.structuredContent['accepted'])
                for _ in range(15):
                    receipt = rua.step_native(NativeCommand(values=[v for pair in targets for v in pair]))
                    api.backend.advance(10)
                    np.testing.assert_allclose(applied(rua.sim), applied(api.backend), atol=1e-12)
                    reply = await client.call_tool('joint_status')
                    self.assertEqual(reply.structuredContent['motion']['stop_confirmed'], receipt.stop_confirmed)
                self.assertIs(receipt.stop_confirmed, True)
