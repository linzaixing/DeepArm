import asyncio
import importlib.util
import struct
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from arm_control.arm import Arm
from arm_control.homing import home_to
from arm_control.protocol import arm_params_map
from arm_control.safety import default_limits
from arm_control.selftest_offline import MockTransport
from arm_web.app import ArmWebManager
from robstride_dynamics import Motor, RobstrideBus
from robstride_dynamics.protocol import CommunicationType
from web_demo.app import BackendManager


class ControlReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_voice_confirmation_dispatches_previously_validated_intent_once(self):
        from arm_web.app import api_voice_command

        manager = ArmWebManager()
        manager.arm = SimpleNamespace(is_enabled=True, status_line=lambda: "simulated status")
        manager.log = AsyncMock()
        model = SimpleNamespace(chat=lambda _: '{"action":"status"}')
        with patch("arm_web.app.manager", manager), patch("arm_web.app.QwenClient", return_value=model) as client:
            preview = await api_voice_command({"text": "状态", "dry_run": True, "api_key": "mock-placeholder"})
            self.assertTrue(preview["confirmation"])
            reply = await api_voice_command({"confirmation": preview["confirmation"], "text": "急停"})
            self.assertIn("simulated status", reply["reply"])
            self.assertEqual(client.call_count, 1)
            again = await api_voice_command({"confirmation": preview["confirmation"]})
            self.assertFalse(again["ok"])

    async def test_external_slider_cannot_replace_owned_target(self):
        manager = ArmWebManager()
        writes = []
        manager.arm = SimpleNamespace(is_enabled=True, set_target=lambda *args: writes.append(args))
        manager._grab_busy = True
        manager.log = AsyncMock()
        await manager.handle_message({"type": "set_target", "id": 1, "pos": .12})
        self.assertEqual(writes, [])

    async def test_failed_emergency_stop_is_not_reported_as_disabled(self):
        manager = BackendManager()

        def fail():
            raise OSError("simulated bus disconnect")

        manager.backend = SimpleNamespace(is_connected=True, enabled=True, disable=fail,
                                          read_status=lambda: {"enabled": True})
        manager._log = AsyncMock()
        self.assertFalse(await manager.emergency_stop())
        self.assertEqual(manager._snapshot()["stop_state"], "unconfirmed")
        self.assertTrue(manager._snapshot()["enabled"])
        self.assertIn("STOP_UNCONFIRMED", str(manager._log.call_args_list))

    async def test_position_demo_cleanup_disables_after_writing_reference(self):
        manager = BackendManager()
        backend = SimpleNamespace(is_connected=True, enabled=True, run_mode=1,
                                  read_status=lambda: {"enabled": backend.enabled})
        backend.disable = lambda: setattr(backend, "enabled", False)
        manager.backend = backend
        await manager._safe_zero()
        self.assertFalse(backend.enabled)
        self.assertEqual(manager._snapshot()["stop_state"], "disabled")

    async def test_stop_keeps_ownership_until_in_flight_demo_write_finishes(self):
        manager = BackendManager()
        manager._log = AsyncMock()
        active, release = threading.Event(), threading.Event()

        def worker():
            active.set()
            release.wait(1)

        manager._demo_task = asyncio.create_task(manager._demo_io(worker))
        try:
            self.assertTrue(await asyncio.to_thread(active.wait, .4))
            stopping = asyncio.create_task(manager.stop_demo())
            await asyncio.sleep(.03)
            self.assertFalse(stopping.done())
            self.assertIsNotNone(manager._demo_task)
        finally:
            release.set()
        await stopping
        self.assertIsNone(manager._demo_task)


class FeedbackReviewTests(unittest.TestCase):
    def test_passive_joint_does_not_silently_continue_when_compensation_fails(self):
        params = arm_params_map()
        arm = Arm(MockTransport({1: .2}, params), default_limits([1]), params)
        self.addCleanup(arm.disable)
        arm.enable(settle=.04, verbose=False)

        def fail(_):
            raise RuntimeError("simulated loss of support model")

        arm.set_torque_provider(SimpleNamespace(compute_all=fail))
        arm.set_gains(1, 0., .5)
        deadline = time.monotonic() + .4
        while arm.is_running and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertFalse(arm.is_running)
        self.assertTrue(any("GRAVITY_PROVIDER" in message for message in arm.get_errors()))

    def test_closed_ws_client_forgets_previous_connection_snapshot(self):
        path = Path(__file__).resolve().parents[1] / "lerobot_robot_deeparm/lerobot_robot_deeparm/ws_client.py"
        spec = importlib.util.spec_from_file_location("deeparm_ws_for_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        client = module.DeepArmWsClient("ws://127.0.0.1:1/ws")
        client._ready.set()
        client._ready_error = "old error"
        client._handle('{"type":"state","enabled":true}')
        self.assertIsNotNone(client.latest())
        client.close()
        self.assertIsNone(client.latest())
        self.assertFalse(client._ready.is_set())
        self.assertIsNone(client._ready_error)

    def test_serial_diagnostic_import_has_no_device_side_effect(self):
        path = Path(__file__).resolve().parents[1] / "test_com.py"
        spec = importlib.util.spec_from_file_location("deeparm_com_diagnostic", path)
        module = importlib.util.module_from_spec(spec)
        with patch.object(RobstrideBus, "connect", side_effect=AssertionError("diagnostic must not connect on import")):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.main))

    def test_status_ignores_feedback_from_another_motor(self):
        bus = RobstrideBus("audit", {"j": Motor(1, "rs-01")})
        foreign = struct.pack(">HHHH", 32767, 32767, 32767, 999)
        own = struct.pack(">HHHH", 32767, 32767, 32767, 301)
        replies = deque([(2, 2, bus.host_id, foreign), (2, 1, bus.host_id, own)])
        bus.receive = lambda timeout: replies.popleft() if replies else None
        self.assertAlmostEqual(bus.receive_status_frame("j")[-1], 30.1)

    def test_parameter_reply_requires_both_id_and_index_and_uses_unsigned(self):
        bus = RobstrideBus("audit", {"j": Motor(1, "rs-01")})
        bus.transmit = lambda *unused: None
        msg = CommunicationType.READ_PARAMETER
        replies = deque([(msg, 2, bus.host_id, struct.pack("<HHHH", 11, 0, 4, 0)),
                         (msg, 1, bus.host_id, struct.pack("<HHHH", 12, 0, 5, 0)),
                         (msg, 1, bus.host_id, struct.pack("<HHHH", 11, 0, 50000, 0))])
        bus.receive = lambda timeout: replies.popleft() if replies else None
        self.assertEqual(bus.read("j", (11, np.uint16, "unsigned")), 50000)

    def test_homing_invalid_target_never_starts_and_timeout_replaces_target(self):
        params = arm_params_map()
        arm = Arm(MockTransport({1: .2}, params), default_limits([1]), params)
        self.addCleanup(arm.disable)
        arm.enable(settle=.04, verbose=False)
        initial = arm.get_target(1)
        bad = home_to(arm, {1: 9.}, joint_timeout=.02, verbose=False)
        self.assertIn("HOME_LIMIT", bad["reason"])
        self.assertEqual(initial, arm.get_target(1))
        timeout = home_to(arm, {1: .9}, joint_timeout=.05, verbose=False)
        self.assertFalse(timeout["ok"])
        self.assertLess(arm.get_target(1), .25)
