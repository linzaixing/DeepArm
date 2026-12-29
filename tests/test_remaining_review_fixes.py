import asyncio
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import can
import numpy as np

from arm_control.gravity import GravityError
from arm_control.teach_transform import load_kinematics
from arm_web.app import ArmWebManager
from robstride_dynamics import Motor, RobstrideBus
from robstride_dynamics.bus import RobstrideATSerialBus
from web_demo.app import BackendManager, api_ai_command
from web_demo.motor_interface import HardwareBackend


class CameraTests(unittest.IsolatedAsyncioTestCase):
    async def test_late_open_never_replaces_or_closes_new_connection_camera(self):
        m = ArmWebManager()
        opening, release = threading.Event(), threading.Event()
        cameras = {}

        class Camera:
            def __init__(self, index):
                cameras[index] = self
                self.index, self.is_open = index, False

            def open(self):
                if self.index == 1:
                    opening.set()
                    release.wait(2)
                self.is_open = True
                return True

            def close(self):
                self.is_open = False

            def info(self):
                return "mock"

            actual = {}

        with patch("arm_web.app.UsbCamera", Camera), patch("arm_web.app.CV2_AVAILABLE", True):
            await m.connect("sim", None, 921600, 1)
            old = m._cam_task
            try:
                self.assertTrue(await asyncio.to_thread(opening.wait, .5))
                await m.disconnect()
                await m.connect("sim", None, 921600, 2)
                await m._cam_task
            finally:
                release.set()
                await old
            self.assertIs(m.cam(), cameras[2])
            self.assertTrue(cameras[2].is_open)
            self.assertFalse(cameras[1].is_open)
            await m.disconnect()

    async def test_failed_mapping_does_not_schedule_camera_work(self):
        m = ArmWebManager()
        m._open_cameras = AsyncMock()
        with patch("arm_web.app.load_mapping", side_effect=GravityError("invalid")):
            await m.connect("hardware", "simulated-port", 921600, 0, mapping="invalid")
        await asyncio.sleep(0)
        m._open_cameras.assert_not_awaited()


class MotorWebTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_does_not_block_loop_and_unknown_feedback_is_not_zero(self):
        m = BackendManager()
        main = threading.get_ident()
        calls = []

        def read():
            calls.append(threading.get_ident())
            raise OSError("fixture has no feedback")

        m.backend = SimpleNamespace(is_connected=True, enabled=True, run_mode=0, read_status=read)
        with patch("web_demo.app.manager", m):
            from web_demo.app import api_status
            result = await api_status()
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(calls[0], main)
        self.assertFalse(result["feedback_valid"])
        self.assertIsNone(result["position"])

    async def test_voice_requires_confirmation_and_returns_actual_admission(self):
        m = BackendManager()
        m.backend = SimpleNamespace(is_connected=True, enabled=True)
        m.start_demo = AsyncMock(return_value=False)
        chat = AsyncMock(return_value='{"action":"gripper_grab","reply":"grasp"}')
        with patch("web_demo.app.manager", m), patch("web_demo.app._ai_chat", chat):
            payload = {"text": "test grasp", "api_key": "test-placeholder"}
            direct = await api_ai_command(payload)
            self.assertFalse(direct["ok"])
            m.start_demo.assert_not_awaited()
            preview = await api_ai_command({**payload, "dry_run": True})
            self.assertFalse(preview["executed"])
            token = {"confirmation": preview["confirmation"]}
            self.assertFalse((await api_ai_command(token))["executed"])
            self.assertFalse((await api_ai_command(token))["ok"])
            chat.assert_awaited_once()
            m.start_demo.assert_awaited_once()

    async def test_voice_preview_is_invalidated_by_stop(self):
        m = BackendManager()
        m.backend = SimpleNamespace(is_connected=True, enabled=True)
        m.start_demo = AsyncMock(return_value=True)
        chat = AsyncMock(return_value='{"action":"gripper_grab","reply":"grasp"}')
        with patch("web_demo.app.manager", m), patch("web_demo.app._ai_chat", chat):
            preview = await api_ai_command({"text": "test grasp", "dry_run": True, "api_key": "test-placeholder"})
            await m.stop_demo()
            self.assertFalse((await api_ai_command({"confirmation": preview["confirmation"]}))["ok"])
            m.start_demo.assert_not_awaited()


class CanAndKinematicsTests(unittest.TestCase):
    def test_mit_hardware_status_propagates_bus_failure(self):
        from unittest.mock import Mock

        backend = HardwareBackend.__new__(HardwareBackend)
        backend._lock = threading.Lock()
        backend._run_mode, backend._enabled = 0, True
        backend._mit_last_cmd = (0., 0., 0., 0., 0.)
        bus = Mock()
        bus.write_operation_frame.side_effect = OSError("no MIT reply")
        bus.write_and_read_operation_frame.side_effect = OSError("no MIT reply")
        backend._bus, backend._ParameterType = bus, SimpleNamespace()
        with self.assertRaisesRegex(OSError, "no MIT reply"):
            backend.read_status()

    def test_serial_frame_dlc_and_extended_flag_are_validated(self):
        adapter = RobstrideATSerialBus("fixture")
        good = adapter._encode_frame(can.Message(arbitration_id=0x020001ff, is_extended_id=True, data=b"abcdefgh"))
        self.assertEqual(adapter._decode_frame(good).data, b"abcdefgh")
        standard = bytearray(good)
        standard[5] &= ~adapter._EXT_FLAG
        self.assertIsNone(adapter._decode_frame(standard))
        bad_dlc = bytearray(good)
        bad_dlc[6] = 9
        self.assertIsNone(adapter._decode_frame(bad_dlc))

    def test_standard_and_remote_can_frames_are_not_device_traffic(self):
        bus = RobstrideBus("fixture", {"j": Motor(1, "rs-01")})
        frames = deque([can.Message(arbitration_id=0x101, is_extended_id=False, data=b"12345678"),
                        can.Message(arbitration_id=0x020001ff, is_extended_id=True, is_remote_frame=True),
                        can.Message(arbitration_id=0x020001ff, is_extended_id=True, data=b"abcdefgh")])
        bus.channel_handler = SimpleNamespace(recv=lambda timeout: frames.popleft() if frames else None)
        self.addCleanup(setattr, bus, "channel_handler", None)
        self.assertEqual(bus.receive(), (2, 1, 255, b"abcdefgh"))

    def test_target_chain_ignores_unrelated_branch_and_rejects_missing_feedback(self):
        kin = load_kinematics()
        branch = SimpleNamespace(parent="base_link", child="unrelated")
        joints = {"branch": branch, **{j.name: j for j in kin.chain}}
        self.assertEqual(kin._build_chain(joints, "base_link", "tool_tcp"), kin.chain)
        with self.assertRaisesRegex(RuntimeError, "JOINT_INPUT"):
            kin.forward_kinematics([0.] * 4)

    def test_unreachable_inverse_is_not_returned_as_a_valid_solution(self):
        kin = load_kinematics()
        seed = np.zeros(5)
        target = kin.forward_kinematics(seed)
        target[0, 3] += 2.
        result = kin.solve_ik(seed, target)
        self.assertFalse(result.converged)
        self.assertGreater(result.position_error_m, .5)
        with self.assertRaisesRegex(RuntimeError, "IK_NOT_CONVERGED"):
            kin.inverse_kinematics(seed, target)

    def test_rigid_target_and_explicit_orientation_tolerance(self):
        kin = load_kinematics()
        seed = np.zeros(5)
        target = kin.forward_kinematics(seed)
        np.testing.assert_allclose(kin.inverse_kinematics(seed, target, require_orientation=True), seed)
        target[:3, 0] *= -1  # reflection is not a valid rigid rotation
        with self.assertRaisesRegex(RuntimeError, "IK_TARGET"):
            kin.solve_ik(seed, target)
