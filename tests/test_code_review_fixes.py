import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from arm_control.arm import Arm
from arm_control.capabilities import simulation_capabilities
from arm_control.collision import CollisionError, SelfCollisionChecker
from arm_control.protocol import CommType, arm_params_map, build_can_id, float_to_uint
from arm_control.safety import SafetyLimiter, default_limits
from arm_web.app import ArmWebManager


class FailedEstopArm:
    is_enabled = True
    is_running = True
    loop_count = 0
    stop_state = "unconfirmed"
    limiter = SafetyLimiter([])

    def emergency_stop(self, verbose=True):
        pass

    def heartbeat_age(self):
        return 0.0

    def get_feedback(self):
        return {}

    def get_target(self):
        return {}

    def get_issues(self):
        return {}


class CodeReviewFixesTests(unittest.IsolatedAsyncioTestCase):
    async def test_arm_web_estop_logs_unconfirmed_when_stop_send_fails(self):
        mgr = ArmWebManager()
        mgr.arm = FailedEstopArm()
        mgr.mode = "hardware"
        await mgr.estop()
        self.assertTrue(any("STOP_UNCONFIRMED" in line for line in mgr._logs), mgr._logs)

    def test_arm_parse_feedback_uses_decoded_can_id_without_raw_bytes(self):
        params = arm_params_map()
        arm = Arm(SimpleNamespace(use_uart2can=True), default_limits(), params)
        p = params[1]
        payload = (
            float_to_uint(0.25, p.p_min, p.p_max).to_bytes(2, "big")
            + float_to_uint(0.0, p.v_min, p.v_max).to_bytes(2, "big")
            + float_to_uint(0.0, p.t_min, p.t_max).to_bytes(2, "big")
            + (315).to_bytes(2, "big")
        )
        can_id = build_can_id(CommType.FEEDBACK, (2 << 14) | 1, 0xFD)
        fb = arm._parse_feedback({"can_id": can_id, "payload": payload}, 1)
        self.assertIsNotNone(fb)
        self.assertEqual(fb["motor_id"], 1)
        self.assertAlmostEqual(fb["position_rad"], 0.25, places=3)

    def test_collision_validate_trajectory_rejects_incomplete_joint_columns(self):
        checker = SelfCollisionChecker()
        incomplete = {"ids": [1, 2, 3, 4], "samples": [{"t": 0.0, "q": [0.0, 0.0, 0.0, 0.0]}]}
        with self.assertRaises(CollisionError):
            checker.validate_trajectory(incomplete)

    def test_pusht_live_does_not_commit_journal_when_image_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session.json"
            bad_image_dir = root / "missing_dir" / "step-1.png"
            env = {**os.environ, "SDL_AUDIODRIVER": "dummy", "SDL_VIDEODRIVER": "dummy"}

            def run_cli(*args):
                return subprocess.run(
                    [sys.executable, "-m", "arm_control.pusht_live", "--session", str(session), *args],
                    cwd=Path(__file__).resolve().parents[1],
                    env=env,
                    capture_output=True,
                    text=True,
                )

            start = run_cli("start", "rotation")
            self.assertEqual(start.returncode, 0, start.stderr)
            before = json.loads(session.read_text())
            self.assertEqual(len(before["events"]), 0)

            failed = run_cli(
                "push", "--revision", "0", "--side", "1", "--fraction", "0.48",
                "--angle", "18", "--distance", "38", "--image", str(bad_image_dir),
            )
            self.assertNotEqual(failed.returncode, 0)
            after = json.loads(session.read_text())
            self.assertEqual(after, before)

    def test_pusht_rap_describe_env_reports_current_task_and_switch_mode(self):
        from arm_control.pusht_rap import PushTAdapter

        adapter = PushTAdapter("rotation")
        self.addCleanup(adapter.close)
        env = adapter.describe_env()
        self.assertEqual(env["current_task"], "rotation")
        self.assertEqual(env["task_switch"], "reset")

    def test_arm_web_list_traj_marks_untagged_legacy_files_unreplayable(self):
        mgr = ArmWebManager()
        items = {row["name"]: row for row in mgr.list_traj()}
        self.assertIn("teach_20260924_021928.json", items)
        self.assertFalse(items["teach_20260924_021928.json"]["hardware_replayable"])
        self.assertIsNone(items["teach_20260924_021928.json"]["frame"])

    def test_simulation_capabilities_waits_for_valid_initial_feedback(self):
        with simulation_capabilities() as caps:
            status = caps.joint_status()
            self.assertTrue(all(row["feedback_valid"] for row in status["joints"]))
