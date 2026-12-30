import math
import sys
import threading
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

UNI_RUA_ROOT = Path(__file__).resolve().parents[2] / "uni-robot-agent"
if UNI_RUA_ROOT.is_dir() and str(UNI_RUA_ROOT) not in sys.path:
    sys.path.insert(0, str(UNI_RUA_ROOT))


@unittest.skipUnless(UNI_RUA_ROOT.is_dir(), "requires local uni-robot-agent checkout")
class OpenRuaBackendTests(unittest.TestCase):
    def test_repeated_joint_goal_tracks_a_smooth_path_and_stays_settled(self):
        import numpy as np
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import NativeCommand

        backend = DeepArmEnvironmentBackend(step_settle_s=.4)
        self.addCleanup(backend.close)
        sim = backend.sim
        tip = sim.model.body("tool_tcp").id
        points = [sim.data.xpos[tip].copy()]
        sim.frame_callback = lambda _t, _q: points.append(sim.data.xpos[tip].copy())
        goal = [.19, -.20, .32, .10, -.16, 0.]
        command = NativeCommand(values=[v for pair in enumerate(goal, 1) for v in pair])
        receipts = [backend.step_native(command) for _ in range(6)]
        self.assertTrue(all(receipt.accepted for receipt in receipts))
        self.assertIsNone(receipts[0].stop_confirmed)
        actual = receipts[-1].state.arms["arm"].joints
        np.testing.assert_allclose(actual, goal[:5], atol=.01)
        displacement = np.linalg.norm(points[-1] - points[0])
        path = sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        self.assertLess(path / displacement, 1.25, f"path={path:.4f}, displacement={displacement:.4f}")
        self.assertIs(receipts[-1].stop_confirmed, True)
        self.assertGreaterEqual(receipts[-1].diagnostics["settled_duration_s"], .15)

    def test_joint_reference_keeps_limits_when_retargeted_in_motion(self):
        import numpy as np
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import NativeCommand

        backend = DeepArmEnvironmentBackend(step_settle_s=.2)
        self.addCleanup(backend.close)
        sim = backend.sim
        ids = sim.ids
        positions = [np.zeros(6)]
        velocities = [np.zeros(6)]
        integrate = sim._integrate_batch

        def sample(commands, dt):
            positions.append(np.array([commands[mid]["pos"] for mid in ids]))
            velocities.append(np.array([commands[mid]["vel"] for mid in ids]))
            integrate(commands, dt)

        sim._integrate_batch = sample
        first = backend.step_native(NativeCommand(values=[1, .5, 3, .25, 6, 1.2]))
        self.assertTrue(first.accepted)
        self.assertIsNone(first.stop_confirmed)
        self.assertGreater(positions[-1][0], 0.)
        np.testing.assert_allclose(positions[-1][[0, 2, 5]] / [.5, .25, 1.2],
                                   np.full(3, positions[-1][0] / .5))
        rejected = backend.step_native(NativeCommand(values=[1, -.25, 6, 2.]))
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.state.state_version, first.state.state_version)
        self.assertEqual(len(positions), 21)
        self.assertEqual(sim.get_target(1), .5)

        for _ in range(14):
            last = backend.step_native(NativeCommand(values=[1, -.25]))
            self.assertTrue(last.accepted)
        np.testing.assert_allclose(positions[-1], [-.25, 0., .25, 0., 0., 1.2], atol=1e-9)
        limits = np.array([sim.limiter.limit_of(mid).max_vel for mid in ids])
        np.testing.assert_array_less(abs(np.diff(positions, axis=0)).max(axis=0), limits * .01 + 1e-9)
        np.testing.assert_array_less(abs(np.diff(velocities, axis=0)).max(axis=0),
                                    np.array([2.] * 5 + [8.]) * .01 + 1e-9)
        # Bound the applied position's second difference as well as the velocity term.
        np.testing.assert_array_less(abs(np.diff(positions, n=2, axis=0)).max(axis=0),
                                    np.array([2.] * 5 + [8.]) * .01**2 + 1e-9)
        self.assertIs(last.stop_confirmed, True)

    def test_stop_requires_consecutive_physics_ticks(self):
        from arm_control.open_rua import DeepArmEnvironmentBackend
        from uni_robot_agent.services.environment.contracts import NativeCommand

        backend = DeepArmEnvironmentBackend(step_settle_s=.05)
        self.addCleanup(backend.close)
        hold = NativeCommand(values=[1, 0.])
        first = backend.step_native(hold)
        self.assertIsNone(first.stop_confirmed)
        self.assertEqual(backend.read_state().state_version, first.state.state_version)
        self.assertIsNone(backend.step_native(hold).stop_confirmed)
        last = backend.step_native(hold)
        self.assertIs(last.stop_confirmed, True)
        self.assertAlmostEqual(last.diagnostics["settled_duration_s"], .15)
        move = backend.step_native(NativeCommand(values=[1, .25]))
        self.assertIsNone(move.stop_confirmed)
        self.assertEqual(move.diagnostics["settled_duration_s"], 0.)

    def test_repeating_a_pose_preserves_its_joint_endpoint(self):
        import numpy as np
        from arm_control.open_rua import DeepArmEnvironmentBackend, _mat_to_wxyz
        from uni_robot_agent.services.environment.contracts import ArmCommand, Pose, PoseCommand

        backend = DeepArmEnvironmentBackend(step_settle_s=.15)
        self.addCleanup(backend.close)
        mat = np.array(backend.capabilities.forward_kinematics([.19, -.20, .32, .10, -.16])["pose"])
        command = PoseCommand(arms={"arm": ArmCommand(
            pose=Pose(position=tuple(mat[:3, 3]), quaternion=_mat_to_wxyz(mat[:3, :3])), gripper=1.)})
        first = backend.step_pose(command)
        self.assertTrue(first.accepted, first.diagnostics)
        goal = backend.sim.get_target()
        for _ in range(14):
            last = backend.step_pose(command)
            self.assertTrue(last.accepted, last.diagnostics)
            self.assertEqual(backend.sim.get_target(), goal)
        self.assertIs(last.stop_confirmed, True)

    def test_final_step_does_not_move_after_receipt(self):
        from arm_control.open_rua import create_deeparm_app

        app, backend = create_deeparm_app(max_episode_steps=1, step_settle_s=0.05)
        with TestClient(app) as client:
            info = client.get("/info").json()
            response = client.post("/steps", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "last", "sequence": 1},
                "payload": {"expected_state_version": 0, "command": {"kind": "native", "values": [1, 0.45]}},
            })
            self.assertEqual(response.status_code, 200, response.text)
            receipt = response.json()
            state = receipt["state_after"]
            self.assertTrue(state["ended"])
            self.assertGreater(state["arms"]["arm"]["joints"][0], 0.0)
            self.assertIsNone(receipt["feedback"]["stop_confirmed"])
            time.sleep(0.3)  # longer than both the old motion window and the live feedback age limit
            later = backend.read_state()
            self.assertEqual(later.state_version, state["state_version"])
            self.assertEqual(later.arms["arm"].joints, state["arms"]["arm"]["joints"])
            self.assertTrue(backend.joint_status([1])["joints"][0]["feedback_valid"])

    def test_finish_claim_with_no_actions_is_not_an_environment_verdict(self):
        client, _ = self._client()
        with client:
            info = client.get("/info").json()
            response = client.post("/finish", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "finish", "sequence": 1},
                "payload": {"reason": "completion_claimed", "status": "success"},
            })
            self.assertEqual(response.status_code, 200, response.text)
            outcome = response.json()["outcome"]
            self.assertEqual(outcome["status"], "success")
            self.assertEqual(outcome["native_steps"], 0)
            self.assertIsNone(outcome["task_success"])

    def test_invalid_configuration_does_not_start_simulation_thread(self):
        from arm_control.open_rua import create_deeparm_app

        before = set(threading.enumerate())
        with self.assertRaises(ValueError):
            create_deeparm_app(max_episode_steps=0)
        self.assertFalse([t for t in threading.enumerate() if t not in before and t.name == "sim-arm-loop"])

    def _client(self):
        from arm_control.open_rua import create_deeparm_app

        app, backend = create_deeparm_app(task="reach_target", max_episode_steps=20)
        client = TestClient(app)
        self.addCleanup(client.close)
        return client, backend

    def test_info_and_atomic_read_write_round_trip(self):
        from uni_robot_agent.tools.gripper.pose import quaternion_multiply

        client, backend = self._client()
        with client:
            info = client.get("/info").json()
            self.assertEqual(info["protocol_version"], "4")
            self.assertEqual(info["environment"]["arms"][0]["name"], "arm")
            self.assertEqual(info["environment"]["metadata"]["pose_constraint"],
                             "position_and_orientation_on_reachable_5dof_poses")
            self.assertFalse(info["environment"]["cameras"][0]["has_depth"])
            self.assertFalse(info["environment"]["cameras"][0]["has_calibration"])
            self.assertEqual(info["environment"]["metadata"]["simulation_engine"], "mujoco")

            status = client.post("/atomic/joint_status", json={}).json()
            self.assertTrue(status["ok"])
            self.assertEqual(len(status["joints"]), 6)

            q = [0.08, 0.0, 0.0, 0.0, 0.0]
            fk = client.post("/atomic/fk", json={"joint_angles_rad": q}).json()
            self.assertTrue(fk["ok"])
            ik = client.post("/atomic/ik", json={"pose": fk["pose"], "seed_rad": [0.0] * 5}).json()
            self.assertTrue(ik["converged"])

            snap0 = client.get("/records?index=0").json()
            ver0 = snap0["state"]["state_version"]
            step_resp = client.post("/steps", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-1", "sequence": 1},
                "payload": {
                    "expected_state_version": ver0,
                    "command": {"kind": "native", "values": [1.0, 0.08]},
                },
            })
            self.assertEqual(step_resp.status_code, 200, step_resp.text)
            body = step_resp.json()
            self.assertTrue(body["feedback"]["accepted"])
            self.assertEqual(body["state_after"]["state_version"], ver0 + 1)

            # Stale state_version must be rejected before mutating targets
            stale = client.post("/steps", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-2", "sequence": 2},
                "payload": {
                    "expected_state_version": ver0,
                    "command": {"kind": "native", "values": [1.0, 0.0]},
                },
            })
            self.assertEqual(stale.status_code, 422)

            # Invalid batch must be rejected atomically without updating any target
            next_seq = stale.json()["error"]["details"]["next_sequence"]
            bad = client.post("/steps", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-3", "sequence": next_seq},
                "payload": {
                    "expected_state_version": ver0 + 1,
                    "command": {"kind": "native", "values": [1.0, 0.0, 6.0, -0.5]},
                },
            })
            self.assertEqual(bad.status_code, 200)
            self.assertFalse(bad.json()["feedback"]["accepted"])
            self.assertEqual(bad.json()["feedback"]["execution_outcome"], "none")
            after_bad = client.post("/atomic/joint_status", json={"joint_ids": [1]}).json()
            self.assertAlmostEqual(after_bad["joints"][0]["target_rad"], 0.08)

            # PoseCommand moves TCP via 5-DoF DLS IK
            fk_next = client.post("/atomic/fk", json={"joint_angles_rad": [0.16, 0.0, 0.0, 0.0, 0.0]}).json()
            p = fk_next["pose"]
            target_pos = [p[0][3], p[1][3], p[2][3]]
            initial_quat = snap0["state"]["arms"]["arm"]["control_pose"]["quaternion"]
            target_quat = quaternion_multiply([math.cos(.08), 0., 0., math.sin(.08)], initial_quat).tolist()
            pose_resp = client.post("/steps", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-4", "sequence": next_seq + 1},
                "payload": {
                    "expected_state_version": ver0 + 1,
                    "command": {
                        "kind": "pose",
                        "arms": {"arm": {"pose": {"position": target_pos, "quaternion": target_quat}, "gripper": 0.5}},
                        "solver": "dls",
                    },
                },
            })
            self.assertEqual(pose_resp.status_code, 200, pose_resp.text)
            self.assertTrue(pose_resp.json()["feedback"]["accepted"])

            # Capture synthetic RGB and finish cleanly
            cap = client.post("/captures", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-5", "sequence": next_seq + 2},
                "payload": {"cameras": ["front"], "high_resolution": True},
            })
            self.assertEqual(cap.status_code, 200, cap.text)
            art_id = cap.json()["cameras"]["front"]["rgb"]["artifact_id"]
            png = client.get(f"/artifacts/{art_id}")
            self.assertEqual(png.status_code, 200)
            self.assertTrue(png.content.startswith(b"\x89PNG"))

            fin = client.post("/finish", json={
                "identity": {"episode_id": info["episode_id"], "request_id": "req-6", "sequence": next_seq + 3},
                "payload": {"reason": "completion_claimed", "status": "success"},
            })
            self.assertEqual(fin.status_code, 200, fin.text)
            self.assertTrue(fin.json()["outcome"]["finished"])
            self.assertFalse(backend.sim.is_enabled)


if __name__ == "__main__":
    unittest.main()
