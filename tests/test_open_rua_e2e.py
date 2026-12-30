import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

UNI_RUA_ROOT = Path(__file__).resolve().parents[2] / "uni-robot-agent"
if UNI_RUA_ROOT.is_dir() and str(UNI_RUA_ROOT) not in sys.path:
    sys.path.insert(0, str(UNI_RUA_ROOT))


@unittest.skipUnless(UNI_RUA_ROOT.is_dir(), "requires local uni-robot-agent checkout")
class OpenRuaE2ETests(unittest.TestCase):
    def test_move_does_not_report_unreached_orientation_as_arrived(self):
        from uni_robot_agent import Session, SessionConfig
        from uni_robot_agent.tools.gripper.pose import quaternion_to_rpy

        url, _ = self._serve()
        with tempfile.TemporaryDirectory() as tmp, Session(SessionConfig(
                integration="deeparm", env_url=url, no_sam3=True, tool_profile="direct",
                tool_return_mode="immediate", output_dir=Path(tmp))) as session:
            start = session.tools.call("capture_scene").extra["state"]["arms"]["arm"]["control_pose"]
            rpy = quaternion_to_rpy(start["quaternion"])
            rpy[0] += math.pi
            result = session.tools.call("move", {
                "targets": [{"arm": "arm", "pose": [*start["position"], *rpy]}], "max_steps": 1,
            })
            self.assertFalse(result.extra["feedback"]["pose_reached"], result.extra)

    def test_refuses_wrong_service_before_assembling_tools(self):
        from arm_control.open_rua import create_deeparm_service
        from uni_robot_agent import Session, SessionConfig
        from uni_robot_agent.services.environment.routes import build_router
        from uni_robot_agent.services.hosting import HttpServer, create_app

        service, _ = create_deeparm_service()
        service._info = service.info().model_copy(update={"integration": "other-robot"})
        server = HttpServer(create_app(build_router(service), on_close=service.close))
        self.addCleanup(server.stop)
        with tempfile.TemporaryDirectory() as tmp:
            session = Session(SessionConfig(integration="deeparm", env_url=server.start_background(),
                                            no_sam3=True, output_dir=Path(tmp)))
            try:
                with self.assertRaisesRegex(ValueError, "DeepArm"):
                    session.start()
            finally:
                session.close()

    def _serve(self, *, step_settle_s=0.15):
        from uni_robot_agent.services.hosting import HttpServer
        from arm_control.open_rua import create_deeparm_app

        app, backend = create_deeparm_app(task="reach_target", max_episode_steps=30, step_settle_s=step_settle_s)
        server = HttpServer(app, host="127.0.0.1", port=0)
        url = server.start_background(timeout_s=10)
        self.addCleanup(server.stop)
        return url, backend

    def test_atomic_profile_round_trip_through_open_rua_session(self):
        from uni_robot_agent import Session, SessionConfig

        url, backend = self._serve(step_settle_s=0.4)
        with tempfile.TemporaryDirectory() as tmp:
            config = SessionConfig(
                integration="deeparm",
                env_url=url,
                no_sam3=True,
                tool_profile="atomic",
                tool_return_mode="immediate",
                output_dir=Path(tmp),
            )
            with Session(config) as session:
                names = {schema["name"] for schema in session.tools.list()}
                self.assertEqual(
                    names,
                    {
                        "joint_status", "joint_command", "forward_kinematics", "inverse_kinematics",
                        "view_env_state", "capture_scene", "list_skills", "read_skill", "finish",
                    },
                )
                initial = session.tools.call("joint_status", {})
                self.assertTrue(initial.success, initial.error)
                self.assertEqual(len(initial.extra["joints"]), 6)

                q = [0.08, 0.0, 0.0, 0.0, 0.0]
                fk = session.tools.call("forward_kinematics", {"joint_angles_rad": q})
                self.assertTrue(fk.success, fk.error)
                ik = session.tools.call("inverse_kinematics", {"pose": fk.extra["pose"], "seed_rad": [0.0] * 5})
                self.assertTrue(ik.success, ik.error)
                self.assertTrue(ik.extra["converged"])

                rejected = session.tools.call("joint_command", {
                    "targets": [{"id": 1, "position_rad": 0.08}, {"id": 6, "position_rad": -1.0}],
                })
                self.assertFalse(rejected.success)
                self.assertFalse(rejected.extra["accepted"])

                cmd = session.tools.call("joint_command", {
                    "targets": ik.extra["targets"] + [{"id": 6, "position_rad": 0.2}],
                })
                self.assertTrue(cmd.success, cmd.error)
                self.assertTrue(cmd.extra["accepted"])

                after = session.tools.call("joint_status", {"joint_ids": [1, 6]})
                self.assertTrue(after.success, after.error)
                by_id = {row["id"]: row for row in after.extra["joints"]}
                self.assertTrue(all(row["feedback_valid"] for row in by_id.values()))
                expected_j1 = ik.extra["targets"][0]["position_rad"]
                self.assertAlmostEqual(by_id[1]["target_rad"], expected_j1, places=5)
                self.assertAlmostEqual(by_id[6]["target_rad"], 0.2, places=4)
                self.assertAlmostEqual(by_id[1]["position_rad"], expected_j1, delta=0.02)
                self.assertAlmostEqual(by_id[6]["position_rad"], 0.2, delta=0.02)

                scene = session.tools.call("capture_scene", {"cameras": ["front"]})
                self.assertTrue(scene.success, scene.error)
                self.assertEqual(len(scene.images), 1)

                finished = session.tools.call("finish", {"status": "success", "summary": "reached target via atomic tools"})
                self.assertTrue(finished.success, finished.error)
                result = session.finish()
                self.assertIsNone(result.task_success)
                run_dir = Path(result.session_dir)
                self.assertTrue((run_dir / "result.json").is_file())
                self.assertTrue((run_dir / "trajectory.jsonl").is_file())
                tools_json = json.loads((run_dir / "tools.json").read_text())
                self.assertIn("joint_command", {item["name"] for item in tools_json})
            self.assertFalse(backend.sim.is_enabled)

    def test_direct_and_clean_profiles_work_against_deeparm_service(self):
        from uni_robot_agent import Session, SessionConfig
        from uni_robot_agent.tools.gripper.pose import quaternion_to_rpy

        for profile in ("direct", "clean"):
            with self.subTest(profile=profile):
                url, _backend = self._serve()
                with tempfile.TemporaryDirectory() as tmp:
                    config = SessionConfig(
                        integration="deeparm",
                        env_url=url,
                        no_sam3=True,
                        tool_profile=profile,
                        tool_return_mode="immediate",
                        output_dir=Path(tmp),
                    )
                    with Session(config) as session:
                        names = {schema["name"] for schema in session.tools.list()}
                        self.assertIn("move", names)
                        self.assertIn("hold", names)
                        self.assertIn("capture_scene", names)
                        self.assertIn("finish", names)

                        held = session.tools.call("hold", {"steps": 1})
                        self.assertTrue(held.success, held.error)
                        pose = held.extra["state"]["arms"]["arm"]["control_pose"]
                        x, y, z = pose["position"]
                        rpy = quaternion_to_rpy(pose["quaternion"])
                        yaw = .16
                        rpy[2] += yaw
                        moved = session.tools.call("move", {
                            "targets": [{"arm": "arm", "pose": [x * math.cos(yaw) - y * math.sin(yaw),
                                                                  x * math.sin(yaw) + y * math.cos(yaw), z, *rpy]}],
                            "profile": "precision",
                            "max_steps": 6,
                        })
                        self.assertTrue(moved.success, moved.error)
                        self.assertTrue(moved.extra["feedback"]["targets_reached"], moved.extra["feedback"])
                        finished = session.tools.call("finish", {"status": "success", "summary": "direct/clean verified"})
                        self.assertTrue(finished.success, finished.error)
                        result = session.finish()
                        self.assertIsNone(result.task_success)


if __name__ == "__main__":
    unittest.main()
