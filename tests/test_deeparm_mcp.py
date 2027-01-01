import importlib.util
import asyncio
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("mcp") and importlib.util.find_spec("numpy"),
                     "requires the DeepArm MCP simulation dependencies")
class DeepArmMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_joint_command_and_kinematics(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=sys.executable, args=["-m", "arm_control.mcp"],
                                       cwd=Path(__file__).resolve().parents[1])
        async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as client:
            await client.initialize()
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            self.assertEqual(set(tools), {"joint_status", "joint_command", "forward_kinematics", "inverse_kinematics", "cancel_motion"})
            for read_tool in ("joint_status", "forward_kinematics", "inverse_kinematics"):
                self.assertTrue(tools[read_tool].annotations.readOnlyHint)

            async def call(name, args=None):
                result = await client.call_tool(name, args or {})
                self.assertFalse(result.isError, result.content)
                return result.structuredContent

            initial = await call("joint_status")
            self.assertFalse(initial["hardware"])
            self.assertEqual([row["id"] for row in initial["joints"]], list(range(1, 7)))
            self.assertEqual([row["frame"] for row in initial["joints"]], ["urdf"] * 5 + ["motor"])
            rejected = await call("joint_command", {"targets": [
                {"id": 1, "position_rad": .08}, {"id": 6, "position_rad": -1.}]})
            self.assertFalse(rejected["accepted"])
            unchanged = await call("joint_status", {"joint_ids": [1]})
            self.assertEqual(unchanged["joints"][0]["target_rad"], initial["joints"][0]["target_rad"])

            q = [.08, .0, .0, .0, .0]
            fk = await call("forward_kinematics", {"joint_angles_rad": q})
            self.assertEqual((fk["base_frame"], fk["tool_frame"]), ("base_link", "tool_tcp"))
            ik = await call("inverse_kinematics", {"pose": fk["pose"], "seed_rad": q})
            self.assertTrue(ik["converged"], ik)
            self.assertLess(ik["position_error_m"], 1e-6)
            receipt = await call("joint_command", {"targets": ik["targets"] + [{"id": 6, "position_rad": .1}]})
            self.assertTrue(receipt["accepted"], receipt)
            self.assertNotIn("reached", receipt)
            for _ in range(35):
                status = await call("joint_status", {"joint_ids": [1, 6]})
                if all(row["feedback_valid"] and abs(row["position_rad"] - row["target_rad"]) < .015
                       for row in status["joints"]):
                    break
                await asyncio.sleep(.05)
            else:
                self.fail(status)

            fk["pose"][0][3] += 2.
            unreachable = await call("inverse_kinematics", {"pose": fk["pose"], "seed_rad": q})
            self.assertFalse(unreachable["converged"])
            self.assertGreater(unreachable["position_error_m"], .5)
            self.assertNotIn("targets", unreachable)
            self.assertTrue((await call("cancel_motion"))["accepted"])
            self.assertEqual((await call("joint_status"))["motion"]["state"], "cancelled")
