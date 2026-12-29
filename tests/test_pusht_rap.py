import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("rap"), "requires upstream XR-Harness rap-runtime")
class PushTRapTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_client_observes_previews_writes_and_rejects_stale_revision(self):
        from rap.client import Client
        from rap.model import dictionary, struct
        from rap.protocol import rap_pb2 as pb
        from rap.server import start_server

        from arm_control.pusht_rap import make_runtime

        runtime = make_runtime("rotation", "test-pusht")
        server, port = await start_server(runtime)
        self.addAsyncCleanup(server.stop, 0)
        self.addAsyncCleanup(runtime.close)
        async with Client(f"127.0.0.1:{port}") as client:
            description = await client.describe(timeout=3)
            self.assertEqual(description.runtime_id, "test-pusht")
            declared = {(c.instance_id, c.capability) for c in description.capabilities}
            self.assertIn(("camera.front", "rgb"), declared)
            self.assertIn(("robot", "pusht_push"), declared)

            async def read(target, options=None):
                response = [frame async for frame in client.read(pb.ReadRequest(
                    targets=[pb.TargetRef(instance_id=target[0], capability=target[1])],
                    options=struct(options or {})), timeout=3)]
                return response[0].samples[0]

            before = dictionary((await read(("robot", "pusht_state"))).values)
            image = await read(("camera.front", "rgb"))
            self.assertEqual(image.encoding, "jpeg")
            self.assertTrue(image.data.startswith(b"\xff\xd8"))
            choice = dict(episode_id=before["episode_id"], revision=before["revision"],
                          side=1, fraction=0.48, angle=18, distance=38)
            preview = dictionary((await read(("robot", "pusht_preview"), choice)).values)
            self.assertTrue(preview["feasible"])
            self.assertEqual(dictionary((await read(("robot", "pusht_state"))).values), before)

            async def write(request_id, action=choice, *, instance="robot", capability="pusht_push"):
                stream = client.write(timeout=3)
                await stream.write(pb.WriteInput(request_id=request_id, targets=[pb.WriteTarget(
                    instance_id=instance, capability=capability, values=struct(action))]))
                await stream.done_writing()
                return [event async for event in stream][-1]

            receipt = await write("push-once")
            self.assertEqual(receipt.status, "succeeded")
            after = dictionary((await read(("robot", "pusht_state"))).values)
            self.assertEqual(after["revision"], 1)
            self.assertGreater(after["coverage"], before["coverage"])
            self.assertAlmostEqual(after["coverage"], preview["predicted"]["coverage"])
            self.assertEqual((await write("push-once")).operation_id, receipt.operation_id)
            rejected = await write("stale-new-request")
            self.assertEqual(rejected.status, "failed")
            self.assertIn("stale revision", rejected.error)
            self.assertEqual(dictionary((await read(("robot", "pusht_state"))).values), after)

            reset = await write("new-episode", {"task": "translation", "expected_episode_id": before["episode_id"]},
                                instance="environment", capability="reset")
            self.assertEqual(reset.status, "succeeded")
            fresh = dictionary((await read(("robot", "pusht_state"))).values)
            self.assertEqual(fresh["revision"], 0)
            self.assertNotEqual(fresh["episode_id"], before["episode_id"])
            self.assertIn("stale episode", (await write("old-episode")).error)
            self.assertEqual(dictionary((await read(("robot", "pusht_state"))).values), fresh)
