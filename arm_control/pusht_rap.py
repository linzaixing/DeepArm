"""Run DeepArm's PushT simulation as an official XR-Harness RAP v3 System0."""

import argparse
import asyncio
import signal
import time
from threading import Lock
from uuid import uuid4

import cv2
import grpc
from rap.model import ActionFailed, RapError, capability_key, dictionary, object_schema, struct
from rap.protocol import declare, rap_pb2 as pb
from rap.runtime import Runtime
from rap.server import start_server

from .pusht_agent import SUCCESS_COVERAGE
from .pusht_live import Choice, VisualSession, _edges, render_frame
from .pusht_sim import SCENARIOS

ROBOT = "robot"
CAMERA = "camera.front"
STATE = "pusht_state"
PREVIEW = "pusht_preview"
PUSH = "pusht_push"

CHOICE_FIELDS = {
    "episode_id": {"type": "string", "minLength": 1, "description": "Copy from the latest state."},
    "revision": {"type": "integer", "minimum": 0, "description": "Copy from the latest state."},
    "side": {"type": "integer", "minimum": 0, "maximum": 7, "description": "Label on a T-block edge."},
    "fraction": {"type": "number", "minimum": 0, "maximum": 1, "description": "Contact along A to B."},
    "angle": {"type": "number", "minimum": -60, "maximum": 60,
              "description": "Degrees clockwise from the inward edge normal, in the image."},
    "distance": {"type": "number", "exclusiveMinimum": 0, "maximum": 52,
                 "description": "Travel past nominal contact, in board units."},
}
NOTE = {"type": "string", "maxLength": 500}
CHOICE_SCHEMA = object_schema({**CHOICE_FIELDS, "note": NOTE}, CHOICE_FIELDS)
OBJECT = {"type": "object"}


class PushTAdapter:
    """Simulated, step-driven provider. One bounded push per RAP Write."""

    def __init__(self, scenario):
        self.session = VisualSession(scenario)
        self.episode_id = uuid4().hex
        self.lock = Lock()
        self.devices = [
            pb.Device(instance_id=ROBOT, type="robot",
                      semantics=struct({"model": "DeepArm PushT", "verification": "simulated"})),
            pb.Device(instance_id=CAMERA, type="camera", parent_id=ROBOT,
                      semantics=struct({"view": "front", "mount": "fixed_overhead", "synthetic": True})),
        ]
        facts = {"provider": "deeparm.gym_pusht/1", "verification": "simulated",
                 "board_coordinate_unit": "board_unit", "board_angle_unit": "degree",
                 "reference_frame": "pusht_board",
                 "frame_convention": "X right, Y down; positive angles clockwise"}
        self.capabilities = [
            declare("camera", CAMERA, "rgb", kind="observation", summary="PushT board overhead JPEG",
                    semantics={"encoding": "jpeg", "synthetic": True, "width": 750, "height": 750}),
            pb.Capability(instance_id=ROBOT, capability=STATE, kind="state", access="read",
                          summary="Measured T-block pose, edges, coverage and current episode/revision",
                          input=struct(object_schema()), read_options=struct(object_schema()),
                          output=struct(OBJECT), semantics=struct(facts)),
            pb.Capability(instance_id=ROBOT, capability=PREVIEW, kind="state", access="read",
                          summary="Predict exactly one specified push on a copy; no live motion",
                          input=struct(object_schema()), read_options=struct(CHOICE_SCHEMA),
                          output=struct(OBJECT), semantics=struct(facts)),
            pb.Capability(instance_id=ROBOT, capability=PUSH, kind="action", access="write",
                          summary="Execute one explicitly selected short push on this simulated board",
                          input=struct(CHOICE_SCHEMA), output=struct(OBJECT),
                          semantics=struct({**facts, "completion": "step_executed",
                              "result": "One attempted contact and withdrawal; confirm goal through a fresh Read."})),
        ]

    def status(self):
        return {capability_key(cap): ("available", "") for cap in self.capabilities}

    def _state(self):
        return {**self.session.observe(), "episode_id": self.episode_id,
                "edges": _edges(self.session.sim.env)}

    def _choice(self, values):
        if values["episode_id"] != self.episode_id:
            raise ValueError("stale episode; read pusht_state again")
        return int(values["revision"]), Choice(int(values["side"]), values["fraction"],
                                                values["angle"], values["distance"])

    def _read(self, request):
        with self.lock:
            stamp = time.time_ns()
            state = self._state()
            samples = []
            for target in request.targets:
                sample = pb.Sample(target=target, timestamp_unix_ns=stamp, clock_id="deeparm-pusht:unix",
                                   frame_id="pusht_board", timestamp_source="simulated")
                if target.capability == "rgb":
                    ok, image = cv2.imencode(".jpg", render_frame(self.session.sim.env, state))
                    if not ok:
                        raise RapError(grpc.StatusCode.UNAVAILABLE, "JPEG encoding failed")
                    sample.data, sample.encoding = image.tobytes(), "jpeg"
                else:
                    value = state
                    if target.capability == PREVIEW:
                        options = dictionary(request.options)
                        try:
                            revision, choice = self._choice(options)
                            value = self.session.try_push(revision, choice, options.get("note", ""))
                        except ValueError as exc:
                            raise RapError(grpc.StatusCode.FAILED_PRECONDITION, str(exc)) from exc
                    sample.values.CopyFrom(struct(value))
                    sample.encoding = "application/json"
                samples.append(sample)
            return samples

    async def read_request_async(self, request):
        return await asyncio.to_thread(self._read, request)

    def validate(self, targets):
        if len(targets) != 1 or (targets[0]["instance_id"], targets[0]["capability"]) != (ROBOT, PUSH):
            raise ValueError("expected exactly one PushT write target")

    def execute(self, targets, context):
        with self.lock:
            context.checkpoint()
            action = targets[0]["action"]
            revision, choice = self._choice(action)
            observed = self.session.push(revision, choice, action.get("note", ""), checkpoint=context.checkpoint)
            receipt = {"episode_id": self.episode_id, "revision": observed["revision"],
                       "contacts": self.session.events[-1]["contacts"]}
            if not receipt["contacts"] or observed["coverage"] is None:
                raise ActionFailed("push did not produce confirmed contact and stable withdrawal", receipt)
            return {"completion": "step_executed", **receipt}

    def stop(self, reason):
        # The simulator only advances on requested ticks. Runtime cancels the
        # active ActionContext; each tick checks it before advancing physics.
        pass

    def close(self):
        with self.lock:
            self.session.__exit__()

    def describe_env(self):
        return {"backend": "deep-arm-gym-pusht", "verification": "simulated", "tasks": list(SCENARIOS),
                "current_task": self.session.scenario, "task_switch": "reset",
                "score_range": [0, 1], "score_source": "measured geometric overlap after withdrawal",
                "success_threshold": SUCCESS_COVERAGE, "step_unit": "submitted short push", "seeds": [0],
                "reset_options": object_schema()}

    def get_env_state(self, include_score=False):
        with self.lock:
            state = self._state()
            result = {"episode_id": self.episode_id, "task": self.session.scenario, "seed": 0,
                      "steps": state["revision"], "success": state["success"], "done": state["success"]}
            if include_score:
                result["score"] = {"episode_id": self.episode_id, "score": state["coverage"],
                                   "success": state["success"]}
            return result

    def reset_env(self, *, seed, task, expected_episode_id, options):
        with self.lock:
            if options or seed not in (None, 0) or (task and task not in SCENARIOS):
                raise ValueError("use a declared PushT scenario, seed 0, and no reset options")
            if expected_episode_id and expected_episode_id != self.episode_id:
                raise ValueError("stale episode")
            new_session = VisualSession(task or self.session.scenario)
            self.session.__exit__()
            self.session = new_session
            self.episode_id = uuid4().hex
            return {"episode_id": self.episode_id, "task": self.session.scenario, "seed": 0,
                    "steps": 0, "success": False, "done": False}


def make_runtime(scenario="rotation", runtime_id="deeparm-pusht"):
    adapter = PushTAdapter(scenario)
    return Runtime(adapter.capabilities, adapter, adapter, devices=adapter.devices,
                   runtime_id=runtime_id, env=adapter, read_timeout_s=2)


async def _serve(args):
    runtime = make_runtime(args.scenario, args.runtime_id)
    server, port = await start_server(runtime, bind=args.bind)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopped.set)
    print(f"{args.runtime_id} (PushT simulation) listening on {args.bind.rsplit(':', 1)[0]}:{port}", flush=True)
    try:
        await stopped.wait()
    finally:
        await runtime.close()
        await server.stop(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1:50055")
    parser.add_argument("--runtime-id", default="deeparm-pusht")
    parser.add_argument("--scenario", choices=SCENARIOS, default="rotation")
    asyncio.run(_serve(parser.parse_args()))


if __name__ == "__main__":
    main()
