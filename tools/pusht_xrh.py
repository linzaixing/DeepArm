"""Drive DeepArm PushT through stock XR Cerebellum HTTP/MCP, not direct gRPC."""

import argparse
import base64
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def post(base, path, payload):
    request = Request(base + path, json.dumps(payload).encode(), {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Origin": base,
    })
    try:
        with urlopen(request, timeout=15) as response:
            text = response.read().decode()
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error
    if text.lstrip().startswith("{"):
        return json.loads(text)
    responses = [json.loads(line[5:].strip()) for line in text.splitlines() if line.startswith("data:")]
    return responses[-1]


def target(instance, capability):
    return {"instance_id": instance, "capability": capability}


def rap(base, op, params, **options):
    envelope = post(base, "/mcp", {"jsonrpc": "2.0", "id": uuid4().hex, "method": "tools/call", "params": {
        "name": "rap", "arguments": {"op": op, "params": params, **options},
    }})
    if "error" in envelope:
        raise RuntimeError(envelope["error"])
    result = envelope["result"]
    contents = result.get("content", [])
    record = result.get("structuredContent")
    if record is None:
        record = json.loads(next(item["text"] for item in contents if item["type"] == "text"))
    if result.get("isError") or record.get("ok") is False:
        raise RuntimeError(json.dumps(record, ensure_ascii=False))
    return record, [item for item in contents if item["type"] == "image"]


def values(record, capability):
    return next(sample["values"] for sample in record["frame"]["samples"]
                if sample["target"]["capability"] == capability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:15506", help="Cerebellum platform base URL")
    parser.add_argument("--runtime", default="deeparm-pusht", help="registered System0 identity")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("register").add_argument("--address", default="127.0.0.1:15555")
    subcommands.add_parser("describe")
    subcommands.add_parser("observe").add_argument("--image", type=Path)
    for name in ("try", "push"):
        command = subcommands.add_parser(name)
        command.add_argument("--episode", required=True)
        command.add_argument("--revision", required=True, type=int)
        command.add_argument("--side", required=True, type=int)
        command.add_argument("--fraction", required=True, type=float)
        command.add_argument("--angle", required=True, type=float)
        command.add_argument("--distance", required=True, type=float)
        command.add_argument("--note", default="")
        if name == "push":
            command.add_argument("--request-id", required=True, help="unique action ID; reuse only for the same action")
    args = parser.parse_args()
    base, runtime = args.url.rstrip("/"), args.runtime
    try:
        if args.command == "register":
            record = post(base, "/system0/configure", {"id": runtime, "motion_addr": args.address,
                          "role": "executor", "label": "DeepArm PushT"})
            if not record.get("ok"):
                raise RuntimeError(record.get("error") or "System0 registration failed")
            output = {"ok": True, "runtime": record.get("connected"), "address": args.address}
        elif args.command == "describe":
            output, _ = rap(base, "describe", {"runtime": runtime, "view": "agent"})
        elif args.command == "observe":
            targets = [target("robot", "pusht_state")]
            if args.image:
                targets.append(target("camera.front", "rgb"))
            record, images = rap(base, "obs" if args.image else "state", {"runtime": runtime, "targets": targets},
                                 **({"return_mode": "inline"} if args.image else {}))
            output = values(record, "pusht_state")
            if args.image:
                if len(images) != 1 or images[0].get("mimeType") != "image/jpeg":
                    raise RuntimeError("Cerebellum did not return the expected inline JPEG")
                args.image.write_bytes(base64.b64decode(images[0]["data"], validate=True))
                output = {**output, "image": str(args.image)}
        else:
            choice = {"episode_id": args.episode, "revision": args.revision, "side": args.side,
                      "fraction": args.fraction, "angle": args.angle, "distance": args.distance, "note": args.note}
            if args.command == "try":
                record, _ = rap(base, "state", {"runtime": runtime,
                                "targets": [target("robot", "pusht_preview")], "options": choice})
                output = values(record, "pusht_preview")
            else:
                output, _ = rap(base, "call", {"machine_id": runtime, **target("robot", "pusht_push"),
                                "input": choice, "request_id": args.request_id, "confirm": True}, confirm=True)
        print(json.dumps(output, ensure_ascii=False))
    except (RuntimeError, ValueError, KeyError, StopIteration, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
