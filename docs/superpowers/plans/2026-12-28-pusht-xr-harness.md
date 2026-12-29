# PushT XR-Harness Integration Plan

**Goal:** Register the CPU PushT simulator as a real XR-Harness System0 and use the official tools to observe, preview one proposed push, execute it, and observe the measured result.

**Architecture:** DeepArm starts upstream `rap.server.start_server` with its own simulation backend. XR Cerebellum consumes the unmodified RAP v3 endpoint through its built-in `rap` tool. The current OpenCode session is the external decision-maker; no new model service is used.

**Tech Stack:** RAP v3, upstream `X-Square-Robot/xr-harness` at `4156958d06ce5a6acf6c74662d5933430df7d534`, Python 3.12, `gym-pusht==0.1.8`.

- [x] Test the public wire with `tests/test_pusht_rap.py`: discover `camera.front.rgb` and `robot.pusht_*`; read a JPEG and measured state; preview without moving; write a caller-selected push; verify revision, execution receipts, and stale rejection.
- [x] Implement `arm_control/pusht_rap.py` as an upstream `Runtime` backend. Use the existing `VisualSession` for PushT, the shared rendered frame for JPEG and independent read-after-write for acceptance. Use per-episode and per-revision checks. The standalone simulator still has no RAP dependency.
- [x] Start stock Cerebellum in isolated local data, register the simulated System0, and run the same flow through its `/mcp` `rap` tool rather than using an imitation or direct backend call. Replay through official MCP reached 99.1358% after five confirmed pushes.
- [x] Document the pinned upstream checkout, start/registration steps, tool contracts, and recapture commands in `docs/pusht-xr-harness.md`.
