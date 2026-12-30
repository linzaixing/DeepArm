# Open-RUA MuJoCo Motion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Shorten the actual TCP path and suppress rebound in the unloaded five-waypoint exercise while reporting sustained settling.

**Architecture:** Retain the atomic batch of final targets in `SimArm`. For stepped Open-RUA MuJoCo only, sample a shared joint-space progress profile before sending each reference through `SafetyLimiter`. Blend into replacement goals when the bounded splice permits, otherwise brake before starting the latest accepted goal. Verify settling from consecutive measured control ticks.

**Tech Stack:** Python, MuJoCo, Open-RUA EnvironmentService/MCP, unittest, FFmpeg.

---

- [x] Capture the existing response and run the failing motion regressions in `tests/test_open_rua_backend.py`: first-segment path ratio below 1.25; bounded and synchronized actuation through repeated, invalid and replacement requests.
- [x] Implement the progress profile in `arm_control/joint_reference.py`; add the reference-sampling hook in `arm_control/sim_arm.py`, the opt-in in `arm_control/mujoco_arm.py`, and consecutive measured-tick accounting in `arm_control/open_rua.py`.
- [x] Verify the focused backend and profile tests (`python -m unittest discover -s tests -p 'test_open_rua*.py'` with the local Open-RUA checkout), then the full DeepArm suite and Open-RUA tool composition.
- [x] Record the same five pose and gripper goals over the real HTTP MCP adapter, render recorded physics ticks and compare the two runs, preserving the original video.
