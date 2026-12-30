# Shared IK and MuJoCo Implementation Plan

> **For agentic workers:** Use executing-plans to verify each step in order.

**Goal:** Unify the inverse kinematics iteration and make the physical MuJoCo model the mechanical-arm simulation default.

**Architecture:** `kinematics.py` owns numeric iteration, while the caller supplies its task-space error and Jacobian. The MuJoCo arm backend reuses the existing feedback and command lifecycle with model-based stepping and is shared by the Open-RUA, MCP, web and LeRobot entry points. The PushT scene retains its independently defined push tip and contact checks.

**Tech Stack:** Python, NumPy, MuJoCo 3.3.x, Open-RUA, FFmpeg.

1. Add `tests/test_kinematics_solver.py`; verify strict convergence, retention of position-valid candidates, reordered Jacobian and near-half-turn orientation. Fix and reuse `solve_dls` from `Scene._solve`. Run both the solver tests and `test_pusht_mujoco.py`.
2. Add `arm_control/mujoco_arm.py` with URDF model loading, model-state integration, stepped/realtime operation, and an explicit lightweight fallback. Test physical stepping/default selection, then connect `open_rua.py`, `capabilities.py`, `arm_web/app.py`, and LeRobot’s local simulator adapter.
3. Re-run DeepArm tests with MuJoCo and Open-RUA. Record the five-waypoint acceptance via the existing HTTP MCP bridge with per-step MuJoCo frames, and rerender the seven-push contact demo. Check both videos and publish the runtime and reproduction instructions.
