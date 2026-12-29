# DeepArm MuJoCo PushT Implementation Plan

**Goal:** Verify a DeepArm URDF-driven push with genuine wrist-mounted tool contact and produce a dual-view recording.

**Architecture:** `arm_control/pusht_mujoco.py` builds a separate MuJoCo scene from the checked-in URDF and implements bounded five-axis tip IK, actuator tracking, and contact evidence. The existing 2D and RAP examples stay as separate baselines. No real device is opened.

**Tech Stack:** CPU MuJoCo 3.3.7, NumPy, Shapely, software OpenGL via Xvfb and FFmpeg.

- [x] Verify direct URDF `tool_tcp` poses against the NumPy implementation at 22 joint configurations and verify the new tip Jacobian against finite differences.
- [x] Add the robot, wrist push tool, tabletop and free T-shaped rigid body to the same physics model. Follow a checked approach/contact/withdrawal sequence using continuous actuator targets only; record pusher–block contact and reject unintended collisions.
- [x] Render oblique and overhead views from the measured physics state. Seven pushes moved the block 8.12 mm, turned it 27.20°, and raised overlap from 40.78% to 99.14%.
