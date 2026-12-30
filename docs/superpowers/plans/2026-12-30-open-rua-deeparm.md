# Open-RUA (uni-robot-agent) 接入 DeepArm 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 移除 DeepArm 中的 XR-Harness RAP 集成，在 DeepArm 侧实现基于 `ArmCapabilities` / `SimArm` / `DeepArmKinematics` 的 Open-RUA HTTP `EnvironmentService`（`arm_control/open_rua.py`），并在同级的 `../uni-robot-agent` 仓库新增可复用的 `tools/atomic/` 工具族及原生 `integrations/deeparm/`（支持 `atomic`、`direct`、`clean` 三种 profile）。

**Architecture:** DeepArm 提供独立的 HTTP `EnvironmentService` 宿主（复用官方 `EnvironmentService`、`build_router`、`create_app`），同时开放只读 `/atomic/{joint_status,fk,ik}` 查询端点；Open-RUA 侧新增 `uni_robot_agent/tools/atomic/` 并将原生 4 项原子工具与 `direct`/`clean` 工具集一起通过 `integrations/deeparm/` 接入 `Session` / `Toolkit` / `ToolExecutor`。

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, NumPy, OpenCV (synthetic camera rendering), `uni-robot-agent` (`EnvironmentService`, `EnvironmentClient`, `Session`, `ToolProvider`).

---

### Task 1: 移除 XR-Harness 集成并确认无残留引用

**Files:**
- Delete: `arm_control/pusht_rap.py`, `tools/pusht_xrh.py`, `tests/test_pusht_rap.py`, `docs/pusht-xr-harness.md`
- Preserve: `arm_control/pusht_sim.py`, `arm_control/pusht_live.py`, `arm_control/pusht_mujoco.py`, `tests/test_pusht_{agent,live,mujoco,sim}.py`

- [x] **Step 1:** 删除 XR-Harness 专用文件，保留独立的 PushT 2D 与 MuJoCo 3D 模块。
- [x] **Step 2:** 运行 `pytest`/unittest 验证剩余 `tests/test_pusht_*.py` 仍可通过。

### Task 2: 在 DeepArm 实现 Open-RUA `EnvironmentBackend` 与 HTTP 服务（TDD）

**Files:**
- Create: `tests/test_open_rua_backend.py`
- Create: `arm_control/open_rua.py`

- [x] **Step 1: Write failing tests (`tests/test_open_rua_backend.py`)**
  - 测试点：
    1. `EnvironmentService` 暴露 `/info`（单臂 5 自由度、可达姿态约束、合成前视 RGB 相机 `front`、无深度和相机标定）。
    2. `POST /atomic/joint_status` 返回 6 轴结构化状态与 `feedback_valid=True`；`POST /atomic/fk` 与 `POST /atomic/ik` 与 `ArmCapabilities` 一致（米、弧度、不可达不返回 `targets`）。
    3. `POST /steps` 支持 `NativeCommand`（成对 `[id, pos_rad, ...]` 局部更新、超限/重复 ID 整批拒绝且不改状态）、`JointCommand`（5 轴 + 归一化夹爪 `[0, 1]`）与 `PoseCommand`（基于 5 轴 `solve_ik` 收敛后推进仿真并返回新 `state_version` 与实测位姿）。
    4. 过期 `expected_state_version` 拒绝返回 422；`POST /captures` 返回有效 PNG 合成帧；`POST /finish` 正常收尾并释放仿真循环。
- [x] **Step 2: Run failing tests**
  - Command: `uv run --python 3.12 --no-project --with-requirements requirements.txt --with 'opencv-python<5' --with-editable ../uni-robot-agent python -m unittest discover -s tests -p test_open_rua_backend.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'arm_control.open_rua'`).
- [x] **Step 3: Implement `arm_control/open_rua.py`**
  - 实现 `DeepArmEnvironmentBackend`（实现 `EnvironmentBackend` 协议）、合成渲染器 `_render_scene`（利用 `DeepArmKinematics.link_transforms` 画机械臂连杆与末端坐标）、`create_deeparm_service`、`create_deeparm_app`（挂载 `build_router(service)` 与 `/atomic/{joint_status,fk,ik}`）及 CLI `main()`（`python -m arm_control.open_rua`）。
- [x] **Step 4: Run tests to verify PASS**
  - Re-run Step 2 command, expect all tests PASS.

### Task 3: 在 `uni-robot-agent` 新增可复用原子工具与原生 `deeparm` 集成（TDD）

**Files (in the sibling `../uni-robot-agent` checkout):**
- Create: `uni_robot_agent/tools/atomic/__init__.py`
- Create: `uni_robot_agent/tools/atomic/provider.py`
- Create: `uni_robot_agent/integrations/deeparm/__init__.py`
- Create: `uni_robot_agent/integrations/deeparm/prompt.py`
- Create: `tests/test_open_rua_e2e.py` (in DeepArm, covering `atomic`/`direct`/`clean` profiles end-to-end)

- [x] **Step 1: Write failing integration tests**
  - 验证 `load_integration("deeparm").get_integration_spec()` 可加载，支持 `atomic`（默认）、`direct`、`clean` 三套 `tool_profiles`。
  - 连接真实启动的 `arm_control.open_rua` HTTP 服务，通过 `uni_robot_agent.Session` 执行：
    - `atomic`：`joint_status → forward_kinematics → inverse_kinematics → joint_command → joint_status → capture_scene → finish`，并验证超限拒绝和 `result.json` / `trajectory.jsonl` 落盘。
    - `direct`：`move`、`hold`、`capture_scene`、`finish`。
    - `clean`：`move`、`hold`、`capture_scene`、`finish`（紧凑视图）。
- [x] **Step 2: Run failing tests**
  - Expected: FAIL (`Integration 'deeparm' is not available`).
- [x] **Step 3: Implement `tools/atomic/` and `integrations/deeparm/`**
  - `AtomicJointTools(ToolProvider)` 提供 `joint_status`、`joint_command`、`forward_kinematics`、`inverse_kinematics`，接入 `ToolExecutionPolicy`（独占资源 `episode`、`ActionOutcome`）并通过 `EnvironmentClient` 调用服务。
  - `integrations/deeparm` 注册 `atomic`、`direct`、`clean`，设置 `execution_mode="replanning"` 和 5-DoF 提示词。
- [x] **Step 4: Run E2E tests to verify PASS**

### Task 4: 更新文档、同步交付副本并跑全量回归

**Files:**
- Modify: `README.md`, `docs/deeparm-mcp.md`, `docs/arm-capabilities-architecture.md`, `docs/global-function-review.md`, `docs/global-review-fixes.md`
- Copy to the acceptance output directory: `DeepArm-capabilities-architecture.md`, `DeepArm-local-mcp.md`

- [x] **Step 1:** 更新文档以反映已用 Open-RUA 替换 XR-Harness，并注明启动、联调与验证边界。
- [x] **Step 2:** 运行 DeepArm 全量 `tests/`（用相邻的 `../uni-robot-agent` 检出测试 Open-RUA 联调）、浏览器回归、Ruff 静态检查、`git diff --check`。
