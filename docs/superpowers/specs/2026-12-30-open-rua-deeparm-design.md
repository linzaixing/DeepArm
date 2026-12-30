# DeepArm 接入 Open-RUA（替换 XR-Harness）设计说明

## 目标与范围

1. **移除 XR-Harness 集成**：删除 DeepArm 仓库中的 XR-Harness RAP 适配与调用入口（`arm_control/pusht_rap.py`、`tools/pusht_xrh.py`、`tests/test_pusht_rap.py`、`docs/pusht-xr-harness.md`），并同步更新文档引用。独立的二维 PushT 与三维 MuJoCo 仿真（`pusht_sim.py`、`pusht_live.py`、`pusht_mujoco.py`）保持不变。
2. **原生接入 Open-RUA（`Open-RUA/uni-robot-agent`）**：
   - 在 DeepArm 侧新增满足 Open-RUA `EnvironmentBackend` 协议的服务端模块 `arm_control/open_rua.py`，以 `ArmCapabilities` + `SimArm` + `DeepArmKinematics` 为底座提供 HTTP 环境服务，并生成合成相机画面（无深度、无标定）。
   - 在 DeepArm 的相邻目录 `../uni-robot-agent` 克隆官方仓库并新增原生集成 `uni_robot_agent.integrations.deeparm`，同时支持 **`atomic`**（默认，原生暴露 4 项机械臂原子工具）以及 **`direct` / `clean`**（Open-RUA 标准工具集）。
3. **本阶段边界**：默认接入独立的 CPU `SimArm` 仿真，不接入真实机械臂串口、不调用大模型 API、不替代真机标定与硬件急停验证。保留独立本地入口 `python -m arm_control.mcp`。

---

## 总体架构

```text
Open-RUA CLI / Python SDK (--integration deeparm)
  ├── --tool-profile atomic（默认）
  │     ├── joint_status / joint_command / forward_kinematics / inverse_kinematics
  │     └── view_env_state / capture_scene / finish / skills
  └── --tool-profile direct | clean
        └── move / grasp / release / hold / capture_scene / finish
                │
                ▼  Open-RUA ToolExecutor + 录包 + state_version 校验
       EnvironmentClient (HTTP)
                │
                ▼  标准 EnvironmentService 路由 + /atomic/{joint_status,fk,ik}
DeepArm Open-RUA 服务 (arm_control/open_rua.py)
  ├── DeepArmEnvironmentBackend (ArmCapabilities + SimArm + DeepArmKinematics)
  └── 合成视图渲染（斜视 + 俯视 RGB，标记 synthetic=True）
```

---

## DeepArm 侧设计（`arm_control/open_rua.py`）

### 1. 环境与能力声明（`EnvironmentDescription`）
- **单臂描述**：`name="arm"`、`control_frame="tool_tcp"`、`rotation_radius_m=0.15`、`joint_names=["first_joint", "second_joint", "third_joint", "fourth_joint", "fifth_joint"]`。
- **能力语义**：`commands=["joints", "pose"]`、`pose_solver="dls"`、`gripper="continuous"`。五轴可以改变姿态，但不保证任意 6D 目标可达；通过 `pose_constraint` 说明这一约束。
- **相机描述**：提供至少 1 路合成相机 `front`（`role="scene"`、`has_depth=False`、`has_calibration=False`），用于在 `capture_scene`、轨迹录包与 `uni-robot-agent monitor` 中可视化当前 5 轴位形与夹爪开度。
- **元数据**：`physical_hardware=False`、`simulation_clock="stepped"`、`finish_statuses=["success", "failure", "give_up"]`。结束状态是调用者的提交，任务没有独立评测器时 `task_success=null`。

### 2. 状态读取与步进控制（`EnvironmentBackend`）
- **`read_state()`**：
  - 调用 `ArmCapabilities.joint_status()` 与 `forward_kinematics()`：
    - 若任一轴 `feedback_valid` 为 `False` 或位置缺失，**拒绝构造伪造零位**并抛出异常，保证不把未初始化/过期反馈冒充成正常位置。
    - `joints`：ID1–ID5 的实测 URDF 弧度。
    - `control_pose`：由 `forward_kinematics(joints)` 算出 `base_link → tool_tcp` 位姿，转为位置 `(x, y, z)`（米）与 `wxyz` 四元数。
    - `gripper` / `gripper_command`：ID6 实测与目标弧度从 `[0, max_gripper_rad]` 线性归一化到 `[0, 1]`。
    - `metadata["joint_status"]`：附带完整的 `ArmCapabilities.joint_status()` 结构化行，供 `atomic` 工具原样返回各轴实测/目标/限位/有效性。
- **`step_joints(JointCommand)`**：
  - 把 5 轴 URDF 弧度 + 归一化夹爪 `[0, 1]` 映射为 `[(1, q1), ..., (6, m6)]` 并调用 `ArmCapabilities.joint_command()`。
  - 若被拒绝（如超限或无有效反馈），不推进仿真，并通过回执区分「未执行」与「已停稳」。
  - 受理后执行固定数量的积分步，`native_steps += 1`、`state_version += 1`。空闲和预算耗尽后都不推进；只有测得所有轴的速度在停稳容差内时才返回 `stop_confirmed=True`。
- **`step_native(NativeCommand)`**（供 Open-RUA `atomic` 的 `joint_command` 使用）：
  - `NativeCommand.values` 编码为成对的 `[id_1, pos_1, id_2, pos_2, ...]`（偶数长度，ID 必须为整型 1–6）。
  - 直接交给 `ArmCapabilities.joint_command()` 做整批校验与原子提交：允许只更新部分关节（如仅动 ID1 或仅动 ID6），整批任一项非法即拒绝且不改变任何目标；受理后推进一个仿真步进窗口并更新 `state_version`。
- **`step_pose(PoseCommand)`**（供 Open-RUA `direct`/`clean` 的 `move` 使用）：
  - 将目标 `Pose`（米 + `wxyz` 四元数）转为 4×4 齐次矩阵，以当前关节实测角为种子求解；只有路点位置误差不超过 3 mm 且姿态误差不超过 0.02 rad 才可下发。Open-RUA 标准 `move` 再对照原始目标核验实测结果。
  - 若未收敛则拒绝并返回 `accepted=False, execution_outcome="none", diagnostics={"reason": "ik_failed", ...}`；收敛后通过 `ArmCapabilities.joint_command()` 提交目标并推进足够仿真时间窗，使 Open-RUA `PoseTracker` 能观察到实际位姿推进。
- **`capture()`**：采集当前 `read_state()`，用已有 `DeepArmKinematics.link_transforms()` 绘制连杆骨架与末端坐标系的合成 RGB 图（无外网、无 GPU 依赖），返回 `CapturedObservation`。
- **原子只读 HTTP 端点（`/atomic/joint_status`、`/atomic/fk`、`/atomic/ik`）**：挂载在同一 FastAPI 应用上，直接转发至 `ArmCapabilities` 的对应方法。只读查询不写入 `SnapshotStore._records`，避免覆盖带图像的历史快照，同时保证 Open-RUA 端无需复制 URDF 与运动学逻辑。

### 3. 启动与生命周期
- 提供 `create_app(capabilities=..., ...)` 与 `python -m arm_control.open_rua --host 127.0.0.1 --port 18760 [--task ...] [--max-steps ...]`，通过 `uvicorn` 提供服务，并在退出时安全释放 `SimArm` 与 `ArtifactStore`。

---

## Open-RUA 侧设计（`uni_robot_agent/integrations/deeparm/`）

### 1. 集成注册与配置
- 新增 `uni_robot_agent/integrations/deeparm/`：
  - `__init__.py`：`get_integration_spec()` 注册 `name="deeparm"`，提供三种 `tool_profiles`：
    - `atomic`（默认）：`DeepArmAtomicModule` + `SCENE_MODULE`（`view_env_state`、`capture_scene`）+ `SKILLS_MODULE` + `EPISODE_MODULE`（`finish`）。
    - `direct`：Open-RUA 标准 `DIRECT_TOOLS`（`move`、`grasp`、`release`、`hold`、`view_env_state`、`capture_scene`、`finish`、`skills`）。
    - `clean`：Open-RUA 标准 `CLEAN_TOOLS`（`move`、`hold`、`capture_scene`、`finish`）。
  - `session.py`：复用 `PreparedEpisodeSession`，默认 `execution_mode="replanning"`（兼容物理安全语义：失败后要求确认停稳并重拍）。
  - `prompt.py`：向 Agent 说明 DeepArm 是 5 自由度机械臂（ID1–ID5 URDF 弧度，ID6 夹爪电机弧度，末端 `tool_tcp` 相对 `base_link` 以米为单位），以及 `accepted` 不等于实际到位，须调用 `joint_status` 或 `capture_scene` 复核。

### 2. 原生原子工具提供者（`atomic_tools.py`）
- `DeepArmAtomicTools(ToolProvider)` 通过 `ToolSpec` + `bind_tools` 注册 4 个原生工具，全部接入 `ToolExecutionPolicy`（独占资源 `episode`、`replan_observation` 与 `ActionOutcome`）：
  1. `joint_status(joint_ids?)`：通过 `POST /atomic/joint_status` 读取最新实时关节反馈、有效性与限位（不污染 `SnapshotStore._records`）。
  2. `joint_command(targets)`：校验 `[{"id": 1..6, "position_rad": float}]`，编码为 `NativeCommand` 并经 `EnvironmentClient.step(StepRequest(..., expected_state_version=...))` 执行；更新 `Episode` 状态、附带最新观测与 `ActionOutcome`。
  3. `forward_kinematics(joint_angles_rad)`：调用 `POST /atomic/fk`，返回 `base_link → tool_tcp` 4×4 位姿（米）。
  4. `inverse_kinematics(pose, seed_rad, require_orientation=False)`：调用 `POST /atomic/ik`，返回收敛状态、残差；仅在收敛时返回与 `joint_command` 同格式的 `targets`。

---

## 文档与清理清单

1. 删除：
   - `arm_control/pusht_rap.py`
   - `tools/pusht_xrh.py`
   - `tests/test_pusht_rap.py`
   - `docs/pusht-xr-harness.md`
2. 更新：
   - `README.md`、`docs/deeparm-mcp.md`、`docs/arm-capabilities-architecture.md`：去掉 XR-Harness 入口，新增 Open-RUA 接入方式与启动/验收说明；在 `docs/global-function-review.md` / `docs/global-review-fixes.md` 等历史记录文件中注明 XR-Harness 为已替换的历史方案（不篡改既有历史测试记录正文）。
3. 验证策略：
   - **DeepArm 单元测试**：HTTP 端到端测 `/info`、`/records`、`/steps`（`JointCommand`、`PoseCommand`、`NativeCommand`）、`/captures`、`/atomic/{joint_status,fk,ik}`、`/finish`，覆盖超限整批拒绝与过期 `state_version` 拒绝。
   - **Open-RUA 联调集成测试**：启动 DeepArm Open-RUA HTTP 服务，使用真实 `uni_robot_agent.Session` 测试 `atomic`、`direct`、`clean` 三种 profile 的工具注册、`joint_status → forward_kinematics → inverse_kinematics → joint_command` 闭环、`move`/`hold`/`capture_scene`/`finish` 流程及 `result.json` / `trajectory.jsonl` 落盘；确认原有 `tests/` 全部通过。
