# DeepArm 通用能力及 MCP 重构

**目标：** 对外保留关节状态、关节位置目标、正解、逆解四项能力；应用任务自己编排。

**结构：** 把 `SimArm` 和 NumPy 运动学放回 `arm_control`，保留旧导入路径。`arm_control/capabilities.py` 提供不依赖 MCP 的能力门面，`deeparm_mcp` 转换工具输入输出。现有 PushT、MuJoCo、RAP 入口继续使用各自的任务环境。

- [x] 在 `tests/test_deeparm_mcp.py` 用官方客户端校验四工具目录、批量关节目标、仿真反馈，以及正逆解的单位与失败回执；用 `tests/test_arm_capabilities.py` 校验过期反馈和整批拒绝。
- [x] 实现仿真批次准入；统一 ID1–ID5 的 URDF 弧度，ID6 使用夹爪电机弧度。正逆解明确 `base_link → tool_tcp`，不可达回执不提供可直接下发的角度。通过 `SimArm` 验收。
- [x] 逐个对照接口、依赖、状态和回执，跑全量回归、整臂网页离线自检、运动学和 SDK 构建，记录真机与完整 LeRobot 训练的验证边界。
