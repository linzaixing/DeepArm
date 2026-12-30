# DeepArm 原子能力架构与复查

重构分支：`refactor/arm-capabilities-mcp`。在当前工作区的修复基础上继续，保持现有网页和原有仿真入口可用。

## 修改前后对比

**核心变化：把原先放在 PushT、网页和 LeRobot 里的职责拆开，通用机械臂能力集中到 `arm_control/`，MCP 只负责把外部调用转给这些能力。**

```text
修改前
外部 Agent → DeepArm MCP → PushT 会话 → 二维推块仿真
轨迹／工件迁移 → 按文件路径加载 → LeRobot 插件里的正逆解
整臂网页／LeRobot 仿真 → 网页目录里的 SimArm

修改后
外部 Agent → DeepArm MCP / Open-RUA (`--integration deeparm`) → ArmCapabilities ┬→ 共享正逆解
                                                                            └→ 独立 SimArm 会话
轨迹／工件迁移／碰撞／MuJoCo／LeRobot → 共享正逆解
整臂网页／LeRobot 仿真 → 复用 SimArm 实现，各自管理会话
PushT → 独立应用入口（二维仿真、三维 MuJoCo）
```

| 对比项 | 修改前 | 修改后 |
| --- | --- | --- |
| 外部调用 | DeepArm MCP 提供场景状态、推送预演和单步推送；另有 XR-Harness RAP 适配。 | MCP 与 Open-RUA 原生 `deeparm` 集成共用 `joint_status`、`joint_command`、`forward_kinematics`、`inverse_kinematics`（Open-RUA 另支持 `direct`/`clean`）；XR-Harness RAP 已移除。 |
| 正逆运动学 | NumPy 实现放在 LeRobot 插件内，轨迹和工件迁移要按插件文件路径加载。 | 实现放在 `arm_control/kinematics.py`。使用这套正逆解的模块直接依赖核心实现，旧插件导入路径转发。 |
| 关节仿真 | `SimArm` 放在网页模块内，LeRobot 仿真也从网页模块导入。 | `SimArm` 放在 `arm_control/sim_arm.py`，网页、LeRobot 和 MCP 复用同一实现。MCP 启动的是独立仿真实例，与网页不共享状态。 |
| 命令和反馈 | 旧 MCP 处理的是「推一次」场景动作，没有通用的关节批次回执。 | 批量目标先校验再受理；拒绝时不改任何目标。已受理与实际到位分开，缺失或过期反馈不会填零。 |
| 原有入口 | PushT 有独立入口，也通过 DeepArm MCP / RAP 暴露场景工具。 | PushT 保留独立本地入口，XR-Harness RAP 已移除；`python -m arm_control.open_rua` 提供 Open-RUA HTTP 服务；旧 `python -m deeparm_mcp` 启动名转发到通用 MCP 服务。 |

## 当前分层

| 层 | 位置 | 边界 |
| --- | --- | --- |
| 通用能力 | `arm_control/capabilities.py` | 关节反馈、批量绝对位置、正解、逆解。Python 应用和接入层可直接复用，不依赖 MCP SDK、Open-RUA 或任务名。 |
| 原子实现 | `arm_control/kinematics.py`、`arm_control/sim_arm.py`、`arm_control/safety.py` | 共享的 NumPy 运动学、关节仿真后端和限位。网页版/LeRobot 仿真复用相同 `SimArm`；轨迹、碰撞、MuJoCo 与 LeRobot 共用 NumPy 运动学。Pinocchio 遥操作计算的是逐帧增量，保留其独立的任务与求解语义。 |
| 对外适配 | `arm_control/mcp.py`、`arm_control/open_rua.py`、`uni_robot_agent/integrations/deeparm/` | `mcp.py` 注册本地 stdio 四工具；`open_rua.py` 暴露 Open-RUA `EnvironmentService` 与 `/atomic/*` 端点；`uni_robot_agent` 端注册 `atomic` / `direct` / `clean` 工具集。 |
| 应用 | `arm_control/pusht_*`、`arm_web/`、`lerobot_robot_deeparm/` | PushT、网页和训练业务维持各自的任务状态；网页真机管理器未迁到新的 MCP/Open-RUA 会话。 |

删掉了 MCP 内部的 PushT 会话工具、重复确认层与 XR-Harness RAP 适配；替换轨迹模块的动态加载逻辑，使核心库不再从 LeRobot 插件目录查找运动学。旧的网页 `SimArm` 与 LeRobot 运动学导入路径只保留薄兼容模块。

## 真机通信层

单电机 `RobstrideBus` 与整臂 `Arm → ATTransport` 共用 `robstride_dynamics/motor_link.py`：AT 串口打开和收发、CAN ID、MIT 载荷和原始反馈均由共享层处理。两边继续沿用各自的主机 ID、电机量程和指令确认规则；整臂的运动限位、失联检测和停止顺序仍由 `Arm` 管理。单电机的 SocketCAN 和 SLCAN 入口保留。

同一 AT 串口由先打开的入口占用；切换入口前先断开连接。Linux 验证覆盖两个入口抢占同一伪终端、释放后重新连接，以及按各自的主机 ID 完成实际字节收发。二进制数据含有换行字节或先收到其他电机的回复时，仍能匹配正确反馈。不同适配器接到同一条物理 CAN 总线时，串口独占不能替代总线级的控制权。没有连接真机，电机动作和现场时序仍待台架验证。

## 代码复查

- **依赖方向**：原子能力不导入网页、LeRobot、PushT 或 MCP SDK；启动仿真 MCP 不要求安装 `gym-pusht`。
- **反馈与命令**：拒绝非法批次不部分更新目标；回执只承诺目标提交，控制环仍独立限速、限位。检查反馈有效期，状态缺测不填零。`simulation_capabilities()` 等待首帧有效反馈再交出实例，整臂快照附带限幅后的 `command` 值。
- **坐标与失败**：关节与运动学对外用弧度；位置矩阵以米为单位。逆解超差不返回命令目标，候选解收敛不能替代碰撞与路径审查；`SelfCollisionChecker.validate_trajectory` 要求完整不重复的 ID1–ID5。
- **网页与工具边界**：整臂 `visionSetHint` 改用纯文本节点，移除前端默认 API Key 值；`estop()` 与 `disable()` 统一按 `stop_state` 记录 `[STOP_UNCONFIRMED]`；`list_traj` 标注未标明坐标的旧轨迹不可真机回放；`pusht_live` 加文件锁并在图像落盘成功后原子提交日志；`arm_control.open_rua` 接入 Open-RUA 并替换原 XR-Harness RAP。
- **兼容**：迁移使用统一模块实现，既有导入路径仍可用；这次没有开放真机 MCP / Open-RUA 真机执行，也没有实现共享真机控制权。

## 验证范围

- 全量项目回归涵盖共享电机链路、官方 MCP 客户端、Open-RUA `EnvironmentService` 与 `Session`（`atomic`/`direct`/`clean`）、二维 PushT、三维 MuJoCo 接触及二次审查修复项。
- 23 个离线自检入口执行完成，包含两套运动学、网页整臂控制、关节与示教、校准辅助、手柄映射与 LeRobot 关联仿真逻辑。没有连接实际硬件，两个依赖完整 LeRobot 的子环节明确跳过，不计为通过。
- Chromium 浏览器验收覆盖整臂和单电机控制台：两套网页均收到实时状态，仿真模式下完成连接、使能、急停、断开，未捕获页面脚本异常。整臂使能经过原有确认提示。
- Python 静态检查（`F401,F821,F823,E9`）、业务 JS 语法检查、`git diff --check`、Open-RUA `tool_composition.py` 与 SDK wheel 构建通过；源码启动 MCP 以及测试用依赖另见[调用说明](deeparm-mcp.md)。

## Open-RUA 启动与回执

从 DeepArm 仓库根目录运行，`../uni-robot-agent` 指向包含 `deeparm` 集成的 Open-RUA 源码检出：

```bash
uv run --python 3.12 --no-project --with 'mujoco>=3.3.7,<3.4' --with 'opencv-python<5' --with-editable ../uni-robot-agent python -m arm_control.open_rua --host 127.0.0.1 --port 18760
```

无需模型的端到端验收会自行启动本地服务：

```bash
uv run --python 3.12 --no-project --with 'mujoco>=3.3.7,<3.4' --with 'opencv-python<5' --with-editable ../uni-robot-agent python -m unittest discover -s tests -p 'test_open_rua*.py' -v
```

- Open-RUA 在注册工具前核对正在运行的是 DeepArm 单臂仿真，以及所选工具集所需的能力。每条受理的动作推进一段固定仿真时间并更新状态版本；两次请求之间不推进，动作预算用完后也保持最后姿态。原子工具的 `accepted` 表示目标已受理；到位应核对实测位姿。
- Open-RUA 的 MuJoCo 仿真按 100 Hz 生成同步关节参考。参考遵守各轴速度、每步增量和加速度限制（五个臂轴 `2 rad/s²`，夹爪电机 `8 rad/s²`），重复提交相同关节终点会续跑；重复的位姿请求沿用已受理的逆解。途中改目标会在界内平滑接续，需要时先减速，未指定轴保留原目标。`joint_status.target_rad` 始终表示受理的终点。
- 环境回执及观测 `state.metadata` 提供 `stop_confirmed` 和 `settled_duration_s`：所有轴到达最终参考，实测位置与目标差不超过 `0.025 rad`、速度不超过 `0.01 rad/s`，持续至少 `0.15 s` 的积分时间后才确认停稳。读取、拒绝命令或等待墙钟时间均不会增加停稳时间。
- `direct` / `clean` 的标准 `move` 检查末端位置和姿态，超出五轴能力的路点拒绝执行。`atomic` 的 `inverse_kinematics` 默认仍以姿态为软目标，需检查返回的误差。
- `finish` 记录调用方提交的结束状态。此仿真没有任务评分器，因此 `task_success` 保持为 `null`；这与动作是否到位是两回事。

## MuJoCo 默认后端

- 通用关节环境共用 `arm_control/mujoco_arm.py`，以仓库 URDF 为五轴本体，夹爪用近似转动机构模拟；其几何与标定不用于实机夹持。Open-RUA 按请求定步推进，网页、MCP 和 LeRobot 的直接仿真按实时控制周期推进。`DEEPARM_SIM_ENGINE=lightweight` 是显式替代选项。
- Open-RUA 观测元数据区分 `mujoco_mesh` 实际渲染与无图形上下文时的 `schematic` 示意图。连续验收录像应使用 MuJoCo 渲染并从每步记录的模型姿态生成，不从截图插值。Linux 纯 CPU 环境可用 `xvfb-run -a env LP_NUM_THREADS=2 LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw` 包住命令。
- 通用逆解与 PushT 共享阻尼最小二乘迭代；前者使用 `tool_tcp` 完整姿态或软姿态，后者使用 `push_center` 的位置与朝向。二者不共享错误的工具点或默认姿态容差。
