# DeepArm 通用关节与运动学 MCP

DeepArm 的 MCP 通过本地标准输入输出提供关节、运动学和取消能力，默认运行独立的 CPU MuJoCo 关节仿真；PushT、视觉抓取、任务规划和整条路径验证属于应用层。可显式设置 `DEEPARM_SIM_ENGINE=lightweight` 使用轻量测试后端。

## 客户端启动

在 DeepArm 仓库根目录配置客户端启动以下命令。标准输入输出由 MCP 客户端管理。

```bash
uv run --python 3.12 --no-project --with 'mcp==1.30.0' --with 'mujoco>=3.3.7,<3.4' python -m arm_control.mcp
```

`python -m deeparm_mcp` 保留为兼容启动名，但旧 `arm_status`、`arm_plan_preview`、`pusht_step` 与 `--scenario` 不再属于通用 MCP。二维 PushT 可用独立脚本 `arm_control.pusht_sim` 与 `arm_control.pusht_live`；若要在 **Open-RUA (`uni-robot-agent`)** 中原生调用这四项工具，可启动 `python -m arm_control.open_rua` 并以 `--integration deeparm --tool-profile atomic` 接入。

## 接口

| 工具 | 输入 | 结果 |
| --- | --- | --- |
| `joint_status` | `joint_ids`：可选 ID 列表，省略查全部。 | 实测位置/速度/力矩/温度、反馈时间与有效性、目标、限位、故障。`motion.stop_confirmed` 报告所查关节是否以新鲜反馈确认持续停稳。无有效反馈时，实测值为 `null`。 |
| `joint_command` | `targets`：`[{"id":1,"position_rad":0.08}]`，可批量指定绝对位置。 | 整批先校验，`accepted` 只代表目标已受理；调用 `joint_status` 复查实测是否到位。 |
| `cancel_motion` | 无 | 撤回活跃目标并请求保持实测位置。`accepted` 不等于停稳；继续看 `joint_status`。 |
| `forward_kinematics` | `joint_angles_rad`：按 ID1–ID5 排列的五个角度。 | `base_link → tool_tcp` 的 4×4 刚体变换矩阵，平移用米。 |
| `inverse_kinematics` | `pose`：同一坐标系 4×4 矩阵；`seed_rad`：五轴种子角；`require_orientation`：默认 `false`。 | 收敛标记、位置与姿态残差；仅在收敛时返回符合 `joint_command` 格式的 `targets`。 |

**坐标约定：ID1–ID5 使用 URDF 关节角，单位弧度；ID6 夹爪使用电机角，单位弧度，不参与正逆解。** 污染或过期反馈不能触发新动作，重复关节、无效值、超限及不完整的反馈提交会被拒绝。五轴默认强制位置容差，严格姿态要显式启用。求解的是目标位姿；应用仍负责路径、碰撞与操作空间检查。

## 验证

```bash
uv run --python 3.12 --no-project --with 'mcp==1.30.0' --with 'mujoco>=3.3.7,<3.4' python -m unittest discover -s tests -p test_deeparm_mcp.py -v
```

官方客户端测试走真实 stdio：发现工具、批量目标拒绝、正解、逆解、下发、读回、取消和不可达拒绝。MCP 与 Open-RUA 共用 [底层运动会话](motion-core-design.md)。
