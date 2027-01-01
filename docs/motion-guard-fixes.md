# DeepArm 运动守卫修复清单

本次修复作用于共享 `Arm` / `SafetyLimiter`、机械臂网页控制台、单电机演示控制台及示教回放代码。以下旧写法是定位摘录；状态码是修复后用于日志与诊断的标识。验收使用模拟传输和离线代码，没有给实际设备下发指令。

| 问题与位置 | 原错误代码或行为 | 原因与影响 | 已修复的守卫 / 状态码 |
| --- | --- | --- | --- |
| 绝对限位对齐失败：[`SafetyLimiter.rebase_absolute`](../arm_control/safety.py) | `lim.pos_min, lim.pos_max = pos - half, pos + half; lim.relative_window = True` | 实测姿态在标定窗口外时，用故障读数做新中心，可能给真实机械行程之外的空间授权。 | 只接受同一窗口按整圈对齐；任一轴不能对齐，所有绝对窗口保持原值，撤销已尝试使能的轴。`LIMIT_ALIGNMENT` |
| 起播和限位配置：[`SafetyLimiter.clamp_command`](../arm_control/safety.py) | 先钳位置，再按 `prev ± step_limit` 钳一次 | 上一目标落在缩窄后的窗口之外时，第二次钳制能把结果重新移出绝对窗口。非有限参数也不能代表有效保护。 | 对位置窗口与速率窗口取交集，无交集不发指令；验证范围、重复 ID 和有限值。`LIMIT_CONFIG` / `LIMIT_ALIGNMENT` |
| 部分使能、参考反馈缺失：[`Arm.enable`](../arm_control/arm.py) | 逐轴发送 `ENABLE`；探测缺失就保留 `MECH_POS` | 发送中途中断可能留下部分已使能轴；单圈位置不能充当连续位置。软件停止与使能并发时也不能允许旧启动继续。 | 缺健康连续反馈、任一发送失败或启动中收到停止，撤销所有尝试使能的轴；不启动位置环。`STARTUP_FEEDBACK` / `ENABLE_FAILED` / `ENABLE_CANCELLED` |
| 反馈丢失与驱动故障：[`Arm._step`](../arm_control/arm.py) | 无反馈达到阈值只 `_record_error(...)`；坏反馈仅写 `_issues[mid]` | 底层循环可继续给其余轴发送运动指令；上层看门狗并不是每个调用者都运行。 | 连续无有效反馈、故障、过温、越界、非法指令或控制环异常，停止控制并请求软件急停。发送失败记录 `STOP_UNCONFIRMED`，当前控制对象禁止再使能。其余：`FEEDBACK_LOST` / `DRIVE_UNHEALTHY` / `INVALID_COMMAND` / `CONTROL_FAULT` |
| 逆解残差被忽略：[`cartesian_path._ik_track`](../arm_control/cartesian_path.py)、[`teach_transform.transform_trajectory`](../arm_control/teach_transform.py) | `if err > pos_tol: over += 1` 之后仍返回轨迹 | 导出成功不等于目标可达。原测试中最大位置残差约 82 cm 的轨迹仍被输出。 | 位置超差或结果非有限就拒绝导出；直线/圆弧位置门槛 5 mm，工件迁移默认 2 mm。五轴的姿态仍为软目标。`IK_NOT_CONVERGED` |
| 任务方向奇异判断：[`CartesianSolver.step` / `step_rcm`](../arm_control/teleop_cartesian.py) | `np.linalg.norm(J @ (xi_task / xi_norm))` | 指令方向属于任务空间，不是关节输入。5×5 时写错仍可计算，门禁会误放行或误阻拦。 | 改为 `J.T @ unit_task_direction`；沿用既有定向奇异保护，当前网页真机模式不因起始姿态越界而自动扩大逆解窗口。 |
| 关节错列和坐标混用：[`joint_to_task`](../arm_control/cartesian_path.py)、[`validate_motor_replay`](../arm_control/teaching.py) | `for m in ARM_IDS if m in id_col`；回放直接 `arm.set_target(mid, q[i])` | 缺一轴会左移其余列；URDF 弧度与电机弧度虽然单位一样，但方向和零位不一样。 | 完整 ID 按编号取列；重复、缺列、非法值拒绝。新轨迹区分 `motor` / `urdf`，真机回放拒绝未标明坐标的旧文件。`TRAJ_JOINTS` / `TRAJ_FRAME` / `TRAJ_SAMPLES` |
| 回放限位和起点：[`prepare_replay` / `cmd_replay`](../arm_control/teaching.py)、[`ArmWebManager.replay`](../arm_web/app.py) | `pos_min=min(vals)-window`、`pos_max=max(vals)+window`；从任意当前位置自动追轨迹首点 | 错误文件能用自己的数据定义允许行程；未核对的起点过渡和重采样动作可能超限或自碰。 | CLI 使用机械行程，网页使用设备的绝对窗口；逐帧检查有效数据、重采样目标、时间和速度，真机要求新鲜反馈、起点匹配、有效标定，并对起点过渡及轨迹做自碰撞粗筛。`TRAJ_LIMIT` / `TRAJ_START` / `TRAJ_TIME` / `TRAJ_TIMING` / `TRAJ_FEEDBACK` / `TRAJ_CALIBRATION` / `TRAJ_COLLISION` |
| 未到位仍合爪：[`GraspRunner._descend`](../arm_web/grasp.py) | `if abs(dz) < 0.2 * step_m: ...`，否则当成功 | 目标 20 mm、实际约 5.3 mm 也能合爪，且旧逻辑忽略横向残差。 | 用正解先检查候选动作、再用反馈复测；高度或横向误差超阈值禁止合爪。`DESCENT_NOT_REACHED` / `DESCENT_LATERAL` |
| 网络控制入口：[`LocalControlGuard`](../arm_control/local_control.py) | `await ws.accept()`；服务默认 `host="0.0.0.0"` | 控制命令无访问边界；无关网页也不应能借浏览器调用本地运动接口。 | 两个控制台默认只监听本机；写请求和控制 WebSocket 只接受本机连接，并核对浏览器来源；启动器不信任代理转发地址。`LOCAL_CONTROL_ONLY`（HTTP 403） |

## 使用变化和边界

- 以后回放使用新录制、明确标记为电机坐标的文件；不能只给旧文件改标签。运动前应重新核对实测行程和 `sign/m0`。命令行回放可用 `--mapping` 指定实际标定。
- 真机回放的碰撞预检包含骨骼胶囊粗筛和 MuJoCo 几何接触抽样，后者包含模型夹爪和底座；碰撞模型不可用时拒绝回放。它不能证明连续路径无碰撞，也不覆盖现场桌面、工件、夹具或人员。
- 网页可在轨迹预检期间取消回放。正常回放在末帧发出后继续占用控制权，直至收到持续的到位与低速反馈；主动取消或等待超时会尝试撤回未完成目标。停止发送和撤回目标不等于实测已停稳。
- 视觉抓取的 `close_commanded: true` 表示已提交合爪目标；此时 `closed: null` 表示没有确认实际闭合。LeRobot 网页适配器整批提交关节目标，只有收到受理回执才更新本地参考；受理不代表实测到位。适配器和网页服务需要同步更新。
- 软件失能请求不是硬件确认。链路中断时软件可能发不出去，电机失能后机械臂也可能因重力下坠。仍需独立的硬件急停、支撑或制动，以及实测的停机和工作空间验证。

```bash
uv run --python 3.12 --no-project --with pin --with-requirements requirements.txt python -m unittest discover -s tests -p test_motion_guards.py -v
```
