# lerobot_teleoperator_deeparm

DeepArm 六轴机械臂的 **PS4 手柄遥操作**插件，为 LeRobot 的 HIL-SERL（人类在环强化学习）
提供笛卡尔增量动作。out-of-tree 插件包，**对 `arm_control` / `arm_web` 零改动**。

> 配套包：[`lerobot_robot_deeparm`](../lerobot_robot_deeparm)（本仓库的 Robot 侧）。
> 装 RL 环境时两个都要装。

---

## 一、它做什么 / 不做什么

**做**：把 PS4 手柄的动作翻译成 lerobot 上游 IK 管线要的格式 ——

```
delta_x / delta_y / delta_z   （归一化倍数，≈ −1…+1，**不是米**）
gripper                        （离散档位 0=close / 1=stay / 2=open）
get_teleop_events()            （干预 / 成功 / 失败 / 作废重录）
```

**不做**：输出关节角。所以**不能**拿它配 `lerobot-teleoperate` /
`lerobot-record`（那两条路径的 processor 是 identity，`robot.send_action()` 会收到
`delta_*` 并报「动作里没有可用关节键」—— 这是设计如此，不是 bug）。
关节空间手动示教请直接用 [`arm_control.teleop`](../arm_control/teleop.py)。

---

## 二、为什么不用 lerobot 内置的 `gamepad`

内置 `GamepadTeleop` **接口层完全够用**（它就是我们对齐的基准）。但它的硬件层有两个
实测问题：

| 问题 | 内置 `gamepad` | 本插件 |
|---|---|---|
| 死区 | `abs(v) < dz → 0`，**截断式**，小信号直接丢 | `arm_control.apply_deadzone`：死区内归零 + 残余区间**拉伸回 [0,1]**，手感连续 |
| 按键映射 | SDL 键号写死（干预=键 5、夹爪=键 6/7，是 Xbox 布局注释） | 用项目统一常量（`BTN_L1` / `BTN_TRIANGLE` / `AXIS_LT` …），DS4 实测布局 |
| 事件语义 | 按键**电平**（`get_episode_end_status` 靠读后清零，顺序敏感） | 上升沿检测 + 显式排空，**与调用顺序无关** |
| 方向键 | 无 | 复用 `hat_from_buttons` 的 SDL2 GameController 兜底 |

**接口层与上游严格同形**，所以下游一个 processor 都不用改，可随时换回内置 `gamepad` 对照。

---

## 三、安装

```bash
pip install -e lerobot_robot_deeparm
pip install -e lerobot_teleoperator_deeparm
# 真机读手柄需要 pygame（刻意没设成硬依赖，避免无 SDL 的机器装不上）
pip install pygame            # 或 pip install -e "lerobot_teleoperator_deeparm[pygame]"
```

发行版名必须写**下划线**（`lerobot_teleoperator_deeparm`）：lerobot 的
`register_third_party_plugins()` 是拿发行版名直接 `import_module()` 的，带连字符会静默不被发现。

> 两个包都要装进**训练环境** `lerobot312`（py3.12 + torch + lerobot），
> 不要装进控制栈 `arm311`（py3.11 + pinocchio，无 torch）。

---

## 四、离线自检（不需要手柄、不需要 lerobot、不需要 torch）

```bash
cd lerobot_teleoperator_deeparm
python -m lerobot_teleoperator_deeparm.selftest
```

判定**看退出码**（`0` = 全过）。

分两段：

- **第 1 段**（永远跑）：`pad.py` 的纯映射逻辑 —— 符号 / 死区拉伸 / 夹爪档位 /
  边沿事件 / 排空语义 / 轴数不足的兜底。
- **第 2 段**（环境里有 lerobot 时才跑）：`DeepArmTeleop` 的契约 —— 特征形状、
  `make_teleoperator_from_config` 的设备类解析、`HasTeleopEvents` 协议、
  以及「一个控制帧里 `get_action()` 先跑，`get_teleop_events()` 不能丢事件」
  这个真实踩坑点。

> 在控制栈 `arm311`（无 lerobot）里第 2 段自动 `[SKIP]`；
> 到训练环境 `lerobot312` 里重跑一次即可覆盖。

---

## 五、手柄映射（DS4 / SDL2 默认）

| 输入 | 作用 |
|---|---|
| 左摇杆 上/下 | `delta_x`（前推 = +x） |
| 左摇杆 左/右 | `delta_y` |
| 右摇杆 上/下 | `delta_z`（上推 = +z） |
| **L1** | 按住 = **人类干预中**（电平，松开即退出） |
| **△** | 本回合**成功**（上升沿，只报一帧） |
| **×** | 本回合**失败**（上升沿） |
| **□** | 本回合作废**重录**（上升沿） |
| **L2** | 夹爪**闭合** |
| **R2** | 夹爪**张开** |
| 两个扳机同按 / 都不按 | 夹爪**保持** |

映射全部可在配置里改（轴号、正负、死区、阈值、按键号），不必改代码。
先跑 `python -m arm_control.gamepad --dump` 确认你手上这只的轴/键号 ——
**不同固件下索引会变**（蓝牙 DS4 与 DS4Windows 虚拟手柄就不一样）。

> 注意：右摇杆垂直控 Z 是 LeRobot 内置 `gamepad` 的默认口径。
> 若想改成「**左摇杆平面前后左右 + R1/L1 肩键控升降**」的项目偏好，
> 把 `z_axis` 换成轴 2（右摇杆 X）并在 pad 层接一个肩键电平时序即可，
> 接口层不必动。

---

## 六、接进 HIL-SERL

配置里把 `teleop` 换成本插件即可。DeepArm 侧的完整示例见
[`lerobot_robot_deeparm/configs/hil_serl_deeparm_sim.json`](../lerobot_robot_deeparm/configs/hil_serl_deeparm_sim.json)，
只把 `teleop` 段改成：

```json
{
  "env": {
    "name": "real_robot",
    "fps": 10,
    "robot": { "type": "deeparm", "id": "deeparm", "backend": "ws",
               "ws_url": "ws://127.0.0.1:8010/ws",
               "cam_url": "http://127.0.0.1:8010/api/camera/snapshot",
               "enable_on_connect": true, "cameras": { "wrist": { "width": 640, "height": 480, "fps": 10 } } },
    "teleop": { "type": "deeparm_teleop", "id": "ps4",
                "deadzone": 0.12, "use_gripper": true },
    "processor": {
      "gripper": { "use_gripper": true },
      "inverse_kinematics": {
        "urdf_path": "<repo>/arm_control/urdf/URDF_armv001_a3tip.urdf",
        "target_frame_name": "tool_tcp",
        "end_effector_bounds": { "min": [0, 0, 0], "max": [0, 0, 0] },
        "end_effector_step_sizes": { "x": 0.02, "y": 0.02, "z": 0.02 }
      },
      "max_gripper_pos": 92.246
    }
  }
}
```

> ⚠️ 这里 `env` 段**不能写 `"type"`**：`GymManipulatorConfig.env` 是**具体类**
> `HILSerlRobotEnvConfig`（不是 ChoiceRegistry）。而训练侧
> `python -m lerobot.rl.learner --config_path=<...>` 用的
> `TrainPipelineConfig.env` 是 ChoiceRegistry，那里**必须**写
> `"type": "gym_manipulator"`。同一份 JSON 被 `tools/run_hil_serl.py` 与
> learner/actor 复用时，注意这个差异。

链路（`cfg.processor.inverse_kinematics` 存在时由 `rl/gym_manipulator.py` 自动装配）：

```
本插件 get_action()  ──►  MapDeltaActionToRobotActionStep   enabled 由 |Δ| > 1e-3 判定
                     ──►  EEReferenceAndDelta               delta_p = target_x × step_sizes["x"]
                     ──►  EEBoundsAndSafety                 夹到 end_effector_bounds
                     ──►  GripperVelocityToJoint(discrete)  {0,1,2} → 夹爪关节目标
                     ──►  InverseKinematicsRLStep           DeepArmKinematics IK → 关节角（度）
                     ──►  robot.send_action()               本仓库 deeparm robot
```

> 本仓库的 `InverseKinematicsRLStep` 已由 `tools/run_hil_serl.py` 把上游
> `RobotKinematics`（placo）patch 成纯 NumPy 的 `DeepArmKinematics`（Windows 无
> placo 轮子）。

### 三条必须对齐的开关

`use_gripper` 必须**三处一致**，否则要么 KeyError、要么自由度对不上：

1. `teleop.use_gripper = true`（本插件）
2. `robot.include_gripper = true`（robot 插件；DeepArm 侧夹爪恒在，见 config）
3. `processor.gripper.use_gripper = true`（env）

原因：上游 `MapDeltaActionToRobotActionStep` 是**无条件** `action.pop("gripper")` 的。

### `end_effector_bounds` 必须现场实测

上面填的 `0` 是**占位**，填错 = 安全工作区设错。到目标机第一件事：

```bash
lerobot-find-joint-limits --robot.type=deeparm --robot.port=<PORT>
```

把量到的 `{"min": [x,y,z], "max": [x,y,z]}` 写回配置。
（DeepArm 的 `hil_serl_deeparm_sim.json` 里已填了一组 sim 实测值，真机需重新量。）

### 起步建议

```bash
python -m lerobot.rl.learner --config_path=<config>.json   # 训练侧，需 GPU
python -m lerobot.rl.actor   --config_path=<config>.json   # 真机侧，与人手干预同时跑
```

首轮把 `end_effector_step_sizes` 设小（0.005~0.02 m/帧），`speed_scale` 也可设 0.5 收紧手感。

---

## 七、安全红线

1. **`enable_on_connect` 默认 `False`**（robot 侧）—— 本项目约定「未经用户同意不得使能电机」。
   但 HIL-SERL 训练**必须**为 `True`（`RobotEnv` 构造时读观测需要已使能），上电前确认机械臂已支撑好、周围无人。
2. **干预 = 直接驱动机械臂**。按住 L1 期间手柄增量会经 IK 转成关节目标下发。
   上手前先确认机械臂已支撑好、周围无人、`end_effector_bounds` 已实测填对。
3. **摇杆回中 → `enabled=False`**：上游此时会**冻结**上一指令（不是松力），
   所以「松手」不等于「安全」，只等于「不再动」。
4. **失能会因重力下坠**（robot 侧 `disconnect()`）。
5. **没有物理急停**（当前只有电源开关）。

---

## 八、本包刻意没做的

- **震动 / 灯条反馈**：`send_feedback()` 是 no-op。lerobot 只在
  `robot.name == "unitree_g1"` 时调它，本条链路拿不到机器人状态，做不了闭环力反馈。
- **旋转分量**（`target_wx/wy/wz`）：上游 `MapDeltaActionToRobotActionStep` 把姿态增量
  写死为 0。要加旋转得同时改上游，属于越界改动。
- **键盘兜底**：内置 `keyboard_ee` 已能用，需要时直接换 `"type": "keyboard_ee"`。

---

## 九、分层（为什么代码是这个形状）

| 文件 | 职责 | 依赖 |
|---|---|---|
| `pad.py` | 手柄状态 → 增量/夹爪/事件（**纯逻辑**） | 只依赖 `arm_control.gamepad` |
| `deeparm_teleop.py` | lerobot 约定：特征声明 + 生命周期 + `TeleopEvents` 转译 | lerobot |
| `config_deeparm_teleop.py` | draccus 注册（`type = "deeparm_teleop"`） | lerobot |
| `selftest.py` | 离线自检（假手柄） | 无 |

把纯逻辑单独放一层，是为了让「算术会不会算错」能在**没有 torch、没有手柄**的机器上
整根验证 —— 上一层的算术错误在这一层就能锁死，不用等真机。
