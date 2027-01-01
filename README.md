# Robstride Dynamics Python SDK

Python API for the RobStride series of integrated CAN servo motors (RS-00 ~
RS-06). The SDK speaks the manufacturer's private CAN protocol over a Linux
SocketCAN interface and exposes a small, idiomatic Python class
(`RobstrideBus`) for reading parameters, writing parameters, and controlling
motors in any of the four supported run modes.

## Features

- Full coverage of the four control modes documented in the RS01 manual:
  - **Operation control mode** (MIT, `run_mode = 0`) — single-frame impedance
    control with feed-forward velocity / torque.
  - **Position mode (PP)** (`run_mode = 1`) — profile position with
    `vel_max` / `acc_set` / `loc_ref`.
  - **Position mode (CSP)** (`run_mode = 5`) — cyclic synchronous position
    with `limit_spd` / `loc_ref`.
  - **Velocity mode** (`run_mode = 2`) — `limit_cur` / `acc_rad` / `spd_ref`.
  - **Current mode** (`run_mode = 3`) — direct `iq_ref`.
- Bus-level conveniences: `enable`, `disable`, `set_run_mode`, parameter
  `read` / `write`, `ping_by_id`, `scan_channel`, `read_id`, `write_id`.
- Optional per-motor `calibration` (`direction`, `homing_offset`) is applied
  consistently across operation, position, velocity, and current control
  helpers, so user-frame setpoints are decoupled from raw motor frame.
- Detailed status / fault decoding from the type-2 feedback frame (uncalibrated,
  stall, encoder fault, over-temperature, over-current, under-voltage…).

## DeepArm 真机控制

网页控制台默认从本机打开 `http://127.0.0.1:8010`。运动控制拒绝外部连接和跨来源浏览器请求；真机回放只接受明确标记为电机坐标、且通过实测反馈、行程、起点和本体碰撞检查的轨迹。错误码和使用变化见[运动守卫修复清单](docs/motion-guard-fixes.md)。

单电机和整臂控制共用 [Robstride 电机通信层](docs/arm-capabilities-architecture.md#真机通信层)，同一个 AT 串口由一个控制入口占用。切换入口前先断开原连接。

无设备时可选「仿真」验收整臂操作。示教、柔顺、逆运动学、回放和急停的逐项结果与复现方法见 [整臂网页基础功能验收](docs/arm-web-sim-acceptance.md)。

笛卡尔点动和定点旋转切换使用当前实测姿态，不会为了切模式自动回零。默认活动窗、MuJoCo 静态可达范围和实际点动扫掠见[逆运动学扫掠复验](docs/ik-sweep-mujoco.md)。

MuJoCo 末端是可开合的双指平行夹爪。夹持、抬升和释放自由物块的离线演示见[双指夹爪抓取仿真](docs/gripper-mujoco.md)。

## 对外调用：关节、运动学与 Open-RUA 接入

- **本地 MCP（stdio）**：[DeepArm MCP](docs/deeparm-mcp.md) 提供关节状态、关节目标、正解和逆解，默认接独立的 CPU MuJoCo 仿真。Open-RUA、整臂网页仿真及 LeRobot `sim` 入口也默认用 MuJoCo。显式设置 `DEEPARM_SIM_ENGINE=lightweight` 可用于轻量自检。
- **Open-RUA（`uni-robot-agent`）原生接入**：`atomic` 提供 4 项原子工具，`direct` / `clean` 提供 Open-RUA 标准工具。接入运行在 CPU 仿真中，替换原 XR-Harness RAP 集成。见 [启动与离线验收](docs/arm-capabilities-architecture.md#open-rua-启动与回执)。

## PushT 仿真验收（只需 CPU）

要看仓库中 **DeepArm 机械臂模型实际推动 T 块**，请见 [MuJoCo 三维接触仿真](docs/pusht-mujoco.md)。下文是独立的二维规划基线。

在 DeepArm 仓库根目录运行。这个演示使用官方 `gym-pusht` 的平面接触仿真，不需要机械臂、相机、GPU 或模型服务。

```bash
uv run --python 3.12 --no-project --with 'gym-pusht==0.1.8' python -m arm_control.pusht_sim --scenario all
```

默认运行平移和带旋转的两组固定起始状态。每次只执行一段短推，退开后用新观测评估，再决定下一步。DeepArm 要求终态 T 块与目标轮廓的实际重叠率 **至少 99%**，高于官方环境的 95% 门槛；未通过时命令返回非零状态。

命令列出每组实际派发的短推次数和总次数，候选试算、绕行、退开和仿真内部时间步不单独计数。可将 `all` 换成 `translation` 或 `rotation` 单独跑，或加 `--json` 查看每组的 `pushes` 和逐步记录。

```bash
uv run --python 3.12 --no-project --with 'gym-pusht==0.1.8' python -m unittest discover -s tests -p 'test_pusht_*.py' -v
```

测试还覆盖旧观测、观测缺失和连续无进展。这个阶段使用仿真提供的物块位姿与本地规则决策，验证任务闭环和接触规划。真实相机定位、机械臂执行和大模型大脑需要单独验收。

### 让当前会话的 Agent 看图逐步指挥

`arm_control/pusht_live.py` 提供画面、单步试推和单步执行。Agent 或操作者必须明确选择接触边、边上的位置、相对边内法线的方向、推程。它只处理调用方指定的那一推，**不会调用** `pusht_sim.py` 的自动候选搜索。需要在当前会话里打开生成的图并决定下一步，命令本身不调用大模型。

```bash
RUN_DIR=$(mktemp -d)
pusht_live() { uv run --python 3.12 --no-project --with 'gym-pusht==0.1.8' python -m arm_control.pusht_live --session "$RUN_DIR/rotation.json" "$@"; }
pusht_live start rotation --image "$RUN_DIR/step-0.png"
pusht_live try --revision 0 --side 1 --fraction 0.48 --angle 18 --distance 38
pusht_live push --revision 0 --side 1 --fraction 0.48 --angle 18 --distance 38 --image "$RUN_DIR/step-1.png"
pusht_live report
```

打开图中的橙色 T 块与绿色目标轮廓，沿边上箭头从 A 到 B 选择接触位置（`fraction` 从 0 到 1）。`angle` 为屏幕上相对内法线顺时针的角度，`distance` 为仿真桌面的推程。上例只演示第一推。试推不改变正式场景；正式执行后须按新画面上的 `revision` 提交下一推。`report` 区分试推与正式执行次数，并保存简短的选择依据（`--note`）。

原 XR-Harness RAP 适配已移除，机械臂能力现已接入 Open-RUA（见上文「对外调用」）。

## Installing

### From PyPI

```bash
pip install robstride-dynamics
```

### From source (editable)

```bash
git clone https://github.com/ROBSTRIDE-DYNAMICS/Robstride-Dynamics-Python-SDK.git
cd Robstride-Dynamics-Python-SDK
pip install -e .
```

The SDK requires Python ≥ 3.10 and depends only on `numpy`, `python-can`,
and `tqdm`.

## Hardware setup

1. Wire the motor's CAN bus to a SocketCAN-compatible adapter (e.g. the
   official RobStride USB-CAN module). Make sure the 120 Ω terminator is
   enabled on at least one end of the bus.
2. Bring up the CAN interface on Linux at the motor's baud rate (1 Mbps by
   default):
   ```bash
   sudo ip link set can0 up type can bitrate 1000000
   ```
3. Power the motor and confirm the controller LED is steady.
4. (Optional) Sniff the bus to confirm wiring:
   ```bash
   candump can0
   ```

If you do not know the motor's CAN id, use `RobstrideBus.scan_channel`:

```python
from robstride_dynamics import RobstrideBus

print(RobstrideBus.scan_channel("can0"))
# {1: [1, <uuid>]}
```

## Quick start

```python
from robstride_dynamics import Motor, ParameterType, RobstrideBus

bus = RobstrideBus(
    channel="can0",
    motors={"joint_1": Motor(id=0x01, model="rs-01")},
)
bus.connect()

try:
    # Read a parameter (e.g. mechanical position in rad)
    pos = bus.read("joint_1", ParameterType.MECHANICAL_POSITION)
    print(f"current position: {pos:+.3f} rad")

    # Switch to operation control mode and enable torque
    bus.disable("joint_1")
    bus.set_run_mode("joint_1", 0)
    bus.enable("joint_1")

    # Send one MIT control frame (hold current position with light impedance)
    bus.write_operation_frame(
        motor="joint_1",
        position=pos,
        kp=10.0, kd=1.0,
        velocity=0.0, torque=0.0,
    )
    print(bus.read_operation_frame("joint_1"))

finally:
    bus.disable("joint_1")
    bus.disconnect(disable_torque=False)
```

## Examples

The `examples/` folder contains one runnable script per control mode.
All scripts share the same constants block (`CHANNEL`, `MOTOR_NAME`,
`MOTOR_ID`, `MOTOR_MODEL`) at the top, edit those to match your hardware
before running.

| Script | Mode | run_mode | What it does |
| --- | --- | --- | --- |
| `examples/operation_control.py` | Operation control (MIT) | 0 | Tracks a sinusoidal position reference at 200 Hz using `write_operation_frame` with feed-forward velocity. |
| `examples/position_control.py`  | Position (PP) + (CSP)   | 1, 5 | Walks through a few PP waypoints with a trapezoidal profile, then streams a CSP sinusoid at 100 Hz. |
| `examples/velocity_control.py`  | Velocity                | 2 | Steps through a list of target velocities, holding each for a fixed time and printing actual `v` / `iq`. |
| `examples/current_control.py`   | Current                 | 3 | Steps through a small ±Iq profile, printing actual `v` / `iq` / `tau`. Use a free or safely-loaded shaft. |

Run any example with:

```bash
python examples/operation_control.py
```

Each script follows the same safety pattern:

```
disable -> set_run_mode -> enable -> control loop -> write zero setpoint -> disable -> disconnect
```

## API overview

### Bus lifecycle

- `RobstrideBus(channel, motors, calibration=None, bitrate=1_000_000)`
- `bus.connect()`, `bus.disconnect(disable_torque=True)`
- `bus.is_connected`, `bus.scan_channel(channel)`, `bus.ping_by_id(id)`

### Per-motor state

- `bus.enable(motor)`, `bus.disable(motor)`
- `bus.set_run_mode(motor, run_mode)` — `0` MIT, `1` PP, `2` velocity,
  `3` current, `5` CSP
- `bus.read_id(motor)`, `bus.write_id(motor, new_id)`

### Parameter I/O

- `bus.read(motor, ParameterType.X)` → value
- `bus.write(motor, ParameterType.X, value)`

`ParameterType` exposes every documented index (e.g. `MODE`,
`MECHANICAL_POSITION`, `MECHANICAL_VELOCITY`, `IQ_FILTERED`,
`POSITION_TARGET`, `VELOCITY_TARGET`, `IQ_TARGET`, `PP_VELOCITY_MAX`,
`PP_ACCELERATION_TARGET`, `VELOCITY_LIMIT`, `CURRENT_LIMIT`, …).

### Control helpers

| Method | Mode |
| --- | --- |
| `write_operation_frame(motor, position, kp, kd, velocity=0, torque=0)` | Operation control (MIT) |
| `read_operation_frame(motor)` → `(pos, vel, torque, temp)` | Operation control (MIT) |
| `move_to_position_pp(motor, position, velocity_max=None, acceleration=None)` | PP |
| `move_to_position_csp(motor, position, velocity_limit=None)` | CSP |
| `set_target_velocity(motor, velocity, acceleration=None, current_limit=None)` | Velocity |
| `set_target_current(motor, iq)` | Current |

All `*_position*` / `*_velocity` / `*_current` helpers respect the optional
`calibration` dict and convert from user frame to motor frame internally.

## Calibration (optional)

`RobstrideBus` accepts a `calibration` dict so user-frame setpoints can be
expressed regardless of how the motor is mounted:

```python
calibration = {
    "joint_1": {
        "direction": -1,        # flip rotation
        "homing_offset": 1.5,   # rad subtracted from user position
    },
}

bus = RobstrideBus(
    channel="can0",
    motors={"joint_1": Motor(id=0x01, model="rs-01")},
    calibration=calibration,
)
```

When `calibration` is provided, all control helpers automatically apply
`raw = user * direction + homing_offset` on the way out and the inverse on
the way back, so the application code only ever sees user-frame values.

## Safety notes

- Always run `disable` (or rely on `disconnect(disable_torque=True)`) before
  exiting your script. Both are idempotent.
- Mode switches must happen with the motor disabled. The example scripts and
  helper methods follow this rule; if you mix raw `bus.write()` calls with
  control helpers, do the same.
- In current mode there is no velocity feedback loop — even small Iq values
  will accelerate a free shaft very quickly. Always start small and write
  `iq=0` before disabling.
- If you observe `WARNING: Received no response from the motor`, check the
  CAN id, baud rate, terminator, and 24 V/36 V/48 V supply. The motor only
  sends type-2 feedback frames in response to host commands unless active
  reporting (type 24) has been enabled.

## Documentation references

The protocol implementation follows the RobStride RS01 user manual. Key
sections:

- §3.4 — Upper-computer demos for each control mode.
- §4.1 — Private communication protocol (frame layout for types 0/1/2/3/4/
  17/18/21/22/23/24/25).
- §4.3 — Per-mode workflow (operation control, current, velocity, position
  CSP, position PP, stop).
- §4.4 — C reference snippets for enable / operation control / stop /
  parameter write.

## License

MIT — see [LICENSE](LICENSE).
