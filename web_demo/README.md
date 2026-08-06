# Robstride rs-00 电机运控模式网页 Demo

通过网页界面演示 rs-00 电机在**全部 5 种运控模式**下的运动表现，支持实时调参与
轨迹可视化。基于本仓库 `robstride_dynamics` SDK 的协议与示例构建。

## 特性

- **5 种运控模式全覆盖**（与 SDK / RS01 手册一致）：
  | 模式 | run_mode | 说明 |
  | --- | --- | --- |
  | MIT 运控模式 | 0 | 单帧阻抗控制：位置 + 前馈速度 + 前馈力矩 + kp/kd |
  | PP 位置模式 | 1 | 梯形规划位置：vel_max / acc_set / loc_ref |
  | 速度模式 | 2 | 速度闭环：limit_cur / acc_rad / spd_ref |
  | 电流模式 | 3 | 直接 Iq 控制：iq_ref（无速度闭环） |
  | CSP 同步位置模式 | 5 | 流式位置 + 速度限幅：limit_spd / loc_ref |

- **仿真器 + 真机双后端**：
  - 内置物理仿真器（二阶输出轴动力学 + 各模式控制律），**无需硬件 / 无需 Linux
    SocketCAN** 即可在 Windows / macOS 上独立运行演示。
  - 勾选「真机 (SocketCAN)」并安装 SDK 后，自动切换到真实 `RobstrideBus`（Linux）。
  - 真机不可用时自动回退到仿真器并给出日志提示。

- **实时可视化**：
  - 位置 / 速度 / 力矩 双带时间序列图（含参考轨迹虚线），10s 滚动窗口。
  - 电机输出轴圆盘指针（实际位置 + 参考位置）。
  - 状态读数：位置 / 速度 / 力矩 / 电流 / 温度 / 电压。

- **自动演示脚本**（直观展示参数对运动表现的影响）：
  - MIT 正弦轨迹跟踪、MIT 阶跃响应（观察 kp/kd 对超调/收敛的影响）
  - CSP 正弦跟踪、PP 多点巡航
  - 速度阶跃、电流阶跃

- **交互调参**：每个模式独立参数面板，滑块拖动实时下发指令（MIT 节流到 ~25Hz）。

## 快速开始

### 1. 安装依赖

```bash
pip install -r web_demo/requirements.txt
```

> 仿真器模式仅需 `fastapi` + `uvicorn`，**不需要** `python-can` 或本仓库的 SDK。

### 2. 启动

在项目根目录下：

```bash
python -m web_demo.run
```

或：

```bash
python web_demo/run.py
```

### 3. 打开浏览器

访问 <http://localhost:8000>

### 4. 操作流程

1. 默认选中「仿真器」，点击「连接」→ 顶部徽章显示「已连接」「仿真器」。
2. 点击「使能」→ 电机使能，数据流自动开启，图表开始滚动。
3. 选择运行模式标签，拖动参数滑块或点击「发送指令」。
4. 或点击「自动演示脚本」中的按钮，观察轨迹跟踪 / 阶跃响应。
5. 任何时候可点击「紧急停止」立即失能。

## 推荐演示路径

观察**参数对运动表现的影响**：

- **MIT 阶跃响应**：设置 Kp=20、Kd=1 → 适度超调；调高 Kp=100、Kd=0.5 → 明显振荡；
  再提高 Kd=3 → 阻尼增强、振荡消失。直观体现阻抗参数整定。
- **MIT 正弦跟踪**：低 Kp 时实际位置滞后于参考（虚线）；提高 Kp 减小跟踪误差。
- **PP 多点巡航**：调整 vel_max / acc_set 观察梯形速度规划曲线。
- **速度阶跃**：调整 acc_rad 观察加速段斜率变化。
- **电流阶跃**：注意空载下小电流即快速加速（无速度闭环），体现手册中的安全提示。

## 使用真机

1. 在 Linux 上拉起 SocketCAN：
   ```bash
   sudo ip link set can0 up type can bitrate 1000000
   ```
2. 安装本仓库 SDK（含 `python-can`）：
   ```bash
   pip install -e .
   pip install python-can
   ```
3. 网页中选择「真机 (SocketCAN)」，填好通道 / 电机 ID / 型号，点击「连接」。

> ⚠ 真机模式下电机会真实运动，请确保输出轴安全。模式切换会在失能状态下进行
> （符合 RS01 手册要求）。

## 架构

```
web_demo/
├── app.py              # FastAPI 后端：REST + WebSocket 流式反馈（50Hz）
├── simulator.py        # 自包含物理仿真器（1kHz 动力学积分，镜像 SDK 接口）
├── motor_interface.py  # 统一 MotorBackend 抽象：真机 / 仿真自动切换
├── run.py              # uvicorn 启动脚本
├── requirements.txt
├── README.md
└── static/
    ├── index.html      # 主界面（5 模式标签 + 参数面板 + 演示按钮）
    ├── style.css       # 暗色主题
    └── app.js          # WebSocket 通信 / 实时图表 / 电机圆盘
```

### 通信协议

- REST：`GET /api/status`、`GET /api/limits`、`POST /api/connect`、`POST /api/disconnect`
- WebSocket `/ws`：双向 JSON，详见 [app.py](app.py) 顶部文档字符串。
  - 客户端：`connect` / `enable` / `set_mode` / `control` / `start_demo` / `emergency_stop` …
  - 服务端：`feedback`（50Hz 状态帧）/ `status` / `log` / `demo_started` / `demo_finished`

### 仿真器物理模型

输出轴二阶系统：`J·ÿ = τ_motor − b·ẏ − friction`，其中 `J=0.05 kg·m²`，
`b=0.02 Nm·s/rad`，力矩饱和 ±17 Nm，速度限幅 ±50 rad/s。各模式控制律见
[simulator.py](simulator.py) 中 `_compute_torque`。

rs-00 缩放常量（位置 ±4π、速度 ±50、力矩 ±17、kp 0-500、kd 0-5）镜像自
[robstride_dynamics/table.py](../robstride_dynamics/table.py)。

## 安全说明

- 仿真器模式无任何物理风险，可自由探索极端参数。
- 真机模式请遵循 [examples/](../examples/) 中的安全规范：失能后再切换模式、
  电流模式从零开始、退出前写零目标值。
