# -*- coding: utf-8 -*-
"""
DeepArm 的 LeRobot 机器人配置（BYOH 约定：`config_<name>.py` + `@RobotConfig.register_subclass`）

命名约定（务必遵守，LeRobot 靠它自动发现设备类）
------------------------------------------------
当 LeRobot 的 `make_robot_from_config()` 遇到未知 `config.type` 时，会走
`make_device_from_device_class(config)`：它取 `config.__class__.__module__`，
去掉类名结尾的 `Config` 得到设备类名（`DeepArmConfig` → `DeepArm`），然后在
若干候选模块里找该类。候选顺序为：
    `lerobot_robot_deeparm.config_deeparm` → `lerobot_robot_deeparm`
    → `lerobot_robot_deeparm.deeparm` → （把 `config_deeparm` 换成 `deeparm`）
所以 **`DeepArm` 必须放在 `lerobot_robot_deeparm/deeparm.py`**（本文件是 config，
设备类在 deeparm.py），且类名必须是 `DeepArmConfig` / `DeepArm` 这一对。

Route B（官方 HIL-SERL，笛卡尔动作 + IK）
----------------------------------------
`robot.bus.motors` 键 = `["first_joint" … "fifth_joint", "gripper"]`，
观测/动作里的 `*.pos` 一律是 **URDF 关节角（度）**（由 `sign_mapping.json` 的
sign/m0 从电机读数换算），IK 由 HIL-SERL 处理器在**度**空间求解（见
`deeparm_kinematics.py`）。本适配器**自己做**增量钳制与软限位夹紧，使 arm_web 的
`SafetyLimiter` 只作最后一道后备闸。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.robots.config import RobotConfig


@dataclass
class DeepArmCameraSpec:
    """
    一路相机的取帧参数（仅声明，帧由 arm_web 的 HTTP 接口提供）。

    字段 `width` / `height` / `fps` 必须齐全：`RobotConfig.__post_init__`
    会对 `cameras` 里的每一项校验这三个属性，缺一即抛 ValueError。
    """

    #: 工作分辨率（相机侧；训练用的特征尺寸另由 `DeepArmConfig.image_size` 决定）
    width: int = 640
    height: int = 480
    #: 期望帧率
    fps: int = 10


@RobotConfig.register_subclass("deeparm")
@dataclass
class DeepArmConfig(RobotConfig):
    """
    DeepArm 六轴臂（ID1~ID5 臂关节 + ID6 夹爪）的 LeRobot 配置（Route B / HIL-SERL）。
    """

    #: 后端：`"ws"` 走 arm_web 的 `/ws`（真机/仿真均可用）；
    #: `"sim"` 在同进程内直驱 `arm_web.sim_arm.SimArm`（用于离线自测）
    backend: str = "ws"

    #: arm_web 控制面地址
    ws_url: str = "ws://127.0.0.1:8010/ws"
    #: arm_web 相机快照接口（`?cam=wrist|global`）
    cam_url: str = "http://127.0.0.1:8010/api/camera/snapshot"

    #: 臂关节电机 ID（ID1~ID5）
    arm_ids: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    #: 夹爪电机 ID
    gripper_id: int = 6

    #: `sign_mapping.json` 路径（None = 仓库内 `arm_control/sign_mapping.json`）
    sign_mapping_path: str | None = None

    #: **connect() 时是否自动使能**。⚠️ 使能 = 关节上电、臂会上电保持/运动，
    #: 需已支撑好机械臂且周围无人。HIL-SERL 训练必须为 True（否则 `RobotEnv`
    #: 构造时读观测就会因未使能而抛安全异常）；默认 False 以防误上电。
    enable_on_connect: bool = False

    #: 单步动作幅值上界（rad，**电机读数空间**）—— 与 arm_web `JointLimit.max_step`
    #: 同量纲；适配器会换算成 `.pos`（度）域的增量上限（|Δq| = |Δm|，sign=±1）。
    max_delta: float = 0.02

    #: 使能增益与探索窗口（传递给 arm_web 的 `enable{kp,kd,window}`）
    kp: float = 20.0
    kd: float = 1.0
    window: float = 0.6

    #: `enable()` 后轮询等待 `state.enabled` 置起的超时（s）。arm_web 的 `arm.enable()`
    #: 跑在 `asyncio.to_thread`（逐电机握手 + 健康检查），耗时可达数秒；不等生效就返回
    #: 会让紧随其后的 `get_observation()` 读到 `enabled=False` 而抛安全异常。
    enable_timeout: float = 10.0

    #: 图像特征尺寸 `(宽, 高)`；`observation_features` 里声明为 `(高, 宽, 3)`
    image_size: tuple[int, int] = (128, 128)

    #: 要采集的相机（键名会成为 `observation.images.<键>`）
    cameras: dict[str, DeepArmCameraSpec] = field(
        default_factory=lambda: {
            "wrist": DeepArmCameraSpec(),
            "global": DeepArmCameraSpec(),
        }
    )

    #: 单帧 state 的最大容忍年龄（s）；超过即判定链路停滞并抛安全异常
    state_timeout: float = 1.0
