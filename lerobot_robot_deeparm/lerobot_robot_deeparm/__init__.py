# -*- coding: utf-8 -*-
"""
lerobot_robot_deeparm —— DeepArm 六轴臂的 LeRobot 适配器（HIL-SERL 真机训练）

包结构
------
  * `deeparm_limits` —— 关节限值（与 arm_web 限幅器同源；依赖 `arm_control` + `numpy`）
  * `ws_client`      —— arm_web `/ws` 薄客户端（后台线程维护最新帧）
  * `config_deeparm` —— `DeepArmConfig(RobotConfig)`，注册名 `"deeparm"`
  * `deeparm`        —— `DeepArm(Robot)`

发现机制
--------
LeRobot 的 `register_third_party_plugins()` 会 import 所有**发行名以
`lerobot_robot_` 开头**的包（即本包），import 时即完成 `RobotConfig` 注册。
另外 `make_device_from_device_class()` 约定「设备类名 = 配置类名去掉 `Config`」，
故 `DeepArmConfig` ↔ `DeepArm`，且 `DeepArm` 必须能从 `lerobot_robot_deeparm.deeparm`
导入 —— 正是本包的布局。

注意：`config_deeparm` / `deeparm` 依赖 `lerobot`，只在训练环境 `lerobot312`
里可用；`deeparm_limits` / `ws_client` 不依赖 lerobot（但 `deeparm_limits` 依赖
`arm_control` + `numpy`），可在 `arm311` 里离线自测。
故此处**仅**在 lerobot 确实缺失时跳过导入，不吞掉真实错误。
"""

__all__ = []

try:
    import lerobot  # noqa: F401
except ImportError:  # 离线自测环境（arm311）：无 lerobot，只暴露无依赖子模块
    pass
else:
    from .config_deeparm import DeepArmConfig  # noqa: F401
    from .deeparm import DeepArm  # noqa: F401

    __all__ = ["DeepArm", "DeepArmConfig"]
