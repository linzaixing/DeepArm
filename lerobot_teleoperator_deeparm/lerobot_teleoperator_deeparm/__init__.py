# -*- coding: utf-8 -*-
"""LeRobot Teleoperator 插件：DeepArm 六轴臂的 PS4 手柄遥操作（deeparm_teleop）

⚠️ 发行版名与顶层包名**必须**都写成 ``lerobot_teleoperator_deeparm``（下划线）：
``lerobot.utils.import_utils.register_third_party_plugins()`` 是拿 ``importlib.metadata``
里的**发行版名**直接去 ``importlib.import_module()`` 的，带连字符会 import 失败，
插件就不会被发现。

定位（重要）
--------------------------------------------------------------------------
本插件输出的是**笛卡尔增量**（``delta_x/delta_y/delta_z`` + ``gripper``），
不是关节角。它服务于 HIL-SERL 那条链路：

    teleop.get_action()  →  MapDeltaActionToRobotActionStep  →  EEReferenceAndDelta
    →  EEBoundsAndSafety  →  GripperVelocityToJoint  →  InverseKinematicsRLStep

所以在 ``lerobot-teleoperate`` / ``lerobot-record``（默认 identity processor）里
直接配它，``robot.send_action()`` 会因为拿到 ``delta_*`` 而报「没有可用关节键」——
这是**预期行为**，不是 bug。要走这条链路请用 ``python -m lerobot.rl.learner`` /
``python -m lerobot.rl.actor``（环境里会自动装 IK 管线）。
"""

from __future__ import annotations

import os
import sys


def _ensure_repo_on_path() -> None:
    """让 ``import arm_control`` 在本仓库源码树里可用（与 robot 插件同构）。"""
    try:
        import arm_control  # noqa: F401

        return
    except ImportError:
        pass

    # __file__ = <repo>/lerobot_teleoperator_deeparm/lerobot_teleoperator_deeparm/__init__.py
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.isdir(os.path.join(repo_root, "arm_control")) and repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

# 导入即在 draccus 的 ChoiceRegistry 上完成注册（TeleoperatorConfig.register_subclass）。
#
# ⚠️ 只放过 lerobot 自身的 ImportError：离线自检跑在不带 torch 的环境里，
#    但**我们自己写错的 import 必须照常抛出来**，不能被吞掉。
try:
    from .config_deeparm_teleop import DeepArmTeleopConfig  # noqa: E402
    from .deeparm_teleop import DeepArmTeleop  # noqa: E402

    __all__ = ["DeepArmTeleop", "DeepArmTeleopConfig"]
except ImportError as _exc:  # noqa: PERF203
    if "lerobot" not in str(_exc):
        raise
    __all__ = []
