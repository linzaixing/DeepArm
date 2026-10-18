# -*- coding: utf-8 -*-
"""``deeparm_teleop`` 的 TeleoperatorConfig（含 draccus 注册）

⚠️ 类名必须**恰好**是 ``DeepArmTeleopConfig``：``make_device_from_device_class()``
是拿 config 类名去掉尾部 ``Config`` 得到设备类名（→ ``DeepArmTeleop``）再去候选模块里找。
候选模块按顺序是：本模块 → 父包（``__init__`` 已导出 ``DeepArmTeleop``）→
父包.deeparmteleop → 父包.deeparm_teleop（``config_`` 前缀替换），前两个就能命中。
"""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.teleoperators import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("deeparm_teleop")
@dataclass
class DeepArmTeleopConfig(TeleoperatorConfig):
    """PS4 手柄 → 笛卡尔增量（归一化倍数）→ HIL-SERL 的 IK 管线

    命令行示例::

        python -m lerobot.rl.learner --config_path=<hilserl.json>

    对应 JSON 里的 ``teleop`` 段::

        {"type": "deeparm_teleop", "id": "ps4", "deadzone": 0.12, "use_gripper": true}

    ⚠️ ``use_gripper=true`` 时 ``get_action()`` 一定带 ``gripper`` 键。
    上游 ``MapDeltaActionToRobotActionStep`` 是**无条件** ``action.pop("gripper")`` 的，
    所以走 IK 管线时这里必须是 True，且与 env 的 ``processor.gripper.use_gripper``
    一致，否则会 KeyError 或关节数对不上。
    """

    # ---- 设备 ----
    #: 手柄索引（多手柄时选第几个）。用 `python -m arm_control.gamepad --list` 查看。
    index: int = 0
    #: 摇杆死区。复用 arm_control.gamepad.apply_deadzone：死区内归零并把剩余区间
    #: 重新拉伸到 [0,1]（小信号不会被吃掉）。
    deadzone: float = 0.12
    #: 增量倍率。**不是米**：真正的米由 HIL-SERL 配置里的
    #: ``processor.inverse_kinematics.end_effector_step_sizes`` 决定
    #: （``EEReferenceAndDelta`` 里 ``delta_p = target_x * step_sizes["x"]``）。
    #: 这里留一个总倍率，方便现场统一调手感而不用改 step_sizes。
    speed_scale: float = 1.0

    # ---- 轴映射（DS4 / SDL2 默认；不同固件可能不同，先跑 --dump 确认）----
    #: 轴 1 = 左摇杆 Y（上为负）→ delta_x（前后）
    x_axis: int = 1
    #: 轴 0 = 左摇杆 X → delta_y（左右）
    y_axis: int = 0
    #: 轴 3 = 右摇杆 Y（上为负）→ delta_z（上下）
    z_axis: int = 3
    #: SDL2 的 Y 轴「上为负」，要取反才符合「前推=+x / 上推=+z」的直觉
    invert_x: bool = True
    invert_y: bool = True
    invert_z: bool = True

    # ---- 夹爪 ----
    #: 是否输出 ``gripper``（见类文档的 ⚠️）
    use_gripper: bool = True
    #: 扳机阈值（归一化到 [0,1] 之后）。未按 = 0.0，按到底 = 1.0。
    trigger_threshold: float = 0.5
    #: 轴 4 = L2 → 闭合
    close_trigger_axis: int = 4
    #: 轴 5 = R2 → 张开
    open_trigger_axis: int = 5

    # ---- 按键 ----
    #: L1：按住 = 人类干预中（电平语义，松开即退出干预）
    intervention_button: int = 4
    #: △：本回合成功（上升沿触发，只报一帧）
    success_button: int = 3
    #: ×：本回合失败（上升沿）
    failure_button: int = 0
    #: □：本回合作废重录（上升沿）
    rerecord_button: int = 2
