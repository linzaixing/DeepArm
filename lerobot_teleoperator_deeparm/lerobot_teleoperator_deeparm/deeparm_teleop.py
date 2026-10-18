# -*- coding: utf-8 -*-
"""``DeepArmTeleop``：把本仓库的 PS4 手柄接进 lerobot 的 ``Teleoperator`` 契约

为什么值得自己写一个（而不是直接用内置 ``gamepad``）
--------------------------------------------------------------------------
内置 ``GamepadTeleop`` 的硬件层是 lerobot 自己的 pygame/HID 读取器，按键映射写死
（干预 = 键 5、夹爪 = 键 6/7），且轴映射带着 SVG2 手柄的注释，与 DS4 实测布局不符。
本插件把硬件层换成项目已经在用的 ``arm_control.gamepad.Ps4Gamepad``，从而白拿：

* ``apply_deadzone`` 的「死区内归零 + 残余区间拉伸到 [0,1]」——不是简单的截断
* ``hat_from_buttons`` 在 SDL2 GameController 布局下由按键合成方向键的处理
* 项目统一的轴/键常量（``AXIS_LEFT_Y`` / ``BTN_TRIANGLE`` …），不必再对着裸索引猜

**接口层与上游严格同构**：输出 ``delta_x/delta_y/delta_z``（归一化倍数）+ 离散
``gripper``，并实现 ``get_teleop_events()``，所以它能直接替换内置 ``gamepad``
塞进 HIL-SERL 的 IK 管线，下游一个 processor 都不用改。

分工
--------------------------------------------------------------------------
* ``pad.py``：纯映射（无 lerobot 依赖）→ 可离线自检
* 本文件：只做 lerobot 约定（特征声明 + 生命周期 + 事件枚举转译）
"""

from __future__ import annotations

import logging
import time
from typing import Any

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from .config_deeparm_teleop import DeepArmTeleopConfig
from .pad import PadFrame, PadMapping, PadReader

logger = logging.getLogger(__name__)


class DeepArmTeleop(Teleoperator):
    """DeepArm 六轴臂的 PS4 手柄遥操作（笛卡尔增量，供 HIL-SERL 的 IK 管线消费）

    ⚠️ 它**不输出关节角**。想用 ``lerobot-teleoperate`` 做关节空间手动示教是不行的
    （那条路径的 processor 是 identity，``robot.send_action`` 会把 ``delta_*``
    当成不认识的键）。请走 ``python -m lerobot.rl.learner`` / ``actor``。
    """

    config_class = DeepArmTeleopConfig
    name = "deeparm_teleop"

    def __init__(self, config: DeepArmTeleopConfig, pad: Any | None = None):
        """
        Args:
            config: 见 ``DeepArmTeleopConfig``
            pad: 手柄对象注入。**仅用于离线自检**（传假手柄），真机不要传
                （``connect()`` 会自己懒加载 ``arm_control.gamepad.Ps4Gamepad``）。
        """
        super().__init__(config)
        self.config = config

        self.mapping = PadMapping(
            x_axis=config.x_axis,
            y_axis=config.y_axis,
            z_axis=config.z_axis,
            invert_x=config.invert_x,
            invert_y=config.invert_y,
            invert_z=config.invert_z,
            deadzone=config.deadzone,
            speed_scale=config.speed_scale,
            trigger_threshold=config.trigger_threshold,
            close_trigger_axis=config.close_trigger_axis,
            open_trigger_axis=config.open_trigger_axis,
            intervention_button=config.intervention_button,
            success_button=config.success_button,
            failure_button=config.failure_button,
            rerecord_button=config.rerecord_button,
        )
        self.reader = PadReader(self.mapping)
        self.pad = pad

        #: 最近一帧。``get_action`` 与 ``get_teleop_events`` 必须共用同一帧 ——
        #: lerobot 一个控制帧里会先后调这两个方法，若各自 poll 一次，边沿事件
        #: 会被 ``get_action`` 消费掉、``get_teleop_events`` 只能拿到 False。
        self._last_frame: PadFrame | None = None
        self.logs: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 特征声明（未连接也必须可调用）
    # ------------------------------------------------------------------
    @property
    def action_features(self) -> dict:
        """与内置 ``GamepadTeleop`` 完全同形，便于互换"""
        if self.config.use_gripper:
            return {
                "dtype": "float32",
                "shape": (4,),
                "names": {"delta_x": 0, "delta_y": 1, "delta_z": 2, "gripper": 3},
            }
        return {
            "dtype": "float32",
            "shape": (3,),
            "names": {"delta_x": 0, "delta_y": 1, "delta_z": 2},
        }

    @property
    def feedback_features(self) -> dict:
        # PS4 的震动/灯条没有接进本条链路（``send_feedback`` 只有 unitree_g1 会被调用）
        return {}

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    @property
    def is_connected(self) -> bool:
        return self.pad is not None and bool(getattr(self.pad, "is_open", False))

    @property
    def is_calibrated(self) -> bool:
        # 手柄无需标定
        return True

    def calibrate(self) -> None:
        """no-op：手柄不需要标定（死区在配置里，不在标定文件里）"""
        pass

    def configure(self) -> None:
        """no-op：映射参数在构造期一次性生效"""
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        """打开手柄。相机/机械臂不在这里管 —— 那是 robot 的事。"""
        if self.pad is None:
            # 懒加载：没有手柄也不该让 import 本模块失败
            from arm_control.gamepad import GamepadError, Ps4Gamepad

            pad = Ps4Gamepad(index=self.config.index, deadzone=self.config.deadzone)
            try:
                pad.open()
            except GamepadError as exc:
                raise GamepadError(
                    "{}\n若 pygame 未安装：pip install pygame（或 pip install -e "
                    "'lerobot_teleoperator_deeparm[pygame]'）".format(exc)
                ) from exc
            self.pad = pad
        elif not getattr(self.pad, "is_open", False):
            self.pad.open()

        self.reader.reset()
        self._last_frame = None
        # reset() 清空了按键历史 → 若此刻 △/×/□ 恰好被按住，下一帧会被判成上升沿
        # 而误报一次事件。先 prime 一遍，把「本来就按着」的键记为已知状态。
        self.reader.prime(self.pad.poll())
        logger.info("deeparm_teleop：已连接 %s", self.pad_info())
        logger.info("deeparm_teleop：%s", self.mapping.describe())

    def pad_info(self) -> str:
        if self.pad is None:
            return "手柄未打开"
        info = getattr(self.pad, "info", None)
        return info() if callable(info) else str(self.pad)

    def disconnect(self) -> None:
        if self.pad is not None:
            try:
                self.pad.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("deeparm_teleop：关闭手柄失败：%s", exc)

    # ------------------------------------------------------------------
    # 动作 / 事件
    # ------------------------------------------------------------------
    def _poll_frame(self) -> PadFrame:
        if self.pad is None:
            raise DeviceNotConnectedError(f"{self} 未连接，请先调用 .connect()")
        return self.reader.frame(self.pad.poll())

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        """→ ``{"delta_x", "delta_y", "delta_z"(, "gripper")}``

        增量为**归一化倍数**，米由下游 ``end_effector_step_sizes`` 决定（见 ``pad.py``）。
        """
        t0 = time.perf_counter()
        frame = self._poll_frame()
        self._last_frame = frame
        self.logs["read_pos_dt_s"] = time.perf_counter() - t0
        return frame.action(self.config.use_gripper)

    def get_teleop_events(self) -> dict[TeleopEvents, bool]:
        """HIL-SERL 要的四个档位（``AddTeleopEventsAsInfoStep`` 会强校验本方法存在）

        电平 / 边沿语义：
        * ``IS_INTERVENTION``：L1 按住期间**每帧**为真
        * ``SUCCESS`` / ``RERECORD_EPISODE``：△ / □ 按下的**那一帧**为真
        * ``TERMINATE_EPISODE``：失败或作废重录时为真（与内置 ``GamepadTeleop`` 同义）
        """
        if not self.is_connected:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
            }

        # 复用 get_action() 那一帧，避免重复 poll 把边沿吃掉
        if self._last_frame is None:
            self._last_frame = self._poll_frame()

        ev = self.reader.consume_events()
        return {
            TeleopEvents.IS_INTERVENTION: bool(ev.is_intervention),
            TeleopEvents.TERMINATE_EPISODE: bool(ev.failure or ev.rerecord),
            TeleopEvents.SUCCESS: bool(ev.success),
            TeleopEvents.RERECORD_EPISODE: bool(ev.rerecord),
        }

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        """no-op：PS4 的震动没有接进本条链路"""
        pass
