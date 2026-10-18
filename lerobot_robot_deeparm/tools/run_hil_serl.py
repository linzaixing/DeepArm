# -*- coding: utf-8 -*-
"""
DeepArm × LeRobot HIL-SERL 启动器（Route B：官方笛卡尔动作 + IK）

为什么需要这个启动器
--------------------
lerobot 0.6.1 的 HIL-SERL 主流水线（`lerobot.rl.gym_manipulator`）会在内部构造
`lerobot.model.RobotKinematics`，其缺省实现基于 **placo**。placo **没有任何 Windows
轮子**（PyPI 仅 macosx/manylinux），本机训练环境 `lerobot312` 装不了。本仓库改用纯
NumPy 的 `DeepArmKinematics`（**同接口**）替代它，且 **不改 site-packages**——
这样升级 lerobot 时不会丢掉改动。

做法：在调 `gym_manipulator.main()` **之前**，把下面 4 个模块命名空间里的
`RobotKinematics` 符号替换为 `DeepArmKinematics`：

    lerobot.model.kinematics                            （类定义所在）
    lerobot.model                                       （`from lerobot.model import ...` 的来源）
    lerobot.robots.so_follower.robot_kinematic_processor（处理器 dataclass 的类型注解）
    lerobot.rl.gym_manipulator                          （HIL-SERL 主模块，实际构造求解器处）

接口兼容性（已逐条核对官方源码 `lerobot/model/kinematics.py` 与
`lerobot/robots/so_follower/robot_kinematic_processor.py`）：

  * `forward_kinematics(q_deg) -> 4x4`                  —— 一致
  * `inverse_kinematics(q_cur, T_des)`                  —— 一致（RL 路径只用这两个位置参数）
  * 构造签名 `(urdf_path, target_frame_name, joint_names)` —— 一致；
    `DeepArmKinematics` 另有可选 `soft_limits`，缺省即用「实测机械全行程」经
    `sign_mapping.json` 的 sign/m0 换算、两侧内缩 `CART_SOFT_MARGIN`（与 IK/arm_web 同源）。

用法
----
    conda run -n lerobot312 python tools/run_hil_serl.py --config_path <cfg.json>
    # 覆盖 config 内字段（优先级最高）：
    conda run -n lerobot312 python tools/run_hil_serl.py <cfg.json> --mode record --device cuda

    # 只做「不连真机」的离线自检：解析配置 + 构造处理器 + 打印流水线，不进入控制循环
    conda run -n lerobot312 python tools/run_hil_serl.py <cfg.json> --check

⚠️ 安全：真机（`env.robot.backend="ws"` + `enable_on_connect=true`）一旦运行即
    **关节上电、臂会上电保持/运动**。首次冒烟务必先把配置里的 `backend` 设为
    `"sim"`（同进程直驱 `arm_web.sim_arm.SimArm`），跑通后再切真机；真机运行须加 `--yes`。
"""

from __future__ import annotations

import argparse
from pathlib import Path

# ⚠️ 本文件**刻意不修改 sys.path**。
#
# 本仓库布局是「仓库根 / lerobot_robot_deeparm(插件工程根) / lerobot_robot_deeparm(真包)」，
# 即仓库根下有一个与**发行包同名**的目录。该发行包已以 editable 方式装在 `lerobot312`，
# 其 `.pth` 用的是 setuptools 的 `_EditableFinder`——它被 **append 到 `sys.meta_path`**，
# 因此**排在 `PathFinder`（按 sys.path 顺序查找）之后**。只要仓库根出现在 `sys.path` 里，
# `PathFinder` 就会先命中仓库根下那个**无 `__init__.py` 的命名空间目录**，`import
# lerobot_robot_deeparm` 会静默拿到空壳（不注册 `"deeparm"`、没有 `DeepArm`）。
# 故这里**绝不能**把仓库根加进 sys.path；`arm_control` / `arm_web` 由包内
# `deeparm_limits.py` 自行按绝对路径加入（那是包导入之后，不会再遮蔽本包）。


def patch_kinematics() -> None:
    """
    把 4 处 `RobotKinematics` 符号替换为 `DeepArmKinematics`（纯 NumPy，无 placo）。

    **必须在** `gym_manipulator.main()` 之前调用——`main()` 里的 `make_processors()`
    会构造求解器实例。
    """
    from lerobot_robot_deeparm.deeparm_kinematics import DeepArmKinematics

    import lerobot.model as lm
    import lerobot.model.kinematics as lm_kin
    import lerobot.robots.so_follower.robot_kinematic_processor as rkp
    import lerobot.rl.gym_manipulator as gm

    for mod in (lm_kin, lm, rkp, gm):
        if hasattr(mod, "RobotKinematics"):
            mod.RobotKinematics = DeepArmKinematics

    # 打印实际生效的类，便于日志确认（若某模块没有该符号则显示 None）
    print("[run_hil_serl] RobotKinematics 替换完成：")
    for mod in (lm_kin, lm, rkp, gm):
        print("    {:<60} -> {}".format(mod.__name__, getattr(mod, "RobotKinematics", None)))


def register_plugins() -> None:
    """
    触发第三方/可选设备的注册（draccus 解析 `.type` 时依赖 ChoiceRegistry 已注册）。

    * `lerobot_robot_deeparm`：注册 `RobotConfig` 子类 `"deeparm"`
      （`lerobot.configs.parser.load_plugin` 会 import 所有发行名以 `lerobot_robot_` 开头的包，
       这里显式 import 一次即可）。
    * `lerobot.teleoperators.gamepad`：注册 `TeleoperatorConfig` 子类 `"gamepad"`
      （`lerobot.teleoperators.__init__` **不**导入它；`gym_manipulator` 虽会导入，
       但显式导入可保证 `--check` / 仅解析配置时也已注册）。
    """
    import lerobot_robot_deeparm as pkg
    import lerobot.teleoperators.gamepad  # noqa: F401

    # 防「同名命名空间目录」静默遮蔽：仓库根下有个与发行包同名的目录，若它排在
    # site-packages 之前，`import lerobot_robot_deeparm` 会命中那个空目录，导入静默
    # 「成功」但不注册 `"deeparm"`。这里显式校验，把静默失败变成可操作的报错。
    if not hasattr(pkg, "DeepArmConfig"):
        raise SystemExit(
            "导入 `lerobot_robot_deeparm` 命中了同名命名空间目录（未拿到 DeepArmConfig）："
            "{!r}\n"
            "  原因：'<repo>/lerobot_robot_deeparm/' 与发行包同名，且排在 sys.path 前面。\n"
            "  解决：用脚本路径调用（sys.path[0] 会是 tools/ 而非仓库根），或从 sys.path 中"
            "移除仓库根/cwd 后再运行。".format(getattr(pkg, "__file__", None) or pkg.__path__))

    # —— DeepArm 手柄遥操作插件（配置里的 `"type": "deeparm_teleop"`）——
    # 上一步 `import lerobot_robot_deeparm` 会经 `deeparm_limits.py` 把**仓库根**插到
    # `sys.path` 最前；而仓库根下有一个与发行包同名的目录
    # `<repo>/lerobot_teleoperator_deeparm/`。`_EditableFinder` 排在 PathFinder **之后**，
    # 故此后按名字 import 会命中那个**无 `__init__.py` 的命名空间目录**（静默拿到空壳，
    # 不注册 `"deeparm_teleop"`）。把**插件工程目录**前置到 sys.path，PathFinder 会先命中
    # 其下带 `__init__.py` 的真包，从而正确解析。
    import sys

    _tele_pdir = Path(__file__).resolve().parents[2] / "lerobot_teleoperator_deeparm"
    if _tele_pdir.is_dir() and str(_tele_pdir) not in sys.path:
        sys.path.insert(0, str(_tele_pdir))
    import lerobot_teleoperator_deeparm as tele_pkg

    if not hasattr(tele_pkg, "DeepArmTeleopConfig"):
        raise SystemExit(
            "导入 `lerobot_teleoperator_deeparm` 未拿到 DeepArmTeleopConfig：{!r}\n"
            "  原因：仓库根下的同名目录遮蔽了发行包（见上）。\n"
            "  解决：确认已 `pip install -e lerobot_teleoperator_deeparm`，且用脚本路径"
            "调用（sys.path[0] 为 tools/）。".format(
                getattr(tele_pkg, "__file__", None) or getattr(tele_pkg, "__path__", None)
            )
        )


def build_config(config_path: str):
    """用 draccus 把 JSON/YAML 解析成 `GymManipulatorConfig`。"""
    import draccus

    import lerobot.rl.gym_manipulator as gm

    # ⚠️ 必须显式传 `args=[]`：draccus.parse 默认会去读 `sys.argv[1:]`，
    # 会把我们自己的参数（config 路径 / --check / --yes）当成它的 CLI 参数而报
    # "unrecognized arguments"。本启动器只用「配置文件 + 自己的 argparse」。
    return draccus.parse(config_class=gm.GymManipulatorConfig,
                         config_path=config_path, args=[])


def _safety_gate(cfg, yes: bool, check: bool) -> None:
    """
    真机安全门：`backend="ws"` 且 `enable_on_connect=True` 时运行即上电，须显式 `--yes`。
    """
    robot = getattr(getattr(cfg, "env", None), "robot", None)
    backend = getattr(robot, "backend", None)
    enable = bool(getattr(robot, "enable_on_connect", False))
    # `--check` 只解析配置/构造处理器，**不 connect、不上电**，故无需 `--yes` 放行；
    # 只有真正进入控制循环（record/replay/训练）时才要求 `--yes`。
    if backend == "ws" and enable and not yes and not check:
        raise SystemExit(
            "拒绝启动：真机配置（backend='ws', enable_on_connect=true）运行即"
            "**关节上电、臂会上电保持/运动**。\n"
            "  · 首次冒烟请先把配置里的 `env.robot.backend` 改为 \"sim\"（同进程直驱 SimArm）；\n"
            "  · 确认安全（已支撑机械臂、周围无人）后，加 `--yes` 再运行。"
        )
    if check:
        print("[run_hil_serl] --check：只构造环境与处理器链，不进入控制循环。")
        if backend == "ws" and enable:
            print("[run_hil_serl] ⚠️ 该配置为真机使能配置；--check **仍会 connect 真机**"
                  "（上游 make_robot_env 会连接机器人 + 手柄）→ 会连上硬件并使能，"
                  "但不下发动作、不进控制循环。")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="DeepArm HIL-SERL 启动器（patch placo→NumPy IK 后调 gym_manipulator）")
    ap.add_argument("config_path", nargs="?", default=None,
                    help="GymManipulatorConfig JSON/YAML 路径")
    ap.add_argument("--config_path", dest="config_path_opt", default=None,
                    help="同上（也可用位置参数）")
    ap.add_argument("--mode", default=None, choices=["record", "replay"],
                    help="覆盖 config 内的 mode")
    ap.add_argument("--device", default=None, help="覆盖 config 内的 device（如 cuda / cpu）")
    ap.add_argument("--check", action="store_true",
                    help="只解析配置并构造处理器、打印流水线，不进入控制循环")
    ap.add_argument("--yes", action="store_true",
                    help="确认真机（backend=ws + enable_on_connect）安全，允许上电运行")
    args = ap.parse_args(argv)

    config_path = args.config_path_opt or args.config_path
    if not config_path:
        ap.error("必须提供 config_path（位置参数或 --config_path）")
    if not Path(config_path).is_file():
        raise SystemExit("config_path 不存在：{}".format(config_path))

    # 1) 注册可选设备（draccus 解析前）
    register_plugins()
    # 2) 替换运动学求解器（main() 构造处理器前）
    patch_kinematics()

    # 3) 解析配置
    cfg = build_config(config_path)
    if args.mode:
        cfg.mode = args.mode
    if args.device:
        cfg.device = args.device
    print("[run_hil_serl] mode={!r} device={!r}".format(cfg.mode, cfg.device))

    # 4) 真机安全门
    _safety_gate(cfg, yes=args.yes, check=args.check)

    import lerobot.rl.gym_manipulator as gm

    if args.check:
        # 不进入 control_loop，但**仍会 connect**（上游 make_robot_env 会连接机器人 + 手柄）；
        # 这里只验证处理器链能构造出来，不下发任何动作。
        env, teleop_device = gm.make_robot_env(cfg.env)
        env_processor, action_processor = gm.make_processors(env, teleop_device, cfg.env, cfg.device)
        print("[run_hil_serl] observation_space =", env.observation_space)
        print("[run_hil_serl] action_space      =", env.action_space)
        print("[run_hil_serl] env_processor     =", env_processor)
        print("[run_hil_serl] action_processor   =", action_processor)
        print("[run_hil_serl] --check OK（处理器链已构造；未下发动作、未开始采集/训练）")
        return

    # 5) 正式进入 HIL-SERL（record / replay / 训练）
    gm.main(cfg)


if __name__ == "__main__":
    main()
