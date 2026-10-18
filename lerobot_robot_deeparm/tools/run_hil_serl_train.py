# -*- coding: utf-8 -*-
"""
DeepArm × LeRobot HIL-SERL 在线训练启动器（actor / learner 双进程）

为什么需要这个启动器
--------------------
与 `run_hil_serl.py` 同一个原因：训练入口 `lerobot.rl.learner` / `lerobot.rl.actor`
也会经 `make_robot_env` / `make_processors` 构造 `lerobot.model.RobotKinematics`
（placo 版，**Windows 无轮子**）。故必须**先在进程内**把该符号替换成纯 NumPy 的
`DeepArmKinematics`，再进各自的主逻辑；否则要么 import 失败，要么求解器行为不一致。

本脚本复用 `run_hil_serl.py` 的 `register_plugins()` / `patch_kinematics()`（单一来源），
只额外负责：按 `--role` 进 `learner.train_cli(cfg)` 或 `actor.actor_cli(cfg)`。

用法
----
    # 1) learner 必须先起（SAC learner，开 gRPC 服务供 actor 连接）
    conda run -n lerobot312 python tools/run_hil_serl_train.py \\
        --role learner --config_path configs/hil_serl_deeparm_train.json

    # 2) 再起 actor（连真机、跑 env、人工介入）
    conda run -n lerobot312 python tools/run_hil_serl_train.py \\
        --role actor --config_path configs/hil_serl_deeparm_train.json --yes

    # 离线自检：只解析 + validate 训练配置，**不连任何硬件**
    conda run -n lerobot312 python tools/run_hil_serl_train.py \\
        --role learner --config_path <cfg.json> --check

⚠️ actor 一旦运行即**关节上电并持续接收策略动作**（人类介入用 L1），故须 `--yes`。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 让 `import run_hil_serl` 能找到同目录的启动器脚本（tools/ 下无同名遮蔽目录，安全）。
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# 本机直连 huggingface.co 超时（WinError 10060），而 `make_policy` 的视觉编码器
# `vision_encoder_name="lerobot/resnet10"` 必须联网下载（modeling_gaussian_actor.py:544）。
# 默认走 HF 镜像；若运行前已自行设置 HF_ENDPOINT 则尊重用户设置（setdefault 不覆盖）。
# 模块级设置 ⇒ spawn 出的子进程在 spawn 时继承该环境变量。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def build_train_config(config_path: str):
    """用 draccus 把 JSON/YAML 解析成 `TrainRLServerPipelineConfig`。"""
    import draccus

    from lerobot.rl.train_rl import TrainRLServerPipelineConfig

    # ⚠️ 与 run_hil_serl 同理：必须显式传 args=[]，否则 draccus 会去读 sys.argv[1:]，
    # 把我们自己的参数当成它的 CLI 参数而报 "unrecognized arguments"。
    return draccus.parse(config_class=TrainRLServerPipelineConfig,
                         config_path=config_path, args=[])


def _actor_safety_gate(cfg, role: str, yes: bool, check: bool) -> None:
    """
    actor 真机安全门：`backend="ws"` 且 `enable_on_connect=True` 时运行即上电 +
    持续接收策略动作，须显式 `--yes`。learner 不碰硬件，无需放行。
    """
    if role != "actor":
        return
    robot = getattr(getattr(cfg, "env", None), "robot", None)
    backend = getattr(robot, "backend", None)
    enable = bool(getattr(robot, "enable_on_connect", False))
    if backend == "ws" and enable and not yes and not check:
        raise SystemExit(
            "拒绝启动 actor：真机配置（backend='ws', enable_on_connect=true）运行即"
            "**关节上电并持续接收策略动作**（人类介入用 L1）。\n"
            "  · 首次冒烟请先把训练 JSON 里 `env.robot.backend` 改为 \"sim\";\n"
            "  · 确认安全（已支撑机械臂、周围无人、手柄在位并已唤醒）后，加 `--yes`。"
        )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="DeepArm HIL-SERL 在线训练启动器（patch placo→NumPy IK 后进 actor/learner）")
    ap.add_argument("--role", required=True, choices=["learner", "actor"],
                    help="learner（SAC 训练服务，先起）或 actor（env 交互 + 人工介入）")
    ap.add_argument("config_path", nargs="?", default=None,
                    help="TrainRLServerPipelineConfig JSON/YAML 路径")
    ap.add_argument("--config_path", dest="config_path_opt", default=None,
                    help="同上（也可用位置参数）")
    ap.add_argument("--check", action="store_true",
                    help="只解析配置并 validate、打印关键字段，不连任何硬件、不进训练")
    ap.add_argument("--yes", action="store_true",
                    help="确认 actor 真机（backend=ws + enable_on_connect）安全，允许上电运行")
    args = ap.parse_args(argv)

    config_path = args.config_path_opt or args.config_path
    if not config_path:
        ap.error("必须提供 config_path（位置参数或 --config_path）")
    if not Path(config_path).is_file():
        raise SystemExit("config_path 不存在：{}".format(config_path))

    # 复用 run_hil_serl 的注册 + 运动学 patch（同一来源，避免两处漂移）
    from run_hil_serl import patch_kinematics, register_plugins

    # 1) 注册可选设备（draccus 解析前）
    register_plugins()
    # 2) 替换运动学求解器（构造处理器前）
    patch_kinematics()

    # 3) 解析训练配置
    cfg = build_train_config(config_path)
    print("[run_hil_serl_train] role={!r}".format(args.role))

    # 4) actor 真机安全门
    _actor_safety_gate(cfg, role=args.role, yes=args.yes, check=args.check)

    if args.check:
        # validate() 会做配置自检（policy/reward_model 二选一、dataloader start method 等），
        # 但**不**构造 env、不连硬件。
        cfg.validate()
        env_cfg = cfg.env
        print("[run_hil_serl_train] env.type        =", getattr(env_cfg, "type", None))
        print("[run_hil_serl_train] env.fps         =", getattr(env_cfg, "fps", None))
        print("[run_hil_serl_train] robot.backend   =",
              getattr(getattr(env_cfg, "robot", None), "backend", None))
        print("[run_hil_serl_train] policy.type     =",
              getattr(cfg.policy, "type", None))
        print("[run_hil_serl_train] algorithm.type  =",
              getattr(cfg.algorithm, "type", None))
        print("[run_hil_serl_train] policy.device    =",
              getattr(cfg.policy, "device", None))
        print("[run_hil_serl_train] mixer           =", getattr(cfg, "mixer", None))
        print("[run_hil_serl_train] --check OK（配置已解析并通过 validate；未连硬件、未进训练）")
        return

    # 5) 正式进入对应角色
    if args.role == "learner":
        from lerobot.rl.learner import train_cli
        train_cli(cfg)
    else:
        from lerobot.rl.actor import actor_cli
        actor_cli(cfg)


if __name__ == "__main__":
    main()
