# -*- coding: utf-8 -*-
"""
DeepArm × LeRobot HIL-SERL 奖励分类器训练启动器（P3b）

为什么需要这个启动器
--------------------
HIL-SERL 采示范走 `rl/gym_manipulator.py` 的 record 分支，它把 reward 写成
**shape (1,)** 的特征（`gym_manipulator.py:654` 声明 `(1,)`，`:726`
`np.array([reward], dtype=float32)`）。经 `default_collate` 得到 `next.reward`
的批形状为 **(B, 1)**。

而 `rewards/classifier/modeling_classifier.py` 的 `Classifier.forward`（L258）
对二分类计算 `binary_cross_entropy_with_logits(outputs.logits, labels)`：其中
`outputs.logits` 在 `predict`（L230）里已被 `squeeze(-1)` 压成 **(B,)**，于是与
`labels` 的 (B,1) **形状不一致** → 训练第一步即抛
`ValueError: Target size (torch.Size([B, 1])) must be the same as input size (torch.Size([B]))`。
（本机 lerobot 0.6.1 已离线实测复现。）

本启动器在进主逻辑前对 `Classifier.extract_images_and_labels` 打一个最小补丁：
把 labels 统一 `reshape(-1)` 成 (B,)，与 logits 对齐；对多分类（cross_entropy
亦要求 (B,) 标签）同样成立，故是通用且无副作用的一行修正。

用法
----
    # 离线自检：只解析 + validate 配置，不构造模型、不训练
    conda run -n lerobot312 python tools/run_hil_serl_reward.py \
        configs/hil_serl_deeparm_reward.json --check

    # 正式训练（需已有 HIL-SERL 采出的数据集）
    conda run -n lerobot312 python tools/run_hil_serl_reward.py \
        configs/hil_serl_deeparm_reward.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 本机直连 huggingface.co 超时（WinError 10060），而视觉骨干 `lerobot/resnet10`
# 经 `AutoModel.from_pretrained` 必须联网（首次下载）。默认走 HF 镜像；已自行
# 设置 HF_ENDPOINT 则尊重用户设置（setdefault 不覆盖）。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _patch_reward_label_shape() -> None:
    """把分类器训练用的 reward 标签从 (B,1) 压成 (B,)，与 squeeze 后的 logits 对齐。"""
    from lerobot.rewards.classifier.modeling_classifier import Classifier

    if getattr(Classifier.extract_images_and_labels, "_deeparm_patched", False):
        return

    _orig = Classifier.extract_images_and_labels

    def _patched(self, batch):
        images, labels = _orig(self, batch)
        return images, labels.reshape(-1)

    _patched._deeparm_patched = True
    Classifier.extract_images_and_labels = _patched


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="DeepArm 奖励分类器训练启动器（修正 reward 标签形状后进 lerobot_train）")
    ap.add_argument("config_path", nargs="?", default=None,
                    help="TrainPipelineConfig JSON/YAML 路径")
    ap.add_argument("--config_path", dest="config_path_opt", default=None,
                    help="同上（也可用位置参数）")
    ap.add_argument("--check", action="store_true",
                    help="只解析配置并 validate、打印关键字段，不构造模型、不训练")
    args = ap.parse_args(argv)

    config_path = args.config_path_opt or args.config_path
    if not config_path:
        ap.error("必须提供 config_path（位置参数或 --config_path）")
    if not Path(config_path).is_file():
        raise SystemExit("config_path 不存在：{}".format(config_path))

    _patch_reward_label_shape()

    if args.check:
        import draccus

        from lerobot.configs.train import TrainPipelineConfig

        cfg = draccus.parse(TrainPipelineConfig, config_path, args=[])
        cfg.validate()
        rc = cfg.reward_model
        print("[run_hil_serl_reward] is_reward_model_training =", cfg.is_reward_model_training)
        print("[run_hil_serl_reward] reward_model.type   =", getattr(rc, "type", None))
        print("[run_hil_serl_reward] reward_model.device  =", getattr(rc, "device", None))
        print("[run_hil_serl_reward] num_cameras          =", getattr(rc, "num_cameras", None))
        print("[run_hil_serl_reward] input_features       =", list(getattr(rc, "input_features", {}).keys()))
        print("[run_hil_serl_reward] dataset.repo_id      =", cfg.dataset.repo_id)
        print("[run_hil_serl_reward] output_dir           =", cfg.output_dir)
        print("[run_hil_serl_reward] --check OK（配置已解析并通过 validate；未构造模型、未训练）")
        return

    # 交给上游 main()：其 @parser.wrap() 会读 sys.argv，故先重置为它的期望形式。
    sys.argv = ["lerobot_train", "--config_path", str(config_path)]
    from lerobot.scripts.lerobot_train import main as train_main

    train_main()


if __name__ == "__main__":
    main()
