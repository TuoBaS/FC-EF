"""配置驱动的 FC-Siamese 变化检测训练入口。

示例：

    python train.py --config configs/fc_siam_diff.yaml

这个脚本只负责组织训练流程：读取配置、构建数据集、创建模型、训练若干 epoch、
整景验证并保存 checkpoint。数据读取、模型构建、指标和 checkpoint 细节分别放在
对应模块中，入口文件保持像 SegFormer 项目一样清晰。
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import torch
import torch.nn as nn
from tqdm import tqdm

from data_process.builder import build_train_dataloader, build_val_dataset
from evaluate import evaluate
from utils.config import load_config
from utils.model_utils import build_model_from_config, load_checkpoint
from utils.reproducibility import seed_everything

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 FC-Siamese 变化检测基线。")
    parser.add_argument(
        "--config",
        default="configs/fc_siam_diff.yaml",
        help="YAML 配置文件路径。",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="覆盖配置中的运行设备，例如 cpu、cuda 或 cuda:0。",
    )
    parser.add_argument(
        "--load",
        default=None,
        help="可选 checkpoint 路径，用于断点恢复或加载已有权重。",
    )
    return parser.parse_args()


def resolve_device(conf: dict, override: str | None) -> torch.device:
    """根据命令行参数和 CUDA 可用性选择运行设备。"""

    return torch.device(override or ("cuda" if torch.cuda.is_available() else "cpu"))


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    """训练一个 epoch，并返回按像素平均后的 loss。"""

    model.train()
    running_loss = 0.0
    running_pixels = 0

    for batch in tqdm(loader, desc="训练"):
        # OSCDDataset 已经保证 image1、image2 和 mask 使用同一 patch 坐标。
        image1 = batch["image1"].float().to(device)
        image2 = batch["image2"].float().to(device)
        mask = batch["mask"].long().to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(image1, image2)
        loss = criterion(output, mask)
        loss.backward()
        optimizer.step()

        pixels = int(mask.numel())
        running_loss += float(loss.item()) * pixels
        running_pixels += pixels

    return running_loss / max(running_pixels, 1)


def save_training_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_dice: float,
    conf: dict,
    metrics: dict,
    save_path: str | Path,
) -> Path:
    """保存完整训练断点，命名和内容风格对齐 SegFormer 项目。"""

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_dice": best_dice,
        "metrics": metrics,
        "config": conf,
    }
    torch.save(checkpoint, path)
    return path


def main() -> None:
    args = parse_args()

    conf = load_config(args.config)
    device = resolve_device(conf, args.device)
    conf["device"] = str(device)

    seed_everything(int(conf.get("seed", 42)))

    work_dir = Path(conf.get("work_dir", "checkpoints/fc_siamese"))
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "config.json").write_text(
        json.dumps(conf, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    train_dataset, train_loader = build_train_dataloader(conf)
    val_dataset = build_val_dataset(conf)

    model = build_model_from_config(conf).to(device)
    criterion = nn.NLLLoss(weight=train_dataset.class_weights.to(device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(conf["train"]["lr"]),
        weight_decay=float(conf["train"].get("weight_decay", 0.0)),
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=float(conf["train"].get("lr_gamma", 1.0)),
    )

    best_dice = -1.0
    start_epoch = 1
    if args.load:
        load_info = load_checkpoint(model, args.load, device=device, strict=False)
        checkpoint = load_info["checkpoint"]
        if isinstance(checkpoint, dict) and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            best_dice = float(checkpoint.get("best_dice", -1.0))
            start_epoch = int(checkpoint.get("epoch", 0)) + 1

    epochs = int(conf["train"]["epochs"])
    tile_size = int(conf["evaluation"]["tile_size"])

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        val_metrics = evaluate(model, val_dataset, criterion, device, tile_size)
        val_metrics["train_loss"] = train_loss

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_dice={val_metrics['dice']:.4f} "
            f"val_precision={val_metrics['precision']:.4f} "
            f"val_recall={val_metrics['recall']:.4f}"
        )

        save_training_checkpoint(
            model, optimizer, scheduler, epoch, best_dice, conf, val_metrics, work_dir / "last.pth"
        )
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            save_training_checkpoint(
                model, optimizer, scheduler, epoch, best_dice, conf, val_metrics, work_dir / "best.pth"
            )


if __name__ == "__main__":
    main()
