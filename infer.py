"""独立推理入口，用训练好的 checkpoint 保存二值变化图。

示例：

    python infer.py --config configs/fc_siam_diff.yaml --checkpoint checkpoints/fc_siam_diff/best.pth

输出 PNG 中，0 表示未变化，255 表示变化，便于直接用图片查看器或 GIS 软件检查。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_process.dataset import OSCDDataset
from evaluate import predict_scene
from train import resolve_device
from utils.config import load_config
from utils.model_utils import build_model_from_config, load_checkpoint


def parse_args() -> argparse.Namespace:
    """解析推理参数。"""

    parser = argparse.ArgumentParser(description="使用 FC-Siamese checkpoint 推理变化图。")
    parser.add_argument("--config", default="configs/fc_siam_diff.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", default=None, help="数据划分名，默认使用配置中的 val_split。")
    parser.add_argument("--output-dir", default=None, help="预测 PNG 输出目录。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    conf = load_config(args.config)
    device = resolve_device(conf, args.device)
    conf["device"] = str(device)

    data_cfg = conf["data"]
    split = args.split or data_cfg.get("val_split", "test")
    output_dir = Path(args.output_dir or Path(conf.get("work_dir", "checkpoints")) / "predictions")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = OSCDDataset(
        root=data_cfg["root"],
        split=split,
        band_set=conf["model"]["band_set"],
        patch_size=data_cfg["patch_size"],
        stride=data_cfg.get("stride") or data_cfg["patch_size"],
        transform=None,
        normalize=data_cfg.get("normalize", True),
        fp_modifier=conf["train"].get("fp_modifier", 10.0),
    )

    model = build_model_from_config(conf).to(device)
    load_checkpoint(model, args.checkpoint, device=device)

    tile_size = int(conf["evaluation"]["tile_size"])
    for scene_name, image1, image2, _ in tqdm(dataset.iter_scenes(), desc="推理"):
        prediction = predict_scene(model, image1, image2, device, tile_size)
        # 模型输出类别 0/1，这里乘以 255 保存为普通黑白图。
        Image.fromarray((prediction.numpy() * 255).astype("uint8")).save(output_dir / f"{scene_name}.png")


if __name__ == "__main__":
    main()
