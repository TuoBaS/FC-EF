"""独立整景评估入口。

示例：

    python eval.py --config configs/fc_siam_diff.yaml --checkpoint checkpoints/fc_siam_diff/best.pth

评估逻辑复用 `evaluate.py`，这里只负责把配置、数据集、模型和 checkpoint 接起来，
并以 JSON 形式输出指标，方便后续保存或比较实验。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_process.builder import build_val_dataset
from evaluate import evaluate
from train import resolve_device
from utils.config import load_config
from utils.model_utils import build_model_from_config, load_checkpoint


def parse_args() -> argparse.Namespace:
    """解析独立评估参数。"""

    parser = argparse.ArgumentParser(description="评估 FC-Siamese 变化检测 checkpoint。")
    parser.add_argument("--config", default="configs/fc_siam_diff.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None, help="可选 JSON 指标保存路径。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    conf = load_config(args.config)
    device = resolve_device(conf, args.device)
    conf["device"] = str(device)

    dataset = build_val_dataset(conf)
    model = build_model_from_config(conf).to(device)
    load_checkpoint(model, args.checkpoint, device=device)

    criterion = nn.NLLLoss(weight=dataset.class_weights.to(device))
    metrics = evaluate(model, dataset, criterion, device, int(conf["evaluation"]["tile_size"]))
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(text)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
