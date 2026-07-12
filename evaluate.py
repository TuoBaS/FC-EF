"""完整遥感场景的分块预测与评估。

这个模块同时服务训练、独立评估和推理入口。项目默认运行在已安装 PyTorch 的本地
或服务器环境中，因此这里直接使用 PyTorch，不再保留无框架环境下的兼容分支。
"""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import ConfusionCounts, confusion_counts, metrics_from_counts


def tile_slices(height: int, width: int, tile_size: int):
    """依次生成覆盖整幅影像的行列切片。

    最右侧和最下侧的块可能小于 `tile_size`，但仍然覆盖到图像边界，避免评估时漏掉
    边缘像素。
    """

    for row_start in range(0, height, tile_size):
        for col_start in range(0, width, tile_size):
            yield (
                slice(row_start, min(row_start + tile_size, height)),
                slice(col_start, min(col_start + tile_size, width)),
            )


@torch.no_grad()
def predict_scene(model, image1: torch.Tensor, image2: torch.Tensor, device, tile_size: int):
    """把完整场景切成空间块推理，再按原坐标拼回预测图。

    遥感影像通常很大，整图推理容易超出显存。全卷积网络允许输入不同空间尺寸，
    因此分块只用于控制显存，不改变每个输出像素表示的类别。
    """

    _, height, width = image1.shape
    prediction = torch.zeros((height, width), dtype=torch.long)
    model.eval()
    for rows, cols in tile_slices(height, width, tile_size):
        # 两个时相使用完全相同的空间切片，保证预测仍然比较同一地理位置。
        tile1 = image1[:, rows, cols].unsqueeze(0).float().to(device)
        tile2 = image2[:, rows, cols].unsqueeze(0).float().to(device)
        output = model(tile1, tile2)
        prediction[rows, cols] = output.argmax(dim=1).squeeze(0).cpu()
    return prediction


@torch.no_grad()
def evaluate(model, dataset, criterion, device, tile_size: int) -> dict[str, float]:
    """逐场景评估并累计像素级指标。

    损失按像素数加权平均，指标先累计 TP/TN/FP/FN 再统一计算，这样不同大小的场景
    不会因为逐场景平均而被赋予相同权重。
    """

    model.eval()
    total_loss = 0.0
    total_pixels = 0
    total_tp = total_tn = total_fp = total_fn = 0

    for _, image1, image2, mask_np in tqdm(
        dataset.iter_scenes(), desc=f"评估 {dataset.split}"
    ):
        target = torch.from_numpy(mask_np).long()
        prediction = torch.zeros_like(target)

        for rows, cols in tile_slices(*mask_np.shape, tile_size):
            tile1 = image1[:, rows, cols].unsqueeze(0).float().to(device)
            tile2 = image2[:, rows, cols].unsqueeze(0).float().to(device)
            tile_target = target[rows, cols].unsqueeze(0).to(device)

            output = model(tile1, tile2)
            pixels = int(tile_target.numel())
            total_loss += float(criterion(output, tile_target).item()) * pixels
            total_pixels += pixels
            prediction[rows, cols] = output.argmax(dim=1).squeeze(0).cpu()

        counts = confusion_counts(prediction.numpy(), mask_np)
        total_tp += counts.tp
        total_tn += counts.tn
        total_fp += counts.fp
        total_fn += counts.fn

    metrics = metrics_from_counts(
        ConfusionCounts(total_tp, total_tn, total_fp, total_fn)
    )
    metrics["loss"] = total_loss / max(total_pixels, 1)
    return metrics
