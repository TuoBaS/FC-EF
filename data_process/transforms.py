"""变化检测的双时相同步空间增强。

随机变换必须同时作用于两个时相影像和标签。若分别采样随机参数，就会人为制造
空间错位，模型看到的是配准误差而不是真实地物变化。
"""

from __future__ import annotations

import random
from typing import Callable

import torch


Sample = dict[str, torch.Tensor]


class Compose:
    """按顺序执行一组样本变换。"""

    def __init__(self, transforms: list[Callable[[Sample], Sample]]):
        self.transforms = transforms

    def __call__(self, sample: Sample) -> Sample:
        for transform in self.transforms:
            sample = transform(sample)
        return sample


class RandomHorizontalFlip:
    """以给定概率同步水平翻转两个时相和标签。"""

    def __init__(self, probability: float = 0.5):
        self.probability = probability

    def __call__(self, sample: Sample) -> Sample:
        if random.random() >= self.probability:
            return sample
        return {
            "image1": torch.flip(sample["image1"], dims=(2,)),
            "image2": torch.flip(sample["image2"], dims=(2,)),
            "mask": torch.flip(sample["mask"], dims=(1,)),
        }


class RandomRotate90:
    """同步旋转 0、90、180 或 270 度。"""

    def __call__(self, sample: Sample) -> Sample:
        k = random.randint(0, 3)
        if k == 0:
            return sample
        return {
            "image1": torch.rot90(sample["image1"], k, dims=(1, 2)),
            "image2": torch.rot90(sample["image2"], k, dims=(1, 2)),
            "mask": torch.rot90(sample["mask"], k, dims=(0, 1)),
        }


def build_transforms(enabled: bool = True) -> Compose | None:
    """创建默认训练增强；验证与推理不使用随机增强。"""

    if not enabled:
        return None
    return Compose([RandomHorizontalFlip(), RandomRotate90()])
