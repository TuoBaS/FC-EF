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
        # transforms 中每个元素都是一个可调用对象，输入/输出都是同一个 sample 字典格式。
        self.transforms = transforms

    def __call__(self, sample: Sample) -> Sample:
        # 依次把 sample 传给每个增强，后一个增强接收前一个增强的结果。
        for transform in self.transforms:
            sample = transform(sample)
        return sample


class RandomHorizontalFlip:
    """以给定概率同步水平翻转两个时相和标签。"""

    def __init__(self, probability: float = 0.5):
        self.probability = probability

    def __call__(self, sample: Sample) -> Sample:
        # random.random() 返回 [0, 1) 随机数；大于等于概率时，不做翻转。
        if random.random() >= self.probability:
            return sample
        # image 是 CHW，所以宽度维是 dim=2；mask 是 HW，所以宽度维是 dim=1。
        return {
            "image1": torch.flip(sample["image1"], dims=(2,)),
            "image2": torch.flip(sample["image2"], dims=(2,)),
            "mask": torch.flip(sample["mask"], dims=(1,)),
        }


class RandomRotate90:
    """同步旋转 0、90、180 或 270 度。"""

    def __call__(self, sample: Sample) -> Sample:
        # k 表示旋转几个 90 度；k=0 时保持原样。
        k = random.randint(0, 3)
        if k == 0:
            return sample
        # image 在 H/W 两个空间维上旋转；mask 同样在 H/W 上旋转，保持像素对齐。
        return {
            "image1": torch.rot90(sample["image1"], k, dims=(1, 2)),
            "image2": torch.rot90(sample["image2"], k, dims=(1, 2)),
            "mask": torch.rot90(sample["mask"], k, dims=(0, 1)),
        }


def build_transforms(enabled: bool = True) -> Compose | None:
    """创建默认训练增强；验证与推理不使用随机增强。"""

    if not enabled:
        return None
    # 这里只做不会改变标签语义的空间增强：水平翻转和 90 度旋转。
    return Compose([RandomHorizontalFlip(), RandomRotate90()])
