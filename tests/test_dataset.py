import numpy as np
import torch

from data_process.dataset import adjust_shape, build_patch_coords
from data_process.transforms import RandomHorizontalFlip


def test_adjust_shape_supports_image_and_mask():
    """尺寸对齐应同时支持 HWC 影像和 HW 标签。"""

    image = np.ones((2, 3, 4), dtype=np.float32)
    mask = np.ones((2, 3), dtype=np.uint8)

    assert adjust_shape(image, (4, 5)).shape == (4, 5, 4)
    assert adjust_shape(mask, (4, 5)).shape == (4, 5)


def test_patch_coords_cover_bottom_right_corner():
    """最后一个 Patch 必须覆盖场景右下边界。"""

    coords = build_patch_coords("scene", (101, 103), patch_size=32, stride=20)

    assert max(coord.row_end for coord in coords) == 101
    assert max(coord.col_end for coord in coords) == 103


def test_horizontal_flip_keeps_pair_and_mask_aligned():
    """两个时相和标签必须使用同一个翻转方向。"""

    sample = {
        "image1": torch.tensor([[[1, 2], [3, 4]]]),
        "image2": torch.tensor([[[5, 6], [7, 8]]]),
        "mask": torch.tensor([[0, 1], [1, 0]]),
    }

    result = RandomHorizontalFlip(probability=1.0)(sample)

    assert torch.equal(result["image1"], torch.tensor([[[2, 1], [4, 3]]]))
    assert torch.equal(result["image2"], torch.tensor([[[6, 5], [8, 7]]]))
    assert torch.equal(result["mask"], torch.tensor([[1, 0], [0, 1]]))
