"""OSCD 双时相 Sentinel-2 数据集。

每个样本包含同一地点的前时相影像 ``image1``、后时相影像 ``image2`` 和二值
变化标签 ``mask``。变化检测要求三者严格像素对齐，因此读取、裁剪和增强都必须
使用相同的空间坐标。
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import zoom
from torch.utils.data import Dataset


# 每个元素由“波段名”和“相对 10 米网格的放大倍数”组成。
BandSpec = tuple[str, int]

BAND_SETS: dict[str, list[BandSpec]] = {
    # B04、B03、B02 分别对应红、绿、蓝，原始空间分辨率均为 10 米。
    "rgb": [("B04", 1), ("B03", 1), ("B02", 1)],
    # B08 是 10 米近红外波段。
    "rgbnir": [("B04", 1), ("B03", 1), ("B02", 1), ("B08", 1)],
    "leq20": [
        ("B04", 1), ("B03", 1), ("B02", 1), ("B08", 1),
        ("B05", 2), ("B06", 2), ("B07", 2), ("B8A", 2),
        ("B11", 2), ("B12", 2),
    ],
    "all": [
        ("B04", 1), ("B03", 1), ("B02", 1), ("B08", 1),
        ("B05", 2), ("B06", 2), ("B07", 2), ("B8A", 2),
        ("B11", 2), ("B12", 2),
        ("B01", 6), ("B09", 6), ("B10", 6),
    ],
}


@dataclass(frozen=True)
class PatchCoord:
    """一个训练 Patch 在原始场景中的坐标。"""

    scene_name: str
    row_start: int
    row_end: int
    col_start: int
    col_end: int


def parse_split_file(path: str | Path) -> list[str]:
    """读取 ``train.txt`` 或 ``test.txt`` 中的场景名。

    原始 OSCD 文件使用逗号分隔；这里也支持每行一个名称，方便手工制作小实验划分。
    """

    text = Path(path).read_text(encoding="utf-8").strip()
    names = [part.strip() for line in text.splitlines() for part in line.split(",")]
    return [name for name in names if name]


def adjust_shape(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """把影像或标签裁剪/补边到指定空间尺寸。

    波段重采样后可能因取整产生一个像素的尺寸误差。多余部分直接裁掉，不足部分
    复制边缘像素，避免在影像边缘人为加入黑色条带。函数同时支持 ``HW`` 标签和
    ``HWC`` 影像。
    """

    array = array[: shape[0], : shape[1], ...]
    pad_rows = max(0, shape[0] - array.shape[0])
    pad_cols = max(0, shape[1] - array.shape[1])
    pad_width = [(0, pad_rows), (0, pad_cols)]
    pad_width.extend((0, 0) for _ in range(array.ndim - 2))
    return np.pad(array, pad_width, mode="edge")


def _find_band_file(folder: Path, band_name: str) -> Path:
    """在一个时相目录中查找指定 Sentinel-2 波段。"""

    candidates = sorted(folder.glob(f"*{band_name}.tif"))
    candidates += sorted(folder.glob(f"*{band_name}.TIF"))
    if not candidates:
        raise FileNotFoundError(f"在 {folder} 中找不到波段 {band_name}")
    return candidates[0]


def _read_band(folder: Path, band_name: str) -> np.ndarray:
    """读取单波段影像并转换为 float32。"""

    band = np.asarray(Image.open(_find_band_file(folder, band_name)))
    if band.ndim != 2:
        raise ValueError(f"波段 {band_name} 应为二维数组，实际形状为 {band.shape}")
    return band.astype(np.float32)


def read_sentinel_image(
    folder: str | Path,
    band_set: str = "all",
    normalize: bool = True,
) -> np.ndarray:
    """读取一个时相的 Sentinel-2 多波段影像，返回 HWC 数组。

    Sentinel-2 波段具有 10 米、20 米和 60 米三种分辨率。网络要求所有通道描述同一
    像素网格，所以这里以 10 米 B04 波段为基准：20 米波段放大 2 倍，60 米波段放大
    6 倍。光谱值是连续量，使用一阶插值（双线性）合理；离散类别标签绝不能使用该
    插值，否则会生成不存在的类别值。
    """

    folder = Path(folder)
    key = band_set.lower()
    if key not in BAND_SETS:
        choices = ", ".join(sorted(BAND_SETS))
        raise ValueError(f"不支持的波段组合 {band_set}，可选值：{choices}")

    target_shape = _read_band(folder, "B04").shape
    bands = []
    for band_name, scale_factor in BAND_SETS[key]:
        band = _read_band(folder, band_name)
        if scale_factor != 1:
            band = zoom(band, scale_factor, order=1)
        bands.append(adjust_shape(band, target_shape))

    # 各波段空间尺寸一致后沿最后一维堆叠，得到 [H, W, C]。
    image = np.stack(bands, axis=2).astype(np.float32)
    if normalize:
        # 保留原作者的整幅时相标准化方式，使不同场景的数值尺度更接近。
        std = float(image.std())
        if std > 0:
            image = (image - float(image.mean())) / std
    return image


def read_scene(
    scene_folder: str | Path,
    band_set: str = "all",
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取一个场景的两个时相影像和二值变化标签。"""

    scene_folder = Path(scene_folder)
    image1 = read_sentinel_image(scene_folder / "imgs_1", band_set, normalize)
    image2 = read_sentinel_image(scene_folder / "imgs_2", band_set, normalize)

    # 原始变化图中非黑像素都视为变化，最终标签只包含 0 和 1。
    mask = np.asarray(Image.open(scene_folder / "cm" / "cm.png").convert("L")) > 0

    # 以第一个时相为坐标基准，保证两个时相和标签能够用同一坐标裁剪。
    target_shape = image1.shape[:2]
    image2 = adjust_shape(image2, target_shape)
    mask = adjust_shape(mask.astype(np.uint8), target_shape).astype(np.int64)
    return image1, image2, mask


def to_channel_first(image: np.ndarray) -> torch.Tensor:
    """将图像从 NumPy 的 HWC 排列转换为 PyTorch 的 CHW 排列。"""

    return torch.from_numpy(image.transpose(2, 0, 1))


def build_patch_coords(
    scene_name: str,
    shape: tuple[int, int],
    patch_size: int,
    stride: int,
) -> list[PatchCoord]:
    """生成覆盖完整场景的 Patch 坐标，并让末块贴住右/下边界。"""

    rows, cols = shape
    # 起点 0 本身就是第一块，因此块数是“剩余距离需要的步数 + 1”。
    row_count = max(1, ceil(max(0, rows - patch_size) / stride) + 1)
    col_count = max(1, ceil(max(0, cols - patch_size) / stride) + 1)

    coords = []
    for row_index in range(row_count):
        for col_index in range(col_count):
            row_start = min(row_index * stride, max(0, rows - patch_size))
            col_start = min(col_index * stride, max(0, cols - patch_size))
            coords.append(
                PatchCoord(
                    scene_name,
                    row_start,
                    row_start + patch_size,
                    col_start,
                    col_start + patch_size,
                )
            )
    return coords


class OSCDDataset(Dataset):
    """按 Patch 返回 OSCD 双时相样本。"""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        band_set: str = "all",
        patch_size: int = 96,
        stride: int | None = None,
        transform=None,
        normalize: bool = True,
        fp_modifier: float = 10.0,
    ):
        self.root = Path(root)
        self.split = split
        self.band_set = band_set
        self.patch_size = patch_size
        self.stride = stride or patch_size
        self.transform = transform
        self.normalize = normalize

        self.scene_names = parse_split_file(self.root / f"{split}.txt")
        self.images1: dict[str, torch.Tensor] = {}
        self.images2: dict[str, torch.Tensor] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.patch_coords: list[PatchCoord] = []

        total_pixels = 0
        changed_pixels = 0
        for scene_name in self.scene_names:
            image1, image2, mask = read_scene(
                self.root / scene_name,
                band_set=self.band_set,
                normalize=self.normalize,
            )
            self.images1[scene_name] = to_channel_first(image1)
            self.images2[scene_name] = to_channel_first(image2)
            self.masks[scene_name] = mask
            self.patch_coords.extend(
                build_patch_coords(scene_name, mask.shape, patch_size, self.stride)
            )
            total_pixels += int(mask.size)
            changed_pixels += int(mask.sum())

        # NLLLoss 的权重顺序为 [未变化, 变化]，公式与作者 notebook 保持一致。
        unchanged_pixels = total_pixels - changed_pixels
        self.class_weights = torch.tensor(
            [
                fp_modifier * 2 * changed_pixels / max(total_pixels, 1),
                2 * unchanged_pixels / max(total_pixels, 1),
            ],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.patch_coords)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        coord = self.patch_coords[index]
        rows = slice(coord.row_start, coord.row_end)
        cols = slice(coord.col_start, coord.col_end)

        # 三者共享 rows/cols，这正是变化检测保持监督对齐的关键。
        sample = {
            "image1": self.images1[coord.scene_name][:, rows, cols],
            "image2": self.images2[coord.scene_name][:, rows, cols],
            "mask": torch.from_numpy(self.masks[coord.scene_name][rows, cols].copy()),
        }
        return self.transform(sample) if self.transform is not None else sample

    def get_scene(self, scene_name: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """返回一个完整场景，用于整景评估或推理。"""

        return self.images1[scene_name], self.images2[scene_name], self.masks[scene_name]

    def iter_scenes(self) -> Iterable[tuple[str, torch.Tensor, torch.Tensor, np.ndarray]]:
        """按划分文件顺序遍历完整场景。"""

        for scene_name in self.scene_names:
            yield scene_name, *self.get_scene(scene_name)
