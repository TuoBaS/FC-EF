"""OSCD 双时相 Sentinel-2 数据集读取。

本文件是变化检测实验里最重要的“数据入口”。你把 OSCD 路径传进来后，代码会做
下面几件事：

1. 找到 OSCD 的影像目录、训练标签目录、测试标签目录和 train/test 划分文件。
2. 对每个城市读取两个时间点的 Sentinel-2 多光谱影像。
3. 把不同空间分辨率的波段对齐到同一张像素网格。
4. 读取变化标签，把它变成 0/1 二值 mask。
5. 把完整大图切成很多 patch，供模型小批量训练。

OSCD 官方解压后通常是三段目录：

```
OSCD/
  Onera Satellite Change Detection dataset - Images/
  Onera Satellite Change Detection dataset - Train Labels/
  Onera Satellite Change Detection dataset - Test Labels/
```

代码也兼容整理后的简化目录：

```
OSCD/
  train.txt
  test.txt
  city_name/
    imgs_1/
    imgs_2/
    cm/cm.png
```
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


# OSCD 官方压缩包解压后的三个目录名。写成常量，后面路径解析时集中使用。
OFFICIAL_IMAGES_DIR = "Onera Satellite Change Detection dataset - Images"
OFFICIAL_TRAIN_LABELS_DIR = "Onera Satellite Change Detection dataset - Train Labels"
OFFICIAL_TEST_LABELS_DIR = "Onera Satellite Change Detection dataset - Test Labels"


# 每个元素由“波段名”和“相对 10 米网格的理论放大倍数”组成。
# 如果读取的是 imgs_1_rect/imgs_2_rect，官方已经提前重采样，实际不会再放大。
BandSpec = tuple[str, int]


# Sentinel-2 常用波段组合。
# rgb: 只使用可见光三通道，最适合先快速检查流程。
# rgbnir: 增加近红外 B08，遥感里近红外对植被和水体很敏感。
# leq20: 使用 10 米和 20 米波段。
# all: 使用 OSCD 提供的 13 个波段。
BAND_SETS: dict[str, list[BandSpec]] = {
    "rgb": [("B04", 1), ("B03", 1), ("B02", 1)],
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
    """一个训练 patch 在原始场景中的坐标。"""

    scene_name: str
    row_start: int
    row_end: int
    col_start: int
    col_end: int


@dataclass(frozen=True)
class OSCDLayout:
    """解析后的 OSCD 路径布局。"""

    root: Path
    images_root: Path
    train_labels_root: Path
    test_labels_root: Path

    def split_file(self, split: str) -> Path:
        """返回 train.txt/test.txt 的实际路径。"""

        candidates = [
            self.root / f"{split}.txt",
            self.images_root / f"{split}.txt",
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            f"找不到 {split}.txt，已检查: {', '.join(str(p) for p in candidates)}"
        )

    def image_scene_folder(self, scene_name: str) -> Path:
        """返回某个城市影像所在目录。"""

        return self.images_root / scene_name

    def label_scene_folder(self, split: str, scene_name: str) -> Path:
        """返回某个城市标签所在目录。"""

        label_root = self.train_labels_root if split == "train" else self.test_labels_root
        label_scene = label_root / scene_name
        if label_scene.exists():
            return label_scene

        # 简化目录中，标签可能直接跟影像放在同一个 scene 目录下。
        fallback = self.images_root / scene_name
        if fallback.exists():
            return fallback

        raise FileNotFoundError(f"找不到场景 {scene_name} 的标签目录")


def resolve_oscd_layout(root: str | Path) -> OSCDLayout:
    """自动识别 OSCD 官方解压结构或简化结构。"""

    root = Path(root)
    official_images = root / OFFICIAL_IMAGES_DIR
    if official_images.exists():
        return OSCDLayout(
            root=root,
            images_root=official_images,
            train_labels_root=root / OFFICIAL_TRAIN_LABELS_DIR,
            test_labels_root=root / OFFICIAL_TEST_LABELS_DIR,
        )

    # 如果没有官方长目录名，就认为 root 自己就是简化后的数据根目录。
    return OSCDLayout(
        root=root,
        images_root=root,
        train_labels_root=root,
        test_labels_root=root,
    )


def parse_split_file(path: str | Path) -> list[str]:
    """读取 ``train.txt`` 或 ``test.txt`` 中的场景名。"""

    # OSCD 官方文件用逗号分隔城市名；这里也支持一行一个名字，便于你手写小划分。
    text = Path(path).read_text(encoding="utf-8").strip()
    names = [part.strip() for line in text.splitlines() for part in line.split(",")]
    return [name for name in names if name]


def adjust_shape(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """把影像或标签裁剪/补边到指定空间尺寸。"""

    # 先裁剪多出来的行列，`...` 表示保留后面的通道维。
    array = array[: shape[0], : shape[1], ...]

    # 如果重采样后少了行列，就计算需要补多少。
    pad_rows = max(0, shape[0] - array.shape[0])
    pad_cols = max(0, shape[1] - array.shape[1])

    # NumPy 的 pad_width 对每个维度都要给一个 (前补, 后补)。
    pad_width = [(0, pad_rows), (0, pad_cols)]

    # 如果是 HWC 影像，通道维不补；如果是 HW 标签，这里不会追加额外维度。
    pad_width.extend((0, 0) for _ in range(array.ndim - 2))

    # mode="edge" 表示用边缘像素复制补齐，避免人为补 0 造成黑边。
    return np.pad(array, pad_width, mode="edge")


def _find_band_file(folder: Path, band_name: str) -> Path:
    """在一个时相目录中查找指定 Sentinel-2 波段。"""

    # 原始目录中文件名很长，形如 xxx_B04.tif；rect 目录中文件名通常就是 B04.tif。
    candidates = sorted(folder.glob(f"*{band_name}.tif"))
    candidates += sorted(folder.glob(f"*{band_name}.TIF"))
    if not candidates:
        raise FileNotFoundError(f"在 {folder} 中找不到波段 {band_name}")
    return candidates[0]


def _read_band(folder: Path, band_name: str) -> np.ndarray:
    """读取单波段影像，并转成 float32 的二维数组。"""

    # PIL 读取 tif/png 后转成 NumPy；单个 Sentinel-2 波段应是 [H, W]。
    band = np.asarray(Image.open(_find_band_file(folder, band_name)))
    if band.ndim != 2:
        raise ValueError(f"波段 {band_name} 应为二维数组，实际形状为 {band.shape}")
    return band.astype(np.float32)


def _select_time_folder(scene_folder: Path, time_index: int, use_rectified: bool) -> Path:
    """选择某个时相的影像目录。"""

    # 官方 rect 目录已经统一到 10 米网格，第一次实验优先用它，少踩重采样坑。
    rect_folder = scene_folder / f"imgs_{time_index}_rect"
    raw_folder = scene_folder / f"imgs_{time_index}"
    if use_rectified and rect_folder.exists():
        return rect_folder
    return raw_folder


def read_sentinel_image(
    folder: str | Path,
    band_set: str = "all",
    normalize: bool = True,
) -> np.ndarray:
    """读取一个时相的 Sentinel-2 多波段影像，返回 HWC 数组。"""

    folder = Path(folder)
    key = band_set.lower()
    if key not in BAND_SETS:
        choices = ", ".join(sorted(BAND_SETS))
        raise ValueError(f"不支持的波段组合 {band_set}，可选值：{choices}")

    # B04 是 10 米红光波段，常用作空间尺寸基准。
    target_shape = _read_band(folder, "B04").shape
    bands = []
    for band_name, theoretical_scale in BAND_SETS[key]:
        band = _read_band(folder, band_name)

        # 如果读取的是原始 imgs_1/imgs_2，20 米和 60 米波段尺寸会小于 B04。
        # 如果读取的是 imgs_1_rect/imgs_2_rect，所有波段通常已经与 B04 一样大。
        if band.shape != target_shape:
            zoom_factor = (
                target_shape[0] / band.shape[0],
                target_shape[1] / band.shape[1],
            )
            # order=1 是双线性插值，适合连续光谱值；标签绝不能这样插值。
            band = zoom(band, zoom_factor, order=1)
        elif theoretical_scale != 1:
            # 这个分支不改变数据，只是让注释语义更清楚：
            # rect 目录中 20/60 米波段已经被官方提前对齐。
            band = band

        # 重采样可能因为四舍五入差 1 个像素，最后统一裁剪/补边。
        bands.append(adjust_shape(band, target_shape))

    # 多个二维波段沿最后一维堆叠，得到 [H, W, C]。
    image = np.stack(bands, axis=2).astype(np.float32)

    # 简单整景标准化：把当前时相所有像素/波段拉到均值 0、标准差 1。
    if normalize:
        std = float(image.std())
        if std > 0:
            image = (image - float(image.mean())) / std
    return image


def read_scene(
    image_scene_folder: str | Path,
    label_scene_folder: str | Path,
    band_set: str = "all",
    normalize: bool = True,
    use_rectified: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取一个城市的两个时相影像和变化标签。"""

    image_scene_folder = Path(image_scene_folder)
    label_scene_folder = Path(label_scene_folder)

    # image1/image2 分别表示较早和较晚的时相。
    image1 = read_sentinel_image(
        _select_time_folder(image_scene_folder, 1, use_rectified),
        band_set,
        normalize,
    )
    image2 = read_sentinel_image(
        _select_time_folder(image_scene_folder, 2, use_rectified),
        band_set,
        normalize,
    )

    # 标签是灰度变化图：黑色代表未变化，非黑色代表变化。
    mask = np.asarray(Image.open(label_scene_folder / "cm" / "cm.png").convert("L")) > 0

    # 以第一个时相为坐标基准，保证两个时相和标签可以用同一个 rows/cols 裁剪。
    target_shape = image1.shape[:2]
    image2 = adjust_shape(image2, target_shape)
    mask = adjust_shape(mask.astype(np.uint8), target_shape).astype(np.int64)
    return image1, image2, mask


def to_channel_first(image: np.ndarray) -> torch.Tensor:
    """将图像从 NumPy 的 HWC 排列转换为 PyTorch 的 CHW 排列。"""

    # NumPy/PIL 习惯 [H, W, C]；PyTorch 卷积层要求 [C, H, W]。
    return torch.from_numpy(image.transpose(2, 0, 1))


def build_patch_coords(
    scene_name: str,
    shape: tuple[int, int],
    patch_size: int,
    stride: int,
) -> list[PatchCoord]:
    """生成覆盖完整场景的 patch 坐标。"""

    rows, cols = shape
    row_count = max(1, ceil(max(0, rows - patch_size) / stride) + 1)
    col_count = max(1, ceil(max(0, cols - patch_size) / stride) + 1)

    coords = []
    for row_index in range(row_count):
        for col_index in range(col_count):
            # min(...) 让最后一块贴住右/下边界，不漏掉边缘像素。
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
    """按 patch 返回 OSCD 双时相样本。"""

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
        use_rectified: bool = True,
    ):
        # 保存配置，便于调试时查看数据集实际使用了什么参数。
        self.root = Path(root)
        self.split = split
        self.band_set = band_set
        self.patch_size = patch_size
        self.stride = stride or patch_size
        self.transform = transform
        self.normalize = normalize
        self.use_rectified = use_rectified

        # 自动识别官方解压结构或简化结构。
        self.layout = resolve_oscd_layout(self.root)

        # 读取 train.txt/test.txt，得到本 split 中有哪些城市。
        self.scene_names = parse_split_file(self.layout.split_file(split))

        # 为了训练时取 patch 更快，这里把完整场景预读到内存。
        self.images1: dict[str, torch.Tensor] = {}
        self.images2: dict[str, torch.Tensor] = {}
        self.masks: dict[str, np.ndarray] = {}
        self.patch_coords: list[PatchCoord] = []

        total_pixels = 0
        changed_pixels = 0
        for scene_name in self.scene_names:
            image1, image2, mask = read_scene(
                self.layout.image_scene_folder(scene_name),
                self.layout.label_scene_folder(split, scene_name),
                band_set=self.band_set,
                normalize=self.normalize,
                use_rectified=self.use_rectified,
            )
            self.images1[scene_name] = to_channel_first(image1)
            self.images2[scene_name] = to_channel_first(image2)
            self.masks[scene_name] = mask
            self.patch_coords.extend(
                build_patch_coords(scene_name, mask.shape, patch_size, self.stride)
            )
            total_pixels += int(mask.size)
            changed_pixels += int(mask.sum())

        # NLLLoss 的权重顺序是 [未变化, 变化]。
        # OSCD 里变化像素通常远少于未变化像素，所以给变化类更高权重。
        unchanged_pixels = total_pixels - changed_pixels
        self.class_weights = torch.tensor(
            [
                fp_modifier * 2 * changed_pixels / max(total_pixels, 1),
                2 * unchanged_pixels / max(total_pixels, 1),
            ],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        """返回当前 split 中可训练 patch 的数量。"""

        return len(self.patch_coords)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """按照 patch 坐标取出一个双时相训练样本。"""

        coord = self.patch_coords[index]
        rows = slice(coord.row_start, coord.row_end)
        cols = slice(coord.col_start, coord.col_end)

        # 三者共享 rows/cols，这是变化检测监督对齐的关键。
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
