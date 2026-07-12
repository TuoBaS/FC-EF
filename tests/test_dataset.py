import numpy as np
import torch
from PIL import Image

from data_process.dataset import (
    OFFICIAL_IMAGES_DIR,
    OFFICIAL_TRAIN_LABELS_DIR,
    adjust_shape,
    build_patch_coords,
    read_scene,
    read_sentinel_image,
    resolve_oscd_layout,
)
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


def test_resolve_official_oscd_layout_finds_split_and_labels(tmp_path):
    """官方三目录 OSCD 结构应能被自动识别。"""

    images_root = tmp_path / OFFICIAL_IMAGES_DIR
    labels_root = tmp_path / OFFICIAL_TRAIN_LABELS_DIR
    (images_root / "demo").mkdir(parents=True)
    (labels_root / "demo" / "cm").mkdir(parents=True)
    (images_root / "train.txt").write_text("demo", encoding="utf-8")

    layout = resolve_oscd_layout(tmp_path)

    assert layout.split_file("train") == images_root / "train.txt"
    assert layout.image_scene_folder("demo") == images_root / "demo"
    assert layout.label_scene_folder("train", "demo") == labels_root / "demo"


def _write_band(folder, name, values):
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(values, dtype=np.uint16)).save(folder / f"{name}.tif")


def test_read_sentinel_image_returns_hwc_array(tmp_path):
    """多波段影像读取后应从多个二维波段堆叠为 HWC 数组。"""

    _write_band(tmp_path, "B04", [[1, 2], [3, 4]])
    _write_band(tmp_path, "B03", [[5, 6], [7, 8]])
    _write_band(tmp_path, "B02", [[9, 10], [11, 12]])

    image = read_sentinel_image(tmp_path, band_set="rgb", normalize=False)

    assert image.shape == (2, 2, 3)
    assert image[0, 0].tolist() == [1.0, 5.0, 9.0]


def test_read_scene_uses_rectified_folders_and_binary_mask(tmp_path):
    """场景读取应优先使用 rect 目录，并把标签转成 0/1。"""

    image_scene = tmp_path / "images" / "demo"
    label_scene = tmp_path / "labels" / "demo"
    for time_name in ("imgs_1_rect", "imgs_2_rect"):
        folder = image_scene / time_name
        _write_band(folder, "B04", [[1, 2], [3, 4]])
        _write_band(folder, "B03", [[5, 6], [7, 8]])
        _write_band(folder, "B02", [[9, 10], [11, 12]])
    (label_scene / "cm").mkdir(parents=True)
    Image.fromarray(np.array([[0, 255], [0, 255]], dtype=np.uint8)).save(label_scene / "cm" / "cm.png")

    image1, image2, mask = read_scene(image_scene, label_scene, band_set="rgb", normalize=False)

    assert image1.shape == (2, 2, 3)
    assert image2.shape == (2, 2, 3)
    assert mask.tolist() == [[0, 1], [0, 1]]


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
