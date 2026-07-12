"""根据配置创建 OSCD 数据集和 DataLoader。"""

from torch.utils.data import DataLoader

from .dataset import OSCDDataset
from .transforms import build_transforms


def _dataset_kwargs(conf: dict) -> dict:
    """整理训练集和验证集共享的数据参数。"""

    data_cfg = conf["data"]
    patch_size = data_cfg["patch_size"]
    return {
        "root": data_cfg["root"],
        "band_set": conf["model"]["band_set"],
        "patch_size": patch_size,
        "stride": data_cfg.get("stride") or (patch_size // 2 - 1),
        "normalize": data_cfg.get("normalize", True),
        "fp_modifier": conf["train"].get("fp_modifier", 10.0),
    }


def build_train_dataloader(conf: dict) -> tuple[OSCDDataset, DataLoader]:
    """创建带同步增强的训练集和随机 DataLoader。"""

    data_cfg = conf["data"]
    train_cfg = conf["train"]
    dataset = OSCDDataset(
        split=data_cfg.get("train_split", "train"),
        transform=build_transforms(data_cfg.get("augment", True)),
        **_dataset_kwargs(conf),
    )
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=str(conf.get("device", "cuda")).startswith("cuda"),
    )
    return dataset, loader


def build_val_dataset(conf: dict) -> OSCDDataset:
    """创建不含随机增强的验证集，整景评估无需 DataLoader。"""

    return OSCDDataset(
        split=conf["data"].get("val_split", "test"),
        transform=None,
        **_dataset_kwargs(conf),
    )
