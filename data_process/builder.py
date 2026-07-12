"""根据配置创建 OSCD 数据集和 DataLoader。"""

from torch.utils.data import DataLoader

from .dataset import OSCDDataset
from .transforms import build_transforms


def _dataset_kwargs(conf: dict) -> dict:
    """整理训练集和验证集共享的数据参数。

    这里不直接创建数据集，只把 YAML 中与 OSCD 读取有关的字段收拢成一份字典。
    训练集和验证集都要使用同样的 root、波段组合、patch 尺寸和归一化方式，否则
    训练阶段看到的数据分布会和评估阶段不一致。
    """

    data_cfg = conf["data"]
    patch_size = data_cfg["patch_size"]
    return {
        "root": data_cfg["root"],
        "band_set": conf["model"]["band_set"],
        "patch_size": patch_size,
        "stride": data_cfg.get("stride") or (patch_size // 2 - 1),
        "normalize": data_cfg.get("normalize", True),
        "fp_modifier": conf["train"].get("fp_modifier", 10.0),
        "use_rectified": data_cfg.get("use_rectified", True),
    }


def build_train_dataloader(conf: dict) -> tuple[OSCDDataset, DataLoader]:
    """创建带同步增强的训练集和随机 DataLoader。

    训练时需要 shuffle=True，让每个 batch 混合来自不同城市和不同空间位置的 patch。
    随机增强在 OSCDDataset 返回 patch 后执行，并且会同步作用于两个时相和标签。
    """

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
    """创建不含随机增强的验证集，整景评估无需 DataLoader。

    验证/推理要对完整场景做分块预测，因此只需要 Dataset 的 iter_scenes()，
    不需要把完整场景再切成随机 batch。
    """

    return OSCDDataset(
        split=conf["data"].get("val_split", "test"),
        transform=None,
        **_dataset_kwargs(conf),
    )
