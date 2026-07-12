"""根据配置创建变化检测模型，并加载训练好的 checkpoint。"""

from __future__ import annotations

import torch


BAND_COUNTS = {"rgb": 3, "rgbnir": 4, "leq20": 10, "all": 13}
MODEL_NAMES = {"ef", "siam-conc", "siam-diff"}


def get_band_count(band_set: str) -> int:
    """返回指定 Sentinel-2 波段组合的输入通道数。"""

    key = band_set.lower()
    if key not in BAND_COUNTS:
        choices = ", ".join(sorted(BAND_COUNTS))
        raise ValueError(f"不支持的波段组合 {band_set}，可选值：{choices}")
    return BAND_COUNTS[key]


def normalize_model_name(model_name: str) -> str:
    """检查并统一模型名称。"""

    key = model_name.lower()
    if key not in MODEL_NAMES:
        choices = ", ".join(sorted(MODEL_NAMES))
        raise ValueError(f"不支持的模型 {model_name}，可选值：{choices}")
    return key


def build_model_from_config(conf: dict):
    """根据模型名和波段数创建网络。"""

    from models import SiamUnet_conc, SiamUnet_diff, Unet

    model_cfg = conf["model"]
    model_name = normalize_model_name(model_cfg["name"])
    channels = get_band_count(model_cfg["band_set"])
    num_classes = model_cfg.get("num_classes", 2)

    # FC-EF 在输入端拼接两个时相，因此输入通道数是单时相的两倍。
    if model_name == "ef":
        return Unet(input_nbr=channels * 2, label_nbr=num_classes)
    if model_name == "siam-conc":
        return SiamUnet_conc(input_nbr=channels, label_nbr=num_classes)
    return SiamUnet_diff(input_nbr=channels, label_nbr=num_classes)


def extract_model_state(checkpoint):
    """从完整断点或纯权重文件中取出模型参数。"""

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "model_state" in checkpoint:
            return checkpoint["model_state"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        if "model" in checkpoint:
            return checkpoint["model"]
    return checkpoint


def strip_module_prefix(state_dict):
    """去掉 DataParallel/DistributedDataParallel 保存时常见的 module. 前缀。"""

    if not any(key.startswith("module.") for key in state_dict):
        return state_dict
    return {key.replace("module.", "", 1): value for key, value in state_dict.items()}


def load_checkpoint(model, checkpoint_path, device="cpu", strict=True):
    """加载 checkpoint 到模型，并返回缺失/多余 key 信息。"""

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = strip_module_prefix(extract_model_state(checkpoint))
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    return {
        "checkpoint": checkpoint,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
