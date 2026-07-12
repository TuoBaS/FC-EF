"""YAML 配置读取工具。

模型配置通过 ``_base_`` 继承公共配置。这里仅实现递归字典合并，不引入复杂的
配置对象，读取结果就是普通 ``dict``，便于直接查看和调试。
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并配置，子配置中的值优先。"""

    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> dict:
    """读取 YAML，并处理相对于当前配置文件的 ``_base_`` 路径。"""

    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    base_name = config.pop("_base_", None)
    if base_name is None:
        return config

    base_config = load_config(path.parent / base_name)
    return deep_merge(base_config, config)
