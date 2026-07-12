"""实验随机种子设置。"""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy、PyTorch 和 CUDA 的随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
