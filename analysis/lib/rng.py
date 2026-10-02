"""随机性唯一入口（契约 §6.1：禁止各处自建种子设置）。"""

from __future__ import annotations

import random

import numpy as np


def generator(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """设置 python / numpy / torch（可选）种子。"""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
    except Exception:                                      # noqa: BLE001  (本机可能无 torch)
        return
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    if deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:                                  # noqa: BLE001
            pass

