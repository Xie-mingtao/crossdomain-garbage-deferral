"""clf4.fuse - 多证据通道的**唯一**融合实现（加权几何平均）。

为什么单独成文件：评测工具（tools/eval_open_set、tools/demo_check）与服务端
（app/classify4.py）必须用**同一份**公式，否则会出现"离线评测好看、线上表现不一致"
这一类最难查的缺陷（docs/37 §3 L3）。历史上两边各写了一遍，2026-10-06 合并到此处。
"""

from __future__ import annotations

import numpy as np

__all__ = ["fuse_weighted", "fuse"]


def fuse_weighted(pairs) -> np.ndarray:
    """带权几何平均融合：``pairs=[(probs, weight), ...]``，权重只有相对比例有意义。

    输入必须是 (N, C) 或 (C,) 的**已归一化概率**；返回同形状、按行重新归一化的概率。
    """
    ps = [(np.asarray(p, dtype=np.float64), float(w)) for p, w in pairs]
    if not ps:
        raise ValueError("fuse_weighted 至少需要一个通道")
    for p, _ in ps:
        if p.ndim not in (1, 2):
            raise ValueError(f"通道概率必须是一维或二维，实得 {p.shape}")
    acc = np.ones(ps[0][0].shape, dtype=np.float64)
    wsum = 0.0
    for p, w in ps:
        if p.shape != acc.shape:
            raise ValueError(f"各通道形状必须一致：{p.shape} vs {acc.shape}")
        acc *= np.clip(p, 1e-9, 1.0) ** w
        wsum += w
    acc = acc ** (1.0 / wsum)
    if acc.ndim == 1:
        return acc / acc.sum()
    return acc / acc.sum(axis=1, keepdims=True)


def fuse(*prob_list: np.ndarray) -> np.ndarray:
    """等权几何平均（``fuse_weighted`` 的等权简写）。"""
    return fuse_weighted([(p, 1.0) for p in prob_list])
