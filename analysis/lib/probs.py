"""概率与不确定性分数口径。

规范依据：docs\\07 §2（符号与全局约定）、§3（预测与评分处理链）。
契约依据：docs\\04 P1–P5（概率不落盘、logits 未缩放、聚合口径）、§2.5（MCD 双口径）。

本模块是**唯一**允许出现 softmax / log 的地方（契约 P5）。
"""

from __future__ import annotations

import numpy as np


def to_probs(logits: np.ndarray, T: float | None = None) -> np.ndarray:
    """logits (..., C) -> probs (..., C)，float64 计算。

    契约 §2.4 的 to_probs 唯一定义（本实现用 float64 中间量，符合 docs\\07 G2）。
    T=None 或 T=1.0 表示不校准；T 在 logits 上施加（docs\\07 §5.1）。
    """
    z = np.asarray(logits, dtype=np.float64)
    t = 1.0 if T is None else float(T)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {T!r}")
    z = z / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def aggregate_members(logits: np.ndarray, T: float | None = None) -> np.ndarray:
    """logits (M, N, C) -> p (N, C)：概率空间平均（契约 P3）。

    M=1 时退化为单模型。注意：先各自 softmax 再平均，不是先平均 logits。
    """
    a = np.asarray(logits, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"expected logits of shape (M, N, C), got {a.shape}")
    return to_probs(a, T=T).mean(axis=0)


def rank_score(p: np.ndarray, kind: str = "msp") -> np.ndarray:
    """不确定性分数，**越大越该复核**（docs\\07 §3.2）。

    kind="msp"  -> 1 - max_c p_c
    kind="pe"   -> 预测熵 H(p)（自然对数，docs\\07 G3）
    """
    return _rank_score_impl(np.asarray(p, dtype=np.float64), kind)


def _rank_score_impl(p: np.ndarray, kind: str) -> np.ndarray:
    if kind == "msp":
        return 1.0 - p.max(axis=-1)
    if kind == "pe":
        return predictive_entropy(p)
    raise ValueError(f"unknown rank score kind: {kind!r}")


def predictive_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """H(p) = -sum_c p_c log p_c，自然对数（docs\\07 §3.2 MCD 主口径）。"""
    q = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    return -(q * np.log(q)).sum(axis=-1)


def mutual_information(probs_all: np.ndarray) -> np.ndarray:
    """成员/前向间互信息 I = H(mean_t p_t) - mean_t H(p_t)（docs\\07 §3.2 ENS 主口径）。

    probs_all: (T, N, C) —— 对应契约 §2.5 的 mcd_probs_all 或 3 个集成成员的概率。
    """
    a = np.asarray(probs_all, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"expected (T, N, C), got {a.shape}")
    mean_p = a.mean(axis=0)
    return predictive_entropy(mean_p) - predictive_entropy(a).mean(axis=0)
