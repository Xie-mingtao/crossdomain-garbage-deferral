"""校准类指标。

规范依据：docs\\07 §4（分箱规则、ECE、MCE、NLL、Brier、可靠性图）。
约束：NaN 一律用 np.nan 表示"无定义"，禁止用 0 代替（docs\\07 §14.1）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ece", "mce", "nll", "brier", "reliability_curve", "build_bins", "BinInfo"]

MIN_BIN_SAMPLES = 30  # docs\\07 §4.1 合箱阈值


@dataclass(frozen=True)
class BinInfo:
    """合箱后的分箱信息，必须随指标一起落盘（docs\\07 §4.1）。"""

    edges: np.ndarray        # 实际 bin 边界，长度 = n_bins_used + 1
    counts: np.ndarray       # 各箱样本数（含 0）
    conf: np.ndarray         # 各箱平均置信度（空箱为 nan）
    acc: np.ndarray          # 各箱经验精度（空箱为 nan）
    n_bins_used: int

    def to_meta(self) -> dict:
        return {
            "n_bins_used": int(self.n_bins_used),
            "bin_edges": [float(x) for x in self.edges],
            "bin_counts": [int(x) for x in self.counts],
        }


def build_bins(conf: np.ndarray, n_bins: int = 15, scheme: str = "equal_width",
               merge_small: bool = True, min_samples: int = MIN_BIN_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """返回 (bin_index_per_sample, edges)。

    scheme="equal_width"：在 [0,1] 上 n_bins 等宽（docs\\07 §4.1 主口径）。
    scheme="quantile"  ：n_bins 等频（副口径，不做合箱）。
    """
    c = np.asarray(conf, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("conf must be a non-empty 1-D array")
    if np.any((c < 0.0) | (c > 1.0)):
        raise ValueError("conf must lie in [0, 1]")

    if scheme == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_bins - 1)
    elif scheme == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(c, qs)
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.maximum.accumulate(edges)  # 防并列导致非单调
        idx = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_bins - 1)
    else:
        raise ValueError(f"unknown binning scheme: {scheme!r}")

    if merge_small and scheme == "equal_width":
        idx, edges = _merge_small_bins(idx, edges, min_samples)
    return idx, edges


def _merge_small_bins(idx: np.ndarray, edges: np.ndarray, min_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """docs\\07 §4.1 合箱规则：把等宽箱合并为满足最小样本数的**块（block）**。

    规则：
      1. 先把连续的**空箱**与相邻非空箱粘成一个块（保证块的左右边界正确）；
      2. 在块序列上：若某块样本数 < min_samples，与相邻块合并；
         两侧都有邻块时，与**样本数较少的一侧**合并；两侧相同则与**下标较小**的一侧合并；
      3. 重复直到所有块 >= min_samples，或只剩一个块。

    实现要点（本函数是踩坑重写版，改动前务必先看 tests\\analysis\\test_calibration.py）：
      - 必须在**有序块序列**上合并，且保留块的**下边界**：
        否则把空箱 [0, 1/15] 并进 0.6 附近的块，边界会被写成 0，直接错；
      - 合并后立即重算计数；
      - 删除块时先删大下标。

    返回 (每个样本的块位次, 新的 edges)。
    """
    nb_orig = len(edges) - 1
    nonempty = sorted({int(i) for i in np.asarray(idx).ravel()})

    # 0) 全是空箱 -> 无需合并，原样返回（空箱必须如实保留，docs\\07 §4.1）
    if not nonempty:
        return np.asarray(idx, dtype=np.int64).copy(), np.asarray(edges, dtype=np.float64).copy()

    # 1) 空箱 + 相邻非空箱 -> 有序块（重叠即合并）
    blocks: list[list[int]] = []
    for b in nonempty:
        if blocks and b - blocks[-1][1] <= 1:
            blocks[-1][1] = b
        else:
            blocks.append([b, b])

    # 2) 无空箱且全部达标 -> 原样返回，保证"15 等宽箱 + 空箱如实保留"
    n_nonempty_origs = len(nonempty)
    if len(blocks) == n_nonempty_origs and all(b[0] == b[1] for b in blocks) \
            and all(int(np.sum(idx == b[0])) >= min_samples for b in blocks):
        return np.asarray(idx, dtype=np.int64).copy(), np.asarray(edges, dtype=np.float64).copy()

    # 3) 在块序列上合并小样本块
    while len(blocks) > 1:
        sizes = []
        for lo, hi in blocks:
            sizes.append(int(np.sum((idx >= lo) & (idx <= hi))))
        pos = next((p for p in range(len(blocks)) if sizes[p] < min_samples), None)
        if pos is None:
            break
        if pos == 0:
            other = 1
        elif pos == len(blocks) - 1:
            other = pos - 1
        else:
            left, right = sizes[pos - 1], sizes[pos + 1]
            if left < right:
                other = pos - 1
            elif right < left:
                other = pos + 1
            else:
                other = pos - 1
        lo = min(pos, other)
        hi = max(pos, other)
        blocks[lo] = [blocks[lo][0], blocks[hi][1]]
        blocks.pop(hi)

    # 3) 输出
    edges_out = [edges[blocks[0][0]]] + [edges[b[1] + 1] for b in blocks]
    lookup = np.full(nb_orig, -1, dtype=np.int64)
    for bi, (lo, hi) in enumerate(blocks):
        lookup[lo:hi + 1] = bi
    label_out = lookup[np.asarray(idx, dtype=np.int64)]
    return label_out, np.array(edges_out, dtype=np.float64)


def _counts_fixed(labels: np.ndarray, n_bins: int) -> np.ndarray:
    """把标签计数成恰好 n_bins 个箱（bincount 的 minlength 在最大标号较大时不会截断）。"""
    out = np.zeros(n_bins, dtype=np.int64)
    if labels.size:
        bc = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_bins)
        out[: min(n_bins, bc.size)] = bc[:n_bins]
    return out


def reliability_curve(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15,
                      scheme: str = "equal_width", merge_small: bool = True) -> BinInfo:
    """可靠性图点值（docs\\07 §4.6）。correct 为 0/1 数组。"""
    c = np.asarray(conf, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if c.shape != y.shape:
        raise ValueError("conf and correct must have the same shape")
    idx, edges = build_bins(c, n_bins=n_bins, scheme=scheme, merge_small=merge_small)
    nb = len(edges) - 1
    counts = _counts_fixed(idx, nb)
    out_conf = np.full(nb, np.nan)
    out_acc = np.full(nb, np.nan)
    for b in range(nb):
        m = idx == b
        if counts[b] > 0:
            out_conf[b] = float(c[m].mean())
            out_acc[b] = float(y[m].mean())
    return BinInfo(edges=edges, counts=counts, conf=out_conf, acc=out_acc, n_bins_used=nb)


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, scheme: str = "equal_width",
        merge_small: bool = True, return_info: bool = False):
    """期望校准误差（docs\\07 §4.2）。返回 float，或 (float, BinInfo)。

    n == 0 时返回 nan（docs\\07 §4.2 边界条件）。
    """
    c = np.asarray(conf, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    n = c.size
    if n == 0:
        val = float("nan")
        return (val, None) if return_info else val
    info = reliability_curve(c, y, n_bins=n_bins, scheme=scheme, merge_small=merge_small)
    w = info.counts / n
    gap = np.abs(np.nan_to_num(info.acc, nan=0.0) - np.nan_to_num(info.conf, nan=0.0))
    val = float(np.sum(w * gap))
    return (val, info) if return_info else val


def mce(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15, scheme: str = "equal_width",
        merge_small: bool = True) -> float:
    """最大校准误差（docs\\07 §4.3，仅描述性）。"""
    c = np.asarray(conf, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if c.size == 0:
        return float("nan")
    info = reliability_curve(c, y, n_bins=n_bins, scheme=scheme, merge_small=merge_small)
    gap = np.abs(info.acc - info.conf)
    if np.all(np.isnan(gap)):
        return float("nan")
    return float(np.nanmax(gap))


def nll(p: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """负对数似然（docs\\07 §4.4）。labels 为类别下标；含 -1（OOD）时抛异常（docs\\07 §11.2）。"""
    prob = np.asarray(p, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    _assert_no_ood(y)
    if prob.shape[0] != y.size:
        raise ValueError("p and labels length mismatch")
    picked = prob[np.arange(y.size), y]
    return float(-np.mean(np.log(np.clip(picked, eps, 1.0))))


def brier(p: np.ndarray, labels: np.ndarray) -> float:
    """多分类求和式 Brier 分数，范围 [0,2]（docs\\07 §4.5，Q1 定稿口径）。"""
    prob = np.asarray(p, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    _assert_no_ood(y)
    onehot = np.zeros_like(prob)
    onehot[np.arange(y.size), y] = 1.0
    return float(np.mean(np.sum((prob - onehot) ** 2, axis=-1)))


def _assert_no_ood(labels: np.ndarray) -> None:
    if np.any(labels < 0):
        raise ValueError(
            "OOD samples (label == -1) must not enter calibration/accuracy metrics "
            "(docs\\07 §11.2)"
        )
