"""OOD 拒识指标。

规范依据：docs\\07 §8（AUROC 用秩和公式；FPR@95TPR 取"满足 TPR>=0.95 的最小阈值"，
因而得到保守（偏大）的 FPR）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["auroc", "fpr_at_tpr"]


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    """平均秩（并列取均值），与 scipy.stats.rankdata 一致。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based 平均秩
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def auroc(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    """AUROC，分数越大越可能是 OOD（docs\\07 §8.2）。

    用 Mann–Whitney U 秩和公式，并列取平均秩；等价于
    sklearn.roc_auc_score(y_true=[0]*n_id + [1]*n_ood, y_score=scores)。

    实现要点：AUC = P(score_ood > score_id) + 0.5*P(相等)，因此必须把 **OOD 当正类**。
    若误把 ID 当正类，得到的是 1 - AUROC（完美分类器会被算成 0.0）。
    """
    a = np.asarray(scores_id, dtype=np.float64).ravel()
    b = np.asarray(scores_ood, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("both classes must be non-empty")
    all_scores = np.concatenate([a, b])
    ranks = _rankdata_average(all_scores)
    r_ood = ranks[a.size:].sum()
    n1, n0 = b.size, a.size          # n1 = OOD 样本数（正类）
    u = r_ood - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def fpr_at_tpr(scores_id: np.ndarray, scores_ood: np.ndarray, tpr_target: float = 0.95) -> float:
    """FPR at TPR>=target（docs\\07 §8.2）。

    取满足 TPR >= tpr_target 的**最小**阈值，得到保守（偏大）的 FPR。
    """
    a = np.asarray(scores_id, dtype=np.float64).ravel()
    b = np.asarray(scores_ood, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("both classes must be non-empty")
    # 候选阈值 = OOD 分数（降序），使 TPR 刚好达标
    cand = np.unique(b)
    cand.sort()  # 升序：阈值越高 -> TPR 越低
    # 取最小的阈值使得 TPR >= target
    for thr in cand:
        tpr = float((b >= thr).mean())
        if tpr >= tpr_target - 1e-12:
            return float((a >= thr).mean())
    # 所有候选都不达标（不可能，因 thr=min 时 TPR=1.0）
    return float((a >= cand[0]).mean())
