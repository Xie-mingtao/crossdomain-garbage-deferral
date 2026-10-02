"""选择性预测与预算约束弃权指标（kept-set 口径）。

规范依据：docs\\07 v1.2-frozen §6/§7、契约 docs\\04 v1.2-frozen §4。
口径裁定：E-001（采纳方案 A）+ **E-002（方案 A：公式不变，明确已知限制）**。

口径定义（docs\\07 §6.1 的求和式，本模块逐字实现）
--------------------------------------------------
    coverage[k] = k / n,  k = 1..n          # 保留（自动通过）比例
    risk[k]     = mean(err_descending[n-k:]) # "最有把握的 k 个"的错误率

其中 err_descending 按 uncertainty 降序（err_descending[0] 最该弃权）。
AURC 越小代表排序越有效：有效排序 < 随机基线 err_all < 最差排序。
`queue_error_curve` 为被弃权队列的错误率，仅供 E5 叙述，**不参与 AURC**。

已知限制（E-002 裁决，**不是缺陷，不得"修"**）
----------------------------------------------
1. **曲线不保证单调**：k → k+1 时若新并入的样本判对，保留集错误率会下降；
   实测随机夹具落差约 -0.08 ~ -0.17。单调性**不是**自检项，
   也不得对曲线做平滑、插值或强制取上界。
2. **risk(1) 不等于 err_all**：仅当"最不确定的样本恰好是错的"时二者相等；
   该样本判对时 risk(1) = 0。故 R(1) = err_all **不是**不变量。
3. AURC 仅作**同口径横向比较**（本课题只在 msp / mcd / ens 之间比大小），
   **不得**解释为概率意义上的面积、风险下界或置信区间的基础量。
4. 有效排序满足 AURC < err_all：参考值 err_all 由 `random_aurc` 精确计算（非蒙特卡洛）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "selective_risk", "risk_coverage_curve", "queue_error_curve", "aurc", "random_aurc",
    "risk_at_coverage", "queue_error_at_coverage", "coverage_for_accuracy",
    "auto_accuracy", "system_accuracy", "recovery_ratio",
]

MIN_SUPPORT = 30  # docs\\07 §6.3 支撑度阈值


def _errors_sorted(uncertainty: np.ndarray, correct: np.ndarray, ascending: bool) -> np.ndarray:
    """按 uncertainty 排序后的 0/1 错误指示。

    ascending=True  -> 最有把握的在前（保留集顺序）
    ascending=False -> 最该弃权的在前（人工队列顺序）
    """
    u = np.asarray(uncertainty, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    if u.shape != c.shape:
        raise ValueError("uncertainty and correct must have the same shape")
    if u.ndim != 1 or u.size == 0:
        raise ValueError("inputs must be non-empty 1-D arrays")
    order = np.argsort(u if ascending else -u, kind="stable")
    return (1.0 - c)[order]


def risk_coverage_curve(uncertainty: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""(coverage, kept-set risk)：coverage = k/n，risk = "最有把握的 k 个"的错误率。

    docs\\07 v1.2 §6.1 的求和式 $\frac1k\sum_{j=n-k+1}^{n}\mathrm{err}_{(j)}$（err 按 u 降序）
    等价于对"最有把握的 k 个"求错误率均值；本实现用 u 升序的累积和实现（数值等价，O(n log n)）：
        coverage[k-1] = k / n
        risk[k-1]     = mean(err_most_confident[:k])

    **不变量**：仅 coverage = 1 处 risk == err_all（i.e. risk[-1] == err_all）。
    **已知非不变量（E-002）**：曲线**不保证单调**（np.diff(risk) >= 0 不成立）；
      risk(1) == err_all 也不成立（最不确定者判对时 risk(1) = 0）。
    有效的排序判据是 `aurc(u, c) < random_aurc(c)`，而非曲线的单调性。
    """
    k = np.arange(1, np.asarray(correct).size + 1, dtype=np.float64)
    coverage = k / k.size
    risk = np.cumsum(_errors_sorted(uncertainty, correct, ascending=True)) / k
    return coverage, risk


def queue_error_curve(uncertainty: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, queue_error)：送人工的前 k 个样本的错误率（docs\\07 §6.1，E5 叙述用）。

    不参与 AURC。用于回答"人工复核队列里有多少是真空错"。
    注意：该曲线同样**不保证单调**（并入判对样本会使队列错误率下降）。
    """
    k = np.arange(1, np.asarray(correct).size + 1, dtype=np.float64)
    return k / k.size, np.cumsum(_errors_sorted(uncertainty, correct, ascending=False)) / k


def selective_risk(uncertainty: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """兼容别名：等价于 `risk_coverage_curve`（保留集风险）。"""
    return risk_coverage_curve(uncertainty, correct)


def aurc(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    """风险–覆盖率曲线下面积（kept-set 口径）。

    AURC = c1*R(c1) + sum_{k>=2} (c_k - c_{k-1})/2 * (R_{k-1} + R_k)
    """
    coverage, risk = risk_coverage_curve(uncertainty, correct)
    c1 = coverage[0]
    return float(c1 * risk[0] + np.sum((coverage[1:] - coverage[:-1]) * (risk[:-1] + risk[1:]) / 2.0))


def random_aurc(correct: np.ndarray) -> float:
    """随机排序下 AURC 的**精确**期望（逐点期望 R(c_k) = err_all，按同一梯形权重求和）。"""
    c = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("correct must be a non-empty 1-D array")
    n = c.size
    err_all = float(1.0 - c.mean())
    cov = np.arange(1, n + 1, dtype=np.float64) / n
    w = np.empty(n, dtype=np.float64)
    w[0] = cov[0]
    w[1:] = (cov[1:] - cov[:-1]) / 2.0
    w[:-1] += (cov[1:] - cov[:-1]) / 2.0
    return err_all * float(w.sum())


def risk_at_coverage(uncertainty: np.ndarray, correct: np.ndarray, cov: float) -> float:
    """risk@cov{K}（kept-set）：取满足 c_k >= K/100 的最小 k（docs\\07 §6.3）。"""
    if not 0.0 < cov <= 1.0:
        raise ValueError("cov must be in (0, 1]")
    coverage, risk = risk_coverage_curve(uncertainty, correct)
    idx = min(int(np.searchsorted(coverage, cov - 1e-12, side="left")), coverage.size - 1)
    return float(risk[idx])


def queue_error_at_coverage(uncertainty: np.ndarray, correct: np.ndarray, cov: float) -> float:
    """queue_error@cov{K}（契约 v1.1 §4 指标枚举）。"""
    if not 0.0 < cov <= 1.0:
        raise ValueError("cov must be in (0, 1]")
    coverage, qerr = queue_error_curve(uncertainty, correct)
    idx = min(int(np.searchsorted(coverage, cov - 1e-12, side="left")), coverage.size - 1)
    return float(qerr[idx])


def coverage_for_accuracy(uncertainty: np.ndarray, correct: np.ndarray, target_acc: float) -> dict | None:
    """coverage@Xacc：达到目标精度的**最小**覆盖率（docs\\07 §6.3，kept-set 口径）。

    返回 {"coverage", "k_support", "low_support", "accuracy"}；不存在则 **None**（不是 1.0）。
    k=1 合法但必然 low_support。
    """
    coverage, risk = risk_coverage_curve(uncertainty, correct)
    acc = 1.0 - risk
    ok = acc >= target_acc - 1e-12
    if not np.any(ok):
        return None
    idx = int(np.argmax(ok))
    k_kept = int(round(coverage[idx] * coverage.size))
    return {
        "coverage": float(coverage[idx]),
        "k_support": k_kept,
        "low_support": bool(k_kept < MIN_SUPPORT),
        "accuracy": float(acc[idx]),
    }


def auto_accuracy(uncertainty: np.ndarray, correct: np.ndarray, budget: float) -> float:
    """自动通过部分的精度 a_auto(B)（docs\\07 §7.1 必报量，kept-set 口径）。"""
    u = np.asarray(uncertainty, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    n = u.size
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    k = int(np.ceil(budget * n))          # 送人工个数
    if k >= n:
        return float("nan")
    if k == 0:
        return float(c.mean())
    order = np.argsort(-u, kind="stable")
    return float(c[order][k:].mean())


def system_accuracy(auto_acc_reviewed: float, budget: float, human_acc: float = 1.0) -> float:
    """预算约束下的系统精度（docs\\07 §7.1，**乐观口径**）：sys_acc(B) = (1-B)·a_auto(B) + B·h。"""
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be in [0, 1]")
    if budget >= 1.0:
        return float(human_acc)
    if budget <= 0.0:
        return float(auto_acc_reviewed)
    return float((1.0 - budget) * auto_acc_reviewed + budget * human_acc)


def recovery_ratio(auto_acc_reviewed: float, auto_acc_baseline: float, src_acc: float):
    """精度挽回比例（docs\\07 §7.2）；分母 <= 0 时返回 None。"""
    denom = src_acc - auto_acc_baseline
    if denom <= 0:
        return None
    return float((auto_acc_reviewed - auto_acc_baseline) / denom)
