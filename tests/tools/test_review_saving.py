"""`tools/analysis_review_saving.py` 的单元测试。

修过的真实缺陷（2026-10-04）
--------------------------
`budget_for_recovery` **方向弄反**：复核的是**最不确定**的样本，对应"按不确定性升序"
数组的**尾部**；初版用 `cumsum(err_sorted)` 从"最确定"的一头累加，于是算出的预算
比随机还差（0.588 vs 正确 0.414），与同仓的 `risk_coverage_curve` 自相矛盾。

另有一条我自己写错的公式：把随机复核的挽回比例写成 `B / err_rate`（漏了概率归一），
正确值是 **`B`**——随机看 20% 的样本，期望就看到 20% 的错误。
本文件用 `test_random_curve_is_identity` 锁死这一点。
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.analysis_review_saving import (budget_for_recovery, random_review_curve)


# ------------------------------------------------------------ budget_for_recovery
def test_recovering_everything_stops_at_the_last_error():
    """要挽回 100% 的错误，只需复核到**最后一个错误样本**（不必到全量）。

    err=[0,0,1,0,1]（升序，尾部最不确定）：从尾部累计到第 3 个就拿到 2 个错误（=100%），
    故预算 = 3/5 = 0.6，而不是 1.0。
    """
    err = np.array([0, 0, 1, 0, 1], dtype=float)
    assert budget_for_recovery(err, 1.0) == pytest.approx(0.6)
    # 错误全在最尾部时，预算 = 错误数 / n
    err2 = np.array([0, 0, 0, 1, 1], dtype=float)
    assert budget_for_recovery(err2, 1.0) == pytest.approx(0.4)


def test_budget_uses_the_tail_not_the_head():
    """**核心回归**：错误的样本集中在尾部（=最不确定）时，预算应当很小。

    这正是初版弄反的地方：从头部累加会得到很大的预算。
    """
    # 前 9 个都对，最后 1 个错 -> 复核最不确定的 1 个即可 100% 挽回
    err = np.array([0] * 9 + [1], dtype=float)
    assert budget_for_recovery(err, 1.0) == pytest.approx(0.1)
    # 若方向反了（从头部累加），会得到 1.0
    assert budget_for_recovery(err, 1.0) != pytest.approx(1.0)


def test_budget_monotone_in_target():
    rng = np.random.default_rng(0)
    err = (rng.random(500) < 0.4).astype(float)
    err_sorted = np.sort(err)                        # 升序：错误多的在尾部
    bs = [budget_for_recovery(err_sorted, t) for t in (0.1, 0.3, 0.5, 0.8, 1.0)]
    assert all(b is not None for b in bs)
    assert bs == sorted(bs)                          # 目标越高，预算越大


def test_budget_never_exceeds_one():
    rng = np.random.default_rng(1)
    err_sorted = np.sort((rng.random(300) < 0.5).astype(float))
    for t in (0.05, 0.25, 0.5, 0.9, 1.0):
        b = budget_for_recovery(err_sorted, t)
        assert b is None or (0 < b <= 1.0)


def test_perfect_ranker_needs_minimal_budget():
    """完美排序（错误全在最不确定的一端）时，挽回 r 只要 r×错误率的预算。"""
    n, err_rate = 1000, 0.2
    n_err = int(n * err_rate)
    err_sorted = np.array([0.0] * (n - n_err) + [1.0] * n_err)
    b = budget_for_recovery(err_sorted, 0.5)
    # 50% 的错误 = 0.5×200 = 100 个错误 -> 恰好前 100 个（尾部）
    assert b == pytest.approx(100 / n)


def test_no_errors_is_zero_budget():
    assert budget_for_recovery(np.zeros(10), 0.5) == 0.0


def test_random_ranker_matches_theory():
    """随机排序（不确定性独立于错误）时，预算应约等于目标比例 r。

    ⚠️ 夹具注意：**不能**对二值误差数组直接 `np.sort`——那必然把 1 全挤到尾部，
    等价于"完美排序"，而不是"随机排序"（初版夹具因此得到 0.09 而非 0.3）。
    正确做法：造一个与误差**独立**的随机不确定性分数，按它排序。
    """
    rng = np.random.default_rng(42)
    n = 4000
    err = (rng.random(n) < 0.3).astype(float)
    u = rng.random(n)                    # 与 err 独立
    err_sorted = err[np.argsort(u)]
    for t in (0.3, 0.6, 0.9):
        b = budget_for_recovery(err_sorted, t)
        assert b == pytest.approx(t, abs=0.06)


# --------------------------------------------------------- random_review_curve
def test_random_curve_is_identity():
    """**核心回归**：随机复核 B 比例的期望挽回比例就是 B（不是 B/err_rate）。"""
    rng = np.random.default_rng(7)
    correct = (rng.random(2000) < 0.65).astype(float)      # 错误率 0.35
    budgets = np.array([0.1, 0.3, 0.5, 0.8])
    curve = random_review_curve(correct, budgets, repeats=100, seed=12345)
    assert np.allclose(curve, budgets, atol=0.03)


def test_random_curve_independent_of_error_rate():
    """错误率变化时，随机曲线的形状不变（仍是 identity）——这是它"随机"的本质。"""
    rng = np.random.default_rng(8)
    budgets = np.array([0.2, 0.5, 0.9])
    for p in (0.9, 0.5, 0.1):
        correct = (rng.random(1500) < p).astype(float)
        curve = random_review_curve(correct, budgets, repeats=60, seed=1)
        assert np.allclose(curve, budgets, atol=0.05)


def test_random_curve_with_no_errors_is_all_ones():
    assert np.allclose(random_review_curve(np.ones(50), np.array([0.1, 0.5]), repeats=10),
                       1.0)


def test_random_curve_is_reproducible():
    rng = np.random.default_rng(9)
    correct = (rng.random(300) < 0.6).astype(float)
    b = np.array([0.25, 0.75])
    a1 = random_review_curve(correct, b, repeats=40, seed=99)
    a2 = random_review_curve(correct, b, repeats=40, seed=99)
    assert np.array_equal(a1, a2)


# -------------------------------------------------------- 与 risk-coverage 一致
def test_saving_is_positive_for_a_useful_ranker():
    """端到端一致性：排序优于随机时，节省量必须为正。

    这是初版缺陷的直接判据——方向反了会得到负的节省量，
    与同仓 `risk_coverage_curve` 显示的"risk < 随机基线"自相矛盾。
    """
    n = 2000
    # 构造一个"越不确定越容易错"的场景
    u = np.linspace(0, 1, n)
    rng = np.random.default_rng(3)
    err = (rng.random(n) < (0.05 + 0.6 * u)).astype(float)      # u 大 -> 错误概率高
    order = np.argsort(u, kind="stable")
    err_sorted = err[order]
    for t in (0.5, 0.8, 0.9):
        b_unc = budget_for_recovery(err_sorted, t)
        assert b_unc is not None
        saving = t - b_unc
        assert saving > 0, f"目标 {t} 的节省量应为正，得到 {saving:.4f}"
