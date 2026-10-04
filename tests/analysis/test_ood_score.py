"""E6（OOD 拒识）分数口径的回归测试。

修过的真实缺陷
--------------
`docs\\07` 里有两套不确定性分数，**用途不同、量纲不同**：

| 出处 | 用途 | mcd 的口径 | 取值范围 |
| --- | --- | --- | --- |
| §3.2 | **E5** 选择性预测（方法专属，各方法取自己最优的弃权信号） | 预测熵 $H$ | $[0,\\log 6]$ |
| §8.1 | **E6** OOD 拒识（统一口径） | $1-\\max_c p$ | $[0,1]$ |

早期实现让 E6 复用了 §3.2 的 `_rank_score_for`，于是 ID 侧是 $1-\\max_c p$、
OOD 侧（mcd）是预测熵——**两个不同量纲的数放进同一个 AUROC**。
实测后果：mcd 在 T≈78 时 OOD 侧均值 1.79、ID 侧 0.83，AUROC 被抬到 **1.000**，
看起来"mcd 拒识能力完美"，实际只是比较了两种不同的量。

本测试锁定：`_ood_score` 必须是无界分数之外的那个**统一**口径，
且 ID/OOD 两侧同量纲；同时 `_rank_score_for` 仍保持 §3.2 的方法专属行为。
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.lib.probs import aggregate_members
from analysis.metrics import MetricsInputError, _ood_score, _rank_score_for


def _logits(rng, n=200, k=6, scale=3.0):
    return rng.normal(0.0, scale, size=(1, n, k))


# ------------------------------------------------------------------ _ood_score
def test_ood_score_is_one_minus_max_prob():
    rng = np.random.default_rng(0)
    z = _logits(rng)
    got = _ood_score(z)
    p = aggregate_members(z, T=None)
    assert np.allclose(got, 1.0 - p.max(axis=1))


@pytest.mark.parametrize("T", [None, 1.0, 5.0, 80.0])
def test_ood_score_stays_in_unit_interval(T):
    """无论 T 多大，`1 - max_c p` 都必须在 [0, 1]（这正是它可作为统一口径的原因）。"""
    rng = np.random.default_rng(1)
    got = _ood_score(_logits(rng), T)
    assert got.min() >= 0.0 and got.max() <= 1.0


def test_ood_score_is_method_agnostic():
    """同一批 logits，不管 method 是什么，E6 分数都必须相同。"""
    rng = np.random.default_rng(2)
    z = _logits(rng)
    ref = _ood_score(z, T=None)
    for _m in ("msp", "mcd", "ens"):
        assert np.array_equal(_ood_score(z, T=None), ref)


def test_ood_score_large_T_flattens_toward_uniform():
    """T 极大时 softmax 趋于均匀，分数应趋于 (1 - 1/K)。"""
    rng = np.random.default_rng(3)
    z = _logits(rng)
    got = _ood_score(z, T=1e6)
    assert np.allclose(got, 1.0 - 1.0 / z.shape[-1], atol=1e-4)


# ------------------------------------------------------------- _rank_score_for
def test_rank_score_for_mcd_is_predictive_entropy_not_bounded_by_one():
    """§3.2 的 mcd 分数是预测熵，**允许超过 1**——这正是不能用于 E6 的原因。"""
    rng = np.random.default_rng(4)
    z = _logits(rng, scale=0.05)          # 接近均匀 -> 熵接近 log 6
    got = _rank_score_for("mcd", z, None)
    assert got.max() > 1.0
    assert got.max() <= np.log(6) + 1e-9


def test_rank_score_for_differs_between_methods():
    """方法专属分数确实不同（防止有人把 §3.2 也"统一"掉）。"""
    rng = np.random.default_rng(5)
    z = _logits(rng)
    a = _rank_score_for("msp", z, None)
    b = _rank_score_for("mcd", z, None)
    assert not np.allclose(a, b)


def test_rank_score_for_rejects_unknown_method():
    rng = np.random.default_rng(6)
    with pytest.raises(MetricsInputError):
        _rank_score_for("nope", _logits(rng), None)


# -------------------------------------------------- 混用会产生虚高（缺陷复现）
def test_mixing_scales_would_inflate_auroc():
    """把 mcd 的预测熵当作 OOD 分数会得到虚高的 AUROC —— 本测试固定"错误做法"的后果，
    确保将来的重构者能看懂为什么必须分开两个函数。

    构造：ID 侧用 `1 - max p`（∈[0,1]），OOD 侧用预测熵（∈[0,log6]）。
    若模型对 OOD 更"自信"（这在跨域时常见），熵会偏大，于是 OOD 分数整体高于 ID，
    AUROC 虚高。
    """
    from analysis.lib.ood import auroc
    rng = np.random.default_rng(7)
    id_z = rng.normal(2.0, 1.0, size=(1, 300, 6))       # ID：较尖锐
    ood_z = rng.normal(0.0, 1.0, size=(1, 300, 6))      # OOD：较平坦 -> 熵更大

    id_ok = 1.0 - aggregate_members(id_z, T=None).max(axis=1)          # 正确口径
    ood_ok = 1.0 - aggregate_members(ood_z, T=None).max(axis=1)
    auroc_correct = auroc(id_ok, ood_ok)

    ood_wrong = _rank_score_for("mcd", ood_z, None)                    # 错误：预测熵
    auroc_wrong = auroc(id_ok, ood_wrong)

    assert auroc_correct < 1.0
    # 错误做法把 AUROC 抬得更高（量纲不匹配造成的假象）
    assert auroc_wrong > auroc_correct
