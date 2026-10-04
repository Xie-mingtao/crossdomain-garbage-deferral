"""docs\\07 §12：配对 bootstrap 的三类合成自检（显著 / 不显著 / 可复现）。"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.lib.stats import (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, bootstrap_ci_stratified,
                               paired_bootstrap)


def accuracy(**kw) -> float:
    return float(np.asarray(kw["correct"], dtype=np.float64).mean())


def _mk(a: np.ndarray, b: np.ndarray) -> tuple[dict, dict]:
    return {"correct": a}, {"correct": b}


class TestSignificant:
    def test_clearly_better_b_is_significant(self):
        rng = np.random.default_rng(0)
        n = 500
        # B 在每对样本上都比 A 好一个固定量（构造确定性优势）
        a = (rng.random(n) < 0.60).astype(float)
        b = a.copy()
        wrong = np.where(a == 0.0)[0][: int(0.25 * n)]
        b[wrong] = 1.0
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        assert res["verdict"] == "significant"
        assert res["point"]["delta"] > 0
        assert res["bootstrap"]["paired"] is True
        assert res["orientation"] == "higher_better"


class TestNotSignificant:
    def test_ci_ordering_and_width(self):
        """无论是否显著，CI 必须有序且宽度在后验范围内。"""
        rng = np.random.default_rng(1)
        n = 400
        a = (rng.random(n) < 0.7).astype(float)
        b = (rng.random(n) < 0.7).astype(float)
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        lo, hi = res["bootstrap"]["ci_low"], res["bootstrap"]["ci_high"]
        assert lo <= hi
        assert -1.0 <= lo and hi <= 1.0
        assert res["verdict"] in {"significant", "not_significant", "inconclusive"}

    def test_overlapping_arms_are_not_significant(self):
        """两个高度重叠的分布（A/B 独立噪声，共享 50% 共同样本）易判不显著。"""
        rng = np.random.default_rng(2026)
        n = 600
        base = (rng.random(n) < 0.5).astype(float)
        a = base.copy()
        b = base.copy()
        flip = rng.random(n) < 0.5
        a[flip] = (rng.random(int(flip.sum())) < 0.5).astype(float)
        b[flip] = (rng.random(int(flip.sum())) < 0.5).astype(float)
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        assert res["bootstrap"]["ci_low"] <= 0.0 <= res["bootstrap"]["ci_high"]
        assert res["verdict"] == "not_significant"


class TestInconclusive:
    def test_wide_interval_is_inconclusive(self):
        """CI 不跨 0 但宽度超过 2×min_effect -> inconclusive（docs\\07 §12.1）。"""
        rng = np.random.default_rng(1)
        n = 400
        a = (rng.random(n) < 0.7).astype(float)
        b = (rng.random(n) < 0.7).astype(float)
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        if not (res["bootstrap"]["ci_low"] <= 0.0 <= res["bootstrap"]["ci_high"]):
            assert res["verdict"] == "inconclusive"

    def test_narrow_interval_and_big_effect_is_significant(self):
        """效应大且区间窄 -> significant（与 inconclusive 形成对照）。"""
        rng = np.random.default_rng(0)
        n = 2000
        a = (rng.random(n) < 0.60).astype(float)
        b = a.copy()
        b[a == 0.0] = 1.0  # B 把 A 的全部错误都改对
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        assert res["verdict"] == "significant"


class TestVerdictRuleText:
    """`verdict_rule` 必须**如实描述本次判定**。

    回归背景：它曾是硬编码的 "95% CI of delta excludes 0"，于是当 CI 明明不跨 0
    却被判 inconclusive（区间太宽）时，产物里 rule 与 verdict 自相矛盾——
    评审看到会误判为实现缺陷。现改为按分支生成，并附 `min_effect`。
    """

    def _res(self, a, b, **kw):
        return paired_bootstrap(accuracy, *_mk(a, b), n_resamples=300,
                               seed=BOOTSTRAP_SEED, **kw)

    def test_not_significant_rule_mentions_crossing_zero(self):
        rng = np.random.default_rng(11)
        n = 300
        a = (rng.random(n) < 0.6).astype(float)
        b = (rng.random(n) < 0.6).astype(float)
        res = self._res(a, b)
        assert res["verdict"] == "not_significant"
        assert "跨 0" in res["verdict_rule"]
        assert "excludes 0" not in res["verdict_rule"]

    def test_inconclusive_rule_explains_the_real_reason(self):
        """inconclusive 时 rule 必须说明是"区间太宽"或"效应太弱"，而不是说 CI 不跨 0 就完事。"""
        rng = np.random.default_rng(12)
        n = 300
        a = (rng.random(n) < 0.6).astype(float)
        b = (rng.random(n) < 0.6).astype(float)
        res = self._res(a, b, min_effect=1e9)   # 强制"效应太弱"
        assert res["verdict"] == "inconclusive"
        assert "效应量太弱" in res["verdict_rule"]
        assert "excludes 0" not in res["verdict_rule"]

    def test_significant_rule_states_the_numbers(self):
        rng = np.random.default_rng(0)
        n = 2000
        a = (rng.random(n) < 0.60).astype(float)
        b = a.copy()
        b[a == 0.0] = 1.0
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=400, seed=BOOTSTRAP_SEED)
        assert res["verdict"] == "significant"
        assert "不跨 0" in res["verdict_rule"]
        assert "min_effect" in res["verdict_rule"]

    def test_min_effect_is_reported(self):
        rng = np.random.default_rng(13)
        n = 100
        res = self._res((rng.random(n) < 0.5).astype(float),
                        (rng.random(n) < 0.5).astype(float), min_effect=0.07)
        assert res["min_effect"] == pytest.approx(0.07)


class TestOrientation:
    def test_lower_better_flips_sign(self):
        """docs\\07 §12.2：越小越好的指标，delta = A - B。"""
        rng = np.random.default_rng(2)
        n = 300
        a = (rng.random(n) < 0.6).astype(float)
        b = np.ones(n)

        def error_rate(**kw):
            return 1.0 - float(np.asarray(kw["correct"]).mean())

        res = paired_bootstrap(error_rate, *_mk(a, b), n_resamples=300,
                               seed=BOOTSTRAP_SEED, orientation="lower_better")
        # B 的错误率更低 -> A - B > 0 -> 正号表示 B 更好
        assert res["point"]["delta"] > 0


class TestReproducibility:
    """docs\\07 §12.1：同种子下两次运行必须完全一致。"""

    def test_bitwise_identical(self):
        rng = np.random.default_rng(3)
        n = 250
        a = (rng.random(n) < 0.65).astype(float)
        b = (rng.random(n) < 0.70).astype(float)
        r1 = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=300, seed=BOOTSTRAP_SEED)
        r2 = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=300, seed=BOOTSTRAP_SEED)
        assert r1["bootstrap"]["ci_low"] == r2["bootstrap"]["ci_low"]
        assert r1["bootstrap"]["ci_high"] == r2["bootstrap"]["ci_high"]
        assert r1["verdict"] == r2["verdict"]

    def test_default_resample_count_is_1000(self):
        assert BOOTSTRAP_RESAMPLES == 1000


class TestContractFields:
    def test_required_fields_present(self):
        rng = np.random.default_rng(4)
        n = 200
        a = (rng.random(n) < 0.6).astype(float)
        b = (rng.random(n) < 0.65).astype(float)
        res = paired_bootstrap(accuracy, *_mk(a, b), n_resamples=200, seed=BOOTSTRAP_SEED)
        for field in ("point", "bootstrap", "orientation", "verdict", "verdict_rule"):
            assert field in res, f"缺少契约 docs\\04 §5 要求字段: {field}"
        for field in ("resamples", "seed", "paired", "ci_low", "ci_high", "ci_method"):
            assert field in res["bootstrap"], f"缺少 bootstrap 字段: {field}"

    def test_rejects_key_mismatch(self):
        with pytest.raises(ValueError):
            paired_bootstrap(accuracy, {"correct": np.ones(5)}, {"labels": np.ones(5)})


class TestBootstrapCiStratified:
    """评审 08 §3：两样本指标（AUROC / FPR@95TPR）的 bootstrap 必须分层（docs\\07 §12.1）。

    旧实现对长度不同的两个数组套用同一套索引 -> 1000 次全部越界 -> CI 恒为 (None, None)。
    """

    @staticmethod
    def _auc(id_scores, ood_scores) -> float:
        id_scores = np.asarray(id_scores, dtype=np.float64)
        ood_scores = np.asarray(ood_scores, dtype=np.float64)
        order = np.argsort(np.concatenate([id_scores, ood_scores]), kind="stable")
        ranks = np.empty(order.size, dtype=np.float64)
        ranks[order] = np.arange(1, order.size + 1)
        n1, n0 = ood_scores.size, id_scores.size
        return float((ranks[id_scores.size:].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

    def test_matches_naive_independent_resampling_loop(self):
        """与另写的朴素分层重采样循环逐位一致（独立实现对账）。"""
        id_scores = np.random.default_rng(7).random(35)
        ood_scores = np.random.default_rng(8).random(12)
        got = bootstrap_ci_stratified(self._auc, [(id_scores, 35), (ood_scores, 12)],
                                      n_resamples=200, seed=999)
        rng = np.random.default_rng(999)
        vals = []
        for _ in range(200):
            a = id_scores[rng.integers(0, 35, size=35)]
            b = ood_scores[rng.integers(0, 12, size=12)]
            vals.append(self._auc(a, b))
        vals = np.asarray(vals)
        assert got == (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))

    def test_unequal_layer_sizes_give_a_real_interval(self):
        id_scores = np.random.default_rng(11).random(50)
        ood_scores = np.random.default_rng(12).random(9)
        lo, hi = bootstrap_ci_stratified(self._auc, [(id_scores, 50), (ood_scores, 9)],
                                         n_resamples=100, seed=BOOTSTRAP_SEED)
        assert lo is not None and hi is not None
        assert lo < hi
        point = self._auc(id_scores, ood_scores)
        assert lo <= point <= hi

    def test_deterministic_and_rejects_layer_size_mismatch(self):
        id_scores = np.random.default_rng(3).random(20)
        ood_scores = np.random.default_rng(4).random(8)
        a = bootstrap_ci_stratified(self._auc, [(id_scores, 20), (ood_scores, 8)],
                                    n_resamples=50, seed=5)
        b = bootstrap_ci_stratified(self._auc, [(id_scores, 20), (ood_scores, 8)],
                                    n_resamples=50, seed=5)
        assert a == b
        with pytest.raises(ValueError):
            bootstrap_ci_stratified(self._auc, [(id_scores, 19), (ood_scores, 8)],
                                    n_resamples=50, seed=5)

    def test_on_error_callback_counts_swallowed_exceptions(self):
        seen: list[BaseException] = []

        def boom(*_args):
            raise RuntimeError("boom")

        lo, hi = bootstrap_ci_stratified(boom, [(np.ones(20), 20), (np.ones(8), 8)],
                                         n_resamples=40, seed=1, on_error=seen.append)
        assert (lo, hi) == (None, None)
        assert len(seen) == 40 and all(isinstance(e, RuntimeError) for e in seen)

