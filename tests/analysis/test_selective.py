"""docs\\07 13.4 A4-A6, A8: selective prediction analytic unit tests.

Oracle (erratum E-002, pending Codex confirmation)
--------------------------------------------------
`risk_coverage_curve` implements docs\\07 v1.1 6.1 literally:
    coverage = k/n (k = 1..n), risk = mean(err_descending[n-k:])   # the k most confident
Measured properties, all pinned by assertions below:
  * k = 1 keeps the single most confident sample; k = n keeps all, risk = err_all;
  * the curve is NOT guaranteed monotone (random fixtures show decreasing segments) - E-002;
  * A4 fixture AURC = 0.6145833; effective fixture (only error is the most uncertain) = 0.03125
    and is monotone there.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.lib.probs import mutual_information, predictive_entropy, rank_score, to_probs
from analysis.lib.selective import (
    aurc,
    auto_accuracy,
    coverage_for_accuracy,
    queue_error_curve,
    random_aurc,
    risk_at_coverage,
    risk_coverage_curve,
)


class TestA4AurcHandCalc:
    """A4: u=[0.9,0.8,0.7,0.6], correct=[1,1,1,0].

    Most confident order (u ascending): c[3]=wrong, c[2]=right, c[1]=right, c[0]=right
    -> risk = [1/1, 1/2, 1/3, 1/4]; AURC = 0.6145833
    """

    def test_curve_values(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([1.0, 1.0, 1.0, 0.0])
        cov, risk = risk_coverage_curve(u, c)
        assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
        assert np.allclose(risk, [1.0, 0.5, 1.0 / 3.0, 0.25])

    def test_aurc_value(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([1.0, 1.0, 1.0, 0.0])
        assert aurc(u, c) == pytest.approx(0.6145833333333334, abs=1e-12)

    def test_risk_at_full_coverage_equals_error_rate(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            n = 137
            correct = (rng.random(n) < 0.7).astype(float)
            u = rng.random(n)
            cov, risk = risk_coverage_curve(u, correct)
            assert cov[-1] == pytest.approx(1.0)
            assert risk[-1] == pytest.approx(1.0 - correct.mean(), abs=1e-12)

    def test_trapezoid_weights_sum_to_one(self):
        """6.2 trapezoid weights must sum to 1 so AURC shares err_all's scale."""
        rng = np.random.default_rng(2)
        u = rng.random(64)
        c = (rng.random(64) < 0.8).astype(float)
        cov, _ = risk_coverage_curve(u, c)
        w = np.empty(cov.size)
        w[0] = cov[0]
        w[1:] = (cov[1:] - cov[:-1]) / 2.0
        w[:-1] += (cov[1:] - cov[:-1]) / 2.0
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(w >= 0)

    def test_effective_ranking_is_monotone_and_beats_random(self):
        """Effective ranking (sole error is the most uncertain sample)."""
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 1.0, 1.0, 1.0])
        _, risk = risk_coverage_curve(u, c)
        assert np.all(np.diff(risk) >= -1e-12), "should be monotone for this fixture"
        a = aurc(u, c)
        assert a == pytest.approx(0.03125, abs=1e-15)
        assert a < random_aurc(c)

    def test_worst_ranking_worse_than_random(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([1.0, 1.0, 0.0, 0.0])
        a = aurc(u, c)
        assert a == pytest.approx(0.8541666666666666, abs=1e-12)
        assert a > random_aurc(c)

    def test_non_monotonicity_documented(self):
        """Pin E-002: random fixtures can produce decreasing segments (non-monotone)."""
        rng = np.random.default_rng(1)
        found = False
        for _ in range(20):
            n = 50
            c = (rng.random(n) < 0.7).astype(float)
            u = rng.random(n)
            _, risk = risk_coverage_curve(u, c)
            if np.any(np.diff(risk) < -1e-12):
                found = True
                break
        assert found, "expected a non-monotone sample; if gone, the implementation changed"

    def test_all_correct_gives_zero_aurc(self):
        assert aurc(np.array([0.9, 0.8, 0.7, 0.6]), np.ones(4)) == pytest.approx(0.0, abs=1e-15)

    def test_aurc_bounded(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            u = rng.random(200)
            c = (rng.random(200) < 0.7).astype(float)
            assert 0.0 <= aurc(u, c) <= 1.0

    def test_informative_score_beats_random(self):
        rng = np.random.default_rng(5)
        n = 3000
        correct = (rng.random(n) < 0.8).astype(float)
        u = (1.0 - correct) * 0.5 + rng.random(n) * 0.5
        assert aurc(u, correct) < random_aurc(correct)

    def test_uninformative_score_approx_random_baseline(self):
        rng = np.random.default_rng(2026)
        n = 4000
        correct = (rng.random(n) < 0.75).astype(float)
        assert aurc(rng.random(n), correct) == pytest.approx(random_aurc(correct), abs=0.02)


class TestSplitIdentity:
    """6.1 split identity: deferred errors + kept errors == total errors."""

    def test_identity_holds_for_all_k(self):
        rng = np.random.default_rng(3)
        n = 200
        correct = (rng.random(n) < 0.7).astype(float)
        u = rng.random(n)
        err_all = 1.0 - correct.mean()
        _, qerr = queue_error_curve(u, correct)
        cov, rkept = risk_coverage_curve(u, correct)
        for k in range(1, n):
            deferred_errors = k * qerr[k - 1]
            kept_n = n - k
            idx = int(np.argmin(np.abs(cov * n - kept_n)))
            assert deferred_errors + kept_n * rkept[idx] == pytest.approx(n * err_all, abs=1e-10)


class TestA8Ties:
    def test_all_correct_with_ties(self):
        u = np.array([0.5, 0.5, 0.5])
        c = np.array([1.0, 1.0, 1.0])
        cov, risk = risk_coverage_curve(u, c)
        assert np.allclose(risk, 0.0)
        assert cov[-1] == pytest.approx(1.0)

    def test_aurc_bounded_with_ties(self):
        u = np.array([0.7, 0.7, 0.2, 0.2])
        c = np.array([0.0, 0.0, 1.0, 1.0])
        assert 0.0 <= aurc(u, c) <= 1.0

    def test_queue_error_curve_is_prefix_mean(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 1.0, 1.0, 1.0])
        _, qerr = queue_error_curve(u, c)
        assert np.allclose(qerr, [1.0, 0.5, 1.0 / 3.0, 0.25])


class TestWorkPoints:
    def test_risk_at_coverage(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 1.0, 1.0, 1.0])
        assert risk_at_coverage(u, c, 0.5) == pytest.approx(0.0)
        assert risk_at_coverage(u, c, 1.0) == pytest.approx(0.25)

    def test_coverage_for_accuracy_returns_support_fields(self):
        """Contract v1.1: k_support / low_support are mandatory side outputs."""
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 1.0, 1.0, 1.0])
        out = coverage_for_accuracy(u, c, 1.0)
        assert out is not None
        assert out["coverage"] == pytest.approx(0.25)
        assert out["k_support"] == 1
        assert out["low_support"] is True
        assert out["accuracy"] == pytest.approx(1.0)

    def test_coverage_grows_with_target_relaxation(self):
        rng = np.random.default_rng(7)
        u = rng.random(500)
        c = (rng.random(500) < 0.85).astype(float)
        strict = coverage_for_accuracy(u, c, 0.95)
        loose = coverage_for_accuracy(u, c, 0.80)
        assert loose is not None and strict is not None
        assert loose["coverage"] <= strict["coverage"] + 1e-12

    def test_coverage_none_when_unreachable(self):
        """Unreachable target -> None (never 1.0)."""
        u = np.array([0.9, 0.8, 0.7, 0.6])
        assert coverage_for_accuracy(u, np.zeros(4), 0.95) is None


class TestBudget:
    def test_auto_accuracy_excludes_deferred(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 0.0, 1.0, 1.0])
        assert auto_accuracy(u, c, 0.5) == pytest.approx(1.0)

    def test_auto_accuracy_full_budget_is_nan(self):
        u = np.array([0.9, 0.8, 0.7, 0.6])
        c = np.array([0.0, 0.0, 1.0, 1.0])
        assert np.isnan(auto_accuracy(u, c, 1.0))


class TestRankScoreDirection:
    """3.2 rule 1: every method is normalised to "larger = more uncertain"."""

    def test_msp_is_one_minus_max_prob(self):
        p = np.array([[0.8, 0.2], [0.55, 0.45]])
        assert np.allclose(rank_score(p, "msp"), [0.2, 0.45])

    def test_pe_matches_manual(self):
        assert predictive_entropy(np.array([[0.5, 0.5]]))[0] == pytest.approx(np.log(2.0), rel=1e-12)

    def test_to_probs_rows_sum_to_one(self):
        logits = np.array([[[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
        assert np.allclose(to_probs(logits).sum(axis=-1), 1.0)

    def test_temperature_rejects_nonpositive(self):
        for bad in (0.0, -1.0):
            with pytest.raises(ValueError, match="temperature"):
                to_probs(np.zeros((1, 1, 3)), T=bad)


class TestMutualInformation:
    """3.2: ensemble criterion I = H(mean p) - mean H(p)."""

    def test_zero_when_members_identical(self):
        p = np.array([[[0.7, 0.3]], [[0.7, 0.3]]])
        assert mutual_information(p)[0] == pytest.approx(0.0, abs=1e-12)

    def test_positive_when_members_disagree(self):
        p = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
        assert mutual_information(p)[0] == pytest.approx(np.log(2.0), rel=1e-9)
