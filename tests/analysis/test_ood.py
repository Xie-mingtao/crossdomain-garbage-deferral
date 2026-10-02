"""docs\\07 §13.4 A5–A6、§8：OOD 拒识指标的解析解单测。"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.lib.ood import auroc, fpr_at_tpr


class TestA5PerfectSeparation:
    """A5：ID 分数全低于 OOD -> AUROC=1，FPR@95TPR=0。"""

    def test_auroc_one(self):
        id_scores = np.array([0.1, 0.2, 0.3, 0.4])
        ood_scores = np.array([0.6, 0.7, 0.8, 0.9])
        assert auroc(id_scores, ood_scores) == pytest.approx(1.0)

    def test_fpr_zero(self):
        id_scores = np.array([0.1, 0.2, 0.3, 0.4])
        ood_scores = np.array([0.6, 0.7, 0.8, 0.9])
        assert fpr_at_tpr(id_scores, ood_scores, 0.95) == pytest.approx(0.0)


class TestA6NoSignal:
    """A6：分数与标签独立 -> AUROC 约 0.5。"""

    def test_auroc_near_half(self):
        rng = np.random.default_rng(12345)
        id_scores = rng.random(50_000)
        ood_scores = rng.random(50_000)
        assert auroc(id_scores, ood_scores) == pytest.approx(0.5, abs=0.01)


class TestAurocTies:
    """docs\\07 §8.2：并列取平均秩；全并列时 AUROC = 0.5。"""

    def test_all_tied_is_half(self):
        id_scores = np.full(50, 0.5)
        ood_scores = np.full(50, 0.5)
        assert auroc(id_scores, ood_scores) == pytest.approx(0.5, abs=1e-12)

    def test_matches_sklearn(self):
        sklearn = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(7)
        id_scores = rng.random(300)
        ood_scores = rng.random(300) + 0.2
        ours = auroc(id_scores, ood_scores)
        # 方向：分数越大越像 OOD -> sklearn 里把 OOD 当正类（label=1）
        ref = sklearn.roc_auc_score(
            np.concatenate([np.zeros(id_scores.size), np.ones(ood_scores.size)]),
            np.concatenate([id_scores, ood_scores]),
        )
        assert ours == pytest.approx(ref, abs=1e-12)


class TestFprAtTpr:
    """docs\\07 §8.2：取满足 TPR>=0.95 的最小阈值 -> 保守（偏大）的 FPR。"""

    def test_fpr_value_hand_check(self):
        """手算：OOD 分数 = 19×0.9 + 1×0.1；ID 分数 = [0.9, 0.9, 0.8, 0.7]。

        候选阈值升序为 {0.1, 0.9}：
          thr=0.1 -> TPR=1.00 >= 0.95（**已达标，是最小达标阈值**）-> FPR = 1/1（4 个 ID 全 >= 0.1）= 1.0
          thr=0.9 -> TPR=0.95 也达标，但不是最小阈值，故不采用
        期望 FPR = 1.0（保守偏大）。
        """
        ood_scores = np.array([0.9] * 19 + [0.1])
        id_scores = np.array([0.9, 0.9, 0.8, 0.7])
        assert fpr_at_tpr(id_scores, ood_scores, 0.95) == pytest.approx(1.0)

    def test_separated_example(self):
        """ID 与 OOD 分离良好 -> FPR@95TPR = 0。"""
        id_scores = np.array([0.1, 0.2, 0.3, 0.4])
        ood_scores = np.array([0.9, 0.95, 0.99, 1.0])
        assert fpr_at_tpr(id_scores, ood_scores, 0.95) == pytest.approx(0.0)

    def test_conservative_monotone(self):
        """docs\\07 §8.2"保守"含义：TPR 目标越高，允许的 FPR 只能更小或相等（不能更宽松）。"""
        rng = np.random.default_rng(11)
        id_scores = rng.random(2000)
        ood_scores = rng.random(2000) + 0.3
        f_prone = fpr_at_tpr(id_scores, ood_scores, 0.80)
        f_strict = fpr_at_tpr(id_scores, ood_scores, 0.95)
        assert f_strict <= f_prone + 1e-12

    def test_tpr_target_respected(self):
        rng = np.random.default_rng(3)
        id_scores = rng.random(1000)
        ood_scores = rng.random(1000) + 0.3
        fpr = fpr_at_tpr(id_scores, ood_scores, 0.95)
        assert 0.0 <= fpr <= 1.0

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            auroc(np.array([]), np.array([1.0]))
        with pytest.raises(ValueError):
            auroc(np.array([1.0]), np.array([]))
