"""docs\\07 §13.4 A1–A3：校准类指标的解析解单测。

每个用例的期望值必须是**手算可得**的；公式推导写在注释里，便于评审逐行核对。
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.lib.calibration import brier, ece, mce, nll


class TestA1Perfect:
    """A1：全对且置信度恒为 1.0 -> ECE=NLL=Brier=0。"""

    def test_values(self):
        conf = np.ones(50)
        correct = np.ones(50)
        assert ece(conf, correct) == pytest.approx(0.0, abs=1e-12)
        assert mce(conf, correct) == pytest.approx(0.0, abs=1e-12)

    def test_nll_brier_perfect(self):
        # 50 样本 2 类，正确类概率为 1
        p = np.array([[1.0, 0.0]] * 50)
        y = np.zeros(50, dtype=np.int64)
        assert nll(p, y) == pytest.approx(0.0, abs=1e-12)
        assert brier(p, y) == pytest.approx(0.0, abs=1e-12)


class TestA2AllCorrectConf07:
    """A2：全对但置信度恒为 0.7 -> ECE=0.3，NLL=-log(0.7)，accuracy=1。"""

    def test_ece(self):
        conf = np.full(100, 0.7)
        correct = np.ones(100)
        # 单箱：acc=1.0, conf=0.7 -> |1.0-0.7| = 0.3
        assert ece(conf, correct) == pytest.approx(0.3, abs=1e-12)

    def test_nll(self):
        # 2 类：正确类概率 0.7
        p = np.tile(np.array([[0.7, 0.3]]), (100, 1))
        y = np.zeros(100, dtype=np.int64)
        assert nll(p, y) == pytest.approx(-np.log(0.7), rel=1e-12)

    def test_brier_sum_convention(self):
        # 求和式：(0.7-1)^2 + (0.3-0)^2 = 0.09 + 0.09 = 0.18，范围 [0,2]（docs\\07 §4.5 Q1）
        p = np.tile(np.array([[0.7, 0.3]]), (100, 1))
        y = np.zeros(100, dtype=np.int64)
        assert brier(p, y) == pytest.approx(0.18, abs=1e-12)


class TestA3TwoBinHandCalc:
    """A3：一半对且对的样本置信度 0.9、错的样本置信度 0.6。

    手算：两类各 60 个样本，落在等宽 15 箱的第 13 箱（[0.8,0.8667)）与第 9 箱（[0.5333,0.6]）。
    两箱均 >= 30 -> 不合箱。
      箱1: acc=1.0, conf=0.9 -> |0.1|
      箱2: acc=0.0, conf=0.6 -> |0.6|
      ECE = 0.5*0.1 + 0.5*0.6 = 0.35
    """

    def test_ece_additive(self):
        conf = np.concatenate([np.full(60, 0.9), np.full(60, 0.6)])
        correct = np.concatenate([np.ones(60), np.zeros(60)])
        assert ece(conf, correct) == pytest.approx(0.35, abs=1e-12)

    def test_mce_is_max_gap(self):
        conf = np.concatenate([np.full(60, 0.9), np.full(60, 0.6)])
        correct = np.concatenate([np.ones(60), np.zeros(60)])
        assert mce(conf, correct) == pytest.approx(0.6, abs=1e-12)


class TestA3bMergeRule:
    """A3b：合箱规则的**非加性**行为，防止读者误以为 ECE 可随意"分箱相加"。"""

    def test_single_merged_bin(self):
        # 4 个样本：conf=0.9 两个（原始箱 13）全对，conf=0.6 两个（原始箱 9）全错。
        # 两块各 2 个 < 30 -> 依据 docs\\07 §4.1 合并为 1 块。
        #   块边界 = [0.6, 0.9333]（下边界取较小侧块的 edges[9]）；空箱不并进来，边界仍正确
        #   acc = 2/4 = 0.5, conf = (0.9+0.9+0.6+0.6)/4 = 0.75
        #   ECE = |0.5 - 0.75| = 0.25   （注意：不是 0.4，也不是两箱相加的 0.35）
        conf = np.array([0.9, 0.9, 0.6, 0.6])
        correct = np.array([1.0, 1.0, 0.0, 0.0])
        val, info = ece(conf, correct, return_info=True)
        assert val == pytest.approx(0.25, abs=1e-12)
        assert info.n_bins_used == 1
        assert info.counts.sum() == 4
        assert info.edges[0] == pytest.approx(0.6, abs=1e-12)
        assert info.edges[-1] == pytest.approx(0.9333333333333333, abs=1e-12)

    def test_no_merge_when_disabled(self):
        conf = np.array([0.9, 0.9, 0.6, 0.6])
        correct = np.array([1.0, 1.0, 0.0, 0.0])
        # merge_small=False 时不合箱 -> 两箱各 2 个 -> (0.5*0.1)+(0.5*0.6)=0.35
        assert ece(conf, correct, merge_small=False) == pytest.approx(0.35, abs=1e-12)


class TestEmptyBinsPreserved:
    """docs\\07 §4.1（Codex 冻结修订）：15 等宽下前两箱必空，须如实保留在 bin_edges/bin_counts。"""

    def test_first_two_bins_empty_but_present(self):
        conf = np.full(120, 0.85)
        correct = np.ones(120)
        _, info = ece(conf, correct, return_info=True)
        meta = info.to_meta()
        assert meta["bin_counts"][0] == 0, "第 1 箱（[0,1/15)）必然为空"
        assert meta["bin_counts"][1] == 0, "第 2 箱（[1/15,2/15)）必然为空"
        assert sum(meta["bin_counts"]) == 120
        assert len(meta["bin_edges"]) == meta["n_bins_used"] + 1


class TestEdgeCases:
    def test_empty_input_returns_nan(self):
        assert np.isnan(ece(np.array([]), np.array([])))

    def test_ood_labels_rejected(self):
        """docs\\07 §11.2：OOD 样本不得进入校准/精度类指标。"""
        p = np.tile(np.array([[0.6, 0.4]]), (3, 1))
        y = np.array([0, 1, -1], dtype=np.int64)  # 含 OOD
        with pytest.raises(ValueError, match="OOD"):
            nll(p, y)
        with pytest.raises(ValueError, match="OOD"):
            brier(p, y)
