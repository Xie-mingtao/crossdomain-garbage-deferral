"""T-A2 判别性开放集 holdout 的纯数值单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from tools.novelty_holdout import auroc, bootstrap_ci, select_threshold, summarize_scores
from tools import novelty_holdout


def test_auroc_perfect_and_reversed():
    assert auroc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 0.0


def test_auroc_ties_count_half():
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_select_threshold_respects_false_reject_budget():
    known = np.arange(100, dtype=np.float64)
    tau = select_threshold(known, false_reject_max=0.03)
    assert tau == 3.0
    assert np.mean(known < tau) == 0.03


def test_summarize_perfect_separation():
    known = np.linspace(0.7, 0.9, 200)
    out = summarize_scores(known, {"real": np.linspace(0.1, 0.4, 70)},
                           false_reject_max=0.03)
    assert out["groups"]["real"]["reject_rate"] == 1.0
    assert out["groups"]["real"]["auroc"] == 1.0
    assert out["groups"]["real"]["cos_p05"] <= out["groups"]["real"]["cos_p95"]
    assert out["known_false_reject"] <= 0.03


def test_summarize_rejects_invalid_budget():
    with pytest.raises(ValueError):
        select_threshold([0.5], false_reject_max=1.0)


def test_bootstrap_ci_is_deterministic_and_brackets_estimates():
    pos = np.linspace(0.1, 0.4, 30)
    neg = np.linspace(0.5, 0.9, 100)
    tau = 0.5
    a = bootstrap_ci(pos, neg, tau, n_boot=100, seed=7)
    b = bootstrap_ci(pos, neg, tau, n_boot=100, seed=7)
    assert a == b
    assert a["reject_rate"] == [1.0, 1.0]
    assert a["auroc"][0] <= 1.0 <= a["auroc"][1]


def test_evaluate_model_ood_slices_do_not_overlap_known(monkeypatch):
    """回归：OOD 组必须从 ref+known 之后开始，不能把已知集当成 OOD。"""
    calls = {}

    def fake_embed(onnx, paths, **kwargs):
        calls["paths"] = list(paths)
        emb = np.arange(len(paths) * 4, dtype=np.float32).reshape(len(paths), 4)
        return {"emb": emb, "logits": np.zeros((len(paths), 4), dtype=np.float32)}

    monkeypatch.setattr("tools.novelty_bank.embed_images", fake_embed)
    out = novelty_holdout.evaluate_model(
        "dummy.onnx", ["r0", "r1"], ["k0", "k1", "k2"], {"ood": ["o0", "o1"]},
        pca_dim=2, progress=False)
    assert out["known_cos"].shape == (3,)
    assert out["ood_cos"]["ood"].shape == (2,)
    assert calls["paths"][2:5] == ["k0", "k1", "k2"]
    assert calls["paths"][5:] == ["o0", "o1"]
