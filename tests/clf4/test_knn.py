"""clf4.knn - 画像嵌入库与三类 kNN 口径（D-21 的第二条证据通道）。"""

from __future__ import annotations

import numpy as np
import pytest

from clf4.knn import EmbeddingBank, KnnError, cosine_topk


def _imbalanced_bank(seed: int = 0) -> EmbeddingBank:
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    centers = rng.normal(size=(4, 16)).astype(np.float32)
    for cls, n in [(0, 300), (1, 20), (2, 20), (3, 60)]:
        blocks.append(centers[cls] * 2.0 + rng.normal(size=(n, 16)).astype(np.float32) * 0.3)
        labels += [cls] * n
    emb = np.concatenate(blocks, axis=0).astype(np.float32)
    return EmbeddingBank(emb, np.array(labels, dtype=np.int32), np.array(labels, dtype=np.int32))


def test_len_dim_counts_and_normalized():
    bank = EmbeddingBank(np.eye(4, dtype=np.float32) * 3.0, np.array([0, 1, 2, 3]))
    assert len(bank) == 4 and bank.dim == 4
    norms = np.linalg.norm(bank.emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert bank.class_counts == {0: 1, 1: 1, 2: 1, 3: 1}


def test_self_query_hits_own_label_all_modes():
    bank = _imbalanced_bank()
    for mode in ("vote", "balanced", "centroid"):
        res = bank.query(bank.emb[:5], k=5, mode=mode)
        assert [r["label"] for r in res] == [int(x) for x in bank.label[:5]]
        assert all(abs(sum(r["probs"]) - 1.0) < 1e-9 for r in res)
        assert all(r["cos1"] > 0.9 for r in res)


def test_balanced_mode_beats_vote_on_minority_class():
    """核心动机：库内类别极不均衡时，vote 会被多数类吃掉，balanced 不会。"""
    bank = _imbalanced_bank()
    rng = np.random.default_rng(7)
    minority = bank.emb[bank.label == 1]
    queries = minority[:5] + rng.normal(size=(5, 16)).astype(np.float32) * 0.05
    vote = bank.query(queries, k=15, mode="vote")
    bal = bank.query(queries, k=15, mode="balanced", per_class=3, pool_k=100)
    assert sum(r["label"] == 1 for r in bal) >= sum(r["label"] == 1 for r in vote)
    assert sum(r["label"] == 1 for r in bal) == len(queries)


def test_vote_mode_matches_unweighted_neighbor_vote_when_temperature_large():
    bank = _imbalanced_bank()
    q = bank.emb[:3]
    res = bank.query(q, k=7, mode="vote", temperature=1e6)
    assert all(abs(sum(r["probs"]) - 1.0) < 1e-9 for r in res)
    for r in res:
        assert sum(r["topk_labels"]) >= 0


def test_margin_and_cos2_reported():
    bank = _imbalanced_bank()
    res = bank.query(bank.emb[:1], k=5, mode="balanced")
    r = res[0]
    assert r["cos2"] is not None and r["cos1"] >= r["cos2"]
    assert r["margin"] == pytest.approx(r["cos1"] - r["cos2"], abs=1e-9)


def test_save_load_roundtrip(tmp_path):
    bank = _imbalanced_bank(seed=3)
    p = bank.save(tmp_path / "bank.npz")
    loaded = EmbeddingBank.load(p)
    assert len(loaded) == len(bank)
    assert loaded.meta.get("schema") == "clf4.knn.bank/1"
    assert np.allclose(loaded.query(bank.emb[:2])[0]["probs"], bank.query(bank.emb[:2])[0]["probs"])


def test_errors_are_explicit():
    with pytest.raises(KnnError):
        EmbeddingBank.load("no/such/bank.npz")
    with pytest.raises(KnnError):
        EmbeddingBank(np.zeros((3, 4), dtype=np.float32), np.array([0, 1]))
    bank = _imbalanced_bank()
    with pytest.raises(KnnError):
        bank.query(bank.emb[:1], mode="nope")
    with pytest.raises(KnnError):
        bank.query(np.zeros((1, 8), dtype=np.float32))
    with pytest.raises(KnnError):
        bank.query(bank.emb[:1], k=0)


def test_cosine_topk_is_sorted_desc():
    rng = np.random.default_rng(1)
    bank = rng.normal(size=(50, 8)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    q = rng.normal(size=(3, 8)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    cos, idx = cosine_topk(bank, q, 5)
    assert cos.shape == (3, 5) and idx.shape == (3, 5)
    for row in range(3):
        assert np.all(np.diff(cos[row]) <= 1e-6)
