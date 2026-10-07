# -*- coding: utf-8 -*-
"""tests/app4: D-45 CLIP-embedding kNN channel (retrieval side of the open vocabulary).

Why this must be tested
-----------------------
``clip_predict`` degrades to ``None`` on *any* failure and ``_load_clip_bank``
degrades to ``None`` on a missing/corrupt bank. Both are deliberate, but they mean a
config typo (key name, bank path, view-set mismatch) fails **silently**: the channel
simply disappears from the payload and nothing raises. These tests pin the observable
behaviour so "silently gone" is a test failure, not a surprise.

The view-set rule is the subtle one: the bank stores vectors encoded with the view
set used at build time (``tools/clip_bank.py``), so the *query* must be encoded with
the same views. ``clip_knn_views`` is therefore independent of ``clip_views``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.app4._helpers4 import EMBED_DIM, app_config, c4_config, jpg, tiny_onnx_logits_emb


# --------------------------------------------------------------- ClipBank unit
def _onehot_bank(n_cls: int = 4):
    from clf4.clip_bank import ClipBank
    return ClipBank(np.eye(n_cls, dtype=np.float32), np.arange(n_cls, dtype=np.int64))


def test_knn_probs_high_beta_behaves_as_one_nn():
    from clf4.clip_bank import knn_probs
    q = np.asarray([[0.9, 0.1, 0.0, 0.0]], dtype=np.float64)
    p = knn_probs(np.eye(4, dtype=np.float32), np.arange(4), q, k=4, beta=200.0)
    assert p.shape == (1, 4)
    assert p.sum() == pytest.approx(1.0)
    assert int(np.argmax(p[0])) == 0
    assert p[0, 0] > 0.99


def test_knn_probs_low_beta_is_a_flat_vote():
    from clf4.clip_bank import knn_probs
    q = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    p = knn_probs(np.eye(4, dtype=np.float32), np.arange(4), q, k=4, beta=0.0)
    assert np.allclose(p[0], 0.25)


def test_knn_probs_rejects_empty_bank_and_dim_mismatch():
    from clf4.clip_bank import ClipBankError, knn_probs
    with pytest.raises(ClipBankError):
        knn_probs(np.zeros((0, 4)), np.zeros(0), np.zeros((1, 4)))
    with pytest.raises(ClipBankError):
        knn_probs(np.eye(4), np.arange(4), np.zeros((1, 3)))


def test_clip_bank_probs_applies_bias_and_guards_shape():
    from clf4.clip_bank import ClipBankError
    bank = _onehot_bank()
    q = np.asarray([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
    base = bank.probs(q, k=4, beta=20.0)
    assert int(np.argmax(base[0])) == 0
    shifted = bank.probs(q, k=4, beta=20.0, bias=np.asarray([0.0, 40.0, 0.0, 0.0]))
    assert int(np.argmax(shifted[0])) == 1
    with pytest.raises(ClipBankError):
        bank.probs(q, bias=np.zeros(3))


def test_clip_bank_save_load_roundtrip_and_missing(tmp_path):
    from clf4.clip_bank import ClipBank, ClipBankError
    bank = _onehot_bank()
    p = bank.save(tmp_path / "b.npz")
    assert p.is_file()
    got = ClipBank.load(p)
    assert len(got) == 4 and got.dim == 4
    assert np.allclose(got.emb, bank.emb)
    assert list(got.label) == [0, 1, 2, 3]
    assert got.class_counts() == {0: 1, 1: 1, 2: 1, 3: 1}
    with pytest.raises(ClipBankError):
        ClipBank.load(tmp_path / "missing.npz")


def test_clip_bank_rejects_length_mismatch():
    from clf4.clip_bank import ClipBank, ClipBankError
    with pytest.raises(ClipBankError):
        ClipBank(np.eye(4), np.zeros(3))


# --------------------------------------------------------------- service level
class _FakeClip:
    """Fake CLIP: fixed zero-shot logits, plus a distinguishable bank embedding."""

    def __init__(self, logits=(0.0, 0.0, 0.0, 0.0)):
        self.logits = np.asarray(logits, dtype=np.float64)
        self.emb = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.knn_emb = np.asarray([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
        self.calls = []

    def predict(self, img, topk: int = 5):
        self.calls.append(("predict", topk))
        return self._out(self.emb)

    def predict_views(self, img, views=None, topk: int = 5):
        views = tuple(views or ())
        self.calls.append(("predict_views", views, topk))
        return self._out(self.knn_emb if "center_flip" in views else self.emb)

    def _out(self, emb):
        return {"class_logits": self.logits, "probs": np.array([0.25] * 4),
                "label": 0, "conf": 0.25, "obj_top": [], "obj_cos": 0.31,
                "obj_best_key": "steel_bowl", "obj_best_zh": "stainless bowl",
                "image_emb": emb}


def _patch_clip(monkeypatch, fake):
    import app.clip4 as m
    monkeypatch.setattr(m, "get_clip", lambda *a, **k: fake)
    m.reset_singletons()
    return m


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4clipknn")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


def _svc(tmp_path, onnx4, bank_path, **over):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    over.setdefault("evidence_fusion", True)
    over.setdefault("tau_conf", 0.0)
    over.setdefault("tau_entropy", 99.0)
    over.setdefault("knn_bank", str(tmp_path / "no-bank.npz"))
    over.setdefault("clip_enabled", True)
    over.setdefault("clip_weights", "w.pt")
    over.setdefault("clip_views", "center")
    over.setdefault("clip_knn_enabled", True)
    over.setdefault("clip_knn_bank", str(bank_path))
    over.setdefault("clip_knn_views", "center,center_flip")
    over.setdefault("clip_knn_k", 4)
    over.setdefault("fuse_w_clip", 0.0)
    over.setdefault("fuse_w_clipknn", 0.25)
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image)


def _bank_file(tmp_path):
    return _onehot_bank().save(tmp_path / "cb.npz")


def test_service_exposes_clipknn_channel(tmp_path, onnx4, monkeypatch):
    fake = _FakeClip()
    _patch_clip(monkeypatch, fake)
    svc = _svc(tmp_path, onnx4, _bank_file(tmp_path))
    ev = svc.classify(jpg((200, 60, 60)))["evidence"]
    assert ev is not None
    assert "clipknn" in ev["channels"]
    blk = ev["clipknn"]
    assert blk["label"] == 0 and blk["bank_size"] == 4
    assert blk["views"] == ["center", "center_flip"]
    assert blk["weight"] == pytest.approx(0.25)
    # the zero-shot channel keeps its own view set: the two are decoupled
    assert ev["clip"]["views"] == ["center"]
    # the bank query really used the bank view set
    assert ("predict_views", ("center", "center_flip"), 1) in fake.calls


def test_clipknn_reported_even_at_zero_weight(tmp_path, onnx4, monkeypatch):
    _patch_clip(monkeypatch, _FakeClip())
    svc = _svc(tmp_path, onnx4, _bank_file(tmp_path), fuse_w_clip=0.5, fuse_w_clipknn=0.0)
    ev = svc.classify(jpg((190, 60, 60)))["evidence"]
    assert ev["clipknn"]["label"] == 0          # payload still reports it
    assert "clipknn" not in ev["channels"]      # but it does not vote


def test_clipknn_disabled_is_absent(tmp_path, onnx4, monkeypatch):
    _patch_clip(monkeypatch, _FakeClip())
    svc = _svc(tmp_path, onnx4, _bank_file(tmp_path), clip_knn_enabled=False)
    out = svc.classify(jpg((180, 60, 60)))
    assert out["evidence"] is None or out["evidence"].get("clipknn") is None


def test_missing_clip_bank_degrades_silently(tmp_path, onnx4, monkeypatch):
    _patch_clip(monkeypatch, _FakeClip())
    svc = _svc(tmp_path, onnx4, tmp_path / "nope.npz")
    out = svc.classify(jpg((170, 60, 60)))
    assert out["evidence"] is None or out["evidence"].get("clipknn") is None
    assert svc.clip_bank_error          # ... but the reason is observable


def test_clipknn_bias_file_shifts_the_vote(tmp_path, onnx4, monkeypatch):
    bias = tmp_path / "b.json"
    bias.write_text(json.dumps({"bias": [0.0, 40.0, 0.0, 0.0]}), encoding="utf-8")
    _patch_clip(monkeypatch, _FakeClip())
    svc = _svc(tmp_path, onnx4, _bank_file(tmp_path), clip_knn_bias=str(bias))
    ev = svc.classify(jpg((160, 60, 60)))["evidence"]
    assert ev["clipknn"]["label"] == 1
    assert ev["clipknn"]["bias_applied"] is True


def test_object_hint_and_novelty_stay_independent_of_fusion_weight(
        tmp_path, onnx4, monkeypatch):
    """D-42 invariant: clip weight 0 must not remove the open-vocabulary ability."""
    _patch_clip(monkeypatch, _FakeClip())
    svc = _svc(tmp_path, onnx4, _bank_file(tmp_path), fuse_w_clip=0.0)
    ev = svc.classify(jpg((150, 60, 60)))["evidence"]
    assert ev["clip"] is not None and ev["clip"]["weight"] == pytest.approx(0.0)
    assert ev["clip"]["obj_best_key"] == "steel_bowl"


def _write_cfg(tmp_path, c4, name="a.yaml"):
    import yaml
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(app_config(tmp_path, c4), allow_unicode=True),
                 encoding="utf-8")
    return p


def test_clip_knn_views_validation(tmp_path):
    from app.serve import ConfigError, load_app_config
    ok = c4_config(tmp_path / "ok", tmp_path / "x.onnx", clip_enabled=True,
                   clip_knn_enabled=True, clip_knn_views="center,center_flip")
    load_app_config(str(_write_cfg(tmp_path / "o", ok)))
    bad = c4_config(tmp_path / "bad", tmp_path / "x.onnx", clip_enabled=True,
                    clip_knn_enabled=True, clip_knn_views="center,bogus")
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "b", bad)))


def test_fuse_w_clipknn_negative_rejected(tmp_path):
    from app.serve import ConfigError, load_app_config
    bad = c4_config(tmp_path / "f", tmp_path / "x.onnx", fuse_w_clipknn=-1.0)
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "f2", bad)))


def test_clip_knn_k_zero_falls_back_and_negative_is_rejected(tmp_path):
    """0 is "unset" -> default 20 (same ``x or default`` reading as clip_topk);
    only a negative k is illegal. Pin both halves so the reading cannot drift."""
    from app.serve import ConfigError, load_app_config
    zero = c4_config(tmp_path / "k0", tmp_path / "x.onnx", clip_knn_enabled=True,
                     clip_knn_k=0)
    assert load_app_config(str(_write_cfg(tmp_path / "k0w", zero)))["classifier4"][
        "clip_knn_k"] == 20
    bad = c4_config(tmp_path / "k1", tmp_path / "x.onnx", clip_knn_enabled=True,
                    clip_knn_k=-2)
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "k1w", bad)))


def test_clip_knn_beta_must_be_positive(tmp_path):
    from app.serve import ConfigError, load_app_config
    bad = c4_config(tmp_path / "b1", tmp_path / "x.onnx", clip_knn_enabled=True,
                    clip_knn_beta=-1.0)
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "b1w", bad)))


# ------------------------------------------------- D-49 review -> CLIP kNN bank
def _svc_review(tmp_path, onnx4, monkeypatch, **over):
    _patch_clip(monkeypatch, _FakeClip())
    return _svc(tmp_path, onnx4, _bank_file(tmp_path), **over)


def test_review_clip_embedding_joins_the_clip_bank(tmp_path, onnx4, monkeypatch):
    """D-49：人工确认的 CLIP 向量必须立刻进入 CLIP 检索通道并改变投票。"""
    svc = _svc_review(tmp_path, onnx4, monkeypatch)
    out = svc.classify(jpg((210, 60, 60)))
    assert out["evidence"]["clipknn"]["bank_size"] == 4
    assert out["evidence"]["clipknn"]["review_bank_size"] == 0

    sha1 = out["sha1"]
    svc.store.record_classification(sha1, decision="unknown",
                                    clip_embedding=[0.9, 0.1, 0.0, 0.0],
                                    clip_views="center,center_flip")
    res = svc.store.submit_review(sha1, 2)
    assert res["n_clip_prototypes"] == 1
    assert svc.store.clip_proto_path.is_file()

    ev = svc.classify(jpg((211, 60, 60)))["evidence"]
    assert ev["clipknn"]["review_bank_size"] == 1
    assert ev["clipknn"]["bank_size"] == 5
    # the human vector is identical to the query -> it must take the top-1 slot
    assert ev["clipknn"]["label"] == 2


def test_review_clip_bank_is_idempotent_per_sha1(tmp_path, onnx4, monkeypatch):
    svc = _svc_review(tmp_path, onnx4, monkeypatch)
    sha1 = svc.classify(jpg((214, 60, 60)))["sha1"]
    svc.store.record_classification(sha1, decision="unknown",
                                    clip_embedding=[0.9, 0.1, 0.0, 0.0])
    svc.store.submit_review(sha1, 1)
    svc.store.submit_review(sha1, 3)          # same sha1 -> update, not insert
    emb, labels, sha1s = svc.store.reviewed_clip_embeddings()
    assert emb.shape[0] == 1 and sha1s == [sha1]
    assert int(labels[0]) == 3


def test_review_clip_bank_dim_mismatch_is_ignored(tmp_path, onnx4, monkeypatch):
    """宽度与训练库不一致的 CLIP 原型库必须被忽略，且原因可观察。"""
    svc = _svc_review(tmp_path, onnx4, monkeypatch)
    p = svc.store.clip_proto_path
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, emb=np.eye(3, dtype=np.float32),
                        labels=np.array([0, 1, 2]), dim=3)
    ev = svc.classify(jpg((215, 60, 60)))["evidence"]
    assert ev["clipknn"]["review_bank_size"] == 0
    assert ev["clipknn"]["bank_size"] == 4
    assert svc.review_clip_bank_error


def test_review_without_clip_vector_leaves_no_stale_file(tmp_path, onnx4, monkeypatch):
    """没有 CLIP 向量的确认不能留下过期库（否则会用错空间的向量投票）。"""
    svc = _svc_review(tmp_path, onnx4, monkeypatch)
    p = svc.store.clip_proto_path
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, emb=np.eye(4, dtype=np.float32),
                        labels=np.arange(4), dim=4)
    sha1 = "deadbeef" * 5                    # never classified -> really no CLIP vector
    svc.store.record_classification(sha1, decision="unknown")     # no clip vector
    res = svc.store.submit_review(sha1, 0)
    assert res["n_clip_prototypes"] == 0
    assert not p.is_file()
    ev = svc.classify(jpg((217, 60, 60)))["evidence"]
    assert ev["clipknn"]["review_bank_size"] == 0


def test_reviewed_clip_embeddings_keeps_only_the_modal_width(tmp_path):
    """换过 CLIP 骨干时，少数宽度的旧向量必须被剔除而不是混库。"""
    from app.review_store import ReviewStore
    store = ReviewStore(tmp_path / "rev", embed_dim=1536)
    for sha, dim in (("aa", 512), ("bb", 3), ("cc", 512)):
        store.record_classification(sha, decision="unknown",
                                    clip_embedding=np.zeros(dim, dtype=np.float32))
        store.submit_review(sha, 1)
    emb, labels, sha1s = store.reviewed_clip_embeddings()
    assert emb.shape == (2, 512)
    assert sha1s == ["aa", "cc"] and list(labels) == [1, 1]
    assert store.reviewed_clip_embeddings(dim=3)[0].shape == (1, 3)
