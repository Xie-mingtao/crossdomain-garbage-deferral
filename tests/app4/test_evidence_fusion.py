"""tests/app4：D-21 多证据融合（四分类头 + 12 细类头映射 + 嵌入 kNN）。

覆盖：
- evidence_fusion 默认关闭时行为与既有口径**逐字相同**（evidence=None，
  decision_basis.source='coarse'）；
- 开启后带嵌入库：evidence.channels 含 knn、decision_basis.source='fused'，
  且 kNN 命中会抬高融合置信度；
- 嵌入库缺失：只降级并在 fallback_detail.reasons 里明示 knn_bank_unavailable；
- 12 细类概率 -> 四大类的映射质量守恒。
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.app4._helpers4 import (EMBED_DIM, app_config, c4_config, classify, jpg,
                                  make_client, tiny_onnx_logits_emb)

CLASSIFY_KEYS = ("evidence", "decision_basis")


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4ev")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


@pytest.fixture(scope="module")
def onnx12(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx12ev")
    return tiny_onnx_logits_emb(d / "tiny12.onnx", classes=12)


def _make_bank(path, onnx4, image_size, label: int = 0, n: int = 24):
    """用同一微型网的真实画像造库，保证维度/量纲与线上一致。"""
    import onnxruntime as ort
    from PIL import Image
    from clf4.knn import EmbeddingBank
    sess = ort.InferenceSession(str(onnx4), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()[0].name
    embs = []
    for i in range(n):
        x = np.random.default_rng(i).normal(size=(1, 3, image_size, image_size)).astype(np.float32)
        embs.append(sess.run(None, {ins: x})[1][0])
    emb = np.stack(embs).astype(np.float32)
    bank = EmbeddingBank(emb, np.full(n, label, dtype=np.int32),
                         np.full(n, 0, dtype=np.int32), {"src": "unit-test"})
    bank.save(path)
    return path


def _service(tmp_path, onnx4, onnx12=None, **over):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4, **over)
    if onnx12 is not None:
        cfg["fine_enabled"] = True
        cfg["fine_onnx_path"] = str(onnx12)
        cfg["fine_run_id"] = "tiny-gcnet-s0-fine"
        cfg["fine_fallback_run"] = "tiny-gcnet-s0-fine"
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image)


def test_fusion_off_keeps_legacy_behaviour(tmp_path, onnx4):
    svc = _service(tmp_path, onnx4)                       # evidence_fusion 缺省 false
    out = svc.classify(jpg((200, 60, 60)))
    for k in CLASSIFY_KEYS:
        assert k in out
    assert out["evidence"] is None
    assert out["decision_basis"]["source"] == "coarse"
    assert out["fallback_detail"]["evidence_fusion"] is False


def test_fusion_on_with_bank_uses_knn_channel(tmp_path, onnx4, onnx12):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    svc = _service(tmp_path, onnx4, onnx12, evidence_fusion=True, knn_bank=str(bank))
    out = svc.classify(jpg((200, 60, 60)))
    ev = out["evidence"]
    assert ev is not None and "knn" in ev["channels"]
    assert ev["knn"]["bank_size"] == 24
    assert 0 <= ev["knn"]["cos1"] <= 1 + 1e-6
    assert out["decision_basis"]["source"] == "fused"
    assert sum(ev["fused_probs"]) == pytest.approx(1.0, abs=1e-4)
    assert out["fallback_detail"]["knn_bank_loaded"] is True


def test_knn_agreement_raises_confidence(tmp_path, onnx4):
    """kNN 与头部同向时，融合置信度不应低于纯头部置信度。"""
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    off = _service(tmp_path / "a", onnx4)
    on = _service(tmp_path / "b", onnx4, evidence_fusion=True, knn_bank=str(bank))
    base = off.classify(jpg((210, 70, 70)))
    fused = on.classify(jpg((210, 70, 70)))
    assert base["image_sha1"] == fused["image_sha1"]
    assert fused["decision_basis"]["source"] == "fused"
    assert fused["decision_basis"]["conf"] >= base["coarse4"]["conf"] - 1e-6


def test_missing_bank_degrades_with_reason(tmp_path, onnx4):
    svc = _service(tmp_path, onnx4, evidence_fusion=True,
                   knn_bank=str(tmp_path / "nope.npz"))
    out = svc.classify(jpg((120, 200, 120)))
    assert out["evidence"] is None
    assert out["decision_basis"]["source"] == "coarse"
    fd = out["fallback_detail"]
    assert fd["knn_bank_loaded"] is False
    assert fd["knn_bank_error"]
    assert "knn_bank_unavailable" in fd["reasons"]


def test_fine_to_coarse_preserves_mass(tmp_path, onnx4):
    svc = _service(tmp_path, onnx4)
    p12 = np.full(12, 1.0 / 12.0)
    p4 = svc._fine_to_coarse(p12)
    assert p4.shape == (4,)
    assert p4.sum() == pytest.approx(1.0)
    assert p4[0] == pytest.approx(8 / 12)                 # 可回收物含 8 个细类
    assert p4[3] == pytest.approx(2 / 12)


def test_endpoint_exposes_evidence_fields(tmp_path, onnx4, onnx12):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    cfg = app_config(tmp_path, c4_config(tmp_path, onnx4, evidence_fusion=True,
                                         knn_bank=str(bank),
                                         fine_onnx_path=str(onnx12),
                                         fine_run_id="tiny-gcnet-s0-fine"))
    client = make_client(cfg)
    resp = classify(client, jpg((200, 60, 60)))
    assert resp.status_code == 200
    body = resp.get_json()
    assert "evidence" in body and "decision_basis" in body
    assert body["decision_basis"]["source"] in ("fused", "coarse")
