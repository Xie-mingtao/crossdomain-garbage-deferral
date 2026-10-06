"""tests/app4：D-37 人工确认样本并入 kNN 证据库（热加载）。

动机：人工纠正只在「与确认图几乎重合」时才生效（D-36 原型记忆）。对「相似但不同」
的新照片，需要人工确认样本作为 kNN 证据参与投票，才能让学到的知识泛化。

覆盖：
1. 确认后原型样本立即出现在 evidence.knn.review_bank_size，且 bank_size = 基础库 + 原型库；
2. 热加载：再提交一条确认，不重启服务即增加；
3. 原型库维度不匹配 -> 降级为 0 并记录错误，不影响基础库；
4. evidence_fusion 关闭时不加载原型库（行为与旧口径一致）。
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tests.app4._helpers4 import (EMBED_DIM, IMAGE_SIZE, c4_config, jpg)

from app.review_store import ReviewStore


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    from tests.app4._helpers4 import tiny_onnx_logits_emb
    d = tmp_path_factory.mktemp("onnx4rb")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


def _make_bank(path, onnx4, n: int = 12, label: int = 0):
    """用同一微型网的真实画像造基础库（保证维度/量纲与线上一致）。"""
    import onnxruntime as ort
    from clf4.knn import EmbeddingBank
    sess = ort.InferenceSession(str(onnx4), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()[0].name
    embs = []
    for i in range(n):
        x = np.random.default_rng(100 + i).normal(
            size=(1, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
        embs.append(sess.run(None, {ins: x})[1][0])
    emb = np.stack(embs).astype(np.float32)
    EmbeddingBank(emb, np.full(n, label, dtype=np.int32),
                  np.full(n, 0, dtype=np.int32), {"src": "d37-test"}).save(path)
    return path


def _service(tmp_path, onnx4, **over):
    from app.classify4 import Classifier4Service
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image), store


def test_review_samples_join_knn_evidence(onnx4, tmp_path):
    bank = _make_bank(tmp_path / "base.npz", onnx4, n=12)
    svc, store = _service(tmp_path, onnx4, evidence_fusion=True, knn_bank=str(bank),
                          tau_conf=0.9999, tau_entropy=1e-6)     # 强制弃权以便落库
    img = jpg((31, 62, 93))
    first = svc.classify(img)
    assert "knn" in first["evidence"]["channels"]
    assert first["evidence"]["knn"]["review_bank_size"] == 0
    assert first["evidence"]["knn"]["base_bank_size"] == 12

    store.submit_review(first["sha1"], 2)
    again = svc.classify(img)
    knn = again["evidence"]["knn"]
    assert knn["review_bank_size"] == 1                       # 人工确认已进入证据库
    assert knn["bank_size"] == 13                             # 基础库 12 + 原型 1
    assert knn["cos1"] >= 0.99                                # 与确认图几乎重合
    assert knn["label"] == 2                                  # 投票结果受人工结论影响


def test_review_bank_hot_reload(onnx4, tmp_path):
    bank = _make_bank(tmp_path / "base2.npz", onnx4, n=8)
    svc, store = _service(tmp_path, onnx4, evidence_fusion=True, knn_bank=str(bank),
                          tau_conf=0.9999, tau_entropy=1e-6)
    a = svc.classify(jpg((9, 9, 200)))
    store.submit_review(a["sha1"], 1)
    n1 = svc.classify(jpg((9, 9, 200)))["evidence"]["knn"]["review_bank_size"]
    b = svc.classify(jpg((200, 9, 9)))
    store.submit_review(b["sha1"], 3)
    n2 = svc.classify(jpg((9, 9, 200)))["evidence"]["knn"]["review_bank_size"]
    assert n1 == 1 and n2 == 2                                # 无需重启


def test_review_bank_dim_mismatch_degrades(onnx4, tmp_path):
    bank = _make_bank(tmp_path / "base3.npz", onnx4, n=8)
    svc, store = _service(tmp_path, onnx4, evidence_fusion=True, knn_bank=str(bank))
    path = tmp_path / "review" / "prototypes.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, emb=np.zeros((2, 4), dtype=np.float32),
                        labels=np.array([0, 1]), sha1=np.array(["a", "b"], dtype=object),
                        fine=np.array([None, None], dtype=object), dim=4)
    out = svc.classify(jpg((64, 64, 64)))
    knn = out["evidence"]["knn"]
    assert knn["review_bank_size"] == 0                       # 维度不匹配 -> 不影响基础库
    assert knn["base_bank_size"] == 8
    assert svc.review_bank_error and "embed_dim" in svc.review_bank_error


def test_review_bank_not_loaded_without_fusion(onnx4, tmp_path):
    svc, store = _service(tmp_path, onnx4)                    # evidence_fusion 缺省 False
    out = svc.classify(jpg((12, 34, 56)))
    assert out["evidence"] is None
    assert svc._load_review_bank() is None
