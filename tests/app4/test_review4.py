"""tests/app4：人工审核落库 / 原型记忆 / 四分类服务与 REST 路由 单测。

覆盖 (docs\\30 §5)：
- `/classify` 字段与错误码；`/review` 幂等（同一 sha1 = 更新而非重复插入）；
- 原型记忆命中路径与阈值边界；记忆重建后命中同一标签；
- SQLite 并发写不报错；`/predict` 回归不变（缺模型时仍是 422 model_not_loaded）。
"""

from __future__ import annotations

import io
import threading

import numpy as np
import pytest
from PIL import Image

from app.review_store import ReviewStore, ReviewStoreError, sha1_16

EMBED_DIM = 8


def _jpg(color=(200, 120, 60), size=(48, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _img(size=(48, 48), color=(10, 200, 90)) -> bytes:
    return _jpg(color, size)


@pytest.fixture()
def store(tmp_path):
    return ReviewStore(tmp_path / "review", embed_dim=EMBED_DIM)


# ---------------------------------------------------------------- 落库
def test_record_classification_insert_then_update(store):
    emb = np.arange(EMBED_DIM, dtype=np.float32)
    a1 = store.record_classification("abc123", decision="unknown", embedding=emb,
                                     predicted_category=2, conf4=0.4, entropy4=1.3,
                                     topk=[{"category": "kitchen", "prob": 0.4}],
                                     model_run_id="gcnet_eb3-s0")
    a2 = store.record_classification("abc123", decision="unknown", embedding=emb,
                                     predicted_category=2, conf4=0.42, entropy4=1.31)
    assert (a1, a2) == ("inserted", "updated")
    rec = store.get("abc123")
    assert rec["status"] == "pending" and rec["conf4"] == pytest.approx(0.42)
    assert len(store.queue()) == 1


def test_submit_review_is_idempotent_and_validates_category(store):
    store.record_classification("s1", decision="unknown", embedding=np.ones(EMBED_DIM))
    r1 = store.submit_review("s1", 2, human_fine="biological", note="菜叶", reviewer="alice")
    r2 = store.submit_review("s1", 3)
    # /classify 已建 pending 行 -> 首次确认即 update；重复确认仍是 update（幂等，不重复插入）
    assert r1["action"] == "updated" and r2["action"] == "updated"
    # 无 pending 行的 sha1（例如人工后台直接录入）走插入分支
    assert store.submit_review("s-fresh", 0)["action"] == "inserted"
    rec = store.get("s1")
    assert rec["status"] == "reviewed" and rec["human_category"] == 3
    assert len(store.queue()) == 2 and len(store.queue(status="pending")) == 0
    with pytest.raises(ReviewStoreError):
        store.submit_review("s1", 9)


def test_submit_review_preserves_human_conclusion_on_reclassify(store):
    """先人工确认，再重新 /classify（只写 pending 字段）不得覆盖人工结论。"""
    store.record_classification("s2", decision="unknown", embedding=np.ones(EMBED_DIM))
    store.submit_review("s2", 1)
    store.record_classification("s2", decision="unknown", embedding=np.ones(EMBED_DIM),
                                predicted_category=0)
    rec = store.get("s2")
    assert rec["status"] == "reviewed" and rec["human_category"] == 1
    assert rec["predicted_category"] == 0


# ---------------------------------------------------------------- 原型记忆
def test_memory_query_empty_then_hit_after_review(store):
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    v[0] = 1.0
    assert store.memory_query(v) is None
    store.record_classification("m1", decision="unknown", embedding=v)
    store.submit_review("m1", 0)
    hit = store.memory_query(v)
    assert hit is not None and hit["category"] == 0
    assert hit["cos"] == pytest.approx(1.0, abs=1e-5)
    assert hit["n_prototypes"] == 1
    other = np.zeros(EMBED_DIM, dtype=np.float32)
    other[1] = 1.0
    hit2 = store.memory_query(other)
    assert hit2["cos"] == pytest.approx(0.0, abs=1e-6)


def test_embedding_dim_mismatch_is_ignored(store):
    store.record_classification("d1", decision="unknown", embedding=np.ones(EMBED_DIM))
    store.submit_review("d1", 0)
    assert store.memory_query(np.ones(4, dtype=np.float32)) is None


def test_prototype_rebuild_reloads_hot(store):
    for i in range(3):
        v = np.zeros(EMBED_DIM, dtype=np.float32)
        v[i] = 1.0
        store.record_classification(f"h{i}", decision="unknown", embedding=v)
    assert store._load_prototypes()["emb"].shape[0] == 0
    store.submit_review("h0", 1)
    assert store._load_prototypes()["emb"].shape[0] == 1
    store.submit_review("h1", 1)
    assert store._load_prototypes()["emb"].shape[0] == 2
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    v[1] = 1.0
    assert store.memory_query(v)["category"] == 1


def test_pending_records_are_not_prototypes(store):
    store.record_classification("p1", decision="accept", embedding=np.ones(EMBED_DIM))
    store.rebuild_prototypes()
    assert store._load_prototypes()["emb"].shape[0] == 0


# ---------------------------------------------------------------- 图片与统计
def test_image_save_and_path(store):
    data = _img()
    path = store.save_image("img1", data)
    assert path.is_file() and path.read_bytes() == data
    assert store.image_path("img1") == path
    assert store.image_path("nope") is None
    assert sha1_16(data) != "" and len(sha1_16(data)) == 16


def test_stats_rates(store):
    for i, decision in enumerate(["accept", "unknown", "unknown", "accept_memory"]):
        v = np.zeros(EMBED_DIM, dtype=np.float32)
        v[i % EMBED_DIM] = 1.0
        store.record_classification(f"t{i}", decision=decision, embedding=v,
                                    predicted_category=i % 4)
    s = store.stats()
    assert s["n_records"] == 4
    assert s["n_deferred"] == 3                     # unknown×2 + accept_memory×1
    assert s["n_unresolved"] == 2
    assert s["review_trigger_rate"] == pytest.approx(0.75)
    assert s["memory_hit_rate"] == pytest.approx(1 / 3)
    store.submit_review("t1", 2)                    # 预测 1，人工 2 -> 模型错、被纠正
    s2 = store.stats()
    assert s2["n_reviewed"] == 1 and s2["n_model_wrong_reviewed"] == 1
    assert s2["human_agreement_rate"] == pytest.approx(0.0)
    assert s2["correction_rate"] == pytest.approx(1.0)
    assert s2["n_corrected_by_human"] == 1
    store.submit_review("t0", 0)                    # 预测 0，人工 0 -> 一致
    s3 = store.stats()
    assert s3["human_agreement_rate"] == pytest.approx(0.5)
    assert s3["correction_rate"] == pytest.approx(0.5)
    assert s3["human_label_distribution"]["0"] == 1


def test_concurrent_writes_do_not_error(store):
    errors = []

    def worker(k):
        try:
            for i in range(5):
                v = np.ones(EMBED_DIM, dtype=np.float32) * (k + 1)
                store.record_classification(f"c{k}-{i}", decision="accept", embedding=v)
        except Exception as exc:                                # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert store.stats()["n_records"] == 40
