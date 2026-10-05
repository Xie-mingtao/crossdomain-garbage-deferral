"""tests/app4：人工审核幂等落库 / 原型记忆阈值边界 / 纠正回流导出（契约 v2）。

覆盖：
- /review 幂等（同一 sha1 只有 1 行，第二次是更新）；
- /review 入参 other 归一化为 residual（Lead 裁决）、fine 中文名归一化；
- /review/queue?status=confirmed 与 /review/stats 的 v2 字段；
- /review/export?format=jsonl 往返（含 detections 与图片路径）；
- 记忆阈值边界（cos 恰好等于阈值 -> 命中；略高 -> unknown）；
- /review 之后原型记忆热加载：下一次 /classify 立即 accept_memory（含近似图）。
"""

from __future__ import annotations

import json

import pytest

from app.review_store import ReviewStore, ReviewStoreError, sha1_16
from tests.app4._helpers4 import (EMBED_DIM, app_config, c4_config, classify, jpg,
                                  make_client, tiny_onnx_logits_emb, tiny_onnx_research6)


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    return tiny_onnx_logits_emb(tmp_path_factory.mktemp("onnx4x") / "tiny4.onnx", classes=4)


@pytest.fixture(scope="module")
def onnx6(tmp_path_factory):
    return tiny_onnx_research6(tmp_path_factory.mktemp("onnx6x") / "tiny6.onnx")


def _service(tmp_path, onnx4, **over):
    from app.classify4 import Classifier4Service
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image), store


# ---------------------------------------------------------------- 落库幂等
def test_store_submit_review_idempotent_records(onnx4, tmp_path):
    svc, store = _service(tmp_path, onnx4)
    out = svc.classify(jpg((40, 90, 140)))
    first = store.submit_review(out["sha1"], 2, human_fine="biological", reviewer="alice")
    assert first["created"] is False                 # /classify 已建 pending 行 -> 更新
    assert first["record_id"] == out["sha1"]
    assert first["prototypes_rebuilt"] is True and first["n_prototypes"] == 1
    again = store.submit_review(out["sha1"], 2, human_fine="biological", reviewer="bob")
    assert again["created"] is False
    assert store.stats()["n_reviewed"] == 1          # 同一 sha1 只有 1 行
    assert len(store.queue(status="confirmed")) == 1
    assert store.queue_total("confirmed") == 1
    assert store.get(out["sha1"])["reviewer"] == "bob"


def test_store_submit_review_fresh_sha1_creates_row(tmp_path):
    store = ReviewStore(tmp_path / "fresh", embed_dim=EMBED_DIM)
    res = store.submit_review("abcdef0123456789", 0)
    assert res["created"] is True and res["action"] == "inserted"
    res2 = store.submit_review("abcdef0123456789", 1)
    assert res2["created"] is False and store.stats()["n_reviewed"] == 1


def test_status_alias_confirmed_equals_reviewed(tmp_path):
    store = ReviewStore(tmp_path / "aliases", embed_dim=EMBED_DIM)
    store.submit_review("s1", 1)
    assert store.queue_total("confirmed") == store.queue_total("reviewed") == 1
    assert store.queue_total("pending") == 0
    with pytest.raises(ReviewStoreError):
        store.queue_total("bogus")


# ---------------------------------------------------------------- 阈值边界
def test_memory_threshold_boundary_inclusive(onnx4, tmp_path):
    """阈值边界：cos 恰好等于 memory_accept_cos 时必须命中（>= 语义）。

    画像由固定向量注入（one-hot，float16 可精确表示），保证 cos 精确等于 1.0，
    不受 float16 量化/网络随机性影响。
    """
    import numpy as np
    svc, store = _service(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6)
    logits = np.zeros((1, 4), dtype=np.float32)                # 均匀分布 -> 必弃权
    emb = np.zeros((1, EMBED_DIM), dtype=np.float32)
    emb[0, 0] = 1.0
    svc._run = lambda _x: (logits, emb)                        # noqa: ARG005

    img = jpg((21, 43, 65))
    first = svc.classify(img)
    assert first["decision"]["state"] == "unknown"
    store.submit_review(first["sha1"], 2)

    check = store.memory_query(emb[0])
    assert check["cos"] == pytest.approx(1.0, abs=1e-6)       # 精确 1.0，不是近似值

    svc.cfg["memory_accept_cos"] = 1.0 + 1e-6                  # 严格高于 cos -> 不命中
    assert svc.classify(img)["decision"]["state"] == "unknown"

    svc.cfg["memory_accept_cos"] = 1.0                        # 恰好等于 -> 命中
    at_threshold = svc.classify(img)
    assert at_threshold["decision"]["state"] == "accept_memory"
    assert at_threshold["prediction"]["category_id"] == 2
    assert at_threshold["memory"]["cos"] >= 1.0

    svc.cfg["memory_accept_cos"] = 1.0 - 1e-6
    assert svc.classify(img)["decision"]["state"] == "accept_memory"


def test_near_identical_image_recovers_via_memory(onnx4, tmp_path):
    svc, store = _service(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6)
    store.submit_review(svc.classify(jpg((30, 140, 250)))["sha1"], 1)
    near = jpg((31, 140, 250))                        # 近似但不同 sha1 的图
    assert sha1_16(near) != sha1_16(jpg((30, 140, 250)))
    out = svc.classify(near)
    assert out["decision"]["state"] == "accept_memory"
    assert out["memory"]["cos"] >= 0.9
    assert out["coarse4"]["code"] == "hazardous"


# ---------------------------------------------------------------- REST
@pytest.fixture()
def client(onnx4, onnx6, tmp_path):
    return make_client(app_config(tmp_path, c4_config(tmp_path, onnx4), onnx6=onnx6))


def _store_of(client):
    return client.application.extensions["wood_store4"]


def test_route_review_idempotent_and_v2_fields(client):
    body = classify(client, jpg((60, 120, 180))).get_json()
    sha1 = body["image_sha1"]
    first = client.post("/review", json={"sha1": sha1, "coarse4": "kitchen", "fine": "生物质",
                                        "reviewer": "tester", "note": "菜叶",
                                        "decision": "confirmed"})
    assert first.status_code == 200
    j1 = first.get_json()
    assert j1["ok"] is True and j1["record_id"] == sha1 and j1["created"] is False
    assert j1["prototypes_rebuilt"] is True and j1["n_prototypes"] == 1
    assert j1["coarse4"] == "kitchen"

    second = client.post("/review", json={"sha1": sha1, "coarse4": "kitchen"})
    assert second.get_json()["created"] is False
    assert _store_of(client).queue_total("confirmed") == 1
    assert _store_of(client).stats()["n_reviewed"] == 1


def test_route_review_accepts_other_alias_and_zh_fine(client):
    sha1 = sha1_16(jpg((9, 9, 9)))
    r = client.post("/review", json={"sha1": sha1, "coarse4": "other", "fine": "旧鞋"})
    assert r.status_code == 200
    rec = _store_of(client).get(sha1)
    assert rec["human_category"] == 3
    assert rec["human_fine"] == "shoes"
    q = client.get("/review/queue?status=confirmed").get_json()
    item = [i for i in q["items"] if i["sha1"] == sha1][0]
    assert item["human_coarse4"] == "residual"
    assert item["human_coarse4_zh"] == "其他垃圾"


def test_route_review_validation(client):
    assert client.post("/review", json={"coarse4": "kitchen"}).status_code == 400
    assert client.post("/review", json={"sha1": "x", "coarse4": "nope"}).status_code == 400
    bad = client.post("/review", json={"sha1": "x", "coarse4": "kitchen",
                                       "detections": "not-a-list"})
    assert bad.status_code == 400
    assert client.get("/review/queue?status=bogus").status_code == 400


def test_route_queue_v2_shape(client):
    classify(client, jpg((100, 10, 10)))
    q = client.get("/review/queue?status=all").get_json()
    assert q["schema_version"] == 2
    assert q["count"] == len(q["items"])
    assert q["total"] >= q["count"]
    item = q["items"][0]
    for key in ("sha1", "image_url", "model_coarse4", "model_fine", "decision",
                "human_coarse4", "human_fine", "reviewer", "note", "created_at",
                "updated_at"):
        assert key in item, "queue v2 缺字段 " + key


def test_route_stats_v2_top_level(client):
    body = classify(client, jpg((70, 70, 70))).get_json()
    client.post("/review", json={"sha1": body["image_sha1"], "coarse4": "recyclable"})
    st = client.get("/review/stats").get_json()
    assert st["schema_version"] == 2
    for key in ("n_total", "n_confirmed", "n_pending", "defer_rate", "memory_hit_rate",
                "recovered_accuracy", "by_coarse4", "by_fine", "n_prototypes"):
        assert key in st, "stats v2 缺字段 " + key
    assert set(st["by_coarse4"]) == {"recyclable", "hazardous", "kitchen", "residual"}
    assert st["n_total"] >= 1 and st["n_confirmed"] >= 1
    assert len(st["by_fine"]) >= 12
    assert len(st["confusion"]) == 4 and all(len(row) == 4 for row in st["confusion"])
    assert st["confusion_labels"] == ["recyclable", "hazardous", "kitchen", "residual"]


def test_route_stats_confusion_matrix_counts_corrections(onnx4, onnx6, tmp_path):
    """混淆矩阵：行 = 模型预测，列 = 人工确认，仅统计已确认记录。"""
    c4 = c4_config(tmp_path, onnx4, tau_conf=0.0, tau_entropy=100.0)   # 永不弃权
    client = make_client(app_config(tmp_path, c4, onnx6=onnx6))
    body = classify(client, jpg((222, 33, 111))).get_json()
    pred = body["coarse4"]["code"]
    assert pred in ("recyclable", "hazardous", "kitchen", "residual")
    order = ["recyclable", "hazardous", "kitchen", "residual"]
    human = order[(order.index(pred) + 1) % 4]          # 故意人工改判到另一类
    client.post("/review", json={"sha1": body["image_sha1"], "coarse4": human})
    st = client.get("/review/stats").get_json()
    matrix = st["confusion"]
    assert matrix[order.index(pred)][order.index(human)] >= 1
    assert sum(sum(row) for row in matrix) == st["n_confirmed"]


def test_route_review_hot_reloads_memory(onnx4, onnx6, tmp_path):
    """人工确认后，下一次 /classify 立即 accept_memory（无需重启）。"""
    c4 = c4_config(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6)
    cli = make_client(app_config(tmp_path, c4, onnx6=onnx6))
    img = jpg((13, 57, 99))
    first = classify(cli, img).get_json()
    assert first["decision"]["state"] == "unknown"
    rv = cli.post("/review", json={"sha1": first["image_sha1"], "coarse4": "hazardous"})
    assert rv.get_json()["prototypes_rebuilt"] is True
    again = classify(cli, img).get_json()
    assert again["decision"]["state"] == "accept_memory"
    assert again["memory"]["hit"] is True
    assert again["coarse4"]["code"] == "hazardous"
    assert again["decision_reason_zh"]


def test_route_export_jsonl_round_trip(client):
    body = classify(client, jpg((5, 250, 5))).get_json()
    sha1 = body["image_sha1"]
    dets = [{"box": [0, 0, 64, 64], "code": "biological", "label_zh": "生物质",
             "label_en": "Food / organic waste", "coarse4": "kitchen", "score": 0.77}]
    client.post("/review", json={"sha1": sha1, "coarse4": "kitchen", "fine": "biological",
                                 "reviewer": "alice", "note": "菜叶",
                                 "detections": dets, "decision": "confirmed"})
    r = client.get("/review/export?format=jsonl")
    assert r.status_code == 200
    assert r.mimetype == "text/plain"
    text = r.get_data(as_text=True)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert lines
    recs = [json.loads(ln) for ln in lines]
    target = [rec for rec in recs if rec["sha1"] == sha1]
    assert len(target) == 1
    rec = target[0]
    assert rec["human_coarse4"] == "kitchen" and rec["human_coarse4_id"] == 2
    assert rec["human_fine"] == "biological"
    assert rec["reviewer"] == "alice" and rec["note"] == "菜叶"
    assert rec["detections"] == dets
    assert rec["model"]["coarse4"] in ("recyclable", "hazardous", "kitchen", "residual",
                                       None)
    assert rec["image"] and rec["image_exists"] is True
    assert r.headers.get("X-Export-Path") and r.headers["X-Export-Path"].endswith(".jsonl")
    # 快照落盘可复现
    from pathlib import Path
    snap = Path(r.headers["X-Export-Path"])
    assert snap.is_file() and snap.read_text(encoding="utf-8") == text


def test_route_export_bad_format(client):
    assert client.get("/review/export?format=csv").status_code == 400


def test_export_records_persist_after_reopen(tmp_path, onnx4):
    """纠正记录持久：重新打开 store 仍能导出（SQLite 落盘，非内存态）。"""
    svc, store = _service(tmp_path, onnx4)
    out = svc.classify(jpg((200, 100, 0)))
    # 模型猜测：model_guess 恒为 top-1（prediction.category_id 在弃权时为 None）
    pred = out["prediction"]["model_guess"]["category_id"]
    order = ["recyclable", "hazardous", "kitchen", "residual"]
    human = (pred + 1) % 4                               # 一定与模型预测不同 -> 记为纠正
    fines = {"recyclable": "paper", "hazardous": "battery", "kitchen": "biological",
             "residual": "trash"}
    store.submit_review(out["sha1"], human, human_fine=fines[order[human]], reviewer="bob")
    text = store.export_jsonl()
    again = ReviewStore(store.root, embed_dim=EMBED_DIM)
    assert again.export_jsonl() == text
    rec = json.loads(text.strip().splitlines()[0])
    assert rec["human_coarse4"] == order[human]
    assert rec["human_coarse4_id"] == human
    assert rec["human_fine"] == fines[order[human]]
    assert rec["model"]["coarse4_id"] == pred
    assert rec["corrected"] is True
    assert rec["corrected"] == (rec["model"]["coarse4_id"] != rec["human_coarse4_id"])
