"""tests/app4：D-17 原型记忆二级 margin 守卫（退化画像不得 accept_memory）。

背景：demo 权重画像近乎常量时 cos 恒 ≈1.0，最近邻必然达标 -> battery 图被判可回收物、
biological 图被判有害垃圾（错误且自信）。修复：accept_memory 需同时满足
cos1 >= memory_accept_cos 且 (cos1 - cos2) >= memory_margin；
原型库只有 1 条时无法算 margin -> 沿用旧口径并回显 margin=null。
"""

from __future__ import annotations

import numpy as np
import pytest

from app.classify4 import Classifier4Service, DEFAULT_MEMORY_MARGIN
from app.review_store import ReviewStore
from app.serve import decode_image, preprocess_image
from tests.app4._helpers4 import (EMBED_DIM, app_config, c4_config, classify, jpg,
                                  make_client, tiny_onnx_logits_emb, tiny_onnx_research6)

ONE = np.zeros(EMBED_DIM, dtype=np.float32)
ONE[0] = 1.0
OTHER = np.zeros(EMBED_DIM, dtype=np.float32)
OTHER[1] = 1.0
HALF = np.zeros(EMBED_DIM, dtype=np.float32)      # 与 ONE 的余弦 ≈ 0.5
HALF[0], HALF[1] = 0.5, 0.8660254037844386


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    return tiny_onnx_logits_emb(tmp_path_factory.mktemp("onnx4margin") / "tiny4.onnx", classes=4)


@pytest.fixture(scope="module")
def onnx6(tmp_path_factory):
    return tiny_onnx_research6(tmp_path_factory.mktemp("onnx6margin") / "tiny6.onnx")


def _service(tmp_path, onnx4, protos, **over):
    """protos: [(vector, human_category)]；强制弃权阈值，画像由测试注入。"""
    cfg = c4_config(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    for i, (vec, cat) in enumerate(protos):
        store.record_classification("proto%d" % i, decision="unknown",
                                    embedding=np.asarray(vec, dtype=np.float32))
        store.submit_review("proto%d" % i, int(cat))
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    return svc, store


def _query(svc, vec):
    """把服务的前向固定为给定画像（logits 均匀 -> 必弃权）。"""
    logits = np.zeros((1, 4), dtype=np.float32)
    emb = np.asarray([vec], dtype=np.float32)
    svc._run = lambda _x: (logits, emb)
    return svc.classify(jpg((21, 43, 65)))


# ---------------------------------------------------------------- store 层
def test_memory_query_reports_cos1_cos2(tmp_path):
    store = ReviewStore(tmp_path / "r1", embed_dim=EMBED_DIM)
    store.record_classification("a", decision="unknown", embedding=ONE)
    store.submit_review("a", 0)
    q = store.memory_query(ONE)
    assert q["cos1"] == pytest.approx(1.0, abs=1e-6)
    assert q["cos"] == q["cos1"]
    assert q["cos2"] is None and q["margin"] is None          # 只有 1 条原型
    assert q["second_category"] is None and q["n_prototypes"] == 1

    store.record_classification("b", decision="unknown", embedding=OTHER)
    store.submit_review("b", 1)
    q2 = store.memory_query(ONE)
    assert q2["cos1"] == pytest.approx(1.0, abs=1e-6)
    assert q2["cos2"] == pytest.approx(0.0, abs=1e-6)
    assert q2["margin"] == pytest.approx(1.0, abs=1e-6)
    assert q2["category"] == 0 and q2["second_category"] == 1
    assert q2["second_sha1"] and q2["second_sha1"] != q2["sha1"]


# ---------------------------------------------------------------- 服务层（核心回归）
def test_degenerate_cos1_equals_cos2_must_not_accept(tmp_path, onnx4):
    """退化画像：两条不同标签的原型与查询几乎重合 -> 必须 unknown（修复前会 accept_memory）。"""
    svc, _store = _service(tmp_path, onnx4, [(ONE, 0), (ONE, 1)])
    out = _query(svc, ONE)
    mem = out["memory"]
    assert mem["cos1"] == pytest.approx(1.0, abs=1e-6)
    assert mem["cos2"] == pytest.approx(1.0, abs=1e-6)
    assert mem["margin"] == pytest.approx(0.0, abs=1e-6)
    assert mem["margin_ok"] is False
    assert mem["margin_threshold"] == pytest.approx(DEFAULT_MEMORY_MARGIN)
    assert out["decision"]["state"] == "unknown"
    assert out["decision"]["needs_review"] is True
    assert out["decision"]["assert_note"] == "memory_margin_too_small"
    assert "次近邻过近" in out["decision_reason_zh"]
    assert out["coarse4"]["code"] == "unknown"
    assert out["coarse4"]["label_zh"] == "无法识别"
    assert out["guidance"] is None


def test_cos1_1_cos2_half_accepts(tmp_path, onnx4):
    """cos1=1.0 / cos2≈0.5（margin≈0.5 >= 0.02）必须 accept_memory。"""
    svc, _store = _service(tmp_path, onnx4, [(ONE, 0), (HALF, 1)])
    out = _query(svc, ONE)
    mem = out["memory"]
    assert mem["cos1"] == pytest.approx(1.0, abs=1e-3)
    assert 0.49 <= mem["cos2"] <= 0.51
    assert mem["margin"] >= 0.49
    assert mem["margin_ok"] is True
    assert out["decision"]["state"] == "accept_memory"
    assert out["coarse4"]["code"] == "recyclable"
    assert mem["hit"] is True and mem["source"] == "proto0"
    assert mem["second_label_zh"] is not None


def test_single_prototype_keeps_legacy_rule(tmp_path, onnx4):
    """只有 1 条原型：维持旧口径，margin=null、margin_ok=null。"""
    svc, _store = _service(tmp_path, onnx4, [(OTHER, 1)])
    out = _query(svc, OTHER)
    mem = out["memory"]
    assert mem["cos1"] == pytest.approx(1.0, abs=1e-6)
    assert mem["cos2"] is None and mem["margin"] is None
    assert mem["margin_ok"] is None
    assert out["decision"]["state"] == "accept_memory"
    assert out["coarse4"]["code"] == "hazardous"


def test_margin_boundary_is_inclusive(tmp_path, onnx4):
    """margin 恰好等于 cos1-cos2 -> 命中；略高 -> unknown。"""
    svc, store = _service(tmp_path, onnx4, [(ONE, 0), (HALF, 1)])
    exact = store.memory_query(ONE)["margin"]
    assert exact and exact > 0.4

    svc.cfg["memory_margin"] = exact + 1e-6
    assert _query(svc, ONE)["decision"]["state"] == "unknown"

    svc.cfg["memory_margin"] = exact
    out = _query(svc, ONE)
    assert out["decision"]["state"] == "accept_memory"
    assert out["memory"]["margin_ok"] is True

    svc.cfg["memory_margin"] = exact - 1e-6
    assert _query(svc, ONE)["decision"]["state"] == "accept_memory"


def test_margin_from_config_default_and_override(tmp_path, onnx4):
    svc, _s = _service(tmp_path, onnx4, [])
    assert svc.cfg["memory_margin"] == pytest.approx(DEFAULT_MEMORY_MARGIN)
    svc2, _s2 = _service(tmp_path / "b", onnx4, [(ONE, 0), (HALF, 1)], memory_margin=0.99)
    assert svc2.cfg["memory_margin"] == pytest.approx(0.99)
    out = _query(svc2, ONE)
    assert out["decision"]["state"] == "unknown"          # 阈值过高 -> 保守转人工
    assert out["memory"]["margin_ok"] is False


def test_config_reads_memory_margin(tmp_path):
    from app.serve import load_app_config
    path = tmp_path / "app.yaml"
    path.write_text(
        "model:\n  method: msp\n  run_id: t-s0\n  onnx_path: x.onnx\n"
        "temperature:\n  ts_setting: none\n  file: null\n"
        "deferral:\n  threshold: 0.5\n  entropy_threshold: 1.6\n"
        "server:\n  host: 127.0.0.1\n  port: 5095\n  max_content_mb: 10\n"
        "classifier4:\n  enabled: true\n  onnx_path: y.onnx\n"
        "  memory_margin: 0.077\n", encoding="utf-8")
    assert load_app_config(path)["classifier4"]["memory_margin"] == pytest.approx(0.077)
    path2 = tmp_path / "app2.yaml"
    path2.write_text(path.read_text(encoding="utf-8").replace(
        "  memory_margin: 0.077\n", ""), encoding="utf-8")
    assert load_app_config(path2)["classifier4"]["memory_margin"] == pytest.approx(0.02)


# ---------------------------------------------------------------- REST 暴露
def _client_with_protos(tmp_path, onnx4, onnx6, protos, **over):
    cfg4 = c4_config(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6, **over)
    cli = make_client(app_config(tmp_path, cfg4, onnx6=onnx6))
    store = cli.application.extensions["wood_store4"]
    for i, (vec, cat) in enumerate(protos):
        store.record_classification("proto%d" % i, decision="unknown",
                                    embedding=np.asarray(vec, dtype=np.float32))
        store.submit_review("proto%d" % i, int(cat))
    return cli, store


def test_route_classify_memory_block_and_thresholds(tmp_path, onnx4, onnx6):
    cli, _store = _client_with_protos(tmp_path, onnx4, onnx6, [(ONE, 0), (ONE, 1)])
    svc = cli.application.extensions["wood_service4"]
    svc._run = lambda _x: (np.zeros((1, 4), dtype=np.float32),
                           np.asarray([ONE], dtype=np.float32))
    body = classify(cli, jpg((7, 7, 7))).get_json()
    mem = body["memory"]
    assert set(("cos1", "cos2", "margin", "margin_ok", "margin_threshold",
                "accept_cos")).issubset(mem)
    assert mem["margin_ok"] is False and mem["margin"] == pytest.approx(0.0, abs=1e-6)
    assert body["decision"]["state"] == "unknown"
    assert "次近邻过近" in body["decision_reason_zh"]

    st = cli.get("/review/stats").get_json()
    assert st["memory_thresholds"]["memory_margin"] == pytest.approx(0.02)
    assert st["memory_thresholds"]["memory_accept_cos"] == pytest.approx(0.90)
    assert st["memory_margin"] == pytest.approx(0.02)
    assert st["memory_accept_cos"] == pytest.approx(0.90)
    assert "cos1" in st["memory_thresholds"]["rule"]

    card = cli.get("/classifier_card").get_json()
    assert card["decision_policy"]["memory_margin"] == pytest.approx(0.02)
    assert card["memory_guard"]["memory_margin"] == pytest.approx(0.02)
    assert card["memory_guard"]["enabled"] is True
    assert any("margin" in s for s in card["known_limitations"])
