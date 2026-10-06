"""tests/app4：四分类服务与 REST 路由（/classify、/review 闭环、/classifier_card）。

用**自建微型 ONNX**（4 类 + 8 维画像）跑通全链路，不依赖 40 MB 的真实 GCNet-EB3；
真实模型的等价验证由 tests/clf4/test_clf4_models.py 的导出往返测试承担。
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from app.classify4 import Classifier4NotLoaded, Classifier4Service, UNKNOWN_LABEL
from app.review_store import ReviewStore
from app.serve import decode_image, preprocess_image

EMBED_DIM = 8
IMAGE_SIZE = 32
TINY_CLASSES = 4


def _jpg(color, size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def tiny_onnx(tmp_path_factory):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, EMBED_DIM, 3, stride=2, padding=1)
            self.fc = nn.Linear(EMBED_DIM, TINY_CLASSES)

        def forward(self, x):
            f = torch.flatten(nn.functional.adaptive_avg_pool2d(torch.relu(self.conv(x)), 1), 1)
            return self.fc(f), f

    model = Tiny().eval()
    out = tmp_path_factory.mktemp("onnx") / "tiny.onnx"
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model, dummy, str(out), input_names=["input"],
                          output_names=["logits", "embedding"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"},
                                        "embedding": {0: "batch"}}, dynamo=False)
    return out


@pytest.fixture()
def c4_cfg(tiny_onnx, tmp_path):
    return {
        "enabled": True, "onnx_path": str(tiny_onnx), "run_id": "tiny-gcnet-s0",
        "backbone": "gcnet_eb3", "image_size": IMAGE_SIZE,
        "tau_conf": 0.60, "tau_entropy": 1.20,
        "memory_accept_cos": 0.90, "memory_hint_cos": 0.95, "calibrated": False,
        "review_dir": str(tmp_path / "review"),
    }


@pytest.fixture()
def service(c4_cfg):
    store = ReviewStore(c4_cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(c4_cfg, store, preprocess_image, decode_image)


# ---------------------------------------------------------------- 服务层
def test_service_loads_and_classifies(service):
    assert service.loaded, service.load_error
    out = service.classify(_jpg((200, 60, 60)))
    assert out["schema_version"] == 2          # 契约 v2（additive；历史字段见 test_classify4_v2）
    assert out["image_sha1"] == out["sha1"]
    assert out["prediction"]["confidence"] > 0
    assert len(out["prediction"]["topk"]) == 4
    assert out["decision"]["state"] in ("accept", "unknown", "accept_memory")
    assert out["review"]["image_url"] == f"/review/image/{out['sha1']}"
    assert out["timing"]["total_ms"] >= 0
    if out["decision"]["state"] == "unknown":
        assert out["prediction"]["category"] is None
        assert out["prediction"]["category_zh"] == UNKNOWN_LABEL
        assert out["guidance"] is None
        assert out["prediction"]["model_guess"] is not None      # 猜测降级为次要 chip
    else:
        assert out["guidance"] is not None


def test_service_reports_missing_onnx(tmp_path):
    cfg = {"onnx_path": str(tmp_path / "nope.onnx"), "review_dir": str(tmp_path / "r")}
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    assert not svc.loaded and "不存在" in svc.load_error
    with pytest.raises(Classifier4NotLoaded):
        svc.classify(_jpg((1, 1, 1)))


def test_closed_loop_memory_accepts_after_human_review(c4_cfg):
    """同一图片：人工确认后再次识别 -> 原型记忆命中（cos≈1）并采用人工标签。"""
    # 强制进入弃权分支（阈值写死，保证确定性，不依赖随机网络的置信度）
    cfg = dict(c4_cfg, tau_conf=0.9999, tau_entropy=1e-6)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    img = _jpg((30, 140, 250))
    first = svc.classify(img)
    assert first["decision"]["state"] == "unknown" and first["decision"]["needs_review"] is True
    assert first["guidance"] is None and first["prediction"]["category_zh"] == UNKNOWN_LABEL
    svc.store.submit_review(first["sha1"], 1)
    second = svc.classify(img)
    assert second["sha1"] == first["sha1"]
    assert second["decision"]["state"] == "accept_memory"
    assert second["prediction"]["category_id"] == 1
    assert second["memory"]["hit"] is True
    assert second["memory"]["cos"] >= 0.90
    assert second["decision"]["needs_review"] is False
    assert second["guidance"]["category"] == "hazardous"


def test_memory_override_when_accept_but_memory_conflicts(c4_cfg):
    """D-36：模型自信 accept 但人工确认的近邻画像类别冲突 -> 记忆覆盖模型结论。

    修复前这里只产出 hint（提示 chip）、模型结论不变——即「自信答错时人工改判永远
    不生效」，是用户实拍反馈的根因（不锈钢盆被自信判成有害垃圾）。
    """
    cfg = dict(c4_cfg, tau_conf=0.0, tau_entropy=100.0)     # 永不弃权 -> 恒走 accept
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    img = _jpg((90, 90, 90))
    out = svc.classify(img)
    assert out["decision"]["state"] == "accept"
    pred = out["prediction"]["category_id"]
    svc.store.submit_review(out["sha1"], (pred + 1) % 4)
    again = svc.classify(img)
    assert again["decision"]["state"] == "accept_memory"         # 记忆覆盖
    assert again["memory"]["override"] is True
    assert again["memory"]["hit"] is True
    assert again["memory"]["cos"] >= 0.90
    assert again["prediction"]["category_id"] == (pred + 1) % 4  # 采用人工结论
    assert again["decision"]["assert_note"] == "memory_override_overconfident"
    assert "过度自信" in again["decision_reason_zh"]
    assert again["hint"] is None


def test_memory_hint_when_override_disabled(c4_cfg):
    """覆盖关闭（memory_override_cos<=0）时保留历史 hint 语义：只提示、不改结论。"""
    cfg = dict(c4_cfg, tau_conf=0.0, tau_entropy=100.0, memory_override_cos=0.0)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    img = _jpg((70, 120, 30))
    out = svc.classify(img)
    pred = out["prediction"]["category_id"]
    svc.store.submit_review(out["sha1"], (pred + 1) % 4)
    again = svc.classify(img)
    assert again["decision"]["state"] == "accept"
    assert again["memory"]["override"] is False
    assert again["memory"]["n_prototypes"] == 1        # D-36：记忆块如实回显库大小
    assert again["prediction"]["category_id"] == pred  # 模型结论不被记忆改写
    assert again["hint"] is not None and again["hint"]["category_id"] == (pred + 1) % 4


def test_classifier_card_has_mapping_and_coverage(service):
    card = service.card()
    assert len(card["mapping_12_to_4"]) == 12
    assert card["gb_standard"]["code"] == "GB/T 19095-2019"
    assert card["output_schema"]["order"] == ["recyclable", "hazardous", "kitchen", "residual"]
    assert len(card["coverage"]["uncovered_notes"]) == 4
    assert any("无覆盖" in v for v in card["coverage"]["uncovered_notes"].values())
    assert card["model_loaded"] is True
    assert "review_stats" in card


# ---------------------------------------------------------------- REST 路由
@pytest.fixture()
def client(c4_cfg, tmp_path):
    from app.serve import create_app
    cfg = {
        "model": {"method": "msp", "run_id": "tiny-6cls", "onnx_path": str(tmp_path / "no6.onnx"),
                  "backbone": "efficientnet_b0", "image_size": IMAGE_SIZE, "preprocess": "tiny"},
        "temperature": {"ts_setting": "none", "file": ""},
        "deferral": {"threshold": 0.5, "entropy_threshold": 1.6,
                     "estimated_review_rate_pct": None, "work_point_note": ""},
        "server": {"host": "127.0.0.1", "port": 5099, "max_content_mb": 10},
        "classifier4": c4_cfg,
    }
    app, _svc = create_app(cfg, log_name="serve4_test")
    app.config.update(TESTING=True)
    return app.test_client()


def test_route_classify_and_review_closed_loop(client):
    r = client.post("/classify", data={"image": (io.BytesIO(_jpg((12, 200, 90))), "a.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["schema_version"] == 2 and "request_id" in body
    sha1 = body["sha1"]
    r2 = client.get(f"/review/image/{sha1}")
    assert r2.status_code == 200 and r2.mimetype == "image/jpeg"

    rv = client.post("/review", json={"sha1": sha1, "category": "kitchen", "note": "菜叶",
                                      "reviewer": "tester"})
    assert rv.status_code == 200
    jv = rv.get_json()
    assert jv["status"] == "reviewed" and jv["stats"]["n_reviewed"] >= 1

    q = client.get("/review/queue?status=reviewed").get_json()
    assert q["count"] >= 1 and q["items"][0]["human_category_zh"] == "厨余垃圾"
    assert q["items"][0]["image_url"].startswith("/review/image/")

    st = client.get("/review/stats").get_json()["stats"]
    assert st["n_records"] >= 1 and 0.0 <= st["review_trigger_rate"] <= 1.0
    assert 0.0 <= st["human_agreement_rate"] <= 1.0
    assert len(st["confusion_predicted_by_human"]) == 4

    card = client.get("/classifier_card").get_json()
    assert card["mapping_12_to_4"] and card["decision_policy"]["tau_conf"] == 0.60

    again = client.post("/classify", data={"image": (io.BytesIO(_jpg((12, 200, 90))), "a.jpg")},
                        content_type="multipart/form-data").get_json()
    assert again["sha1"] == sha1


def test_route_errors(client):
    assert client.post("/classify", data={}, content_type="multipart/form-data"
                       ).status_code == 400
    bad = client.post("/review", json={"sha1": "zz", "category": "not-a-class"})
    assert bad.status_code == 400 and bad.get_json()["error"]["code"] == "invalid_review"
    assert client.post("/review", json={"category": 0}).status_code == 400
    assert client.get("/review/queue?status=bogus").status_code == 400
    assert client.get("/review/image/zzzz").status_code == 400      # 非十六进制 -> 400
    assert client.get("/review/image/deadbeef").status_code == 404  # 合法但不存在 -> 404
    assert client.get("/review/image/../../etc/passwd").status_code == 404


def test_predict_is_unchanged_when_model_missing(client):
    r = client.post("/predict", data={"image": (io.BytesIO(_jpg((1, 2, 3))), "a.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 422
    assert r.get_json()["error"]["code"] == "model_not_loaded"
    assert client.get("/healthz").status_code == 200


def test_dashboard_and_legacy_routes(client):
    assert client.get("/dashboard").status_code in (200, 404)
    assert client.get("/legacy").status_code in (200, 404)
    assert client.get("/").status_code == 200
