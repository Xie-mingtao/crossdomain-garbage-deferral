"""tests/app4：契约 v2 的 /classify 字段、unknown 路径、细类头、多目标回退、模型卡。

覆盖：
- /classify v2 全字段（image_sha1/coarse4/fine/detections/n_items/decision_reason_zh/
  timing_ms/research6/fallback）；
- unknown 三态与 coarse4.code='unknown' + label_zh='无法识别'；
- accept_memory 时 coarse4/memory 采用人工结论；
- 细类头可用（12 类微型 ONNX）与缺失（fine=null）两条路径；
- /classifier_card v2 形状；/predict 六类研究线回归不变。
"""

from __future__ import annotations

import io
import json

import pytest

from tests.app4._helpers4 import (EMBED_DIM, IMAGE_SIZE, app_config, c4_config, classify,
                                  make_client, jpg, tiny_onnx_logits_emb, tiny_onnx_research6)
from analysis.validate_artifact import CLASS_NAMES

V2_KEYS = ("schema_version", "image_sha1", "fallback", "model", "coarse4", "fine",
           "decision", "decision_reason_zh", "memory", "detections", "n_items", "guidance",
           "research6", "timing_ms")
LEGACY_KEYS = ("sha1", "prediction", "hint", "review", "timing", "schema_version")


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4v2")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


@pytest.fixture(scope="module")
def onnx12(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx12")
    return tiny_onnx_logits_emb(d / "tiny12.onnx", classes=12)


@pytest.fixture(scope="module")
def onnx6(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx6")
    return tiny_onnx_research6(d / "tiny6.onnx")


@pytest.fixture()
def service(onnx4, tmp_path):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image)


# ---------------------------------------------------------------- 字段形状
def test_classify_v2_has_all_fields(service):
    out = service.classify(jpg((200, 60, 60)))
    for k in V2_KEYS + LEGACY_KEYS:
        assert k in out, "缺字段 " + k
    assert out["schema_version"] == 2
    assert out["image_sha1"] == out["sha1"] and len(out["sha1"]) == 16
    assert out["decision"]["state"] in ("accept", "accept_memory", "unknown")
    assert isinstance(out["decision_reason_zh"], str) and out["decision_reason_zh"]
    assert out["fallback"] is True                      # 无检测/细类权重 -> 降级（如实标注）
    assert out["fallback_detail"]["detector_loaded"] is False
    assert out["fallback_detail"]["fine_head_loaded"] is False
    assert "detector_unavailable:full_image_fallback" in out["fallback_detail"]["reasons"]

    probs = out["coarse4"]["probs"]
    assert list(probs) == ["recyclable", "hazardous", "kitchen", "residual"]
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert out["coarse4"]["code"] in ("recyclable", "hazardous", "kitchen", "residual",
                                      "unknown")
    assert out["coarse4"]["label_zh"] and out["coarse4"]["label_en"]
    assert 0.0 <= out["coarse4"]["conf"] <= 1.0

    assert out["fine"] is None                          # 细类权重缺失 -> null，不报错
    assert out["model"]["tau_conf"] == 0.60 and out["model"]["tau_ent"] == 1.20
    assert out["model"]["calibrated"] is False
    assert out["timing_ms"]["total"] >= out["timing_ms"]["preprocess"] >= 0.0
    assert out["research6"] is None                     # 由 app.serve 注入，服务层为 None


def test_detections_full_image_fallback(service):
    out = service.classify(jpg((10, 20, 30), size=(70, 50)))
    assert out["n_items"] == 1
    assert len(out["detections"]) == 1
    det = out["detections"][0]
    assert det["box"] == [0, 0, 70, 50]                 # 覆盖全图
    assert det["code"] == out["coarse4"]["code"]
    assert det["coarse4"] == out["coarse4"]["code"]
    assert det["label_zh"] == out["coarse4"]["label_zh"]
    assert det["score"] == pytest.approx(out["coarse4"]["conf"])
    assert out["detection_backend"] == "full_image_fallback"
    assert "n_items=1" in out["detection_note"]


def test_guidance_v2_shape(service):
    service.cfg["tau_conf"] = 0.0                       # 永不弃权
    service.cfg["tau_entropy"] = 100.0
    out = service.classify(jpg((30, 140, 250)))
    assert out["decision"]["state"] == "accept"
    g = out["guidance"]
    assert g is not None
    assert set(("title_zh", "steps_zh", "bin_color")).issubset(g)
    assert g["title_zh"].endswith("投放指引")
    assert isinstance(g["steps_zh"], list) and len(g["steps_zh"]) >= 3
    assert all(isinstance(s, str) and s for s in g["steps_zh"])
    assert g["bin_color"].startswith("#")
    assert g["category_zh"] == out["coarse4"]["label_zh"]


def test_unknown_path_shape(service):
    service.cfg["tau_conf"] = 0.9999                    # 强制弃权
    service.cfg["tau_entropy"] = 1e-6
    out = service.classify(jpg((7, 8, 9)))
    assert out["decision"]["state"] == "unknown"
    assert out["decision"]["needs_review"] is True
    assert out["coarse4"]["code"] == "unknown"
    assert out["coarse4"]["label_zh"] == "无法识别"
    assert out["coarse4"]["conf"] < 0.9999
    assert out["fine"] is None
    assert out["guidance"] is None
    assert out["memory"]["hit"] is False and out["memory"]["cos"] is None
    assert out["detections"][0]["code"] == "unknown"
    assert out["n_items"] == 1


def test_tta_triggered_response_is_json_serializable(service):
    """低置信触发 TTA 时，probs 必须已从 ndarray 转为 JSON 数组（防线上 500）。"""
    service.cfg["tau_conf"] = 0.9999
    service.cfg["tau_entropy"] = 1e-6
    service.tta_enabled = True
    out = service.classify(jpg((7, 8, 9)))
    assert out["tta"] is not None and "error" not in out["tta"]
    assert isinstance(out["tta"]["probs"], list)
    assert len(out["tta"]["probs"]) == 4
    json.dumps(out, ensure_ascii=False)


def test_accept_memory_uses_human_label_and_fine(service):
    service.cfg["tau_conf"] = 0.9999
    service.cfg["tau_entropy"] = 1e-6
    img = jpg((11, 22, 33))
    first = service.classify(img)
    assert first["decision"]["state"] == "unknown"
    service.store.submit_review(first["sha1"], 1, human_fine="battery")
    again = service.classify(img)
    assert again["decision"]["state"] == "accept_memory"
    assert again["coarse4"]["code"] == "hazardous"
    assert again["coarse4"]["label_zh"] == "有害垃圾"
    assert again["coarse4"]["conf"] == pytest.approx(again["memory"]["cos"])
    assert again["memory"]["hit"] is True
    assert again["memory"]["label_zh"] == "有害垃圾"
    assert again["memory"]["source"] == first["sha1"]
    assert "记忆" in again["decision_reason_zh"]
    assert again["guidance"]["title_zh"] == "有害垃圾投放指引"


# ---------------------------------------------------------------- 细类头
def test_fine_head_payload_when_weight_present(onnx4, onnx12, tmp_path):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4, fine_onnx_path=str(onnx12), fine_run_id="tiny-s0-fine")
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    assert svc.fine.loaded and svc.fine.load_error is None
    assert svc.fine.backend == "onnx"
    out = svc.classify(jpg((90, 120, 30)))
    fine = out["fine"]
    assert fine is not None
    from app import taxonomy4
    assert fine["code"] in taxonomy4.fine_codes()
    assert fine["label_zh"] and fine["label_en"]
    assert len(fine["topk"]) == 3
    for item in fine["topk"]:
        assert set(("code", "label_zh", "label_en", "conf")).issubset(item)
    # 细类 top1 与契约 topk[0] 一致
    assert fine["code"] == fine["topk"][0]["code"]
    assert fine["source"] == "model"
    # 细类所属大类与 12->4 映射一致
    assert taxonomy4.fine_to_coarse4(fine["code"]) in taxonomy4.COARSE4_CODES


def test_fine_head_missing_is_null_without_error(service):
    assert service.fine.loaded is False
    assert service.fine.load_error
    out = service.classify(jpg((50, 50, 50)))
    assert out["fine"] is None


# ---------------------------------------------------------------- REST
@pytest.fixture()
def client(onnx4, onnx6, tmp_path):
    return make_client(app_config(tmp_path, c4_config(tmp_path, onnx4), onnx6=onnx6))


def test_route_classify_v2_and_research6(client):
    r = classify(client, jpg((12, 200, 90)))
    assert r.status_code == 200
    body = r.get_json()
    assert body["schema_version"] == 2
    assert body["image_sha1"] == body["sha1"]
    r6 = body["research6"]
    assert isinstance(r6, dict)
    assert r6["raw_top1"]["class_name"] in CLASS_NAMES
    assert set(r6["calibrated_probs"]) == set(CLASS_NAMES)
    assert sum(r6["calibrated_probs"].values()) == pytest.approx(1.0, abs=1e-4)
    assert r6["entropy"] > 0.0 and r6["T"] == 1.0
    assert "temperature_fit" in r6                  # 服务口径 T 与离线拟合 T 分开暴露
    assert set(r6["raw_probs"]) == set(CLASS_NAMES)       # 未校准分布（三态条的第一根）
    assert "calibration_variants" in r6                   # 无温度文件时为 None
    assert r6["tau_conf"] > 0.0 and r6["tau_ent"] > 0.0     # 六类线自己的阈值
    assert r6["decision"] in ("accept", "defer")
    assert body["timing_ms"]["total"] >= 0.0


def test_route_classify_unknown_path(onnx4, onnx6, tmp_path):
    cfg4 = c4_config(tmp_path, onnx4, tau_conf=0.9999, tau_entropy=1e-6)
    cli = make_client(app_config(tmp_path, cfg4, onnx6=onnx6))
    body = classify(cli, jpg((3, 3, 3))).get_json()
    assert body["decision"]["state"] == "unknown"
    assert body["coarse4"]["code"] == "unknown"
    assert body["coarse4"]["label_zh"] == "无法识别"
    assert body["fine"] is None
    assert body["decision_reason_zh"]


def test_route_classifier_card_v2_shape(client):
    card = client.get("/classifier_card").get_json()
    assert "run_id" in card and "backbone" in card
    assert card["calibrated"] is False
    assert card["gbt_standard"] == "GB/T 19095-2019"
    assert len(card["fine_space"]) == 12
    assert len(card["coarse4_map"]) == 12
    assert set(card["coarse4_map"].values()) <= {"recyclable", "hazardous", "kitchen",
                                                 "residual"}
    assert isinstance(card["coverage_gaps"], list) and len(card["coverage_gaps"]) >= 4
    assert isinstance(card["known_limitations"], list)
    assert any("多目标" in s for s in card["known_limitations"])
    assert card["fine_head"]["loaded"] is False
    assert card["detector"]["loaded"] is False
    # 历史字段仍在
    assert len(card["mapping_12_to_4"]) == 12
    assert card["gb_standard"]["code"] == "GB/T 19095-2019"


def test_predict_regression_unchanged(client):
    """六类研究线 /predict 的返回体一字不改（契约 §7）。"""
    r = client.post("/predict", data={"image": (io.BytesIO(jpg((1, 2, 3))), "a.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["schema_version"] == "1.0.0"
    assert set(("model", "prediction", "uncertainty", "deferral", "timing")).issubset(body)
    assert body["model"]["method"] == "msp"
    assert body["deferral"]["decision"] in ("accept", "defer")
    assert "coarse4" not in body and "detections" not in body

# ---------------------------------------------------------------- 配置读取（configs/app.yaml）
def _write_cfg(tmp_path, classifier4_yaml: str, name: str = "app.yaml"):
    path = tmp_path / name
    path.write_text(
        "model:\n"
        "  method: msp\n"
        "  run_id: tiny-6cls\n"
        "  onnx_path: artifacts/models/none.onnx\n"
        "  backbone: efficientnet_b0\n"
        "  image_size: 224\n"
        "temperature:\n"
        "  ts_setting: none\n"
        "  file: null\n"
        "deferral:\n"
        "  threshold: 0.5\n"
        "  entropy_threshold: 1.6\n"
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 5096\n"
        "  max_content_mb: 10\n"
        "classifier4:\n" + classifier4_yaml, encoding="utf-8")
    return path


def test_config_reads_lead_keys_without_hardcoding(tmp_path):
    """configs/app.yaml 的 detect_*/fine_* 必须走配置读取（不得硬编码路径）。"""
    from app.serve import load_app_config
    path = _write_cfg(
        tmp_path,
        "  enabled: true\n"
        "  onnx_path: artifacts/clf4/models/gcnet_eb3.onnx\n"
        "  run_id: gcnet_eb3-s0\n"
        "  fine_enabled: true\n"
        "  fine_run_id: gcnet_eb3-s7-fine\n"
        "  fine_onnx_path: artifacts/other/gcnet-fine.onnx\n"
        "  fine_fallback_run: gcnet_eb3-s3-fine\n"
        "  detect_enabled: false\n"
        "  detect_weights: artifacts/other/detect4_taco.pt\n"
        "  detect_image_size: 320\n"
        "  detect_score_threshold: 0.42\n"
        "  detect_max_items: 7\n")
    c = load_app_config(path)["classifier4"]
    assert c["fine_enabled"] is True
    assert c["fine_run_id"] == "gcnet_eb3-s7-fine"
    assert c["fine_fallback_run"] == "gcnet_eb3-s3-fine"
    assert c["fine_onnx_path"] == "artifacts/other/gcnet-fine.onnx"
    assert c["detector_enabled"] is False
    assert c["detector_checkpoint_path"] == "artifacts/other/detect4_taco.pt"
    assert c["detector_image_size"] == 320
    assert c["detector_conf"] == pytest.approx(0.42)
    assert c["detector_max_items"] == 7


def test_config_accepts_legacy_detector_aliases(tmp_path):
    from app.serve import load_app_config
    path = _write_cfg(
        tmp_path,
        "  enabled: true\n"
        "  onnx_path: artifacts/clf4/models/gcnet_eb3.onnx\n"
        "  run_id: gcnet_eb3-s0\n"
        "  detector_enabled: false\n"
        "  detector_conf: 0.11\n"
        "  detector_max_items: 3\n", name="legacy.yaml")
    c = load_app_config(path)["classifier4"]
    assert c["detector_enabled"] is False
    assert c["detector_conf"] == pytest.approx(0.11)
    assert c["detector_max_items"] == 3
    assert c["detector_checkpoint_path"] == "artifacts/clf4/models/detect4_taco.pt"


def test_service_consumes_config_paths(onnx4, tmp_path):
    """服务层必须按配置去解析 checkpoint / 细类 run，不得写死路径。"""
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4,
                    detector_checkpoint_path=str(tmp_path / "c.pt"),
                    detector_image_size=320, detector_conf=0.42, detector_max_items=7,
                    fine_onnx_path=str(tmp_path / "f.onnx"),
                    fine_fallback_run="gcnet_eb3-s3-fine")
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    assert svc.detector.checkpoint == str(tmp_path / "c.pt")
    assert svc.detector.config_image_size == 320
    assert svc.detector.conf_thr == pytest.approx(0.42)
    assert svc.detector.max_items == 7
    assert svc.fine.fallback_run == "gcnet_eb3-s3-fine"
    assert svc.fine._explicit == str(tmp_path / "f.onnx")
    assert svc.fine.loaded is False and svc.fine.load_error
