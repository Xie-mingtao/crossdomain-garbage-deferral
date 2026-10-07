"""M10/M12 单测：REST 契约 §7（A1–A5、错误码）、预处理一致性与批量端点。"""

from __future__ import annotations

import io
import json

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper
from PIL import Image

from analysis.lib.probs import to_probs
from analysis.validate_artifact import CLASS_NAMES
from app.serve import (ConfigError, create_app, decode_image, load_app_config, main,
                       preprocess_image)

IMAGE_SIZE = 32


def _make_onnx(path, seed: int = 0):
    """构造最小可行 ONNX：GlobalAveragePool → Gemm，动态 batch。"""
    x = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 3, IMAGE_SIZE, IMAGE_SIZE])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 6])
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "W", "B"], ["logits"], transB=1),
    ]
    rng = np.random.RandomState(seed)
    W = (rng.randn(6, 3) * 1.5).astype(np.float32)
    B = np.array([0.4, -0.3, 0.2, 0.1, -0.5, 0.0], dtype=np.float32)
    inits = [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten()),
             helper.make_tensor("B", TensorProto.FLOAT, B.shape, B.flatten())]
    graph = helper.make_graph(nodes, "tiny_avgpool_gemm", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10   # onnx 1.23 默认 IR 14，超过 onnxruntime 1.30 支持上限（13）
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _make_temp(path, T_src=1.5, T_tgt=2.0):
    payload = {"schema_version": "1.0.0", "run_id": "deadbeef0000-s0", "method": "msp",
               "seed": 0, "members": [{"member_id": 0, "T_src": T_src,
                                        "T_tgt_oracle": T_tgt, "fit": {}}]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _make_png_bytes(size=(64, 48), color=(30, 60, 90), noise=False):
    if noise:
        arr = np.random.default_rng(0).integers(0, 255, (*size[::-1], 3), dtype=np.uint8)
        img = Image.fromarray(arr)
    else:
        img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _cfg(tmp_path, onnx=None, temp=None, ts="src", method="msp",
         threshold=0.0, entropy_threshold=100.0, max_mb=10.0):
    raw = {
        "model": {"method": method, "run_id": "deadbeef0000-s0",
                  "onnx_path": str(onnx if onnx else tmp_path / "missing.onnx"),
                  "backbone": "efficientnet_b0", "image_size": IMAGE_SIZE,
                  "preprocess": f"resize{IMAGE_SIZE}_centercrop_imagenet_norm"},
        "temperature": {"file": str(temp if temp else tmp_path / "missing_temp.json"),
                        "ts_setting": ts},
        "deferral": {"threshold": threshold, "entropy_threshold": entropy_threshold,
                     "estimated_review_rate_pct": None, "work_point_note": "test"},
        "server": {"host": "127.0.0.1", "port": 5000, "max_content_mb": max_mb},
    }
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture()
def trained(tmp_path):
    onnx_path = _make_onnx(tmp_path / "model.onnx")
    temp_path = _make_temp(tmp_path / "temp.json")
    cfg_path = _cfg(tmp_path, onnx=onnx_path, temp=temp_path)
    return cfg_path, load_app_config(cfg_path)


def _client(cfg):
    app, service = create_app(cfg, log_name="serve_test")
    app.config.update(TESTING=True)
    return app.test_client(), service


def _post_image(client, data, method=None, field="image", filename="a.png"):
    form = {field: (io.BytesIO(data), filename)}
    if method is not None:
        form["method"] = method
    return client.post("/predict", data=form, content_type="multipart/form-data")


class TestConfig:
    def test_valid_config_roundtrip(self, trained):
        cfg_path, cfg = trained
        assert cfg["model"]["method"] == "msp"
        assert cfg["temperature"]["ts_setting"] == "src"
        assert cfg["deferral"]["threshold"] == 0.0

    @pytest.mark.parametrize("bad", [
        {"model": {"method": "nope", "run_id": "r", "onnx_path": "x", "image_size": 32}},
        {"model": {"method": "msp", "run_id": "", "onnx_path": "x", "image_size": 32}},
        {"model": {"method": "msp", "run_id": "r", "onnx_path": "x", "image_size": 0}},
        {"deferral": {"threshold": 1.5, "entropy_threshold": 1.0}},
        {"deferral": {"threshold": 0.5, "entropy_threshold": -1.0}},
        {"temperature": {"ts_setting": "bogus"}},
        {"server": {"port": 99999}},
    ])
    def test_bad_configs_rejected(self, tmp_path, bad):
        path = tmp_path / "bad.yaml"
        base = {"model": {"method": "msp", "run_id": "r", "onnx_path": "x", "image_size": 32},
                "temperature": {"ts_setting": "none"}, "deferral": {"threshold": 0.5,
                "entropy_threshold": 1.0}, "server": {"port": 5000}}
        base.update(bad)
        path.write_text(yaml.safe_dump(base), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_app_config(path)

    def test_main_bad_config_exit4(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("model: {method: nope}\n", encoding="utf-8")
        assert main(["--config", str(path)]) == 4


class TestPreprocess:
    def test_matches_torchvision_eval_pipeline_exactly(self):
        import torchvision.transforms as T

        rng = np.random.default_rng(3)
        for shape in [(97, 61, 3), (64, 48, 3), (200, 150, 3)]:
            img = Image.fromarray(rng.integers(0, 255, shape, dtype=np.uint8))
            ours = preprocess_image(img, IMAGE_SIZE)
            ref = T.Compose([T.Resize(int(IMAGE_SIZE * 1.14)), T.CenterCrop(IMAGE_SIZE),
                             T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])(img).numpy()
            assert ours.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
            assert np.abs(ours - ref[None]).max() < 1e-6

    def test_decode_rejects_corrupt_and_tiny(self):
        from app.serve import ImageError
        with pytest.raises(ImageError):
            decode_image(b"not an image")
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (0, 0, 0)).save(buf, format="PNG")
        with pytest.raises(ImageError):
            decode_image(buf.getvalue())


class TestPredict:
    def test_ok_full_fields_and_math(self, trained):
        cfg_path, cfg = trained
        client, service = _client(cfg)
        png = _make_png_bytes()
        r = _post_image(client, png)
        assert r.status_code == 200, r.get_json()
        body = r.get_json()
        assert body["schema_version"] == "1.0.0"
        assert len(body["request_id"]) == 12
        m = body["model"]
        assert m["method"] == "msp" and m["ts_setting"] == "src"
        assert m["run_id"] == "deadbeef0000-s0" and abs(m["T"] - 1.5) < 1e-9
        p = body["prediction"]
        assert p["class_name"] in CLASS_NAMES and 0 <= p["class_id"] < 6
        assert 0.0 < p["confidence_raw"] <= 1.0 and 0.0 < p["confidence_calibrated"] <= 1.0
        # 与直接跑 ONNX + to_probs 的口径逐位对齐（契约 P5）
        x = preprocess_image(decode_image(png), IMAGE_SIZE)
        logits = service._run_logits(x)[0]
        assert p["confidence_raw"] == pytest.approx(float(to_probs(logits).max()), abs=1e-5)
        assert p["confidence_calibrated"] == pytest.approx(
            float(to_probs(logits, 1.5).max()), abs=1e-5)
        u = body["uncertainty"]
        assert u["score_name"] == "msp" and u["mcd_mutual_information"] is None
        assert 0.0 <= u["score"] <= 1.0 and u["entropy"] >= 0.0
        d = body["deferral"]
        assert d["threshold"] == 0.0 and d["decision"] == "accept" and d["reason"] is None
        assert d["estimated_review_budget_used_pct"] is None
        t = body["timing"]
        assert t["total_ms"] >= t["preprocess_ms"] >= 0.0 and t["total_ms"] >= t["inference_ms"]
        assert t["total_ms"] < 500

    def test_defer_when_calibrated_below_threshold(self, tmp_path):
        onnx = _make_onnx(tmp_path / "m.onnx")
        temp = _make_temp(tmp_path / "t.json")
        cfg = load_app_config(_cfg(tmp_path, onnx=onnx, temp=temp, threshold=0.9999))
        client, _ = _client(cfg)
        body = _post_image(client, _make_png_bytes()).get_json()
        assert body["deferral"]["decision"] == "defer"
        assert body["deferral"]["reason"] == "calibrated_confidence_below_threshold"
        assert body["prediction"]["class_name"] in CLASS_NAMES

    def test_ood_guard_unknown(self, tmp_path):
        onnx = _make_onnx(tmp_path / "m.onnx")
        temp = _make_temp(tmp_path / "t.json")
        cfg = load_app_config(_cfg(tmp_path, onnx=onnx, temp=temp, entropy_threshold=1e-9))
        client, _ = _client(cfg)
        body = _post_image(client, _make_png_bytes()).get_json()
        d = body["deferral"]
        assert d["decision"] == "defer" and d["reason"] == "out_of_distribution"
        assert body["prediction"]["class_name"] == "unknown"
        assert body["prediction"]["class_id"] is None       # 契约 A4：不返回伪造类别

    def test_missing_and_corrupt_image_400(self, trained):
        cfg_path, cfg = trained
        client, _ = _client(cfg)
        assert client.post("/predict", data={}, content_type="multipart/form-data").status_code == 400
        r = _post_image(client, b"not an image")
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "invalid_image"

    def test_invalid_method_400(self, trained):
        cfg_path, cfg = trained
        client, _ = _client(cfg)
        r = _post_image(client, _make_png_bytes(), method="foo")
        assert r.status_code == 400 and r.get_json()["error"]["code"] == "invalid_method"
        r2 = _post_image(client, _make_png_bytes(), method="mcd")   # 合法枚举但未部署
        assert r2.status_code == 400 and r2.get_json()["error"]["code"] == "invalid_method"

    def test_payload_too_large_413(self, tmp_path):
        onnx = _make_onnx(tmp_path / "m.onnx")
        temp = _make_temp(tmp_path / "t.json")
        cfg = load_app_config(_cfg(tmp_path, onnx=onnx, temp=temp, max_mb=0.001))
        client, _ = _client(cfg)
        big = _make_png_bytes(size=(256, 256), noise=True)
        assert len(big) > 1024
        r = _post_image(client, big)
        assert r.status_code == 413
        assert r.get_json()["error"]["code"] == "payload_too_large"

    def test_model_not_loaded_422_and_health_degraded(self, tmp_path):
        cfg = load_app_config(_cfg(tmp_path, onnx=tmp_path / "missing.onnx"))
        client, _ = _client(cfg)
        assert client.get("/healthz").get_json()["model_loaded"] is False
        r = _post_image(client, _make_png_bytes())
        assert r.status_code == 422 and r.get_json()["error"]["code"] == "model_not_loaded"

    def test_ts_none_uses_T1_and_no_temp_file(self, tmp_path):
        onnx = _make_onnx(tmp_path / "m.onnx")
        cfg = load_app_config(_cfg(tmp_path, onnx=onnx, temp=None, ts="none"))
        client, _ = _client(cfg)
        body = _post_image(client, _make_png_bytes()).get_json()
        assert body["model"]["T"] == 1.0
        assert body["prediction"]["confidence_raw"] == pytest.approx(
            body["prediction"]["confidence_calibrated"], abs=1e-9)

    def test_temp_missing_T_null_422(self, tmp_path):
        onnx = _make_onnx(tmp_path / "m.onnx")
        temp = tmp_path / "t.json"
        payload = {"members": [{"member_id": 0, "T_src": None, "T_tgt_oracle": None}]}
        temp.write_text(json.dumps(payload), encoding="utf-8")
        cfg = load_app_config(_cfg(tmp_path, onnx=onnx, temp=temp))
        client, _ = _client(cfg)
        r = _post_image(client, _make_png_bytes())
        assert r.status_code == 422 and r.get_json()["error"]["code"] == "model_not_loaded"


class TestMeta:
    def test_healthz_and_model_card(self, trained):
        cfg_path, cfg = trained
        client, _ = _client(cfg)
        h = client.get("/healthz").get_json()
        # D-53: /healthz now also carries the inference-worker/thread report. Assert the
        # stable contract keys rather than a whole-dict equality, so adding diagnostics
        # fields does not break this test, then assert the thread report shape.
        assert h["status"] == "ok"
        assert h["model_loaded"] is True
        assert h["run_id"] == "deadbeef0000-s0"
        required = {"active_threads", "request_threads", "worker_alive",
                    "worker_ident", "worker_ok", "worker_err", "worker_timeout",
                    "worker_queue_depth", "worker_busy_s", "pinned",
                    "omp_wait_policy", "os_threads", "cpu_seconds"}
        assert required <= set(h["threads"]), sorted(set(h["threads"]))
        assert h["threads"]["worker_alive"] is True
        assert h["threads"]["pinned"] is True
        assert h["threads"]["omp_wait_policy"] == "PASSIVE"
        card = client.get("/model_card").get_json()
        assert card["run_id"] == "deadbeef0000-s0"
        assert card["training_data"]["classes"] == CLASS_NAMES
        assert any("单模型 ONNX" in s for s in card["known_limitations"])
        assert card["deferral"]["threshold"] == 0.0
        assert "temperature_fit" in card

    def test_index_served(self, trained):
        cfg_path, cfg = trained
        client, _ = _client(cfg)
        r = client.get("/")
        assert r.status_code == 200
        text = r.get_data(as_text=True)
        assert "过度自信与选择性弃权" in text
        assert "垃圾分类系统" not in text

    def test_predict_batch_ok_and_limit(self, trained):
        cfg_path, cfg = trained
        client, _ = _client(cfg)
        form = {"images": [(io.BytesIO(_make_png_bytes()), "a.png"),
                           (io.BytesIO(_make_png_bytes(color=(200, 10, 10))), "b.png")]}
        r = client.post("/predict_batch", data=form, content_type="multipart/form-data")
        body = r.get_json()
        assert r.status_code == 200 and body["count"] == 2
        assert [x["index"] for x in body["results"]] == [0, 1]
        form33 = {"images": [(io.BytesIO(_make_png_bytes()), f"{i}.png") for i in range(33)]}
        r33 = client.post("/predict_batch", data=form33, content_type="multipart/form-data")
        assert r33.status_code == 400
        assert r33.get_json()["error"]["code"] == "batch_too_large"

    def test_check_cli(self, trained, tmp_path):
        cfg_path, cfg = trained
        assert main(["--config", str(cfg_path), "--check"]) == 0
        bad = _cfg(tmp_path, onnx=tmp_path / "missing.onnx")
        assert main(["--config", str(bad), "--check"]) == 2


# ---------- 研究面板口径：离线拟合温度（仅供展示，不参与任何推理） ----------


def _bare_service(run_id):
    """不装载 ONNX 的空壳服务，用于单测私有方法（避开 onnxruntime）。"""
    from app.serve import ModelService

    svc = ModelService.__new__(ModelService)
    svc.cfg = {"model": {"run_id": run_id}}
    return svc


def test_peek_fitted_temperature_reads_artifact(tmp_path, monkeypatch):
    from app import serve

    run_id = "demo-run-s0"
    p = tmp_path / "artifacts" / "temperatures" / (run_id + ".json")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"members": [{"T_src": 1.5, "T_tgt_oracle": 2.5, "note": "x"}]}),
                 encoding="utf-8")
    monkeypatch.setattr(serve, "project_path", lambda q: tmp_path / q)
    out = _bare_service(run_id)._peek_fitted_temperature()
    assert out["primary"] == "src"                      # src 为源域口径，优先于 oracle
    assert out["T"] == 1.5
    assert out["settings"] == {"src": 1.5, "tgt_oracle": 2.5}
    assert out["source"].endswith(run_id + ".json")


def test_peek_fitted_temperature_missing_or_bad(tmp_path, monkeypatch):
    from app import serve

    monkeypatch.setattr(serve, "project_path", lambda q: tmp_path / q)
    assert _bare_service("absent-s0")._peek_fitted_temperature() is None
    p = tmp_path / "artifacts" / "temperatures" / "bad-s0.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("not json", encoding="utf-8")
    assert _bare_service("bad-s0")._peek_fitted_temperature() is None
    p.write_text(json.dumps({"members": [{"note": "no T"}]}), encoding="utf-8")
    assert _bare_service("bad-s0")._peek_fitted_temperature() is None
    p.write_text(json.dumps({"members": [{"T_src": -1.0}]}), encoding="utf-8")
    assert _bare_service("bad-s0")._peek_fitted_temperature() is None
    p.write_text(json.dumps({"members": [{"T_src": "nan"}]}), encoding="utf-8")
    assert _bare_service("bad-s0")._peek_fitted_temperature() is None


def test_calibration_variants_from_logits():
    """三态校准必须与 to_probs 同口径（契约 P5：概率唯一出口）。"""
    svc = _bare_service("demo-run-s0")
    svc.temperature_fit = {"settings": {"src": 1.5, "tgt_oracle": 3.0}, "primary": "src"}
    logits = np.array([3.0, 1.0, 0.0, -1.0, -2.0, -3.0], dtype=np.float32)
    out = svc._calibration_variants(logits)
    assert set(out) == {"src", "tgt_oracle"}
    p_raw = to_probs(logits)
    top = CLASS_NAMES[0]
    assert out["src"]["probs"][top] < float(p_raw[0])         # T>1 一定把分布压平
    assert out["tgt_oracle"]["probs"][top] < out["src"]["probs"][top]
    for name in ("src", "tgt_oracle"):
        assert abs(sum(out[name]["probs"].values()) - 1.0) < 1e-4
    direct = to_probs(logits, 3.0)
    assert out["tgt_oracle"]["probs"][top] == pytest.approx(float(direct[0]), abs=1e-6)


def test_calibration_variants_none_without_fit():
    svc = _bare_service("x")
    svc.temperature_fit = None
    assert svc._calibration_variants(np.zeros(6, dtype=np.float32)) is None
    svc.temperature_fit = {"settings": {}}
    assert svc._calibration_variants(np.zeros(6, dtype=np.float32)) is None



# ---------- D-55：CORS 白名单（供 Cloudflare Pages 静态页跨域调用真实推理） ----------

CORS_ORIGIN = "https://wood-demo.pages.dev"


def _cfg_with_cors(tmp_path, origins, onnx=None, temp=None):
    """把 cors_origins 写进一份合法配置：None = 删除该键（验默认值）。"""
    cfg_path = _cfg(tmp_path, onnx=onnx, temp=temp)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if origins is None:
        raw["server"].pop("cors_origins", None)
    else:
        raw["server"]["cors_origins"] = origins
    out = tmp_path / "app_cors.yaml"
    out.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return out


@pytest.fixture()
def trained_cors(tmp_path):
    onnx_path = _make_onnx(tmp_path / "model_cors.onnx")
    temp_path = _make_temp(tmp_path / "temp_cors.json")
    p = _cfg_with_cors(tmp_path, [CORS_ORIGIN, "http://127.0.0.1:5080"],
                       onnx=onnx_path, temp=temp_path)
    return load_app_config(p)


class TestCorsConfig:
    def test_default_is_empty_list(self, tmp_path):
        cfg_path = _cfg(tmp_path)
        assert load_app_config(cfg_path)["server"]["cors_origins"] == []

    def test_valid_origins_roundtrip(self, tmp_path):
        cfg = load_app_config(_cfg_with_cors(
            tmp_path, ["http://127.0.0.1:5080", CORS_ORIGIN]))
        assert cfg["server"]["cors_origins"] == ["http://127.0.0.1:5080", CORS_ORIGIN]

    @pytest.mark.parametrize("bad", [
        CORS_ORIGIN,                      # 字符串而非列表
        [123],                            # 非字符串元素
        ["wood-demo.pages.dev"],          # 缺 scheme
        ["https://a.example/path"],       # 带路径
        ["*"],                            # 不支持通配符
    ])
    def test_bad_origins_rejected(self, tmp_path, bad):
        with pytest.raises(ConfigError):
            load_app_config(_cfg_with_cors(tmp_path, bad))


class TestCorsHeaders:
    def test_whitelisted_origin_echoed(self, trained_cors):
        client, _ = _client(trained_cors)
        r = client.get("/healthz", headers={"Origin": CORS_ORIGIN})
        assert r.headers.get("Access-Control-Allow-Origin") == CORS_ORIGIN
        assert r.headers.get("Vary") == "Origin"
        assert r.headers.get("Access-Control-Allow-Methods") == "GET, POST, OPTIONS"

    def test_non_whitelisted_origin_gets_nothing(self, trained_cors):
        client, _ = _client(trained_cors)
        r = client.get("/healthz", headers={"Origin": "https://evil.example"})
        assert "Access-Control-Allow-Origin" not in r.headers

    def test_no_origin_gets_nothing(self, trained_cors):
        client, _ = _client(trained_cors)
        r = client.get("/healthz")
        assert "Access-Control-Allow-Origin" not in r.headers

    @pytest.mark.parametrize("route", ["/classify", "/predict", "/review", "/classifier_card"])
    def test_options_preflight_ok(self, trained_cors, route):
        client, _ = _client(trained_cors)
        r = client.options(route, headers={
            "Origin": CORS_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,ngrok-skip-browser-warning",
        })
        assert 200 <= r.status_code < 300, route + " 预检非 2xx"
        assert r.headers.get("Access-Control-Allow-Origin") == CORS_ORIGIN
        allow = r.headers.get("Access-Control-Allow-Headers", "")
        assert "ngrok-skip-browser-warning" in allow and "Content-Type" in allow

    def test_cors_does_not_change_response_bodies(self, trained_cors):
        """加不加 Origin，返回体必须逐字段相同（只能多响应头）。"""
        client, _ = _client(trained_cors)
        png = _make_png_bytes()
        plain = _post_image(client, png).get_json()
        form = {"image": (io.BytesIO(png), "a.png")}
        crossed = client.post("/predict", data=form, content_type="multipart/form-data",
                              headers={"Origin": CORS_ORIGIN})
        assert crossed.headers.get("Access-Control-Allow-Origin") == CORS_ORIGIN
        drop = {"request_id", "timing"}
        strip = lambda d: {k: v for k, v in d.items() if k not in drop}   # noqa: E731
        assert strip(crossed.get_json()) == strip(plain)
        card = client.get("/model_card", headers={"Origin": CORS_ORIGIN})
        assert card.headers.get("Access-Control-Allow-Origin") == CORS_ORIGIN
        assert card.get_json()["run_id"] == "deadbeef0000-s0"
