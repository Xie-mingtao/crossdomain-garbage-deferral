"""app/serve.py 消费自动增量版本指针（docs/52）：current.json + sha1 整数桶 canary。

全部用 stub ``Classifier4Service``：本组用例的断言点是「请求被路由到哪份服务」，
与模型前向无关，所以不加载真实/微型 ONNX。

钉死的行为
----------
- 路由桶 = ``int(sha1[:8], 16) % 1000``，sha1 = ``sha1_16(图片字节)``：同图恒同桶；
- canary_share = 0 恒基线；= 1 恒 auto；0~1 之间按桶稳定分流；
- 指针缺失/损坏 -> 基线 + ``/healthz.auto_model.status = missing/corrupt``（不崩）；
- auto 装载失败 -> 基线 + 进程内恰好一条 ``auto_model_load_failed`` 警告；
- ``/healthz`` 与 ``/classifier_card`` 暴露同一份 ``auto_model`` 快照。
"""

from __future__ import annotations

import hashlib
import io
import json
import types
from pathlib import Path

import pytest

from app.classify4 import Classifier4NotLoaded
from app.review_store import sha1_16
from app.serve import CANARY_BUCKETS, canary_bucket
from tests.app4._helpers4 import app_config, c4_config

BASE_RUN_ID = "tiny-gcnet-s0"          # tests/app4/_helpers4.c4_config 的 run_id


def _payload(seed: int) -> bytes:
    """确定性伪图片字节：stub 不解码，只要字节不同 sha1 就不同。"""
    return hashlib.sha256(b"auto-serve-img-%d" % seed).digest() * 4


def _bucket_of(data: bytes) -> int:
    return canary_bucket(sha1_16(data))


class StubClassifier4Service:
    """替身：记录构造参数；classify 返回 canned body（含 served_by 便于断言）。"""

    instances: list = []
    fail_run_ids: set = set()
    unknown_run_ids: set = set()

    def __init__(self, cfg, store, preprocess_fn, decode_fn):
        self.cfg = dict(cfg)
        self.store = store
        self.run_id = str(cfg.get("run_id") or "")
        self.loaded = True
        self.load_error = None
        self.fine = types.SimpleNamespace(loaded=False, load_error=None)
        if self.run_id in StubClassifier4Service.fail_run_ids:
            self.loaded = False
            self.load_error = "stub: auto ONNX 不可读"
        StubClassifier4Service.instances.append(self)

    def classify(self, image_bytes: bytes) -> dict:
        if not self.loaded:
            raise Classifier4NotLoaded(self.load_error)
        state = "unknown" if self.run_id in StubClassifier4Service.unknown_run_ids else "accept"
        return {
            "schema_version": 2,
            "sha1": sha1_16(image_bytes),
            "served_by": self.run_id,
            "decision": {"state": state, "reason": None},
            "prediction": {"category": "recyclable", "category_zh": "可回收物",
                           "confidence": 0.9},
            "timing": {"total_ms": 0.0},
        }

    def card(self) -> dict:
        return {"schema_version": 2, "run_id": self.run_id, "served_by": self.run_id}


@pytest.fixture()
def build_app(tmp_path, monkeypatch):
    """返回 factory：写指针/ONNX 桩 -> create_app(配置) -> (app, client)。"""
    import app.serve as serve_mod

    monkeypatch.setattr(serve_mod, "Classifier4Service", StubClassifier4Service)
    StubClassifier4Service.instances = []
    StubClassifier4Service.fail_run_ids = set()
    StubClassifier4Service.unknown_run_ids = set()

    def build(*, share: float = 0.1, version: str = "auto_test_v1",
              pointer: bool = True, corrupt: bool = False,
              canary: bool = True, enabled: bool = True,
              onnx_exists: bool = True, monitor: dict | None = None):
        onnx = tmp_path / "auto_models" / version / "model.onnx"
        onnx.parent.mkdir(parents=True, exist_ok=True)
        if onnx_exists:
            onnx.write_bytes(b"stub-onnx-bytes")
        current = tmp_path / "auto" / "current.json"
        current.parent.mkdir(parents=True, exist_ok=True)
        if corrupt:
            current.write_text("{not-json", encoding="utf-8")
        elif pointer:
            current.write_text(json.dumps({
                "version": version,
                "onnx": str(onnx),
                "canary_share": share,
                "since": "2026-10-29T15:36:29+00:00",
                "previous": None,
            }), encoding="utf-8")
        auto_cfg = {"enabled": enabled, "current_json": str(current),
                    "canary": canary}
        if monitor is not None:
            auto_cfg["monitor"] = monitor
        c4 = c4_config(
            tmp_path, tmp_path / "baseline.onnx",
            auto_model=auto_cfg,
            research6=False,
        )
        cfg = app_config(tmp_path, c4)
        app, _svc = serve_mod.create_app(cfg, log_name="serve_auto_test")
        app.config.update(TESTING=True)
        return app, app.test_client()

    return build


def _classify(client, data: bytes):
    return client.post("/classify",
                       data={"image": (io.BytesIO(data), "a.jpg")},
                       content_type="multipart/form-data")


# ---------------------------------------------------------------- 桶的确定性

def test_canary_bucket_is_stable_and_matches_sha1_prefix():
    """同图恒同桶；桶就是 int(sha1[:8],16) % 1000；非法 sha1 落到 1000（恒基线）。"""
    for seed in range(64):
        data = _payload(seed)
        sha1 = sha1_16(data)
        bucket = canary_bucket(sha1)
        assert bucket == int(sha1[:8], 16) % CANARY_BUCKETS
        # 多次/乱序调用不改变结果（整数桶，无随机数、无进程状态）
        assert canary_bucket(sha1) == bucket == canary_bucket(
            sha1.upper() if sha1[:8].isdigit() else sha1)
    assert canary_bucket("") == CANARY_BUCKETS
    assert canary_bucket("zzzzzzzz") == CANARY_BUCKETS


# ---------------------------------------------------------------- share 0 / 0.1 / 1

def test_share_zero_routes_every_request_to_baseline(build_app):
    app, client = build_app(share=0.0)
    for seed in range(24):
        resp = _classify(client, _payload(seed))
        assert resp.status_code == 200, resp.get_json()
        body = resp.get_json()
        assert body["model_source"] == "baseline"
        assert body["served_by"] == BASE_RUN_ID
    # share=0 时不得惰性构建第二份服务
    assert [s.run_id for s in StubClassifier4Service.instances] == [BASE_RUN_ID]
    assert app.extensions["wood_auto_model"]["status"] == "ready"


def test_share_one_routes_every_request_to_auto(build_app):
    app, client = build_app(share=1.0, version="auto_all_v9")
    first = _classify(client, _payload(0)).get_json()
    assert first["model_source"] == "auto:auto_all_v9"
    assert first["served_by"] == "auto_all_v9"
    for seed in range(1, 16):
        body = _classify(client, _payload(seed)).get_json()
        assert body["model_source"] == "auto:auto_all_v9"
        assert body["served_by"] == "auto_all_v9"
    # 第二份服务只构建一次，且 onnx_path / run_id 按指针覆盖
    assert len(StubClassifier4Service.instances) == 2
    auto = StubClassifier4Service.instances[1]
    assert auto.run_id == "auto_all_v9"
    assert auto.cfg["onnx_path"] == app.extensions["wood_auto_model"]["onnx_path"]
    assert auto.cfg["onnx_path"].endswith("auto_all_v9\\model.onnx")


def test_share_tenth_routes_a_stable_targeted_subset(build_app):
    app, client = build_app(share=0.1, version="auto_ten_pct")
    expected_auto = 0
    seen_auto = 0
    for seed in range(240):
        data = _payload(seed)
        want_auto = _bucket_of(data) < 0.1 * CANARY_BUCKETS
        expected_auto += int(want_auto)
        body = _classify(client, data).get_json()
        assert body["model_source"] == ("auto:auto_ten_pct" if want_auto else "baseline")
        assert body["served_by"] == ("auto_ten_pct" if want_auto else BASE_RUN_ID)
        seen_auto += int(want_auto)
    # 统计口径：路由完全由 sha1 决定（不是随机分流），命中数等于期望数
    assert seen_auto == expected_auto
    assert 0 < expected_auto < 240
    # 同图重复请求：仍然同一条路径（跨请求稳定）
    again = _classify(client, _payload(0)).get_json()
    assert again["model_source"] == (
        "auto:auto_ten_pct" if _bucket_of(_payload(0)) < 0.1 * CANARY_BUCKETS
        else "baseline")


# ---------------------------------------------------------------- 指针缺失/损坏

def test_missing_pointer_falls_back_to_baseline(build_app):
    app, client = build_app(pointer=False)
    resp = _classify(client, _payload(3))
    assert resp.status_code == 200
    assert resp.get_json()["model_source"] == "baseline"
    state = app.extensions["wood_auto_model"]
    assert state["enabled"] is True
    assert state["status"] == "missing"
    assert state["version"] is None
    assert client.get("/healthz").get_json()["auto_model"]["status"] == "missing"
    assert len(StubClassifier4Service.instances) == 1


def test_corrupt_pointer_falls_back_to_baseline_without_crashing(build_app):
    app, client = build_app(corrupt=True)
    resp = _classify(client, _payload(4))
    assert resp.status_code == 200
    assert resp.get_json()["model_source"] == "baseline"
    state = app.extensions["wood_auto_model"]
    assert state["status"] == "corrupt"
    assert state["error"]
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.get_json()["auto_model"]["status"] == "corrupt"


# ---------------------------------------------------------------- 暴露与失败降级

def test_healthz_and_classifier_card_expose_auto_model(build_app):
    app, client = build_app(share=0.25, version="auto_health_v2")
    expected = {
        "enabled": True,
        "status": "ready",
        "version": "auto_health_v2",
        "canary_share": 0.25,
        "onnx_exists": True,
        "canary_enabled": True,
    }
    health = client.get("/healthz").get_json()
    for key, value in expected.items():
        assert health["auto_model"][key] == value
    assert health["auto_model"]["onnx_path"].endswith("auto_health_v2\\model.onnx")
    card = client.get("/classifier_card")
    assert card.status_code == 200
    assert card.get_json()["auto_model"] == health["auto_model"]
    # 同一份快照，不在请求时重读 current.json（避免版本指针撕裂）
    assert app.extensions["wood_auto_model"]["version"] == "auto_health_v2"


def test_auto_load_failure_falls_back_to_baseline_and_warns_once(build_app, monkeypatch):
    StubClassifier4Service.fail_run_ids = {"auto_broken_v1"}
    app, client = build_app(share=1.0, version="auto_broken_v1")
    records = []

    def _spy(event, level="info", msg="", **fields):
        records.append({"event": event, "level": level, "msg": msg, **fields})

    monkeypatch.setattr(app.extensions["wood_logger"], "log", _spy)
    for seed in range(6):
        resp = _classify(client, _payload(seed))
        assert resp.status_code == 200, resp.get_json()
        assert resp.get_json()["model_source"] == "baseline"
        assert resp.get_json()["served_by"] == BASE_RUN_ID
    warnings = [r for r in records if r["event"] == "auto_model_load_failed"]
    assert len(warnings) == 1
    assert warnings[0]["level"] == "warning"
    assert warnings[0]["version"] == "auto_broken_v1"
    # 指针本身完好（只是模型装载失败），/healthz 如实暴露且服务不降级
    health = client.get("/healthz").get_json()
    assert health["auto_model"]["status"] == "ready"
    assert health["status"] in ("ok", "degraded")   # /predict 的模型缺失不影响 /classify


def test_live_unknown_spike_rolls_back_and_persists_zero_share(build_app):
    """真实请求层面：auto 臂 unknown 突增 -> 进程内回退 + current.json 比例归零。"""
    StubClassifier4Service.unknown_run_ids = {"auto_bad_v1"}
    app, client = build_app(
        share=0.5, version="auto_bad_v1",
        monitor={"enabled": True, "window": 50, "min_samples": 3,
                 "bad_rate_delta_max": 0.10, "latency_p95_ratio_max": 5.0,
                 "latency_p95_floor_ms": 1000.0},
    )
    rolled_back = False
    for seed in range(300):
        body = _classify(client, _payload(seed)).get_json()
        assert body["model_source"] in ("baseline", "auto:auto_bad_v1")
        if body["model_source"].startswith("auto:"):
            assert body["decision"]["state"] == "unknown"
        health = client.get("/healthz").get_json()
        if health["auto_model"].get("status") == "rolled_back":
            rolled_back = True
            break
    assert rolled_back, "expected the auto arm to trigger rollback"
    auto = health["auto_model"]
    assert auto["canary_share"] == 0.0
    assert auto["canary_monitor"]["status"] == "triggered"
    assert any("bad_rate" in r for r in auto["rollback_reason"].split("; "))

    # 指针已持久化为 0：即便服务重启或继续请求，也不会再进入该 auto 版本
    pointer = json.loads(Path(auto["current_json"]).read_text(encoding="utf-8"))
    assert pointer["canary_share"] == 0.0
    assert pointer["rollback"]["automatic"] is True
    again = _classify(client, _payload(999)).get_json()
    assert again["model_source"] == "baseline"
