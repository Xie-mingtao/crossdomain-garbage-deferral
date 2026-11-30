"""tests/app4/test_cascade.py - T2 教师兜底（三级决策）单测。"""

from __future__ import annotations

import pytest

from app.cascade import CascadeRouter, _entropy, preprocess


def _body(state="unknown", conf=0.3, entropy=1.2, category="recyclable"):
    return {
        "timing": {"total_ms": 88.0},
        "prediction": {"category": category, "confidence": conf, "entropy": entropy},
        "decision": {"state": state, "needs_review": state == "unknown"},
    }


def _router(**kw):
    cfg = {"enabled": True, "teacher_onnx": "x.onnx"}
    cfg.update(kw)
    r = CascadeRouter(cfg)
    r._sess = object()            # 伪造已加载，避免真实 onnx
    return r


def test_disabled_never_escalates():
    r = CascadeRouter({"enabled": False})
    assert r.should_escalate(_body()) == (False, "teacher_unavailable")
    assert r.available is False


def test_confident_accept_not_escalated():
    r = _router()
    assert r.should_escalate(_body("accept", 0.95, 0.2)) == (False, "confident")


def test_memory_hit_never_escalated():
    r = _router()
    assert r.should_escalate(_body("accept_memory", 0.2, 1.3)) == (False, "memory_hit")


def test_unknown_escalates():
    r = _router()
    ok, why = r.should_escalate(_body("unknown", 0.2, 1.3))
    assert ok is True and why == "unknown_state"


def test_low_conf_and_high_entropy_reasons():
    r = _router()
    assert r.should_escalate(_body("accept", 0.30, 0.5)) == (True, "low_conf")
    assert r.should_escalate(_body("accept", 0.90, 1.35)) == (True, "high_entropy")


def test_rate_cap_blocks_after_window():
    # 升级率由 apply 的滑动窗口维护（should_escalate 本身无副作用）
    r = _router(max_rate=0.0, window=3)
    r.infer = lambda data: None
    for _ in range(3):
        r.apply(_body(), b"img")
    body = r.apply(_body(), b"img")
    assert body["cascade"]["escalated"] is False
    assert body["cascade"]["reason"] == "rate_cap"


def test_apply_overrides_with_teacher():
    r = _router()
    r.infer = lambda data: {"code": "hazardous", "index": 1, "conf": 0.91,
                            "probs": [0.02, 0.91, 0.03, 0.04], "entropy": 0.3, "ms": 120.0}
    body = _body("unknown", 0.2, 1.3)
    body.update({
        "decision_reason_zh": "已转人工复核",
        "detection_backend": "full_image_fallback",
        "detections": [{"box": [0, 0, 10, 10], "code": "unknown",
                        "coarse4": "unknown", "label_zh": "无法识别",
                        "label_en": "Unknown", "score": 0.2}],
    })
    body = r.apply(body, b"img")
    assert body["cascade"]["escalated"] is True
    assert body["cascade"]["final_model"] == "teacher"
    assert body["prediction"]["category"] == "hazardous"
    assert body["prediction"]["topk"][0]["category"] == "hazardous"
    assert body["decision"]["state"] == "accept"
    assert body["decision_basis"]["source"] == "cascade_teacher"
    assert "兜底模型复核为有害垃圾" in body["decision_reason_zh"]
    assert body["detections"][0]["code"] == "hazardous"
    assert body["cascade"]["teacher_conf"] == pytest.approx(0.91)


def test_apply_keeps_unknown_when_teacher_unsure():
    r = _router()
    r.infer = lambda data: {"code": "recyclable", "index": 0, "conf": 0.41,
                            "probs": [0.41, 0.2, 0.2, 0.19], "entropy": 1.1, "ms": 100.0}
    body = r.apply(_body("unknown", 0.2, 1.3), b"img")
    assert body["cascade"]["escalated"] is True
    assert body["decision"]["state"] == "unknown"
    assert body["decision"]["needs_review"] is True


def test_apply_degrades_when_teacher_fails():
    r = _router()
    r.infer = lambda data: None
    body = r.apply(_body("unknown", 0.2, 1.3), b"img")
    assert body["cascade"]["escalated"] is False
    assert "teacher_infer_failed" in body["cascade"]["reason"]
    assert body["decision"]["state"] == "unknown"


def test_apply_skips_when_confident():
    r = _router()
    called = {"n": 0}

    def _boom(data):
        called["n"] += 1
        return None

    r.infer = _boom
    body = r.apply(_body("accept", 0.95, 0.2), b"img")
    assert called["n"] == 0
    assert body["cascade"]["escalated"] is False


def test_preprocess_shape_and_entropy():
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (120, 130, 140)).save(buf, format="JPEG")
    x = preprocess(buf.getvalue(), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype.name == "float32"
    assert _entropy([0.25, 0.25, 0.25, 0.25]) == pytest.approx(1.386294, abs=1e-4)
