"""tests/app4：访问口令登录、审核队列类别筛选、导师/同学反馈。

三个相互独立的验收面：
1. /review/queue?category=... 过滤与 category_counts；
2. WOOD_ACCESS_PASSWORD 启用时的门禁、30 天会话 Cookie、退出；
3. /feedback 公开提交与 /feedback/list 受保护列表。
"""
from __future__ import annotations

import pytest

from tests.app4._helpers4 import app_config, c4_config, make_client, tiny_onnx_logits_emb


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4access")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


@pytest.fixture()
def client(onnx4, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOD_FEEDBACK_FILE", str(tmp_path / "feedback.jsonl"))
    monkeypatch.delenv("WOOD_ACCESS_PASSWORD", raising=False)
    return make_client(app_config(tmp_path, c4_config(tmp_path, onnx4)))


def _seed_pending(client):
    store = client.application.extensions["wood_store4"]
    for i, cat in enumerate((0, 1, 2, 3, None), start=1):
        sha = (str(i) * 16)[:16]
        store.record_classification(sha, decision="unknown" if cat is None else "accept",
                                    predicted_category=cat, model_run_id="tiny-test")
    return store


def test_queue_category_filter_and_counts(client):
    store = _seed_pending(client)
    for cat, expect in (("recyclable", 1), ("hazardous", 1), ("kitchen", 1),
                        ("residual", 1), ("unknown", 1)):
        d = client.get(f"/review/queue?status=pending&category={cat}").get_json()
        assert d["total"] == expect and d["count"] == expect, cat
        assert all((it.get("human_coarse4") or it.get("model_coarse4") or "unknown") == cat
                   for it in d["items"]), cat
    d = client.get("/review/queue?status=pending").get_json()
    assert d["total"] == 5 and d["category"] == "all"
    assert d["category_counts"] == {"all": 5, "recyclable": 1, "hazardous": 1,
                                    "kitchen": 1, "residual": 1, "unknown": 1}
    store.submit_review("1111111111111111", 2)   # human 厨余 覆盖 model 可回收
    d = client.get("/review/queue?status=confirmed&category=kitchen").get_json()
    assert d["total"] == 1 and d["items"][0]["sha1"] == "1111111111111111"
    d = client.get("/review/queue?status=pending&category=recyclable").get_json()
    assert d["total"] == 0
    assert client.get("/review/queue?status=pending&category=bogus").status_code == 400


def test_frontend_has_category_filter_control(client):
    html = client.get("/dashboard").get_data(as_text=True)
    assert 'id="queueCategory"' in html and "按类别筛选" in html
    for value in ("recyclable", "hazardous", "kitchen", "residual", "unknown"):
        assert 'value="' + value + '"' in html
    assert "queue_filtered" not in html  # 前端只走 HTTP 契约


def test_auth_gate_login_cookie_and_logout(onnx4, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOD_FEEDBACK_FILE", str(tmp_path / "feedback.jsonl"))
    monkeypatch.setenv("WOOD_ACCESS_PASSWORD", "unit-test-pass")
    monkeypatch.setenv("WOOD_SESSION_SECRET", "unit-test-secret")
    monkeypatch.setenv("WOOD_SESSION_DAYS", "30")
    c = make_client(app_config(tmp_path, c4_config(tmp_path, onnx4)))
    assert c.get("/auth/status").get_json() == {"enabled": True, "session_days": 30}
    r = c.get("/dashboard")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    assert c.get("/review/queue?status=pending").status_code == 401
    assert c.get("/classifier_card").status_code == 401
    assert c.get("/feedback/list").status_code == 401
    assert c.get("/community").status_code == 200
    assert c.get("/login").status_code == 200
    bad = c.post("/login", data={"password": "wrong", "next": "/dashboard"})
    assert bad.status_code == 401
    ok = c.post("/login", data={"password": "unit-test-pass", "next": "/dashboard"})
    assert ok.status_code == 302 and ok.headers["Location"].endswith("/dashboard")
    cookie = ok.headers.get("Set-Cookie") or ""
    assert "wood_session=" in cookie and "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert "Expires=" in cookie or "Max-Age=" in cookie
    assert c.get("/dashboard").status_code == 200
    assert c.get("/review/queue?status=pending").status_code == 200
    assert c.get("/auth/status").get_json()["enabled"] is True
    out = c.get("/logout")
    assert out.status_code == 302
    assert c.get("/review/queue?status=pending").status_code == 401


def test_feedback_public_submit_and_protected_list(client, tmp_path):
    assert client.get("/feedback").status_code == 200
    assert client.get("/feedback/list").status_code == 200   # 未启用口令时保持开发态可读
    bad = client.post("/feedback/submit", json={"message": "x"})
    assert bad.status_code == 400
    r = client.post("/feedback/submit", json={"name": "测试导师", "role": "导师", "rating": 5,
                                              "message": "审核队列筛选很好用，建议增加导出。"})
    assert r.status_code == 200 and r.get_json()["ok"] is True
    items = client.get("/feedback/list").get_json()
    assert items["count"] == 1 and items["items"][0]["role"] == "导师"
    assert items["items"][0]["rating"] == 5 and "筛选" in items["items"][0]["message"]
    # 落在临时文件，不写仓库里的真实反馈
    assert (tmp_path / "feedback.jsonl").is_file()
