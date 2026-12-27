"""tests/tools/test_sus.py：SUS 问卷页、提交端点与评分。"""
from __future__ import annotations

from pathlib import Path

import pytest

from tools import sus_score, sus_server

ROOT = Path(__file__).resolve().parents[2]


def test_sus_score_extremes():
    assert sus_score.sus_score([5, 1] * 5) == 100.0
    assert sus_score.sus_score([1, 5] * 5) == 0.0
    assert sus_score.sus_score([3] * 10) == 50.0
    assert sus_score.sus_score([5] * 10) == 50.0
    with pytest.raises(ValueError):
        sus_score.sus_score([5] * 9)
    with pytest.raises(ValueError):
        sus_score.sus_score([0] + [5] * 9)


def test_sus_submit_and_count(tmp_path, monkeypatch):
    out = tmp_path / "responses.jsonl"
    monkeypatch.setattr(sus_server, "OUT", out)
    client = sus_server.app.test_client()
    r = client.post("/sus/submit", json={"role": "社区居民", "answers": [5, 1] * 5})
    assert r.status_code == 200 and r.get_json()["ok"] is True
    assert r.get_json()["sus"] == 100.0
    assert out.is_file() and len(out.read_text(encoding="utf-8").strip().splitlines()) == 1
    assert client.get("/sus/count").get_json()["responses"] == 1
    bad = client.post("/sus/submit", json={"answers": [5] * 9})
    assert bad.status_code == 400
    bad2 = client.post("/sus/submit", json={"answers": [9] * 10})
    assert bad2.status_code == 400


def test_sus_page_is_self_contained():
    text = (ROOT / "app" / "web2" / "sus.html").read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text
    assert text.count("<script>") == 1 and text.count("<style>") == 1
    assert "/sus/submit" in text
    assert text.count("非常不同意") >= 1 and text.count("非常同意") >= 1
