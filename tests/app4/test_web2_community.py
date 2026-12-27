"""tests/app4：社区投放引导页（app/web2/community.html）静态验收。

社区版与分拣线共用 /classify；本页只展示分类结论与投放指引，不下发分拣动作。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HTML = ROOT / "app" / "web2" / "community.html"


def html() -> str:
    assert HTML.is_file(), "社区版未部署：" + str(HTML)
    return HTML.read_text(encoding="utf-8")


def test_no_external_resources():
    text = html()
    assert "http://" not in text and "https://" not in text
    assert "@import" not in text and "@font-face" not in text
    assert not re.search(r"<script[^>]+src\s*=", text, re.I)


def test_single_self_contained_page():
    text = html()
    assert text.count("<style>") == 1 and text.count("<script>") == 1
    assert text.count("</html>") == 1


def test_community_flow_uses_classify_and_guidance():
    text = html()
    assert "/classify" in text
    assert "community" in text
    assert "guidance" in text and "steps_zh" in text
    assert "咨询社区垃圾分类督导员" in text
    assert "temp_zone" not in text


def test_links_to_sorting_line_dashboard():
    assert "/dashboard" in html()
