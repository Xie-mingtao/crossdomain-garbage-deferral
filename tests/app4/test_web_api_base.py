"""D-55：前端 API 基址注入。

设计：源文件必须保持**零 CDN**（无 http(s) 字面量、无外部引用），
所以基址只能靠 `tools/build_pages.py` 在构建期注入到
`<meta name="wood-api-base">`。本测试把两件事同时钉死：

1. 源文件仍然零 CDN（否则 tests/app4/test_web2_dashboard.py 会先红）；
2. 网络层确实走了 `API_BASE + url`，且只在跨域时附带 ngrok 跳过提醒页头。

全部为静态检查：不启动 Flask、不发网络请求。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "app" / "web2" / "index.html"
RESEARCH = ROOT / "app" / "web" / "index.html"
META = '<meta name="wood-api-base" content="">'


@pytest.fixture(scope="module")
def dash() -> str:
    assert DASHBOARD.is_file(), "缺 Dashboard：" + str(DASHBOARD)
    return DASHBOARD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def research() -> str:
    assert RESEARCH.is_file(), "缺 研究原型页：" + str(RESEARCH)
    return RESEARCH.read_text(encoding="utf-8")


def test_empty_base_meta_present(dash: str, research: str) -> None:
    """源文件里只能有**空**基址（真值由构建脚本写入）。"""
    assert META in dash, "Dashboard 缺空基址 meta"
    assert META in research, "研究原型页缺空基址 meta"


def test_sources_stay_zero_cdn(dash: str, research: str) -> None:
    for label, text in (("dashboard", dash), ("research", research)):
        assert "http://" not in text, label + " 不得出现 http://"
        assert "https://" not in text, label + " 不得出现 https://"
        assert not re.search(r"<script[^>]+src\s*=", text, re.I), label + " 不得外链脚本"
        assert not re.search(r"<link\b", text, re.I), label + " 不得外链样式"
        assert "@import" not in text and "@font-face" not in text
        assert "xmlns" not in text


def test_fetchjson_splices_injected_base(dash: str) -> None:
    """9 处 API 调用的唯一出口 fetchJSON 必须走基址拼接。"""
    assert 'document.querySelector(\'meta[name="wood-api-base"]\')' in dash
    assert "const API_BASE = " in dash
    assert "const API_XORIGIN = /^https?:/i.test(API_BASE);" in dash
    assert "fetch(API_BASE + url, o)" in dash
    assert "ngrok-skip-browser-warning" in dash
    assert "o.headers = Object.assign({}, o.headers || {}, " in dash


def test_fetchjson_call_sites_keep_route_literals(dash: str) -> None:
    """基址只能贴在 fetchJSON 里，路由字面量不得被改写。"""
    # v3 面板③ 改为「模型与性能」后不再调用六类 /predict；其余接口不变。
    for route in ("/classify", "/healthz", "/classifier_card", "/model_card",
                  "/review", "/review/stats", "/review/queue?status=pending&limit=50"):
        assert '"' + route + '"' in dash, "缺路由引用 " + route


def test_research_page_splices_base(research: str) -> None:
    assert 'fetch(API_BASE + "/model_card"' in research
    assert 'fetch(API_BASE + "/predict"' in research
    assert "const API_BASE = " in research


def test_cross_links_are_still_source_of_truth(dash: str, research: str) -> None:
    """互链在源文件里保持服务端路径，由 build_pages 改成相对路径。"""
    assert 'href="/"' in dash
    assert 'href="/dashboard"' in research
