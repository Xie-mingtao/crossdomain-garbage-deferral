"""D-55：tools/build_pages.py 的注入与自检。"""

from __future__ import annotations

import pytest

from tools import build_pages as B

API = "https://wood-demo.ngrok-free.app"
NAMES = ("dashboard.html", "index.html", "research.html")


def test_build_injects_base_and_rewrites_links(tmp_path):
    written = B.build(API, tmp_path)
    assert sorted(p.name for p in written) == sorted(NAMES)
    dash = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    res = (tmp_path / "research.html").read_text(encoding="utf-8")
    idx = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert ('<meta name="wood-api-base" content="' + API + '"') in dash
    assert ('<meta name="wood-api-base" content="' + API + '"') in res
    assert idx == dash, "根路径应直达 Dashboard"
    # 互链改成相对路径，服务端路径必须消失
    assert 'href="research.html"' in dash
    assert 'href="/"' not in dash
    assert 'href="dashboard.html"' in res
    assert 'href="/dashboard"' not in res


def test_output_is_self_contained(tmp_path):
    B.build(API, tmp_path)
    for name in NAMES:
        text = (tmp_path / name).read_text(encoding="utf-8")
        body = B.META_RE.sub("", text)
        for token in ("<link", "@import", "@font-face", "xmlns"):
            assert token not in text, name + " 含被禁 token " + token
        assert "http://" not in body and "https://" not in body, name + " 仍有远端 URL"
        assert text.count("<style>") == 1 and text.count("<script>") == 1
        assert text.count("<body>") == 1 and text.count("</html>") == 1


def test_trailing_slash_normalized(tmp_path):
    B.build(API + "///", tmp_path)
    dash = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert ('content="' + API + '"') in dash


def test_missing_api_base_exits_nonzero(tmp_path):
    with pytest.raises(SystemExit) as ei:
        B.main(["--out", str(tmp_path)])
    assert ei.value.code != 0


@pytest.mark.parametrize("bad", ["wood-demo.ngrok-free.app", "*", "https://a.example/path", ""])
def test_bad_api_base_exits_2(tmp_path, bad):
    assert B.main(["--api-base", bad, "--out", str(tmp_path)]) == 2


def test_main_success_exit_0(tmp_path):
    assert B.main(["--api-base", API, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "index.html").is_file()
