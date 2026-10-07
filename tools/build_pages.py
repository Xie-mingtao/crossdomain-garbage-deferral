"""构建 Cloudflare Pages 静态站（deploy/pages）：把两个单文件前端注入 API 基址后发布。

用途（D-55）
-----------
`https://<project>.pages.dev` 是**永久在线**的静态页：界面与内置演示样例（`?demo=1`）
24 小时可访问，不需要本机开机。真实推理仍由本机 Flask 服务提供，浏览器跨域调用
本机 ngrok 固定域名（见 `tools/tunnel_ngrok.ps1`）。

产物
----
- `deploy/pages/index.html`     = Dashboard v2（根路径直达）
- `deploy/pages/dashboard.html` = Dashboard v2（同一份内容，便于互链）
- `deploy/pages/research.html`  = 论文研究原型页（TriviaNet 六类）

注入规则（源文件必须保持零 CDN，见 tests/app4/test_web2_dashboard.py）
--------------------------------------------------------------------
1. `<meta name="wood-api-base" content="">` 的 content 写入 `--api-base`；
2. 互链改为相对路径：Dashboard 侧 `href="/"` -> `href="research.html"`；
   Research 侧 `href="/dashboard"` -> `href="dashboard.html"`。

CLI
---
    python tools/build_pages.py --api-base https://xxx.ngrok-free.app
    python tools/build_pages.py --api-base https://xxx.ngrok-free.app --out deploy/pages
退出码：0 成功；2 参数/注入/自检失败。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
META = '<meta name="wood-api-base" content="">'
META_RE = re.compile(r'(<meta name="wood-api-base" content=")([^"]*)(")')
API_BASE_RE = re.compile(r"^https?://[A-Za-z0-9.\-]+(:\d+)?$")

DASHBOARD_SRC = Path("app") / "web2" / "index.html"
RESEARCH_SRC = Path("app") / "web" / "index.html"


class BuildError(RuntimeError):
    """注入或自检失败（CLI 退出码 2）。"""


def _inject_meta(text: str, api_base: str, label: str) -> str:
    hits = META_RE.findall(text)
    if len(hits) != 1:
        raise BuildError(f"{label}：期望恰好 1 处 wood-api-base meta，实际 {len(hits)} 处")
    return META_RE.sub(lambda m: m.group(1) + api_base + m.group(3), text, count=1)


def _rewrite_link(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise BuildError(f"{label}：期望恰好 1 处 {old!r}，实际 {n} 处")
    return text.replace(old, new)


def _selfcheck(text: str, api_base: str, label: str) -> None:
    for token in ("<link", "<script src=", "@import", "@font-face", "xmlns"):
        if token in text:
            raise BuildError(f"{label}：产物含被禁 token {token!r}")
    if text.count("<style>") != 1 or text.count("<script>") != 1:
        raise BuildError(f"{label}：<style>/<script> 必须各恰好 1 个")
    if text.count("<body>") != 1 or text.count("</html>") != 1:
        raise BuildError(f"{label}：<body>/</html> 结构异常")
    body = META_RE.sub("", text)
    for scheme in ("http://", "https://"):
        if scheme in body:
            raise BuildError(f"{label}：除注入的 meta 外仍出现 {scheme}")
    if META not in text and api_base not in text:
        raise BuildError(f"{label}：API 基址未注入")


def build(api_base: str, out_dir: str | Path, repo: Path = REPO) -> list[Path]:
    """构建静态站；返回写出的文件路径列表。"""
    api_base = api_base.strip().rstrip("/")
    if not API_BASE_RE.match(api_base):
        raise BuildError(f"--api-base 非法（应为 scheme + host[:port]）：{api_base!r}")

    dash_src = (repo / DASHBOARD_SRC).read_text(encoding="utf-8")
    research_src = (repo / RESEARCH_SRC).read_text(encoding="utf-8")

    dash = _inject_meta(dash_src, api_base, "dashboard")
    dash = _rewrite_link(dash, 'href="/"', 'href="research.html"', "dashboard")
    research = _inject_meta(research_src, api_base, "research")
    research = _rewrite_link(research, 'href="/dashboard"', 'href="dashboard.html"', "research")

    _selfcheck(dash, api_base, "dashboard")
    _selfcheck(research, api_base, "research")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in (("dashboard.html", dash), ("index.html", dash),
                          ("research.html", research)):
        p = out / name
        p.write_text(content, encoding="utf-8", newline="")
        written.append(p)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 Cloudflare Pages 静态站（注入 API 基址）")
    ap.add_argument("--api-base", required=True,
                    help="本机服务公网基址，形如 https://xxx.ngrok-free.app")
    ap.add_argument("--out", default="deploy/pages", help="输出目录（默认 deploy/pages）")
    args = ap.parse_args(argv)
    try:
        written = build(args.api_base, args.out)
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"API 基址：{args.api_base.strip().rstrip('/')}")
    for p in written:
        print(f"  写出 {p}  ({p.stat().st_size} B)")
    print("自检通过：零外链、结构自包含。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())