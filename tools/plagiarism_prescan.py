"""tools/plagiarism_prescan.py - 论文定稿前的本地预查重与自引比对。

说明
----
本工具**不是**知网/维普查重，不能替代学校系统的文字复制比检测。它做两件事：
1. 把论文正文与本地语料（开题报告、docs/、README 等）做 13-字 shingle 比对，
   找出与作者自己前期文档高度重合的段落（自引/复用风险）；
2. 输出逐段重合率与最长命中片段，便于在提交前改写。

用法::

    python -m tools.plagiarism_prescan --docx 论文.docx --out artifacts/thesis/plagiarism_prescan.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 13
KEEP = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")


def norm(text: str) -> str:
    return KEEP.sub("", text).lower()


def shingles(text: str, n: int = N):
    text = norm(text)
    if len(text) < n:
        return set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def load_docx_paragraphs(path: Path):
    from docx import Document
    d = Document(str(path))
    out = []
    for p in d.paragraphs:
        t = p.text.strip()
        if len(norm(t)) >= 40 and not re.match(r"^\[\d+\]", t):
            out.append(t)
    return out


def corpus_files():
    files = []
    for pat in ("开题报告*.md", "README.md", "DECISIONS.md", "HANDOFF.md"):
        files += list(ROOT.glob(pat))
    for sub in ("docs",):
        for p in (ROOT / sub).rglob("*.md"):
            if "_archive" not in str(p):
                files.append(p)
    return sorted(set(files))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx")
    ap.add_argument("--out", default="artifacts/thesis/plagiarism_prescan.json")
    args = ap.parse_args(argv)

    docx = Path(args.docx)
    if not docx.is_absolute():
        docx = ROOT / docx
    if not docx.is_file():
        print("docx not found:", docx)
        return 2
    paras = load_docx_paragraphs(docx)
    files = corpus_files()
    corpus = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        corpus.append((str(f.relative_to(ROOT)), shingles(text)))

    all_corpus = set()
    for _, s in corpus:
        all_corpus |= s

    thesis_all = set()
    rows = []
    for i, t in enumerate(paras):
        s = shingles(t)
        thesis_all |= s
        if not s:
            continue
        best = max(((len(s & cs) / len(s), name) for name, cs in corpus), default=(0.0, ""))
        rows.append({"index": i, "n_shingles": len(s), "max_overlap": round(best[0], 4),
                     "best_source": best[1], "text": t[:120]})
    rows.sort(key=lambda r: r["max_overlap"], reverse=True)
    overall = len(thesis_all & all_corpus) / max(1, len(thesis_all))
    report = {"docx": str(docx), "n_paragraphs": len(paras), "n_corpus_files": len(corpus),
              "shingle": N, "overall_overlap_with_local_corpus": round(overall, 4),
              "note": "本地 shingle 重合率不是知网/维普复制比；正式查重必须在学院系统完成。",
              "n_paragraphs_over_25pct": sum(1 for r in rows if r["max_overlap"] >= 0.25),
              "top_paragraphs": rows[:30]}
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_paragraphs", "n_corpus_files",
                                             "overall_overlap_with_local_corpus",
                                             "n_paragraphs_over_25pct")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
