"""tools/export_thesis_text.py - 按文档顺序导出 docx 正文与表格（供零上下文审计/查重）。
"""
from __future__ import annotations
import argparse
from pathlib import Path
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def iter_block_items(parent):
    from docx.oxml.ns import qn
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx")
    ap.add_argument("--out", default=".tmp/thesis_text.md")
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    docx = Path(args.docx); docx = docx if docx.is_absolute() else root / docx
    out = Path(args.out); out = out if out.is_absolute() else root / out
    doc = Document(str(docx))
    lines = []
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            t = block.text.strip()
            if t:
                lines.append(t)
        else:
            lines.append("")
            for row in block.rows:
                lines.append("| " + " | ".join(c.text.strip().replace("\n", " ") for c in row.cells) + " |")
            lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out, len(lines), "lines")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
