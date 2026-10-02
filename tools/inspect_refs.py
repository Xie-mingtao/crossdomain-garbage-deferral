# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
d = Document(r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx")
print("paragraphs:", len(d.paragraphs), "tables:", len(d.tables), "images:", len(d.inline_shapes))
start = None
for i, p in enumerate(d.paragraphs):
    t = p.text.strip()
    if t.startswith("7") and "参考文献" in t:
        start = i
        print("HEADING at", i, ":", t)
        break
if start is None:
    print("!! 参考文献 heading not found; printing tail")
    start = max(0, len(d.paragraphs) - 6)
for i in range(start, len(d.paragraphs)):
    p = d.paragraphs[i]
    pf = p.paragraph_format
    r = p.runs[0] if p.runs else None
    ea = None
    if r is not None and r._element.rPr is not None and r._element.rPr.rFonts is not None:
        from docx.oxml.ns import qn
        ea = r._element.rPr.rFonts.get(qn("w:eastAsia"))
    print("%03d ls=%s li=%s fli=%s | %s/%s/%s | %s" % (
        i, pf.line_spacing,
        pf.left_indent.pt if pf.left_indent is not None else None,
        pf.first_line_indent.pt if pf.first_line_indent is not None else None,
        r.font.name if r is not None else None, ea,
        r.font.size.pt if (r is not None and r.font.size) else None,
        p.text[:70]))