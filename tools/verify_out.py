# -*- coding: utf-8 -*-
import sys, io
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
from docx.oxml.ns import qn
import lxml.etree as ET

p = r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx"
d = Document(p)
body = d.element.body
kids = list(body)
print("body children:", len(kids), "last tag:", kids[-1].tag.split('}')[1])
print("paragraphs:", len(d.paragraphs), "tables:", len(d.tables), "images:", len(d.inline_shapes))
print("section: page %sx%s margins %s/%s/%s/%s gutter=%s" % (
    round(d.sections[0].page_width.cm,2), round(d.sections[0].page_height.cm,2),
    round(d.sections[0].top_margin.cm,2), round(d.sections[0].bottom_margin.cm,2),
    round(d.sections[0].left_margin.cm,2), round(d.sections[0].right_margin.cm,2),
    d.sections[0].gutter))
print()
for i, para in enumerate(d.paragraphs):
    pf = para.paragraph_format
    runs = para.runs
    f = ""
    if runs:
        r = runs[0]
        rpr = r._element.rPr
        ea = rpr.rFonts.get(qn('w:eastAsia')) if (rpr is not None and rpr.rFonts is not None) else None
        f = "%s/%s/%s/b=%s" % (r.font.name, ea, r.font.size.pt if r.font.size else None, r.font.bold)
    txt = para.text
    print("%03d ls=%s fli=%s align=%s | %s | %s" % (
        i, pf.line_spacing,
        pf.first_line_indent.pt if pf.first_line_indent is not None else None,
        pf.alignment, f, (txt[:48] + ('...' if len(txt) > 48 else ''))))
print()
for ti, t in enumerate(d.tables):
    print("TABLE %d style=%s rows=%d cols=%d align=%s" % (ti, t.style.name, len(t.rows), len(t.columns), t.alignment))
    for ri, row in enumerate(t.rows[:3]):
        print("   R%d: %s" % (ri, " | ".join(c.text[:26] for c in row.cells)))
print("image size cm: %.2f x %.2f" % (d.inline_shapes[0].width.cm, d.inline_shapes[0].height.cm))