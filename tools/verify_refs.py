# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
from docx.oxml.ns import qn

old = Document(r"D:\wood\tools\backup_before_cn_refs.docx")
new = Document(r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx")

ot = [p.text for p in old.paragraphs]
nt = [p.text for p in new.paragraphs]
print("paragraphs: %d -> %d (tables %d -> %d, images %d -> %d)" % (
    len(ot), len(nt), len(old.tables), len(new.tables), len(old.inline_shapes), len(new.inline_shapes)))
print("前 %d 段是否完全一致: %s" % (len(ot), ot == nt[:len(ot)]))
print("新增段落:")
for t in nt[len(ot):]:
    print("   ", t)
# 表格内容是否一致
same_tables = True
for a, b in zip(old.tables, new.tables):
    for ra, rb in zip(a.rows, b.rows):
        for ca, cb in zip(ra.cells, rb.cells):
            if ca.text != cb.text:
                same_tables = False
print("表格内容是否完全一致:", same_tables)
# 新增段落格式
for i in range(len(ot), len(nt)):
    p = new.paragraphs[i]
    pf = p.paragraph_format
    r = p.runs[0]
    rpr = r._element.rPr
    ea = rpr.rFonts.get(qn("w:eastAsia")) if (rpr is not None and rpr.rFonts is not None) else None
    print("   [%d] ls=%s left=%s fli=%s font=%s/%s/%s" % (
        i, pf.line_spacing,
        pf.left_indent.pt if pf.left_indent is not None else None,
        pf.first_line_indent.pt if pf.first_line_indent is not None else None,
        r.font.name, ea, r.font.size.pt if r.font.size else None))