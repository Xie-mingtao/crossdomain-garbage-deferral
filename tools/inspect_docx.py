# -*- coding: utf-8 -*-
import sys, io
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
from docx.shared import Cm

paths = [
    r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\轻量化迁移学习驱动的垃圾投放引导系统研究与实现.docx",
    r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\16230209_谢敏涛_期末大作业(开题报告).docx",
]
for p in paths:
    print("=" * 100)
    print("FILE:", p)
    d = Document(p)
    s = d.sections[0]
    print("page", s.page_width.cm, s.page_height.cm, "margins T/B/L/R", s.top_margin.cm, s.bottom_margin.cm, s.left_margin.cm, s.right_margin.cm)
    print("paragraphs:", len(d.paragraphs), "tables:", len(d.tables), "inline_shapes:", len(d.inline_shapes))
    for i, para in enumerate(d.paragraphs):
        txt = para.text.strip()
        if not txt and not para.runs:
            continue
        pf = para.paragraph_format
        info = []
        info.append("style=%s" % para.style.name)
        info.append("align=%s" % pf.alignment)
        info.append("ls=%s" % (pf.line_spacing))
        info.append("fli=%s" % (pf.first_line_indent.pt if pf.first_line_indent is not None else None))
        info.append("li=%s" % (pf.left_indent.pt if pf.left_indent is not None else None))
        fonts = []
        for r in para.runs[:3]:
            rpr = r._element.rPr
            ea = None
            if rpr is not None and rpr.rFonts is not None:
                ea = rpr.rFonts.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia")
            fonts.append("%s/%s/%s/b=%s" % (r.font.name, ea, r.font.size.pt if r.font.size else None, r.font.bold))
        print("[%03d] %s | %s | %s" % (i, " ".join(info), " ".join(fonts), txt[:60]))