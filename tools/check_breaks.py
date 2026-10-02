import sys
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
from docx.oxml.ns import qn

for path, label in [
    (r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\轻量化迁移学习驱动的垃圾投放引导系统研究与实现.docx", "TEMPLATE"),
    (r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx", "OUTPUT"),
]:
    d = Document(path)
    print("==", label)
    for i, p in enumerate(d.paragraphs):
        pf = p.paragraph_format
        marks = []
        if pf.page_break_before: marks.append("pageBreakBefore")
        if pf.keep_with_next: marks.append("keepNext")
        if pf.keep_together: marks.append("keepLines")
        # raw check for w:br type=page and lastRenderedPageBreak
        if p._p.findall(".//" + qn("w:br")):
            for br in p._p.findall(".//" + qn("w:br")):
                if br.get(qn("w:type")) == "page":
                    marks.append("BRpage")
        if marks:
            print("  %03d %s | %s" % (i, ",".join(marks), p.text[:40]))