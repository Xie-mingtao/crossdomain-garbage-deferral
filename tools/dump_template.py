# -*- coding: utf-8 -*-
import sys, io
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
from docx.oxml.ns import qn

p = r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\轻量化迁移学习驱动的垃圾投放引导系统研究与实现.docx"
d = Document(p)

def fmt(v):
    return None if v is None else round(v, 2)

out = []
body = d.element.body
para_map = {id(pa._element): pa for pa in d.paragraphs}
body_children = list(body)
out.append("### body children: %d" % len(body_children))
idx = 0
for child in body_children:
    tag = child.tag.split('}')[1]
    if tag == 'p':
        pa = para_map.get(id(child))
        if pa is None:
            continue
        pf = pa.paragraph_format
        runs = []
        for r in pa.runs:
            rpr = r._element.rPr
            ea = None
            if rpr is not None and rpr.rFonts is not None:
                ea = rpr.rFonts.get(qn('w:eastAsia'))
            runs.append("{txt=%r name=%s ea=%s sz=%s b=%s}" % (r.text, r.font.name, ea, r.font.size.pt if r.font.size else None, r.font.bold))
        out.append("P%03d style=%s align=%s ls=%s rule=%s sb=%s sa=%s fli=%s li=%s | %s" % (
            idx, pa.style.name, pf.alignment, pf.line_spacing, pf.line_spacing_rule,
            fmt(pf.space_before.pt) if pf.space_before is not None else None,
            fmt(pf.space_after.pt) if pf.space_after is not None else None,
            fmt(pf.first_line_indent.pt) if pf.first_line_indent is not None else None,
            fmt(pf.left_indent.pt) if pf.left_indent is not None else None,
            " ".join(runs)))
        idx += 1
    elif tag == 'tbl':
        out.append(">>> TABLE")
        for ti, t in enumerate(d.tables):
            pass
    elif tag == 'sectPr':
        out.append(">>> sectPr")
    else:
        out.append(">>> %s" % tag)

out.append("")
out.append("### TABLES")
for ti, t in enumerate(d.tables):
    out.append("TABLE %d style=%s rows=%d cols=%d align=%s" % (ti, t.style.name if t.style else None, len(t.rows), len(t.columns), t.alignment))
    for ri, row in enumerate(t.rows):
        cells = []
        for c in row.cells:
            cells.append(c.text.replace("\n", "\\n"))
        out.append("   R%d: %s" % (ri, " | ".join(cells)))
    # widths
    out.append("   widths: %s" % [round(c.width.cm,2) if c.width else None for c in t.columns])

out.append("")
out.append("### SECTIONS / HEADER / FOOTER")
for si, s in enumerate(d.sections):
    out.append("sec%d orient=%s w=%s h=%s T=%s B=%s L=%s R=%s gutter=%s" % (si, s.orientation, round(s.page_width.cm,2), round(s.page_height.cm,2), round(s.top_margin.cm,2), round(s.bottom_margin.cm,2), round(s.left_margin.cm,2), round(s.right_margin.cm,2), s.gutter))
    out.append("  header: %r" % [q.text for q in s.header.paragraphs])
    out.append("  footer: %r" % [q.text for q in s.footer.paragraphs])
    out.append("  header.is_linked=%s footer.is_linked=%s" % (s.header.is_linked_to_previous, s.footer.is_linked_to_previous))

out.append("")
out.append("### INLINE SHAPES")
for i, sh in enumerate(d.inline_shapes):
    out.append("shape%d type=%s w=%s h=%s" % (i, sh.type, round(sh.width.cm,2), round(sh.height.cm,2)))

out.append("")
out.append("### STYLES USED")
used = set(pa.style.name for pa in d.paragraphs)
out.append("paragraph styles used: %s" % sorted(used))
out.append("style ids available: %s" % sorted(st.name for st in d.styles))

out.append("")
out.append("### docDefaults")
st_el = d.styles.element
dd = st_el.find(qn('w:docDefaults'))
if dd is not None:
    import lxml.etree as etree
    out.append(etree.tostring(dd, pretty_print=True).decode())

io.open(r"D:\wood\tools\template_dump.txt", "w", encoding="utf-8").write("\n".join(out))
print("written", len(out), "lines")