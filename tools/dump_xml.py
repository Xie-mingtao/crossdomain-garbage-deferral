# -*- coding: utf-8 -*-
import sys, io
sys.stdout.reconfigure(encoding="utf-8")
import lxml.etree as ET
from docx import Document
from docx.oxml.ns import qn

p = r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\轻量化迁移学习驱动的垃圾投放引导系统研究与实现.docx"
d = Document(p)
out = []

def dump(el, label):
    out.append("#### " + label)
    s = ET.tostring(el, pretty_print=True).decode()
    s = s.replace('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"', 'xmlns:w="w"')
    out.append(s)

body = d.element.body
paras = list(body.iterchildren(qn('w:p')))
dump(paras[0], "P000 title")
dump(paras[1], "P001 h1")
dump(paras[2], "P002 body")
dump(paras[21], "P021 image para")
dump(paras[22], "P022 caption")
dump(paras[26], "P026 table caption")
dump(paras[50], "P050 outline item (fli=36)")
dump(paras[92], "P092 ref")
tbl = list(body.iterchildren(qn('w:tbl')))[0]
dump(tbl, "TABLE0 first row xml")
sect = list(body.iterchildren(qn('w:sectPr')))[0]
dump(sect, "sectPr")

styles = d.styles.element
dd = styles.find(qn('w:docDefaults'))
dump(dd, "docDefaults")
for st in styles.findall(qn('w:style')):
    sid = st.get(qn('w:styleId'))
    if sid in ('Normal', 'TableGrid', 'a3'):
        dump(st, "style " + str(sid))

io.open(r"D:\wood\tools\template_xml.txt", "w", encoding="utf-8").write("\n".join(out))
print("ok", len("\n".join(out)))