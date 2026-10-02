# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()

# 1) drop the template's empty page-break spacer paragraphs
assert t.count('B.append(("spacer", \'\'))') == 6, t.count('B.append(("spacer", \'\'))')
t = t.replace('B.append(("spacer", \'\'))\n', '')

# 2) those headings now carry the page break themselves
for name in ['2选题来源', '3选题思路与技术路线', '4相关文献综述与分析', '5论文主体结构框架',
             '6创新点与可行性分析', '7参考文献']:
    old = 'B.append(("h1", \'%s\'))' % name
    new = 'B.append(("h1pb", \'%s\'))' % name
    assert old in t, name
    t = t.replace(old, new, 1)

# 3) helper: attach pageBreakBefore to a heading paragraph
old_mp = '''def make_para(kind, text):
    el = clean(P[kind])'''
new_mp = '''def make_para(kind, text, page_break=False):
    el = clean(P[kind])
    if page_break:
        pPr = el.find(qn("w:pPr"))
        pPr.insert(0, parse_xml('<w:pageBreakBefore %s/>' % nsdecls("w")))'''
assert old_mp in t
t = t.replace(old_mp, new_mp, 1)

# 4) build loop
old_loop = '''    if kind == "table":
        add(make_table(text, widths))
    elif kind == "image":'''
new_loop = '''    if kind == "table":
        add(make_table(text, widths))
    elif kind == "h1pb":
        add(make_para("h1", text, page_break=True))
    elif kind == "image":'''
assert old_loop in t
t = t.replace(old_loop, new_loop, 1)

io.open(p, "w", encoding="utf-8").write(t)
print("patched page breaks")