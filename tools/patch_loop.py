# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()
old = '''for kind, text in B:
    if kind == "table":
        add(make_table(text))'''
new = '''for item in B:
    kind = item[0]
    text = item[1]
    widths = item[2] if len(item) > 2 else None
    if kind == "table":
        add(make_table(text, widths))'''
assert old in t
t = t.replace(old, new)
io.open(p, "w", encoding="utf-8").write(t)
print("patched loop")