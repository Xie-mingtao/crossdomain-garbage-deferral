# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()
pairs = [
    ("], [1.1, 2.5, 4.0, 4.1, 4.1]))", "], [1.5, 3.0, 3.8, 4.0, 3.5]))"),
    ("], [2.3, 2.7, 10.8]))", "], [2.9, 2.6, 10.3]))"),
]
for a, b in pairs:
    assert a in t, a
    t = t.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(t)
print("widths patched")