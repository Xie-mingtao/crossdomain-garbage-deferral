# -*- coding: utf-8 -*-
import io, re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\make_kaiti_v2.py", encoding="utf-8").read()
for k in ["可不可信", "再提高", "伪造", "怎么", "自己", "不现实", "看懂", "读懂", "很", "非常", "特别", "其实", "真的", "搞定", "想法", "打算", "希望"]:
    hits = [m.start() for m in re.finditer(re.escape(k), t)]
    for m in re.finditer(re.escape(k), t):
        s = max(0, m.start() - 40); e = min(len(t), m.end() + 40)
        print("[%s] ...%s..." % (k, t[s:e].replace("\n", " ")))
    if not hits:
        pass