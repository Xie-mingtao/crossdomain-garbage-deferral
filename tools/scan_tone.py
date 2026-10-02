# -*- coding: utf-8 -*-
import io, re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\make_kaiti_v2.py", encoding="utf-8").read()
keys = ["硕士", "申请", "答辩", "故事", "押", "便宜", "干净", "划算", "知道自己", "毕业设计",
        "个人", "本科", "精力", "尽量", "其实", "显然", "很容易", "很难", "运气"]
for k in keys:
    for m in re.finditer(re.escape(k), t):
        s = max(0, m.start() - 45); e = min(len(t), m.end() + 45)
        print("[%s] ...%s..." % (k, t[s:e].replace("\n", " ")))
    print()