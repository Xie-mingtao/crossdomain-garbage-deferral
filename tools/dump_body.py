# -*- coding: utf-8 -*-
import io, re, sys
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\make_kaiti_v2.py", encoding="utf-8").read()
for m in re.finditer(r"B\.append\(\(\"(body|body0|outline1|caption|tblcaption)\", '(.*?)'\)\)", t, re.S):
    print("--- %s: %s" % (m.group(1), m.group(2)[:400]))