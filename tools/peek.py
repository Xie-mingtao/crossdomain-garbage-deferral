# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\make_kaiti_v2.py", encoding="utf-8").read()
i = t.find("知道自己")
print(repr(t[i-60:i+40]))
j = t.find("取舍的前提")
print(repr(t[j-40:j+40]))