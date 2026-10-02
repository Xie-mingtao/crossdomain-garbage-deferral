# -*- coding: utf-8 -*-
import sys, io
sys.stdout.reconfigure(encoding="utf-8")
lines = io.open(r"D:\wood\tools\template_dump.txt", encoding="utf-8").read().split("\n")
start = int(sys.argv[1]); end = int(sys.argv[2]); width = int(sys.argv[3]) if len(sys.argv) > 3 else 160
for i in range(start, min(end, len(lines))):
    l = lines[i]
    print("[%3d] %s" % (i+1, l[:width]))