import sys, io
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权_2026-10-01.md", encoding="utf-8").read()
lines = t.split("\n")
a = int(sys.argv[1]); b = int(sys.argv[2])
for i in range(a, min(b, len(lines))):
    print("%4d| %s" % (i+1, lines[i]))