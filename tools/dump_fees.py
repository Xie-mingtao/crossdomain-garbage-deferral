import sys, re
sys.path.insert(0, r"D:\wood\tools")
from pdftext2 import text
for src, dst in [(r"D:\wood\raw\fees-intl.pdf", r"D:\wood\txt\fees-intl.txt"), (r"D:\wood\raw\fees-local.pdf", r"D:\wood\txt\fees-local.txt")]:
    t = text(src)
    open(dst, "w", encoding="utf-8").write(t)
    s = re.sub(r"\s+", " ", " ".join(l for l in t.split("\n") if l))
    print("=====", dst, len(s), "chars =====")
    print(s[:5200])
    print()
