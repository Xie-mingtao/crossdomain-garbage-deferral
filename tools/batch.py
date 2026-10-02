import sys, re, html, os, io, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from htmltext import to_text
os.makedirs(r"D:\wood\txt", exist_ok=True)
for src in glob.glob(r"D:\wood\raw\*.html"):
    name = os.path.splitext(os.path.basename(src))[0]
    raw = open(src, encoding="utf-8", errors="replace").read()
    out = r"D:\wood\txt\%s.txt" % name
    with open(out, "w", encoding="utf-8") as f:
        f.write(to_text(raw))
    print(name, os.path.getsize(out))
