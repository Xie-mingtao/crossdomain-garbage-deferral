import sys, os, glob
sys.path.insert(0, r"D:\wood\tools")
from htmltext import to_text
for src in glob.glob(r"D:\wood\raw\*.html"):
    name = os.path.splitext(os.path.basename(src))[0]
    out = r"D:\wood\txt\%s.txt" % name
    with open(src, encoding="utf-8", errors="replace") as f: raw = f.read()
    with open(out, "w", encoding="utf-8") as f: f.write(to_text(raw))
    print(name, os.path.getsize(out))
