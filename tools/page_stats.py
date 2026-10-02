import sys
sys.path.insert(0, r"D:\wood\tools\pylibs")
import pymupdf
sys.stdout.reconfigure(encoding="utf-8")
doc = pymupdf.open(r"D:\wood\tools\preview.pdf")
for i, page in enumerate(doc):
    txt = page.get_text().strip()
    head = " ".join(txt.split())[:40]
    print("p%02d chars=%4d imgs=%d | %s" % (i + 1, len(txt), len(page.get_images()), head))