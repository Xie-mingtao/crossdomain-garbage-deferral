import sys, pathlib
sys.path.insert(0, r"D:\wood\tools\pylibs")
sys.stdout.reconfigure(encoding="utf-8")
import fitz
doc = fitz.open(r"D:\wood\tools\preview.pdf")
out = pathlib.Path(r"D:\wood\tools\pages"); out.mkdir(exist_ok=True)
print("pages:", doc.page_count)
for i in range(doc.page_count):
    pix = doc[i].get_pixmap(dpi=100)
    pix.save(str(out / ("p%02d.png" % (i + 1))))
print("rendered")