# -*- coding: utf-8 -*-
import sys, os, pathlib
sys.path.insert(0, os.path.join(os.environ["TEMP"], "woodpylibs"))
sys.stdout.reconfigure(encoding="utf-8")
import pymupdf
pdf = os.path.join(os.environ["TEMP"], "wood_preview2.pdf")
doc = pymupdf.open(pdf)
out = pathlib.Path(os.environ["TEMP"]) / "woodpages"
out.mkdir(exist_ok=True)
for i, page in enumerate(doc):
    txt = page.get_text().strip()
    print("p%02d chars=%4d imgs=%d | %s" % (i + 1, len(txt), len(page.get_images()), " ".join(txt.split())[:38]))
    page.get_pixmap(dpi=100).save(str(out / ("p%02d.png" % (i + 1))))
print("rendered to", out)