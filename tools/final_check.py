# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding="utf-8")
from docx import Document
d = Document(r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx")
text = "\n".join(p.text for p in d.paragraphs)
for t in d.tables:
    for row in t.rows:
        for c in row.cells:
            text += "\n" + c.text
bad = ["硕士", "申请", "毕业设计", "故事", "知道自己", "伪造", "研究计划书", "答辩", "演示载体",
       "便宜", "划算", "很容易", "不现实", "Monash", "马来", "UM ", "英文研究计划"]
print("banned terms remaining:", {b: text.count(b) for b in bad if text.count(b)})
print("paragraphs:", len(d.paragraphs), "tables:", len(d.tables), "images:", len(d.inline_shapes))
for p in d.paragraphs:
    if p.text.startswith(("1选题", "6创新点")):
        pass
print("first para:", d.paragraphs[0].text)