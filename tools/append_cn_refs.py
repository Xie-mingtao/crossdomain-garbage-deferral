# -*- coding: utf-8 -*-
"""只向参考文献末尾追加 5 条中文文献：直接改写 word/document.xml，
其余 zip 条目按原字节复制，不改动文档的其他任何内容。"""
import copy, io, os, re, shutil, sys, zipfile
sys.stdout.reconfigure(encoding="utf-8")
from lxml import etree

DOCX = r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx"
BAK = r"D:\wood\tools\backup_before_cn_refs.docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"

NEW_REFS = [
    "[19] 王子鹏, 张荣芬, 刘宇红, 等. 面向边缘计算设备的改进型YOLOv3垃圾分类检测模型[J]. 激光与光电子学进展, 2022, 59(4): 0415002. DOI: 10.3788/lop202259.0415002.",
    "[20] 罗安能, 万海斌, 司志巍, 等. 基于改进YOLOv5s的可回收垃圾检测算法[J]. 激光与光电子学进展, 2023, 60(10): 1010010. DOI: 10.3788/lop220603.",
    "[21] 宋子壮, 杨嘉伟, 张东方, 等. 基于无监督域适应的低空海面红外目标检测[J]. 光学学报, 2022, 42(4): 0415001. DOI: 10.3788/aos202242.0415001.",
    "[22] 杨红云, 肖小梅, 黄琼, 等. 基于卷积神经网络和迁移学习的水稻害虫识别[J]. 激光与光电子学进展, 2022, 59(16): 1615004. DOI: 10.3788/lop202259.1615004.",
    "[23] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.",
]

lock = os.path.join(os.path.dirname(DOCX), "~$" + os.path.basename(DOCX)[2:])
if os.path.exists(lock):
    print("LOCKED: 文档正在 Word 中打开，请先关闭并保存后再运行。")
    sys.exit(1)

shutil.copyfile(DOCX, BAK)
print("backup ->", BAK)

with zipfile.ZipFile(DOCX, "r") as z:
    names = z.namelist()
    items = {n: z.read(n) for n in names}

root = etree.fromstring(items["word/document.xml"])
body = root.find(W + "body")

paras = body.findall(W + "p")
last_ref = None
for p in paras:
    txt = "".join(t.text or "" for t in p.iter(W + "t"))
    if txt.strip().startswith("[18]"):
        last_ref = p
if last_ref is None:
    print("ERROR: 未找到 [18] 参考文献段落")
    sys.exit(1)
print("anchor paragraph found:", "".join(t.text or "" for t in last_ref.iter(W + "t"))[:50])

anchor = last_ref
for ref in NEW_REFS:
    newp = copy.deepcopy(last_ref)
    for node in newp.iter():
        for k in list(node.attrib):
            if k.startswith(W14):
                del node.attrib[k]
    ts = newp.findall(".//" + W + "t")
    for extra in ts[1:]:
        extra.getparent().remove(extra)
    ts[0].text = ref
    ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    anchor.addnext(newp)
    anchor = newp

new_xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

tmp = DOCX + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        if n == "word/document.xml":
            z.writestr(n, new_xml)
        else:
            z.writestr(n, items[n])
os.replace(tmp, DOCX)
print("appended %d Chinese references" % len(NEW_REFS))
print("new size: %.1f KB" % (os.path.getsize(DOCX) / 1024.0))