# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()

old_fn = '''def make_table(rows, total_twips=9005):
    ncols = len(rows[0])
    base = total_twips // ncols
    cols = [base] * ncols
    cols[-1] = total_twips - base * (ncols - 1)'''
new_fn = '''def make_table(rows, widths_cm=None, total_twips=9005):
    ncols = len(rows[0])
    if widths_cm:
        cols = [int(round(w * 566.93)) for w in widths_cm]
        cols[-1] += total_twips - sum(cols)
    else:
        base = total_twips // ncols
        cols = [base] * ncols
        cols[-1] = total_twips - base * (ncols - 1)'''
assert old_fn in t, "fn not found"
t = t.replace(old_fn, new_fn)

pairs = [
    ("    ['—', '无', 'Textile Trash', '移入未知类（OOD）测试集'],\n]))",
     "    ['—', '无', 'Textile Trash', '移入未知类（OOD）测试集'],\n], [1.8, 4.6, 4.6, 4.8]))"),
    ("    ['温度缩放', '在验证集上学习标量温度，重新缩放 logits', '可忽略', '事后校准组件，可叠加于上述评分'],\n]))",
     "    ['温度缩放', '在验证集上学习标量温度，重新缩放 logits', '可忽略', '事后校准组件，可叠加于上述评分'],\n], [2.2, 5.6, 1.8, 6.2]))"),
    ("    ['E7', '效率基准', '单张图像', '—', 'ONNX Runtime CPU 推理延迟'],\n]))",
     "    ['E7', '效率基准', '单张图像', '—', 'ONNX Runtime CPU 推理延迟'],\n], [1.1, 2.5, 4.0, 4.1, 4.1]))"),
    ("    ['论文写作', '第 18—20 周', '缓冲期、答辩准备与补充实验'],\n]))",
     "    ['论文写作', '第 18—20 周', '缓冲期、答辩准备与补充实验'],\n], [2.3, 2.7, 10.8]))"),
    ("    ['learning to defer', '65', '抽取人机协同弃权相关文献阅读'],\n]))",
     "    ['learning to defer', '65', '抽取人机协同弃权相关文献阅读'],\n], [7.6, 1.8, 6.4]))"),
]
for a, b in pairs:
    assert a in t, "pattern not found: " + a[:40]
    t = t.replace(a, b, 1)

io.open(p, "w", encoding="utf-8").write(t)
print("patched")