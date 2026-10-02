# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()
pairs = [
 ("方法层面，校准、选择性预测与弃权决策的核心实现是数组运算与少量统计检验，技术难度可控，主要工作量在于把实验做对、把图做清楚、把结论说严谨，而不是发明新算法。",
  "方法层面，校准、选择性预测与弃权决策的核心实现以数组运算与统计检验为主，技术路线明确；研究工作的重点在于实验设计的严密性、结果呈现的清晰性与结论表述的严谨性，而非提出新的算法结构。"),
 ("其中有一个容易被忽略的技术细节：",
  "其中存在一个在实现中容易被忽略的技术细节："),
]
for a, b in pairs:
    assert a in t, a[:30]
    t = t.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(t)
print("patched final tone fixes")