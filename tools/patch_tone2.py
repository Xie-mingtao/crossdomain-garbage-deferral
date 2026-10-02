# -*- coding: utf-8 -*-
import io, re, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()
i = t.find("研究计划书")
print("BEFORE:", repr(t[i-120:i+120]))
j = t.find("答辩")
print("BEFORE:", repr(t[j-120:j+120]))

t = t.replace("['论文写作', '第 14—16 周', '英文研究计划书（3—5 页）与论文修订 v2'],",
              "['论文写作', '第 14—16 周', '论文修订与图表复核，形成全稿 v2'],", 1)
t = t.replace("['论文写作', '第 18—20 周', '缓冲期、答辩准备与补充实验'],",
              "['论文写作', '第 18—20 周', '缓冲期、论文定稿与补充实验'],", 1)
io.open(p, "w", encoding="utf-8").write(t)

for k in ["研究计划书", "答辩", "英文"]:
    print("%-8s remaining: %d" % (k, t.count(k)))
for k in ["工作量", "难度可控", "个人", "技术难度", "简单", "容易"]:
    for m in re.finditer(re.escape(k), t):
        s = max(0, m.start()-35); e = min(len(t), m.end()+35)
        print("[%s] ...%s..." % (k, t[s:e].replace("\n", " ")))