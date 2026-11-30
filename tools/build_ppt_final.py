# -*- coding: utf-8 -*-
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn

OUT = r"D:\wood\开题报告_答辩PPT_谢敏涛_终版.pptx"
FONT = "微软雅黑"
INK = RGBColor(0x1F, 0x29, 0x37)
SUB = RGBColor(0x4B, 0x55, 0x63)
ACC = RGBColor(0x0F, 0x76, 0x6E)
LIGHT = RGBColor(0xF3, 0xF6, 0xF5)
LINE = RGBColor(0xD8, 0xDE, 0xDC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def run_fmt(run, size, bold=False, color=INK):
    run.font.size = Pt(size); run.font.bold = bold
    run.font.color.rgb = color; run.font.name = FONT
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {}); rPr.append(ea)
    ea.set("typeface", FONT)


def tb(slide, l, t, w, h, lines, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, space=6, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(space)
        r = p.add_run(); r.text = line; run_fmt(r, size, bold, color)
    return box


def rect(slide, l, t, w, h, fill=LIGHT, line_color=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    sh = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color; sh.line.width = Pt(1)
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try: sh.adjustments[0] = radius
        except Exception: pass
    return sh


def head(slide, no, title):
    rect(slide, 0, 0, 0.14, 7.5, fill=ACC, shape=MSO_SHAPE.RECTANGLE)
    tb(slide, 0.75, 0.5, 0.9, 0.5, [no], size=14, color=ACC, bold=True)
    tb(slide, 1.35, 0.45, 11.2, 0.6, [title], size=27, bold=True)
    ln = slide.shapes.add_connector(1, Inches(0.75), Inches(1.2), Inches(12.6), Inches(1.2))
    ln.line.color.rgb = LINE; ln.line.width = Pt(1)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

# 1 封面
s = prs.slides.add_slide(blank)
rect(s, 0, 0, 13.333, 0.18, fill=ACC, shape=MSO_SHAPE.RECTANGLE)
tb(s, 1.1, 1.6, 11.2, 0.9, ["轻量化迁移学习驱动的"], size=38, bold=True)
tb(s, 1.1, 2.45, 11.2, 0.9, ["垃圾投放引导系统研究与实现"], size=38, bold=True)
tb(s, 1.1, 3.5, 11.2, 0.5, ["本科毕业论文开题报告"], size=21, color=ACC, bold=True)
ln = s.shapes.add_connector(1, Inches(1.1), Inches(4.3), Inches(7.0), Inches(4.3)); ln.line.color.rgb = LINE
tb(s, 1.1, 4.55, 6.0, 1.6,
   ["专　业：计算机科学与技术", "学　生：谢敏涛　　学　号：16230209", "指导教师：娄渊胜"],
   size=17, color=SUB, space=8)
tb(s, 9.6, 4.7, 3.0, 0.5, ["2026 年 11 月"], size=15, color=SUB, align=PP_ALIGN.RIGHT)
notes(s, "各位老师好，我是谢敏涛，学号16230209，指导教师娄渊胜。题目是《轻量化迁移学习驱动的垃圾投放引导系统研究与实现》。")

# 2 背景与问题
s = prs.slides.add_slide(blank)
head(s, "01", "研究背景与问题")
items = [
    ("垃圾厂识别环节仍靠人工目视", "进厂抽检、分拣线工位、出厂质检都靠人判断四大类，标准不一、效率低、无法统计。"),
    ("商用识别方案在厂区跑不动", "几十到上百兆的大模型依赖 GPU 或云接口，厂区工控机带不动，数据外发也有合规风险。"),
    ("误判代价高，纠正无处沉淀", "按类计费与处置，错判直接影响成本；人工纠正只记在本子上，无法复用。"),
]
y = 1.55
for t, d in items:
    rect(s, 0.75, y, 11.85, 1.28)
    tb(s, 1.0, y + 0.14, 11.3, 0.42, [t], size=19, bold=True)
    tb(s, 1.0, y + 0.62, 11.3, 0.55, [d], size=14, color=SUB)
    y += 1.5
tb(s, 0.75, 6.25, 11.85, 0.5, ["目标：在垃圾厂工控机上离线运行，看得准、答得快，没把握时交给人。"], size=18, bold=True, color=ACC)
notes(s, "厂里识别靠人工，商用模型跑不动，误判又直接影响成本。所以目标是在垃圾厂工控机上离线跑，没把握就交给人。")

# 3 研究目标与研究内容（系统需求）
s = prs.slides.add_slide(blank)
head(s, "02", "研究目标与研究内容（系统需求）")
tb(s, 0.75, 1.4, 11.8, 0.35, ["系统需求"], size=15, bold=True, color=ACC)
needs = [("功能需求", "识别四类+细类、投放指引、人工审核、统计与模型卡"),
         ("非功能需求", "≤10MB、P95≤150ms、离线运行、域内准确率≥96%"),
         ("场景需求", "厂区工控机部署、图片不出厂、分拣线节拍内出结果")]
x = 0.75
for k, v in needs:
    rect(s, x, 1.8, 3.85, 1.15)
    tb(s, x + 0.22, 1.95, 3.4, 0.35, [k], size=13, color=SUB)
    tb(s, x + 0.22, 2.28, 3.45, 0.6, [v], size=12.5, bold=True)
    x += 4.0
tb(s, 0.75, 3.15, 11.8, 0.35, ["研究目标"], size=15, bold=True, color=ACC)
tb(s, 0.75, 3.45, 11.8, 0.45, ["三个可验收指标：模型 ≤10MB　｜　单张 P95 ≤150ms　｜　域内准确率 ≥96%"], size=16, bold=True)
tb(s, 0.75, 4.05, 11.8, 0.35, ["研究内容"], size=15, bold=True, color=ACC)
cont = [
    ("① 数据与标准", "39,147 张训练池，四类与 12 细类映射，按内容哈希划分防泄漏"),
    ("② 选型与多任务", "五个骨干同协议对比选型；共享主干双输出头，一次出四类+细类"),
    ("③ 压缩与蒸馏", "FP16 部署；大模型蒸馏小模型补精度"),
    ("④ 三级决策与系统", "低置信转第二级复核，再转人工；实现指引、审核与统计"),
]
y = 4.45
for k, v in cont:
    rect(s, 0.75, y, 11.85, 0.62, fill=WHITE, line_color=LINE)
    tb(s, 1.0, y + 0.13, 2.6, 0.38, [k], size=14, bold=True)
    tb(s, 3.7, y + 0.15, 8.7, 0.38, [v], size=12.5, color=SUB)
    y += 0.7
notes(s, "需求分功能、非功能和场景三类。目标三个可验收指标。内容四块：数据、选型与多任务、压缩与蒸馏、三级决策与系统。")

# 4 技术路线
s = prs.slides.add_slide(blank)
head(s, "03", "技术路线（技术架构）")
layers = [
    ("应用层", "上传识别 · 投放指引 · 人工审核台 · 统计与混淆矩阵"),
    ("服务层", "Flask REST：/classify · /review · /review/stats · /classifier_card"),
    ("模型层", "T1 轻量多任务学生 + T2 第二级复核模型（ONNX Runtime，CPU）"),
    ("数据层", "SQLite(WAL)：审核结论 · 图片哈希 · 原型特征 · 训练/评测记录"),
]
y = 1.45
for k, v in layers:
    rect(s, 0.75, y, 11.85, 0.66)
    tb(s, 1.0, y + 0.16, 1.5, 0.36, [k], size=14, bold=True, color=ACC)
    tb(s, 2.6, y + 0.18, 9.8, 0.36, [v], size=12.5, color=SUB)
    y += 0.74
tb(s, 0.75, 4.55, 11.8, 0.35, ["实施流程"], size=15, bold=True, color=ACC)
steps = ["数据治理", "骨干选型", "单模型多任务", "FP16+蒸馏", "三级决策+系统"]
x = 0.75
for i, st in enumerate(steps):
    rect(s, x, 4.95, 2.12, 0.8, fill=LIGHT if i % 2 == 0 else WHITE)
    tb(s, x + 0.1, 5.14, 1.92, 0.4, [st], size=13.5, bold=True, align=PP_ALIGN.CENTER)
    if i < 4:
        tb(s, x + 2.12, 5.12, 0.3, 0.4, ["→"], size=17, color=ACC, bold=True)
    x += 2.44
tb(s, 0.75, 6.0, 11.85, 0.45, ["训练在 GPU 完成，部署在 CPU 进行；模型统一导出 ONNX，不依赖深度学习框架。"], size=13.5, color=SUB)
notes(s, "架构四层：应用、服务、模型、数据。流程五步：数据治理、选型、多任务、压缩蒸馏、三级决策与系统。")

# 5 模型与技术（一页）
s = prs.slides.add_slide(blank)
head(s, "04", "模型与技术")
tb(s, 0.75, 1.35, 5.6, 0.32, ["模型技术"], size=14, bold=True, color=ACC)
techs = [
    ("骨干", "MobileNetV3-L / EfficientNet-B0（对比 GCNet-EB3 42MB）"),
    ("迁移学习", "ImageNet 预训练 + 两阶段微调、差分学习率"),
    ("多任务", "共享主干 + 双头，一次出 4 类与 12 细类"),
    ("压缩", "FP16 8.07MB；INT8 掉到 0.28 不采用"),
    ("蒸馏", "B0 集成做教师，T=4，学生 +0.99 个点"),
    ("三级决策", "阈值 → 第二级复核 5.8% → 人工"),
    ("推理", "ONNX Runtime，CPU 4 线程，P50 4.16ms"),
]
y = 1.72
for k, v in techs:
    rect(s, 0.75, y, 5.55, 0.6, fill=WHITE, line_color=LINE)
    tb(s, 0.95, y + 0.13, 1.05, 0.36, [k], size=12.5, bold=True, color=ACC)
    tb(s, 2.05, y + 0.15, 4.15, 0.36, [v], size=11.5, color=SUB)
    y += 0.66
tb(s, 6.75, 1.35, 5.9, 0.32, ["技术栈"], size=14, bold=True, color=ACC)
stack = [
    ("训练", "PyTorch + ImageNet 预训练"),
    ("导出/推理", "ONNX + ONNX Runtime（CPU）"),
    ("后端", "Flask + REST"),
    ("数据", "SQLite（WAL）"),
    ("前端", "单页 HTML/CSS/JS，零依赖离线"),
    ("测试", "pytest 292 项 + 精度/延迟基准"),
]
y = 1.72
for k, v in stack:
    rect(s, 6.75, y, 5.85, 0.6, fill=LIGHT)
    tb(s, 6.95, y + 0.13, 1.55, 0.36, [k], size=12.5, bold=True)
    tb(s, 8.55, y + 0.15, 3.9, 0.36, [v], size=11.5, color=SUB)
    y += 0.66
notes(s, "模型技术七条：骨干、迁移学习、多任务、FP16、蒸馏、三级决策、ONNX 推理。技术栈从训练到测试都是常规成熟技术。")

# 6 创新点与落地优势
s = prs.slides.add_slide(blank)
head(s, "05", "创新点与企业落地优势")
tb(s, 0.75, 1.35, 5.6, 0.32, ["三个创新点"], size=14, bold=True, color=ACC)
innov = [
    ("① 轻量化=可验收指标", "≤10MB / P95≤150ms / ≥96%；同一训练池、同一协议比较五个骨干"),
    ("② 快慢模型分工的三级决策", "快模型主判、慢模型只在 5.8% 不确定时复核、再转人工"),
    ("③ 审核变结构化沉淀", "人工结论入库、可导出、可追溯"),
]
y = 1.72
for t, d in innov:
    rect(s, 0.75, y, 5.6, 1.4)
    tb(s, 0.95, y + 0.14, 5.2, 0.4, [t], size=14.5, bold=True)
    tb(s, 0.95, y + 0.6, 5.2, 0.65, [d], size=12, color=SUB)
    y += 1.52
tb(s, 6.75, 1.35, 5.9, 0.32, ["企业落地优势"], size=14, bold=True, color=ACC)
biz = [
    ("适用企业", "垃圾处理厂/转运站、再生资源分拣中心、环卫公司、园区物业"),
    ("部署成本", "一台工控机 + 8MB 模型，无 GPU/云服务，无按次费用"),
    ("使用优势", "离线、数据不出厂；4ms 级响应；判据统一可按类计费"),
    ("普及基础", "厂站多、设备老旧、预算有限，轻量方案易铺开"),
]
y = 1.72
for k, v in biz:
    rect(s, 6.75, y, 5.85, 1.05, fill=WHITE, line_color=LINE)
    tb(s, 6.95, y + 0.12, 1.45, 0.36, [k], size=12.5, bold=True, color=ACC)
    tb(s, 8.4, y + 0.12, 4.05, 0.85, [v], size=11, color=SUB)
    y += 1.12
notes(s, "创新点三条：把轻量化变成可验收指标并做受控选型；给出 INT8 失效证据；审核变结构化沉淀。落地面向垃圾厂、转运站、分拣中心，一台工控机加 8MB 模型即可。")

# 7 已完成工作与难点
s = prs.slides.add_slide(blank)
head(s, "06", "已完成工作与难点")
cards = [("训练池", "39,147 张"), ("FP16 模型", "8.07 MB"), ("CPU 单张", "P50 4.16ms"), ("四类准确率", "0.9575 / 0.9725")]
x = 0.75
for k, v in cards:
    rect(s, x, 1.45, 2.92, 1.05)
    tb(s, x + 0.2, 1.6, 2.5, 0.3, [k], size=12, color=SUB)
    tb(s, x + 0.2, 1.92, 2.6, 0.42, [v], size=19, bold=True, color=ACC)
    x += 3.02
tb(s, 0.75, 2.7, 11.85, 0.4, ["蒸馏：同种子基线 0.9081 → 0.9180（+0.99）　｜　三级决策：5.8% 复核换整体 +1.38 个点　｜　INT8：0.97→0.28，不采用"], size=13.5, color=SUB)
tb(s, 0.75, 3.35, 11.85, 0.35, ["三个难点与应对"], size=14, bold=True, color=ACC)
diffs = [
    ("小模型精度不够", "迁移学习 + 蒸馏补回（+0.99）"),
    ("模型会自信答错", "阈值 + 第二级复核 + 人工兜底"),
    ("评价不能自说自话", "域内/真实照片/严格未见三口径并列"),
]
x = 0.75
for k, v in diffs:
    rect(s, x, 3.75, 3.85, 1.25, fill=WHITE, line_color=LINE)
    tb(s, x + 0.2, 3.9, 3.5, 0.35, [k], size=13, bold=True)
    tb(s, x + 0.2, 4.28, 3.5, 0.6, [v], size=11.5, color=SUB)
    x += 4.0
tb(s, 0.75, 5.25, 11.85, 0.35, ["预期成果"], size=14, bold=True, color=ACC)
outs = ["可运行系统（离线、CPU、8MB）", "完整实验与三口径评测报告", "毕业论文与答辩材料"]
x = 0.75
for o in outs:
    rect(s, x, 5.62, 3.85, 0.7)
    tb(s, x + 0.2, 5.76, 3.5, 0.4, [o], size=12, color=SUB)
    x += 4.0
notes(s, "已完成：三万九千张数据、8MB 模型、4ms、0.97。蒸馏 +0.99，三级决策 +1.38。难点三个及应对。预期产出系统、报告和论文。")

# 8 进度与结束
s = prs.slides.add_slide(blank)
head(s, "07", "进度安排")
phases = [
    ("2026.9-11", "调研与开题（已完成）"),
    ("2026.12-2027.1", "选型实验、压缩蒸馏、阈值标定"),
    ("2027.1-2", "系统实现与测试"),
    ("2027.3.1-3.10", "实验分析与论文初稿"),
    ("2027.3-5", "修改、预答辩、答辩、定稿"),
]
y = 1.5
for i, (t, d) in enumerate(phases):
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(1.0), Inches(y + 0.14), Inches(0.14), Inches(0.14))
    dot.fill.solid(); dot.fill.fore_color.rgb = ACC; dot.line.fill.background()
    tb(s, 1.35, y, 2.4, 0.4, [t], size=13.5, bold=True, color=ACC)
    tb(s, 3.9, y, 8.6, 0.4, [d], size=14)
    y += 0.68
rect(s, 0.75, 5.2, 11.85, 1.5)
tb(s, 1.0, 5.4, 11.3, 0.45, ["一句话总结：把 40MB 压到 8MB，普通工控机 4ms 出结果，没把握转第二级模型和人工。"], size=15, bold=True)
tb(s, 1.0, 5.95, 11.3, 0.45, ["汇报完毕，请各位老师批评指正"], size=14, color=SUB)
notes(s, "进度：三月十号前完成实验、分析和初稿，之后修改与答辩。一句话总结……汇报完毕，请老师批评指正。")

prs.save(OUT)
print(OUT, len(prs.slides.__iter__.__self__._sldIdLst))
