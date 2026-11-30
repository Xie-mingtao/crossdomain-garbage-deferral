# -*- coding: utf-8 -*-
"""build_proposal_pptx - 生成 3 分钟开题报告 PPT（16:9，白底学术风）。"""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn
import copy

OUT = r"D:\wood\开题报告_答辩PPT_谢敏涛_v5.pptx"
FONT = "微软雅黑"
INK = RGBColor(0x1F, 0x29, 0x37)
SUB = RGBColor(0x4B, 0x55, 0x63)
ACC = RGBColor(0x0F, 0x76, 0x6E)
LIGHT = RGBColor(0xF3, 0xF6, 0xF5)
LINE = RGBColor(0xD8, 0xDE, 0xDC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_run(run, size, bold=False, color=INK, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", font)


def textbox(slide, left, top, width, height, lines, size=18, bold=False, color=INK,
            align=PP_ALIGN.LEFT, space=6, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        r = p.add_run()
        r.text = line
        set_run(r, size, bold, color)
    return tb


def rect(slide, left, top, width, height, fill=LIGHT, line_color=None, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line_color is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(1)
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    return sh


def head(slide, no, title):
    rect(slide, 0, 0, 0.14, 7.5, fill=ACC, shape=MSO_SHAPE.RECTANGLE)
    textbox(slide, 0.75, 0.55, 1.0, 0.5, [no], size=14, color=ACC, bold=True)
    textbox(slide, 1.35, 0.5, 11.2, 0.6, [title], size=28, bold=True)
    ln = slide.shapes.add_connector(1, Inches(0.75), Inches(1.25), Inches(12.6), Inches(1.25))
    ln.line.color.rgb = LINE
    ln.line.width = Pt(1)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------- 1 封面 ----------
    s = prs.slides.add_slide(blank)
    rect(s, 0, 0, 13.333, 0.18, fill=ACC, shape=MSO_SHAPE.RECTANGLE)
    textbox(s, 1.1, 1.75, 11.2, 1.0, ["轻量化迁移学习驱动的"], size=40, bold=True)
    textbox(s, 1.1, 2.65, 11.2, 1.0, ["垃圾投放引导系统研究与实现"], size=40, bold=True)
    textbox(s, 1.1, 3.75, 11.2, 0.5, ["本科毕业论文开题报告"], size=22, color=ACC, bold=True)
    ln = s.shapes.add_connector(1, Inches(1.1), Inches(4.55), Inches(7.2), Inches(4.55))
    ln.line.color.rgb = LINE
    textbox(s, 1.1, 4.85, 5.0, 1.3,
            ["专　业：计算机科学与技术", "学　生：谢敏涛", "学　号：（请填学号）", "指导教师：娄渊胜"],
            size=18, color=SUB, space=8)
    textbox(s, 9.6, 4.95, 3.0, 0.5, ["2026 年 11 月"], size=16, color=SUB, align=PP_ALIGN.RIGHT)
    notes(s, "各位老师好，我是计算机科学与技术专业的谢敏涛，指导教师是娄渊胜老师。我的题目是《轻量化迁移学习驱动的垃圾投放引导系统研究与实现》。下面用三分钟汇报选题、内容和已完成的工作。")

    # ---------- 2 背景与问题 ----------
    s = prs.slides.add_slide(blank)
    head(s, "01", "为什么做这个题目")
    items = [
        ("垃圾厂的识别环节仍靠人工目视",
         "进厂垃圾抽检、分拣线工位、出厂质检都要人工判断四大类，标准不一、效率低，也无法形成可统计的数据。"),
        ("商用识别方案在厂区跑不动",
         "公开研究与企业方案多为几十兆到上百兆的大模型，依赖 GPU 或云端接口，厂区工控机和老旧电脑带不动，也常有数据外发的合规问题。"),
        ("误判代价高，错判后无处沉淀",
         "垃圾厂按类计费与处置，错判直接影响成本；而人工纠正的结论目前只记在本子上，无法沉淀成可复用数据。"),
    ]
    y = 1.65
    for i, (t, d) in enumerate(items):
        rect(s, 0.75, y, 11.85, 1.38)
        textbox(s, 1.05, y + 0.18, 11.2, 0.42, [t], size=20, bold=True)
        textbox(s, 1.05, y + 0.68, 11.2, 0.6, [d], size=15, color=SUB)
        y += 1.62
    textbox(s, 0.75, 6.55, 11.85, 0.5,
            ["目标：在垃圾厂的普通工控机上离线运行，看得准、答得快，没把握时明确交给人。"],
            size=18, bold=True, color=ACC)
    notes(s, "先说为什么做。垃圾分类四类标准已经统一，但居民对边界物品仍然拿不准。另一方面，现有识别模型普遍偏大，离不开 GPU；而且模型遇到没学过的东西会自信地答错。所以我的目标很朴素：普通电脑上就能跑，答得准、答得快，没把握就明确交给人。")

    # ---------- 3 目标与内容 ----------
    s = prs.slides.add_slide(blank)
    head(s, "02", "研究目标与研究内容")
    textbox(s, 0.75, 1.5, 11.85, 0.4, ["三个可验收的指标"], size=17, color=ACC, bold=True)
    goals = [("模型体积", "≤ 10 MB"), ("单张延迟", "P95 ≤ 150 ms"), ("域内准确率", "≥ 96%")]
    x = 0.75
    for name, val in goals:
        rect(s, x, 1.95, 3.85, 1.15)
        textbox(s, x + 0.25, 2.12, 3.3, 0.4, [name], size=15, color=SUB)
        textbox(s, x + 0.25, 2.55, 3.3, 0.45, [val], size=26, bold=True, color=ACC)
        x += 4.0
    textbox(s, 0.75, 3.42, 11.85, 0.4, ["四项研究内容"], size=17, color=ACC, bold=True)
    contents = [
        ("① 数据与标准", "整合 39,147 张图像，统一四类与 12 个细类的映射，按内容哈希划分数据，杜绝训练测试重叠。"),
        ("② 骨干选型与多任务", "对比 MobileNetV3、EfficientNet-B0/B3、ResNet50、GCNet-EB3，选一个适合 CPU 的骨干；共享主干加两个输出头，一次推理同时给出四类和细类。"),
        ("③ 压缩与蒸馏", "对比 FP32/FP16/INT8 三种精度；用大模型作教师、小模型作学生做知识蒸馏，把精度补回来。"),
        ("④ 三级决策与系统", "模型没把握时转第二级模型复核，仍不确定则转人工；实现投放指引、人工审核与统计界面。"),
    ]
    y = 3.9
    for t, d in contents:
        rect(s, 0.75, y, 11.85, 0.72, fill=WHITE, line_color=LINE)
        textbox(s, 1.0, y + 0.14, 2.9, 0.45, [t], size=16, bold=True)
        textbox(s, 4.0, y + 0.16, 8.4, 0.45, [d], size=13, color=SUB)
        y += 0.8
    notes(s, "研究目标做成三个能验收的指标：模型不超过 10 MB，单张 CPU 延迟 P95 不超过 150 毫秒，域内准确率不低于 96%。围绕指标做四件事：数据治理、骨干选型与多任务、压缩与蒸馏、三级决策与系统实现。")

    # ---------- 4 技术路线 ----------
    s = prs.slides.add_slide(blank)
    head(s, "03", "技术路线")
    steps = [
        ("数据治理", "四类与细类映射\n按哈希划分数据集"),
        ("骨干选型", "五个骨干同协议训练\n按精度/体积/延迟选型"),
        ("单模型多任务", "共享主干 + 双输出头\n一次推理出两类结果"),
        ("压缩与蒸馏", "FP16 部署\n教师模型蒸馏学生"),
        ("三级决策与系统", "低置信转二级复核\n仍不确定转人工"),
    ]
    x = 0.72
    for i, (t, d) in enumerate(steps):
        rect(s, x, 1.95, 2.12, 1.85, fill=LIGHT if i % 2 == 0 else WHITE,
             line_color=None if i % 2 == 0 else LINE)
        textbox(s, x + 0.14, 2.12, 1.84, 0.45, [t], size=16, bold=True, align=PP_ALIGN.CENTER)
        textbox(s, x + 0.10, 2.68, 1.92, 0.9, d.split("\n"), size=11.5, color=SUB, align=PP_ALIGN.CENTER, space=2)
        if i < 4:
            textbox(s, x + 2.12, 2.62, 0.32, 0.5, ["→"], size=20, color=ACC, bold=True)
        x += 2.44
    textbox(s, 0.72, 4.15, 11.9, 0.45, ["训练在 GPU 上完成，部署在 CPU 上进行；模型统一导出为 ONNX，不依赖深度学习框架。"],
            size=15, color=SUB)
    rect(s, 0.72, 4.85, 11.9, 1.75)
    textbox(s, 1.0, 5.02, 11.3, 0.4, ["与已有工作的区别"], size=15, bold=True)
    textbox(s, 1.0, 5.48, 11.3, 1.0, [
        "不追求新网络结构：用同一训练池、同一训练协议横向比较候选骨干，选型有数据支撑；",
        "不做双模型串联：一个模型一次推理同时给出四类和细类，体积减半、延迟不叠加；",
        "把“不确定”当一等公民：先转第二级模型，再转人工，并保留人工结论。",
    ], size=13.5, color=SUB, space=4)
    notes(s, "技术路线分五步：数据治理，五个骨干在同一协议下训练并按精度、体积、延迟选型，然后做单模型多任务，接着是 FP16 压缩和蒸馏，最后是三级决策和系统实现。和已有工作相比有三点不同：选型有实测数据，不用双模型串联，把不确定样本单独处理。")

    # ---------- 5 技术栈 ----------
    s = prs.slides.add_slide(blank)
    head(s, "04", "技术栈")
    rows = [
        ("训练", "PyTorch + ImageNet 预训练骨干，两阶段迁移学习（先冻结主干训分类头，再全解冻差分学习率）"),
        ("推理", "ONNX Runtime，CPU 单线程队列 + 固定 4 线程，模型 FP16 量化"),
        ("后端", "Flask + REST 接口（分类、审核、统计、模型卡），推理线程与请求线程分离"),
        ("数据", "SQLite（WAL 模式），存审核结论、图片哈希、原型特征；训练数据按内容哈希分组"),
        ("前端", "单页 HTML/CSS/JS，零外部依赖，离线可用，含上传、结论、投放指引与审核台"),
        ("测试", "pytest 自动化测试 292 项，另有 ONNX 精度与延迟基准脚本"),
    ]
    y = 1.55
    for i, (k, v) in enumerate(rows):
        fill = LIGHT if i % 2 == 0 else WHITE
        rect(s, 0.75, y, 11.85, 0.78, fill=fill, line_color=None if i % 2 == 0 else LINE)
        textbox(s, 1.0, y + 0.19, 1.3, 0.42, [k], size=16, bold=True, color=ACC)
        textbox(s, 2.35, y + 0.2, 10.0, 0.42, [v], size=13.5, color=SUB)
        y += 0.84
    notes(s, "技术栈都很常规：训练用 PyTorch 和公开预训练骨干，推理用 ONNX Runtime 跑在 CPU 上，后端 Flask，数据 SQLite，前端是零依赖的单页，离线也能用，测试用 pytest。没有引入重型框架，目的是让系统在普通电脑上可复现。")

    # ---------- 5 模型与技术 ----------
    s = prs.slides.add_slide(blank)
    head(s, "05", "用了哪些模型与技术")
    techs = [
        ("骨干网络", "MobileNetV3-Large / EfficientNet-B0（对比 GCNet-EB3 42 MB）"),
        ("迁移学习", "ImageNet 预训练 + 两阶段微调：先冻结主干训分类头，再全解冻、差分学习率、余弦退火、早停"),
        ("单模型多任务", "共享主干 + 双分类头，一次前向同时输出 4 大类与 12 细类"),
        ("数值压缩", "FP16 部署（8.07 MB）；INT8 实测掉点 0.97→0.28，不采用"),
        ("知识蒸馏", "EfficientNet-B0 集成做教师，软标签温度 4、权重 0.5，学生精度 +0.99 个点"),
        ("三级决策", "置信度阈值 → 第二级模型复核（5.8%）→ 人工兜底"),
        ("推理与部署", "ONNX Runtime，CPU 4 线程，单张 P50 4.16 ms / P95 9.13 ms"),
    ]
    y = 1.55
    for k, v in techs:
        rect(s, 0.75, y, 11.85, 0.66, fill=WHITE, line_color=LINE)
        textbox(s, 1.0, y + 0.17, 1.9, 0.4, [k], size=15, bold=True, color=ACC)
        textbox(s, 3.0, y + 0.17, 9.4, 0.4, [v], size=13.5, color=SUB)
        y += 0.72
    notes(s, "用到的模型技术：骨干用 MobileNetV3-L 和 EfficientNet-B0；训练是 ImageNet 预训练加两阶段迁移学习；结构上共享主干双头，一次出四类和细类；压缩选 FP16；再用知识蒸馏补精度；最后三级决策兜底，部署在 ONNX Runtime CPU 上。")

    # ---------- 6 创新点与企业落地优势 ----------
    s = prs.slides.add_slide(blank)
    head(s, "06", "创新点与企业落地优势")
    textbox(s, 0.75, 1.5, 5.5, 0.35, ["三个创新点"], size=15, bold=True, color=ACC)
    innov = [
        ("① 轻量化 = 可验收指标",
         "≤10MB / P95≤150ms / ≥96%，同一训练池、同一协议横向比较五个骨干"),
        ("② INT8 失效的负面证据",
         "实测准确率 0.97 降到 0.28–0.34，补充 CPU 侧部署证据链"),
        ("③ 审核从记录变结构化沉淀",
         "人工结论入库、可导出、可追溯，而不是记在本子上"),
    ]
    y = 1.95
    for t, d in innov:
        rect(s, 0.75, y, 5.6, 1.45)
        textbox(s, 0.98, y + 0.14, 5.2, 0.4, [t], size=15, bold=True)
        textbox(s, 0.98, y + 0.6, 5.2, 0.7, [d], size=12.5, color=SUB)
        y += 1.58
    textbox(s, 6.85, 1.5, 5.7, 0.35, ["企业落地优势"], size=15, bold=True, color=ACC)
    biz = [
        ("适用企业", "垃圾处理厂与转运站、再生资源分拣中心、环卫服务公司、园区物业"),
        ("部署成本", "一台普通工控机 + 8MB 模型，无需 GPU 与云服务；单机部署，无按次调用费用"),
        ("使用优势", "离线运行、图片不出厂；4ms 级响应跟得上分拣线节拍；判据统一可按类计费与考核"),
        ("普及基础", "厂站数量多、设备老旧、预算有限，轻量离线方案比大模型方案更容易铺开"),
    ]
    y = 1.95
    for k, v in biz:
        rect(s, 6.85, y, 5.75, 1.05, fill=WHITE, line_color=LINE)
        textbox(s, 7.05, y + 0.12, 1.5, 0.4, [k], size=13, bold=True, color=ACC)
        textbox(s, 8.6, y + 0.12, 3.9, 0.85, [v], size=11.5, color=SUB)
        y += 1.12
    notes(s, "创新点三条：把轻量化变成可验收指标并用统一协议做选型；给出 INT8 失效的负面证据；把人工审核从记录变成结构化沉淀。落地优势：面向垃圾厂、转运站、分拣中心等企业，一台工控机加 8MB 模型即可，不用 GPU 和云服务，离线运行数据不出厂，判据统一便于按类计费与考核。")

    # ---------- 5.5 难点与预期成果 ----------
    s = prs.slides.add_slide(blank)
    head(s, "07", "难点与预期成果")
    diffs = [
        ("难点一：小模型精度不够",
         "轻量骨干容量有限。应对：ImageNet 预训练 + 两阶段迁移学习，再用大模型做知识蒸馏补回精度（实测 +0.99 个点）。"),
        ("难点二：模型会自信地答错",
         "没学过的物体给出高置信错误答案。应对：置信度阈值 + 第二级模型复核 + 人工兜底，用复核率—准确率曲线标定工作点。"),
        ("难点三：评价不能自说自话",
         "只报域内准确率会虚高。应对：域内 / 真实照片 / 严格未见三套口径并列，提前构建严格未见评测集。"),
    ]
    y = 1.6
    for t, d in diffs:
        rect(s, 0.75, y, 11.85, 1.2)
        textbox(s, 1.0, y + 0.14, 11.3, 0.4, [t], size=17, bold=True)
        textbox(s, 1.0, y + 0.6, 11.3, 0.5, [d], size=13, color=SUB)
        y += 1.32
    textbox(s, 0.75, 5.85, 11.85, 0.4, ["预期成果"], size=15, bold=True, color=ACC)
    outcomes = ["可运行系统（离线、CPU、8 MB）", "完整实验与三口径评测报告", "毕业论文与答辩材料"]
    x = 0.75
    for o in outcomes:
        rect(s, x, 6.25, 3.85, 0.7, fill=WHITE, line_color=LINE)
        textbox(s, x + 0.2, 6.42, 3.5, 0.4, [o], size=13, color=SUB)
        x += 4.0
    notes(s, "难点有三个：小模型精度不够，用迁移学习和蒸馏补；模型会自信答错，用三级决策兜底；评价容易自说自话，用三套口径并列。预期产出是可运行系统、评测报告和论文。")

    # ---------- 6 已完成工作 ----------
    s = prs.slides.add_slide(blank)
    head(s, "08", "已完成的工作（截至 2026 年 11 月）")
    cards = [
        ("训练池", "39,147 张", "30088 / 6229 / 2830"),
        ("FP16 模型", "8.07 / 7.72 MB", "MobileNetV3-L / EfficientNet-B0"),
        ("CPU 单张", "4.0 / 16.8 ms", "P50，四线程，ONNX Runtime"),
        ("四类准确率", "0.9575 / 0.9725", "上述两个模型，测试集实测"),
    ]
    x, y = 0.75, 1.6
    for name, val, note in cards:
        rect(s, x, y, 2.92, 1.5)
        textbox(s, x + 0.22, y + 0.16, 2.5, 0.35, [name], size=13, color=SUB)
        textbox(s, x + 0.22, y + 0.55, 2.55, 0.5, [val], size=20, bold=True, color=ACC)
        textbox(s, x + 0.22, y + 1.05, 2.5, 0.35, [note], size=9.5, color=SUB)
        x += 3.02
    y = 3.3
    rect(s, 0.75, y, 5.8, 2.15)
    textbox(s, 1.0, y + 0.15, 5.3, 0.35, ["知识蒸馏"], size=15, bold=True)
    textbox(s, 1.0, y + 0.55, 5.3, 1.4, [
        "教师：EfficientNet-B0 两个种子集成",
        "学生：MobileNetV3-L，温度 4，权重 0.5",
        "结果：同种子基线 0.9081 → 0.9180，+0.99 个点",
        "代价：体积、延迟不变",
    ], size=13, color=SUB, space=4)
    rect(s, 6.82, y, 5.8, 2.15)
    textbox(s, 7.07, y + 0.15, 5.3, 0.35, ["三级决策与对照实验"], size=15, bold=True)
    textbox(s, 7.07, y + 0.55, 5.3, 1.4, [
        "仅 5.8% 的图片转第二级复核，整体准确率 +1.38 个点",
        "INT8 量化：准确率降到 0.28–0.34，故不采用",
        "系统接口与界面完成，pytest 292 项通过",
    ], size=13, color=SUB, space=4)
    notes(s, "已经完成的工作：整理出三万九千张训练池；两个候选模型 FP16 后分别是 8.07 和 7.72 MB，CPU 单张五十百分位 4 毫秒和 16.8 毫秒，四类准确率 95.75% 和 97.25%。蒸馏让同种子基线提升约 1 个点，体积延迟不变。三级决策只用 5.8% 的图片转复核，整体再提升 1.38 个点。INT8 我们试过，掉点严重，所以不用，这条会如实写进论文。")

    # ---------- 7 进度 ----------
    s = prs.slides.add_slide(blank)
    head(s, "09", "进度安排")
    phases = [
        ("2026.9—11", "调研与开题", "已完成：文献调研、数据治理、可行性验证、开题"),
        ("2026.12—2027.1", "选型与实验", "骨干选型、多任务验证、精度对比、蒸馏与阈值标定"),
        ("2027.1—2", "系统实现与测试", "后端、前端、数据库、闭环打通；功能与性能测试"),
        ("2027.3.1—3.10", "实验与论文初稿", "全部实验数据分析、图表、初稿交导师审核"),
        ("2027.3—5", "修改与答辩", "查重、预答辩、正式答辩、提交终稿"),
    ]
    y = 1.7
    for i, (t, name, d) in enumerate(phases):
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(1.05), Inches(y + 0.16), Inches(0.16), Inches(0.16))
        dot.fill.solid()
        dot.fill.fore_color.rgb = ACC
        dot.line.fill.background()
        if i < len(phases) - 1:
            ln = s.shapes.add_connector(1, Inches(1.13), Inches(y + 0.34), Inches(1.13), Inches(y + 1.05))
            ln.line.color.rgb = LINE
        textbox(s, 1.45, y + 0.02, 2.45, 0.4, [t], size=14, bold=True, color=ACC)
        textbox(s, 3.95, y + 0.02, 2.2, 0.4, [name], size=15, bold=True)
        textbox(s, 6.2, y + 0.04, 6.3, 0.4, [d], size=13, color=SUB)
        y += 1.02
    notes(s, "进度上，九月到十一月完成调研、数据和可行性验证，本月完成开题；十二月到一月做选型和实验；一月到二月做系统实现和测试；三月十号之前完成全部实验、数据分析和论文初稿，之后是修改、预答辩和正式答辩。")

    # ---------- 8 结束 ----------
    s = prs.slides.add_slide(blank)
    rect(s, 0, 0, 13.333, 0.18, fill=ACC, shape=MSO_SHAPE.RECTANGLE)
    textbox(s, 1.1, 1.9, 11.2, 0.8, ["一句话总结"], size=18, color=ACC, bold=True)
    textbox(s, 1.1, 2.5, 11.2, 1.6, [
        "把 40 MB 的模型压到 8 MB，在普通 CPU 上 4 毫秒给出结果；",
        "没把握时转第二级模型复核，再不确定就交给人工。",
    ], size=26, bold=True, space=10)
    textbox(s, 1.1, 4.6, 11.2, 0.5, ["汇报完毕，请各位老师批评指正"], size=20, color=SUB)
    notes(s, "用一句话总结：把原来四十多兆的模型压到八兆，在普通电脑上四毫秒出结果，没把握就转第二级模型和人工。请各位老师批评指正，谢谢。")

    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
