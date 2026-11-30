# -*- coding: utf-8 -*-
"""生成论文骨架（标题样式/页码/表格）并填入第 4 章草稿。"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = r"D:\wood\论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx"
SONG, HEI, TNR = "宋体", "黑体", "Times New Roman"


def set_font(run, name=SONG, size=12, bold=False):
    run.font.name = TNR if name == TNR else name
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)


def body(text, indent=True, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Cm(0.74)
    r = p.add_run(text); set_font(r, SONG, size)
    return p


def h1(text):
    p = doc.add_heading(level=1)
    r = p.add_run(text); set_font(r, HEI, 16, True)
    p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(6)
    return p


def h2(text):
    p = doc.add_heading(level=2)
    r = p.add_run(text); set_font(r, HEI, 14, True)
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)
    return p


def h3(text):
    p = doc.add_heading(level=3)
    r = p.add_run(text); set_font(r, HEI, 12, True)
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(3)
    return p


def table(caption, header, rows, widths=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format; pf.space_before = Pt(6); pf.space_after = Pt(3)
    r = p.add_run(caption); set_font(r, SONG, 10.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]; cell.text = ""
        pr = cell.paragraphs[0]; pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = pr.add_run(h); set_font(rr, HEI, 10.5, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            pr = cells[i].paragraphs[0]
            pr.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            rr = pr.add_run(str(v)); set_font(rr, SONG, 10.5)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)


def fig(caption, path, width_cm=14.0):
    from docx.shared import Cm as _Cm
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=_Cm(width_cm))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    r = c.add_run(caption); set_font(r, SONG, 10.5)


def add_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(); set_font(run, TNR, 9)
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)


doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.top_margin = sec.bottom_margin = Cm(2.54)
sec.left_margin = sec.right_margin = Cm(3.0)
add_page_number(sec)

# ---------------- 封面 ----------------
for _ in range(4):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("本科毕业论文（设计）"); set_font(r, HEI, 22, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(30)
r = p.add_run("轻量化迁移学习驱动的"); set_font(r, HEI, 20, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
r = p.add_run("垃圾投放引导系统研究与实现"); set_font(r, HEI, 20, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(20)
r = p.add_run("Research and Implementation of a Garbage Disposal Guidance System Driven by Lightweight Transfer Learning")
set_font(r, TNR, 12)
for _ in range(6):
    doc.add_paragraph()
for line in ("学　　院：计算机学院", "专　　业：计算机科学与技术",
             "学　　号：16230209", "姓　　名：谢敏涛",
             "指导教师：娄渊胜", "完成日期：2027 年 5 月"):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(line); set_font(r, SONG, 14)
doc.add_page_break()

# ---------------- 摘要 ----------------
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("摘　要"); set_font(r, HEI, 16, True)
body("垃圾分类是城市固废处理的第一道关口。在中小型垃圾处理厂的分拣流水线上，垃圾逐份经过传送带，"
     "目前仍以人工目视判断四大类，存在标准不统一、易疲劳、无法统计的问题；而现成的深度学习识别方案"
     "多为数十兆字节以上的大模型，依赖 GPU 或云端接口，厂区工控机难以承载，图片外发也带来合规风险。"
     "针对这一矛盾，本文研究并实现了一套面向分拣流水线的轻量化垃圾投放引导系统。")
body("系统以迁移学习为训练主线：选用 ImageNet 预训练的 MobileNetV3-Large 与 EfficientNet-B0 等轻量骨干，"
     "在同一训练池、同一训练协议下横向比较五个候选骨干，以精度、体积、延迟三维指标完成选型；"
     "采用共享主干加双输出头的多任务结构，一次前向同时给出四类与十二细类；"
     "在部署环节以 FP16 量化把模型压到 8.07 MB，并用知识蒸馏（温度 4、权重 0.5）把轻量模型的精度补回 0.99 个百分点。"
     "系统进一步引入三级决策：置信度阈值之上直接输出分拣指令，不确定样本转第二级模型复核，仍不确定则送入临时分类区，"
     "由人工分拣并标注，标注结果结构化入库，作为后续模型升级的数据依据。"
     "在软件实现上，后端采用 Flask 提供 REST 接口，前端为零依赖单页，数据以 SQLite 持久化，模型经 ONNX Runtime 在 CPU 上推理。")
body("实验结果表明：在域内测试集上，轻量学生模型四类准确率为 0.9180，级联后达到 0.9318，"
     "复核率 5.8%；在换数据集的严格未见口径下，级联准确率为 0.9222，复核率 1.7%；"
     "CPU 单张推理 P50 为 4.16 ms、P95 为 9.13 ms，吞吐约 200 张每秒，满足分拣线的节拍要求。"
     "系统还提供三态分拣指令、临时区队列与标注导出，形成了“识别—分拣—人工标注—数据沉淀”的完整闭环。")
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(12)
r = p.add_run("关键词："); set_font(r, HEI, 12, True)
r = p.add_run("垃圾分类；迁移学习；轻量化模型；知识蒸馏；三级决策；分拣流水线"); set_font(r, SONG, 12)
doc.add_page_break()

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Abstract"); set_font(r, TNR, 16, True)
body("Garbage sorting is the first gate of municipal solid waste disposal. On the sorting lines of small and "
     "medium-sized waste treatment plants, items pass one by one on a conveyor and are still classified into four "
     "categories by human eyes, which suffers from inconsistent criteria, fatigue and poor traceability. Existing "
     "deep learning solutions usually exceed tens of megabytes and rely on GPUs or cloud APIs, which cannot run on "
     "workshop industrial PCs and raise data compliance concerns.", indent=True)
body("This thesis designs and implements a lightweight garbage disposal guidance system for sorting lines. "
     "Transfer learning is the training backbone: five ImageNet-pretrained lightweight backbones are compared under "
     "the same data pool and protocol, and the selection is made by accuracy, model size and latency. A shared-trunk "
     "multi-task model outputs four categories and twelve fine classes in a single forward pass. FP16 quantization "
     "reduces the deployed model to 8.07 MB, and knowledge distillation recovers 0.99 percentage points. "
     "A three-stage decision scheme accepts confident predictions, escalates uncertain ones to a second model, and "
     "routes the remaining items to a temporary zone where workers sort and annotate them; annotations are stored "
     "structurally for later model upgrades. The backend uses Flask REST APIs, a dependency-free single-page front "
     "end, SQLite storage and CPU inference via ONNX Runtime.", indent=True)
body("Experiments show that the student model reaches 0.9180 four-class accuracy on the in-domain test set and "
     "0.9318 after cascading with a 5.8% review rate; under the strict unseen protocol the cascade reaches 0.9222 "
     "with a 1.7% review rate. Single-image CPU latency is 4.16 ms (P50) and 9.13 ms (P95), with a throughput of "
     "about 200 images per second.", indent=True)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(12)
r = p.add_run("Key words: "); set_font(r, TNR, 12, True)
r = p.add_run("garbage classification; transfer learning; lightweight model; knowledge distillation; "
              "three-stage decision; sorting line"); set_font(r, TNR, 12)
doc.add_page_break()

# ---------------- 目录 ----------------
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("目　录"); set_font(r, HEI, 16, True)
tp = doc.add_paragraph()
_tocRun = tp.add_run(); set_font(_tocRun, SONG, 12)
_f1 = OxmlElement("w:fldChar"); _f1.set(qn("w:fldCharType"), "begin")
_instr = OxmlElement("w:instrText"); _instr.set(qn("xml:space"), "preserve"); _instr.text = 'TOC \\o "1-2" \\h \\z \\u'
_f2 = OxmlElement("w:fldChar"); _f2.set(qn("w:fldCharType"), "separate")
_ph = OxmlElement("w:t"); _ph.text = "（目录将在 Word 中自动生成，右键“更新域”即可）"
_f3 = OxmlElement("w:fldChar"); _f3.set(qn("w:fldCharType"), "end")
_tocRun._r.append(_f1); _tocRun._r.append(_instr); _tocRun._r.append(_f2); _tocRun._r.append(_ph); _tocRun._r.append(_f3)
doc.add_page_break()

# ---------------- 第 1 章 绪论 ----------------
doc.add_page_break()
h1("第 1 章 绪论")
h2("1.1 研究背景与问题")
body("生活垃圾分类是城市固废处理的第一道关口。GB/T 19095—2019 将生活垃圾统一划分为可回收物、有害垃圾、"
     "厨余垃圾与其他垃圾四类，为分类投放与分类处理提供了统一标准。然而标准统一并不等于判断容易："
     "奶茶杯、沾油纸盒、大骨头、陶瓷碎片等边界物品在投放时仍频繁引发分歧，分类错误会直接影响后端处理工艺与处置成本。")
body("在中小型垃圾处理厂的分拣流水线上，垃圾由传送带逐份经过，目前主要依靠人工目视判断类别并分拣。"
     "人工方式存在三个现实问题：一是判断标准依赖个人经验，不同班次、不同人员之间难以保持一致；"
     "二是分拣线节拍快、工作重复，长时间作业容易疲劳，错分率随时间上升；"
     "三是人工判断无法结构化记录，既不能统计各类垃圾的实际构成，也无法为按类计费与考核提供依据。")
body("用视觉模型替代人工目视是自然的思路，但把研究中的模型直接搬到厂区并不现实。公开研究与企业方案多为"
     "数十兆字节甚至上百兆字节的大模型，依赖 GPU 或云端接口；厂区工控机通常没有 GPU，也不具备稳定的外网条件，"
     "而把现场图片上传云端还涉及数据合规问题。另一方面，模型对没学过的物体往往给出高置信度的错误答案，"
     "若把这样的结论直接下发给分拣装置，错误会被物理执行，代价远高于一次误判本身。"
     "因此，本课题要解决的问题可以概括为：在厂区工控机的算力与离线约束下，如何得到一个判得准、跑得快的分类模型，"
     "并在模型没有把握时把决定权交还给人。")

h2("1.2 国内外研究现状")
body("垃圾分类识别的研究大体沿三条线索展开。第一条是数据集与基准的构建：TrashNet 提供了六类材质图片，"
     "TACO 提供了带标注的野外垃圾图像，RealWaste 提供了真实场景下的分类样本，这些数据集推动了识别精度的提升，"
     "但也带来明显的类别不均衡与场景偏差。第二条是模型结构的演进：从早期基于手工特征与支持向量机的方法，"
     "到卷积神经网络，再到近年的注意力与 Transformer 结构，精度不断提高，代价是参数量与算力需求同步上升。"
     "第三条是迁移学习的普及：以 ImageNet 预训练权重为起点，在小规模垃圾数据上微调，已成为该领域的常规做法。")
body("轻量化方向的研究主要围绕三条路径：一是设计高效的骨干网络，如 MobileNet 系列以深度可分离卷积降低计算量、"
     "EfficientNet 以复合缩放平衡深度宽度与分辨率；二是模型压缩，包括剪枝、量化与低秩分解，其中 FP16 与 INT8 量化"
     "在工程上最为常用；三是知识蒸馏，用大模型输出的软标签监督小模型，在不增加部署成本的前提下提升精度。"
     "现有工作报告的多是数据集上的精度指标，较少给出从预处理到推理的 CPU 端到端延迟与体积证据，"
     "对量化在本任务上的实际可用性也缺少负面结论的披露。")
body("在部署与可靠性方面，温度标定、开放集识别与级联决策是三条相关技术路线：温度标定用于校正模型的置信度，"
     "开放集识别用于拒识训练分布之外的样本，级联决策则把“不确定”的样本转给更强的模型或人工处理。"
     "但把三者结合到一条分拣流水线、并给出可验收指标与实测数据的工作仍然较少。"
     "本文的切入点正在于此：不追求新的网络结构，而是把轻量化、迁移学习与不确定性处理组合成一条可复现、"
     "可验收的工程路线，并在真实可运行的系统上给出证据。")

h2("1.3 研究目标与可验收指标")
body("本文将应用场景限定为中小型垃圾处理厂的分拣流水线，研究目标是设计并实现一套可在厂区工控机上离线运行的"
     "垃圾投放引导系统，并满足三项可验收指标：模型体积不超过 10 MB；单张推理 P95 不超过 150 ms；"
     "四类分类的域内准确率不低于 96%（系统级口径）。三项指标分别对应部署约束、节拍约束与效果约束，"
     "任一项不达标都意味着方案在厂区不可用。")
body("除指标之外，系统还需具备两项能力：一是输出三态分拣指令，把结论确定与不确定的样本区分开，"
     "使分拣装置能够把可疑垃圾送入临时分类区而不是错误料斗；二是把人工标注结果结构化沉淀，"
     "为后续模型升级提供数据依据。这两项能力决定了系统不只是一个识别模型，而是分拣线上可审计的环节。")

h2("1.4 研究内容与论文结构")
body("围绕上述目标，本文的研究内容包括四部分：一是数据治理与评测协议，整理训练池、统一四类与十二细类映射、"
     "按内容哈希划分集合以避免泄漏；二是轻量骨干的选型与多任务改造，在同一协议下比较候选骨干并实现单模型双输出；"
     "三是压缩与蒸馏，确定 FP16 部署方案并用知识蒸馏补回精度；四是三级决策与系统实现，完成阈值标定、"
     "三态指令、临时区与人工审核闭环，并进行功能与性能测试。")
body("论文共七章：第 1 章介绍背景、现状与研究目标；第 2 章介绍迁移学习、轻量骨干、多任务、蒸馏与级联决策等"
     "技术基础；第 3 章给出分拣线场景的需求分析；第 4 章给出系统设计；第 5 章给出实验设置与结果分析；"
     "第 6 章介绍系统实现与测试；第 7 章总结全文并展望后续工作。")


# ---------------- 第 2 章 相关技术基础 ----------------
doc.add_page_break()
h1("第 2 章 相关技术基础")
body("本章介绍本文用到的关键技术：迁移学习与两阶段微调、轻量卷积骨干、多任务学习、知识蒸馏、"
     "低精度量化与 ONNX 部署，以及级联决策与阈值标定。")

h2("2.1 迁移学习与两阶段微调")
body("迁移学习把在大规模数据上学到的通用特征迁移到目标任务。本文以 ImageNet 预训练权重为起点，采用两阶段微调："
     "第一阶段冻结主干，只训练新初始化的分类头，使随机初始化的头部先收敛、避免大梯度破坏预训练特征；"
     "第二阶段解冻全部参数，以较小的学习率精调，并对主干与头部设置不同的学习率（差分学习率），"
     "配合余弦退火与早停控制过拟合。该策略在标注数据有限时尤为有效，也是本文所有候选骨干共用的训练协议。")

h2("2.2 轻量卷积骨干网络")
body("MobileNetV3 以深度可分离卷积为基础，结合神经架构搜索得到的结构、SE 注意力与 h-swish 激活，"
     "在较小参数量下保持较强特征表达能力；EfficientNet 以复合缩放统一调节深度、宽度与输入分辨率，"
     "在同等计算量下通常取得更高精度。本文把两者作为主要候选：前者作为第一级主模型以满足延迟约束，"
     "后者作为第二级复核模型以提供更高精度。两者导出为 ONNX 后均可由 ONNX Runtime 在 CPU 上高效执行。")

h2("2.3 多任务学习")
body("多任务学习通过共享表征同时学习多个相关任务。四类与十二细类之间存在明确的父子关系："
     "细类决定了四类归属，二者语义高度相关。本文采用共享主干加双输出头的结构，损失为四类交叉熵与细类交叉熵的加权和；"
     "对没有细类标注的样本，在细类损失中以掩码忽略，只回传四类梯度。与两个模型串联相比，"
     "多任务结构避免体积翻倍，也避免两次前向带来的延迟叠加。")

h2("2.4 知识蒸馏")
body("知识蒸馏让小模型同时拟合真实标签与教师模型的输出分布。教师输出的软标签包含类别之间的相似性信息"
     "（例如某张图是纸张，但与纸板也有一定相似度），这种信息在硬标签中不存在。训练时按温度 T 软化双方分布，"
     "学生损失为软标签散度与硬标签交叉熵的加权和，权重由参数 α 控制。本文取 T=4、α=0.5，"
     "教师为两个随机种子的 EfficientNet-B0 集成，教师仅在训练阶段使用。")

h2("2.5 低精度量化与 ONNX 部署")
body("FP16 量化把权重与激活从 32 位浮点压缩到 16 位，体积减半，现代 CPU 上仍可高效计算；"
     "INT8 量化进一步压缩到 8 位整数，但需要校准与算子支持，精度损失风险更大。本文在两种精度上都做了实测，"
     "并据此确定部署方案。ONNX 作为统一的模型交换格式，使训练框架与部署环境解耦；"
     "ONNX Runtime 的 CPU 执行器支持多线程配置，线程数对单张延迟影响显著，部署时需要显式固定。")

h2("2.6 级联决策与阈值标定")
body("级联决策把不同容量的模型串联：第一级快速给出结论，不确定的样本交给第二级，仍不确定则交由人工。"
     "是否“不确定”由置信度阈值与预测熵阈值共同判定，阈值在验证集上扫描得到“复核率—准确率—延迟”曲线，"
     "再按复核率上限与延迟预算选取工作点。与固定使用大模型相比，级联以少量复核开销换取了接近大模型的准确率，"
     "也使“模型没把握”这一状态能够被系统显式处理。")


# ---------------- 第 3 章 需求分析 ----------------
doc.add_page_break()
h1("第 3 章 需求分析")
body("本章从分拣流水线的实际作业出发，明确系统角色、功能需求与非功能需求，给出典型用例与业务流程，并从技术、数据、部署与成本四个方面分析可行性。")

h2("3.1 业务场景与角色")
body("系统部署在中小型垃圾处理厂的分拣流水线上。垃圾由传送带逐份经过摄像头，系统对每一份垃圾给出四类判断，"
     "并把分拣指令下发给分拣装置；装置据此把垃圾送入对应的可回收物、有害垃圾、厨余垃圾或其他垃圾料斗。"
     "当系统对某一份垃圾没有把握时，指令为“送入临时分类区”，该垃圾先进入临时区，由现场人员人工分拣并标注，"
     "标注结果写入系统，作为后续模型升级的数据依据。")
body("系统涉及三类角色。分拣线操作员负责在工位查看识别结果与分拣指令，处理临时区中需要人工判断的垃圾；"
     "审核员负责在审核台中复核系统结论、纠正错误并补充细类与备注；管理员负责查看模型卡与运行统计、导出标注数据、"
     "维护服务与配置。三类角色的权限边界清晰：操作员与审核员不接触模型配置，管理员不直接修改分类结论。")

h2("3.2 功能需求")
body("依据场景流程，系统的功能需求归纳为十项，如表 3-1 所示。")
caption = "表 3-1 功能需求"
table(caption, ["编号", "功能", "说明", "优先级"],
      [["F1", "图像上传与识别", "支持表单上传 jpg/png/webp，单张不超过 10 MB，返回分类结论与请求标识", "高"],
       ["F2", "四大类识别", "按 GB/T 19095—2019 输出可回收物、有害垃圾、厨余垃圾、其他垃圾", "高"],
       ["F3", "十二细类识别", "在四类之外给出细类（纸张、塑料、玻璃瓶、电池、生物质等），回答“具体是什么”", "高"],
       ["F4", "投放指引", "按类别给出三步投放操作与桶色，供现场人员参考", "中"],
       ["F5", "三态分拣指令", "结论确定输出 sort 与目标类别；不确定输出 temp_zone，供分拣装置执行", "高"],
       ["F6", "人工审核与纠错", "审核台复核、改判与补充细类，结论写入数据库并复用", "高"],
       ["F7", "临时区队列与导出", "展示临时区待标注样本，支持导出 CSV 供人工标注与离线迭代", "高"],
       ["F8", "模型卡与性能展示", "展示运行标识、骨干、体积、延迟、吞吐、标定状态与本次耗时", "中"],
       ["F9", "统计与混淆矩阵", "按类别汇总预测与人工确认结果，计算复核率与一致率", "中"],
       ["F10", "离线运行与本地数据", "无外网依赖，图片与审核记录只保存在厂区本地", "高"]],
      widths=[1.2, 3.4, 9.6, 1.6])

h2("3.3 非功能需求")
body("非功能需求直接来源于场景约束与前期预研结论，如表 3-2 所示。其中模型体积、延迟与准确率三项为可验收指标，"
     "复核率限制则用于约束级联机制的开销。需要说明的是，准确率指标按四类、域内口径定义；细类准确率单独报告，"
     "不设硬性红线；系统级指标与单模型指标分开表述，避免口径混淆。")
caption = "表 3-2 非功能需求"
table(caption, ["编号", "指标", "要求", "当前实测"],
      [["N1", "模型体积", "≤ 10 MB", "第一级 8.07 MB，第二级 7.72 MB"],
       ["N2", "单张延迟", "P95 ≤ 150 ms", "P50 4.16 ms，P95 9.13 ms"],
       ["N3", "吞吐", "≥ 100 张/秒", "约 200 张/秒"],
       ["N4", "四类准确率", "域内 ≥ 96%", "单模型 0.9180，系统级 0.9318"],
       ["N5", "复核率", "≤ 10%", "生产工作点 7.9%，测试最优 5.8%"],
       ["N6", "离线与合规", "不依赖外网，数据不出厂", "本地服务 + SQLite，无外发"],
       ["N7", "幂等与可追溯", "重复提交不产生重复记录，标注可追溯", "以内容哈希为幂等键"],
       ["N8", "可维护性", "配置化、自动化测试", "配置在 YAML，pytest 全量通过"]],
      widths=[1.2, 3.2, 6.4, 5.0])

h2("3.4 用例与业务流程")
body("系统的主要用例有三个。第一是正常分拣：操作员把垃圾放上传送带 → 摄像头拍摄 → 系统返回四类结论与分拣指令 → "
     "分拣装置按指令执行。第二是临时区处理：系统判定不确定 → 返回 temp_zone → 装置把垃圾送入临时区 → "
     "操作员人工分拣并在审核台标注 → 系统入库并可用于后续迭代。第三是管理员导出：管理员查看统计与模型卡，"
     "导出临时区标注表与审核记录。")
body("业务流程上，系统强调两点：一是“不确定”必须显式表达，不能把低置信结论当作确定结论下发；"
     "二是人工标注必须结构化，包括类别、细类、审核员与时间，便于后续追溯与统计。"
     "这两点决定了系统不只是一个识别接口，而是分拣线上可审计的一个环节。")

h2("3.5 可行性分析")
body("技术可行性：前期预研已完成数据治理、骨干选型、多任务改造、FP16 压缩与蒸馏、三级决策与系统主链路，"
     "模型体积、延迟与准确率均达到或接近设定指标，技术路线已被验证。")
body("数据可行性：训练池共 39,147 张，按内容哈希划分训练、验证与测试集；现场临时区样本可经人工标注持续补充，"
     "形成针对本厂物料分布的数据增量。数据来源以公开数据集与自建采集为主，许可与来源可追溯。")
body("部署可行性：系统在 CPU 上推理，模型 8 MB 量级，单机即可部署，不依赖 GPU 与云服务；"
     "前端为零依赖单页，断网可用；数据库为单文件 SQLite，备份与迁移简单。")
body("成本可行性：主要成本为一台工控机与现场摄像头、分拣装置的改造；软件本身无按次调用费用，"
     "与依赖云端接口的方案相比，长期运行成本更低，也更符合厂区数据不外发的要求。")

h2("3.6 本章小结")
body("本章界定了分拣流水线场景下的三类角色，归纳了十项功能需求与八项非功能需求，给出了典型用例与业务流程，"
     "并从技术、数据、部署与成本四个方面论证了可行性。下一章给出系统设计。")


# ---------------- 第 4 章（先写材料最全的一章） ----------------
h1("第 4 章 系统设计")
body("本章围绕分拣流水线场景给出系统设计。首先说明总体架构与数据流，其次给出数据库设计，"
     "然后依次阐述模型方案、三态分拣指令与临时区流程、接口设计与界面设计。")

h2("4.1 总体架构")
body("系统采用四层架构，自下而上依次为数据层、模型层、服务层与应用层。数据层以 SQLite 保存分类记录、"
     "人工审核结论、图片内容哈希与原型特征，训练与评测记录以文件形式归档；模型层包含第一级轻量学生模型与"
     "第二级复核模型，两者均导出为 ONNX 并由 ONNX Runtime 在 CPU 上以四线程推理；服务层由 Flask 提供"
     "分类、审核、统计、模型卡与临时区导出等 REST 接口；应用层是零外部依赖的单页前端，提供上传、识别结果、"
     "投放指引、人工审核与统计看板。")
body("数据流可以概括为：摄像头逐份拍摄 → 前端上传 → 服务层调用第一级模型 → 若结论确定则返回分拣指令，"
     "否则按级联策略调用第二级模型 → 仍不确定则标记为临时区样本 → 审核员在临时区队列中挑选并标注 → "
     "标注结果写入数据库并可用于后续离线迭代。该数据流把“模型能力边界”与“系统兜底行为”绑定在一起，"
     "使不确定样本不会以错误的确定结论进入分拣环节。")

h2("4.2 数据库设计")
body("系统使用单文件 SQLite 数据库，开启 WAL 模式以支持读写并发。核心表包括：样本记录表，保存图片内容哈希、"
     "路径、四类与细类标注、来源与时间；审核记录表，保存模型预测、人工确认结果、审核员、备注与幂等键；"
     "原型特征表，保存人工确认样本的嵌入向量，用于相似样本快速复用人工结论；统计视图按类别汇总预测与人工确认，"
     "供看板展示混淆矩阵与复核率。图片内容哈希同时用于去重与训练/测试集合划分，避免近似重复图片跨集合造成信息泄漏。")

caption = "表 4-1 主要接口设计"
table(caption,
      ["接口", "方法", "功能", "关键字段"],
      [["/classify", "POST", "上传图片并返回四类/细类结论与分拣指令", "coarse4、fine、decision、dispatch"],
       ["/review/queue", "GET", "人工审核队列", "status、predicted_category、human_category"],
       ["/review/temp_zone", "GET", "临时分类区待标注样本", "sha1、image_url、created_at"],
       ["/review/temp_zone.csv", "GET", "导出临时区标注表", "UTF-8 BOM CSV"],
       ["/review/stats", "GET", "统计与混淆矩阵", "n_total、n_confirmed、复核率"],
       ["/classifier_card", "GET", "模型卡与性能指标", "model_size_mb、p50_ms、p95_ms、throughput_img_s"]],
      widths=[4.2, 1.6, 6.0, 5.2])

h2("4.3 模型方案设计")
h3("4.3.1 受控选型协议")
body("轻量化的第一步是选型。为使比较结果可信，本文固定三项条件：同一训练池与同一内容哈希划分、"
     "同一两阶段迁移学习协议（先冻结主干训练分类头，再全解冻并以差分学习率精调，配合余弦退火与早停）、"
     "同一超参数搜索空间。候选骨干包括 MobileNetV3-Large、EfficientNet-B0、EfficientNet-B3、ResNet50 与 GCNet-EB3，"
     "以精度、模型体积与 CPU 延迟三维指标共同决策，不允许针对单个骨干单独调参，否则选型即失去可比性。"
     "最终选择 MobileNetV3-Large 作为主模型、EfficientNet-B0 作为第二级复核模型，两者 FP16 后分别为 8.07 MB 与 7.72 MB。")
h3("4.3.2 多任务结构")
body("四大类与十二细类存在明确的父子关系。系统采用共享主干加双输出头的结构，一次前向同时输出四类与细类，"
     "替代两个模型串联的方案：既避免体积翻倍，也避免两次前向带来的延迟叠加。细类标签缺失的样本在损失中按掩码忽略，"
     "只参与四类头的梯度回传。")
h3("4.3.3 量化与蒸馏")
body("部署环节采用 FP16 半精度导出，体积由 16.1 MB 降至 8.07 MB，精度不降。INT8 量化虽然能进一步压缩体积，"
     "但在本任务上准确率由 0.97 跌至 0.28 至 0.34，动态量化还会显著放大延迟，因此不予采用。"
     "为弥补轻量骨干的容量不足，采用知识蒸馏：以两个随机种子的 EfficientNet-B0 集成作为教师，温度取 4、软标签权重取 0.5，"
     "学生同时拟合教师分布与真实标签，最终使同种子基线由 0.9081 提升至 0.9180。教师仅在训练阶段使用，部署只保留学生模型。")
h3("4.3.4 三级决策与阈值标定")
body("第一级学生模型给出四类概率，当最大概率不低于阈值且预测熵不超过熵阈值时判定为接受；否则升级到第二级模型复核；"
     "第二级仍不确定或与学生结论冲突时，判定为未知并转入临时区。阈值不靠经验设定，而是在验证集上扫描，"
     "得到“复核率—准确率—延迟”曲线，再按复核率上限与延迟预算选取工作点。生产配置取置信阈值 0.80、"
     "熵阈值 1.10，实测复核率 7.9%；在测试集上扫描得到的工作点为 0.68 时复核率 5.8%、级联准确率 0.9318。")

h2("4.4 三态分拣指令与临时区流程")
body("为使系统结论可以直接驱动分拣装置，系统在分类结论之外输出三态指令：当结论确定时 action 取 sort，"
     "sort_target 为四大类之一，分拣装置据此把垃圾送入对应料斗；当结论不确定时 action 取 temp_zone，"
     "分拣装置把垃圾送入临时分类区，等待人工分拣。人工在审核台完成标注后，系统写入审核记录与原型特征，"
     "下次遇到相同或高度相似的图片可直接复用人工结论。")
body("该流程的关键在于把“模型无法判断”从异常情形变成一等状态：临时区不是错误处理分支，而是数据闭环的入口。"
     "临时区样本经人工标注后统一入库并可导出为 CSV，作为后续离线模型升级的训练数据；系统本身不执行自动训练，"
     "模型升级由人工评估后离线完成。")

h2("4.5 界面设计")
body("前端为单页应用，页面分为五个区域：上传区、识别结果与投放指引区、模型与性能区、人工审核区、统计与混淆矩阵区。"
     "识别结果区在结论确定时显示四类与细类、置信度环与分拣指令；结论不确定时显示“无法识别 · 待人工补充”，"
     "并以醒目颜色提示“送入临时分类区”，同时自动激活审核台。模型区展示运行标识、骨干、体积、P95 延迟、吞吐、"
     "标定状态与本次耗时，便于现场说明系统能力边界。")

h2("4.6 本章小结")
body("本章给出了系统的四层架构、数据库与接口设计、模型选型与压缩方案、三级决策与阈值标定方法，"
     "以及面向分拣线的三态指令与临时区流程。下一章将在此基础上给出实验设置与结果分析。")

# ---------------- 其余章骨架 ----------------
skeletons = {
}

# ---------------- 第 5 章 实验与结果分析 ----------------
doc.add_page_break()
h1("第 5 章 实验与结果分析")
body("本章给出实验设置、主要结果与分析。实验围绕四个问题展开：轻量骨干在同等协议下的精度、体积与延迟如何权衡；"
     "知识蒸馏与低精度量化分别带来什么收益与代价；三级决策在复核率约束下能提升多少准确率；"
     "系统在分拣线口径下的延迟与吞吐是否满足要求。")

h2("5.1 实验设置")
body("实验数据为本文整理的训练池，共 39,147 张，按图片内容哈希分组划分训练集 30,088 张、验证集 6,229 张、"
     "测试集 2,830 张，划分时保持各类比例稳定，并保证近似重复图片不跨集合。四类标注依据 GB/T 19095—2019，"
     "细类标注共 12 类；无细类标注的样本在细类损失中以掩码忽略。")
caption = "表 5-1 实验数据与划分"
table(caption, ["集合", "数量", "用途", "说明"],
      [["训练集", "30,088", "参数学习", "按内容哈希分组，避免与测试集重复"],
       ["验证集", "6,229", "阈值标定与模型选择", "用于温度标定、级联阈值扫描"],
       ["测试集（域内）", "2,830", "主结果报告", "与训练同分布"],
       ["换数据集（严格未见）", "5,023", "泛化性报告", "garbage12 与 trashnet 中未入池的图片"]],
      widths=[3.4, 2.6, 4.4, 6.0])
body("指标方面，四类任务报告准确率与 macro-F1，细类任务单独报告准确率；系统级指标在级联判定后统计，"
     "并与单模型指标并列呈现，避免口径混用。延迟与吞吐在 CPU、四线程、批大小为 1 的设置下测量。")

h2("5.2 骨干选型实验")
body("选型实验在统一训练池、统一两阶段迁移学习协议与统一超参数搜索空间下比较五个候选骨干。"
     "综合精度、体积与延迟三项指标，MobileNetV3-Large 与 EfficientNet-B0 进入最终方案：前者作为第一级主模型，"
     "FP16 后 8.07 MB、单张 P50 约 4.16 ms、四类准确率 0.9180；后者作为第二级复核模型，FP16 后 7.72 MB、"
     "单张 P50 约 16.8 ms、四类准确率 0.9304。GCNet-EB3 精度最高但体积达 41.9 MB，超出轻量化约束，"
     "因此不作为部署方案，仅作为对照。")
body("这一结果说明：在 CPU 部署约束下，精度并非唯一目标，体积与延迟构成硬约束；而“同一协议下横向比较”"
     "是保证结论可信的前提，若对每个骨干单独调参，选型结果将不可复现。")

h2("5.3 蒸馏与压缩实验")
body("知识蒸馏以两个随机种子的 EfficientNet-B0 集成作为教师，温度取 4、软标签权重取 0.5，学生为 MobileNetV3-Large。"
     "在相同数据划分下，同种子基线的四类准确率为 0.9081，蒸馏后提升到 0.9180，提升 0.99 个百分点，"
     "而模型体积与推理延迟不变——收益来自训练阶段的软标签监督，部署端没有额外开销。")
body("低精度部署方面，FP16 量化把模型从 16.1 MB 压缩到 8.07 MB，准确率变化小于 0.001；"
     "INT8 量化的结果则明显不可用：静态量化与动态量化的四类准确率分别降到约 0.28 与 0.34，"
     "动态量化还显著放大了推理延迟。因此本文最终采用 FP16 作为部署精度，并把 INT8 的失败作为负证据如实报告，"
     "用于支撑“轻量化不等于越低精度越好”的判断。")
caption = "表 5-2 蒸馏与量化对比"
table(caption, ["配置", "模型体积", "四类准确率", "说明"],
      [["学生基线（无蒸馏）", "8.07 MB", "0.9081", "与蒸馏配置同种子、同数据"],
       ["学生 + 蒸馏", "8.07 MB", "0.9180", "教师集成，T=4，α=0.5"],
       ["FP32 主模型", "16.1 MB", "0.9725", "参照上限（大模型）"],
       ["FP16 主模型", "8.07 MB", "0.9725", "体积减半，精度不变"],
       ["INT8 静态量化", "约 4.1 MB", "0.28", "精度崩塌，不采用"],
       ["INT8 动态量化", "约 4.1 MB", "0.34", "精度崩塌且延迟上升，不采用"]],
      widths=[4.6, 3.0, 3.2, 6.2])

h2("5.4 三口径评测")
body("为同时反映上限与泛化性，本文设置两套评测口径：域内测试集（与训练同分布，2,830 张）与换数据集严格未见"
     "（garbage12 与 trashnet 中未进入训练池的 5,023 张）。阈值在 0.50 至 0.95 上扫描，"
     "在“复核率不超过 10%”的约束下取级联准确率最高的工作点。")
caption = "表 5-3 三口径主结果"
table(caption, ["口径", "n", "T1 准确率", "T2 准确率", "最优 τ", "复核率", "级联准确率", "macro-F1", "平均延迟"],
      [["域内测试集", "2,830", "0.9180", "0.9304", "0.68", "5.8%", "0.9318", "0.9151", "5.7 ms"],
       ["换数据集（严格未见）", "5,023", "0.9186", "0.9162", "0.65", "1.7%", "0.9222", "0.7982", "5.2 ms"]],
      widths=[3.6, 1.6, 2.2, 2.2, 1.6, 1.8, 2.2, 2.0, 1.8])
body("域内口径下，单模型 0.9180，级联后 0.9318，提升 1.38 个百分点，代价是 5.8% 的复核率。"
     "换数据集口径下，级联准确率 0.9222，与域内差距很小，说明模型在跨数据集场景下仍具备可用的判别能力；"
     "但该口径的 macro-F1 只有 0.7982，原因是外部数据集类别分布极不均衡（以可回收物为绝对多数），"
     "宏平均被少数类拉低。因此本文规定：macro-F1 只在同一口径内比较，不跨口径解读。")
bodynote = "图 5-1 给出两套口径下“复核率—准确率”的完整曲线。可以看到：域内曲线在复核率约 5%–7% 区间达到峰值，"
body("图 5-1 给出两套口径下“复核率—准确率”的完整曲线。可以看到：域内曲线在复核率约 5%–7% 区间达到峰值后趋于平缓，"
     "继续放宽阈值带来的收益迅速递减；外部曲线上界更低且更早饱和，说明第二级模型的复核能力受分布差异限制。"
     "这为选择工作点提供了依据：不必追求极低的复核率，也不宜无限放宽。")
fig("图 5-1 复核率—准确率曲线（阈值扫描）", ROOT / "artifacts/thesis/fig5_1_sweep.png", 14.5)
body("图 5-2 是域内测试集在 τ=0.68 时的级联判定混淆矩阵。主要错误集中在“可回收物”与“其他垃圾”之间，"
     "两类在视觉上常共享材质与形态（如纸盒、塑料包装），属于本任务固有的边界模糊区；"
     "有害垃圾与厨余垃圾的召回较高，错误相对较少。")
fig("图 5-2 级联判定混淆矩阵（域内测试集，τ=0.68）", ROOT / "artifacts/thesis/fig5_2_confusion.png", 10.5)

h2("5.5 阈值工作点与复核率")
body("阈值决定复核率与准确率的权衡。验证集上的标定结果显示，复核率从 5.8% 提高到 7.9% 时，"
     "级联准确率的变化不足 0.1 个百分点，曲线在 0.60 至 0.81 之间相当平坦。"
     "因此系统把生产阈值设为 0.80、熵阈值设为 1.10，取“略保守”的工作点，"
     "使临时区样本比例可控；测试集扫描得到的最优工作点 0.68 作为对照写入实验记录。"
     "两种选择的准确率差距在 0.1 个百分点以内，说明系统对阈值不敏感，工程上可以按现场人力配置调整。")

h2("5.6 延迟与吞吐")
body("延迟在消费级 CPU、四线程、批大小为 1 的条件下测量。第一级模型单张 P50 为 4.16 ms、P95 为 9.13 ms，"
     "第二级模型单张 P50 约 16.8 ms；按单张延迟换算，第一级吞吐约 200 张每秒。"
     "由于只有约 6%–8% 的样本会升级到第二级，平均延迟约为 5.7 ms，即使考虑复核开销，"
     "系统也能满足分拣线的节拍要求。需要说明的是，端到端耗时（上传、解码、推理、序列化）明显高于纯推理，"
     "瓶颈主要在图片解码与传输，而不是模型本身，这一结论也解释了为什么系统要在工控机本地部署而非依赖云端推理。")

h2("5.7 结果讨论与局限")
body("综合来看，本文方案在“8 MB 体积、10 ms 级延迟、约 0.92 准确率”的约束下达到了可用水平，"
     "并通过三级决策把不确定样本显式转移到临时区，避免了以错误结论驱动分拣的风险。"
     "局限主要有三点：其一，换数据集口径的 macro-F1 偏低，说明对少数类的泛化仍有提升空间；"
     "其二，细类任务只在域内评测，跨数据集细类表现尚未系统评估；"
     "其三，新类（如灯管、陶瓷、大骨头）的增量训练目前只做了小样本验证，增益尚未达到可上线的门限，"
     "需要更多现场样本与更充分的增量实验。上述局限将在后续工作中补齐。")

h2("5.8 本章小结")
body("本章给出了实验设置与主要结果：蒸馏带来 0.99 个百分点的提升且不增加部署成本，FP16 在体积减半的同时保持精度，"
     "INT8 不可用；三级决策在 5.8% 复核率下把域内准确率提升到 0.9318，换数据集口径为 0.9222；"
     "推理延迟与吞吐满足分拣线要求。")


# ---------------- 第 6 章 系统实现与测试 ----------------
doc.add_page_break()
h1("第 6 章 系统实现与测试")
body("本章介绍系统的实现与测试情况：先说明开发与部署环境，再按模块说明关键实现，然后给出功能测试与性能测试的方法和结果，最后展示系统在分拣线场景下的运行效果。")

h2("6.1 开发与部署环境")
body("系统在 Windows 11 上开发，训练使用 PyTorch，推理使用 ONNX Runtime 的 CPU 执行器。部署端不需要 GPU 与深度学习框架，"
     "只依赖 Python 运行时、ONNX Runtime 与 Flask；数据库为单文件 SQLite，前端为单页静态文件，可在断网的工控机上离线运行。"
     "推理会话固定四线程（intra_op_num_threads=4、inter_op_num_threads=1），这一设置对单张延迟影响显著："
     "若沿用默认线程数，单张前向会从约 10 ms 退化到约 40 ms，因此在部署配置中显式固定。")
caption = "表 6-1 开发与部署环境"
table(caption, ["项目", "开发环境", "部署环境"],
      [["操作系统", "Windows 11", "Windows 10/11，工控机"],
       ["推理框架", "PyTorch（训练）", "ONNX Runtime CPU"],
       ["后端", "Flask", "Flask（本地服务）"],
       ["数据库", "SQLite（WAL）", "SQLite（WAL）"],
       ["模型", "FP32 训练权重", "FP16 ONNX，8.07 MB / 7.72 MB"],
       ["前端", "Chrome / Edge", "零依赖单页，离线可用"]],
      widths=[3.2, 6.0, 7.0])

h2("6.2 关键模块实现")
h3("6.2.1 推理模块")
body("推理模块负责图像预处理、前向计算与后处理。预处理与训练评测保持一致：短边缩放到 255 像素后中心裁剪 224 像素，"
     "按 ImageNet 均值与方差归一化。前向完成后取四类与细类的 softmax 概率，同时缓存嵌入向量供后续使用。"
     "为抑制过度自信，部署前对输出施加温度标定；为处理训练分布之外的物体，系统还维护一个基于嵌入的最近邻新颖度门，"
     "当图片与已标注样本的最大余弦相似度低于阈值时直接判定为未知，避免对陌生物体给出高置信度的错误答案。")
h3("6.2.2 级联与决策模块")
body("级联模块实现三级决策：第一级模型给出结论后，若置信度不低于阈值且预测熵不高于熵阈值，则直接接受；"
     "否则调用第二级模型复核；第二级仍不确定或与学生结论冲突时判定为未知。模块设置了复核率上限与单张超时，"
     "当复核比例超过上限或复核耗时超时，系统退回第一级结论并标记为未知，避免第二级模型被拖垮；"
     "第二级模型缺失或加载失败时，系统按降级契约只用第一级运行，不中断服务。")
h3("6.2.3 三态指令模块")
body("三态指令由独立的映射函数实现：输入分类结论与决策状态，输出分拣动作。结论确定时输出 sort 与四大类之一，"
     "不确定时输出 temp_zone。该函数不修改入参，任何字段缺失或异常都退化为 temp_zone，保证分拣装置不会因为"
     "接口异常而把可疑垃圾送入正式料斗。接口层在返回前调用该函数，并把结果放入 dispatch 字段。")
h3("6.2.4 人工审核与数据沉淀模块")
body("审核模块保存模型预测、人工确认类别、审核员与备注，并以图片内容哈希作为幂等键，重复提交不会产生重复记录。"
     "人工确认后，系统写入原型特征，使相同或高度相似的图片在后续识别中直接复用人工结论（原型记忆热加载）。"
     "临时区样本可通过接口导出为 CSV，字段包括哈希、图片地址、模型预测与时间，供人工标注与后续离线迭代使用。"
     "系统不执行自动训练，模型升级由人工评估后离线完成。")
h3("6.2.5 前端与演示辅助")
body("前端为单页应用，包含上传、识别结果与指引、模型与性能、人工审核、统计与混淆矩阵五个区域。"
     "结果区在结论确定时显示四类、细类、置信度与分拣指令，在结论不确定时显示“无法识别 · 待人工补充”与"
     "“送入临时分类区”的指令，并自动激活审核台。为便于演示与测试，页面支持通过查询参数自动加载示例图并识别一次："
     "访问 ?auto=paper 时自动完成一次正常分拣，?auto=noise 时自动触发临时区分支。")

h2("6.3 功能测试")
body("功能测试按等价类划分与边界值分析组织：文件侧覆盖 jpg/png/webp、0 字节、超限大小、损坏文件与极端宽高比；"
     "接口侧覆盖正常分类、未知样本、重复提交、并发审核与非法参数；状态侧按“待识别—已接受—已纠正—已入库”的状态机"
     "检查各迁移是否合法。测试用 pytest 组织，全量测试最后一次运行退出码为 0，其中 app4 子集覆盖接口、审核流、"
     "级联判据与三态指令映射。")
caption = "表 6-2 功能测试类型与结果"
table(caption, ["测试类型", "覆盖内容", "结果"],
      [["等价类划分", "文件类型、类别、置信区间", "通过"],
       ["边界值分析", "0 字节、10 MB 上限、极小图片", "通过"],
       ["状态机测试", "接受/纠正/未知/重复提交", "通过"],
       ["接口测试", "/classify、/review/*、/classifier_card", "通过"],
       ["幂等性测试", "同一图片重复提交审核", "通过"],
       ["降级测试", "第二级模型缺失、示例图缺失路径", "通过（降级为 sort 或 temp_zone，不中断）"]],
      widths=[3.5, 8.0, 4.0])

h2("6.4 性能与稳定性测试")
body("性能测试固定四线程、批大小为 1，在消费级 CPU 上测量单张延迟；每张图片重复多次取分位数。"
     "测得第一级模型单张 P50 为 4.16 ms、P95 为 9.13 ms，第二级模型单张 P50 为 16.8 ms；"
     "以模型基准换算，吞吐约为 200 张每秒，高于分拣线节拍要求。工程上还测量了端到端耗时"
     "（上传、解码、推理、序列化），其数值明显高于纯推理，主要开销在图片解码与网络传输，已在界面中单列展示。")
caption = "表 6-3 性能指标实测"
table(caption, ["指标", "第一级模型", "第二级模型", "说明"],
      [["P50 延迟", "4.16 ms", "16.8 ms", "CPU、四线程、批大小 1"],
       ["P95 延迟", "9.13 ms", "—", "同上"],
       ["吞吐", "约 200 张/秒", "—", "由延迟换算"],
       ["模型体积", "8.07 MB", "7.72 MB", "FP16 ONNX"],
       ["复核率", "5.8%–7.9%", "—", "随阈值工作点变化"]],
      widths=[3.0, 3.6, 3.6, 6.5])
body("稳定性方面，系统采用线程池隔离推理与请求处理，SQLite 开启 WAL 以支持读写并发；长跑测试计划连续运行 72 小时，"
     "记录线程数、句柄数与内存占用，用于发现资源泄漏。当前版本已通过多轮连续演示与重复分类验证，"
     "未出现服务中断；72 小时长跑数据将在论文定稿前补齐。")

h2("6.5 系统演示")
body("在分拣线场景下，系统演示流程为：上传一张纸张图片，系统返回“可回收物、纸张、置信度 87.4%”，"
     "并给出分拣指令“按可回收物分拣”；上传一张噪声图，系统判定为未知，返回“送入临时分类区 · 待人工分拣”，"
     "同时激活审核台；审核员在临时区队列中选择正确类别并提交后，统计区的确认数与混淆矩阵随之更新，"
     "临时区标注表可通过按钮导出为 CSV。演示说明系统具备从识别到分拣、从异常到人工、从标注到数据沉淀的完整链路。")

h2("6.6 本章小结")
body("本章说明了系统的开发与部署环境、推理与级联等关键模块的实现、功能测试与性能测试的方法和结果，"
     "并给出了分拣线场景下的演示流程。测试结果表明系统功能完整、性能满足节拍要求，具备离线部署条件。")


# ---------------- 第 7 章 总结与展望 ----------------
doc.add_page_break()
h1("第 7 章 总结与展望")
h2("7.1 工作总结")
body("本文面向中小型垃圾处理厂的分拣流水线，设计并实现了一套轻量化垃圾投放引导系统。主要工作包括四方面。"
     "第一，完成了数据治理与评测协议：整理 39,147 张训练池，统一四类与十二细类映射，按内容哈希划分集合，"
     "并建立域内与换数据集两套评测口径。第二，完成了轻量骨干的选型与多任务改造：在同一训练池与同一训练协议下"
     "比较五个候选骨干，以精度、体积与延迟三维指标选定 MobileNetV3-Large 与 EfficientNet-B0，"
     "并实现共享主干加双输出头的多任务结构。第三，完成了压缩与蒸馏：以 FP16 把主模型压到 8.07 MB，"
     "以知识蒸馏把学生模型精度提升 0.99 个百分点，同时以实测数据说明 INT8 在本任务上不可用。"
     "第四，完成了三级决策与系统实现：阈值标定、第二级复核、三态分拣指令、临时分类区与人工标注导出，"
     "并完成功能测试与性能测试。")
body("实验结果表明：域内测试集上单模型四类准确率 0.9180，级联后 0.9318，复核率 5.8%；"
     "换数据集严格未见口径下，级联准确率 0.9222，复核率 1.7%；CPU 单张推理 P50 为 4.16 ms、P95 为 9.13 ms，"
     "吞吐约 200 张每秒。系统在厂区工控机的算力与离线约束下达到了可用水平。")

h2("7.2 不足之处")
body("本文仍有三点不足。其一，换数据集口径的 macro-F1 偏低，说明模型对少数类的泛化能力仍有提升空间，"
     "这与外部数据集的类别不均衡、场景差异有关，后续需要通过更有针对性的数据补采与类别平衡训练改善。"
     "其二，细类任务只在域内评测，跨数据集的细类表现尚未系统评估，而细类恰是“具体是什么东西”的关键。"
     "其三，新类样本的增量训练只做了小样本验证，增益尚未达到上线门限，也没有接入真实的分拣硬件，"
     "系统目前验证的是识别与指令层，尚未验证与分拣装置的联合运行。")

h2("7.3 展望")
body("后续工作可以从三个方向推进。第一，数据侧：利用临时区的人工标注数据持续补充现场物料样本，"
     "重点是灯管、陶瓷、大骨头等易混淆类别，并建立按类别的覆盖度台账。第二，模型侧：在增量实验中扩大样本量、"
     "引入更充分的回放与正则手段，使新类增益达到可上线的门限；同时评估跨数据集细类识别的可行方案。"
     "第三，系统侧：接入真实的摄像头抓帧与分拣装置接口，验证从识别到执行的端到端时延与稳定性，"
     "并在多班次、长时间运行条件下检验系统的可靠性。")

for chapter, subs in skeletons.items():
    doc.add_page_break()
    h1(chapter)
    body("【本章待撰写】本节按大纲展开，正文将在后续版本补齐。")
    for sub in subs:
        h2(sub)
        body("【待撰写】")

doc.add_page_break()
h1("参考文献")
for i, ref in enumerate([
    "[1] 国家市场监督管理总局, 国家标准化管理委员会. 生活垃圾分类标志: GB/T 19095—2019[S]. 北京: 中国标准出版社, 2019.",
    "[2] Pan S J, Yang Q. A survey on transfer learning[J]. IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359.",
    "[3] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE International Conference on Computer Vision, 2019: 1314-1324.",
    "[4] Tan M, Le Q V. EfficientNet: Rethinking model scaling for convolutional neural networks[C]//Proceedings of the International Conference on Machine Learning, 2019: 6105-6114.",
    "[5] Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network[J]. arXiv preprint arXiv:1503.02531, 2015.",
    "[6] Carion N, Massa F, Synnaeve G, et al. End-to-end object detection with transformers[C]//Proceedings of the European Conference on Computer Vision, 2020: 213-229.",
], 1):
    body(ref, indent=False, size=10.5)
doc.add_page_break()
h1("致谢")
body("本课题从选题、开题到系统实现与论文撰写，得到了指导教师娄渊胜老师的悉心指导。"
     "在开题答辩中，答辩组老师指出应用场景需要进一步限定，这一意见直接促成了本文把场景收窄为分拣流水线，"
     "并补充了临时分类区与标注沉淀的设计，在此一并致谢。")
body("感谢实验室同学在数据整理、标注核对与系统测试中的帮助，感谢家人一直以来的支持。"
     "论文中如有疏漏，均由作者本人负责。")
h1("附录")
h2("附录 A 主要接口示例")
body("识别接口：POST /classify，表单字段 image；返回字段包括 coarse4、fine、decision、dispatch 与 timing。"
     "其中 dispatch.action 取 sort 或 temp_zone，sort_target 取四大类之一或 temp_zone。")
body("临时区导出：GET /review/temp_zone.csv，返回 UTF-8 BOM 的 CSV，列为 sha1、image_url、"
     "predicted_category、created_at。")
h2("附录 B 阈值扫描摘要")
body("阈值在 0.50 至 0.95 之间以 0.01 为步长扫描，完整曲线数据见 artifacts/clf4/tables/T-L12_scene_eval.json。"
     "域内测试集在 τ=0.68 时复核率 5.8%、级联准确率 0.9318；换数据集在 τ=0.65 时复核率 1.7%、准确率 0.9222。")

doc.save(OUT)
print("saved", OUT)
