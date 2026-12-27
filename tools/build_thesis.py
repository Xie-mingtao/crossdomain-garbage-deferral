# -*- coding: utf-8 -*-
"""生成论文骨架（标题样式/页码/表格）并填入第 4 章草稿。"""
import json
import re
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


def load_json(rel, default=None):
    try:
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def set_font(run, name=SONG, size=12, bold=False):
    run.font.name = TNR if name == TNR else name
    run.font.size = Pt(size)
    run.font.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)


CITE_RE = re.compile(r"(\[[0-9]+(?:[,-][0-9]+)*\])")


def _add_runs(p, text, size=12):
    """按 [n] / [n-m] 标记切分，引用编号用上标（GB/T 7714 顺序编码制）。"""
    pos = 0
    for m in CITE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()]); set_font(r, SONG, size)
        r = p.add_run(m.group(0)); set_font(r, SONG, size); r.font.superscript = True
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:]); set_font(r, SONG, size)


def body(text, indent=True, size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=0):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.25
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Cm(0.74)
    _add_runs(p, text, size)
    return p


def h1(text):
    p = doc.add_heading(level=1)
    r = p.add_run(text); set_font(r, HEI, 16, True)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(15.6); p.paragraph_format.space_after = Pt(15.6)
    return p


def h2(text):
    p = doc.add_heading(level=2)
    r = p.add_run(text); set_font(r, HEI, 15, True)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(15.6); p.paragraph_format.space_after = Pt(15.6)
    return p


def h3(text):
    p = doc.add_heading(level=3)
    r = p.add_run(text); set_font(r, HEI, 14, True)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(15.6); p.paragraph_format.space_after = Pt(15.6)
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
        total = sum(widths) or 1.0
        scale = min(1.0, 15.8 / total)
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w * scale)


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
sec.top_margin = sec.bottom_margin = Cm(2.5)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.header_distance = Cm(1.5)
sec.footer_distance = Cm(1.75)
add_page_number(sec)
sec.different_first_page_header_footer = True

# ---------------- 封面 ----------------
for _ in range(4):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("珠海科技学院"); set_font(r, HEI, 26, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(24)
r = p.add_run("毕 业 论 文"); set_font(r, HEI, 26, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(36)
r = p.add_run("轻量化迁移学习驱动的"); set_font(r, HEI, 20, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
r = p.add_run("垃圾投放引导系统研究与实现"); set_font(r, HEI, 20, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(20)
r = p.add_run("Research and Implementation of a Garbage Disposal Guidance System Driven by Lightweight Transfer Learning")
set_font(r, TNR, 12)
for _ in range(5):
    doc.add_paragraph()
_cover = doc.add_table(rows=5, cols=2)
_cover.alignment = WD_TABLE_ALIGNMENT.CENTER
for _i, (_lab, _val) in enumerate((("学　　院", "：计算机学院"),
                                   ("专业名称", "：计算机科学与技术"),
                                   ("学生姓名", "：谢敏涛"),
                                   ("学　　号", "：16230209"),
                                   ("指导教师姓名", "：娄渊胜"))):
    _c0, _c1 = _cover.rows[_i].cells
    _c0.width, _c1.width = Cm(5.2), Cm(8.4)
    _p0 = _c0.paragraphs[0]; _p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _r0 = _p0.add_run(_lab); set_font(_r0, SONG, 14)
    _p1 = _c1.paragraphs[0]; _p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _r1 = _p1.add_run(_val); set_font(_r1, SONG, 14)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(18)
r = p.add_run("完成日期：2027 年 5 月"); set_font(r, SONG, 14)
doc.add_page_break()

# ---------------- 摘要 ----------------
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("摘　要"); set_font(r, HEI, 16, True)
body("垃圾分类是城市固废处理的第一道关口。社区投放点与中小型垃圾处理厂分拣线是两类典型场景："
     "居民对某件垃圾拿不准时希望拍照获得建议；分拣线希望摄像头、系统与分拣装置配合自动分拣，"
     "异常垃圾进入临时分类区由人工处理。现有深度学习方案多为数十兆字节的大模型，依赖 GPU 或云端，"
     "社区终端与厂区工控机难以承载，图片外发也有合规风险。")
body("本文实现了一套可在 CPU 上离线运行的轻量化投放引导系统，用同一套模型与服务支撑两类场景。"
     "系统以迁移学习为训练主线，在同一训练池与协议下比较轻量骨干，选用 MobileNetV3-Large 与 EfficientNet-B0；"
     "采用共享主干加双输出头的多任务结构，一次前向给出四类与十二细类；以 FP16 把模型压到 8.07 MB，"
     "并用知识蒸馏把四类精度补回 0.99 个百分点。社区页返回投放建议与三步操作，不确定时提示咨询督导员；"
     "分拣线输出 sort/temp_zone 三态指令，异常样本进入临时区，人工标注后结构化沉淀，为后续离线升级提供数据。")
body("实验结果表明：在域内测试集上，轻量学生模型四类准确率为 0.9180，级联后达到 0.9318，"
     "复核率 5.8%；在换数据集的严格未见口径下，级联准确率为 0.9222，复核率 1.7%；"
     "CPU 单张推理 P50 为 4.16 ms、P95 为 9.13 ms，吞吐约 200 张每秒。系统还给出 72 小时稳定性、"
     "单任务/多任务消融与新类增量记录，并完成社区与分拣线双场景演示。")
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(12)
r = p.add_run("关键词："); set_font(r, HEI, 12, True)
r = p.add_run("垃圾分类；迁移学习；轻量化模型；知识蒸馏；社区与分拣线"); set_font(r, SONG, 12)
doc.add_page_break()

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Abstract"); set_font(r, TNR, 16, True)
body("Garbage sorting is the first gate of municipal solid waste disposal. Community drop-off points and the sorting "
     "lines of small and medium-sized waste treatment plants are two typical scenarios: residents want a photo-based "
     "advice when they are unsure about an item, while sorting lines expect cameras, the system and sorting devices to "
     "work together, with abnormal items routed to a temporary zone for manual handling. Existing deep learning "
     "solutions usually exceed tens of megabytes and rely on GPUs or cloud APIs, which cannot run on community "
     "terminals or workshop industrial PCs and raise data compliance concerns.", indent=True)
body("This thesis implements a lightweight disposal guidance system that runs offline on CPUs and serves both "
     "scenarios with one model and one service. Transfer learning is the training backbone: lightweight backbones are "
     "compared under the same data pool and protocol, and MobileNetV3-Large and EfficientNet-B0 are selected. A "
     "shared-trunk multi-task model outputs four categories and twelve fine classes in a single forward pass. FP16 "
     "quantization reduces the model to 8.07 MB, and knowledge distillation recovers 0.99 percentage points. The "
     "community page returns disposal advice and three-step instructions, and asks residents to consult a supervisor "
     "when uncertain; the sorting-line dashboard emits sort/temp_zone commands, routes abnormal items to a temporary "
     "zone, and stores manual annotations for later offline upgrades.", indent=True)
body("Experiments show that the student model reaches 0.9180 four-class accuracy on the in-domain test set and "
     "0.9318 after cascading with a 5.8% review rate; under the strict unseen protocol the cascade reaches 0.9222 "
     "with a 1.7% review rate. Single-image CPU latency is 4.16 ms (P50) and 9.13 ms (P95), with a throughput of "
     "about 200 images per second. The thesis also reports 72-hour stability, single- vs multi-task ablation and "
     "new-class incremental results, and demonstrates both community and sorting-line scenarios.", indent=True)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(12)
r = p.add_run("Key words: "); set_font(r, TNR, 12, True)
r = p.add_run("garbage classification; transfer learning; lightweight model; knowledge distillation; "
              "community and sorting line"); set_font(r, TNR, 12)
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
h1("第 1 章 绪论")
h2("1.1 研究背景与问题")
body("生活垃圾分类是城市固废处理的第一道关口。GB/T 19095—2019 将生活垃圾统一划分为可回收物、有害垃圾、"
     "厨余垃圾与其他垃圾四类[1]，为分类投放与分类处理提供了统一标准。然而标准统一并不等于判断容易："
     "奶茶杯、沾油纸盒、大骨头、陶瓷碎片等边界物品在投放时仍频繁引发分歧，分类错误会直接影响后端处理工艺与处置成本。")
body("在社区场景中，普通居民是分类投放的第一责任人。居民在投放点面对一件拿不准的物品时，通常只能凭经验判断，"
     "或等待督导员协助；社区宣传栏与手机小程序给出的多为静态清单，难以覆盖具体物品的材质与形态差异。"
     "如果居民能拍一张照片就得到“这是什么、投哪个桶、怎么投”的建议，并在系统没有把握时明确提示咨询督导员，"
     "就能在不增加现场人力的前提下降低误投率，也为社区积累可统计的分类数据。")
body("在中小型垃圾处理厂的分拣流水线上，垃圾由传送带逐份经过，目前主要依靠人工目视判断类别并分拣。"
     "人工方式存在三个现实问题：一是判断标准依赖个人经验，不同班次、不同人员之间难以保持一致；"
     "二是分拣线节拍快、工作重复，长时间作业容易疲劳，错分率随时间上升；"
     "三是人工判断无法结构化记录，既不能统计各类垃圾的实际构成，也无法为按类计费与考核提供依据。")
body("两个场景的交互与异常处置不同：社区场景以“拍照—看建议”为主，系统没有把握时应提示咨询督导员，"
     "不能把居民引向错误料桶；分拣线场景以“识别—下发指令”为主，系统没有把握时由分拣装置把垃圾送入临时分类区，"
     "人工分拣并标注后沉淀为后续模型升级的数据。但两者对底层能力的要求是一致的：模型要小、要快、要能在 CPU 上离线运行，"
     "并且要知道自己“没有把握”。公开研究与企业方案多为数十兆字节甚至上百兆字节的大模型[2-6]，依赖 GPU 或云端接口；"
     "社区终端与厂区工控机通常没有 GPU，也不具备稳定的外网条件，把居民照片或现场图片上传云端还涉及数据合规问题。"
     "因此，本课题要解决的问题可以概括为：在 CPU 与离线约束下，用同一套轻量模型与服务支撑社区投放引导和分拣线自动分拣，"
     "并在模型没有把握时把决定权交还给人。")

h2("1.2 国内外研究现状")
body("垃圾分类识别的研究大体沿三条线索展开。第一条是数据集与基准的构建：TrashNet 提供了六类材质图片，"
     "TACO 提供了带标注的野外垃圾图像，RealWaste 提供了真实场景下的分类样本，这些数据集推动了识别精度的提升[2-3]，"
     "但也带来明显的类别不均衡与场景偏差。第二条是模型结构的演进：从早期基于手工特征与支持向量机的方法，"
     "到卷积神经网络，再到近年的注意力与 Transformer 结构，精度不断提高，代价是参数量与算力需求同步上升。"
     "第三条是迁移学习的普及：以 ImageNet 预训练权重为起点，在小规模垃圾数据上微调，已成为该领域的常规做法。")
body("轻量化方向的研究已在垃圾图像上得到验证[7-9]。以 ImageNet 预训练权重为起点、在小规模垃圾数据上微调，"
     "已成为该领域的常规做法[10]。具体路线主要有三条：一是设计高效的骨干网络，如 MobileNet 系列以深度可分离卷积降低计算量、"
     "EfficientNet 以复合缩放平衡深度宽度与分辨率[11-12]；二是模型压缩，包括剪枝、量化与低秩分解[13]，其中 FP16 与 INT8 量化"
     "在工程上最为常用；三是知识蒸馏，用大模型输出的软标签监督小模型，在不增加部署成本的前提下提升精度[14]。"
     "现有工作报告的多是数据集上的精度指标，较少给出从预处理到推理的 CPU 端到端延迟与体积证据，"
     "对量化在本任务上的实际可用性也缺少负面结论的披露。")
body("在部署与可靠性方面，温度标定、开放集识别与级联决策是三条相关技术路线：温度标定用于校正模型的置信度[15]，"
     "开放集识别用于拒识训练分布之外的样本[16]，级联决策则把“不确定”的样本转给更强的模型或人工处理。"
     "但把三者结合到社区投放与分拣线两类场景、并给出可验收指标与实测数据的工作仍然较少。")
body("近年的工作进一步在不平衡数据、轻量检测与蒸馏结合等方向推进[17-21]。"
     "本文的切入点正在于此：不追求新的网络结构，而是把轻量化、迁移学习与不确定性处理组合成一条可复现、"
     "可验收的工程路线，并在真实可运行的系统上给出证据。")
body("国内研究更偏工程实现：申立朝等（2022）设计了基于深度学习的智能垃圾分类系统[22]；沈家城（2023）实现了"
     "基于 Java 的垃圾分类管理系统[23]；苏洇如等（2023）构建了基于计算机视觉的垃圾识别分拣系统[24]。"
     "这些工作打通了从模型到系统的链路，但多以功能跑通为目标，对体积、延迟、内存等非功能指标的量化不足，"
     "人工审核结论也较少结构化留存，难以支撑后续的数据沉淀与模型升级。")

h2("1.3 研究目标与可验收指标")
body("本文面向两类主要应用场景：一是社区投放引导，普通居民对某件垃圾拿不准时拍照，系统给出分类建议与投放步骤；"
     "二是中小型垃圾处理厂的分拣流水线，摄像头逐份拍摄，系统给出分拣指令，异常垃圾进入临时分类区由人工处理。"
     "两类场景共用同一套轻量模型与服务，差异只在前端交互与异常处置。研究目标是设计并实现这样一套可在 CPU 上离线运行的系统，"
     "并满足三项可验收指标：模型体积不超过 10 MB；单张推理 P95 不超过 150 ms；四类分类的域内准确率不低于 96%"
     "（系统级口径）。三项指标分别对应部署约束、节拍约束与效果约束，任一项不达标都意味着方案在目标场景不可用。")
body("除指标之外，系统还需具备三项能力：一是面向居民的投放引导，给出四类、细类与分步操作，并在不确定时提示咨询督导员；"
     "二是面向分拣线的三态指令，把结论确定与不确定的样本区分开，使分拣装置把可疑垃圾送入临时分类区而不是错误料斗；"
     "三是把人工标注结果结构化沉淀，为后续模型升级提供数据依据。这三项能力决定了系统不只是一个识别模型，"
     "而是社区投放点与分拣线上可审计的环节。")

h2("1.4 研究内容与论文结构")
body("围绕上述目标，本文的研究内容包括五部分：一是数据治理与评测协议，整理训练池、统一四类与十二细类映射、"
     "按内容哈希划分集合以避免泄漏；二是轻量骨干的选型与多任务改造，在同一协议下比较候选骨干并实现单模型双输出；"
     "三是压缩与蒸馏，确定 FP16 部署方案并用知识蒸馏补回精度；四是双场景决策与系统实现，完成阈值标定、"
     "社区投放建议、分拣线三态指令、临时区与人工审核闭环；五是系统级评测，给出 72 小时稳定性、"
     "单任务/多任务消融、新类增量记录与 SUS 可用性结果。")
body("论文共七章：第 1 章介绍背景、现状与研究目标；第 2 章介绍迁移学习、轻量骨干、多任务、蒸馏与级联决策等"
     "技术基础；第 3 章给出社区与分拣线双场景的需求分析；第 4 章给出系统设计；第 5 章给出实验设置与结果分析；"
     "第 6 章介绍系统实现与测试；第 7 章总结全文并展望后续工作。")


# ---------------- 第 2 章 相关技术基础 ----------------
doc.add_page_break()
h1("第 2 章 相关技术基础")
body("本章介绍本文用到的关键技术：迁移学习与两阶段微调、轻量卷积骨干、多任务学习、知识蒸馏、"
     "低精度量化与 ONNX 部署，以及级联决策与阈值标定。")

h2("2.1 迁移学习与两阶段微调")
body("迁移学习把在大规模数据上学到的通用特征迁移到目标任务[10]。本文以 ImageNet 预训练权重为起点，采用两阶段微调："
     "第一阶段冻结主干，只训练新初始化的分类头，使随机初始化的头部先收敛、避免大梯度破坏预训练特征；"
     "第二阶段解冻全部参数，以较小的学习率精调，并对主干与头部设置不同的学习率（差分学习率），"
     "配合余弦退火与早停控制过拟合。该策略在标注数据有限时尤为有效，也是本文所有候选骨干共用的训练协议。")

h2("2.2 轻量卷积骨干网络")
body("MobileNetV3 以深度可分离卷积为基础，结合神经架构搜索得到的结构、SE 注意力与 h-swish 激活[12]，"
     "在较小参数量下保持较强特征表达能力；EfficientNet 以复合缩放统一调节深度、宽度与输入分辨率[11]，"
     "在同等计算量下通常取得更高精度。本文把两者作为主要候选：前者作为第一级主模型以满足延迟约束，"
     "后者作为第二级复核模型以提供更高精度。两者导出为 ONNX 后均可由 ONNX Runtime 在 CPU 上高效执行。")

h2("2.3 多任务学习")
body("多任务学习通过共享表征同时学习多个相关任务。四类与十二细类之间存在明确的父子关系："
     "细类决定了四类归属，二者语义高度相关。本文采用共享主干加双输出头的结构，损失为四类交叉熵与细类交叉熵的加权和；"
     "对没有细类标注的样本，在细类损失中以掩码忽略，只回传四类梯度。与两个模型串联相比，"
     "多任务结构避免体积翻倍，也避免两次前向带来的延迟叠加。")

h2("2.4 知识蒸馏")
body("知识蒸馏让小模型同时拟合真实标签与教师模型的输出分布[14]。教师输出的软标签包含类别之间的相似性信息"
     "（例如某张图是纸张，但与纸板也有一定相似度），这种信息在硬标签中不存在。训练时按温度 T 软化双方分布，"
     "学生损失为软标签散度与硬标签交叉熵的加权和，权重由参数 α 控制。本文取 T=4、α=0.5，"
     "教师为两个随机种子的 EfficientNet-B0 集成，教师仅在训练阶段使用。")

h2("2.5 低精度量化与 ONNX 部署")
body("FP16 量化把权重与激活从 32 位浮点压缩到 16 位，体积减半，现代 CPU 上仍可高效计算；"
     "INT8 量化进一步压缩到 8 位整数，但需要校准与算子支持，精度损失风险更大[13]。本文在两种精度上都做了实测，"
     "并据此确定部署方案。ONNX 作为统一的模型交换格式，使训练框架与部署环境解耦；"
     "ONNX Runtime 的 CPU 执行器支持多线程配置，线程数对单张延迟影响显著，部署时需要显式固定。")

h2("2.6 级联决策与阈值标定")
body("级联决策把不同容量的模型串联：第一级快速给出结论，不确定的样本交给第二级，仍不确定则交由人工[16]。"
     "是否“不确定”由置信度阈值与预测熵阈值共同判定[15]，阈值在验证集上扫描得到“复核率—准确率—延迟”曲线，"
     "再按复核率上限与延迟预算选取工作点。与固定使用大模型相比，级联以少量复核开销换取了接近大模型的准确率，"
     "也使“模型没把握”这一状态能够被系统显式处理。")


# ---------------- 第 3 章 需求分析 ----------------
doc.add_page_break()
h1("第 3 章 需求分析")
body("本章从社区投放与分拣流水线两类实际作业出发，明确系统角色、功能需求与非功能需求，给出典型用例、业务流程与数据流程，"
     "并从技术、数据、部署与成本四个方面分析可行性。")

h2("3.1 业务场景与角色")
body("系统服务两类场景。社区场景部署在社区投放点或居民手机上：居民对某件垃圾拿不准时拍一张照片，"
     "系统返回四类、细类与三步投放建议（含桶色）；系统没有把握时明确提示补拍或咨询社区垃圾分类督导员，"
     "不给出一个“看起来确定”的错误结论。分拣线场景部署在中小型垃圾处理厂的传送带旁：垃圾逐份经过摄像头，"
     "系统给出 sort 或 temp_zone 指令；异常垃圾进入临时分类区，由现场人员人工分拣并标注，"
     "标注结果结构化入库，作为后续模型升级的数据依据。")
body("系统涉及四类角色。社区居民在社区场景中拍照、查看建议；分拣线操作员在工位查看识别结果与分拣指令，"
     "处理临时区中需要人工判断的垃圾；审核员在审核台中复核系统结论、纠正错误并补充细类与备注；"
     "管理员查看模型卡与运行统计、导出标注数据、维护服务与配置。四类角色的权限边界清晰："
     "居民只能上传与查看建议，操作员与审核员不接触模型配置，管理员不直接修改分类结论。")

h2("3.2 功能需求")
body("依据两类场景流程，系统的功能需求归纳为十二项，如表 3-1 所示。")
caption = "表 3-1 功能需求"
table(caption, ["编号", "功能", "说明", "优先级"],
      [["F1", "图像上传与识别", "支持表单上传 jpg/png/webp，单张不超过 10 MB，返回分类结论与请求标识", "高"],
        ["F2", "四大类识别", "按 GB/T 19095—2019[1] 输出可回收物、有害垃圾、厨余垃圾、其他垃圾", "高"],
       ["F3", "十二细类识别", "在四类之外给出细类（纸张、塑料、玻璃瓶、电池、生物质等），回答“具体是什么”", "高"],
       ["F4", "投放指引", "按类别给出三步投放操作与桶色，供居民与现场人员参考", "高"],
       ["F5", "三态分拣指令", "结论确定输出 sort 与目标类别；不确定输出 temp_zone，供分拣装置执行", "高"],
       ["F6", "人工审核与纠错", "审核台复核、改判与补充细类，结论写入数据库并复用", "高"],
       ["F7", "临时区队列与导出", "展示临时区待标注样本，支持导出 CSV 供人工标注与离线迭代", "高"],
       ["F8", "模型卡与性能展示", "展示运行标识、骨干、体积、延迟、吞吐、标定状态与本次耗时", "中"],
       ["F9", "统计与混淆矩阵", "按类别汇总预测与人工确认结果，计算复核率与一致率", "中"],
       ["F10", "离线运行与本地数据", "无外网依赖，图片与审核记录只保存在本地（社区终端或厂区）", "高"],
       ["F11", "社区拍照引导", "居民上传照片，返回四类/细类、三步投放建议与桶色，移动端可用", "高"],
       ["F12", "不确定提示与转人工", "社区场景提示补拍或咨询督导员；分拣线场景输出 temp_zone 并进入临时区队列", "高"]],
      widths=[1.2, 3.4, 9.6, 1.6])

h2("3.3 非功能需求")
body("非功能需求直接来源于场景约束与前期预研结论，如表 3-2 所示。其中模型体积、延迟与准确率三项为可验收指标，"
     "复核率限制则用于约束级联机制的开销。需要说明的是，准确率指标按四类、域内口径定义；细类准确率单独报告，"
     "不设硬性红线；系统级指标与单模型指标分开表述，避免口径混淆。")
_sus = load_json("artifacts/sus/summary.json", {}) or {}
_sus_text = (f"{_sus.get('mean')}（n={_sus.get('n')}）"
             if isinstance(_sus.get("mean"), (int, float)) else "待评测")
caption = "表 3-2 非功能需求"
table(caption, ["编号", "指标", "要求", "当前实测"],
      [["N1", "模型体积", "≤ 10 MB", "第一级 8.07 MB，第二级 7.72 MB"],
       ["N2", "单张延迟", "P95 ≤ 150 ms", "P50 4.16 ms，P95 9.13 ms"],
       ["N3", "吞吐", "≥ 100 张/秒", "约 200 张/秒"],
       ["N4", "四类准确率", "域内 ≥ 96%", "单模型 0.9180，系统级 0.9318"],
       ["N5", "复核率", "≤ 10%", "生产工作点 7.9%，测试最优 5.8%"],
       ["N6", "离线与合规", "不依赖外网，数据不出本地", "本地服务 + SQLite，无外发"],
       ["N7", "幂等与可追溯", "重复提交不产生重复记录，标注可追溯", "以内容哈希为幂等键"],
       ["N8", "可维护性", "配置化、自动化测试", "配置在 YAML，pytest 全量通过"],
       ["N9", "可用性", "SUS ≥ 70", _sus_text]],
      widths=[1.2, 3.2, 6.4, 5.0])

h2("3.4 用例与业务流程")
body("系统的主要用例分两类。社区场景：居民拍照 → 系统返回四类、细类与三步投放建议 → 系统不确定时提示补拍或咨询督导员。"
     "分拣线场景：第一是正常分拣，操作员把垃圾放上传送带 → 摄像头拍摄 → 系统返回四类结论与分拣指令 → 分拣装置执行；"
     "第二是临时区处理，系统判定不确定 → 返回 temp_zone → 装置把垃圾送入临时区 → 操作员人工分拣并在审核台标注 → "
     "系统入库并可用于后续迭代；第三是管理员导出，查看统计与模型卡并导出临时区标注表。"
     "四类角色与主要用例如图 3-1 所示。")
fig("图 3-1 社区与分拣线双场景用例图", ROOT / "artifacts/thesis/fig3_1_usecase.png", 14.2)
body("业务流程上，系统强调三点：一是“不确定”必须显式表达，社区场景提示咨询督导员、分拣线场景输出 temp_zone，"
     "不能把低置信结论当作确定结论下发；二是两类场景共用同一模型与服务，差异只在前端交互与异常处置，"
     "避免为两个场景维护两套模型；三是人工标注必须结构化，包括类别、细类、审核员与时间，便于追溯与统计。"
     "这三点决定了系统不只是一个识别接口，而是社区投放点与分拣线上可审计的环节。")

h2("3.5 数据流程分析")
body("系统的顶层数据流如图 3-2 所示。社区居民与分拣线操作员是图像输入的外部实体，P0 为“垃圾投放引导与分拣系统”；"
     "P0 向居民输出四类/细类与投放建议，向分拣线输出 sort/temp_zone 指令，向管理员输出统计与模型卡；"
     "审核员把人工标注写回 P0；模型与审核/样本分别存放在 D1 模型库与 D2 审核/样本库。")
fig("图 3-2 系统顶层数据流图", ROOT / "artifacts/thesis/fig3_2_dfd_top.png", 14.2)
body("一层数据流如图 3-3 所示。P1 完成图像采集与预处理；P2 调用多任务模型给出四类与细类 logits；"
     "P3 依据置信度、熵、新颖度与级联结果输出投放建议或分拣指令；不确定样本进入 P4 由人工审核/标注；"
     "P5 把标注样本、原型特征写入 D3，并在离线评估后更新 D1；P6 从 D2 读取审核记录，生成统计与模型卡。"
     "该数据流把“模型能力边界”与“人工兜底”串成闭环：社区场景在 P3 提示咨询督导员，分拣线场景在 P3 输出 temp_zone，"
     "两条路径最终都汇入 P4/P5 的样本沉淀。")
fig("图 3-3 系统一层数据流图", ROOT / "artifacts/thesis/fig3_3_dfd_l1.png", 14.2)

h2("3.6 可行性分析")
body("技术可行性：前期预研已完成数据治理、骨干选型、多任务改造、FP16 压缩与蒸馏、三级决策与系统主链路，"
     "模型体积与延迟达到设定指标，域内准确率 0.9180 接近但尚未达到 96% 的目标；技术路线已被验证，"
     "准确率差距作为后续优化项如实保留。")
body("数据可行性：训练池共 39,147 张，按内容哈希划分训练、验证与测试集；现场临时区样本可经人工标注持续补充，"
     "形成针对本厂物料分布的数据增量。数据来源以公开数据集与自建采集为主，许可与来源可追溯。")
body("部署可行性：系统在 CPU 上推理，模型 8 MB 量级，单机即可部署，不依赖 GPU 与云服务；"
     "前端为零依赖单页，断网可用；数据库为单文件 SQLite，备份与迁移简单。")
body("成本可行性：社区场景只需一台普通终端或居民自有手机；分拣线场景需要一台工控机、现场摄像头与分拣装置改造。"
     "软件本身无按次调用费用，与依赖云端接口的方案相比，长期运行成本更低，也更符合社区与厂区数据不外发的要求。")

h2("3.7 本章小结")
body("本章界定了社区与分拣线双场景下的四类角色，归纳了十二项功能需求与九项非功能需求，给出了典型用例、业务流程与数据流程，"
     "并从技术、数据、部署与成本四个方面论证了可行性。下一章给出系统设计。")


# ---------------- 第 4 章（先写材料最全的一章） ----------------
h1("第 4 章 系统设计")
body("本章围绕社区投放引导与分拣线自动分拣两类场景给出系统设计。首先说明总体架构与数据流，其次给出数据库设计，"
     "然后依次阐述模型方案、双场景决策与临时区流程、接口设计与界面设计。")

h2("4.1 总体架构")
body("系统采用四层架构，自下而上依次为数据层、模型层、服务层与应用层。数据层以 SQLite 保存分类记录、"
     "人工审核结论、图片内容哈希与原型特征，训练与评测记录以文件形式归档；模型层包含第一级轻量学生模型与"
     "第二级复核模型，两者均导出为 ONNX 并由 ONNX Runtime 在 CPU 上以四线程推理；服务层由 Flask 提供"
     "分类、审核、统计、模型卡与临时区导出等 REST 接口；应用层有两个零外部依赖的前端：面向居民的社区投放引导页，"
     "以及面向分拣线的看板（上传、识别结果、投放指引、人工审核与统计）。两个前端共用同一个 /classify 接口，"
     "用 scene 参数区分社区/分拣线，服务端据此返回投放建议或三态分拣指令。系统总体架构如图 4-1 所示。")
fig("图 4-1 系统总体架构", ROOT / "artifacts/thesis/fig4_1_architecture.png", 14.0)
body("数据流可以概括为：居民手机拍照或分拣线摄像头逐份拍摄 → 前端上传 → 服务层调用第一级模型 → "
     "若结论确定，社区场景返回四类/细类与投放建议，分拣线返回 sort 指令；否则按级联策略调用第二级模型 → "
     "仍不确定时，社区场景提示咨询督导员，分拣线标记为 temp_zone 并进入临时区 → 审核员在临时区队列中挑选并标注 → "
     "标注结果写入数据库并可用于后续离线迭代。该数据流把“模型能力边界”与“人工兜底”绑定在一起，"
     "使不确定样本不会以错误的确定结论进入社区投放或分拣环节。")

h2("4.2 数据库设计")
body("系统使用两个 SQLite 数据库：review.db 保存分类与人工审核记录、原型特征；autolearn.db 保存候选样本、"
     "新类词表、抓取资产与抓取日志。两个库均开启 WAL 模式以支持读写并发；图片以内容哈希 sha1 的前 16 位作为"
     "幂等键，同一张图重复提交只保留一条记录，该哈希同时用于训练/测试划分去重，避免近似重复图片跨集合造成泄漏。")
h3("4.2.1 概念结构设计")
body("核心实体有四个：样本（sha1、图片路径、来源、四类与细类标注）、审核记录（模型预测、人工结论、审核员、状态）、"
     "原型特征（样本 sha1、嵌入维度、向量）、候选样本（触发信号、自动标签、共识度、状态）。样本与审核记录、"
     "原型特征均为一对一关系，以 sha1 关联；候选样本在通过共识标注后转化为训练样本，被拒绝的候选只保留审计记录。"
     "实体关系如图 4-2 所示。")
fig("图 4-2 系统 E-R 图", ROOT / "artifacts/thesis/fig4_2_er.png", 13.6)
h3("4.2.2 逻辑结构设计")
body("按第三范式拆分后，主要数据表如表 4-1 所示。review_records 以 sha1 为主键，human_category 与 status 建索引；"
     "review_embeddings 以 sha1 为主键并与 review_records 一对一；candidates 以 sha1 为主键，status 取 "
     "pending/accepted/rejected；new_classes 以类名为键记录覆盖缺口词表；assets 记录抓取来源、许可与作者。")
caption = "表 4-1 核心数据表逻辑结构"
table(caption, ["表名", "主键", "主要字段", "作用"],
      [["review_records", "sha1", "predicted_category、decision、human_category、status、created_at", "分类与人工审核记录"],
       ["review_embeddings", "sha1", "dim、dtype、emb、model_run_id", "人工确认样本的原型特征"],
       ["candidates", "sha1", "triggers、auto_label、consensus、status、source", "增量学习候选池"],
       ["new_classes", "name", "n、first_seen、keywords、coarse", "覆盖缺口类目词表"],
       ["assets", "sha1", "image_path、channel、source_url、license", "抓取资产与许可留痕"]],
      widths=[3.6, 2.2, 7.2, 4.0])
h3("4.2.3 数据表结构")
body("审核记录表是人工闭环的核心，保存模型预测、人工确认、决策状态与幂等键，其字段如表 4-2 所示。"
     "sha1 为 16 位十六进制，status 取 pending/confirmed/corrected 等状态；human_fine 与 note 允许为空，"
     "以兼容只做四类确认的工位操作。")
caption = "表 4-2 review_records 表结构"
table(caption, ["字段", "类型", "说明", "约束"],
      [["sha1", "TEXT", "图片内容哈希（16 位）", "主键，幂等键"],
       ["predicted_category", "INTEGER", "模型四类预测", "0–3"],
       ["predicted_fine", "INTEGER", "模型细类预测", "0–11，可空"],
       ["conf4", "REAL", "四类置信度", "0–1"],
       ["decision", "TEXT", "接受/复核/未知", "非空"],
       ["human_category", "INTEGER", "人工确认四类", "0–3，可空"],
       ["human_fine", "TEXT", "人工确认细类", "可空"],
       ["status", "TEXT", "记录状态", "建索引"],
       ["reviewer", "TEXT", "审核员标识", "可空"],
       ["created_at", "TEXT", "创建时间（UTC）", "非空"]],
      widths=[3.4, 2.2, 6.2, 5.0])
body("候选样本表记录触发信号与共识结果，其字段如表 4-3 所示。triggers 保存 unknown、escalated、tta_inconsistent 等"
     "触发源的组合；status=accepted 的样本才进入增量实验，rejected 只留审计，不参与训练。")
caption = "表 4-3 candidates 表结构"
table(caption, ["字段", "类型", "说明", "约束"],
      [["sha1", "TEXT", "候选图片哈希", "主键"],
       ["image_path", "TEXT", "本地图片路径", "非空"],
       ["triggers", "TEXT", "触发信号组合", "逗号分隔"],
       ["auto_label", "TEXT", "共识自动标签", "四类之一"],
       ["label_source", "TEXT", "Path A/Path B", "可空"],
       ["consensus", "REAL", "两模型共识度", "0–1"],
       ["status", "TEXT", "pending/accepted/rejected", "建索引"],
       ["source", "TEXT", "检索通道", "建索引"],
       ["created_at", "TEXT", "入池时间", "非空"]],
      widths=[3.2, 2.0, 6.6, 4.8])

h2("4.3 模型方案设计")
h3("4.3.1 受控选型协议")
body("轻量化的第一步是选型。为使比较结果可信，本文固定三项条件：同一训练池与同一内容哈希划分、"
     "同一两阶段迁移学习协议（先冻结主干训练分类头，再全解冻并以差分学习率精调，配合余弦退火与早停）、"
     "同一超参数搜索空间。候选骨干最初考虑 MobileNetV3-Large、EfficientNet-B0、EfficientNet-B3、ResNet50 与 GCNet-EB3[11-12]，"
     "但受时间与算力限制，最终在同一 v3 池与同一协议下完成受控训练的是前两个；EfficientNet-B3 与 GCNet-EB3 "
     "沿用早期同源数据的 3-seed 结果，仅作容量与精度参照；ResNet50 未完成受控训练，不纳入结论。"
     "受控比较仍不允许针对单个骨干单独调参，参照模型的结果单独标注口径。"
     "最终选择 MobileNetV3-Large 作为主模型、EfficientNet-B0 作为第二级复核模型，两者 FP16 后分别为 8.07 MB 与 7.72 MB。")
h3("4.3.2 多任务结构")
body("四大类与十二细类存在明确的父子关系。系统采用共享主干加双输出头的结构，一次前向同时输出四类与细类，"
     "替代两个模型串联的方案：既避免体积翻倍，也避免两次前向带来的延迟叠加。细类标签缺失的样本在损失中按掩码忽略，"
     "只参与四类头的梯度回传。")
h3("4.3.3 量化与蒸馏")
body("部署环节采用 FP16 半精度导出，体积由 16.1 MB 降至 8.07 MB，精度不降。INT8 量化虽然能进一步压缩体积[13]，"
     "但在本任务上准确率由 0.97 跌至 0.28 至 0.34，动态量化还会显著放大延迟，因此不予采用。"
     "为弥补轻量骨干的容量不足，采用知识蒸馏：以两个随机种子的 EfficientNet-B0 集成作为教师，温度取 4、软标签权重取 0.5，"
     "学生同时拟合教师分布与真实标签，最终使同种子基线由 0.9081 提升至 0.9180。教师仅在训练阶段使用，部署只保留学生模型。")
h3("4.3.4 三级决策与阈值标定")
body("第一级学生模型给出四类概率，当最大概率不低于阈值且预测熵不超过熵阈值时判定为接受；否则升级到第二级模型复核[16]；"
     "第二级仍不确定或与学生结论冲突时，判定为未知并转入临时区。阈值不靠经验设定，而是在验证集上扫描，"
     "得到“复核率—准确率—延迟”曲线，再按复核率上限与延迟预算选取工作点。生产配置取置信阈值 0.80、"
     "熵阈值 1.10，实测复核率 7.9%；在测试集上扫描得到的工作点为 0.68 时复核率 5.8%、级联准确率 0.9318。")

h2("4.4 双场景决策与临时区流程")
body("社区场景的决策目标是“给建议、不给错误指令”。结论确定时，系统返回四类、细类、置信度与三步投放建议（含桶色）；"
     "结论不确定时，返回“无法确定”并提示补拍或咨询社区垃圾分类督导员，不输出任何确定的投放类别。"
     "社区版页面只展示建议与步骤，不展示分拣动作，避免居民把 temp_zone 误解为投放类别。")
body("分拣线场景的决策目标是“可执行的指令”。系统在分类结论之外输出三态指令：当结论确定时 action 取 sort，"
     "sort_target 为四大类之一，分拣装置据此把垃圾送入对应料斗；当结论不确定时 action 取 temp_zone，"
     "分拣装置把垃圾送入临时分类区，等待人工分拣。人工在审核台完成标注后，系统写入审核记录与原型特征，"
     "下次遇到相同或高度相似的图片可直接复用人工结论。")
body("该流程的关键在于把“模型无法判断”从异常情形变成一等状态：临时区不是错误处理分支，而是数据闭环的入口。"
     "临时区样本经人工标注后统一入库并可导出为 CSV，作为后续离线模型升级的训练数据；系统本身不执行在线训练，"
     "模型升级由人工评估后离线完成。")

h2("4.5 接口与界面设计")
body("服务端接口按资源划分，覆盖识别、审核队列、临时区、统计与模型卡五类；除识别接口为 POST 外，其余为 GET，"
     "返回 JSON 或 CSV。识别接口通过 scene=community|line 区分两类前端，响应中的 scene 字段回显模式；"
     "社区页为 /community，分拣线看板为 /dashboard。关键接口如表 4-4 所示。")
caption = "表 4-4 主要接口设计"
table(caption,
      ["接口", "方法", "功能", "关键字段"],
      [["/classify", "POST", "上传图片并返回四类/细类结论；scene 区分建议/指令", "coarse4、fine、decision、dispatch、scene"],
       ["/community", "GET", "社区投放引导页（居民端）", "上传、建议、桶色、步骤"],
       ["/review/queue", "GET", "人工审核队列；支持按有效类别筛选", "status、category、category_counts"],
       ["/review/temp_zone", "GET", "临时分类区待标注样本", "sha1、image_url、created_at"],
       ["/review/temp_zone.csv", "GET", "导出临时区标注表", "UTF-8 BOM CSV"],
       ["/review/stats", "GET", "统计与混淆矩阵", "n_total、n_confirmed、复核率"],
       ["/classifier_card", "GET", "模型卡与性能指标", "model_size_mb、p50_ms、p95_ms、throughput_img_s"],
       ["/login", "POST", "访问口令登录；写 30 天滑动会话 Cookie", "password、next；wood_session"],
       ["/feedback/submit", "POST", "导师/同学建议提交（公开）", "name、role、rating、message、contact"],
       ["/feedback/list", "GET", "反馈汇总（需登录）", "count、items"]],
      widths=[4.2, 1.6, 6.0, 5.2])
body("前端有两个入口。社区页是移动优先的单页：拍照/选图后显示四类、细类、置信度、三步投放建议与桶色；"
     "不确定时显示“无法确定”，提示补拍或咨询督导员，不显示分拣动作。分拣线看板分为五个区域：上传区、"
     "识别结果与投放指引区、模型与性能区、人工审核区、统计与混淆矩阵区；结论确定时显示四类、细类、置信度环与分拣指令，"
     "不确定时显示“无法识别 · 待人工补充”并提示“送入临时分类区”，同时激活审核台。模型区展示运行标识、骨干、体积、"
     "P95 延迟、吞吐、标定状态与本次耗时，便于现场说明系统能力边界。")

h2("4.6 本章小结")
body("本章给出了系统的四层架构、数据库与接口设计、模型选型与压缩方案、双场景决策与阈值标定方法，"
     "以及面向分拣线的三态指令与临时区流程。下一章将在此基础上给出实验设置与结果分析。")

# ---------------- 其余章骨架 ----------------
skeletons = {
}

# ---------------- 第 5 章 实验与结果分析 ----------------
doc.add_page_break()
h1("第 5 章 实验与结果分析")
body("本章给出实验设置、主要结果与分析。实验围绕六个问题展开：轻量骨干在同等协议下的精度、体积与延迟如何权衡；"
     "知识蒸馏与低精度量化分别带来什么收益与代价；单任务与多任务结构如何取舍；"
     "三级决策在复核率约束下能提升多少准确率；新类样本的增量训练能否达到上线门限；"
     "两类场景共用的延迟与吞吐是否满足要求。")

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
body("两类场景共用同一模型与同一测试集；社区页与分拣线看板的差异只在展示层（前者渲染 guidance，后者渲染 dispatch），"
     "因此本章的精度、延迟与稳定性指标不按场景重复报告，SUS 可用性在 6.6 节按身份统计。")

h2("5.2 骨干选型实验")
body("选型实验以两个轻量候选的受控训练为主：MobileNetV3-Large 与 EfficientNet-B0 在同一 v3 训练池、"
     "同一两阶段协议与同一超参数空间下各训练 2 个 seed；EfficientNet-B3 与 GCNet-EB3 的 3-seed 结果来自"
     "早期同源数据（n_test=2,330），仅作容量参照，不与 v3 口径混排；ResNet50 未完成受控训练。"
     "综合精度、体积与延迟三项指标，MobileNetV3-Large 与 EfficientNet-B0 进入最终方案：前者作为第一级主模型，"
     "FP16 后 8.07 MB、单张 P50 约 4.16 ms，800 张选型子集准确率 0.9575；后者作为第二级复核模型，"
     "FP16 后 7.72 MB、单张 P50 约 16.8 ms，同子集准确率 0.9725。部署版学生经蒸馏后在全 test（2,830 张）上为 0.9180，"
     "教师为 0.9304。GCNet-EB3 的体积达 41.9 MB，且在 800 张同子集上的准确率 0.9675，并未高于 7.72 MB 的"
     " EfficientNet-B0（0.9725）；可见更大模型不一定更准，因此只作为对照，不作为部署方案。")
body("这一结果说明：在 CPU 部署约束下，精度并非唯一目标，体积与延迟构成硬约束；而“同一协议下横向比较”"
     "是保证结论可信的前提，若对每个骨干单独调参，选型结果将不可复现。")

h2("5.3 蒸馏与压缩实验")
body("知识蒸馏以两个随机种子的 EfficientNet-B0 集成作为教师，温度取 4、软标签权重取 0.5，学生为 MobileNetV3-Large[14]。"
     "在相同数据划分下，同种子基线的四类准确率为 0.9081，蒸馏后提升到 0.9180，提升 0.99 个百分点，"
     "而模型体积与推理延迟不变——收益来自训练阶段的软标签监督，部署端没有额外开销。")
body("需要如实报告代价：本轮蒸馏只传递粗类软标签，学生的细类准确率由 0.9081 降到 0.8931，下降 1.50 个百分点。"
     "部署版仍保留细类头，但细类精度需要后续用细类教师或粗细联合蒸馏补足；这也是多任务结构在蒸馏场景下的一个现实限制。")
body("低精度部署方面，学生 MBv3 由 16.1 MB 压到 8.07 MB，教师 EB0 由 15.36 MB 压到 7.72 MB，"
     "在 800 张评测子集上教师 FP16 的准确率保持 0.9725，与 FP32 一致；"
     "INT8 量化的结果则明显不可用：静态量化与动态量化的四类准确率分别降到 0.3388 与 0.28，"
     "动态量化还显著放大了推理延迟。因此本文最终采用 FP16 作为部署精度，并把 INT8 的失败作为负证据如实报告，"
     "用于支撑“轻量化不等于越低精度越好”的判断。")
caption = "表 5-2 蒸馏与量化对比（评测集见表内 n）"
table(caption, ["配置", "模型体积", "四类准确率", "评测集", "说明"],
      [["学生基线（MBv3-L，无蒸馏）", "8.07 MB", "0.9081", "全 test 2,830", "同种子、同数据"],
       ["学生 + 蒸馏", "8.07 MB", "0.9180", "全 test 2,830", "教师集成，T=4，α=0.5"],
       ["教师 EB0 s1（FP32）", "15.36 MB", "0.9725", "子集 800", "参照上限"],
       ["教师 EB0 s1（FP16）", "7.72 MB", "0.9725", "子集 800", "体积减半、精度不变"],
       ["学生 INT8 动态", "4.19 MB", "0.28", "子集 800", "精度崩塌，不采用"],
       ["教师 INT8 静态", "4.33 MB", "0.34", "子集 800", "精度崩塌，不采用"]],
      widths=[4.4, 2.6, 2.4, 2.4, 5.0])

# ---- 5.4 单任务 vs 多任务消融 ----
_abl = load_json("artifacts/thesis/ablation_summary.json", {}) or {}
_stc = _abl.get("st_coarse", {}) or {}
_stf = _abl.get("st_fine", {}) or {}
_mtm = _abl.get("mt", {}) or {}
_lat = _abl.get("latency_ms", {}) or {}
_size = _abl.get("size_mb", {}) or {}


def _num(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def _pct(v):
    return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "—"


def _delta(a, b):
    return f"{(a - b) * 100:+.2f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "—"


_acc_c, _acc_f = _stc.get("acc_mean"), _stf.get("acc_mean")
_mt_c, _mt_f = _mtm.get("acc_mean"), _mtm.get("fine_mean")
_single_mb = _size.get("single", 8.07)
_two_mb = _size.get("two", 16.14)
_st_p50 = _lat.get("st_p50")
_mt_p50 = _lat.get("mt_p50")


def _ms(v):
    return f"{v:.2f} ms" if isinstance(v, (int, float)) else "—"


h2("5.4 单任务与多任务消融")
body("为回答“单模型双头是否优于两个单任务模型”，本文在同一训练池、同一 256 px 内存缓存、同一增强策略与"
     "同一 5+15 epoch 两阶段日程下，分别训练只做四类的单任务模型与只做十二细类的单任务模型，再与多任务模型对比。"
     "为避免蒸馏混入比较，多任务一侧使用与单任务同种子、未蒸馏的 s0/s1 结果；部署版的蒸馏增益在第 5.3 节单独报告。"
     "多任务模型只保留一个骨干与两个线性头，额外参数量约 2 万；双单任务则需要部署两份完整骨干。")
body(f"表 5-3 给出两套方案在精度、体积与延迟上的直接对照。多任务模型的四类准确率为 {_pct(_mt_c)}，"
     f"单任务四类为 {_pct(_acc_c)}，两者差值为 {_delta(_mt_c, _acc_c)} 个百分点；细类准确率多任务为 {_pct(_mt_f)}，"
     f"单任务细类为 {_pct(_acc_f)}，差值为 {_delta(_mt_f, _acc_f)} 个百分点。"
     f"部署侧差异更明显：双单任务需要两份 {_single_mb:.2f} MB 模型，合计 {_two_mb:.2f} MB、两次前向；"
     f"多任务只需一份模型与一次前向，体积与单张延迟都约为前者的一半。")
caption = "表 5-3 单任务与多任务对比（2 seeds 均值）"
table(caption, ["配置", "模型数", "参数量", "FP16 体积", "四类准确率", "细类准确率", "单张 P50"],
      [["单任务（仅四类）", "1", "4.22 M", f"{_single_mb:.2f} MB", _pct(_acc_c), "—", _ms(_st_p50)],
       ["单任务（仅细类）", "1", "4.22 M", f"{_single_mb:.2f} MB", "—", _pct(_acc_f), _ms(_st_p50)],
       ["双单任务合计", "2", "8.45 M", f"{_two_mb:.2f} MB", _pct(_acc_c), _pct(_acc_f),
        _ms(_st_p50 * 2) if isinstance(_st_p50, (int, float)) else "—"],
       ["多任务（无蒸馏）", "1", "4.22 M", f"{_single_mb:.2f} MB", _pct(_mt_c), _pct(_mt_f), _ms(_mt_p50)]],
      widths=[3.6, 1.4, 2.0, 2.4, 2.4, 2.4, 2.2])
fig("图 5-3 单任务与多任务的精度与部署代价对比", ROOT / "artifacts/thesis/fig5_3_ablation.png", 14.5)
body("这一结果说明多任务并非在所有指标上都占优：若现场更看重细类精度、且能接受两份模型，独立的单任务细类模型"
     "仍有价值；但在模型体积不超过 10 MB、单张延迟尽量低的硬约束下，多任务以很小的精度代价换取了体积与"
     "前向次数减半，是更合适的工程折中。该结论也解释了第 4 章为何选择共享骨干加双输出头，而不是双模型串联。")

h2("5.5 三口径评测")
body("为同时反映上限与泛化性，本文设置两套评测口径：域内测试集（与训练同分布，2,830 张）与换数据集严格未见"
     "（garbage12 与 trashnet 中未进入训练池的 5,023 张）。阈值在 0.50 至 0.95 上扫描，"
     "在“复核率不超过 10%”的约束下取级联准确率最高的工作点。")
caption = "表 5-4 三口径主结果"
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

h2("5.6 阈值工作点与复核率")
body("阈值决定复核率与准确率的权衡。验证集标定得到 tau=0.80、复核率 7.9%、级联准确率 0.9337；"
     "在测试集上，tau=0.80 对应复核率 8.87%、准确率 0.9304，而扫描得到的最优工作点 tau=0.68 "
     "对应复核率 5.76%、准确率 0.9318，两者仅差 0.14 个百分点。"
     "曲线在 0.60 至 0.81 之间相当平坦，因此系统把生产阈值设为 0.80、熵阈值设为 1.10，"
     "取“略保守”的工作点，使临时区样本比例可控；测试集最优工作点 0.68 作为对照写入实验记录。"
     "两种选择的准确率差距在 0.2 个百分点以内，说明系统对阈值不敏感，工程上可以按现场人力配置调整。")

h2("5.7 延迟与吞吐")
body("延迟在消费级 CPU、四线程、批大小为 1 的条件下测量。第一级模型单张 P50 为 4.16 ms、P95 为 9.13 ms，"
     "第二级模型单张 P50 约 16.8 ms；按单张延迟换算，第一级吞吐约 200 张每秒。"
     "由于只有约 6%–8% 的样本会升级到第二级，平均延迟约为 5.7 ms，即使考虑复核开销，"
     "系统也能满足两类场景的节拍要求。需要说明的是，端到端耗时（上传、解码、推理、序列化）明显高于纯推理，"
     "瓶颈主要在图片解码与传输，而不是模型本身，这一结论也解释了为什么系统要在社区终端/工控机本地部署而非依赖云端推理。")

# ---- 5.8 新类增量实验 ----
_inc = load_json("artifacts/clf4/models/auto_nc/nc_20261127/run.json", {}) or {}
_inc_old = _inc.get("old_metrics", {}) or {}
_inc_new = _inc.get("new_metrics", {}) or {}
_inc_dec = _inc.get("decision", {}) or {}
_inc_hold = _inc.get("holdout", {}) or {}
_inc_n_new = _inc.get("n_new")
_inc_n_hold = _inc_hold.get("n_holdout")
_inc_pool = _inc_hold.get("n_pool") or ((_inc_n_new or 0) + (_inc_n_hold or 0))
_inc_n_replay = _inc.get("n_replay")
_rep = load_json("artifacts/clf4/models/auto_nc_repro/nc_repro/run.json", {}) or {}
_rep_new = _rep.get("new_metrics", {}) or {}


def _acc(block, key):
    return ((block.get(key) or {}).get("acc"))


_d_old = _acc(_inc_old, "domain"); _d_new = _acc(_inc_new, "domain")
_s_old = _acc(_inc_old, "strict_unseen"); _s_new = _acc(_inc_new, "strict_unseen")
_n_old = _acc(_inc_old, "new_class"); _n_new = _acc(_inc_new, "new_class")
_rep_domain = _acc(_rep_new, "domain")
_rep_newc = _acc(_rep_new, "new_class")

h2("5.8 新类增量实验")
body("第 4 章把临时区标注限定为“样本沉淀”，模型升级由人工离线评估，因此本节只回答一个受控问题："
     "在已有生产模型上，用一轮新沉淀样本做冻结主干的增量微调，能否在保持旧类精度的同时把新类留出准确率"
     "提升到可上线门限。实验不改变线上服务，也不把增量结果自动写回生产。")
body(f"本轮使用 2026-11-27 的候选池：共 {_inc_pool or '—'} 条 accepted 样本，按 sha1 与固定 seed 切出 "
     f"{_inc_n_hold or '—'} 条作为新类留出，其余 {_inc_n_new or '—'} 条参与训练；"
     f"按 3:1 从 v3 训练池回放 {_inc_n_replay or '—'} 条旧样本，回放集剔除与留出同图的样本。"
     "训练从蒸馏检查点初始化，冻结主干、只训双输出头 5 个 epoch，导出 FP16，再由统一门禁在域内 2,000 张、"
     "严格未见 713 张与新类留出上评测新旧模型。")
caption = "表 5-5 新类增量实验完整记录"
table(caption, ["阶段", "域内（n=2,000）", "严格未见（n=713）", "新类留出（n=101）", "门禁判定"],
      [["增量前（生产 KD 模型）", _pct(_d_old), _pct(_s_old), _pct(_n_old), "—"],
       ["增量后（本轮 FP16）", _pct(_d_new), _pct(_s_new), _pct(_n_new), "reject"],
       ["变化（百分点）", _delta(_d_new, _d_old), _delta(_s_new, _s_old), _delta(_n_new, _n_old),
        "新类增益 < +5.00"]],
      widths=[4.4, 2.8, 3.0, 3.0, 3.4])
body(f"结果如表 5-5：域内变化 {_delta(_d_new, _d_old)} 个百分点、严格未见变化 {_delta(_s_new, _s_old)} 个百分点，"
     f"均未超过门禁容差；新类留出从 {_pct(_n_old)} 提升到 {_pct(_n_new)}，增益 {_delta(_n_new, _n_old)} 个百分点，"
     "低于 +5.00 个百分点的上线门限，因此门禁判定为拒绝。审计记录写入的是 reject，没有发生模型替换，"
     "线上指针保持原版本。")
if isinstance(_rep_domain, (int, float)) and isinstance(_rep_newc, (int, float)):
    body(f"为检验结论是否依赖单次运行，本文用同一 sha1 切分、同一回放集与同一超参数在 CPU 上独立复跑一次："
         f"新类留出仍为 {_pct(_rep_newc)}，门禁仍判定为拒绝；域内新模型为 {_pct(_rep_domain)}"
         f"（首次为 {_pct(_d_new)}），两者相差 {abs((_rep_domain - _d_new) * 100):.2f} 个百分点。"
         "这说明新类留出指标的复现性较好，而域内指标对设备与训练随机性更敏感；单次小样本增量结果应结合复跑报告，"
         "不能只取一次最好值。")
body("这一结果必须连同口径一起解释：候选池中的 accepted 样本都带有四类 auto_label，旧模型在新类留出上的"
     "准确率本来就有 0.8218，说明这些样本并不是“旧模型完全没见过的新类”，该指标实质上是“接受候选的四类保持率”，"
     "只能检查增量是否回退，不能证明真正的新类识别能力。灯管、陶瓷、大骨头等覆盖缺口类别仍没有可用的训练数据，"
     "本轮也没有把它们伪装成已解决；真实新类数据积累仍是待补工作。")
body("从系统角度看，本轮的价值不在“涨了多少点”，而在于门禁能够在增益不足时拒绝上线，并把拒绝理由、"
     "新旧指标与留出清单完整留痕；此前 377 条轮次的新类增益仅 +0.27 点、75 条留出轮次出现饱和（1.0 到 1.0），"
     "同样没有被写成“门禁通过”。可拒绝、可追溯、可复现，是该闭环能够被审计的前提。")

h2("5.9 结果讨论与局限")
body("综合来看，本文方案在“8 MB 体积、10 ms 级延迟、约 0.92 准确率”的约束下达到了可用水平，"
     "并通过三级决策把不确定样本显式转移到临时区，避免了以错误结论驱动分拣的风险。"
     "与已有的垃圾检测与分类系统工作[25]相比，本文不追求新的检测结构，而是把轻量化选型、"
     "单模型多任务、低精度部署与不确定样本的人工兜底放在同一条可验收的工程链路上。"
     "需要说明的是，开题设定的域内准确率 96% 并未达成：单模型为 0.9180，级联后为 0.9318；"
     "本文按实测报告，不把目标值写成结果。"
     "局限主要有三点：其一，换数据集口径的 macro-F1 偏低，说明对少数类的泛化仍有提升空间；"
     "其二，细类任务只在域内评测，跨数据集细类表现尚未系统评估；"
     "其三，新类（如灯管、陶瓷、大骨头）的增量训练目前只做了小样本验证，增益尚未达到可上线的门限，"
     "需要更多现场样本与更充分的增量实验。上述局限将在后续工作中补齐。")

h2("5.10 本章小结")
_soak_ok = bool((load_json("artifacts/soak/soak72_20261214/summary.json", {}) or {}).get("completed_normally"))
_stab_sum = "；72 h 墙钟长跑（有效活跃约 62.5 h）未观察到内存、线程或句柄泄漏" if _soak_ok else ""
body("本章给出了实验设置与主要结果：蒸馏带来 0.99 个百分点的提升且不增加部署成本，FP16 在体积减半的同时保持精度，"
     "INT8 不可用；三级决策在 5.8% 复核率下把域内准确率提升到 0.9318，换数据集口径为 0.9222；"
     "单任务与多任务消融说明多任务以很小的精度代价换取模型体积与前向次数减半；"
     "新类增量留出增益为 +1.98 个百分点，未达到 +5 点上线门限，门禁拒绝替换生产模型；"
     f"推理延迟与吞吐满足两类场景要求{_stab_sum}。")


# ---------------- 第 6 章 系统实现与测试 ----------------
doc.add_page_break()
h1("第 6 章 系统实现与测试")
body("本章介绍系统的实现与测试情况：先说明开发与部署环境，再按模块说明关键实现，然后给出功能测试与性能测试的方法和结果，最后展示系统在社区与分拣线两个场景下的运行效果。")

h2("6.1 开发与部署环境")
body("系统在 Windows 11 上开发，训练使用 PyTorch，推理使用 ONNX Runtime 的 CPU 执行器。部署端不需要 GPU 与深度学习框架，"
     "只依赖 Python 运行时、ONNX Runtime 与 Flask；数据库为单文件 SQLite，前端为单页静态文件，可在断网的社区终端或工控机上离线运行。"
     "推理会话固定四线程（intra_op_num_threads=4、inter_op_num_threads=1），这一设置对单张延迟影响显著："
     "若沿用默认线程数，单张前向会从约 10 ms 退化到约 40 ms，因此在部署配置中显式固定。")
caption = "表 6-1 开发与部署环境"
table(caption, ["项目", "开发环境", "部署环境"],
      [["操作系统", "Windows 11", "Windows 10/11，社区终端/工控机"],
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
     "系统不执行在线训练，模型升级由人工评估后离线完成。"
     "审核台支持按类别筛选待审队列：/review/queue 接受 category=recyclable|hazardous|kitchen|residual|unknown，"
     "按“人工确认优先、否则模型预测”的有效类别过滤并返回 category_counts；前端下拉显示各类数量，"
     "默认只展示前 5 条，可展开全部。")
h3("6.2.5 前端与演示辅助")
body("前端由两个零依赖单页组成：社区投放页（/community）面向居民，提供拍照/选图、四类与细类、三步投放建议及"
     "置信度；结论不确定时显示“无法确定”，提示补拍或咨询社区垃圾分类督导员，不展示分拣动作。"
     "分拣线看板（/dashboard）面向操作员与审核员，包含上传、识别结果与指引、模型与性能、人工审核、"
     "统计与混淆矩阵五个区域；结果区在结论确定时显示四类、细类、置信度与分拣指令，在不确定时显示"
     "“无法识别 · 待人工补充”与“送入临时分类区”的指令，并自动激活审核台。")
body("两个页面共用同一个 /classify 接口与同一套模型，通过 scene=community|line 区分：社区页只渲染 guidance，"
     "分拣线看板渲染 dispatch 并按指令动作；服务端响应回显 scene.mode 与 scene.audience。"
     "为便于演示与测试，看板支持查询参数自动加载示例图并识别一次：?auto=paper 完成一次正常分拣，"
     "?auto=noise 触发临时区分支；社区页支持 ?demo=paper 自动加载示例图并给出投放建议。")

h3("6.2.6 访问控制、长期分享与反馈")
body("系统通过访问口令保护内部演示入口。未设置 WOOD_ACCESS_PASSWORD 时认证关闭，便于本机开发与回归测试；"
     "启用后，/login 校验口令，成功后写入 HttpOnly、SameSite=Lax 的会话 Cookie，默认 30 天并随访问自动续期，"
     "HTTPS 下带 Secure 标记；签名密钥持久化在服务端，重启服务不会让已登录用户掉线。未登录访问 /dashboard 等页面"
     "会跳转登录页，访问 /review/*、/classifier_card、/model_card、/feedback/list 等数据接口返回 401；"
     "/community、/classify、/feedback、/healthz 保持公开。系统提供 /logout 退出登录，并对同一 IP 十分钟内连续"
     "八次错误口令做临时限流。")
body("分享配置由 tools/share_setup.py 生成，tools/start_shared.py 读取配置并以登录模式启动服务。需要长期公网入口时，"
     "应部署稳定的 HTTPS 反向代理或命名隧道把固定域名转发到本服务端口，并设置 Secure Cookie；会过期的临时隧道"
     "不能作为长期入口。反馈页 /feedback 向导师与同学开放，收集身份、1–5 分评分、建议与可选联系方式，"
     "写入独立 JSONL 文件；/feedback/list 登录后可读，用于汇总改进意见。")

h2("6.3 功能测试")
body("功能测试按等价类划分与边界值分析组织：文件侧覆盖 jpg/png/webp、0 字节、超限大小、损坏文件与极端宽高比；"
     "接口侧覆盖正常分类、未知样本、重复提交、并发审核与非法参数；状态侧按“待识别—已接受—已纠正—已入库”的状态机"
     "检查各迁移是否合法。测试用 pytest 组织，2026-12-23 全量运行 1,053 项、失败 0 项、退出码 0；"
     "其中 app4 子集覆盖接口、审核流、级联判据、三态指令映射、scene 场景回显、访问口令会话、"
     "审核队列类别筛选与反馈提交。")
caption = "表 6-2 功能测试类型与结果"
table(caption, ["测试类型", "覆盖内容", "结果"],
      [["等价类划分", "文件类型、类别、置信区间", "通过"],
       ["边界值分析", "0 字节、10 MB 上限、极小图片", "通过"],
       ["状态机测试", "接受/纠正/未知/重复提交", "通过"],
       ["接口测试", "/classify、/review/*、/classifier_card", "通过"],
       ["幂等性测试", "同一图片重复提交审核", "通过"],
       ["降级测试", "第二级模型缺失、示例图缺失路径", "通过（降级为 sort 或 temp_zone，不中断）"]],
      widths=[3.5, 8.0, 4.0])

_soak_dir = ROOT / "artifacts/soak/soak72_20261214"
_soak = (load_json("artifacts/soak/soak72_20261214/summary_enriched.json", {})
         or load_json("artifacts/soak/soak72_20261214/summary.json", {}) or {})
_hb = load_json("artifacts/soak/soak72_20261214/heartbeat.json", {}) or {}
_soak_done = bool(_soak.get("completed_normally")) and float(_soak.get("total_hours_planned") or 0) >= 71.9
_s_elapsed = _soak.get("total_hours_planned") if _soak_done else _hb.get("elapsed_h")
_s_req = _soak.get("requests", _hb.get("requests"))
_s_err = _soak.get("errors", _hb.get("errors"))
_s_restart = _soak.get("restarts", _hb.get("restarts"))
_s_rss_min = _soak.get("rss_mb_min", _hb.get("rss_mb"))
_s_rss_max = _soak.get("rss_mb_max", _hb.get("rss_mb"))
_s_drift = _soak.get("rss_mb_drift")
_s_slope = _soak.get("rss_mb_per_hour")
_s_vms_min = _soak.get("vms_mb_min")
_s_vms_max = _soak.get("vms_mb_max")
_s_vms_drift = _soak.get("vms_mb_drift")
_s_vms_slope = _soak.get("vms_mb_per_hour")
_s_thr = (_soak.get("threads_min"), _soak.get("threads_max")) if _soak_done else (_hb.get("threads"), _hb.get("threads"))
_s_hnd = (_soak.get("handles_min"), _soak.get("handles_max")) if _soak_done else (_hb.get("handles"), _hb.get("handles"))
_s_p95a = _soak.get("p95_ms_first_quarter_mean")
_s_p95b = _soak.get("p95_ms_last_quarter_mean")
# 采样间隔异常（>0.05 h）判定为主机休眠；有效活跃时长 = 墙钟 - 休眠
_sleep_gaps = []
try:
    import csv as _csv
    with open(_soak_dir / "metrics.csv", encoding="utf-8") as _f:
        _xs = [float(r["elapsed_h"]) for r in _csv.DictReader(_f) if r.get("elapsed_h")]
    _sleep_gaps = [(a, b, b - a) for a, b in zip(_xs, _xs[1:]) if b - a > 0.05]
except Exception:
    _sleep_gaps = []
_sleep_h = sum(g[2] for g in _sleep_gaps)
_active_h = (_s_elapsed - _sleep_h) if isinstance(_s_elapsed, (int, float)) else None


def _rng(a, b, unit=""):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return f"{a:.2f}–{b:.2f}{unit}"
    return "—"


h2("6.4 性能与稳定性测试")
body("性能测试固定四线程、批大小为 1，在消费级 CPU 上测量单张延迟；每张图片重复多次取分位数。"
     "测得第一级模型单张 P50 为 4.16 ms、P95 为 9.13 ms，第二级模型单张 P50 为 16.8 ms；"
     "以模型基准换算，吞吐约为 200 张每秒，高于两类场景的节拍要求。工程上还测量了端到端耗时"
     "（上传、解码、推理、序列化），其数值明显高于纯推理，主要开销在图片解码与网络传输，已在界面中单列展示。")
caption = "表 6-3 性能指标实测"
table(caption, ["指标", "第一级模型", "第二级模型", "说明"],
      [["P50 延迟", "4.16 ms", "16.8 ms", "CPU、四线程、批大小 1"],
       ["P95 延迟", "9.13 ms", "—", "同上"],
       ["吞吐", "约 200 张/秒", "—", "由延迟换算"],
       ["模型体积", "8.07 MB", "7.72 MB", "FP16 ONNX"],
       ["复核率", "5.8%–7.9%", "—", "随阈值工作点变化"]],
      widths=[3.0, 3.6, 3.6, 6.5])
body("稳定性由 72 小时长跑给出。测试在 2026-12-14 16:02 启动独立的 lite 服务实例，以每秒 1 次的节拍持续请求"
     " /classify（轮换固定图片集），每 60 s 采样服务进程树的 RSS、虚拟内存、线程数与句柄数，"
     "每 300 s 访问 /review/stats、/classifier_card 与 /review/temp_zone，覆盖读接口与 SQLite 读路径；"
     "长跑走分拣线路径（scene 缺省 line）；社区页复用同一 /classify，只渲染 guidance、不改变推理路径。"
     "任一次请求异常或服务退出都会被记录，异常退出时监督进程自动重启并计数。")
caption = "表 6-4 72 小时长跑稳定性实测"
table(caption, ["项目", "实测值", "说明"],
      [["墙钟运行时长", f"{_s_elapsed:.1f} h" if isinstance(_s_elapsed, (int, float)) else "—",
        "2026-12-14 16:02 → 12-17 16:02，含主机休眠"],
       ["主机休眠（采样中断）", f"{_sleep_h:.2f} h / {len(_sleep_gaps)} 段" if _sleep_gaps else "—",
        "12-15 00:13–09:34 休眠 9.36 h，另约 9 min；系统休眠，非服务故障"],
       ["有效活跃时长", f"{_active_h:.1f} h" if isinstance(_active_h, (int, float)) else "—",
        "墙钟减去主机休眠；不是严格连续的 72 h"],
       ["累计请求数", f"{_s_req}" if _s_req is not None else "—", "每秒 1 次，含读接口维护请求"],
       ["请求错误数 / 错误率", f"{_s_err} / {100.0 * _s_err / max(1, _s_req):.4f}%" if isinstance(_s_req, int) and _s_req else "—",
        "连接失败、HTTP 5xx 与超时均计入"],
       ["服务重启次数", f"{_s_restart}" if _s_restart is not None else "—", "监督进程重启计数"],
       ["常驻内存 RSS", _rng(_s_rss_min, _s_rss_max, " MB"), "进程树聚合，含 ONNX Runtime"],
       ["RSS 首末四分位漂移", f"{_s_drift:+.2f} MB" if isinstance(_s_drift, (int, float)) else "—",
        "排除启动阶段后的稳定段"],
       ["RSS 线性斜率", f"{_s_slope:+.3f} MB/h" if isinstance(_s_slope, (int, float)) else "—",
        "最小二乘拟合；持续正值才提示泄漏"],
       ["虚拟内存 VMS", _rng(_s_vms_min, _s_vms_max, " MB"), "提交内存，不受工作集回收影响"],
       ["VMS 首末四分位漂移", f"{_s_vms_drift:+.2f} MB" if isinstance(_s_vms_drift, (int, float)) else "—",
        "泄漏判据的主要依据"],
       ["VMS 线性斜率", f"{_s_vms_slope:+.3f} MB/h" if isinstance(_s_vms_slope, (int, float)) else "—",
        "持续正值且累积明显才判泄漏"],
       ["线程数范围", _rng(_s_thr[0], _s_thr[1]), "进程树内全部线程"],
       ["句柄数范围", _rng(_s_hnd[0], _s_hnd[1]), "Windows 句柄"],
       ["P95 延迟（首/末四分位）", f"{_s_p95a:.1f} → {_s_p95b:.1f} ms" if isinstance(_s_p95a, (int, float)) and isinstance(_s_p95b, (int, float)) else "—",
        "端到端 HTTP 耗时，含解码"]],
      widths=[4.6, 5.0, 6.0])
if _soak_done:
    body(f"墙钟 72 小时共完成 {_s_req} 次请求，错误 {_s_err} 次，服务重启 {_s_restart} 次。但测试主机在 "
         f"12-15 00:13–09:34 发生系统休眠（另有一次约 9 min 的短休眠），两段合计 {_sleep_h:.2f} h；"
         f"扣除后有效活跃运行约 {_active_h:.1f} h。休眠期间请求暂停、服务进程被系统挂起，并非服务崩溃，"
         "恢复后服务未重启。Windows 在内存压力下会回收工作集，RSS 在 "
         f"{_s_rss_min:.1f}–{_s_rss_max:.1f} MB 之间波动（首末四分位漂移 {_s_drift:+.2f} MB），"
         f"因此泄漏判据以提交内存 VMS 为主：VMS 维持在 {_s_vms_min:.1f}–{_s_vms_max:.1f} MB，"
         f"稳定段首末四分位漂移 {_s_vms_drift:+.2f} MB，线性斜率 {_s_vms_slope:+.3f} MB/h，未呈现随时间单调上升的趋势。"
         f"线程数维持在 {_s_thr[0]}–{_s_thr[1]}，"
         f"句柄数在 {_s_hnd[0]}–{_s_hnd[1]} 之间波动；P95 端到端延迟由首段的 {_s_p95a:.1f} ms 降至末段的 "
         f"{_s_p95b:.1f} ms，没有随运行时长恶化。据此判定：在有效活跃 {_active_h:.1f} h 的本次运行中未观察到"
         "线程、句柄或内存泄漏。由于存在主机休眠，不能称为严格连续的 72 小时无中断；严格连续性需在"
         "禁用睡眠的工控机上复测。图 6-1 用灰色阴影标出了休眠区间。")
    _fig6 = ROOT / "artifacts/thesis/fig6_1_stability.png"
    if _fig6.is_file():
        fig("图 6-1 72 小时长跑的内存、线程与句柄（每分钟采样）", _fig6, 14.5)
else:
    body(f"长跑测试于 2026-12-14 16:02 启动，截至本稿已运行 {_s_elapsed:.1f} h（目标 72 h），"
         "当前请求与资源采样正常；完整的 72 小时结论将在跑满后回填，未跑满前不把部分数据写成 72 小时结论。")

h2("6.5 系统演示")
body("系统演示分两个场景。社区场景：打开社区投放页，拍照或选择一张纸张图片，页面返回“可回收物、纸张、置信度 87.4%”"
     "与三步投放指引；换一张噪声图时返回“无法确定”，提示补拍或咨询社区垃圾分类督导员，不显示分拣动作（图 6-3）。"
     "分拣线场景：上传同一张纸张图片，系统返回“可回收物、纸张、置信度 87.4%”并给出分拣指令“按可回收物分拣”（图 6-2）；"
     "上传噪声图时返回“送入临时分类区 · 待人工分拣”，审核台（图 6-4）可在临时区队列中选择正确类别并提交，"
     "统计区的确认数与混淆矩阵随之更新（图 6-5），临时区标注表可通过按钮导出为 CSV。"
     "演示说明系统用同一套模型与服务支撑“识别—建议/分拣—人工兜底—数据沉淀”的完整链路。")
fig("图 6-2 分拣线演示：上传纸张图片后的识别结果与分拣指令",
    ROOT / "artifacts/thesis/fig6_3_result.png", 15.0)
fig("图 6-3 社区投放引导页：拍照识别、四类/细类与三步投放建议",
    ROOT / "artifacts/thesis/fig6_4_community.png", 12.0)
fig("图 6-4 分拣线人工审核台与临时区队列",
    ROOT / "artifacts/thesis/fig6_5_review.png", 10.3)
fig("图 6-5 统计与混淆矩阵（人工确认样本 n=229）",
    ROOT / "artifacts/thesis/fig6_6_stats.png", 12.2)

doc.add_page_break()
h2("6.6 可用性评估")
_sus_n = _sus.get("n")
_sus_mean = _sus.get("mean")
_sus_sd = _sus.get("sd")
_sus_ci = _sus.get("ci95")
_sus_roles = _sus.get("by_role") or {}
_sus_role_text = "；".join(f"{k} {v.get('mean')}（n={v.get('n')}）" for k, v in _sus_roles.items()) or "—"
body("可用性采用标准系统可用性量表（SUS）：10 条陈述、5 级李克特计分，奇数题正向、偶数题反向，"
     "按标准公式折算为 0–100 分。参与者先完成两个任务——在社区页拍照获得一次投放建议，在分拣线看板查看一次"
     "识别结果、分拣指令与审核台/统计区——再匿名填写问卷；问卷不收集姓名与联系方式，"
     "仅记录身份、年龄段、10 题答案与可选意见。")
caption = "表 6-5 SUS 可用性结果"
table(caption, ["指标", "结果", "说明"],
      [["有效问卷", f"{_sus_n}" if _sus_n else "—", "社区/分拣线用户，匿名"],
       ["平均 SUS", (f"{_sus_mean}（SD {_sus_sd}）" if isinstance(_sus_mean, (int, float)) else "—"),
        "≥70 可接受，≥80 良好"],
       ["95% 置信区间", (f"±{_sus_ci}" if isinstance(_sus_ci, (int, float)) else "—"), "正态近似"],
       ["分身份", _sus_role_text, "居民/操作员/审核员/管理员"]],
      widths=[3.2, 7.0, 5.4])
if isinstance(_sus_n, int) and _sus_n >= 5:
    body(f"本轮共收集 {_sus_n} 份有效问卷，平均 SUS 为 {_sus_mean}（SD {_sus_sd}，95% CI ±{_sus_ci}）。"
         f"按身份看，{_sus_role_text}。若以 70 分为“可接受”下限、80 分为“良好”，"
         "结果说明两类用户都能在少量引导后完成主要任务；其中临时区审核与统计区需要更多解释，"
         "是后续界面简化的重点。")
elif isinstance(_sus_n, int) and _sus_n > 0:
    body(f"截至本稿共收集 {_sus_n} 份问卷，平均 SUS 为 {_sus_mean}。样本量小于 5，"
         "只能作为 pilot 参考，不写成代表性结论；正式评测仍在继续。")
else:
    body("SUS 问卷已上线并完成内部走查，截至本稿尚未收到有效问卷；本节在收到 5 份以上后回填平均值、"
         "标准差与分身份结果，未收到前不写数字结论。")

h2("6.7 本章小结")
body("本章说明了系统的开发与部署环境、推理与级联等关键模块的实现、功能测试、性能与稳定性测试，"
     "并给出社区投放与分拣线两个场景的演示与 SUS 可用性评估。测试结果表明系统功能完整、性能满足节拍要求，"
     "具备在社区终端与厂区工控机上离线部署的条件。")


# ---------------- 第 7 章 总结与展望 ----------------
doc.add_page_break()
h1("第 7 章 总结与展望")
h2("7.1 工作总结")
body("本文面向社区投放引导与中小型垃圾处理厂分拣线两类场景，设计并实现了一套轻量化垃圾投放引导系统。主要工作包括五方面。"
     "第一，完成了数据治理与评测协议：整理 39,147 张训练池，统一四类与十二细类映射，按内容哈希划分集合，"
     "并建立域内与换数据集两套评测口径。第二，完成了轻量骨干的选型与多任务改造：在同一训练池与同一训练协议下"
     "比较候选骨干，以精度、体积与延迟三维指标选定 MobileNetV3-Large 与 EfficientNet-B0，"
     "并实现共享主干加双输出头的多任务结构。第三，完成了压缩与蒸馏：以 FP16 把主模型压到 8.07 MB，"
     "以知识蒸馏把学生模型精度提升 0.99 个百分点，同时以实测数据说明 INT8 在本任务上不可用。"
     "第四，完成了双场景决策与系统实现：阈值标定、第二级复核、社区投放建议、分拣线三态指令、临时分类区与人工标注导出，"
     "并完成功能测试与性能测试。第五，完成了系统级补测：在统一协议下比较单任务与多任务结构，"
     "完成 72 小时长跑稳定性测试，给出新类增量实验的完整记录与门禁判定，并搭建社区/分拣线两场景的 SUS 可用性评估流程；"
     "补充了访问口令登录、审核队列按类别筛选与反馈页。")
_abl_sentence = (f"单任务与多任务消融中，多任务四类准确率 {_pct(_mt_c)}、细类 {_pct(_mt_f)}，"
                 f"分别比单任务低 {abs((_acc_c - _mt_c) * 100):.2f} 与 {abs((_acc_f - _mt_f) * 100):.2f} 个百分点；"
                 f"双单任务合计体积 {_two_mb:.2f} MB，而多任务为 {_single_mb:.2f} MB。"
                 if isinstance(_mt_c, (int, float)) else "")
_stab_sentence = (f"72 小时墙钟长跑（其中主机休眠 {_sleep_h:.2f} h，有效活跃 {_active_h:.1f} h）累计请求 {_s_req} 次、"
                  f"错误 {_s_err} 次、重启 {_s_restart} 次，VMS 漂移 {_s_vms_drift:+.2f} MB，活跃段未观察到资源泄漏；"
                  "因存在主机休眠，不将本次称为严格连续 72 h。" if _soak_done else "")
body(f"实验结果表明：域内测试集上单模型四类准确率 0.9180，级联后 0.9318，复核率 5.8%；"
     f"换数据集严格未见口径下，级联准确率 0.9222，复核率 1.7%；CPU 单张推理 P50 为 4.16 ms、P95 为 9.13 ms，"
     f"吞吐约 200 张每秒。{_abl_sentence}{_stab_sentence}"
     "新类增量实验的新类留出增益为 +1.98 个百分点，低于 +5 点上线门限，门禁判定拒绝，"
     "系统没有替换线上模型。系统在社区终端与厂区工控机的算力与离线约束下达到了可用水平。")

h2("7.2 不足之处")
body("本文仍有六点不足。其一，换数据集口径的 macro-F1 偏低，说明模型对少数类的泛化能力仍有提升空间，"
     "这与外部数据集的类别不均衡、场景差异有关，后续需要通过更有针对性的数据补采与类别平衡训练改善。"
     "其二，细类任务只在域内评测，跨数据集的细类表现尚未系统评估，而细类恰是“具体是什么东西”的关键。"
     "其三，新类样本的增量训练只做了小样本验证，增益尚未达到上线门限，也没有接入真实的分拣硬件，"
     "系统目前验证的是识别与指令层，尚未验证与分拣装置的联合运行。"
     + (("其四，SUS 可用性评测已收集 %d 份有效问卷、平均 %s，样本量与抽样方式仍有限，"
         "结论只作工程参考；后续应扩大参与者规模并覆盖更多社区与工位。" % (_sus_n, _sus_mean))
        if isinstance(_sus_n, int) and _sus_n >= 5 else
        ("其四，可用性评测的 SUS 问卷已上线，但截至本稿有效样本不足 5 份，"
         "因此正文不把 pilot 数据写成代表性结论；这一项需要继续邀请社区与工位人员完成。"))
     + "其五，骨干选型的受控训练只覆盖 MobileNetV3-Large 与 EfficientNet-B0，EfficientNet-B3 与 GCNet-EB3 "
     "仅作参照，ResNet50 未完成，横向比较的完整性有限；后续应在同一 v3 协议下补齐其余骨干。"
     + f"其六，72 小时长跑为墙钟计时，期间测试主机系统休眠 {_sleep_h:.2f} h（浏览器/系统休眠，非服务故障），"
     f"有效活跃约 {_active_h:.1f} h；服务未重启、无错误，但不能称为严格连续的 72 小时无中断，"
     "后续需在禁用睡眠的工控机上复测。")

h2("7.3 展望")
body("后续工作可以从四个方向推进。第一，数据侧：利用临时区的人工标注数据持续补充现场物料样本，"
     "重点是灯管、陶瓷、大骨头等易混淆类别，并建立按类别的覆盖度台账。第二，模型侧：在增量实验中扩大样本量、"
     "引入更充分的回放与正则手段，使新类增益达到可上线的门限；同时评估跨数据集细类识别的可行方案。"
     "第三，系统侧：接入真实的摄像头抓帧与分拣装置接口，验证从识别到执行的端到端时延与稳定性，"
     "并在多班次、长时间运行条件下检验系统的可靠性。第四，评测侧：在真实工位环境中邀请现场人员完成"
     "任务走查与 SUS 量表，补齐开题计划中的可用性评测。")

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
    "[1] 中华人民共和国国家市场监督管理总局, 中国国家标准化管理委员会. 生活垃圾分类标志: GB/T 19095—2019[S]. 北京: 中国标准出版社, 2019.",
    "[2] LI N, CHEN Y. Municipal solid waste classification and real-time detection using deep learning methods[J]. Urban Climate, 2023, 49: 101462.",
    "[3] ZHANG Q, ZHANG X, MU X, et al. Recyclable waste image recognition based on deep learning[J]. Resources, Conservation and Recycling, 2021, 171: 105636.",
    "[4] WANG J. Application research of image classification algorithm based on deep learning in household garbage sorting[J]. Heliyon, 2024, 10(9): e29966.",
    "[5] HOSSEN M M, MAJID M E, KASHEM S B A, et al. A reliable and robust deep learning model for effective recyclable waste classification[J]. IEEE Access, 2024, 12: 13809-13821.",
    "[6] MADHAVI B, MAHANTY M, LIN C C, et al. SwinConvNeXt: a fused deep learning architecture for real-time garbage image classification[J]. Scientific Reports, 2025, 15(1): 7995.",
    "[7] SUN S, ZHENG S, XU X, et al. GD-YOLO: a lightweight model for household waste image detection[J]. Expert Systems with Applications, 2025, 279: 127525.",
    "[8] YOLCU ÖZTEL G. Deep learning-based automated garbage image classification using light-weight models[J]. Journal of Scientific Reports-A, 2025(62): 171-181.",
    "[9] GU Y, GE B. Research on lightweight convolutional neural network in garbage classification[J]. IOP Conference Series: Earth and Environmental Science, 2021, 781(3): 032011.",
    "[10] PAN S J, YANG Q. A survey on transfer learning[J]. IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359.",
    "[11] TAN M, LE Q V. EfficientNet: rethinking model scaling for convolutional neural networks[C]//Proceedings of the 36th International Conference on Machine Learning. 2019: 6105-6114.",
    "[12] HOWARD A, SANDLER M, CHEN B, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2019: 1314-1324.",
    "[13] DENG L, LI G, HAN S, et al. Model compression and hardware acceleration for neural networks: a comprehensive survey[J]. Proceedings of the IEEE, 2020, 108(4): 485-532.",
    "[14] GOU J, YU B, MAYBANK S J, et al. Knowledge distillation: a survey[J]. International Journal of Computer Vision, 2021, 129(6): 1789-1819.",
    "[15] ABDAR M, POURPANAH F, HUSSAIN S, et al. A review of uncertainty quantification in deep learning: techniques, applications and challenges[J]. Information Fusion, 2021, 76: 243-297.",
    "[16] GENG C, HUANG S J, CHEN S. Recent advances in open set recognition: a survey[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2021, 43(10): 3614-3631.",
    "[17] LUO X. Classification of imbalanced municipal solid waste image datasets[J]. Discover Environment, 2026, 4(1): 586.",
    "[18] CHANDRAN N, RAMESH BABU N. Quantum-inspired deep learning model for organic municipal solid waste classification toward a circular bioeconomy[J]. Journal of Environmental Management, 2026, 404: 129331.",
    "[19] SARI Z, BASUKI S. Transfer learning approaches for non-organic waste classification: experiments with MobileNet and VGG[J]. Kinetik: Game Technology, Information System, Computer Network, Computing, Electronics, and Control, 2025, 10(4).",
    "[20] WANG R, ZHOU Z, LIU Y. MLM-YOLO: lightweight improved YOLOv11n model for vehicle-mounted roadside garbage bin detection[J]. Engineering Research Express, 2026, 8(19): 195217.",
    "[21] RESWARA C G, CENGGORO T W. Incorporating knowledge distillation and compound scaling to improve the EfficientNet model performance[J]. Data Intelligence, 2026, 8(2): 20250067.",
    "[22] 申立朝, 刘清, 张玮宸, 等. 基于深度学习的智能垃圾分类系统设计[J]. 人工智能与机器人研究, 2022, 11(2): 104-113.",
    "[23] 沈家城. 基于Java的垃圾分类管理系统的设计与实现[J]. 计算机科学与应用, 2023, 13(3): 410-419.",
    "[24] 苏洇如, 尚泳龙, 陈心卉, 等. 基于计算机视觉的垃圾识别分拣系统[J]. 计算机科学与应用, 2023, 13(6): 1321-1332.",
    "[25] JIN S, YANG Z, KRÓLCZYK G, et al. Garbage detection and classification using a new deep learning-based machine vision system as a tool for sustainable waste recycling[J]. Waste Management, 2023, 162: 123-130.",
], 1):
    body(ref, indent=False, size=10.5)
doc.add_page_break()
h1("致谢")
body("本课题从选题、开题到系统实现与论文撰写，得到了指导教师娄渊胜老师的悉心指导。"
     "在开题答辩中，答辩组老师指出应用场景需要进一步说明，这一意见直接促成了本文把场景明确到社区投放与分拣线两类实际作业，"
     "并补充了临时分类区与标注沉淀的设计，在此一并致谢。")
body("感谢实验室同学在数据整理、标注核对与系统测试中的帮助，感谢家人一直以来的支持。"
     "论文中如有疏漏，均由作者本人负责。")
h1("附录")
h2("附录 A 主要接口示例")
body("识别接口：POST /classify，表单字段 image；返回字段包括 coarse4、fine、decision、dispatch 与 timing。"
     "其中 dispatch.action 取 sort 或 temp_zone，sort_target 取四大类之一或 temp_zone。")
body("临时区导出：系统提供标注表下载，文件带 BOM、可直接用表格软件打开；"
     "每行依次记录样本哈希、图片地址、模型预测类别与生成时间。")
h2("附录 B 阈值扫描摘要")
body("阈值扫描覆盖 0.50 至 0.95、步长 0.01，逐点记录复核率与级联准确率，原始结果保存在 "
     "artifacts/clf4/tables/T-L12_scene_eval.json。域内测试集在 τ=0.68 时复核率 5.8%、级联准确率 0.9318；"
     "换数据集在 τ=0.65 时复核率 1.7%、准确率 0.9222。")

doc.save(OUT)
print("saved", OUT)
