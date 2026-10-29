# -*- coding: utf-8 -*-
"""build_proposal_docx - 生成《本科毕业设计（论文）开题报告》Word 文档。

严格按学院《计算机学院毕业论文（各过程文档参考标准（2027届）》的开题报告结构：
  年级/完成形式/选题方式/计划起始时间
  一、研究目的、意义（价值）及相关领域研究现状
     （一）选题背景与意义  1.选题背景 2.研究意义
     （二）国内外研究现状  1.国外研究现状 2.国内研究现状
  二、拟研究的主要问题（列提纲）、新颖性及拟采用的研究方法
     （一）拟研究的主要问题 （二）新颖性 （三）拟采用的研究方法及主要技术
  三、主要参考文献
  四、整体进度安排
"""

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = r"D:\wood\开题报告_轻量化迁移学习驱动的垃圾投放引导系统.docx"

BODY_FONT = "宋体"
HEAD_FONT = "黑体"


def set_run_font(run, name, size, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")


def para(doc, text, size=12, bold=False, font=BODY_FONT, align=None, indent=True,
         space_before=0, space_after=0, line=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    set_run_font(r, font, size, bold)
    return p


def h1(doc, text):
    return para(doc, text, size=14, bold=True, font=HEAD_FONT, indent=False,
                space_before=12, space_after=6, line=1.5)


def h2(doc, text):
    return para(doc, text, size=12, bold=True, font=HEAD_FONT, indent=False,
                space_before=6, space_after=3, line=1.5)


def h3(doc, text):
    return para(doc, text, size=12, bold=True, font=BODY_FONT, indent=False,
                space_before=3, space_after=0, line=1.5)


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.6)

    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    # ---------------- 标题 + 基本信息表 ----------------
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.space_after = Pt(12)
    set_run_font(t.add_run("本科毕业设计（论文）开题报告"), HEAD_FONT, 22, True)

    info = [
        ("论文题目", "轻量化迁移学习驱动的垃圾投放引导系统研究与实现"),
        ("年级", "2023 级"),
        ("完成形式", "毕业论文"),
        ("选题方式", "师生双选"),
        ("计划起始时间", "2026 年 9 月 1 日 — 2027 年 5 月 20 日"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.columns[0].width = Cm(3.6)
    table.columns[1].width = Cm(11.6)
    for i, (k, v) in enumerate(info):
        c0, c1 = table.rows[i].cells
        c0.width, c1.width = Cm(3.6), Cm(11.6)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p0.add_run(k), BODY_FONT, 12, True)
        p1 = c1.paragraphs[0]
        set_run_font(p1.add_run(v), BODY_FONT, 12, False)

    # ---------------- 一、研究目的、意义及相关领域研究现状 ----------------
    h1(doc, "一、研究目的、意义（价值）及相关领域研究现状")
    h2(doc, "（一）选题背景与意义")
    h3(doc, "1．选题背景")
    para(doc, "随着《生活垃圾分类标志》（GB/T 19095—2019）的实施，我国生活垃圾统一划分为可回收物、有害垃圾、厨余垃圾和其他垃圾四大类[1]。分类标准已经明确，但“最后一公里”的投放环节仍高度依赖居民自觉：同一件物品在不同城市、不同社区的口径存在差异，居民对“奶茶杯”“沾油纸盒”“大骨头”等边界物品的判断准确率并不高；依靠督导员现场纠正则人力成本高、难以全天候覆盖。因此，能否用一台普通手机或一台低成本的边缘设备，在离线条件下快速判断“这是什么垃圾、该投哪个桶”，并把模型没有把握的情况交给人来确认，是一个有现实价值的工程问题。")
    para(doc, "从技术条件看，深度学习已经成为垃圾图像识别的主流方法，国内外学者在公开数据集上不断刷新分类与检测精度[2-3]。但这些工作大多追求精度指标，模型参数量与计算量偏大，通常需要 GPU 或服务器推理；而实际投放场景的算力预算往往只有普通 CPU，甚至是树莓派一类的边缘设备。另一方面，迁移学习使得在有限标注数据上微调 ImageNet 预训练骨干成为可行路径，EfficientNet、MobileNetV3 等轻量骨干也在移动端得到验证。这为“用轻量模型 + 迁移学习做可部署的垃圾识别”提供了技术基础。")
    para(doc, "现有垃圾识别系统类工作则呈现另一种偏向：一类侧重算法改进与数据集指标[4-6]，一类侧重管理系统的功能实现，二者之间缺少一条完整的工程链路——即在同一个训练池上完成“骨干选型—多任务识别—模型压缩—CPU 部署—人工审核闭环—系统级评测”的全过程，并用可复现的体积、延迟、准确率数据说明这是一套能够落地的系统。本课题正是针对这一空白提出的。")

    h3(doc, "2．研究意义")
    para(doc, "（1）实践意义。系统面向普通居民与社区管理者：居民上传一张照片即可获得四大类结论、细类名称与三步投放指引；模型没有把握时明确显示“无法识别 · 待人工补充”，由审核员补充后系统立即记住，避免“错误且自信”的误导。系统在 CPU 上离线运行，不上传隐私图片，适合在社区终端、老旧设备上部署。")
    para(doc, "（2）方法意义。本课题不追求新的网络结构，而是把“轻量化”落实为一组可验收的工程指标：主链路模型不超过 10 MB、单张 CPU 推理 P95 不超过 150 ms、域内准确率不低于 96%。围绕这组指标，形成“候选骨干对比—单模型多任务—FP16 压缩—蒸馏提精度—三级决策兜底—四维评测”的可复现方法，可为同类轻量视觉系统的选型与落地提供参考。")
    para(doc, "（3）社会意义。垃圾分类是国家政策要求，识别与引导工具可以降低误投率、减少督导人力，对提高居民参与度、推动分类习惯养成具有辅助作用。")

    h2(doc, "（二）国内外研究现状")
    h3(doc, "1．国外研究现状")
    para(doc, "在任务与数据集方面，Li 与 Chen（2023）针对城市固体废弃物提出了分类与实时检测相结合的深度学习方法，说明分类与检测可以在同一系统中协同[2]；Zhang 等（2021）围绕可回收物图像识别构建了深度学习模型，验证了细粒度材质差异是识别难点[3]。这些工作奠定了“垃圾图像分类”的基本任务形式，但数据多来自实验室或公开数据集，与居民随手拍存在域差异。")
    para(doc, "在模型精度方面，Wang（2024）将深度学习图像分类算法应用于家居垃圾分类，给出了端到端的分类流程[4]；Hossen 等（2024）构建了面向可回收物分类的鲁棒深度学习模型，强调模型在真实图像上的稳定性[5]；Madhavi 等（2025）提出 SwinConvNeXt 融合架构用于实时垃圾图像分类，把 Transformer 与卷积特征结合以提升精度[6]。这类工作代表了“把精度做高”的路线，但模型规模与推理成本也相应上升。")
    para(doc, "在轻量化与部署方面，Sun 等（2025）提出 GD-YOLO 轻量模型用于家庭垃圾图像检测，在保持检测效果的同时显著压缩模型[7]；Yolcu Öztel（2025）系统评估了多种轻量模型在垃圾图像自动分类上的表现，指出轻量骨干在精度与速度之间存在明显折中[8]；Gu 与 Ge（2021）研究了轻量卷积网络在垃圾分类中的应用，验证了深度可分离卷积的可行性[9]。上述研究说明轻量化路线可行，但多数只报告算法指标，缺少面向 CPU 部署的端到端延迟与体积证据。")
    para(doc, "在数据不平衡、迁移学习与知识蒸馏方面，Luo（2026）专门研究了不平衡城市固废图像数据集的分类问题[10]；Chandran 与 Ramesh Babu（2026）提出量子启发式深度学习模型用于有机固废分类[11]；Sari 与 Basuki（2025）以 MobileNet 与 VGG 为例开展了非有机垃圾的迁移学习实验[12]；Wang 等（2026）提出 MLM-YOLO 轻量改进模型用于车载路侧垃圾桶检测[13]；Reswara 与 Cenggoro（2026）把知识蒸馏与复合缩放结合以改进 EfficientNet[14]。这些工作共同表明：迁移学习、轻量骨干与模型压缩是当前垃圾识别走向实用的主要技术组合。")
    para(doc, "在基础方法方面，Pan 与 Yang（2010）系统综述了迁移学习的定义、分类与方法体系，为“预训练—微调”范式提供了理论框架[15]；Tan 与 Le（2019）提出 EfficientNet 的复合缩放方法[16]；Howard 等（2019）通过神经架构搜索得到 MobileNetV3，在移动端精度与延迟之间取得较好平衡[17]；Cao 等（2019）提出 GCNet 全局上下文模块，以较小开销增强特征表达[18]。这些成果构成本课题模型选型的技术基座。")
    para(doc, "总体来看，国外研究在算法与数据集层面较为深入，但存在三点不足：一是评测多在 GPU 或服务器环境，缺少 CPU 端的体积、延迟、内存等部署指标；二是多以单一模型追求精度，较少讨论“模型不确定时如何交给人工”的系统机制；三是缺少把识别、指引、审核、回流串起来的完整系统与评测方法。")

    h3(doc, "2．国内研究现状")
    para(doc, "国内学者在垃圾识别系统方面做了大量工程化探索。申立朝（2022）设计了基于深度学习的智能垃圾分类系统，完成了从模型到系统界面的实现，说明深度学习识别可以嵌入实际应用[19]；沈家城（2023）实现了基于 Java 的垃圾分类管理系统，侧重业务管理与数据维护，识别环节相对简单[20]；苏洇如（2023）构建了基于计算机视觉的垃圾识别与分拣系统，把视觉识别与分拣动作联系起来[21]。")
    para(doc, "这些工作对本课题有直接参考价值，但也存在可改进之处：其一，系统多以“能跑通”为目标，缺少对模型体积、推理延迟、内存占用等非功能指标的量化；其二，识别模型多为通用骨干直接训练，未系统比较轻量骨干在“精度—体积—延迟”三维上的差异；其三，人工审核多停留在“记录纠错”，没有让确认结果反哺模型（原型记忆或回流再训练），闭环不完整。")
    para(doc, "综合国内外现状可以看出：垃圾识别算法已相对成熟，缺的是一套以轻量化为约束、以系统闭环为特征、以可复现指标为依据的工程实现与评测方法。这正是本课题的切入点。")

    # ---------------- 二、拟研究的主要问题 ----------------
    h1(doc, "二、拟研究的主要问题（列提纲）、新颖性及拟采用的研究方法")
    h2(doc, "（一）拟研究的主要问题")
    para(doc, "1．轻量化骨干的选型问题。在同一训练池（39 147 张、四大类）与同一两阶段迁移学习协议下，比较 MobileNetV3-Large、EfficientNet-B0、EfficientNet-B3、ResNet50 与 GCNet-EB3 五个候选骨干，回答“在精度、模型体积、CPU 延迟三个维度上，哪一个最适合部署”，并给出可复现的选型依据，而不是凭经验指定。预研已在 800 张测试子集上得到初步结论：EfficientNet-B0 的 FP16 模型 7.72 MB、P95 20.6 ms、四类准确率 0.9725；MobileNetV3-Large 的 FP16 模型 8.07 MB、P95 5.9 ms、准确率 0.9575，二者构成“精度优先”与“速度优先”两个可部署候选。")
    para(doc, "2．单模型多任务识别问题。现有实现用“四分类模型 + 十二细类模型”两个网络串联，部署体积翻倍、延迟叠加。拟研究共享骨干加双分类头（四大类与十二细类）的多任务结构，在一次前向中同时输出两类结果，验证“体积减半、延迟不增、精度不降”是否成立，并给出多任务损失权重 λ 的消融结果。")
    para(doc, "3．模型压缩与 CPU 部署问题。研究不同数值精度对精度、体积与延迟的影响。预研发现：INT8 动态与静态量化会把四类准确率从 0.9725 降到 0.28 与 0.34，动态量化还把延迟放大到 285 ms，不可用；而 FP16 把体积减半至 7.72 MB、准确率保持不变、延迟不升反降。因此拟以 FP16 为部署精度，并把 INT8 的失败作为对照实验如实报告，给出“为什么本任务不适合 INT8”的实测依据。")
    para(doc, "4．多模型知识蒸馏问题。单一轻量模型存在“快但不够准”或“准但偏慢”的取舍。拟以精度较高的 EfficientNet-B0（含多个随机种子）为教师、以速度更快的 MobileNetV3-Large 为学生，采用软标签蒸馏（温度 T=4、权重 α 可调）把教师的判别能力迁移到学生，验证能否在保持 4 ms 级延迟的同时把学生的四类准确率从 0.9575 提升到 0.965 以上。")
    para(doc, "5．不确定样本的三级决策与人机协同问题。当学生模型置信度低、预测熵高或与已知样本差异大时，如何把样本转为“无法识别 · 待人工补充”，而不是给出一个自信但错误的类别；如何在此基础上引入第二级重型模型兜底（仅在学生不确定时升级），以及第三级人工审核；人工确认后，如何通过原型记忆让结论对同一张或高度相似的图片立即生效，并进一步通过纠正样本回流再训练提升模型，形成可追溯、可回滚的闭环。")
    para(doc, "6．系统级评测问题。如何建立功能、性能、准确率、可用性四个维度的评测体系：功能上覆盖正常、异常、边界、幂等与并发；性能上覆盖延迟、吞吐、内存与 72 小时长跑稳定性；准确率上区分域内、真实照片与严格未见域三种口径并如实并列；可用性上用任务完成率与 SUS 量表量化；并对“单模型”“蒸馏学生”“学生 + 教师兜底”三种部署形态做统一的代价—收益对比。")

    h2(doc, "（二）新颖性")
    para(doc, "本课题的新颖性不在于提出新的网络结构，而在于把“轻量化”从一句定性描述转化为可验收的工程约束，并围绕它构建一条完整、可复现的链路：在同一训练池和同一迁移学习协议下横向比较多个候选骨干，用“精度—体积—延迟”三维实测数据完成选型；用共享骨干的双头多任务结构替代双模型串联，在压缩体积的同时保持两类识别能力；用 FP16 压缩在零精度损失下把模型压到 10 MB 以内，并以受控实验说明 INT8 在本任务上不可用；再用“教师集成—知识蒸馏—三级决策兜底”的组合，把高精度模型的判别能力迁移到快速学生模型，并只在学生不确定时付出第二级推理成本；最后把人工审核、原型记忆与纠正回流纳入系统，使轻量模型在覆盖不足时以“无法识别 + 人工补充”替代错误输出。相较于已有工作偏重单一数据集上的算法指标或偏重管理功能实现，本课题同时给出选型证据、部署指标、蒸馏增益、兜底策略与系统级评测，形成一套可被同类轻量视觉系统复用的工程方法。")

    h2(doc, "（三）拟采用的研究方法及主要技术")
    para(doc, "1．文献研究法。系统检索并梳理垃圾图像识别、轻量级卷积网络、迁移学习、知识蒸馏与模型压缩五个方向的国内外文献，明确任务定义、常用数据集、评价指标与技术路线，形成本课题的技术选型依据。")
    para(doc, "2．实验研究法（对比实验与消融实验）。在固定数据划分（按文件内容哈希分组、保证无跨集合泄漏，共 39 147 张、30 088/6 229/2 830 三划分）与固定训练协议（阶段一冻结骨干只训分类头 5 轮、阶段二全解冻差分学习率 15 轮，余弦退火、早停与混合精度）下，对候选骨干分别训练多个随机种子，报告均值与标准差；对多任务损失权重、数值精度（FP32/FP16/INT8）、蒸馏温度与权重、级联阈值等做消融。")
    para(doc, "3．迁移学习技术。以 ImageNet 预训练权重初始化骨干，采用“冻结—解冻”两阶段微调与差分学习率，解决标注数据有限、从零训练易过拟合的问题[15-17]；类别不均衡采用逆频率类权重与 macro-F1 选型。")
    para(doc, "4．模型压缩与推理优化技术。使用 ONNX 统一模型格式，采用 ONNX Runtime 在 CPU 上推理；对比 FP32、FP16 与 INT8（动态/静态）三种数值精度在体积、延迟与精度上的差异，选取满足工程约束的方案；服务端采用单所有者推理线程与固定 OpenMP 策略，避免多线程争用与线程泄漏。")
    para(doc, "5．知识蒸馏与三级决策技术。以多个高精度模型的平均软标签为监督信号，学生模型损失为“硬标签交叉熵 + λ·细类交叉熵 + α·T²·KL 散度”，在相同数据与训练轮数下对比蒸馏前后的准确率与延迟；部署阶段实现“学生主判—教师兜底—人工补充”的三级决策，并设置升级率上限、单张超时与降级契约，保证最坏情况可控。")
    para(doc, "6．软件工程方法。按“需求分析—总体设计—详细设计—编码实现—系统测试”的流程推进：用用例图描述角色与功能，用分层架构划分应用层、服务层、模型层、数据层与反馈层，用 E-R 图设计 SQLite 数据库，用 REST 接口连接前后端，前端采用零外部依赖的单页实现以保证离线可用；后端基于 Flask 与 ONNX Runtime，审核与原型记忆基于 SQLite（WAL）与向量最近邻。")
    para(doc, "7．系统测试与可用性评估方法。功能测试采用等价类划分与边界值分析，编写自动化测试用例（当前已积累 800 余项）；性能测试测量延迟分布、吞吐、内存与长跑稳定性；准确率测试区分域内、真实照片与严格未见域三种口径；可用性测试邀请非专业用户完成典型任务并填写 SUS 量表。")

    # ---------------- 三、主要参考文献 ----------------
    h1(doc, "三、主要参考文献")
    refs = [
        "[1] 中华人民共和国国家市场监督管理总局, 中国国家标准化管理委员会. 生活垃圾分类标志: GB/T 19095—2019[S]. 北京: 中国标准出版社, 2019.",
        "[2] LI N, CHEN Y. Municipal solid waste classification and real-time detection using deep learning methods[J]. Urban Climate, 2023, 49: 101462.",
        "[3] ZHANG Q, ZHANG X, MU X, et al. Recyclable waste image recognition based on deep learning[J]. Resources, Conservation and Recycling, 2021, 171: 105636.",
        "[4] WANG J. Application research of image classification algorithm based on deep learning in household garbage sorting[J]. Heliyon, 2024, 10(9): e29966.",
        "[5] HOSSEN M M, MAJID M E, KASHEM S B A, et al. A reliable and robust deep learning model for effective recyclable waste classification[J]. IEEE Access, 2024, 12: 13809-13821.",
        "[6] MADHAVI B, MAHANTY M, LIN C C, et al. SwinConvNeXt: a fused deep learning architecture for real-time garbage image classification[J]. Scientific Reports, 2025, 15(1).",
        "[7] SUN S, ZHENG S, XU X, et al. GD-YOLO: a lightweight model for household waste image detection[J]. Expert Systems with Applications, 2025, 279: 127525.",
        "[8] YOLCU ÖZTEL G. Deep learning-based automated garbage image classification using light-weight models[J]. Journal of Scientific Reports-A, 2025(62): 171-181.",
        "[9] GU Y, GE B. Research on lightweight convolutional neural network in garbage classification[J]. IOP Conference Series: Earth and Environmental Science, 2021, 781(3): 032011.",
        "[10] LUO X. Classification of imbalanced municipal solid waste image datasets[J]. Discover Environment, 2026, 4(1).",
        "[11] CHANDRAN N, RAMESH BABU N. Quantum-inspired deep learning model for organic municipal solid waste classification toward a circular economy[J]. Journal of Environmental Management, 2026, 404: 129331.",
        "[12] SARI Z, BASUKI S. Transfer learning approaches for non-organic waste classification: experiments with MobileNet and VGG[J]. Kinetik: Game Technology, Information System, Computer Network, Computing, Electronics, and Control, 2025, 10(4).",
        "[13] WANG R, ZHOU Z, LIU Y. MLM-YOLO: lightweight improved YOLOv11n model for vehicle-mounted roadside garbage bin detection[J]. Engineering Research Express, 2026, 8(19): 195217.",
        "[14] RESWARA C G, CENGGORO T W. Incorporating knowledge distillation and compound scaling to improve the EfficientNet model performance[J]. Data Intelligence, 2026, 8(2): 20250067.",
        "[15] PAN S J, YANG Q. A survey on transfer learning[J]. IEEE Transactions on Knowledge and Data Engineering, 2010, 22(10): 1345-1359.",
        "[16] TAN M, LE Q V. EfficientNet: rethinking model scaling for convolutional neural networks[C]//Proceedings of the 36th International Conference on Machine Learning. 2019: 6105-6114.",
        "[17] HOWARD A, SANDLER M, CHEN B, et al. Searching for MobileNetV3[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2019: 1314-1324.",
        "[18] CAO Y, XU J, LIN S, et al. GCNet: non-local networks meet squeeze-excitation networks and beyond[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops. 2019: 1971-1980.",
        "[19] 申立朝. 基于深度学习的智能垃圾分类系统设计与实现[J]. 人工智能与机器人研究, 2022, 11(2): 104-113.",
        "[20] 沈家城. 基于 Java 的垃圾分类管理系统设计与实现[J]. 计算机科学与应用, 2023, 13(3): 410-419.",
        "[21] 苏洇如. 基于计算机视觉的垃圾识别与分拣系统[J]. 计算机科学与应用, 2023, 13(6): 1321-1332.",
    ]
    for ref in refs:
        p = para(doc, ref, size=10.5, indent=False, line=1.25, space_after=0)
        p.paragraph_format.left_indent = Pt(0)
        p.paragraph_format.first_line_indent = Pt(-21)

    # ---------------- 四、整体进度安排 ----------------
    h1(doc, "四、整体进度安排")
    steps = [
        "1．确定论文题目：2026 年 9 月 20 日前；",
        "2．完成开题报告：2026 年 11 月 15 日前；",
        "3．开题答辩：2026 年 11 月 30 日前；",
        "4．完成毕业设计系统的需求分析与系统设计，毕业论文的详细设计、代码编写与系统测试，生成相应文档，毕业论文撰写完成整体的三分之二：2027 年 1 月 15 日前；",
        "5．完成毕业论文（设计）初稿，且指导教师完成初稿审核：2027 年 3 月中旬；",
        "6．根据指导老师意见，完善毕业论文，完成文字复制比检测及修改：2027 年 3 月—4 月；",
        "7．预答辩：2027 年 3 月 30 日前；",
        "8．论文修改：根据预答辩及学院、学校多次论文检查中反馈的修改意见，修改完善毕业论文，准备答辩：2027 年 4 月 1 日—4 月 24 日；",
        "9．毕业论文正式答辩：2027 年 4 月末—5 月初；",
        "10．根据答辩意见修改完善毕业论文，在论文系统中提交 pdf 版本论文最终稿：2027 年 5 月中旬。",
    ]
    for s in steps:
        para(doc, s, size=12, indent=False, line=1.5)

    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build())
