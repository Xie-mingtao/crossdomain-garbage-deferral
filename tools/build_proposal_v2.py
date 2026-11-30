# -*- coding: utf-8 -*-
"""build_proposal_v2 - 按《科技论文写作-开题报告样例》结构生成开题报告。"""
import copy
import re

from docx import Document
from docx.oxml.ns import qn

TPL = r"D:\数据\科技论文写作-开题报告样例.docx"
OUT = r"D:\wood\开题报告_轻量化迁移学习驱动的垃圾投放引导系统_定稿12.docx"
TITLE = "轻量化迁移学习驱动的垃圾投放引导系统研究与实现"

SEC1_TITLE = "一、课题研究的背景和意义"
SEC1_1_H = "1.课题的研究目的"
SEC1_1 = [
"通过本课题研究，面向《生活垃圾分类标志》（GB/T 19095—2019）[1]规定的可回收物、有害垃圾、厨余垃圾、其他垃圾四大类，研发一套可在普通 CPU 上离线运行、支持人工审核的垃圾投放引导系统，解决三个具体问题：一是现有垃圾识别模型体积大、依赖 GPU，难以在社区终端与老旧设备上部署；二是居民对边界物品（奶茶杯、沾油纸盒、大骨头、陶瓷碎片等）判断困难，缺少随手可用的指引工具；三是模型在训练池外物体上容易“自信地给出错误结论”，缺少不确定时转人工并把审核结论沉淀下来的机制。通过本课题，训练并部署单模型多任务的轻量分类器，形成“识别—指引—人工审核—样本沉淀”的完整链路，并给出可复现的体积、延迟、准确率证据。",
]
SEC1_2_H = "2.课题的意义"
SEC1_2 = [
"理论意义方面，本研究将“轻量化”从定性描述转化为一组可验收的工程约束（主链路模型不超过 10 MB、单张 CPU 推理 P95 不超过 150 ms、域内准确率不低于 96%），并围绕约束构建“候选骨干对比—单模型多任务—数值精度压缩—知识蒸馏—三级决策—人工纠错样本沉淀—系统级评测”的方法框架。该框架把模型选型、压缩与系统可靠性放在同一口径下度量，可为同类轻量视觉系统的设计提供可复用的分析范式；同时，本文对 INT8 量化在本任务上失效的实测与分析，补充了轻量卷积网络在 CPU 侧部署的负面证据。",
"实践意义方面，系统面向普通居民与社区管理者：居民上传一张照片即可获得四大类结论、细类名称与三步投放指引；模型没有把握时明确显示“无法识别 · 待人工补充”，由审核员补充后系统保存人工审核数据，避免“错误且自信”的误导。系统在 CPU 上离线运行，不上传隐私图片，适合社区终端、老旧电脑与边缘设备部署，可降低误投率、减少督导人力。预研已完成关键环节验证：训练池 39147 张，FP16 部署模型 8.07 MB / 7.72 MB，CPU单张P50为4.0ms/16.8ms，四类准确率为0.9575/0.9725；教师集成蒸馏使学生粗类准确率提升 0.99 个点；三级决策只有 5.8% 的图片需要转第二级复核，整体准确率提升 1.38 个点。",
]
SEC1_3_H = "3.国内外研究现状"
SEC1_3 = [
"国外研究可从四条线索梳理。任务与数据集方面，Li 与 Chen（2023）把城市固废分类与实时检测结合[2]，Zhang 等（2021）针对可回收物构建深度学习识别模型[3]，验证了材质细粒度差异是识别难点；这类工作奠定了垃圾图像分类的任务形式，但数据多来自实验室或公开数据集，与居民随手拍存在域差异。",
"模型精度方面，Wang（2024）将深度学习分类用于家居垃圾分类[4]，Hossen 等（2024）构建了面向可回收物的鲁棒模型[5]，Madhavi 等（2025）提出 SwinConvNeXt 融合架构[6]；这类路线把精度做高，但模型规模与推理成本随之上升。",
"轻量化与部署方面，Sun 等（2025）提出 GD-YOLO 轻量检测模型[7]，Yolcu Öztel（2025）系统评估多种轻量模型并指出现实折中[8]，Gu 与 Ge（2021）验证了深度可分离卷积的可行性[9]；这些工作说明轻量化路线可行，但多数只报告算法指标，缺少 CPU 端端到端延迟与体积证据。",
"迁移学习与压缩方面，Pan 与 Yang（2010）给出迁移学习的方法体系[10]，Tan 与 Le（2019）提出 EfficientNet 复合缩放[11]，Howard 等（2019）通过架构搜索得到 MobileNetV3[12]，Cao 等（2019）提出 GCNet 全局上下文模块[13]；此外 Luo（2026）研究不平衡固废数据集分类[14]，Chandran 与 Ramesh Babu（2026）提出量子启发式模型[15]，Sari 与 Basuki（2025）以 MobileNet 与 VGG 开展非有机垃圾迁移学习实验[16]，Wang 等（2026）提出 MLM-YOLO 轻量模型用于路侧垃圾桶检测[17]；Reswara 与 Cenggoro（2026）把知识蒸馏与复合缩放结合以改进 EfficientNet[18]。这些成果为本课题的骨干选型与蒸馏提供了技术基础。",
"国内研究更偏工程实现。申立朝（2022）设计了基于深度学习的智能垃圾分类系统[19]，沈家城（2023）实现基于 Java 的垃圾分类管理系统[20]，苏洇如（2023）构建基于计算机视觉的垃圾识别与分拣系统[21]。这些工作有直接参考价值，但存在三点不足：其一，多以“能跑通”为目标，缺少模型体积、延迟、内存等非功能指标量化；其二，识别模型多为通用骨干直接训练，未系统比较轻量骨干在“精度—体积—延迟”三维上的差异；其三，人工审核多停留在线下记录纠错，审核结论难以结构化留存，也无法作为后续人工主导的模型升级依据。",
"总体而言，垃圾识别算法已相对成熟，缺的是一套以轻量化为约束、以系统闭环为特征、以可复现指标为依据的工程实现与评测方法，这正是本课题的切入点。",
]

SEC2_TITLE = "二、课题研究内容、可行性分析及拟解决的关键问题和难点"
SEC2_1_H = "1.课题研究内容"
SEC2_1 = [
"本课题围绕“轻量化迁移学习 + 可落地的投放引导系统”展开，主要研究内容包括：",
"（1）数据与标准：以 GB/T 19095—2019 四分类为准，整合自建与公开数据构建统一训练池，按文件内容哈希分组划分训练/验证/测试，保证无跨集合泄漏，建立细类到四类的映射与覆盖缺口清单。",
"（2）轻量化骨干选型：在同一训练池与两阶段迁移学习协议下比较 MobileNetV3-Large、EfficientNet-B0、EfficientNet-B3、ResNet50 与 GCNet-EB3，用“精度—体积—CPU 延迟”三维实测数据完成选型。",
"（3）单模型多任务识别：设计共享骨干加双分类头（四大类 + 十二细类）的多任务结构，一次前向同时输出类别与细类，替代双模型串联，并给出损失权重与数值精度的消融结果。",
"（4）数值精度与部署：对比 FP32、FP16 与 INT8（动态/静态）在体积、延迟与精度上的差异，按工程约束选择部署精度；使用 ONNX Runtime 在 CPU 上推理，固定推理线程数并把多视图一致性推理改写为批处理。",
"（5）蒸馏与三级决策：以 EfficientNet-B0 做教师、MobileNetV3-Large 做学生进行软标签蒸馏；部署阶段实现“学生主判—教师兜底—人工补充”的三级决策，设定二次复核率上限、单张超时与降级契约。",
"（6）人工审核样本沉淀：把审核台的确认结果与低置信样本统一存储并导出，形成可追溯、可复用的样本集，为后续人工评估与模型升级提供数据基础；本课题不引入自动训练环节，模型升级由人工介入与评估。",
"（7）系统实现与评测：后端基于 Flask 与 ONNX Runtime 提供分类、审核、统计与模型卡接口，前端为零外部依赖单页实现，数据层用 SQLite 记录审核结论与原型记忆；从功能、性能、准确率与可用性四个维度完成系统级评测。",
]
SEC2_2_H = "2.可行性分析"
SEC2_2 = [
"技术可行性：课题所需技术栈均已成熟且在本机验证。训练采用 PyTorch 与 ImageNet 预训练骨干，两阶段迁移学习协议已完成 4 个多任务模型的实际训练；模型以 ONNX 导出并由 ONNX Runtime 在 CPU 上推理，已完成体积、P50/P95 延迟与内存的系统基准；服务端采用 Flask，数据库采用 SQLite，前端为零外部依赖单页实现，相关模块与自动化测试（800 余项）已在预研阶段跑通。",
"资源可行性：数据来源合法，包含自建实拍数据与公开数据集（TACO、RealWaste、TrashNet 等），训练池规模 39147 张；实验算力为单张消费级 GPU 与普通 CPU，训练单模型约 1.5 小时，现有硬件条件完全能够支撑全部实验。",
"实施可行性：课题按“需求分析—数据治理—选型实验—模型与闭环实现—系统开发—测试评测—论文撰写”推进，阶段目标明确、可交付物清晰；预研已完成选型、蒸馏、三级决策与服务端多任务通路，剩余工作为真实新类数据积累、系统完善与评测补齐，难度与时间安排相匹配。",
]
SEC2_3_H = "3.拟解决的关键问题和难点"
SEC2_3 = [
"拟解决的关键问题：（1）轻量化约束下的选型问题——如何在精度、体积、CPU 延迟三者间取平衡，并给出可复现证据；（2）单模型多任务问题——如何用共享骨干双头结构替代双模型串联，做到体积减半、延迟不增、精度不降；（3）数值精度选择问题——INT8 在本任务上掉点严重，如何以 FP16 达到同等体积量级且零精度损失；（4）不确定样本处理问题——如何把“不确定”转成“无法识别 + 人工补充”，并只在必要时升级到第二级模型；（5）评测口径问题——如何在域内、真实照片与严格未见三种口径下如实报告准确率，避免以偏概全。",
"实施方案难点：（1）数据治理与泄漏控制：多来源图像存在重复与近似重复，需要按内容哈希分组并建立覆盖缺口清单；（2）轻量化与精度的折中：骨干越小越易欠拟合，需要靠迁移学习策略、蒸馏与数据增强补足；（3）门槛标定：弃权阈值与二次复核阈值需在验证集上标定，过松会放过错误样本、过紧会把大量请求推给第二级模型；（4）评测集构建：多来源数据存在域间差异，需要划分域内、真实照片与严格未见三套评测集，并保证训练与测试无重叠；（5）性能工程：推理线程数、批处理方式与前端资源约束都会显著影响实测延迟，需要在真实服务中度量而非仅看离线基准。",
"针对上述难点，本课题将通过受控对比实验、消融实验与系统级回归测试逐一验证，所有结论均给出可复现的命令与产物，实验数据不做选择性报告。",
]

SEC3_TITLE = "三、研究方法或技术路线"
SEC3 = [
"本课题采用“文献调研—受控实验—系统实现—系统评测”相结合的研究范式，按软件工程生命周期推进，技术路线分四个阶段。",
"第一阶段：需求分析与数据治理（2026年9月—11月上旬）",
"围绕投放场景开展需求分析，明确四分类与细类口径、部署约束（模型不超过 10 MB、P95 不超过 150 ms）与验收指标；整理自建与公开数据，统一标签体系与细类映射，按文件内容哈希分组划分训练/验证/测试集（39147 张，30088/6229/2830），并建立覆盖缺口清单，作为后续评价与补数的依据。",
"第二阶段：模型选型、压缩与蒸馏（2026年12月—2027年1月中旬）",
"以 ImageNet 预训练骨干初始化，采用两阶段迁移学习协议（阶段一冻结骨干只训分类头，阶段二全解冻差分学习率，余弦退火、早停与混合精度）；在同一协议下训练 MobileNetV3-Large、EfficientNet-B0 等候选骨干，用精度—体积—延迟三维数据完成选型；在多任务结构上验证双头共享骨干方案；对比 FP32/FP16/INT8 三种数值精度的精度与延迟；以多模型集成做教师、快骨干做学生进行软标签蒸馏；以 val 集标定弃权阈值并构建三级决策，形成二次复核率—准确率—延迟曲线。",
"第三阶段：系统实现与样本沉淀（2027年1月下旬—2月中旬）",
"后端采用 Flask + ONNX Runtime 提供 /classify、审核、统计与模型卡接口，单模型多任务一次前向输出大类、细类与画像；前端为零外部依赖单页实现，包含上传、结论与投放指引、人工审核台、统计与混淆矩阵、模型与性能面板；数据层用 SQLite（WAL）记录审核结论、原型记忆与人工审核样本。人工审核样本沉淀包含记录、结构化存储与导出，供后续人工评估与模型升级使用。",
"第四阶段：系统测试、评测与论文撰写（2027年2月下旬—3月10日）",
"功能测试采用等价类划分与边界值分析并编写自动化用例；性能测试测量 P50/P95 延迟、吞吐、内存与长跑稳定性；准确率评测区分域内、真实照片与严格未见三种口径并如实并列；可用性邀请非用户完成典型任务并填写 SUS 量表。最后整理实验结果、撰写论文并准备答辩。",
]

SEC4_TITLE = "四、进度安排"
SEC4 = [
"1.2026年9月1日—11月8日：完成调研与需求分析，开展方法可行性验证实验（骨干预训练、单模型多任务、蒸馏与量化对比），确定论文题目；",
"2.2026年11月9日—11月25日：完成开题报告定稿并参加开题答辩，确定总体设计方案与技术路线；",
"3.2026年12月1日—12月27日：完成候选骨干选型实验、单模型多任务结构验证与FP32/FP16/INT8数值精度对比；",
"4.2026年12月28日—2027年1月12日：完成知识蒸馏、弃权阈值标定与三级决策实验，形成二次复核率—准确率—延迟曲线；",
"5.2027年1月13日—2月13日：完成系统后端、前端与数据库实现，串联识别—指引—人工审核—样本沉淀；",
"6.2027年2月14日—2月27日：完成系统功能测试、性能与长跑稳定性测试、可用性评测；",
"7.2027年3月1日—3月10日：全部实验数据与分析定稿，完成图表整理与论文初稿，并提交指导教师审核；",
"8.2027年3月11日—3月25日：根据指导教师意见修改论文，完成文字复制比检测与预答辩；",
"9.2027年3月26日—4月19日：根据预答辩及多次检查意见修改完善论文，准备正式答辩；",
"10.2027年4月20日—4月30日：参加毕业论文正式答辩，并根据答辩意见修改定稿；",
"11.2027年5月1日—5月10日：在论文系统中提交pdf版论文最终稿。",
]
SEC5_TITLE = "五、主要参考文献"
REFS = [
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
"[13] CAO Y, XU J, LIN S, et al. GCNet: non-local networks meet squeeze-excitation networks and beyond[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops. 2019: 1971-1980.",
"[14] LUO X. Classification of imbalanced municipal solid waste image datasets[J]. Discover Environment, 2026, 4(1): 586.",
"[15] CHANDRAN N, RAMESH BABU N. Quantum-inspired deep learning model for organic municipal solid waste classification toward a circular economy[J]. Journal of Environmental Management, 2026, 404: 129331.",
"[16] SARI Z, BASUKI S. Transfer learning approaches for non-organic waste classification: experiments with MobileNet and VGG[J]. Kinetik, 2025, 10(4).",
"[17] WANG R, ZHOU Z, LIU Y. MLM-YOLO: lightweight improved YOLOv11n model for vehicle-mounted roadside garbage bin detection[J]. Engineering Research Express, 2026, 8(19): 195217.",
"[18] RESWARA C G, CENGGORO T W. Incorporating knowledge distillation and compound scaling to improve the EfficientNet model performance[J]. Data Intelligence, 2026, 8(2): 20250067.",
"[19] 申立朝, 刘清, 张玮宸, 等. 基于深度学习的智能垃圾分类系统设计[J]. 人工智能与机器人研究, 2022, 11(2): 104-113.",
"[20] 沈家城. 基于Java的垃圾分类管理系统的设计与实现[J]. 计算机科学与应用, 2023, 13(3): 410-419.",
"[21] 苏洇如, 尚泳龙, 陈心卉, 等. 基于计算机视觉的垃圾识别分拣系统[J]. 计算机科学与应用, 2023, 13(6): 1321-1332.",

]


def clone_run(tpl_p, text):
    r = tpl_p.add_run(text)
    if tpl_p.runs:
        pass
    return r


def norm_zh(s):
    """去掉中文与数字/英文之间多余的空格（AI 味重的主要来源），但不改动英文参考文献。"""
    s = re.sub(r"\s+(?=[\u4e00-\u9fff])", "", s)      # 空格在汉字前
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+", "", s)      # 空格在汉字后
    s = re.sub(r"(?<=\d)\s+(?=[A-Za-z])", "", s)       # 10 MB -> 10MB
    s = re.sub(r"(?<=[A-Za-z])\s+(?=\d)", "", s)       # P 95 -> P95（防截断）
    s = re.sub(r"(?<=[0-9A-Za-z])\s*/\s*(?=[0-9A-Za-z])", "/", s)   # 8.07 MB / 7.72 MB -> 8.07MB/7.72MB
    s = re.sub(r"(?<=[0-9])\s+(?=[%‰])", "", s)
    s = s.replace("GB/T19095", "GB/T 19095")
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s


def add_para(doc, tpl_p, text, normalize=True):
    if normalize:
        text = norm_zh(text)
    p = doc.add_paragraph()
    if tpl_p._p.pPr is not None:
        p._p.insert(0, copy.deepcopy(tpl_p._p.pPr))
    run = p.add_run(text)
    src = tpl_p.runs[0]._element if tpl_p.runs else None
    if src is not None:
        rpr = src.find(qn("w:rPr"))
        if rpr is not None:
            run._element.insert(0, copy.deepcopy(rpr))
    return p


def set_cell(cell, text):
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for extra in p.runs[1:]:
            extra._element.getparent().remove(extra._element)
    else:
        p.add_run(text)


def main():
    d = Document(TPL)
    tb = d.tables[0]
    set_cell(tb.rows[0].cells[1], "计算机学院")
    set_cell(tb.rows[0].cells[3], "计算机科学与技术")
    set_cell(tb.rows[1].cells[1], "谢敏涛")
    set_cell(tb.rows[1].cells[3], "娄渊胜")
    set_cell(tb.rows[2].cells[1], TITLE)

    head = d.paragraphs[2]      # "一、课题研究的背景和意义..."
    sub = d.paragraphs[3]       # "1.课题的研究目的（100字以上）"
    body = d.paragraphs[4]      # 正文
    ref = d.paragraphs[96]      # 参考文献条目

    for p in list(d.paragraphs[1:]):
        p._element.getparent().remove(p._element)

    add_para(d, head, SEC1_TITLE)
    add_para(d, sub, SEC1_1_H)
    for t in SEC1_1:
        add_para(d, body, t)
    add_para(d, sub, SEC1_2_H)
    for t in SEC1_2:
        add_para(d, body, t)
    add_para(d, sub, SEC1_3_H)
    for t in SEC1_3:
        add_para(d, body, t)

    add_para(d, head, SEC2_TITLE)
    add_para(d, sub, SEC2_1_H)
    for t in SEC2_1:
        add_para(d, body, t)
    add_para(d, sub, SEC2_2_H)
    for t in SEC2_2:
        add_para(d, body, t)
    add_para(d, sub, SEC2_3_H)
    for t in SEC2_3:
        add_para(d, body, t)

    add_para(d, head, SEC3_TITLE)
    for t in SEC3:
        add_para(d, body, t)

    add_para(d, head, SEC4_TITLE)
    for t in SEC4:
        add_para(d, body, t)

    add_para(d, head, SEC5_TITLE)
    for t in REFS:
        add_para(d, ref, t, normalize=False)

    d.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
