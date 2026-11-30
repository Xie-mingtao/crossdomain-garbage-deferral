# -*- coding: utf-8 -*-
"""build_proposal_from_template - 按吉林大学珠海学院《毕业论文开题报告》模板生成开题报告。"""
import copy
from docx import Document
from docx.oxml.ns import qn

TPL = r"D:\微信\xwechat_files\wxid_rfcxvy45yxk322_5996\msg\file\2026-11\开题报告参照模板.docx"
OUT = r"D:\wood\开题报告_轻量化迁移学习驱动的垃圾投放引导系统.docx"

TITLE = "轻量化迁移学习驱动的垃圾投放引导系统研究与实现"

PURPOSE = [
"本课题面向《生活垃圾分类标志》（GB/T 19095—2019）规定的可回收物、有害垃圾、厨余垃圾、其他垃圾四大类，研发一套可在普通 CPU 上离线运行的垃圾投放引导系统。分类标准虽然明确，但投放环节仍高度依赖居民自觉：奶茶杯、沾油纸盒、大骨头、陶瓷碎片等边界物品判断困难，依靠督导员现场纠正成本高且难以全天覆盖。现有垃圾识别研究多追求数据集精度，模型参数量大、依赖 GPU 或服务器推理，难以在社区终端、老旧电脑和边缘设备上部署；而系统类工作又多停留在功能实现，缺少对模型体积、推理延迟、内存占用等非功能指标的量化，也缺少模型不确定时如何交给人工的机制。",
"本课题的意义体现在三个层面。实践层面：居民上传一张照片即可得到四大类结论、细类名称与三步投放指引；模型没有把握时明确显示“无法识别 · 待人工补充”，由审核员补充后系统立即记住，避免“错误且自信”的误导；系统在 CPU 上离线运行，不上传隐私图片，适合社区终端部署。方法层面：把“轻量化”落实为一组可验收的工程指标——主链路模型不超过 10 MB、单张 CPU 推理 P95 不超过 150 ms、域内准确率不低于 96%，围绕指标形成“候选骨干对比—单模型多任务—数值精度压缩—知识蒸馏—三级决策—系统闭环—四维评测”的可复现方法，可为同类轻量视觉系统提供参考。社会层面：降低误投率、减少督导人力，对提高居民参与度和分类习惯养成具有辅助作用。",
"预研已取得阶段性结果：在同一训练池（39147 张、四大类）上完成 MobileNetV3-Large 与 EfficientNet-B0 的多任务迁移学习，FP16 部署模型分别为 8.07 MB / 7.72 MB，CPU 单张 P50 分别为 4.0 ms / 16.8 ms，四类准确率 0.9575 / 0.9725；INT8 量化实测掉点严重（0.97 降至 0.28–0.34）故不采用；教师集成蒸馏使学生粗类准确率提升 0.99 个点；三级决策在 5.8% 升级率下把准确率提升 1.38 个点。这些结果为课题的可行性提供了实测依据。",
]

STATUS = [
"国外研究可按四条线索梳理。任务与数据集方面，Li 与 Chen（2023）把城市固废分类与实时检测结合，Zhang 等（2021）针对可回收物构建了深度学习识别模型，验证了材质细粒度差异是识别难点；这类工作奠定了垃圾图像分类的任务形式，但数据多来自实验室或公开数据集，与居民随手拍存在域差异。模型精度方面，Wang（2024）将深度学习分类用于家居垃圾分类，Hossen 等（2024）构建了面向可回收物的鲁棒模型，Madhavi 等（2025）提出 SwinConvNeXt 融合架构；这类路线把精度做高，但模型规模与推理成本随之上升。轻量化与部署方面，Sun 等（2025）提出 GD-YOLO 轻量检测模型，Yolcu Öztel（2025）系统评估了多种轻量模型并指出现实折中，Gu 与 Ge（2021）验证了深度可分离卷积的可行性；这些工作说明轻量化路线可行，但多数只报告算法指标，缺少 CPU 端的端到端延迟与体积证据。迁移学习与压缩方面，Pan 与 Yang（2010）给出迁移学习的方法体系，Tan 与 Le（2019）提出 EfficientNet 复合缩放，Howard 等（2019）通过架构搜索得到 MobileNetV3，Cao 等（2019）提出 GCNet 全局上下文模块，Reswara 与 Cenggoro（2026）把知识蒸馏与复合缩放结合改进 EfficientNet，为本课题的骨干选型与蒸馏提供了技术基础。",
"国内研究更偏工程实现。申立朝（2022）设计了基于深度学习的智能垃圾分类系统，完成了从模型到系统界面的实现；沈家城（2023）实现了基于 Java 的垃圾分类管理系统，侧重业务管理与数据维护；苏洇如（2023）构建了基于计算机视觉的垃圾识别与分拣系统，把识别与分拣动作联系起来。这些工作对本课题有直接参考价值，但存在三点不足：其一，系统多以“能跑通”为目标，缺少对模型体积、延迟、内存等非功能指标的量化；其二，识别模型多为通用骨干直接训练，未系统比较轻量骨干在“精度—体积—延迟”三个维度上的差异；其三，人工审核多停留在记录纠错，没有让确认结果反哺模型，闭环不完整。",
"综合来看，垃圾识别算法已相对成熟，缺的是一套以轻量化为约束、以系统闭环为特征、以可复现指标为依据的工程实现与评测方法。本课题以此为切入点：在同一训练池与同一迁移学习协议下完成骨干选型，用单模型多任务替代双模型串联，用 FP16 与蒸馏在零/低精度损失下压缩并提升，用三级决策（学生主判—教师兜底—人工补充）处理不确定样本，并把自动学习闭环（候选池、自动检索、自动标注、增量微调、回归门禁、灰度上线）纳入系统，最终给出体积、延迟、准确率与稳定性的完整证据。",
]

CONTENT = [
"（1）数据与标准：以 GB/T 19095—2019 四分类为准，整合自建与公开数据（TACO、RealWaste、TrashNet 及实拍图）构建统一训练池，按文件内容哈希分组划分训练/验证/测试，保证无跨集合泄漏；建立细类到四类的映射与覆盖缺口清单。",
"（2）轻量化骨干选型：在同一训练池与两阶段迁移学习协议下比较 MobileNetV3-Large、EfficientNet-B0、EfficientNet-B3、ResNet50 与 GCNet-EB3，用“精度—体积—CPU 延迟”三维实测数据完成选型，而不是凭经验指定。",
"（3）单模型多任务识别：设计共享骨干加双分类头（四大类 + 十二细类）的多任务结构，一次前向同时输出类别与细类，替代现有“四分类 + 细类”双模型串联；给出多任务损失权重与数值精度（FP32/FP16/INT8）的消融结果。",
"（4）数值精度与部署：对比 FP32、FP16 与 INT8（动态/静态）在体积、延迟与精度上的差异，按工程约束选择部署精度；使用 ONNX Runtime 在 CPU 上推理，固定推理线程数并改写多视图一致性推理为批处理，给出 P50/P95 延迟与内存实测。",
"（5）蒸馏与三级决策：以精度较高的 EfficientNet-B0 做教师、速度更快的 MobileNetV3-Large 做学生，用软标签蒸馏提升学生精度；部署阶段实现“学生主判—教师兜底—人工补充”的三级决策，设定升级率上限、单张超时与降级契约，并以升级率、准确率、延迟三条曲线给出判据。",
"（6）不确定样本与自动学习闭环：检测识别不出、识别错误、人工纠错等事件，进入候选池；从本地数据池与开放数据集自动检索相似样本，以多模型共识完成自动标注；达到阈值后自动执行冻结主干的增量微调，经回归门禁（域内、严格未见、新类三项指标）通过后灰度上线，异常自动回滚。",
"（7）系统实现：后端基于 Flask 与 ONNX Runtime 提供分类、审核、统计与模型卡接口；前端为零外部依赖的单页实现，包含上传、四类结论与投放指引、人工审核台、统计与混淆矩阵、模型与性能面板；数据层用 SQLite 记录审核结论、原型记忆与自动学习审计。",
"（8）系统级评测：功能上覆盖正常、异常、边界、幂等与并发；性能上覆盖延迟、吞吐、内存与长跑稳定性；准确率上区分域内、真实照片与严格未见三种口径并如实并列；可用性上用任务完成率与 SUS 量表量化。",
"工作要求：首先完成文献调研与需求分析，明确四分类与细类口径、部署约束与验收指标；其次完成数据治理与模型选型实验，形成可复现的实验记录与选型表；随后实现系统各模块并串联闭环，编写自动化测试；最后完成系统测试、性能评测与论文撰写，所有结论须有可复现的命令与产物支撑，实验数据不得选择性报告。",
"技术要求：开发语言为 Python，深度学习框架采用 PyTorch，模型以 ONNX 格式导出并由 ONNX Runtime 在 CPU 上推理；后端采用 Flask，数据库采用 SQLite（WAL 模式），前端为单页 HTML/CSS/JS 且不依赖任何外部 CDN 资源；数据集与实验产物统一落盘并纳入版本管理，关键实验提供脚本化入口与固定随机种子。",
]

PLAN = [
"第1—2周：完成文献调研与需求分析，确定四分类/细类口径、部署约束与验收指标；",
"第3—4周：完成数据治理（统一训练池、泄漏检查、覆盖缺口清单）与基准实验；",
"第5—6周：完成候选骨干选型实验与单模型多任务结构验证；",
"第7周：完成数值精度对比（FP32/FP16/INT8）与 CPU 部署基准，确定部署方案；",
"第8—9周：完成知识蒸馏与三级决策实验，形成升级率—准确率—延迟曲线；",
"第10—11周：完成可靠性与自动学习闭环（新颖度门、温度标定、一致性校验、候选池、自动标注、增量微调与门禁）；",
"第12—14周：完成系统后端、前端界面与数据库实现，串联识别—指引—审核—回流；",
"第15—16周：完成功能与性能测试、长跑稳定性验证与可用性评估；",
"第17—19周：整理实验结果与图表，完成论文初稿；",
"第20—21周：根据指导教师意见修改论文，完成查重与格式规范；",
"第22—23周：准备预答辩与正式答辩材料；",
"第24周：根据答辩意见修改定稿并提交。",
]

REFS = [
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
"[12] SARI Z, BASUKI S. Transfer learning approaches for non-organic waste classification: experiments with MobileNet and VGG[J]. Kinetik, 2025, 10(4).",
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


def cell_paras(cell):
    return cell.paragraphs


def body_rpr(cell):
    for p in cell.paragraphs[1:]:
        if p.runs:
            rpr = p.runs[0]._element.find(qn("w:rPr"))
            if rpr is not None:
                return copy.deepcopy(rpr)
    return None


def fill_long(cell, lines, rpr):
    for p in list(cell.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    first = cell.paragraphs[0]
    if first.runs:
        first.runs[0].text = first.text
        for extra in first.runs[1:]:
            extra._element.getparent().remove(extra._element)
    for text in lines:
        p = cell.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = pf.first_line_indent
        pf.space_before = pf.space_before
        pf.space_after = pf.space_after
        pf.line_spacing = pf.line_spacing
        r = p.add_run(text)
        r.font.size = None
        if rpr is not None:
            r._element.insert(0, copy.deepcopy(rpr))


def set_cell_text(cell, text):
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
    rows = tb.rows
    set_cell_text(rows[0].cells[1], TITLE)
    set_cell_text(rows[1].cells[1], "计算机")
    set_cell_text(rows[3].cells[1], "社会实践")
    set_cell_text(rows[4].cells[1], "应用研究")

    fill_long(rows[5].cells[0], PURPOSE, body_rpr(rows[5].cells[0]))
    fill_long(rows[6].cells[0], STATUS, body_rpr(rows[6].cells[0]))
    fill_long(rows[7].cells[0], CONTENT, body_rpr(rows[7].cells[0]))
    fill_long(rows[8].cells[0], PLAN, body_rpr(rows[8].cells[0]))
    fill_long(rows[9].cells[0], REFS, body_rpr(rows[9].cells[0]))

    # 允许表格行跨页断行，避免内容被裁掉
    for row in rows:
        trPr = row._tr.get_or_add_trPr()
        cant = trPr.find(qn("w:cantSplit"))
        if cant is not None:
            trPr.remove(cant)

    d.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
