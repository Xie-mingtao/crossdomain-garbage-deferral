# -*- coding: utf-8 -*-
"""Build the new 开题报告 docx by cloning the layout of the reference template.

All paragraph/table XML is deep-copied from the template document so that
typography (fonts, sizes, spacing, indents, borders) is byte-identical to the
template; only the text content, tables and the figure are replaced.
"""
import copy
import pathlib
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")

from docx import Document
from docx.shared import Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import qn, nsdecls

TPL = pathlib.Path(r"C:\Users\13399\Documents\Codex\2026-09-19\w\outputs\轻量化迁移学习驱动的垃圾投放引导系统研究与实现.docx")
FIG = pathlib.Path(r"D:\wood\tools\fig_route.png")
OUT = pathlib.Path(r"D:\wood\开题报告_跨域垃圾图像识别过度自信与选择性弃权.docx")

src = Document(str(TPL))
tp = list(src.element.body.iterchildren(qn("w:p")))
tt = list(src.element.body.iterchildren(qn("w:tbl")))


def clean(el):
    el = copy.deepcopy(el)
    for node in el.iter():
        for k in list(node.attrib):
            if k.endswith("}paraId") or k.endswith("}textId"):
                del node.attrib[k]
    return el


P = {
    "title": clean(tp[0]),        # 18pt bold 黑体, centered
    "h1": clean(tp[1]),           # 16pt bold 黑体
    "h2": clean(tp[11]),          # 15pt bold 黑体
    "body": clean(tp[2]),         # 12pt 宋体, justify, first line 480 twips
    "body0": clean(tp[49]),       # 12pt 宋体, no indent
    "outline1": clean(tp[50]),    # 12pt 宋体, first line 720 twips
    "ref": clean(tp[92]),         # hanging indent reference
    "caption": clean(tp[22]),     # figure caption: 12pt bold 黑体 centered
    "tblcaption": clean(tp[26]),  # table caption: 12pt bold 黑体 centered
    "spacer": clean(tp[5]),       # empty 16pt bold spacer paragraph
    "image": clean(tp[21]),       # centered image paragraph
}
TBL_PR = clean(tt[0].find(qn("w:tblPr")))
TBL_HDR_TC = clean(tt[0].findall(qn("w:tr"))[0].findall(qn("w:tc"))[0])
TBL_DAT_TC = clean(tt[0].findall(qn("w:tr"))[1].findall(qn("w:tc"))[0])


def make_para(kind, text, page_break=False):
    el = clean(P[kind])
    if page_break:
        pPr = el.find(qn("w:pPr"))
        pPr.insert(0, parse_xml('<w:pageBreakBefore %s/>' % nsdecls("w")))
    runs = el.findall(qn("w:r"))
    run = runs[0]
    for extra in runs[1:]:
        el.remove(extra)
    ts = run.findall(qn("w:t"))
    if not ts:
        run.append(parse_xml('<w:t %s xml:space="preserve"></w:t>' % nsdecls("w")))
        ts = run.findall(qn("w:t"))
    for extra in ts[1:]:
        run.remove(extra)
    ts[0].text = text
    ts[0].set(qn("xml:space"), "preserve")
    return el


def make_table(rows, widths_cm=None, total_twips=9005):
    ncols = len(rows[0])
    if widths_cm:
        cols = [int(round(w * 566.93)) for w in widths_cm]
        cols[-1] += total_twips - sum(cols)
    else:
        base = total_twips // ncols
        cols = [base] * ncols
        cols[-1] = total_twips - base * (ncols - 1)
    tbl = parse_xml('<w:tbl %s/>' % nsdecls("w"))
    tbl.append(copy.deepcopy(TBL_PR))
    grid = parse_xml('<w:tblGrid %s/>' % nsdecls("w"))
    for w in cols:
        grid.append(parse_xml('<w:gridCol %s w:w="%d"/>' % (nsdecls("w"), w)))
    tbl.append(grid)
    for ri, row in enumerate(rows):
        tc_tpl = TBL_HDR_TC if ri == 0 else TBL_DAT_TC
        tr = parse_xml('<w:tr %s><w:trPr><w:jc w:val="center"/></w:trPr></w:tr>' % nsdecls("w"))
        for ci, val in enumerate(row):
            tc = copy.deepcopy(tc_tpl)
            tc.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(cols[ci]))
            ps = tc.findall(qn("w:p"))
            for extra in ps[1:]:
                tc.remove(extra)
            para = ps[0]
            runs = para.findall(qn("w:r"))
            run = runs[0]
            for extra in runs[1:]:
                para.remove(extra)
            ts = run.findall(qn("w:t"))
            for extra in ts[1:]:
                run.remove(extra)
            ts[0].text = val
            ts[0].set(qn("xml:space"), "preserve")
            tr.append(tc)
        tbl.append(tr)
    return tbl
# --------------------------------------------------------------------------
# 正文内容
# --------------------------------------------------------------------------
B = []
B.append(("title", '跨域垃圾图像识别过度自信与选择性弃权'))

B.append(("h1", '1选题动机与背景'))
B.append(("body", '生活垃圾分类已从倡导阶段进入强制阶段，社区、商超、填埋场与分拣环节的自动化需求真实存在。深度学习在图像分类上的成熟，使得“拍照识别垃圾类别”在实验室数据上早已不是难题，主流卷积神经网络在公开垃圾图像数据集上的 Top-1 精度普遍达到 90% 以上。但真实分拣线与实验室数据之间仍存在三方面差异：一是分布差异，训练图像多在统一背景、统一光照下摆拍，真实场景则是填埋场、传送带与混合堆放，背景杂乱、光照不均、遮挡严重；二是类别差异，不同公开数据集的类别体系并不一致，跨数据集使用必须先做类别对齐；三是成本差异，现场误判是有代价的，把塑料混入纸类会污染整批回收物，而人工复核的人力始终有限。第三点引出核心矛盾：分拣系统既不可能全自动也不可能全人工，必须在“自动放过”与“交给人看”之间取舍，而作出这一判断的前提，是模型能够对自身预测的可靠性给出量化刻画。'))
B.append(("body", '技术层面，卷积神经网络与迁移学习为此提供了成熟方法。ImageNet 上预训练的 EfficientNet、ResNet、MobileNet 等模型已积累丰富的通用视觉特征，冻结底层、微调高层即可迁移到垃圾图像识别任务，显著降低数据采集成本；PyTorch、ONNX Runtime、Flask 等工具链成熟，便于把模型封装为可交互、可部署的系统。然而，一个被反复验证的现象是：深度模型在分布偏移下会出现过度自信——精度出现下降，置信度仍处于较高水平。Ovadia 等人对多种不确定性方法在数据集偏移下的系统评测表明，随着偏移程度加大，精度与校准质量同时恶化，温度缩放等事后校准方法的收益显著缩小。这意味着最需要警惕的失效模式并非单纯的识别错误，而是在识别错误的同时仍给出较高的置信度：此类样本不会被提交人工复核，系统将以高置信度输出错误结果。校准与选择性预测在通用视觉领域已有成熟方法，但在垃圾图像识别的跨域场景下几乎没有被系统研究过。'))
B.append(("body", '本课题拟建立并验证一个面向跨域垃圾图像识别的“校准诊断—不确定性评分—预算约束弃权”分析框架：以公开数据集构造可控的跨域评测场景，量化模型更换数据来源后的过度自信与校准退化；比较主流不确定性评分与事后校准方法在该场景下的有效边界；在人工复核预算约束下设计并比较弃权策略，给出复核预算与系统精度的对应关系；最后实现一个可运行的原型系统。课题价值体现在四个方面：理论上，把“校准在分布偏移下如何退化”这一通用问题放进有明确成本结构、可完全复现的场景中检验，提供量化证据并明确缓解方法的适用边界；应用上，回答“有限复核预算下系统能达到多少精度”，比单纯报告“模型精度 95%”更有决策价值；工程上，通过训练与分析解耦的产物契约与可复现流水线，保证结论可追溯、可复算；方法上，形成一套可复用的跨域可靠性评测流程，可推广至其他细粒度视觉分类任务。'))

B.append(("h1pb", '2选题来源'))
B.append(("body", '本课题为自主拟题，选题来自对垃圾分拣场景的观察、前期实验复现与系统文献调研。调研围绕四个问题展开：投放与分拣现场主要存在哪些识别困难；公开垃圾图像数据集能否直接用于真实场景；怎样的模型规模与训练策略能够在准确率与部署成本之间取得平衡；识别模型如何转化为一线可用的系统。前期已在 TrashNet 数据集上复现轻量迁移学习基线，并把在摆拍数据上训练得到的模型直接用于 RealWaste 真实填埋场图像试测，观察到如下现象：同分布测试精度尚可，而面对真实场景图像时精度明显下降，但模型输出的置信度仍处于较高水平。上述现象使研究关注点由单纯的精度提升，转向模型可靠性评估与人工复核决策。'))
B.append(("body", '前期调研形成四点基本认识。第一，真实场景背景复杂、光照多变，且不同数据集的类别设置存在差异，公开数据集不能直接照搬，跨数据集条件下的表现比同分布精度更有研究价值。第二，可用的数据规模与算力资源有限，从零训练大模型不具备可行性，迁移学习是更合适的技术路线，研究工作量应集中于实验设计、结果分析与结论的严谨性，而非模型结构的叠加。第三，仅完成模型训练价值有限，必须把模型封装为具备上传识别、不确定性提示、人工复核与统计功能的系统，才能体现完整的研究闭环。第四，研究问题应当聚焦且可证伪：本课题不设置对抗攻击实验，不开展主动学习模拟，也不引入训练稳定性尚不明确的证据深度学习，以保证研究建立在收敛性确定、结果可复现的方法之上。'))

B.append(("h1pb", '3选题思路与技术路线'))
B.append(("h2", '3.1拟解决的关键问题'))
B.append(("body", '本课题面向“实验室数据上训练、真实场景中部署”这一落差，构建“跨域评测—校准诊断—不确定性评分—预算约束弃权—原型验证”的研究主线，总体技术路线如图 3-1 所示。研究的核心不是提出新的网络结构，而是把一个可靠性问题在具体、可复现的场景中量化清楚。拟解决四个关键问题：K1，类别体系对齐，即 TrashNet 的 trash 与 RealWaste 的 Miscellaneous Trash 是否语义等价，本课题论证“残余杂项”的语义对齐关系，明确声明这是类别体系对齐而非外观对齐，并把该假设作为局限性写入论文；K2，小样本下校准指标的稳定性，期望校准误差依赖分箱，测试集不足时方差偏大，本课题将跨域测试集设为目标域的 20%，同时采用 15 等宽与 10 分位两种分箱方案，单箱样本少于 30 时与相邻箱合并，并报告 bootstrap 置信区间；K3，复核预算的定义方式，本课题定义“复核次数预算”（可复核样本比例，作为主结果）与“按类别风险加权的预算”（作为敏感性分析）两种口径；K4，类别空间与展示层的自洽性，模型词表只有 6 类，厨余、植被与纺织等类别并不存在，本课题不人为构造超出模型词表的预测结果，而是把 RealWaste 中被排除的 3 个真实类别转化为未知类测试集，用于评估拒识能力。'))
B.append(("body", '研究边界同样需要明确：本课题不提出新的神经网络理论结构，不从头训练大规模模型，不以提升跨域精度为目标，也不涉及对抗样本、主动学习与大模型微调等方向。跨域精度作为前提条件被如实报告——即使跨域精度偏低，本课题依然可以给出“模型是否过度自信、不确定性方法能否缓解、有限复核预算能挽回多少精度”的有效结论。所有关键差异以 bootstrap 置信区间与多随机种子为基础，避免单次运行的偶然性。'))
B.append(("image", ''))
B.append(("caption", '图3-1 本课题总体技术路线'))

B.append(("h2", '3.2数据集构建与类别对齐设计'))
B.append(("body", '本课题的数据基础由两个公开数据集构成。TrashNet 是该领域的经典基准，包含 cardboard、glass、metal、paper、plastic、trash 六个类别共 2527 张图像，均在受控条件下摆拍、背景统一。RealWaste 采集自真实垃圾填埋场，包含 9 个真实类别，图像背景与光照更接近实际场景。两个数据集的类别体系并不一致，需要先做类别对齐：cardboard、glass、metal、paper、plastic 五类按语义直接对应；TrashNet 的 trash 与 RealWaste 的 Miscellaneous Trash 均表示“残余杂项”，按语义对齐后保留；RealWaste 的 Food Organics、Vegetation 与 Textile Trash 在 TrashNet 中没有对应类别，将其从六分类任务中分离出来作为未知类测试集，用于评估模型遇到训练中从未见过的类别时能否拒绝识别，而不是给出一个高置信度的错误答案。类别对齐结果见表 3-1。'))
B.append(("tblcaption", '表3-1跨域类别对齐与数据划分'))
B.append(("table", [
    ['统一标签', 'TrashNet', 'RealWaste', '处理方式'],
    ['cardboard', 'cardboard', 'Cardboard', '保留'],
    ['glass', 'glass', 'Glass', '保留'],
    ['metal', 'metal', 'Metal', '保留'],
    ['paper', 'paper', 'Paper', '保留'],
    ['plastic', 'plastic', 'Plastic', '保留'],
    ['trash', 'trash', 'Miscellaneous Trash', '保留（需语义论证）'],
    ['—', '无', 'Food Organics', '移入未知类（OOD）测试集'],
    ['—', '无', 'Vegetation', '移入未知类（OOD）测试集'],
    ['—', '无', 'Textile Trash', '移入未知类（OOD）测试集'],
], [1.8, 4.6, 4.6, 4.8]))
B.append(("body", '主实验采用定向迁移设定，即用 TrashNet（实验室摆拍）训练、在 RealWaste（真实场景）测试，因为该方向对应“实验室训练、现场部署”的实际问题；反向迁移需要先丢弃类别才能完成对齐，只作为补充验证，不作为主线。所有数量以脚本统计结果为准，不预设具体数值，脚本须输出 mapping_report.md，记录各来源各类别的原始数量、被排除类别的数量、过滤后总数与各划分规模。源域按 70%、15%、15% 划分训练集、验证集与测试集；目标域按 60%、20%、20% 划分，测试集取 20% 是为了缓解小样本条件下校准指标的方差。划分文件随代码入库，保证任何人可以复现同一评测协议。'))
B.append(("h2", '3.3不确定性评分与事后校准'))
B.append(("body", '本课题比较四条获取不确定性的主流路线：最大软概率（MSP）直接取 softmax 最大值作为置信度，没有额外推理成本，作为基线；MC Dropout 在推理阶段保持 dropout 并做 T=10 次前向，以预测熵或多次前向的方差作为不确定性；深度集成独立训练 3 个成员，成员差异来自随机种子、数据顺序与增强强度分档，以成员分歧衡量不确定性；温度缩放作为事后校准组件，可以叠加在上述任一种评分之上。各方法的推理成本与在本课题中的角色见表 3-2。'))
B.append(("tblcaption", '表3-2不确定性评分方法对比'))
B.append(("table", [
    ['方法', '核心思想', '推理成本', '在本课题中的角色'],
    ['MSP', '取 softmax 最大值作为置信度', '×1', '基线评分'],
    ['MC Dropout', '推理时保持 dropout，T=10 次前向取预测熵', '×10', '与深度集成对比的近似贝叶斯方案'],
    ['深度集成', '3 个成员独立训练，以成员分歧衡量不确定性', '×3', '主推评分方法'],
    ['温度缩放', '在验证集上学习标量温度，重新缩放 logits', '可忽略', '事后校准组件，可叠加于上述评分'],
], [2.2, 5.6, 1.8, 6.2]))
B.append(("body", '温度缩放设置三种方案，是本课题的关键实验设计之一：不校准（基线）、源域温度（在 TrashNet 验证集上学习温度参数）、目标域温度（在 RealWaste 验证集上学习，作为 oracle 上界）。第二与第三种方案之间的差距，直接量化了“如果拿得到目标域标注，校准能多赚多少”，也就是目标域验证数据的价值上界，该对比实验成本低、结论明确，具有实际意义。此外，本课题将显式报告校准前后的 Spearman 秩相关与 ΔAURC，说明温度缩放在二分类下严格保序、在多分类下不严格保序这一性质，并解释其数学原因，避免把正常的排序变化误判为实现错误。'))

B.append(("h2", '3.4预算约束下的人工复核弃权决策'))
B.append(("body", '给定人工复核预算 B，即本次可以复核的样本比例，弃权决策按如下流程执行：先按不确定性分数从高到低排序，再把排序靠前的 B% 样本交给人工复核，其余样本自动通过；系统精度由自动通过部分的识别精度与人工复核部分的收益共同决定，复核员的判定精度记为 h，主结果取 h=1.0，并对 h=0.9 与 h=0.95 做敏感性分析。对照策略包括随机复核（基线）、MSP 弃权、MC Dropout 弃权与集成弃权四种。'))
B.append(("body", '本课题的结论以复核预算—系统精度曲线的形式给出，而不给出单一的最佳复核比例：复核比例由运营方结合人力成本与误判代价自行确定，研究能够给出的硬结论形式是“要挽回某一比例的跨域精度损失，按不确定性挑样只需复核前百分之几，而随机挑样需要百分之几十”，即不确定性选样能够节省多少复核量。为贴近运营实际，除复核次数预算外，还引入按类别风险加权的预算口径做敏感性分析，即当有害类别或被污染类别的误判代价更高时，预算应当优先分配给这些类别。'))

B.append(("h2", '3.5原型系统设计与实现'))
B.append(("body", '原型系统用于验证研究方法在实际软件环境中的可实施性，不作为本课题的主要研究贡献。系统将微调后的模型导出为 ONNX 格式，采用 ONNX Runtime 在 CPU 上推理；后端基于 Flask 提供预测接口，返回预测类别、原始置信度、校准后概率、不确定性分数与弃权决策；前端为单页界面，展示待识别图片、预测结果、不确定性指示以及“转人工复核”提示，并记录复核结果用于统计。单张图像的 CPU 推理延迟目标设定为 500 毫秒以内，实测值在论文中如实报告。'))
B.append(("body", '系统实现遵循一条关键架构决定：训练与推理在 Colab 或 Kaggle 上完成，但所有分析只读取导出的 logits 产物文件（.npz），不依赖深度学习框架。这样一来，校准、选择性预测、统计检验与绘图全部可以在本机复现，实验可追溯、可复算；该设计同时保证模型替换或骨干升级不会破坏分析流程，构成本课题的一项工程实现贡献。'))

B.append(("h2", '3.6实验方案设计'))
B.append(("body", '围绕上述研究内容，本课题设计七组实验，覆盖现象观测、方法对比、决策分析与工程效率四个层面，实验矩阵见表 3-3。'))
B.append(("tblcaption", '表3-3实验矩阵'))
B.append(("table", [
    ['编号', '实验内容', '数据', '对照', '主要产出'],
    ['E1', '跨域校准诊断', 'TrashNet→TrashNet 与 TrashNet→RealWaste', '无（描述性）', '精度与 ECE 的退化幅度'],
    ['E2', '评分方法对比', '跨域测试集', 'MSP / MC Dropout / 深度集成', '风险—覆盖率曲线与 AURC'],
    ['E3', '事后校准增益', '跨域测试集', '无校准 / 源域温度 / 目标域温度', 'ECE 下降幅度与 oracle 差距'],
    ['E4', '保序性量化', '跨域测试集', '校准前与校准后', 'Spearman 秩相关与 ΔAURC'],
    ['E5', '预算约束弃权', '跨域测试集', '随机复核与三种不确定性策略', '复核预算—系统精度曲线'],
    ['E6', '未知类拒识', '三个被排除的真实类别', '—', 'AUROC 与 FPR@95TPR'],
    ['E7', '效率基准', '单张图像', '—', 'ONNX Runtime CPU 推理延迟'],
], [1.5, 3.0, 3.8, 4.0, 3.5]))
B.append(("body", '评价指标分五类：精度类指标包括 Top-1 准确率与宏平均 F1；校准类指标包括期望校准误差（ECE）、最大校准误差（MCE，仅作辅助，跨域测试集样本量偏小时明确声明不作为判据）、负对数似然（NLL）、Brier 分数与可靠性图；选择性预测类指标包括风险—覆盖率曲线、AURC、达到 95% 精度所需的覆盖率以及给定覆盖率下的精度；弃权决策类指标包括各复核预算下的系统精度与精度挽回比例；拒识类指标包括 AUROC 与 FPR@95TPR。所有关键差异使用 1000 次 bootstrap 重采样，以差值的 95% 置信区间是否跨 0 作为判据。'))
B.append(("body", '可复现性方面，固定 Python、NumPy 与深度学习框架的随机种子，运行标识中包含配置哈希，数据划分文件入库，提供一键复跑脚本，全部图表由脚本生成、不做手工修饰。'))

B.append(("h2", '3.7技术选型、部署环境与开发路线'))
B.append(("body", '技术选型：模型训练使用 Python 与 PyTorch，在 Colab 或 Kaggle 的免费 GPU 上完成；数据分析使用 NumPy、SciPy、scikit-learn 与 Matplotlib，在本机 Anaconda 环境完成；推理与部署使用 ONNX Runtime 与 Flask，前端为轻量单页界面；代码与实验配置使用 git 管理。部署环境：开发与实验阶段在本机（Windows 11）完成，训练环节在云端完成；EfficientNet-B0 单次微调约需 5 至 15 分钟，全部实验预估占用 8 至 15 GPU 小时，处于免费额度可以承受的范围。已知限制是本机没有深度学习框架的运行环境，训练路径无法在本地验证，这也是必须坚持 logits 产物契约、把训练与分析彻底解耦的直接原因。'))
B.append(("tblcaption", '表3-4开发与写作进度安排'))
B.append(("table", [
    ['阶段', '周次', '主要任务与交付物'],
    ['开发与实验', '第 1 周', '环境搭建、数据下载与类别对齐脚本；产出 mapping_report.md 与划分文件'],
    ['开发与实验', '第 2 周', '基线训练与温度缩放，打通端到端最小闭环'],
    ['开发与实验', '第 3 周', 'MC Dropout 与 3 成员深度集成实现'],
    ['开发与实验', '第 4 周', '跨域校准诊断（E1）与事后校准对比（E3、E4）'],
    ['开发与实验', '第 5 周', '预算约束弃权实验（E5），产出复核预算—精度曲线'],
    ['开发与实验', '第 6 周', '未知类拒识（E6）与效率基准（E7）'],
    ['开发与实验', '第 7 周', '补充随机种子与消融实验，冻结核心结果表'],
    ['开发与实验', '第 8 周', '原型系统集成与演示录制'],
    ['论文写作', '第 9 周', '论文详细提纲定稿，图表编号冻结'],
    ['论文写作', '第 10—13 周', '各章初稿与中文论文全稿 v1'],
    ['论文写作', '第 14—16 周', '论文修订与图表复核，形成全稿 v2'],
    ['论文写作', '第 17 周', '查重、格式与参考文献核对'],
    ['论文写作', '第 18—20 周', '缓冲期、论文定稿与补充实验'],
], [2.9, 2.6, 10.3]))
B.append(("body", '整体进度按 20 周安排，其中前 8 周为开发与实验，后 12 周为论文写作与成果整理，相对于学校的提交节点留有余量。第 1 周即完成类别对齐脚本与划分文件，保证后续所有实验共享同一评测协议；第 7 周冻结核心结果表，此后不再引入新方法，避免实验范围失控。'))

B.append(("h2", '3.8预期成果'))
B.append(("body", '预期完成四项成果：中文毕业论文一篇；包含一键复跑脚本与完整实验配置的可复现代码仓库一个；基于 ONNX 与 Web 界面、具备不确定性提示与人工复核功能的可运行原型系统一个；可公开的数据划分文件与 logits 产物一套，供复现与再分析。'))
B.append(("h1pb", '4相关文献综述与分析'))
B.append(("h2", '4.1文献检索过程'))
B.append(("body", '检索工具：中文文献使用中国知网（CNKI）与万方数据知识服务平台，英文文献使用 arXiv API、Crossref 与 Semantic Scholar 开放接口。检索关键词与检索式：中文关键词包括垃圾分类、图像分类、迁移学习、不确定性校准、选择性预测、分布偏移与人机协同；英文检索式包括 waste image classification、garbage classification、selective classification 与 distribution shift 的组合、calibration 与 distribution shift 的组合以及 learning to defer。检索范围与筛选流程：数据集与奠基性文献不限发表时间，方法类与综述类文献以近五年为主；检索结果先按标题与摘要初筛，再按全文复核，并顺向、反向追踪参考文献。表 4-1 给出的是在 arXiv 平台上按全字段检索的实测命中数，检索日期为 2026 年 10 月 2 日。'))
B.append(("tblcaption", '表4-1arXiv平台实测检索命中统计'))
B.append(("table", [
    ['检索式（arXiv 全字段检索）', '命中数', '复核方式'],
    ['waste image classification', '3', '逐条阅读全部命中结果'],
    ['garbage classification', '8', '逐条阅读全部命中结果'],
    ['waste classification', '33', '按相关度排序阅读全部标题与摘要'],
    ['selective classification AND distribution shift', '6', '逐条阅读全文并追踪其引用'],
    ['calibration AND distribution shift', '504', '抽取综述与近三年高相关文献阅读'],
    ['learning to defer', '65', '抽取人机协同弃权相关文献阅读'],
], [7.6, 1.8, 6.4]))
B.append(("body", '检索结果说明本课题所处的位置：垃圾图像识别方向的预印本命中数本身并不大，把选择性预测与分布偏移组合检索时仅有 6 条，而 calibration 与 distribution shift 的组合虽有 504 条，但绝大多数面向通用视觉或自然语言任务。需要说明的是，垃圾图像识别的大量成果发表在期刊而非预印本平台，上述数字只反映预印本平台的分布，因此正式开题前还将在 Web of Science 与 Scopus 上补充检索，进一步确认近一两年没有直接竞争的工作。即便如此，现有检索结果已经显示：垃圾图像识别与模型可靠性两个方向之间的交叉地带仍是空白，本课题的落点具有明确的空白性。'))

B.append(("h2", '4.2研究现状分析'))
B.append(("h2", '4.2.1垃圾图像自动识别'))
B.append(("body", '该方向的数据基础主要由 TrashNet 与 RealWaste 两个公开数据集构成。TrashNet 于 2016 年发布，包含 6 类共 2527 张摆拍图像，长期作为该领域的评测基准；RealWaste 于 2023 年发布，采集自真实垃圾填埋场，其类别设置与图像条件更接近实际场景。围绕这两个数据集，已有工作从改进卷积网络结构、引入迁移学习、数据增强与类别不平衡处理等角度持续提升同分布测试集上的精度。近期两篇系统综述梳理了市政固废管理与固废分类中的深度学习应用，指出现有研究的共同特征是模型结构不断更新，而评价指标高度同质化：几乎全部聚焦于同分布测试集上的准确率、精确率、召回率与 F1。这一现状意味着，领域内对“模型在更换数据来源之后还准不准、是否诚实”这一问题的关注明显不足。'))
B.append(("h2", '4.2.2分布偏移下的模型可靠性'))
B.append(("body", 'Ovadia 等人对多种不确定性方法在数据集偏移下的表现进行了系统评测，是本课题最重要的经验依据。其结论包括：随着偏移程度加大，精度与校准质量同时恶化；温度缩放等事后校准方法的收益在偏移下显著缩小；深度集成的表现相对最稳健，但训练成本成倍增加。在目标检测任务上，Munir 等人给出了同构的证据，域偏移会破坏校准，需要针对性的缓解手段。这些工作共同确认了“偏移下校准退化”这一现象的存在，但其在具体应用场景中的退化幅度与可缓解边界仍需针对性的量化研究，这正是本课题要补充的部分。'))
B.append(("h2", '4.2.3不确定性量化与事后校准'))
B.append(("body", '获取不确定性评分的主流路线包括最大软概率、MC Dropout、深度集成与证据深度学习四条。事后校准方面，温度缩放是最常用的轻量方案，在验证集上学习一个标量温度来重新缩放 logits，评测工具可以参考文献中的 Uncertainty Toolbox。其中存在一个在实现中容易被忽略的技术细节：温度缩放是单调变换，二分类下严格保序，因而风险—覆盖率曲线不变；但在多分类下并不严格保序。本课题将显式量化这一点，报告校准前后的 Spearman 秩相关与 ΔAURC，并说明其数学原因，既提升方法学严谨度，也避免被误认为实现错误。'))
B.append(("h2", '4.2.4选择性预测与人机协同弃权'))
B.append(("body", '选择性预测允许模型在缺乏把握时弃权，用覆盖率换取精度。Geifman 与 El-Yaniv 提出了选择性分类的基本框架与风险—覆盖率评价体系；Madras 等人与 Mozannar、Sontag 把“人”显式建模为专家，学习何时把样本交给专家；Park 等人用共形预测在协变量偏移下构造具有覆盖保证的预测集；Liang 等人在 2024 年专门研究了分布偏移下的选择性分类；Kwon 与 Kim 在 2026 年把弃权成本显式建模，用于临床分诊场景。方法体系已经相对成熟，但仍存在两处可以利用的空白：这些方法很少在视觉分拣这一具体场景中被验证；现有工作多把专家成本抽象为常数，而实际运营中更自然的约束是总预算，以预算为约束的决策分析仍不充分。'))

B.append(("h2", '4.3研究述评与本课题切入点'))
B.append(("body", '综合以上文献可以看出三个具体空白：垃圾图像识别研究普遍不报告跨域场景下的校准质量；该领域基本没有引入选择性预测与弃权决策；现有弃权研究较少以人工复核预算这一运营约束来组织决策分析。本课题的切入点由此确定：以轻量迁移学习模型为对象，整合跨域评测协议与不确定性评分，量化过度自信与校准退化；以人工复核预算为约束，给出可以直接指导运营的复核预算—精度曲线；并以原型系统验证方法的可用性。轻量化模型在本课题中不是研究目标，而是保证实验可以在有限算力下完成、结论可复现的前提条件。'))

B.append(("h1pb", '5论文主体结构框架'))
B.append(("body0", '第1章绪论'))
B.append(("outline1", '1.1研究背景与意义'))
B.append(("outline1", '1.2国内外研究现状'))
B.append(("outline1", '1.3主要研究内容与贡献'))
B.append(("outline1", '1.4论文组织结构'))
B.append(("body0", '第2章相关理论与关键技术'))
B.append(("outline1", '2.1卷积神经网络与迁移学习'))
B.append(("outline1", '2.2不确定性量化与事后校准'))
B.append(("outline1", '2.3选择性预测与弃权决策'))
B.append(("outline1", '2.4评价指标与统计检验方法'))
B.append(("body0", '第3章跨域垃圾图像识别的过度自信诊断'))
B.append(("outline1", '3.1数据集构建与类别对齐'))
B.append(("outline1", '3.2模型与训练设置'))
B.append(("outline1", '3.3跨域评测协议'))
B.append(("outline1", '3.4校准退化结果与分析'))
B.append(("body0", '第4章不确定性评分与事后校准的有效边界'))
B.append(("outline1", '4.1评分方法的实现与对比'))
B.append(("outline1", '4.2源域温度与目标域温度对比'))
B.append(("outline1", '4.3保序性量化'))
B.append(("outline1", '4.4结果与讨论'))
B.append(("body0", '第5章预算约束下的人工复核弃权策略'))
B.append(("outline1", '5.1人工复核预算建模'))
B.append(("outline1", '5.2弃权策略设计'))
B.append(("outline1", '5.3复核预算—系统精度曲线'))
B.append(("outline1", '5.4敏感性分析与运营启示'))
B.append(("body0", '第6章原型系统设计与实现'))
B.append(("outline1", '6.1需求分析与总体架构'))
B.append(("outline1", '6.2 logits 产物契约与训练分析解耦'))
B.append(("outline1", '6.3弃权推理接口与前端实现'))
B.append(("outline1", '6.4系统测试与效率基准'))
B.append(("body0", '第7章总结与展望'))
B.append(("outline1", '7.1工作总结'))
B.append(("outline1", '7.2研究不足'))
B.append(("outline1", '7.3后续展望'))
B.append(("h1pb", '6创新点与可行性分析'))
B.append(("body", '本课题的创新主要体现在三个方面。第一，场景级贡献：在垃圾图像识别的跨域场景下系统量化校准退化与过度自信，补充该领域缺失的可靠性评价维度，并给出可复现的评测协议与产物契约。第二，决策级贡献：把人工复核预算作为显式约束引入弃权决策，输出复核预算—系统精度曲线，回答在给定复核人力投入下系统可达到何种精度这一运营问题，而非停留在单一精度指标上。第三，设计级贡献：把被排除的 3 个真实类别转化为未知类测试集，在零额外采集成本的前提下获得拒识能力的评测数据；同时提出源域温度与目标域温度的对比设计，量化目标域标注的价值上界。需要说明的是，本课题的创新属于“在具体场景下完成此前缺失的系统量化研究”，不声称提出新的算法结构。'))
B.append(("body", '本课题具有较好的可行性。数据层面，TrashNet 与 RealWaste 均为公开学术数据集，引用规范明确，第 1 周即可确认使用条款与引用要求，不涉及隐私与伦理审查。算力层面，训练可以在 Colab 或 Kaggle 的免费 GPU 上完成，单次微调 5 至 15 分钟，全部实验预估 8 至 15 GPU 小时；分析与绘图在本机完成，不依赖 GPU。方法层面，校准、选择性预测与弃权决策的核心实现以数组运算与统计检验为主，技术路线明确；研究工作的重点在于实验设计的严密性、结果呈现的清晰性与结论表述的严谨性，而非提出新的算法结构。时间层面，按 20 周安排，其中 8 周开发、12 周写作，相对于学校的提交节点留有余量。基础条件方面，已具备 Python 与 NumPy 数据处理、Matplotlib 绘图以及复现 PyTorch 图像分类训练流程的能力，能够满足本课题的实施要求。'))
B.append(("body", '可能遇到的困难及应对如下。其一，本机缺少深度学习框架的运行环境，训练路径无法在本地验证，解决方式是把训练全部放在云端，本地只做分析与绘图，并用合成 logits 做单元测试以保证分析代码正确。其二，跨域精度可能偏低（例如宏平均 F1 低于 60%），以精度提升为核心的研究思路将难以展开，解决方式是预先设定研究重心的调整方案：若精度过低，论文重心由精度提升转为校准退化研究，并将跨域精度作为前提条件如实报告。其三，目标域测试集偏小导致期望校准误差方差偏大，解决方式是测试集取 20%、采用双分箱策略、单箱样本不足时合并、报告 bootstrap 置信区间，并明确不把最大校准误差作为判据。其四，温度缩放在多分类下不保序，可能被误认为实现有误，解决方式是显式报告秩相关与 ΔAURC，并在方法章节说明数学原因。其五，时间可能被课程与考试挤占，解决方式是保留第 7 周与第 18 至 20 周作为缓冲，实验冻结后不再引入新方法。'))

B.append(("h1pb", '7参考文献'))
REFS = [
    '[1] SINGLE S, IRANMANESH S, RAAD R. RealWaste: a novel real-life data set for landfill waste classification using deep learning[J]. Information, 2023, 14(12): 633. DOI: 10.3390/info14120633.',
    '[2] THUNG G, YANG M. Classification of trash for recyclability status[R]. Stanford: Stanford University, 2016.',
    '[3] GUO C, PLEISS G, SUN Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning. PMLR, 2017. arXiv:1706.04599.',
    '[4] GAL Y, GHAHRAMANI Z. Dropout as a Bayesian approximation: representing model uncertainty in deep learning[C]//Proceedings of the 33rd International Conference on Machine Learning. PMLR, 2016. arXiv:1506.02142.',
    '[5] LAKSHMINARAYANAN B, PRITZEL A, BLUNDELL C. Simple and scalable predictive uncertainty estimation using deep ensembles[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017. arXiv:1612.01474.',
    '[6] SENSOY M, KAPLAN L, KANDEMIR M. Evidential deep learning to quantify classification uncertainty[C]//Advances in Neural Information Processing Systems 31. Montreal: Curran Associates, 2018. arXiv:1806.01768.',
    '[7] HENDRYCKS D, GIMPEL K. A baseline for detecting misclassified and out-of-distribution examples in neural networks[C]//Proceedings of the 5th International Conference on Learning Representations. Toulon: ICLR, 2017. arXiv:1610.02136.',
    '[8] OVADIA Y, FERTIG E, REN J, et al. Can you trust your model’s uncertainty? Evaluating predictive uncertainty under dataset shift[C]//Advances in Neural Information Processing Systems 32. Vancouver: Curran Associates, 2019. arXiv:1906.02530.',
    '[9] CHUNG Y, CHAR I, GUO H, et al. Uncertainty Toolbox: an open-source library for assessing, visualizing, and improving uncertainty quantification[R]. 2021. arXiv:2109.10254.',
    '[10] GEIFMAN Y, EL-YANIV R. Selective classification for deep neural networks[C]//Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017. arXiv:1705.08500.',
    '[11] MADRAS D, PITASSI T, ZEMEL R. Predict responsibly: improving fairness and accuracy by learning to defer[C]//Advances in Neural Information Processing Systems 31. Montreal: Curran Associates, 2018. arXiv:1711.06664.',
    '[12] MOZANNAR H, SONTAG D. Consistent estimators for learning to defer to an expert[C]//Proceedings of the 37th International Conference on Machine Learning. PMLR, 2020. arXiv:2006.01862.',
    '[13] PARK S, DOBRIBAN E, LEE I, et al. PAC prediction sets under covariate shift[C]//Proceedings of the 10th International Conference on Learning Representations. ICLR, 2022. arXiv:2106.09848.',
    '[14] LIANG H, PENG L, SUN J. Selective classification under distribution shifts[R]. 2024. arXiv:2405.05160.',
    '[15] MUNIR M A, KHAN M H, SARFRAZ S, et al. Towards improving calibration in object detection under domain shift[C]//Advances in Neural Information Processing Systems 35. New Orleans: Curran Associates, 2022. DOI: 10.52202/068431-2805.',
    '[16] KWON H, KIM D J. Conformal selective prediction with cost-aware deferral for safe clinical triage under distribution shift[J]. Scientific Reports, 2026. DOI: 10.1038/s41598-026-40637-w.',
    '[17] DAWAR I, SRIVASTAVA A, SINGAL M, et al. A systematic literature review on municipal solid waste management using machine learning and deep learning[J]. Artificial Intelligence Review, 2025. DOI: 10.1007/s10462-025-11196-9.',
    '[18] NECOCHEA-CHAMORRO J I. A systematic review of CNN architectures and evaluation metrics in solid waste classification using deep learning[J]. TEM Journal, 2026, 15(2). DOI: 10.18421/tem152-81.',
]
for r in REFS:
    B.append(("ref", r))

# --------------------------------------------------------------------------
# 组装文档
# --------------------------------------------------------------------------
OUT.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(str(TPL), str(OUT))
doc = Document(str(OUT))
body = doc.element.body
sect = body.find(qn("w:sectPr"))
for child in list(body):
    if child is not sect:
        body.remove(child)


def add(el):
    sect.addprevious(el)
    return el


for item in B:
    kind = item[0]
    text = item[1]
    widths = item[2] if len(item) > 2 else None
    if kind == "table":
        add(make_table(text, widths))
    elif kind == "h1pb":
        add(make_para("h1", text, page_break=True))
    elif kind == "image":
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(FIG), width=Cm(15.5))
        sect.addprevious(p._p)
    else:
        add(make_para(kind, text))

# drop image relationships that are no longer referenced (the template's own figure)
used = set()
for el in body.iter(qn("a:blip")):
    rid = el.get(qn("r:embed"))
    if rid:
        used.add(rid)
for rid, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith("/image") and rid not in used:
        doc.part.drop_rel(rid)

doc.save(str(OUT))
print("saved:", OUT, OUT.stat().st_size)