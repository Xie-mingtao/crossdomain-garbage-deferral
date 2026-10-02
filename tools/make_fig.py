# -*- coding: utf-8 -*-
"""技术路线图：文本尺寸自动适配外框，保证不溢出。"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(8.6, 8.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
fig.canvas.draw()
RENDERER = fig.canvas.get_renderer()
INV = ax.transData.inverted()

C_SRC, C_PREP, C_TEST, C_TRAIN, C_ANA, C_SYS = "#e8f1fb", "#f0f0f0", "#eaf3ea", "#f3ecf8", "#eaf6ee", "#fdf3e3"
PANELS = []          # (text_artist, box_w, box_h, group)


def panel(x, y, w, h, text, fc, fs=9.4, bold=False, group="wide", ec="#5b5b5b"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        linewidth=1.0, edgecolor=ec, facecolor=fc, mutation_aspect=1))
    t = ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
                fontsize=fs, linespacing=1.6,
                fontweight=("bold" if bold else "normal"), color="#1a1a1a")
    PANELS.append((t, w, h, group, fs, bold))
    return t


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
        mutation_scale=13, linewidth=1.1, color="#4a4a4a", shrinkA=0, shrinkB=0))


# ---------------- 版式 ----------------
panel(2, 88.5, 44, 9, "TrashNet（源域）\n6 类，2 527 张，实验室摆拍", C_SRC, 10.2, True, "small")
panel(54, 88.5, 44, 9, "RealWaste（目标域）\n真实填埋场，9 个真实类别", C_SRC, 10.2, True, "small")
arrow(24, 88.5, 24, 85.5); arrow(76, 88.5, 76, 85.5)

panel(6, 72.5, 88, 13, "类别对齐与数据划分\n"
                        "统一为 cardboard / glass / metal / paper / plastic / trash 六类\n"
                        "Food Organics、Vegetation、Textile Trash 三类转为 OOD 测试集\n"
                        "源域 70/15/15、目标域 60/20/20 划分，划分文件与 mapping_report.md 入库", C_PREP, 9.2, False, "wide")
arrow(50, 72.5, 50, 69.5)

panel(2, 59, 30, 10.5, "同域测试集\nTrashNet → TrashNet", C_TEST, 9.6, False, "small")
panel(35, 59, 30, 10.5, "跨域测试集\nTrashNet → RealWaste", C_TEST, 9.6, True, "small")
panel(68, 59, 30, 10.5, "OOD 测试集\n三个被排除的真实类别", C_TEST, 9.6, False, "small")
arrow(17, 59, 17, 55.5); arrow(50, 59, 50, 55.5); arrow(83, 59, 83, 55.5)

panel(6, 41.5, 88, 14, "轻量骨干微调与 logits 产物导出（训练在 Colab / Kaggle 完成）\n"
                        "EfficientNet-B0（ImageNet 预训练）微调；AdamW + 余弦退火 + 早停；3 个随机种子\n"
                        "统一导出 logits 产物（.npz）：概率矩阵、真实标签、样本编号与运行配置哈希", C_TRAIN, 9.2, False, "wide")
arrow(50, 41.5, 50, 38.5)

panel(2, 17.5, 30, 21, "M1 过度自信诊断\n\nECE / MCE / NLL / Brier\n可靠性图\n量化精度与校准的\n同步退化幅度", C_ANA, 9.4, False, "small")
panel(35, 17.5, 30, 21, "M2 评分与校准边界\n\nMSP / MC Dropout / 深度集成\n无校准 / 源域 TS / 目标域 TS\nSpearman 秩相关与 ΔAURC", C_ANA, 9.4, False, "small")
panel(68, 17.5, 30, 21, "M3 预算约束弃权\n\n随机复核 / MSP / MC Dropout\n/ 集成四种策略\n复核预算—系统精度曲线\n精度损失挽回比例", C_ANA, 9.4, False, "small")
arrow(17, 17.5, 17, 14); arrow(50, 17.5, 50, 14); arrow(83, 17.5, 83, 14)

panel(6, 1.5, 88, 12.5, "原型系统（方法验证载体）\n"
                         "ONNX Runtime CPU 推理 · Flask 推理接口\n"
                         "返回预测类别、原始置信度、校准后概率、不确定性分数与弃权决策\n"
                         "单页前端展示识别结果、不确定性指示与“转人工复核”提示（目标延迟 < 500 ms）", C_SYS, 9.2, False, "wide")

# ---------------- 文本自动适配 ----------------
def measure(t, fs):
    t.set_fontsize(fs)
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=RENDERER)
    (x0, y0), (x1, y1) = INV.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return abs(x1 - x0), abs(y1 - y0)


for t, w, h, group, fs, bold in PANELS:
    size = fs
    for _ in range(60):
        tw, th = measure(t, size)
        if tw <= w * 0.93 and th <= h * 0.88:
            break
        size *= 0.975
    t.set_fontsize(size)
    t._fit_size = size

# 同类面板取同一字号，保持版面一致
for group in ("wide", "small"):
    sizes = [t._fit_size for t, w, h, g, fs, b in PANELS if g == group]
    final = min(sizes)
    for t, w, h, g, fs, b in PANELS:
        if g == group:
            t.set_fontsize(final)
    print("%s group font size: %.2f" % (group, final))

fig.canvas.draw()
fig.savefig(r"D:\wood\tools\fig_route.png", dpi=240, bbox_inches="tight", facecolor="white")
print("saved")