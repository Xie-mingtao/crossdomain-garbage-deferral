"""tools/thesis_diagrams.py - 生成论文第 3/4 章的用例图、总体架构图与 E-R 图。

输出到 artifacts/thesis/：fig3_1_usecase.png、fig4_1_architecture.png、fig4_2_er.png。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Ellipse

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parents[1] / "artifacts/thesis"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#F1F5F9", ec="#334155", fs=8.5, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=0.9, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, xy1, xy2, color="#475569"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.8, color=color, shrinkA=2, shrinkB=2))


def use_case():
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=220)
    ax.set_xlim(0, 1.18); ax.set_ylim(0, 1); ax.axis("off")
    actors = [("社区居民", 0.82), ("分拣线操作员", 0.58), ("审核员", 0.34), ("管理员", 0.12)]
    for name, y in actors:
        box(ax, 0.02, y - 0.045, 0.17, 0.09, name, fc="#E2E8F0", fs=9.0)
    cases = [
        ("拍照识别与投放建议", 0.86, 0.84, [0]),
        ("查看四类/细类与分拣指令", 0.84, 0.68, [1]),
        ("临时区人工分拣/标注", 0.82, 0.52, [1, 2]),
        ("人工复核与纠正", 0.84, 0.36, [2]),
        ("导出临时区标注表", 0.82, 0.20, [2, 3]),
        ("查看统计与模型卡", 0.82, 0.04, [3]),
    ]
    for text, x, y, who in cases:
        ax.add_patch(Ellipse((x + 0.07, y + 0.035), 0.34, 0.085, facecolor="#ECFDF5",
                             edgecolor="#0F766E", linewidth=0.9))
        ax.text(x + 0.07, y + 0.035, text, ha="center", va="center", fontsize=7.6)
        for i in who:
            arrow(ax, (0.19, actors[i][1]), (x - 0.06, y + 0.035), color="#94A3B8")
    fig.tight_layout()
    p = OUT / "fig3_1_usecase.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def architecture():
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=220)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.04, 0.79, 0.92, 0.15, "应用层：社区投放页 + 分拣线看板（共用同一套服务）",
        fc="#E0F2FE", fs=9.4, bold=True)
    box(ax, 0.04, 0.56, 0.92, 0.18, "", fc="#F0FDF4")
    ax.text(0.5, 0.705, "服务层：Flask REST", ha="center", va="center", fontsize=9.4, fontweight="bold")
    for i, t in enumerate(["/classify", "/review/*", "/classifier_card", "/review/temp_zone.csv"]):
        box(ax, 0.07 + i * 0.225, 0.585, 0.20, 0.055, t, fc="#FFFFFF", fs=8.2)
    box(ax, 0.04, 0.30, 0.92, 0.20, "", fc="#FEF3C7")
    ax.text(0.5, 0.455, "模型层：单模型多任务 + 三级决策", ha="center", va="center",
            fontsize=9.4, fontweight="bold")
    box(ax, 0.07, 0.325, 0.26, 0.075, "T1 MobileNetV3-L\nFP16 8.07 MB", fc="#FFFFFF", fs=7.9)
    box(ax, 0.37, 0.325, 0.26, 0.075, "T2 EfficientNet-B0\nFP16 7.72 MB", fc="#FFFFFF", fs=7.9)
    box(ax, 0.67, 0.325, 0.26, 0.075, "温度标定 / 新颖度门 / TTA", fc="#FFFFFF", fs=7.9)
    box(ax, 0.04, 0.06, 0.92, 0.15, "数据层：SQLite（WAL）审核与原型 · ONNX 模型与配置 · 训练/评测产物",
        fc="#F1F5F9", fs=9.4, bold=True)
    for y1, y2, lab in ((0.79, 0.74, "HTTP / JSON"), (0.56, 0.50, "一次前向"), (0.30, 0.21, "读写 / 加载")):
        arrow(ax, (0.5, y1), (0.5, y2))
        ax.text(0.52, (y1 + y2) / 2, lab, fontsize=7.6, color="#475569", va="center")
    fig.tight_layout()
    p = OUT / "fig4_1_architecture.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def er():
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=220)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.03, 0.58, 0.24, 0.14, "样本\nsha1 / 路径 / 标注", fc="#E0F2FE", fs=8.8, bold=True)
    box(ax, 0.63, 0.60, 0.26, 0.14, "审核记录\n预测 / 人工 / 状态", fc="#F0FDF4", fs=8.8, bold=True)
    box(ax, 0.63, 0.33, 0.26, 0.14, "原型特征\nsha1 / 维度 / 向量", fc="#FEF3C7", fs=8.8, bold=True)
    box(ax, 0.03, 0.31, 0.24, 0.14, "候选样本\n触发 / 标签 / 状态", fc="#FCE7F3", fs=8.8, bold=True)
    box(ax, 0.36, 0.10, 0.24, 0.12, "新类词表\nname / n / coarse", fc="#F1F5F9", fs=8.6, bold=True)
    arrow(ax, (0.27, 0.65), (0.63, 0.68))
    ax.text(0.45, 0.70, "1 : 1", ha="center", fontsize=7.5, color="#334155")
    arrow(ax, (0.27, 0.62), (0.63, 0.40))
    ax.text(0.45, 0.46, "1 : 1", ha="center", fontsize=7.5, color="#334155")
    arrow(ax, (0.15, 0.58), (0.15, 0.45))
    ax.text(0.17, 0.51, "沉淀", fontsize=7.2, color="#334155")
    arrow(ax, (0.27, 0.38), (0.36, 0.18))
    ax.text(0.29, 0.29, "归属", fontsize=7.2, color="#334155")
    fig.tight_layout()
    p = OUT / "fig4_2_er.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def store(ax, x, y, w, h, text, fs=8.2):
    """数据存储符号：双横线开口矩形（用矩形 + 顶部双线近似）。"""
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.01",
                       linewidth=1.0, edgecolor="#334155", facecolor="#F8FAFC")
    ax.add_patch(p)
    ax.plot([x + 0.01, x + w - 0.01], [y + h - 0.018, y + h - 0.018],
            color="#334155", lw=0.8)
    ax.text(x + w / 2, y + h / 2 - 0.005, text, ha="center", va="center", fontsize=fs)


def dfd_top():
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=220)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.78, 0.17, 0.10, "社区居民", fc="#E0F2FE", fs=9.0)
    box(ax, 0.02, 0.47, 0.17, 0.10, "分拣线操作员", fc="#E0F2FE", fs=8.6)
    box(ax, 0.02, 0.18, 0.17, 0.10, "审核员", fc="#E0F2FE", fs=9.0)
    box(ax, 0.79, 0.78, 0.18, 0.10, "投放建议", fc="#ECFDF5", fs=9.0)
    box(ax, 0.79, 0.47, 0.18, 0.10, "分拣指令", fc="#ECFDF5", fs=9.0)
    box(ax, 0.79, 0.18, 0.18, 0.10, "统计/模型卡", fc="#ECFDF5", fs=8.6)
    box(ax, 0.34, 0.34, 0.30, 0.30, "P0\n垃圾投放引导\n与分拣系统", fc="#FEF3C7", fs=9.6, bold=True)
    store(ax, 0.31, 0.10, 0.15, 0.09, "D1 模型库")
    store(ax, 0.52, 0.10, 0.19, 0.09, "D2 审核/样本库")
    arrow(ax, (0.19, 0.83), (0.34, 0.58)); ax.text(0.24, 0.75, "照片", fontsize=7.2, color="#475569")
    arrow(ax, (0.19, 0.52), (0.34, 0.49)); ax.text(0.24, 0.54, "现场图像", fontsize=7.2, color="#475569")
    arrow(ax, (0.19, 0.23), (0.34, 0.38)); ax.text(0.23, 0.27, "人工标注", fontsize=7.2, color="#475569")
    arrow(ax, (0.64, 0.58), (0.79, 0.83)); ax.text(0.68, 0.75, "四类/细类", fontsize=7.2, color="#475569")
    arrow(ax, (0.64, 0.49), (0.79, 0.52)); ax.text(0.68, 0.53, "sort/temp_zone", fontsize=7.2, color="#475569")
    arrow(ax, (0.64, 0.38), (0.79, 0.23)); ax.text(0.68, 0.27, "报表", fontsize=7.2, color="#475569")
    arrow(ax, (0.45, 0.34), (0.38, 0.19)); ax.text(0.37, 0.27, "模型加载", fontsize=7.0, color="#475569")
    arrow(ax, (0.55, 0.34), (0.60, 0.19)); ax.text(0.57, 0.27, "读写", fontsize=7.0, color="#475569")
    fig.tight_layout()
    p = OUT / "fig3_2_dfd_top.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def dfd_l1():
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=220)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.02, 0.78, 0.14, 0.10, "居民/操作员", fc="#E0F2FE", fs=8.2)
    box(ax, 0.02, 0.40, 0.14, 0.10, "审核员", fc="#E0F2FE", fs=8.4)
    box(ax, 0.86, 0.78, 0.13, 0.10, "投放建议\n分拣指令", fc="#ECFDF5", fs=7.8)
    box(ax, 0.22, 0.74, 0.16, 0.12, "P1\n采集与预处理", fc="#FEF3C7", fs=8.0)
    box(ax, 0.44, 0.74, 0.16, 0.12, "P2\n多任务分类", fc="#FEF3C7", fs=8.0)
    box(ax, 0.66, 0.74, 0.16, 0.12, "P3\n决策与输出", fc="#FEF3C7", fs=8.0)
    box(ax, 0.44, 0.42, 0.16, 0.12, "P4\n人工审核/标注", fc="#FEF3C7", fs=8.0)
    box(ax, 0.66, 0.42, 0.16, 0.12, "P5\n样本沉淀/升级", fc="#FEF3C7", fs=8.0)
    box(ax, 0.22, 0.12, 0.16, 0.12, "P6\n统计/模型卡", fc="#FEF3C7", fs=8.0)
    store(ax, 0.02, 0.12, 0.15, 0.10, "D1 模型库")
    store(ax, 0.44, 0.12, 0.16, 0.10, "D2 审核记录")
    store(ax, 0.66, 0.12, 0.16, 0.10, "D3 样本/原型")
    arrow(ax, (0.16, 0.82), (0.22, 0.80)); ax.text(0.17, 0.85, "图像", fontsize=6.4, color="#475569")
    arrow(ax, (0.38, 0.80), (0.44, 0.80)); ax.text(0.395, 0.83, "张量", fontsize=6.4, color="#475569")
    arrow(ax, (0.60, 0.80), (0.66, 0.80)); ax.text(0.615, 0.83, "logits", fontsize=6.4, color="#475569")
    arrow(ax, (0.82, 0.80), (0.86, 0.80)); ax.text(0.825, 0.83, "结果", fontsize=6.4, color="#475569")
    arrow(ax, (0.52, 0.74), (0.52, 0.54)); ax.text(0.53, 0.63, "不确定样本", fontsize=6.4, color="#475569")
    arrow(ax, (0.16, 0.45), (0.44, 0.46)); ax.text(0.26, 0.49, "人工复核/标注", fontsize=6.4, color="#475569")
    arrow(ax, (0.60, 0.48), (0.66, 0.48)); ax.text(0.615, 0.51, "标注", fontsize=6.4, color="#475569")
    arrow(ax, (0.74, 0.42), (0.74, 0.22)); ax.text(0.75, 0.31, "样本入库", fontsize=6.4, color="#475569")
    arrow(ax, (0.66, 0.44), (0.17, 0.21)); ax.text(0.38, 0.27, "离线升级", fontsize=6.4, color="#475569")
    arrow(ax, (0.09, 0.22), (0.50, 0.74)); ax.text(0.23, 0.55, "模型", fontsize=6.4, color="#475569")
    arrow(ax, (0.44, 0.17), (0.38, 0.17)); ax.text(0.39, 0.20, "统计", fontsize=6.4, color="#475569")
    fig.tight_layout()
    p = OUT / "fig3_3_dfd_l1.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    use_case(); architecture(); er(); dfd_top(); dfd_l1()
