# -*- coding: utf-8 -*-
"""tools/thesis_figs - 生成论文第 5 章插图与主结果表。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "artifacts" / "clf4" / "tables"
OUT = ROOT / "artifacts" / "thesis"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"]


def fig_sweep():
    d = json.loads((TAB / "T-L12_scene_eval.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=200)
    styles = {"domain": ("域内测试集", "#0F766E", "o"), "external": ("换数据集（严格未见）", "#B45309", "s")}
    for name, (label, color, marker) in styles.items():
        s = d["sets"][name]
        xs = [r["escalation_rate"] * 100 for r in s["sweep"]]
        ys = [r["acc"] * 100 for r in s["sweep"]]
        ax.plot(xs, ys, marker=marker, ms=3.2, lw=1.4, color=color, label=label)
        b = s["best"]
        ax.scatter([b["escalation_rate"] * 100], [b["acc"] * 100], s=70,
                   facecolor="none", edgecolor=color, lw=1.6, zorder=5)
        ax.annotate("τ=%.2f\n%.2f%% / %.2f%%" % (b["tau"], b["escalation_rate"] * 100, b["acc"] * 100),
                    (b["escalation_rate"] * 100, b["acc"] * 100),
                    textcoords="offset points", xytext=(8, -18), fontsize=8, color=color)
    ax.set_xlabel("复核率（临时区率）/%")
    ax.set_ylabel("级联准确率/%")
    ax.set_title("复核率—准确率曲线（阈值 0.50–0.95 扫描）", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = OUT / "fig5_1_sweep.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def fig_confusion(tau=0.68, batch=32, size=224):
    from clf4.data import build_transforms, filter_split, load_samples
    from tools.eval_full import CLASSES as C, metrics, run

    tf = build_transforms(size, train=False)
    rows = filter_split(load_samples("data4/splits/samples4v3.csv"), "test")
    items = [(str(ROOT / r["rel_path"]), C[int(r["category_id"])]) for r in rows]
    y = np.array([C.index(c) for _, c in items])
    p1, _ = run("artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx", items, batch, size, tf)
    p2, _ = run("artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx", items, batch, size, tf)
    acc = p1.max(1) >= tau
    pred = np.where(acc, p1.argmax(1), p2.argmax(1))
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    accr, f1 = metrics(y, pred)
    print("cascade acc=%.4f f1=%.4f" % (accr, f1))
    fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES, fontsize=8); ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("预测类别", fontsize=9); ax.set_ylabel("真实类别", fontsize=9)
    ax.set_title("级联判定混淆矩阵（域内测试集，τ=0.68）", fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#1F2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    p = OUT / "fig5_2_confusion.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)
    np.savetxt(OUT / "confusion_cascade.csv", cm, fmt="%d", delimiter=",")
    return accr, f1, cm


def main_table():
    d = json.loads((TAB / "T-L12_scene_eval.json").read_text(encoding="utf-8"))
    p = OUT / "T-L12_main.csv"
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["口径", "n", "T1准确率", "T2准确率", "最优τ", "复核率", "级联准确率", "macro-F1", "平均延迟ms", "吞吐张每秒"])
        for name, lab in (("domain", "域内测试集"), ("external", "换数据集")):
            s = d["sets"][name]; b = s["best"]
            w.writerow([lab, s["n"], "%.4f" % s["t1"]["acc"], "%.4f" % s["t2"]["acc"],
                        "%.2f" % b["tau"], "%.1f%%" % (b["escalation_rate"] * 100),
                        "%.4f" % b["acc"], "%.4f" % b["macro_f1"],
                        "%.1f" % b["mean_lat_ms"], "%.0f" % s["t1"]["throughput_img_s"]])
    print("saved", p)


if __name__ == "__main__":
    fig_sweep(); main_table(); fig_confusion()
