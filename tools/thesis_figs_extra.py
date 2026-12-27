"""tools/thesis_figs_extra.py - 论文补图：5.4 消融对比、6.4 72h 长跑时序。

用法::

    python -m tools.thesis_figs_extra --ablation
    python -m tools.thesis_figs_extra --stability
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/thesis"
OUT.mkdir(parents=True, exist_ok=True)


def fig_ablation():
    d = json.loads((OUT / "ablation_summary.json").read_text(encoding="utf-8"))
    stc = d["st_coarse"]["acc_mean"] * 100
    stf = d["st_fine"]["acc_mean"] * 100
    mtc = d["mt"]["acc_mean"] * 100
    mtf = d["mt"]["fine_mean"] * 100
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=200,
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    xs = [0, 1]
    w = 0.36
    ax.bar([x - w / 2 for x in xs], [stc, stf], width=w, label="单任务", color="#94A3B8")
    ax.bar([x + w / 2 for x in xs], [mtc, mtf], width=w, label="多任务", color="#0F766E")
    ax.set_xticks(xs); ax.set_xticklabels(["四类", "十二细类"], fontsize=9)
    ax.set_ylabel("测试准确率 / %", fontsize=9)
    ax.set_ylim(min(stc, stf, mtc, mtf) - 3, 100)
    for x, v in zip([0 - w / 2, 1 - w / 2], [stc, stf]):
        ax.text(x, v + 0.3, f"{v:.2f}", ha="center", fontsize=7)
    for x, v in zip([0 + w / 2, 1 + w / 2], [mtc, mtf]):
        ax.text(x, v + 0.3, f"{v:.2f}", ha="center", fontsize=7)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.set_title("单任务与多任务的精度对比", fontsize=9)

    ax = axes[1]
    labels = ["双单任务", "多任务"]
    size = [d["size_mb"]["two"], d["size_mb"]["mt"]]
    p50 = [d["latency_ms"]["st_p50"] * 2, d["latency_ms"]["mt_p50"]]
    ax.bar([0, 1], size, width=0.5, color=["#94A3B8", "#0F766E"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("FP16 体积 / MB", fontsize=9)
    for x, v, m in zip([0, 1], size, p50):
        ax.text(x, v + 0.25, f"{v:.2f} MB\nP50 {m:.1f} ms", ha="center", fontsize=7)
    ax.set_title("部署代价对比", fontsize=9)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    fig.tight_layout()
    p = OUT / "fig5_3_ablation.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def fig_stability():
    from datetime import datetime
    csv_path = ROOT / "artifacts/soak/soak72_20261214/metrics.csv"
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    rows = [r for r in rows if r.get("alive") == "1" and r.get("rss_mb")
            and r.get("handles") and r.get("threads") and r.get("p95_ms")]
    x = [float(r["elapsed_h"]) for r in rows]
    rss = [float(r["rss_mb"]) for r in rows]
    hnd = [int(r["handles"]) for r in rows]
    thr = [int(r["threads"]) for r in rows]
    p95 = [float(r["p95_ms"]) for r in rows]
    # elapsed_h 在休眠恢复后会跳变；相邻差值 > 0.05 h（3 min）即中断，折线断开并标注
    gap_idx, gap_spans = [], []
    for i in range(len(rows) - 1):
        dx = x[i + 1] - x[i]
        if dx > 0.05:
            gap_idx.append(i)
            gap_spans.append((x[i], x[i + 1], dx))
    for i in reversed(gap_idx):
        x.insert(i + 1, x[i] + 1e-4)
        for arr in (rss, thr, hnd, p95):
            arr.insert(i + 1, float("nan"))
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.8), dpi=200, sharex=True)
    axes[0].plot(x, rss, lw=0.8, color="#0F766E")
    axes[0].set_ylabel("RSS / MB", fontsize=8)
    axes[0].set_title("72 h 长跑：内存、线程/句柄与 P95 延迟（每 60 s 采样）", fontsize=9)
    ax2 = axes[1]
    ax2.plot(x, thr, lw=0.7, color="#B45309", label="线程数")
    ax2.set_ylabel("线程数", fontsize=8)
    ax3 = ax2.twinx()
    ax3.plot(x, hnd, lw=0.7, color="#2563EB", label="句柄数")
    ax3.set_ylabel("句柄数", fontsize=8)
    axes[2].plot(x, p95, lw=0.6, color="#6D28D9")
    axes[2].set_ylabel("P95 / ms", fontsize=8)
    axes[2].set_xlabel("运行时长 / h", fontsize=8)
    for a, b, hours in gap_spans:
        for ax in axes:
            ax.axvspan(a, b, color="#9CA3AF", alpha=0.22, lw=0)
        if hours >= 1:
            axes[0].text((a + b) / 2, max(rss) * 0.98, f"主机休眠\n{hours:.2f} h", ha="center",
                         va="top", fontsize=6.5, color="#374151")
    for ax in axes:
        ax.grid(alpha=0.22, lw=0.5)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    p = OUT / "fig6_1_stability.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--stability", action="store_true")
    args = ap.parse_args(argv)
    if args.ablation or not (args.ablation or args.stability):
        fig_ablation()
    if args.stability or not (args.ablation or args.stability):
        fig_stability()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
