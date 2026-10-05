"""clf4.evaluate - 指标 / 混淆矩阵 / 训练曲线 / 模型对比表（T8-T10, F8.x）。

指标定义（与 sklearn 同口径，见 tests/clf4/test_metrics4.py 的逐位对齐断言）
------------------------------------------------------------------------
- Accuracy = 对角线之和 / N
- Precision_c = TP_c / (TP_c + FP_c)，Recall_c = TP_c / (TP_c + FN_c)
- F1_c = 2PR/(P+R)；宏观 = 对**有样本的类**取算术平均，加权 = 按 support 加权。
- 主指标 **macro-F1**（四类严重不均衡，accuracy 会被"可回收物"主导）。

产物
----
- ``artifacts/clf4/tables/T8_model_comparison.csv``  5 模型 × 3 seeds 汇总结论
- ``artifacts/clf4/tables/T9_per_class_metrics.csv`` 主模型四类 P/R/F1/support
- ``artifacts/clf4/tables/T10_confusion_<model>.csv`` 行归一化混淆矩阵（seeds 求和）
- ``artifacts/clf4/figures/F8_1..F8_5*.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH, FINE_CLASSES

DEFAULT_RUNS = "artifacts/clf4/runs"
DEFAULT_OUT = "artifacts/clf4"
MAIN_MODEL = "gcnet_eb3"
MODEL_ORDER = ("gcnet_eb3", "efficientnet_b3", "efficientnet_b0", "resnet50", "mobilenet_v3_large")
MODEL_LABEL = {"gcnet_eb3": "GCNet-EB3", "efficientnet_b3": "EfficientNet-B3",
               "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50",
               "mobilenet_v3_large": "MobileNetV3-L"}


def confusion_matrix(y_true, y_pred, k: int = 4) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)):
        if 0 <= t < k and 0 <= p < k:
            cm[t, p] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support,
            "tp": tp, "fp": fp, "fn": fn}


def summarize_logits(logits, labels, k: int = 4) -> dict:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    preds = logits.argmax(axis=1)
    cm = confusion_matrix(labels, preds, k)
    prf = per_class_prf(cm)
    present = prf["support"] > 0
    weights = prf["support"] / max(1, prf["support"].sum())
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "macro_precision": float(prf["precision"][present].mean()),
        "macro_recall": float(prf["recall"][present].mean()),
        "macro_f1": float(prf["f1"][present].mean()),
        "weighted_f1": float((prf["f1"] * weights).sum()),
        "confmat": cm,
        "per_class": prf,
    }


def load_run(path: Path, fine: bool = False) -> dict:
    npz_name = "test_logits_fine.npz" if fine else "test_logits.npz"
    f = path / npz_name
    if not f.is_file():
        return {}
    with np.load(f, allow_pickle=True) as z:
        k = 12 if fine else 4
        s = summarize_logits(z["logits"], z["labels"], k)
    log = {}
    lf = path / "log.json"
    if lf.is_file():
        log = json.loads(lf.read_text(encoding="utf-8"))
    s["best_val_macro_f1"] = (log.get("best") or {}).get("val_macro_f1")
    s["seconds"] = log.get("seconds")
    s["device"] = log.get("device")
    return s


def discover_runs(runs_dir: Path) -> dict:
    """{model: {seed: run_dir}}（csv 变体不含 -fine）。"""
    out: dict = {}
    for d in sorted(Path(runs_dir).glob("*-s*")):
        if not d.is_dir():
            continue
        name = d.name
        if name.endswith("-fine"):
            continue
        stem, _, seed_s = name.rpartition("-s")
        if not seed_s.isdigit():
            continue
        out.setdefault(stem, {})[int(seed_s)] = d
    return out


def _mean_std(values) -> tuple:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def build_t8(runs: dict) -> list:
    rows = []
    for model in MODEL_ORDER:
        seeds = runs.get(model) or {}
        if not seeds:
            continue
        res = {s: load_run(p) for s, p in seeds.items()}
        res = {s: r for s, r in res.items() if r}
        if not res:
            continue
        acc_m, acc_s = _mean_std([r["accuracy"] for r in res.values()])
        f1_m, f1_s = _mean_std([r["macro_f1"] for r in res.values()])
        wf_m, wf_s = _mean_std([r["weighted_f1"] for r in res.values()])
        p_m, _ = _mean_std([r["macro_precision"] for r in res.values()])
        rec_m, _ = _mean_std([r["macro_recall"] for r in res.values()])
        sec_m, _ = _mean_std([r["seconds"] for r in res.values()])
        rows.append({
            "model": model, "label": MODEL_LABEL.get(model, model), "n_seeds": len(res),
            "seeds": ",".join(str(s) for s in sorted(res)),
            "n_test": res[min(res)]["n"],
            "accuracy_mean": round(acc_m, 6), "accuracy_std": round(acc_s, 6),
            "macro_f1_mean": round(f1_m, 6), "macro_f1_std": round(f1_s, 6),
            "weighted_f1_mean": round(wf_m, 6), "weighted_f1_std": round(wf_s, 6),
            "macro_precision_mean": round(p_m, 6), "macro_recall_mean": round(rec_m, 6),
            "seconds_mean": round(sec_m, 1),
        })
    rows.sort(key=lambda r: -r["macro_f1_mean"])
    return rows


def build_t9(runs: dict, model: str = MAIN_MODEL) -> list:
    seeds = runs.get(model) or {}
    res = [load_run(p) for p in seeds.values()]
    res = [r for r in res if r]
    if not res:
        return []
    rows = []
    for c, key in enumerate(CATEGORY_KEYS):
        p, _ = _mean_std([r["per_class"]["precision"][c] for r in res])
        rec, _ = _mean_std([r["per_class"]["recall"][c] for r in res])
        f1, _ = _mean_std([r["per_class"]["f1"][c] for r in res])
        sup, _ = _mean_std([r["per_class"]["support"][c] for r in res])
        rows.append({"model": model, "category_id": c, "category": key,
                     "category_zh": CATEGORY_ZH[key], "precision_mean": round(p, 6),
                     "recall_mean": round(rec, 6), "f1_mean": round(f1, 6),
                     "support_mean": round(sup, 2), "n_seeds": len(res)})
    return rows


def build_t10(runs: dict, model: str, fine: bool = False) -> tuple:
    seeds = runs.get(model) or {}
    k = 12 if fine else 4
    feats = []
    for s, p in seeds.items():
        npz = p / ("test_logits_fine.npz" if fine else "test_logits.npz")
        if not npz.is_file():
            continue
        with np.load(npz, allow_pickle=True) as z:
            feats.append(summarize_logits(z["logits"], z["labels"], k)["confmat"])
    if not feats:
        return (np.zeros((k, k), dtype=np.int64), np.zeros((k, k)))
    counts = np.sum(feats, axis=0)
    row_sums = counts.sum(axis=1, keepdims=True)
    norm = np.divide(counts, row_sums, out=np.zeros_like(counts, dtype=np.float64),
                     where=row_sums > 0)
    return (counts, norm)


def write_csv(path: Path, rows: list, header=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    header = header or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=header)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def write_confmat_csv(path: Path, counts: np.ndarray, norm: np.ndarray, fine: bool) -> None:
    labels = FINE_CLASSES if fine else CATEGORY_KEYS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["true\\pred", *labels, "row_sum"])
        for i, lab in enumerate(labels):
            wr.writerow([lab, *[f"{int(c)}" for c in counts[i]], int(counts[i].sum())])
        wr.writerow(["--normalized--", *labels])
        for i, lab in enumerate(labels):
            wr.writerow([lab, *[f"{v:.6f}" for v in norm[i]]])


# ---------------------------------------------------------------- 图
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_figures(runs: dict, t8: list, out_dir: Path, main: str = MAIN_MODEL) -> list:
    plt = _plt()
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    orange, grey = "#F97316", "#6E7A93"

    # F8_1 模型对比（macro-F1 + 误差棒）
    if t8:
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
        labels = [r["label"] for r in t8]
        vals = [r["macro_f1_mean"] for r in t8]
        errs = [r["macro_f1_std"] for r in t8]
        colors = [orange if r["model"] == main else grey for r in t8]
        ax.bar(labels, vals, yerr=errs, capsize=4, color=colors)
        ax.set_ylabel("macro-F1 (test)")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title("Model comparison (mean±std over seeds)")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        fig.tight_layout()
        p = fig_dir / "F8_1_model_comparison.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    # F8_2 主模型混淆矩阵
    counts, norm = build_t10(runs, main)
    if counts.sum() > 0:
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=160)
        im = ax.imshow(norm, cmap="Oranges", vmin=0, vmax=1)
        ax.set_xticks(range(len(CATEGORY_KEYS)), CATEGORY_KEYS, rotation=30, ha="right")
        ax.set_yticks(range(len(CATEGORY_KEYS)), CATEGORY_KEYS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{MODEL_LABEL.get(main, main)} confusion (row-normalized)")
        for i in range(len(CATEGORY_KEYS)):
            for j in range(len(CATEGORY_KEYS)):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                        color="black" if norm[i, j] < 0.6 else "white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = fig_dir / "F8_2_confusion_main.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    # F8_3 训练曲线
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    any_curve = False
    for seed, d in sorted((runs.get(main) or {}).items()):
        cf = d / "curves.json"
        if not cf.is_file():
            continue
        c = json.loads(cf.read_text(encoding="utf-8"))
        ax.plot(range(1, len(c["val_macro_f1"]) + 1), c["val_macro_f1"], marker="o", ms=3,
                label=f"seed {seed}")
        any_curve = True
    if any_curve:
        n1 = None
        for seed, d in sorted((runs.get(main) or {}).items()):
            cf = d / "curves.json"
            if cf.is_file():
                n1 = len(json.loads(cf.read_text(encoding="utf-8"))["phase"])
                break
        if n1:
            ax.axvline(n1, ls="--", color=grey, lw=1, label="phase1 -> phase2")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val macro-F1")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        ax.set_title(f"{MODEL_LABEL.get(main, main)} training curves")
        fig.tight_layout()
        p = fig_dir / "F8_3_training_curves.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    plt.close(fig)

    # F8_4 各类 F1 热力图（模型 × 四类）
    rows = [r["model"] for r in t8]
    if rows:
        mat = np.full((len(rows), len(CATEGORY_KEYS)), np.nan)
        for i, r in enumerate(t8):
            seeds = runs.get(r["model"]) or {}
            res = [load_run(p) for p in seeds.values()]
            res = [x for x in res if x]
            if not res:
                continue
            for c in range(len(CATEGORY_KEYS)):
                mat[i, c] = np.mean([x["per_class"]["f1"][c] for x in res])
        fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=160)
        im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap="Oranges", vmin=0, vmax=1)
        ax.set_xticks(range(len(CATEGORY_KEYS)), CATEGORY_KEYS, rotation=20, ha="right")
        ax.set_yticks(range(len(rows)), [MODEL_LABEL.get(m, m) for m in rows])
        ax.set_title("Per-class F1 (mean over seeds)")
        for i in range(len(rows)):
            for j in range(len(CATEGORY_KEYS)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="black" if mat[i, j] < 0.6 else "white")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = fig_dir / "F8_4_per_class_f1.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    # F8_5 12 类附录混淆矩阵
    counts12, norm12 = build_t10(runs, main, fine=True)
    if counts12.sum() > 0:
        fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=160)
        im = ax.imshow(norm12, cmap="Oranges", vmin=0, vmax=1)
        ax.set_xticks(range(12), FINE_CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(12), FINE_CLASSES, fontsize=7)
        ax.set_title(f"{MODEL_LABEL.get(main, main)} 12-class confusion (appendix)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = fig_dir / "F8_5_confusion12_appendix.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written


def evaluate(runs_dir=DEFAULT_RUNS, out=DEFAULT_OUT, main: str = MAIN_MODEL,
             figures: bool = True, fine: bool = True) -> dict:
    runs = discover_runs(Path(runs_dir))
    t8 = build_t8(runs)
    t9 = build_t9(runs, main)
    tables = Path(out) / "tables"
    write_csv(tables / "T8_model_comparison.csv", t8)
    write_csv(tables / "T9_per_class_metrics.csv", t9)
    for model in MODEL_ORDER:
        if not (runs.get(model)):
            continue
        counts, norm = build_t10(runs, model)
        if counts.sum() == 0:
            continue
        write_confmat_csv(tables / f"T10_confusion_{model}.csv", counts, norm, fine=False)
    if fine and runs.get(main):
        counts, norm = build_t10(runs, main, fine=True)
        if counts.sum() > 0:
            write_confmat_csv(tables / f"T10_confusion12_{main}.csv", counts, norm, fine=True)
    figs = plot_figures(runs, t8, Path(out), main) if figures else []
    summary = {"n_models": len(t8), "n_runs": sum(len(v) for v in runs.values()),
               "tables": ["T8_model_comparison.csv", "T9_per_class_metrics.csv"],
               "figures": [p.name for p in figs], "best_model": t8[0]["model"] if t8 else None}
    (Path(out) / "tables" / "evaluate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="clf4 模型评估与素材生成")
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--main", default=MAIN_MODEL)
    ap.add_argument("--no-figures", dest="figures", action="store_false", default=True)
    args = ap.parse_args(argv)
    summary = evaluate(args.runs, args.out, args.main, args.figures)
    if summary["n_models"] == 0:
        print("ERROR: 未发现任何 run（先跑 python -m clf4.train）", file=sys.stderr)
        return 2
    print(f"[clf4.evaluate] 模型 {summary['n_models']} 个 / run {summary['n_runs']} 次；"
          f"最优 {summary['best_model']}；表 {summary['tables']}；图 {summary['figures']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
