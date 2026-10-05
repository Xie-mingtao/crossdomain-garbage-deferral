"""tools/eval_clf4_cross - 四分类模型的跨域评测（TrashNet 外部集）。

用途
----
把训好的四分类 run 直接拿到**另一个数据集**（TrashNet，6 材质类）上评测，回答
"四分类模型换个拍摄域还准不准"。这正好呼应主线研究的跨域主题，且不污染 E8 的
同分布对比表（本工具的输出编号为 T17 / F10）。

用法
----
    python -m tools.eval_clf4_cross --run artifacts/clf4/runs/gcnet_eb3-s0
    python -m tools.eval_clf4_cross --run artifacts/clf4/runs/gcnet_eb3-s0 --split test

输出
----
- artifacts/clf4/tables/T17_cross_domain.csv（每 run 一行，含 in-domain / cross-domain 指标）
- artifacts/clf4/figures/F10_cross_domain_confmat.png（TrashNet 上的 4x4 混淆矩阵）
- 追加写 artifacts/clf4/tables/T17_cross_domain.json

退出码：0 成功；2 输入缺失。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH
from clf4.models import build_model
from clf4.train import evaluate_split, extract_features, resolve_device

DEFAULT_RUNS = "artifacts/clf4/runs"
DEFAULT_TABLES = "artifacts/clf4/tables"
DEFAULT_FIGS = "artifacts/clf4/figures"
DEFAULT_SAMPLES4 = "data4/splits/samples4.csv"
DEFAULT_RAW4 = "data4/raw/garbage12"
DEFAULT_SAMPLES_TRASH = "data4/splits/samples_trashnet.csv"
DEFAULT_RAW_TRASH = "data4/raw/trashnet"

NOTE_JSON = ("cross_macro_f1_all4 = 4 类等权（absent 类计 0，与 T8 同口径）；"
             "cross_macro_f1_present = 仅含有支持样本的类（跨域主指标）。"
             "TrashNet 只覆盖 可回收物 与 其他垃圾 两类的图片，因此跨域 accuracy "
             "必须与 cross_acc_majority_baseline 一起读，且 in_acc/cross_acc 不可直接相减当结论。")

TRASHNET_TO_COARSE = {
    "cardboard": "recyclable", "glass": "recyclable", "metal": "recyclable",
    "paper": "recyclable", "plastic": "recyclable", "trash": "residual",
}


class CrossDataset:
    """外部集（TrashNet）：CSV 列 sample_id,path,split,fine_code,coarse4。"""

    def __init__(self, rows, raw_root, image_size=224):
        from clf4.data import build_transforms
        self.rows = list(rows)
        self.raw_root = Path(raw_root)
        self.transform = build_transforms(image_size, train=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        r = self.rows[i]
        p = Path(r["path"])
        if not p.is_absolute():
            cand = self.raw_root / p
            p = cand if cand.is_file() else (self.raw_root / r.get("fine_code", "") / Path(r["path"]).name)
        img = Image.open(p).convert("RGB")
        return self.transform(img), int(r["label"]), i


def load_cross_rows(csv_path, raw_root, split=None):
    rows = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if split and r.get("split") not in (None, "", split):
                continue
            coarse = (r.get("coarse4") or "").strip().lower()
            if coarse == "other":
                coarse = "residual"
            if not coarse:
                coarse = TRASHNET_TO_COARSE.get((r.get("fine_code") or "").strip().lower(), "")
            if coarse not in CATEGORY_KEYS:
                continue
            r["label"] = CATEGORY_KEYS.index(coarse)
            rows.append(r)
    return rows


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, n_classes: int = 4) -> dict:
    """逐类 P/R/F1 + 混淆矩阵，并给出**抗误导**的汇总口径。

    为什么不能只报 accuracy / macro_f1（2026-10-05 实测踩到）：
    TrashNet 测试集只含 2 个大类（可回收物 359、其他垃圾 20），把 absent 类按 F1=0
    计入 macro 会得到 0.2429（看着像"崩了"）；但同一张表里 accuracy=0.9420 又看着
    "没崩"——两个数字都不诚实，因为**多数类基线本身就是 359/379=0.9472**，模型
    其实低于"全 predict 可回收物"这条零成本基线（20 张其他垃圾只有 1 张判对）。

    因此本函数同时给出：
      - accuracy / accuracy_majority_baseline / accuracy_lift_over_majority
      - macro_f1             : 4 类等权（absent 类计 0，**与 T8 同口径，可跨表比较**）
      - macro_f1_present     : 仅对**有支持样本**的类求平均（跨域表的主指标）
      - classes_present/absent、pred_counts（预测分布，直接暴露"塌到多数类"）
    """
    labels = np.asarray(labels)
    pred = logits.argmax(1)
    n = int(len(labels))
    acc = float((pred == labels).mean()) if n else 0.0
    f1s, per_class, supports, pred_counts = [], {}, [], []
    for c in range(n_classes):
        support = int((labels == c).sum())
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        p_ = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p_ * rc / (p_ + rc) if p_ + rc else 0.0
        f1s.append(f1)
        supports.append(support)
        pred_counts.append(int((pred == c).sum()))
        per_class[CATEGORY_KEYS[c]] = {"support": support, "present": support > 0,
                                       "precision": round(p_, 6), "recall": round(rc, 6),
                                       "f1": round(f1, 6)}
    present = [c for c in range(n_classes) if supports[c] > 0]
    absent = [c for c in range(n_classes) if supports[c] == 0]
    macro_f1_present = float(np.mean([f1s[c] for c in present])) if present else 0.0
    majority_baseline = (max(supports) / n) if n else 0.0
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t_, p_ in zip(labels, pred):
        cm[int(t_), int(p_)] += 1
    return {"n": n, "accuracy": round(acc, 6),
            "macro_f1": round(float(np.mean(f1s)), 6),
            "macro_f1_present": round(macro_f1_present, 6),
            "accuracy_majority_baseline": round(majority_baseline, 6),
            "accuracy_lift_over_majority": round(acc - majority_baseline, 6),
            "classes_present": [CATEGORY_KEYS[c] for c in present],
            "classes_absent": [CATEGORY_KEYS[c] for c in absent],
            "pred_counts": pred_counts,
            "per_class": per_class, "confusion_matrix": cm.tolist()}


def load_tau_conf(t15_json: Path, run_id: str):
    """从 T15 标定表里取该 run 的 tau_conf（找不到返回 None，绝不猜默认值）。"""
    try:
        data = json.loads(Path(t15_json).read_text(encoding="utf-8"))
    except Exception:
        return None
    for r in data.get("runs", []):
        if r.get("run_id") == run_id and r.get("tau_conf") is not None:
            return float(r["tau_conf"])
    return None


def selective_breakdown(logits: np.ndarray, labels: np.ndarray, tau_conf: float,
                        n_classes: int = 4) -> dict:
    """按已标定的 tau_conf 复算「哪些域外样本会被弃权」。

    这是把"跨域失败"接到论文主线（选择性弃权 / 过度自信）的关键一步：
      - defer_rate             : 域外样本有多大比例会被送人工；
      - errors_caught_rate     : 域外**错误**中被弃权捞回来的比例（0 = 模型自信地错）；
      - mean_conf_correct/wrong: 错的那批平均置信度——高于对的那批就是"过度自信"的硬证据。
    softmax 只走 analysis.lib.probs.to_probs（契约：唯一概率出口）。
    """
    from analysis.lib.probs import predictive_entropy, to_probs
    probs = to_probs(logits)
    conf = probs.max(1)
    entropy = predictive_entropy(probs)
    pred = probs.argmax(1)
    labels = np.asarray(labels)
    correct = pred == labels
    defer = conf < tau_conf
    n = int(len(labels))
    n_err = int((~correct).sum())
    per_class = {}
    for c in range(n_classes):
        m = labels == c
        per_class[CATEGORY_KEYS[c]] = {
            "n": int(m.sum()),
            "defer_rate": round(float(defer[m].mean()), 6) if m.any() else None,
            "accuracy": round(float(correct[m].mean()), 6) if m.any() else None,
            "mean_conf": round(float(conf[m].mean()), 6) if m.any() else None,
        }
    return {
        "tau_conf": round(float(tau_conf), 6),
        "n": n,
        "defer_rate": round(float(defer.mean()), 6) if n else None,
        "n_deferred": int(defer.sum()),
        "accuracy_on_kept": round(float(correct[~defer].mean()), 6) if (~defer).any() else None,
        "accuracy_on_deferred": round(float(correct[defer].mean()), 6) if defer.any() else None,
        "errors_caught_rate": round(float((defer & ~correct).sum() / n_err), 6) if n_err else None,
        "n_errors": n_err,
        "mean_conf_correct": round(float(conf[correct].mean()), 6) if correct.any() else None,
        "mean_conf_wrong": round(float(conf[~correct].mean()), 6) if (~correct).any() else None,
        "mean_entropy_correct": round(float(entropy[correct].mean()), 6) if correct.any() else None,
        "mean_entropy_wrong": round(float(entropy[~correct].mean()), 6) if (~correct).any() else None,
        "per_class": per_class,
    }


def eval_run(run_dir: Path, args, device):
    import torch
    from clf4.data import filter_split, load_samples, make_loader

    log = json.loads((run_dir / "log.json").read_text(encoding="utf-8"))
    model_name = log["config"]["model"]
    size = int(log["config"].get("image_size", 224))
    model = build_model(model_name, n_classes=4, pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu",
                                     weights_only=False)["state_dict"])
    model.to(device)

    rows4 = load_samples(args.samples)
    test_loader, _ = make_loader(filter_split(rows4, "test"), raw_root=args.raw,
                                 image_size=size, train=False, batch_size=args.batch,
                                 num_workers=args.workers, shuffle=False)
    _, _, lg, lb = evaluate_split(model, test_loader, device)
    in_domain = metrics_from_logits(lg, lb)

    cross_rows = load_cross_rows(args.samples_trash, args.raw_trash, args.cross_split)
    if not cross_rows:
        raise FileNotFoundError("外部集为空：" + args.samples_trash)
    from torch.utils.data import DataLoader
    ds = CrossDataset(cross_rows, args.raw_trash, size)
    cl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    _, _, clg, clb = evaluate_split(model, cl, device)
    cross = metrics_from_logits(clg, clb)

    cross_block = {"dataset": "TrashNet", "split": args.cross_split or "all", **cross}
    if args.selective:
        tau = load_tau_conf(Path(args.t15), run_dir.name)
        if tau is None:
            cross_block["selective"] = {"skipped": "T15 标定表无该 run 的 tau_conf（先跑 wire_clf4_config）"}
        else:
            cross_block["selective"] = {"in_domain": selective_breakdown(lg, lb, tau),
                                        "cross_domain": selective_breakdown(clg, clb, tau)}
    return {"run_id": run_dir.name, "model": model_name,
            "in_domain": {"split": "garbage12/test", **in_domain},
            "cross_domain": cross_block,
            "drop_accuracy": round(cross["accuracy"] - in_domain["accuracy"], 6)}


def save_figure(cross: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cross["confusion_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=140)
    im = ax.imshow(cm, cmap="Oranges")
    # 图上标签一律用英文：matplotlib 默认字体（DejaVu Sans）无 CJK 字形，
    # 用中文会退化成方框（实测警告 "Glyph 21487 missing"）。
    en = {"recyclable": "Recyclable", "hazardous": "Hazardous",
          "kitchen": "Kitchen", "residual": "Residual"}
    labels = [en.get(k, k) for k in CATEGORY_KEYS]
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_yticks(range(4), labels, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.set_title("GCNet-EB3 cross-domain (TrashNet) confusion", fontsize=10)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.6 else "#333")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


T18_HEADER = ["run_id", "model", "in_n", "in_defer_rate", "in_errors_caught_rate",
              "in_mean_conf_correct", "in_mean_conf_wrong", "cross_n", "cross_defer_rate",
              "cross_errors_caught_rate", "cross_mean_conf_correct", "cross_mean_conf_wrong",
              "cross_n_errors", "conf_sign_flip_wrong_more_confident"]


def t18_rows(results: list) -> list:
    """把 --selective 的结果摊平成 T18（跨域弃权诊断）一行一 run。"""
    rows = []
    for r in results:
        cd = r["cross_domain"]
        sel = cd.get("selective") or {}
        if "in_domain" not in sel:
            continue
        i, c = sel["in_domain"], sel["cross_domain"]
        rows.append([
            r["run_id"], r["model"], i["n"], i["defer_rate"], i["errors_caught_rate"],
            i["mean_conf_correct"], i["mean_conf_wrong"], c["n"], c["defer_rate"],
            c["errors_caught_rate"], c["mean_conf_correct"], c["mean_conf_wrong"],
            c["n_errors"],
            int(c["mean_conf_wrong"] is not None and c["mean_conf_correct"] is not None
                and c["mean_conf_wrong"] > c["mean_conf_correct"]),
        ])
    return rows


def plot_f11(rows: list, out_png: Path) -> bool:
    """in-domain vs cross-domain：弃权率 / 错误捕获率 / 置信度（对 vs 错）。"""
    if not rows:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = {h: k for k, h in enumerate(T18_HEADER)}
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=140)
    pairs = [("defer_rate", "in_defer_rate", "cross_defer_rate", "Defer rate"),
             ("caught", "in_errors_caught_rate", "cross_errors_caught_rate", "Errors caught"),
             ("conf", "in_mean_conf_correct", "in_mean_conf_wrong", "Mean confidence (in)")]
    for ax, (_, ia, ib, title) in zip(axes, pairs):
        va = [r[idx[ia]] or 0 for r in rows]
        vb = [r[idx[ib]] or 0 for r in rows]
        ax.bar(x - w / 2, va, w, label="in-domain", color="#2563EB")
        ax.bar(x + w / 2, vb, w, label="cross-domain", color="#EA580C")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x, labels, fontsize=8, rotation=12)
        ax.grid(axis="y", alpha=0.25)
    # 第三格换成语义正确的图例说明：correct vs wrong 的跨域对比
    axes[2].clear()
    axes[2].bar(x - w / 2, [r[idx["cross_mean_conf_correct"]] or 0 for r in rows], w,
                label="correct", color="#2563EB")
    axes[2].bar(x + w / 2, [r[idx["cross_mean_conf_wrong"]] or 0 for r in rows], w,
                label="wrong", color="#DC2626")
    axes[2].set_title("Cross-domain mean confidence: correct vs wrong", fontsize=10)
    axes[2].set_xticks(x, labels, fontsize=8, rotation=12)
    axes[2].grid(axis="y", alpha=0.25)
    for ax in axes:
        ax.legend(fontsize=7)
    fig.suptitle("Deferral behaviour under distribution shift (T18)", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return True


def _sel(cross_block: dict, part: str, key: str):
    """CSV 取值小工具：没跑 --selective 时留空，不写 0 混淆视听。"""
    sel = (cross_block.get("selective") or {}).get(part)
    return "" if not sel else sel.get(key, "")


def main(argv=None):
    ap = argparse.ArgumentParser(description="四分类跨域评测（TrashNet）")
    ap.add_argument("--run", default="")
    ap.add_argument("--runs", default=DEFAULT_RUNS)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES4)
    ap.add_argument("--raw", default=DEFAULT_RAW4)
    ap.add_argument("--samples-trash", default=DEFAULT_SAMPLES_TRASH)
    ap.add_argument("--raw-trash", default=DEFAULT_RAW_TRASH)
    ap.add_argument("--cross-split", default="test")
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--figures", default=DEFAULT_FIGS)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--selective", action="store_true",
                    help="额外按已标定 tau_conf 复算域外的弃权/过错捕获（接论文主线）")
    ap.add_argument("--t15", default=str(Path(DEFAULT_TABLES) / "T15_threshold_calibration.json"),
                    help="T15 标定表（--selective 从这里取该 run 的 tau_conf）")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    targets = [Path(args.run)] if args.run else [
        p for p in sorted(Path(args.runs).glob("*-s*"))
        if p.is_dir() and (p / "best.pt").is_file()
        and not p.name.endswith("-fine")          # 12 细类附录另表
        and not p.name.startswith("ft-")]          # 纠正回流再训练（T16），不进跨域网格
    targets = [t for t in targets if (t / "log.json").is_file()]
    if not targets:
        print("ERROR: 找不到可评测的 run（先训练）", file=sys.stderr)
        return 2

    results = []
    for t in targets:
        try:
            res = eval_run(t, args, device)
        except FileNotFoundError as exc:
            print("SKIP " + t.name + "：" + str(exc), file=sys.stderr)
            continue
        results.append(res)
        cd = res["cross_domain"]
        print("[cross] %s in-domain acc=%.4f macroF1=%.4f | TrashNet acc=%.4f (majority=%.4f, lift=%+.4f) "
              "macroF1(all4)=%.4f macroF1(present=%d)=%.4f (delta_acc=%.4f)"
              % (res["run_id"], res["in_domain"]["accuracy"], res["in_domain"]["macro_f1"],
                 cd["accuracy"], cd["accuracy_majority_baseline"], cd["accuracy_lift_over_majority"],
                 cd["macro_f1"], len(cd["classes_present"]), cd["macro_f1_present"],
                 res["drop_accuracy"]))
        sel = (res["cross_domain"].get("selective") or {})
        if sel and "cross_domain" in sel:
            ci, cc = sel["in_domain"], sel["cross_domain"]
            print("[selective] %s defer 域内 %.3f / 域外 %.3f | 错误捕获率 域内 %s / 域外 %s | "
                  "域外 mean_conf(对=%s,错=%s)"
                  % (res["run_id"], ci["defer_rate"], cc["defer_rate"], ci["errors_caught_rate"],
                     cc["errors_caught_rate"], cc["mean_conf_correct"], cc["mean_conf_wrong"]))
        save_figure(res["cross_domain"],
                    Path(args.figures) / ("F10_cross_domain_confmat_%s.png" % res["run_id"]))

    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "T17_cross_domain.json").write_text(
        json.dumps({"metrics_note": NOTE_JSON, "runs": results},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = tables / "T17_cross_domain.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "model", "in_acc", "in_macro_f1", "cross_acc",
                    "cross_acc_majority_baseline", "cross_acc_lift_over_majority",
                    "cross_macro_f1_all4", "cross_macro_f1_present", "cross_n_classes_present",
                    "cross_classes_present", "delta_acc",
                    "cross_defer_rate", "cross_acc_on_kept", "cross_errors_caught_rate",
                    "indomain_defer_rate", "indomain_errors_caught_rate"])
        for r in results:
            cd = r["cross_domain"]
            w.writerow([r["run_id"], r["model"], r["in_domain"]["accuracy"],
                        r["in_domain"]["macro_f1"], cd["accuracy"],
                        cd["accuracy_majority_baseline"], cd["accuracy_lift_over_majority"],
                        cd["macro_f1"], cd["macro_f1_present"], len(cd["classes_present"]),
                        "|".join(cd["classes_present"]), r["drop_accuracy"],
                        _sel(cd, "cross_domain", "defer_rate"),
                        _sel(cd, "cross_domain", "accuracy_on_kept"),
                        _sel(cd, "cross_domain", "errors_caught_rate"),
                        _sel(cd, "in_domain", "defer_rate"),
                        _sel(cd, "in_domain", "errors_caught_rate")])
    rows18 = t18_rows(results)
    if rows18:
        t18_path = tables / "T18_cross_domain_selective.csv"
        with t18_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(T18_HEADER)
            w.writerows(rows18)
        print("[cross] 写出 " + str(t18_path))
        if plot_f11(rows18, Path(args.figures) / "F11_cross_domain_deferral.png"):
            print("[cross] 写出 F11_cross_domain_deferral.png")
    print("[cross] 写出 " + str(csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
