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
    pred = logits.argmax(1)
    acc = float((pred == labels).mean())
    f1s, per_class = [], {}
    for c in range(n_classes):
        tp = int(((pred == c) & (labels == c)).sum())
        fp = int(((pred == c) & (labels != c)).sum())
        fn = int(((pred != c) & (labels == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        f1s.append(f1)
        per_class[CATEGORY_KEYS[c]] = {"support": int((labels == c).sum()),
                                       "precision": round(p, 6), "recall": round(rc, 6),
                                       "f1": round(f1, 6)}
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, pred):
        cm[int(t), int(p)] += 1
    return {"n": int(len(labels)), "accuracy": round(acc, 6),
            "macro_f1": round(float(np.mean(f1s)), 6),
            "per_class": per_class, "confusion_matrix": cm.tolist()}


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

    return {"run_id": run_dir.name, "model": model_name,
            "in_domain": {"split": "garbage12/test", **in_domain},
            "cross_domain": {"dataset": "TrashNet", "split": args.cross_split or "all",
                             **cross},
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
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    targets = [Path(args.run)] if args.run else [
        p for p in sorted(Path(args.runs).glob("*-s*"))
        if p.is_dir() and (p / "best.pt").is_file() and not p.name.endswith("-fine")]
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
        print("[cross] %s in-domain acc=%.4f macroF1=%.4f | TrashNet acc=%.4f macroF1=%.4f (Δ=%.4f)"
              % (res["run_id"], res["in_domain"]["accuracy"], res["in_domain"]["macro_f1"],
                 res["cross_domain"]["accuracy"], res["cross_domain"]["macro_f1"],
                 res["drop_accuracy"]))
        save_figure(res["cross_domain"],
                    Path(args.figures) / ("F10_cross_domain_confmat_%s.png" % res["run_id"]))

    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "T17_cross_domain.json").write_text(
        json.dumps({"runs": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = tables / "T17_cross_domain.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "model", "in_acc", "in_macro_f1", "cross_acc", "cross_macro_f1",
                    "delta_acc"])
        for r in results:
            w.writerow([r["run_id"], r["model"], r["in_domain"]["accuracy"],
                        r["in_domain"]["macro_f1"], r["cross_domain"]["accuracy"],
                        r["cross_domain"]["macro_f1"], r["drop_accuracy"]])
    print("[cross] 写出 " + str(csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
