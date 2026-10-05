"""tools/retrain_from_reviews - 人工审核纠正回流再训练（闭环第二级）。

背景
----
第一级闭环是原型记忆（app/review_store.py）：人工确认后，同一张/极相似图下一次就能被
accept_memory 命中。但它是实例级的，不泛化到同类新样本（docs/30 §6 已知局限 1-2）。
本工具实现第二级：把人工确认过的图片真正喂回模型，用低学习率微调 + 原训练集 rehearsal
防遗忘，产出一个可部署的新权重。

流程
----
1. 从 artifacts/review/review.db 读出 status=reviewed 且有人工四类标签的记录；
2. 人工标签 -> 类别下标（clf4.mapping.CATEGORY_KEYS 顺序）；图片取自
   artifacts/review/images/<sha1>.<ext>；
3. 纠正样本按 --holdout（默认 0.2）切出留出集，其余用于微调；
4. 混入原训练集的 --rehearsal（默认 0.25）防止灾难性遗忘；类权重用逆频率；
5. 从 --base 的 best.pt 继续训练（全参数，lr 默认 1e-4，cosine，AMP）；
6. 报告 before/after：留出纠正集准确率、全部纠正集准确率、原 test 集准确率
   （回退超过 --max-test-drop 时打印 WARN），并落 T16 JSON；
7. 保存 artifacts/clf4/runs/ft-<stamp>-<base>/best.pt + log.json，
   可选用 --export-onnx 导出部署权重。

退出码：0 成功；2 无纠正样本/输入缺失；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from clf4.data import (build_transforms, filter_split, inverse_frequency_weights,
                       load_samples, make_loader)
from clf4.mapping import CATEGORY_KEYS
from clf4.models import build_model
from clf4.train import evaluate_split, resolve_device, set_seed

DEFAULT_DB = "artifacts/review/review.db"
DEFAULT_IMAGES = "artifacts/review/images"
DEFAULT_BASE = "artifacts/clf4/runs/gcnet_eb3-s0"
DEFAULT_SAMPLES = "data4/splits/samples4.csv"
DEFAULT_RAW = "data4/raw/garbage12"
DEFAULT_TABLES = "artifacts/clf4/tables"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
REVIEWED = ("reviewed", "confirmed", "done")


class ReviewDataset:
    """人工审核图片 -> (tensor, label, index)。路径为绝对路径。"""

    def __init__(self, items, image_size=224, train=False):
        self.items = list(items)
        self.transform = build_transforms(image_size, train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), int(label), i


def _find_image(images_dir: Path, sha1: str):
    for ext in IMG_EXTS:
        p = images_dir / (sha1 + ext)
        if p.is_file():
            return p
    return None


def read_records(db, images_dir):
    """返回 (items, skipped, cols)。items = [(Path, label_index), ...]。"""
    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError("审核库不存在：" + str(db))
    con = sqlite3.connect("file:" + db.as_posix() + "?mode=ro", uri=True)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(review_records)")]
        if "sha1" not in cols:
            raise RuntimeError("review_records 缺 sha1 列：" + str(cols))
        # 库里 human_category 存的是**整数 category_id**（0..3）；部分版本另有 human_coarse4
        # 存字符串 key；human_fine 存 12 细类名。三者任一可用即可，按可靠性排序。
        cand = [c for c in ("human_coarse4", "human_category", "human_fine") if c in cols]
        if not cand:
            raise RuntimeError("review_records 缺人工标注列（human_category/human_coarse4/human_fine）")
        status_col = "status" if "status" in cols else None
        sel = "sha1, " + ", ".join(cand) + ((", " + status_col) if status_col else "")
        rows = con.execute("SELECT " + sel + " FROM review_records").fetchall()
    finally:
        con.close()

    def _label_of(vals):
        for v in vals:
            if v is None or str(v) == "":
                continue
            if isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit()):
                i = int(v)
                if 0 <= i < len(CATEGORY_KEYS):
                    return i
                continue
            key = str(v).strip().lower()
            if key == "other":
                key = "residual"
            if key in CATEGORY_KEYS:
                return CATEGORY_KEYS.index(key)
            try:
                from clf4.mapping import category_of
                return int(category_of(key))
            except Exception:                                   # noqa: BLE001
                continue
        return None

    images_dir = Path(images_dir)
    items, skipped = [], []
    for row in rows:
        sha1 = row[0]
        vals = list(row[1:1 + len(cand)])
        status = row[1 + len(cand)] if len(row) > 1 + len(cand) else "reviewed"
        if status is not None and str(status).lower() not in REVIEWED:
            skipped.append({"sha1": sha1, "why": "status=" + str(status)})
            continue
        label = _label_of(vals)
        if label is None:
            skipped.append({"sha1": sha1, "why": "无可用人工标签：" + repr(vals)})
            continue
        img = _find_image(images_dir, sha1)
        if img is None:
            skipped.append({"sha1": sha1, "why": "图片缺失"})
            continue
        items.append((img, label))
    return items, skipped, cols


def _mix_loader(datasets, batch_size, shuffle, num_workers=0):
    from torch.utils.data import ConcatDataset, DataLoader
    ds = ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    return loader, ds


def main(argv=None):
    ap = argparse.ArgumentParser(description="人工审核纠正回流再训练")
    ap.add_argument("--base", default=DEFAULT_BASE, help="基准 run 目录（含 best.pt）")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default="artifacts/clf4/runs")
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rehearsal", type=float, default=0.25, help="混入原训练集比例")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--max-test-drop", type=float, default=0.02)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    import torch
    import torch.nn as nn

    base = Path(args.base)
    if not (base / "best.pt").is_file():
        print("ERROR: 基准权重不存在：" + str(base / "best.pt"), file=sys.stderr)
        return 2
    log = json.loads((base / "log.json").read_text(encoding="utf-8"))
    model_name = log["config"]["model"]

    items, skipped, cols = read_records(args.db, args.images)
    if not items:
        print("ERROR: 没有可用的人工确认样本（跳过 %d 条）" % len(skipped), file=sys.stderr)
        for s in skipped[:5]:
            print("  - " + str(s), file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(items))
    n_hold = max(1, int(round(args.holdout * len(items)))) if len(items) > 2 else 0
    hold_items = [items[i] for i in order[:n_hold]]
    ft_items = [items[i] for i in order[n_hold:]]

    rows = load_samples(args.samples)
    train_rows = filter_split(rows, "train")
    k = int(round(args.rehearsal * len(train_rows)))
    keep = np.sort(rng.choice(len(train_rows), size=min(k, len(train_rows)), replace=False))
    rehearsal_rows = [train_rows[i] for i in keep]

    plan = {
        "base": base.as_posix(), "model": model_name,
        "n_reviewed": len(items), "n_skipped": len(skipped),
        "n_ft": len(ft_items), "n_holdout": len(hold_items),
        "n_rehearsal": len(rehearsal_rows),
        "class_counts": {CATEGORY_KEYS[c]: int(sum(1 for _, y in items if y == c))
                         for c in range(len(CATEGORY_KEYS))},
        "columns": cols,
    }
    print("[retrain] 计划：" + json.dumps(plan, ensure_ascii=False))
    if args.dry_run:
        return 0

    set_seed(args.seed)
    dev = resolve_device(args.device)

    rehearsal_ds = make_loader(rehearsal_rows, raw_root=args.raw, image_size=args.image_size,
                               train=True, batch_size=args.batch,
                               num_workers=args.num_workers, shuffle=False)[1]
    ft_loader, _ = _mix_loader([ReviewDataset(ft_items, args.image_size, True), rehearsal_ds],
                               args.batch, True, args.num_workers)
    hold_loader, _ = _mix_loader([ReviewDataset(hold_items, args.image_size, False)],
                                 args.batch, False, args.num_workers)
    allrev_loader, _ = _mix_loader([ReviewDataset(items, args.image_size, False)],
                                   args.batch, False, args.num_workers)
    test_loader, _ = make_loader(filter_split(rows, "test"), raw_root=args.raw,
                                 image_size=args.image_size, train=False,
                                 batch_size=args.batch, num_workers=args.num_workers,
                                 shuffle=False)

    model = build_model(model_name, n_classes=4, pretrained=False)
    model.load_state_dict(torch.load(base / "best.pt", map_location="cpu",
                                     weights_only=False)["state_dict"])
    model.to(dev)

    def acc(loader):
        _, _, lg, lb = evaluate_split(model, loader, dev)
        return float((lg.argmax(1) == lb).mean()), len(lb)

    before_hold = acc(hold_loader)[0] if hold_items else None
    before_all = acc(allrev_loader)[0]
    before_test = acc(test_loader)[0]

    labels = [y for _, y in ft_items] + [int(r["category_id"]) for r in rehearsal_rows]
    w = inverse_frequency_weights([{"category_id": y} for y in labels], n_classes=4)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev),
                               label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    amp = dev.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history = []
    model.train()
    for ep in range(1, args.epochs + 1):
        tot, n, correct = 0.0, 0, 0
        for x, y, _idx in ft_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                out = model(x)
                loss = crit(out.float(), y)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot += float(loss.detach()) * int(y.numel())
            n += int(y.numel())
            correct += int((out.detach().argmax(1) == y).sum())
        sched.step()
        entry = {"epoch": ep, "train_loss": round(tot / max(1, n), 6),
                 "train_acc": round(correct / max(1, n), 6)}
        if hold_items:
            entry["holdout_acc"] = round(acc(hold_loader)[0], 6)
        entry["review_all_acc"] = round(acc(allrev_loader)[0], 6)
        history.append(entry)
        print("[retrain] ep%d/%d " % (ep, args.epochs) + json.dumps(entry), flush=True)

    after_hold = acc(hold_loader)[0] if hold_items else None
    after_all = acc(allrev_loader)[0]
    after_test = acc(test_loader)[0]

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir = Path(args.out) / ("ft-" + stamp + "-" + base.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "meta": {"run_id": run_dir.name, "model": model_name, "seed": args.seed,
                         "base_run": base.name, "n_reviewed": len(items),
                         "rehearsal": args.rehearsal, "epochs": args.epochs,
                         "lr": args.lr}},
               run_dir / "best.pt")
    payload = {
        "run_id": run_dir.name, "base_run": base.name, "model": model_name,
        "n_reviewed": len(items), "n_ft": len(ft_items), "n_holdout": len(hold_items),
        "n_rehearsal": len(rehearsal_rows), "skipped": skipped,
        "before": {"holdout_acc": before_hold, "review_all_acc": before_all,
                   "test_acc": before_test},
        "after": {"holdout_acc": after_hold, "review_all_acc": after_all,
                  "test_acc": after_test},
        "delta": {"holdout_acc": None if after_hold is None else round(after_hold - before_hold, 6),
                  "review_all_acc": round(after_all - before_all, 6),
                  "test_acc": round(after_test - before_test, 6)},
        "history": history, "exported_onnx": None,
    }
    (run_dir / "log.json").write_text(
        json.dumps({"config": {"model": model_name, "image_size": args.image_size},
                    "best": {"val_macro_f1": None}, "retrain": payload},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.export_onnx:
        from clf4.export_onnx import export
        onnx_path = Path("artifacts/clf4/models") / (run_dir.name + ".onnx")
        report = export(model_name, str(run_dir / "best.pt"), str(onnx_path),
                        image_size=args.image_size)
        payload["exported_onnx"] = {"path": str(onnx_path), "report": report}

    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    out_json = tables / "T16_retrain_from_reviews.json"
    store = {"rounds": []}
    if out_json.is_file():
        try:
            store = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            store = {"rounds": []}
    store.setdefault("rounds", []).append(payload)
    out_json.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[retrain] 完成 " + run_dir.as_posix())
    print("[retrain] 纠正集 %.4f -> %.4f | 留出纠正集 %s -> %s | 原 test %.4f -> %.4f"
          % (before_all, after_all, before_hold, after_hold, before_test, after_test))
    if after_test < before_test - args.max_test_drop:
        print("[retrain] WARN: 原 test 集回退 %.4f 超过阈值 %.4f"
              % (before_test - after_test, args.max_test_drop), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
