"""tools/train_st_ablation.py - 单任务对照训练（与 clf4.mt 同一数据管线/缓存/日程）。

目的
----
论文 5.x 需要「单任务 vs 多任务」消融：多任务是一个共享骨干 + 双头（coarse+fine），
对照是「两个单任务模型」——一个只做四类、一个只做十二细类。为保证可比，本脚本
复用 clf4.mt 的 MTDataset / make_mt_loader（含 256px memmap 缓存）、同一增强、同一
两阶段日程（5 + 15 epoch）、同一 seed 与同一逆频率类权重，仅把双头换成单头。

用法::

    python -m tools.train_st_ablation --task coarse --seed 0
    python -m tools.train_st_ablation --task fine   --seed 0

产物：artifacts/clf4/runs/<model>-s<seed>-st<task>/{best.pt,log.json,test_logits.npz}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from clf4.data import filter_split, inverse_frequency_weights, load_samples
from clf4.models import build_model
from clf4.mt import (N_COARSE, N_FINE, fine_weights, make_mt_loader)
from clf4.train import _confmat, macro_f1_from_confmat, resolve_device, set_seed

DEFAULT_OUT = "artifacts/clf4/runs"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_CACHE = "data4/cache256"


def head_params(model):
    return list(model.head.parameters())


def set_frozen(model, frozen: bool) -> None:
    keep = {id(p) for p in head_params(model)}
    for p in model.parameters():
        p.requires_grad = (not frozen) or (id(p) in keep)


def parameter_groups(model, backbone_lr: float, head_lr: float):
    keep = {id(p) for p in head_params(model)}
    groups = [{"params": [], "lr": backbone_lr, "name": "backbone"},
              {"params": [], "lr": head_lr, "name": "head"}]
    for p in model.parameters():
        if p.requires_grad:
            groups[1 if id(p) in keep else 0]["params"].append(p)
    return [g for g in groups if g["params"]]


@torch.no_grad()
def evaluate(model, loader, device: str, task: str):
    model.eval()
    logits_all, labels_all = [], []
    for x, _yc, _yf, _i in loader:
        x = x.to(device, non_blocking=True)
        logits_all.append(model(x).float().cpu().numpy())
        labels_all.append((_yc if task == "coarse" else _yf).numpy())
    logits = np.concatenate(logits_all) if logits_all else np.zeros((0,))
    labels = np.concatenate(labels_all) if labels_all else np.zeros((0,), dtype=np.int64)
    n_classes = logits.shape[1] if logits.ndim == 2 else (4 if task == "coarse" else 12)
    mask = labels >= 0
    pred = logits.argmax(1)
    acc = float((pred[mask] == labels[mask]).mean()) if mask.any() else 0.0
    cm = _confmat(labels[mask], pred[mask], n_classes) if mask.any() else np.zeros((n_classes, n_classes))
    return {"acc": acc, "macro_f1": macro_f1_from_confmat(cm), "n": int(mask.sum()),
            "logits": logits, "labels": labels}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="单任务对照训练（coarse/fine）")
    ap.add_argument("--task", required=True, choices=["coarse", "fine"])
    ap.add_argument("--model", default="mobilenet_v3_large")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=".")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--epochs1", type=int, default=5)
    ap.add_argument("--epochs2", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-phase1", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-class-weights", dest="class_weights", action="store_false", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)
    rows = load_samples(args.samples)
    train_rows = filter_split(rows, "train")
    val_rows = filter_split(rows, "val")
    test_rows = filter_split(rows, "test")
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
        val_rows = val_rows[: max(1, args.limit_train // 4)]
        test_rows = test_rows[: max(1, args.limit_train // 4)]
    n_classes = N_COARSE if args.task == "coarse" else N_FINE
    tag = ("-" + args.tag.strip("-")) if args.tag else ""
    run_id = f"{args.model}-s{args.seed}{tag}-st{args.task}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = Path(args.cache_dir)
    cache_npy = cache / "images.npy" if (cache / "images.npy").is_file() else None
    cache_idx = cache / "index.json" if (cache / "index.json").is_file() else None
    tr_loader, _ = make_mt_loader(train_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=True, batch_size=args.batch,
                                  num_workers=args.num_workers, seed=args.seed,
                                  cache_npy=cache_npy, cache_index=cache_idx)
    va_loader, _ = make_mt_loader(val_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=False, batch_size=args.batch,
                                  num_workers=args.num_workers, shuffle=False,
                                  cache_npy=cache_npy, cache_index=cache_idx)
    te_loader, _ = make_mt_loader(test_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=False, batch_size=args.batch,
                                  num_workers=args.num_workers, shuffle=False,
                                  cache_npy=cache_npy, cache_index=cache_idx)

    model = build_model(args.model, n_classes=n_classes, pretrained=True).to(device)
    if args.class_weights:
        if args.task == "coarse":
            w = inverse_frequency_weights(train_rows, n_classes=N_COARSE)
        else:
            w = fine_weights(train_rows, N_FINE)
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        weight = None
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    log = {"run_id": run_id, "tool": "tools/train_st_ablation.py", "task": args.task,
           "config": {"model": args.model, "seed": args.seed, "epochs1": args.epochs1,
                      "epochs2": args.epochs2, "batch": args.batch,
                      "lr_phase1": args.lr_phase1, "lr_backbone": args.lr_backbone,
                      "lr_head": args.lr_head, "weight_decay": args.weight_decay,
                      "label_smoothing": args.label_smoothing, "patience": args.patience,
                      "image_size": args.image_size, "aug_profile": "base",
                      "single_task": True, "n_classes": n_classes},
           "device": device, "n_train": len(train_rows), "n_val": len(val_rows),
           "n_params": int(sum(p.numel() for p in model.parameters())), "epochs": []}
    best = {"macro_f1": -1.0, "epoch": 0, "state": None}

    def run_epoch(loader, opt=None, scaler=None, amp=False):
        training = opt is not None
        model.train(training)
        tot, n = 0.0, 0
        for x, yc, yf, _i in loader:
            x = x.to(device, non_blocking=True)
            y = (yc if args.task == "coarse" else yf).to(device, non_blocking=True)
            mask = y >= 0
            if not mask.any():
                continue
            with torch.set_grad_enabled(training):
                with torch.autocast("cuda", enabled=amp):
                    logits = model(x)
                    loss = crit(logits.float()[mask], y[mask])
                if training:
                    opt.zero_grad(set_to_none=True)
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()
            bs = int(mask.sum())
            tot += float(loss.detach()) * bs
            n += bs
            if args.smoke and n >= args.batch:
                break
        return tot / max(1, n)

    def record(epoch, phase, tr_loss):
        va = evaluate(model, va_loader, device, args.task)
        row = {"epoch": epoch, "phase": phase, "train_loss": round(tr_loss, 6),
               "val_acc": round(va["acc"], 6), "val_macro_f1": round(va["macro_f1"], 6)}
        log["epochs"].append(row)
        print(f"[{run_id}] ph{phase} ep{epoch} loss={tr_loss:.4f} "
              f"val_acc={va['acc']:.4f} val_macroF1={va['macro_f1']:.4f}", flush=True)
        return va

    set_frozen(model, True)
    opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=args.lr_phase1, weight_decay=args.weight_decay)
    set_frozen(model, False)
    opt2 = torch.optim.AdamW(parameter_groups(model, args.lr_backbone, args.lr_head),
                             weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, args.epochs2))
    use_amp = bool(args.amp) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    schedule = ([(1, 1), (2, 1)] if args.smoke else
                [(1, ep) for ep in range(1, args.epochs1 + 1)] +
                [(2, ep) for ep in range(1, args.epochs2 + 1)])
    since = 0
    epochs_run = 0
    for phase, ep in schedule:
        if phase == 1:
            set_frozen(model, True)
            tr_loss = run_epoch(tr_loader, opt1, amp=False)
            va = record(ep, 1, tr_loss)
            epochs_run = ep
        else:
            set_frozen(model, False)
            tr_loss = run_epoch(tr_loader, opt2, scaler=scaler, amp=use_amp)
            sched.step()
            va = record(ep, 2, tr_loss)
            epochs_run = args.epochs1 + ep
        if va["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": va["macro_f1"], "epoch": epochs_run,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            since = 0
        elif phase == 2:
            since += 1
            if since >= args.patience:
                print(f"[{run_id}] early stop @ ep{ep}", flush=True)
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save({"state_dict": model.state_dict(),
                "meta": {"run_id": run_id, "model": args.model, "seed": args.seed,
                         "single_task": True, "task": args.task, "n_classes": n_classes,
                         "best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"]}},
               out_dir / "best.pt")
    te = evaluate(model, te_loader, device, args.task)
    np.savez_compressed(out_dir / "test_logits.npz", logits=te["logits"].astype(np.float32),
                        labels=te["labels"].astype(np.int64))
    log["test"] = {"acc": round(te["acc"], 6), "macro_f1": round(te["macro_f1"], 6),
                   "n": te["n"], "best_epoch": best["epoch"]}
    log["best"] = {"val_macro_f1": best["macro_f1"], "epoch": best["epoch"]}
    log["epochs_run"] = epochs_run
    log["seconds"] = round(time.time() - t0, 1)
    log["status"] = "ok"
    (out_dir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(f"[{run_id}] done test_acc={te['acc']:.4f} test_f1={te['macro_f1']:.4f} "
          f"n={te['n']} {log['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
