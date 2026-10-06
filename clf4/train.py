"""clf4.train - 两阶段迁移学习微调（5 模型 × 3 seeds，固定 split）。

训练协议（docs\\29 §2.3，decision-complete）
------------------------------------------
- 阶段一（冻结骨干）：只训 GC 块 + 分类头，``epochs1`` 轮，lr 1e-3。
- 阶段二（全解冻）：差分 lr（骨干 ``lr_backbone=1e-4`` / 头 ``lr_head=1e-3``），
  cosine 退火，``epochs2`` 轮，early-stop patience 5，AMP，batch 32，label_smoothing 0.1。
- 增强：RandomResizedCrop(224, 0.7~1.0) + 水平翻转 + Rotation(15) + ColorJitter。
- 类不均衡：逆频率类权重（``--no-class-weights`` 关闭）；模型选择用 **val macro-F1**。

产物（单次 run）
----------------
``artifacts/clf4/runs/<model>-s<seed>/``
- ``best.pt`` / ``last.pt``    权重（含 state_dict 与 meta）
- ``log.json``                 逐 epoch 记录 + 配置 + 用时 + code commit
- ``curves.json``              给 F8_3 训练曲线的紧凑数组
- ``test_logits.npz``          最优权重在 test 上的 logits（评估与人工审核模拟用）
``artifacts/clf4/runs/index.csv`` 追加一行（幂等：同 run_id 覆盖）

退出码：0 成功；2 输入非法；1 未预期异常。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from clf4.data import (DEFAULT_IMAGE_SIZE, DEFAULT_RAW_ROOT, Data4Error, category_counts,
                       filter_split, inverse_frequency_weights, load_samples, make_loader)
from clf4.models import MODEL_NAMES, build_model, parameter_groups, set_frozen, trainable_parameter_count

DEFAULT_SAMPLES = "data4/splits/samples4.csv"
DEFAULT_OUT = "artifacts/clf4"
def run_id_for(model: str, seed: int, tag: str = "", fine: bool = False) -> str:
    """run_id = ``<model>-s<seed>[-<tag>][-fine]``。

    ``tag`` 用来区分**同模型同 seed 的不同数据版本或复跑**，且**直接拼接、不加分隔符**
    （``tag="v3"`` -> ``gcnet_eb3-s0v3``），以便与既有产物目录和
    ``tools/retrain_v3.ps1`` 的路径约定一致。没有 tag 时行为与历史完全一致（D-32）。
    """
    tag = (tag or "").strip().strip("-").strip()
    return f"{model}-s{seed}{tag}" + ("-fine" if fine else "")


INDEX_HEADER = ("run_id", "model", "seed", "config_hash", "best_val_macro_f1", "best_epoch",
                "epochs_run", "n_train", "n_val", "n_params_trainable", "seconds", "device",
                "status", "code_commit")


class Train4Error(RuntimeError):
    """输入/配置非法（CLI 退出码 2）。"""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    import torch
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _amp_ctx(device: str, enabled: bool):
    import torch
    if not enabled or device != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def macro_f1_from_confmat(cm: np.ndarray) -> float:
    """由混淆矩阵算 macro-F1（与 sklearn 同定义，逐位可对齐）。"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.where(denom == 0, 1, denom), 0.0)
    present = cm.sum(axis=1) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def drop_unlabeled(rows, key: str = "class_id", min_label: int = 0):
    """Return (kept, n_dropped): drop rows whose integer label is < min_label.

    The 12-class fine head can only consume rows that carry a fine-grained
    label. Several pool sources ship class_id = -1 meaning "no fine label"
    (see clf4.data.load_samples); feeding those to CrossEntropyLoss makes the
    CUDA kernel assert t >= 0 and t < n_classes and kills the whole process
    AFTER training already succeeded -- that is exactly what killed the
    2026-10-06 gcnet_eb3-s0v3-fine run. train/val were filtered but test was
    not, so this helper puts every split on one code path.
    """
    kept, dropped = [], 0
    for r in rows:
        try:
            ok = int(r[key]) >= min_label
        except (KeyError, TypeError, ValueError):
            ok = False
        if ok:
            kept.append(r)
        else:
            dropped += 1
    return kept, dropped

def evaluate_split(model, loader, device: str, n_classes: int = 4):
    """返回 (loss_sum, n, logits, labels)。

    loss 用**无类权重**的 CE（与报告口径一致）；**eval 阶段不做 autocast**，
    logits 为 fp32，保证 test 指标可复现（AMP 只作用于训练）。
    """
    import torch
    import torch.nn as nn
    crit = nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    logits_all, labels_all = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for x, y, _idx in loader:
            if int(y.min()) < 0:
                raise Train4Error(
                    "evaluate_split got label < 0 (batch labels="
                    f"{sorted(set(int(v) for v in y.tolist()))[:6]}); an eval split "
                    "still contains rows without a valid class label")
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with _amp_ctx(device, False):
                out = model(x)
            loss_sum += float(crit(out.float(), y))
            n += int(y.numel())
            logits_all.append(out.float().cpu().numpy())
            labels_all.append(y.cpu().numpy())
    return loss_sum, n, np.concatenate(logits_all), np.concatenate(labels_all)


def _confmat(labels, preds, n_classes: int = 4) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm


def extract_features(model, loader, device: str):
    """分类头**之前**的池化画像 (N,D) float32 + 标签；供人工审核模拟与原型记忆分析。"""
    import torch
    model.eval()
    embs, labels = [], []
    with torch.no_grad():
        for x, y, _idx in loader:
            x = x.to(device, non_blocking=True)
            embs.append(model.embed(x).float().cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(embs), np.concatenate(labels)


def load_init_weights(model, path) -> dict:
    """用另一次 run 的权重初始化当前模型；**形状不匹配的层自动跳过**（如 4 分类头 -> 12 分类头）。

    返回可追溯的报告 dict（载入/跳过层数与名字），不做任何静默的全量覆盖。
    """
    import torch

    iw = Path(path)
    if not iw.is_file():
        raise FileNotFoundError(f"--init-weights 不存在：{iw}")
    payload = torch.load(iw, map_location="cpu", weights_only=False)
    src = payload.get("state_dict", payload)
    own = model.state_dict()
    loaded, skipped = [], []
    for k, v in src.items():
        if k in own and tuple(own[k].shape) == tuple(getattr(v, "shape", ())):
            own[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(own)
    return {"path": iw.as_posix(), "n_loaded": len(loaded), "n_skipped": len(skipped),
            "skipped": skipped[:12],
            "note": "形状不匹配的层（如分类头）保持原初始化"}


def train_one(args) -> dict:
    import torch
    import torch.nn as nn

    from analysis.lib.config import code_commit, config_hash

    device = resolve_device(args.device)
    set_seed(args.seed)
    rows = load_samples(args.samples)
    train_rows, val_rows = filter_split(rows, "train"), filter_split(rows, "val")
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
        val_rows = val_rows[: max(1, args.limit_train // 4)]

    n_classes = 12 if args.fine else 4
    target_key = "class_id" if args.fine else "category_id"
    if args.fine:
        # 细类头只接受**有细类标签**的样本：池里 TrashNet 有 25 张没有 12 细类归属
        # （class_id=-1，见 clf4.data.load_samples 的说明），直接喂 CrossEntropyLoss 会
        # 越界报错（2026-10-06 修）。粗类头不受影响——它们的 category_id 始终有效。
        n_drop = sum(1 for r in train_rows + val_rows if int(r["class_id"]) < 0)
        if n_drop:
            train_rows = [r for r in train_rows if int(r["class_id"]) >= 0]
            val_rows = [r for r in val_rows if int(r["class_id"]) >= 0]
        # NOTE: the same guard is re-applied to the test split further down
        # (drop_unlabeled); never remove one without the other.
            print(f"[fine] 细类头过滤无标签样本 {n_drop} 张（class_id<0）",
                  flush=True)
    cfg = {"model": args.model, "seed": args.seed, "image_size": args.image_size,
           "epochs1": args.epochs1, "epochs2": args.epochs2, "batch_size": args.batch,
           "lr_phase1": args.lr_phase1, "lr_backbone": args.lr_backbone, "lr_head": args.lr_head,
           "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
           "class_weights": bool(args.class_weights), "patience": args.patience,
           "n_classes": n_classes, "fine": bool(args.fine), "samples": Path(args.samples).as_posix(),
           "raw": Path(args.raw).as_posix(), "aug_profile": args.aug_profile}
    cfg_h = config_hash(cfg)
    run_id = run_id_for(args.model, args.seed, args.tag, args.fine)
    out_dir = Path(args.out) / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, n_classes=n_classes, pretrained=not args.no_pretrained).to(device)
    init_report = None
    if args.init_weights:
        init_report = load_init_weights(model, args.init_weights)
        print(f"[{run_id}] 已用 {Path(args.init_weights).name} 初始化：载入 "
              f"{init_report['n_loaded']} 层，跳过 {init_report['n_skipped']} 层"
              f"（{', '.join(init_report['skipped'][:4])}）", flush=True)
    weights = None
    if args.class_weights:
        weights = torch.tensor(inverse_frequency_weights(train_rows, n_classes=n_classes,
                                                         key=target_key),
                               dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    train_tf = None
    if args.aug_profile != "base":
        from clf4.data import build_transforms
        train_tf = build_transforms(args.image_size, train=True, profile=args.aug_profile)
    sampler = None
    if args.balanced_sampler:
        from clf4.data import class_balanced_sampler
        sampler = class_balanced_sampler(train_rows, key=target_key, n_classes=n_classes,
                                        seed=args.seed)
        print(f"[{run_id}] 均衡采样已开启（每类等概率，num_samples={len(train_rows)}）", flush=True)
    train_loader, _ = make_loader(train_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=True, batch_size=args.batch,
                                  num_workers=args.num_workers, seed=args.seed, fine=args.fine,
                                  transform=train_tf, sampler=sampler)
    val_loader, _ = make_loader(val_rows, raw_root=args.raw, image_size=args.image_size,
                                train=False, batch_size=args.batch,
                                num_workers=args.num_workers, shuffle=False, fine=args.fine)

    log = {"run_id": run_id, "config": cfg, "config_hash": cfg_h, "device": device,
           "init_weights": init_report,
           "code_commit": code_commit(), "torch": torch.__version__,
           "cuda": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "n_train": len(train_rows), "n_val": len(val_rows), "epochs": []}
    t_start = time.time()

    # ---------------- 阶段一：冻结骨干 ----------------
    set_frozen(model, True)
    log["n_params_phase1"] = trainable_parameter_count(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr_phase1, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": [], "phase": []}
    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    epochs_run = 0
    if args.resume:
        _ck = out_dir / "best.pt"
        if not _ck.is_file():
            raise Train4Error(f"--resume needs an existing checkpoint: {_ck}")
        _pl = torch.load(_ck, map_location="cpu", weights_only=False)
        _meta = _pl.get("meta", {})
        model.load_state_dict(_pl["state_dict"])
        model.to(device)
        best = {"macro_f1": float(_meta.get("best_val_macro_f1", -1.0)),
                "epoch": int(_meta.get("best_epoch", -1)), "state": None}
        epochs_run = max(0, best["epoch"])
        args.epochs1, args.epochs2 = 0, 0
        log["resumed_from"] = _ck.as_posix()
        print(f"[{run_id}] --resume: training skipped, reusing {_ck.name} "
              f"(best_val_macro_f1={best['macro_f1']:.4f} @ ep{best['epoch']})", flush=True)
    for epoch in range(1, args.epochs1 + 1):
        tr = _train_epoch(model, train_loader, crit, opt, scaler, device, args)
        va_loss, va_n, va_logits, va_labels = evaluate_split(model, val_loader, device)
        va_pred = va_logits.argmax(1)
        va_f1 = macro_f1_from_confmat(_confmat(va_labels, va_pred, n_classes))
        va_acc = float((va_pred == va_labels).mean())
        epochs_run += 1
        _record(log, history, epoch, "phase1", tr, va_loss / va_n, va_acc, va_f1, args.lr_phase1)
        if va_f1 > best["macro_f1"]:
            best = {"macro_f1": va_f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(f"[{run_id}] ph1 ep{epoch}/{args.epochs1} train_loss={tr['loss']:.4f} "
              f"val_acc={va_acc:.4f} val_macroF1={va_f1:.4f}", flush=True)

    # ---------------- 阶段二：全解冻 + 差分 lr + cosine ----------------
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    set_frozen(model, False)
    log["n_params_phase2"] = trainable_parameter_count(model)
    groups = parameter_groups(model, backbone_lr=args.lr_backbone, head_lr=args.lr_head)
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs2))
    since_improve = 0
    for epoch in range(1, args.epochs2 + 1):
        tr = _train_epoch(model, train_loader, crit, opt, scaler, device, args)
        va_loss, va_n, va_logits, va_labels = evaluate_split(model, val_loader, device)
        va_pred = va_logits.argmax(1)
        va_f1 = macro_f1_from_confmat(_confmat(va_labels, va_pred, n_classes))
        va_acc = float((va_pred == va_labels).mean())
        sched.step()
        epochs_run += 1
        cur_lr = float(opt.param_groups[-1]["lr"])
        _record(log, history, epoch, "phase2", tr, va_loss / va_n, va_acc, va_f1, cur_lr)
        print(f"[{run_id}] ph2 ep{epoch}/{args.epochs2} train_loss={tr['loss']:.4f} "
              f"val_acc={va_acc:.4f} val_macroF1={va_f1:.4f} lr={cur_lr:.2e}", flush=True)
        if va_f1 > best["macro_f1"] + 1e-9:
            best = {"macro_f1": va_f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= args.patience:
                log["early_stopped_at"] = epoch
                print(f"[{run_id}] early stop @ ep{epoch}（patience={args.patience}）", flush=True)
                break
        if args.smoke:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save({"state_dict": model.state_dict(), "meta": {"run_id": run_id, "model": args.model,
                "seed": args.seed, "config_hash": cfg_h, "best_val_macro_f1": best["macro_f1"],
                "best_epoch": best["epoch"], "code_commit": code_commit()}},
               out_dir / "best.pt")
    torch.save({"state_dict": model.state_dict(), "meta": {"run_id": run_id, "epoch": epochs_run}},
               out_dir / "last.pt")

    # 训练池可以不含 test 划分（例如 samples4r.csv：诚实评测集单独放在别的 CSV 里，
    # 由 tools/eval_open_set 消费）。此时跳过 test 派生产物，只保留 val。
    try:
        test_rows = filter_split(rows, "test")
        if args.fine:
            test_rows, _n_te_drop = drop_unlabeled(test_rows, "class_id")
            if _n_te_drop:
                print(f"[fine] dropped {_n_te_drop} test rows with class_id<0 "
                      "(no fine-grained label)", flush=True)
    except Data4Error:
        test_rows = []
        log["test_split"] = "absent"
        print(f"[{run_id}] 该 CSV 无 test 划分，跳过 test_logits/test_embed 导出", flush=True)
    _, _, va_logits, va_labels = evaluate_split(model, val_loader, device)
    np.savez_compressed(out_dir / "val_logits.npz", logits=va_logits.astype(np.float32),
                        labels=va_labels.astype(np.int64))
    if not test_rows:
        log["seconds"] = round(time.time() - t_start, 3)
        log["best"] = {"val_macro_f1": best["macro_f1"], "epoch": best["epoch"]}
        log["epochs_run"] = epochs_run
        log["status"] = "ok(no_test_split)"
        (out_dir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
        _append_index(Path(args.out) / "runs" / "index.csv", {
            "run_id": run_id, "model": args.model, "seed": args.seed, "config_hash": cfg_h,
            "best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"],
            "epochs_run": epochs_run, "n_train": len(train_rows), "n_val": len(val_rows)})
        return log
    test_loader, _ = make_loader(test_rows, raw_root=args.raw, image_size=args.image_size,
                                 train=False, batch_size=args.batch,
                                 num_workers=args.num_workers, shuffle=False, fine=args.fine)
    _, _, te_logits, te_labels = evaluate_split(model, test_loader, device)
    te_emb, _emb_labels = extract_features(model, test_loader, device)
    np.savez_compressed(out_dir / "test_embed.npz",
                        embedding=te_emb.astype(np.float16),
                        labels=te_labels.astype(np.int64),
                        sample_ids=np.array([r["sample_id"] for r in test_rows], dtype=object))
    np.savez_compressed(out_dir / ("test_logits_fine.npz" if args.fine else "test_logits.npz"),
                        logits=te_logits.astype(np.float32),
                        labels=te_labels.astype(np.int64),
                        sample_ids=np.array([r["sample_id"] for r in test_rows], dtype=object),
                        fine_ids=np.array([int(r["class_id"]) for r in test_rows], dtype=np.int64),
                        splits=np.array([r["split"] for r in test_rows], dtype=object))
    log["seconds"] = round(time.time() - t_start, 3)
    log["best"] = {"val_macro_f1": best["macro_f1"], "epoch": best["epoch"]}
    log["epochs_run"] = epochs_run
    log["status"] = "ok"
    (out_dir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    (out_dir / "curves.json").write_text(json.dumps(history, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    _append_index(Path(args.out) / "runs" / "index.csv", {
        "run_id": run_id, "model": args.model, "seed": args.seed, "config_hash": cfg_h,
        "best_val_macro_f1": round(best["macro_f1"], 6), "best_epoch": best["epoch"],
        "epochs_run": epochs_run, "n_train": len(train_rows), "n_val": len(val_rows),
        "n_params_trainable": log.get("n_params_phase2", 0), "seconds": log["seconds"],
        "device": device, "status": "ok", "code_commit": code_commit()})
    return log


def _train_epoch(model, loader, crit, opt, scaler, device: str, args) -> dict:
    import torch
    model.train()
    loss_sum, n, correct = 0.0, 0, 0
    for x, y, _idx in loader:
        if int(y.min()) < 0:
            raise Train4Error(
                "_train_epoch got label < 0 (batch labels="
                f"{sorted(set(int(v) for v in y.tolist()))[:6]})")
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with _amp_ctx(device, args.amp):
            out = model(x)
            loss = crit(out.float(), y)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        loss_sum += float(loss.detach()) * int(y.numel())
        n += int(y.numel())
        correct += int((out.detach().argmax(1) == y).sum())
        if args.smoke:
            break
    return {"loss": loss_sum / max(1, n), "acc": correct / max(1, n)}


def _record(log, history, epoch, phase, tr, va_loss, va_acc, va_f1, lr) -> None:
    log["epochs"].append({"epoch": epoch, "phase": phase, "train_loss": round(tr["loss"], 6),
                          "train_acc": round(tr["acc"], 6), "val_loss": round(va_loss, 6),
                          "val_acc": round(va_acc, 6), "val_macro_f1": round(va_f1, 6),
                          "lr": lr})
    history["train_loss"].append(tr["loss"])
    history["val_loss"].append(va_loss)
    history["val_acc"].append(va_acc)
    history["val_macro_f1"].append(va_f1)
    history["phase"].append(phase)


def _append_index(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("run_id") != row["run_id"]]
    rows.append({k: row.get(k, "") for k in INDEX_HEADER})
    with path.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(INDEX_HEADER))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in INDEX_HEADER})


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="clf4 两阶段迁移学习微调")
    ap.add_argument("--model", default="gcnet_eb3", choices=list(MODEL_NAMES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    ap.add_argument("--epochs1", type=int, default=5)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-phase1", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-class-weights", dest="class_weights", action="store_false", default=True)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--resume", action="store_true",
                    help="reuse runs/<run_id>/best.pt, skip training, redo val/test export")
    ap.add_argument("--limit-train", type=int, default=0, help="冒烟用：只用前 N 个训练样本")
    ap.add_argument("--smoke", action="store_true", help="每阶段 1 个 epoch、1 个 batch")
    ap.add_argument("--init-weights", default="",
                    help="用另一次 run 的 best.pt 初始化（形状不匹配的层自动跳过，"
                         "例如 4 分类头初始化 12 分类头；用于省 GPU 时长的续训/上采样）")
    ap.add_argument("--aug-profile", default="base", choices=["base", "strong"],
                    help="训练期增强档；base = 冻结原协议，strong = 混入真实照片时用（D-21）")
    ap.add_argument("--fine", action="store_true",
                    help="12 细类附录实验（n_classes=12，run_id 加 -fine 后缀）")
    ap.add_argument("--balanced-sampler", action="store_true",
                    help="D-33 均衡采样：按 1/类频 采样，使每类等概率（改采样分布，"
                         "与 --class-weights 改损失不同；二者可同时开启做消融）")
    ap.add_argument("--tag", default="",
                    help="run_id 后缀，用于区分同模型同 seed 的不同数据版本/复跑（如 v3 得 gcnet_eb3-s0v3）；"
                         "配 --out 共用 runs/ 根目录，避免目录嵌套")
    return ap


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    try:
        log = train_one(args)
    except (Data4Error, Train4Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[clf4.train] {log['run_id']} 完成：best_val_macro_f1="
          f"{log['best']['val_macro_f1']:.4f} @ ep{log['best']['epoch']}，"
          f"{log['seconds']:.1f}s -> {Path(args.out) / 'runs' / log['run_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
