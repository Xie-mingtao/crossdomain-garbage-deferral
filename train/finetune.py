"""M03：EfficientNet-B0 微调（契约 §6.5 C3；docs\\00 §7）。

- 训练数据：`samples.csv` 的 `src_train` / `src_val`（源域 TrashNet；目标域不训练）。
- 监督：ImageNet 预训练 + 224 resize/centercrop + ImageNet 归一化（与 `meta_preprocess` 一致）。
- 优化：AdamW + 余弦退火 + 早停（可开 AMP）；种子由 `analysis/lib/rng.py` 统一设置。
- 产出：`artifacts/weights/<run_id>.pt` + 同名 `.json`（记录 best val acc、数据 hash、配置等），
  日志写 `train/logs/<run_id>.jsonl`（C3 指定路径）。
- `mcd` 不训练：复用同 seed 的 `msp` 权重，只写指针 sidecar（docs\\00 §8.2：mcd 训练 0 次）。

CLI
---
    python -m train.finetune --config configs/train_<method>.yaml --seed 0
退出码：0 成功；2 输入/校验失败；3 训练失败；4 配置非法。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from analysis.lib.config import code_commit, config_hash, make_run_id, project_path, utc_now
from analysis.lib.rng import seed_everything
from analysis.lib.runlog import RunLogger

ALLOWED_KEYS = {
    "data_root", "artifacts_root", "out_dir", "method", "backbone", "pretrained", "image_size",
    "epochs", "batch_size", "lr", "weight_decay", "optimizer", "scheduler",
    "early_stop_patience", "amp", "num_workers", "label_smoothing", "members",
    "member_seed_offsets", "mcd_samples", "weights_from", "export",
    "splits_csv", "raw_root", "limit_train", "limit_val",
    "log_dir",
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TrainInputError(RuntimeError):
    pass


def _load_cfg(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TrainInputError(f"配置必须是映射：{path}")
    unknown = set(raw) - ALLOWED_KEYS
    if unknown:
        raise TrainInputError(f"配置含未知键：{sorted(unknown)}")
    cfg = dict(raw)
    cfg.setdefault("method", "msp")
    cfg.setdefault("backbone", "efficientnet_b0")
    cfg.setdefault("pretrained", True)
    cfg.setdefault("image_size", 224)
    cfg.setdefault("epochs", 15)
    cfg.setdefault("batch_size", 32)
    cfg.setdefault("lr", 3e-4)
    cfg.setdefault("weight_decay", 1e-4)
    cfg.setdefault("early_stop_patience", 3)
    cfg.setdefault("amp", True)
    cfg.setdefault("num_workers", 2)
    cfg.setdefault("label_smoothing", 0.0)
    cfg.setdefault("members", 3 if cfg["method"] == "ens" else 1)
    cfg.setdefault("member_seed_offsets", list(range(cfg["members"])))
    cfg.setdefault("mcd_samples", 10)
    if cfg["method"] not in ("msp", "mcd", "ens"):
        raise TrainInputError(f"method 非法：{cfg['method']}")
    return cfg


def _read_rows(splits_csv: Path, raw_root: Path, splits: tuple[str, ...]) -> list[dict]:
    if not splits_csv.exists():
        raise TrainInputError(f"samples.csv 不存在：{splits_csv}（先跑 M01 data.prepare）")
    rows = []
    with open(splits_csv, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split_name"] in splits:
                path = raw_root / r["rel_path"]
                if not path.is_file():
                    raise TrainInputError(f"图像不存在：{path}")
                rows.append({"path": path, "label": int(r["class_id"]), "split": r["split_name"]})
    if not rows:
        raise TrainInputError(f"samples.csv 中没有 {splits} 的样本")
    return rows


def limit_rows_stratified(rows: list[dict], limit: int | None, *, seed: int = 0,
                          label: str = "") -> list[dict]:
    """按类别**分层**截断到 `limit` 条（而不是取前 N 条）。

    为什么必须分层（2026-10-04 实测缺陷）
    ------------------------------------
    `data/splits/samples.csv` 是**按类别分块排序**的：`src_train` 的前 64 行
    **全部是 cardboard**。早期 `--limit-train 64` 直接取前缀，于是：
      - 训练集退化成单类 → 模型学到"恒输出 cardboard"；
      - `--limit-val 32` 同样只含 cardboard → `val_acc = 0.969` 是**单类验证集的假象**；
      - 该权重导出的 `.npz` 在 src_test 上 accuracy ≈ 0.145（6 类随机基线 0.167），
        **比随机还差**，而单看 val_acc 完全看不出问题。
    这个坑会反复踩（每次本机冒烟都会中招），所以在数据读取层根治。

    做法：按 `label` 分组，组内用固定 `seed` 打乱后轮流取，直到凑满 `limit`。
    保证：(1) 类别均衡（各类数量差 ≤ 1）；(2) 同一 seed 可复现；(3) 层内顺序随机。
    """
    if limit is None or limit <= 0 or limit >= len(rows):
        return rows
    import random

    buckets: dict[int, list[dict]] = {}
    for r in rows:
        buckets.setdefault(int(r["label"]), []).append(r)
    rng = random.Random(seed + abs(hash(label)) % 10_000)
    labels = sorted(buckets)
    for k in labels:
        rng.shuffle(buckets[k])
    out: list[dict] = []
    idx = {k: 0 for k in labels}
    # 轮转取，直到凑满 limit 或全部取尽
    while len(out) < limit:
        progressed = False
        for k in labels:
            if len(out) >= limit:
                break
            i = idx[k]
            if i < len(buckets[k]):
                out.append(buckets[k][i])
                idx[k] = i + 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(out)
    return out


def limit_row_class_counts(rows: list[dict]) -> dict[int, int]:
    """返回 {label: count}，供日志打印（便于一眼看出是否退化成单类）。"""
    out: dict[int, int] = {}
    for r in rows:
        out[int(r["label"])] = out.get(int(r["label"]), 0) + 1
    return out


class _WoodDataset:
    def __init__(self, rows, image_size: int, train: bool):
        from torchvision import transforms

        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        row = self.rows[index]
        with Image.open(row["path"]) as im:
            img = im.convert("RGB")
        return self.tf(img), row["label"], index


def _build_model(cfg: dict):
    from torchvision import models
    if cfg["backbone"] != "efficientnet_b0":
        raise TrainInputError(f"本期仅支持 efficientnet_b0，配置为 {cfg['backbone']}")
    weights = None
    if cfg["pretrained"]:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = __import__("torch").nn.Linear(in_features, 6)
    return model


def _find_msp_weights(weights_dir: Path, seed: int) -> Path | None:
    for side in sorted(weights_dir.glob("*.json")):
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("method") == "msp" and int(meta.get("seed", -1)) == seed:
            w = Path(meta.get("weights_path", ""))
            if w.is_file():
                return w
    return None


def train_one(cfg: dict, seed: int, splits_csv: Path, raw_root: Path,
              weights_dir: Path, limit_train: int | None = None,
              limit_val: int | None = None) -> int:
    import torch
    from torch.utils.data import DataLoader

    if cfg["method"] == "mcd":
        msp = _find_msp_weights(weights_dir, seed)
        if msp is None:
            print(f"ERROR: mcd 复用 msp 权重，但未找到 method=msp seed={seed} 的权重；"
                  f"请先训练 configs/train_msp.yaml", file=sys.stderr)
            return 2
        run_id = make_run_id(config_hash(cfg), seed)
        side = weights_dir / f"{run_id}.json"
        side.write_text(json.dumps({
            "schema_version": "1.0.0", "run_id": run_id, "method": "mcd", "seed": seed,
            "weights_path": str(msp), "reuse_of": msp.stem, "note": "mcd 复用 msp 权重；推理期开 dropout",
            "created_at": utc_now(), "code_commit": code_commit(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"mcd 复用 msp 权重：{msp} → {side}")
        return 0

    seed_everything(seed)
    torch.manual_seed(seed)

    train_rows = _read_rows(splits_csv, raw_root, ("src_train",))
    val_rows = _read_rows(splits_csv, raw_root, ("src_val",))
    # 分层截断：直接取前缀会把训练集砍成单类（见 limit_rows_stratified 的说明）
    train_rows = limit_rows_stratified(train_rows, limit_train, seed=seed, label="train")
    val_rows = limit_rows_stratified(val_rows, limit_val, seed=seed, label="val")

    run_id = make_run_id(config_hash(cfg), seed)
    logger = RunLogger(run_id, run_id=run_id, config_hash=config_hash(cfg),
                       log_dir=str(cfg.get("log_dir", "train/logs")))
    train_cls = limit_row_class_counts(train_rows)
    val_cls = limit_row_class_counts(val_rows)
    logger.log("stage_start", stage="finetune", method=cfg["method"], seed=seed,
               n_train=len(train_rows), n_val=len(val_rows), backbone=cfg["backbone"])
    # 把类别分布写进日志：单类退化一眼可见（曾因只看 n_train 而漏掉）
    logger.log("data_loaded", n_train=len(train_rows), n_val=len(val_rows),
               train_classes=len(train_cls), val_classes=len(val_cls),
               train_class_counts={str(k): v for k, v in sorted(train_cls.items())},
               val_class_counts={str(k): v for k, v in sorted(val_cls.items())},
               limit_train=limit_train, limit_val=limit_val,
               stratified=bool(limit_train or limit_val))
    if len(train_cls) < 2 or len(val_cls) < 2:
        print(f"[WARN] 训练/验证集只含 {len(train_cls)}/{len(val_cls)} 个类别——"
              f"指标不可解释（val_acc 会是单类假象）。检查 --limit-train/--limit-val 是否过大。",
              file=sys.stderr)

    train_ds = _WoodDataset(train_rows, cfg["image_size"], train=True)
    val_ds = _WoodDataset(val_rows, cfg["image_size"], train=False)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          num_workers=int(cfg["num_workers"]), drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=int(cfg["num_workers"]))

    try:
        model = _build_model(cfg)
    except Exception as exc:                                    # noqa: BLE001
        logger.log("stage_failed", level="error", msg=f"{type(exc).__name__}: {exc}")
        logger.close()
        print(f"ERROR: 构建模型失败：{exc}", file=sys.stderr)
        return 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                                  weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["epochs"]))
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=float(cfg["label_smoothing"]))
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_acc, best_state, best_epoch, bad = -1.0, None, -1, 0
    epochs_run = 0
    for epoch in range(1, int(cfg["epochs"]) + 1):
        epochs_run = epoch
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y, _ in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item()) * y.numel()
            correct += int((out.argmax(1) == y).sum().item())
            total += int(y.numel())
        scheduler.step()
        train_acc = correct / max(total, 1)

        model.eval()
        v_total, v_correct = 0, 0
        with torch.no_grad():
            for x, y, _ in val_dl:
                x, y = x.to(device), y.to(device)
                out = model(x)
                v_correct += int((out.argmax(1) == y).sum().item())
                v_total += int(y.numel())
        val_acc = v_correct / max(v_total, 1)
        logger.log("epoch_end", epoch=epoch, train_loss=loss_sum / max(total, 1),
                   train_acc=train_acc, val_acc=val_acc, lr=optimizer.param_groups[0]["lr"])
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg["early_stop_patience"]):
                logger.log("early_stop", epoch=epoch, best_epoch=best_epoch, best_val_acc=best_acc)
                break

    weights_dir.mkdir(parents=True, exist_ok=True)
    wpath = weights_dir / f"{run_id}.pt"
    torch.save({"model_state": best_state, "config_hash": config_hash(cfg), "seed": seed,
                "epoch": best_epoch, "method": cfg["method"], "backbone": cfg["backbone"]},
               wpath)
    side = {
        "schema_version": "1.0.0", "run_id": run_id, "method": cfg["method"], "seed": seed,
        "backbone": cfg["backbone"], "image_size": cfg["image_size"],
        "weights_path": str(wpath), "best_val_acc": best_acc, "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "splits_csv": str(splits_csv), "splits_csv_sha256": hashlib.sha256(splits_csv.read_bytes()).hexdigest(),
        "n_train": len(train_rows), "n_val": len(val_rows),
        "config_hash": config_hash(cfg), "created_at": utc_now(), "code_commit": code_commit(),
    }
    (weights_dir / f"{run_id}.json").write_text(json.dumps(side, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    logger.log("artifact_written", path=str(wpath), best_val_acc=best_acc)
    logger.log("stage_end", stage="finetune")
    logger.close()
    print(f"训练完成：{wpath}（best val acc={best_acc:.4f} @ epoch {best_epoch}）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M03 EfficientNet-B0 微调（契约 C3）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/weights")
    ap.add_argument("--splits-csv", default="data/splits/samples.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="本机 CPU 冒烟：1 epoch / batch 4 / 64px / 小样本")
    args = ap.parse_args(argv)

    try:
        cfg = _load_cfg(Path(args.config))
    except Exception as exc:                                    # noqa: BLE001
        print(f"CONFIG ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    if args.smoke:
        cfg.update({"epochs": 1, "batch_size": 4, "image_size": 64, "pretrained": False,
                    "amp": False, "num_workers": 0})
    splits_csv = project_path(args.splits_csv)
    raw_root = project_path(args.raw_root)
    try:
        return train_one(cfg, args.seed, splits_csv, raw_root, project_path(args.out),
                         limit_train=args.limit_train, limit_val=args.limit_val)
    except TrainInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:                                    # noqa: BLE001
        print(f"TRAIN ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
