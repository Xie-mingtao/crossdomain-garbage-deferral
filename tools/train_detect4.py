"""tools.train_detect4 - TACO 四分类多目标检测训练 (fasterrcnn_mobilenet_v3_large_320_fpn)。

设计要点 (详见 docs/33_多目标检测与TACO.md)
-------------------------------------------
- 模型: torchvision fasterrcnn_mobilenet_v3_large_320_fpn(weights=COCO_V1), 输入短边 320
  (长边上限 max_size=640, 由模型自带 GeneralizedRCNNTransform 完成, 框回归到原图像素坐标);
  box_predictor 换成 FastRCNNPredictor(in_features, 5), classes = background + 四大类。
- 数据: TACO annotations.json -> 逐框映射到 4 大类 (优先 gbt.taxonomy, 回退内嵌表);
  unknown (Unlabeled litter / Other plastic) 默认归 residual (--unknown-policy);
  无映射框的图片整体丢弃; 按图 80/20 划分 (seed 0), 写入 T13。
- 优化: 默认 SGD(momentum 0.9, lr 0.005, weight_decay 5e-4) + cosine 退火 + AMP(CUDA);
  --optimizer adamw 用 lr 1e-4 (docs/33 §5 给出二者取舍)。默认 15 epoch, early-stop patience 5
  (监控 val mAP@0.5, 与 app 无关, 只用于选权重)。
- 产物: artifacts/clf4/models/detect4_taco.pt = {state_dict, meta}; meta 契约见 checkpoint_meta()。
  每轮打印 train loss 分解与 val mAP@0.5; --report 时另写 T14 表与 F9 PR 图。

公共核心 (映射/数据集/模型/IoU/AP) 在 tools/eval_detect4.py, 本模块单向导入以避免循环导入。

CPU 冒烟: python -m tools.train_detect4 --smoke --device cpu
(冒烟自动 1 epoch / limit 12 / batch 2 / 关报告, 产物带 _smoke 后缀, 不覆盖正式产物)
退出码: 0 成功; 2 输入/配置非法; 1 未预期异常。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# 允许从任意 cwd 以 -m 方式调用 (pythonpath 兜底, 不改动第三方包搜索顺序)
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.eval_detect4 import (  # noqa: E402 - 需先补 sys.path
    CLASSES,
    DEFAULT_ANN,
    DEFAULT_CKPT,
    DEFAULT_FIGURE,
    DEFAULT_OBJECTS_CSV,
    DEFAULT_OUT_DIR,
    DEFAULT_RAW,
    DEFAULT_SCORE_THRESH,
    DEFAULT_SPLIT,
    DEFAULT_TABLE,
    IMAGE_SIZE,
    MODEL_NAME,
    NUM_CLASSES,
    Det4Error,
    TacoDetectionDataset,
    build_model,
    build_records,
    code_commit,
    collate_detections,
    evaluate_detections,
    filter_existing,
    group_images,
    limit_items,
    load_annotations,
    load_objects_csv,
    make_split,
    plot_pr_curves,
    print_report,
    resolve_mapping,
    run_inference,
    save_checkpoint,
    subset,
    write_map_table,
    write_split_csv,
)

SMOKE_SUFFIX = "_smoke"
SMOKE_LIMIT = 12
SMOKE_BATCH = 2
SMOKE_EPOCHS = 1
DEFAULT_EPOCHS = 15
DEFAULT_BATCH = 4
DEFAULT_LR_SGD = 0.005
DEFAULT_LR_ADAMW = 1e-4
DEFAULT_MOMENTUM = 0.9
DEFAULT_WEIGHT_DECAY = 5e-4
DEFAULT_PATIENCE = 5
DEFAULT_VAL_FRAC = 0.2
DEFAULT_SEED = 0


class Train4Error(Det4Error):
    """训练输入/配置非法 (CLI 退出码 2)。"""


class _NoScaler:
    """CPU / 关闭 AMP 时的空 GradScaler, 保持训练循环单一分支。"""

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer) -> None:
        return None

    def step(self, optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        return None


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


@contextlib.contextmanager
def amp_context(device: str, enabled: bool):
    """AMP 只在 CUDA + 未显式关闭时启用 (CPU 上 fp16 autocast 无收益且易出 NaN)。"""
    use = bool(enabled) and str(device).startswith("cuda")
    if use:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            yield True
    else:
        yield False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m tools.train_detect4",
        description="TACO 四大类多目标检测训练 (fasterrcnn_mobilenet_v3_large_320_fpn, 5 类输出)。")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda|cuda:0")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="显存 8GB 建议 4-8")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=0, help="只用前 N 张图 (0=全部, 冒烟用)")
    parser.add_argument("--smoke", action="store_true",
                        help="CPU 冒烟: 强制 1 epoch / limit 12 / batch 2 / 关报告, 产物加 _smoke 后缀")
    parser.add_argument("--out", default=None, help=f"checkpoint 路径 (默认 {DEFAULT_CKPT})")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="产物根目录")
    parser.add_argument("--raw", default=DEFAULT_RAW, help="TACO 图片根目录")
    parser.add_argument("--ann", default=DEFAULT_ANN, help="TACO annotations.json")
    parser.add_argument("--objects-csv", default=DEFAULT_OBJECTS_CSV,
                        help="可选逐框粗类覆盖表 (data-eng 的 taco_objects.csv)")
    parser.add_argument("--split-csv", default=None, help=f"T13 输出路径 (默认 {DEFAULT_SPLIT})")
    parser.add_argument("--table", default=None, help=f"T14 输出路径 (默认 {DEFAULT_TABLE})")
    parser.add_argument("--figure", default=None, help=f"F9 输出路径 (默认 {DEFAULT_FIGURE})")
    parser.add_argument("--log-json", default=None, help="逐 epoch 指标 JSON (默认随 out-dir)")
    parser.add_argument("--unknown-policy", default="residual", choices=("residual", "drop"),
                        help="TACO unknown 类 (Unlabeled litter / Other plastic) 的处置")
    parser.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    parser.add_argument("--optimizer", default="sgd", choices=("sgd", "adamw"))
    parser.add_argument("--lr", type=float, default=None, help="默认 sgd=0.005, adamw=1e-4")
    parser.add_argument("--momentum", type=float, default=DEFAULT_MOMENTUM)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="early-stop 轮数, 0=关闭")
    parser.add_argument("--weights", default="coco", help="coco|none (none 用于离线/单测)")
    parser.add_argument("--min-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--max-size", type=int, default=640)
    parser.add_argument("--score-thresh", type=float, default=DEFAULT_SCORE_THRESH)
    parser.add_argument("--iou", type=float, default=0.5, help="mAP 的 IoU 阈值 (报告用 0.5)")
    parser.add_argument("--eval-batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU 线程数 (0=不设置)")
    parser.add_argument("--clip-grad", type=float, default=0.0, help=">0 时按此范数裁剪梯度")
    parser.add_argument("--no-amp", action="store_true", help="关闭 AMP")
    parser.add_argument("--no-hflip", action="store_true", help="关闭训练期水平翻转增强")
    parser.add_argument("--print-freq", type=int, default=0, help=">0 时每 N 个 batch 打印一次")
    parser.add_argument("--report", dest="report", action="store_true", default=None,
                        help="训练结束后写 T14 表与 F9 图")
    parser.add_argument("--no-report", dest="report", action="store_false",
                        help="不写 T14/F9 (冒烟默认)")
    return parser.parse_args(argv)


def apply_smoke_defaults(args: argparse.Namespace) -> None:
    args.epochs = SMOKE_EPOCHS
    args.limit = SMOKE_LIMIT if not args.limit else min(int(args.limit), SMOKE_LIMIT)
    args.batch = SMOKE_BATCH
    args.workers = 0
    args.report = False if args.report is None else args.report
    if args.lr is None:
        args.lr = DEFAULT_LR_ADAMW if args.optimizer == "adamw" else DEFAULT_LR_SGD


def resolve_artifact_paths(args: argparse.Namespace) -> dict[str, Path]:
    suffix = SMOKE_SUFFIX if args.smoke else ""
    out_dir = Path(args.out_dir)
    ckpt = Path(args.out) if args.out else (
        Path(DEFAULT_CKPT) if not suffix else out_dir / "models" / f"detect4_taco{suffix}.pt")
    return {
        "ckpt": ckpt,
        "split": Path(args.split_csv) if args.split_csv else out_dir / "tables" / f"T13_detect4_split{suffix}.csv",
        "table": Path(args.table) if args.table else out_dir / "tables" / f"T14_detect4_map{suffix}.csv",
        "figure": Path(args.figure) if args.figure else out_dir / "figures" / f"F9_detect4_pr{suffix}.png",
        "log": Path(args.log_json) if args.log_json else out_dir / "runs" / f"detect4_taco{suffix}" / "metrics.json",
    }


def checkpoint_meta(map50: float, epochs: int) -> dict:
    """app/detect4.py 依赖的 meta 契约 (字段与类型固定)。"""
    return {
        "classes": list(CLASSES),
        "image_size": int(IMAGE_SIZE),
        "model": MODEL_NAME,
        "map50": float(map50) if math.isfinite(float(map50)) else 0.0,
        "epochs": int(epochs),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_commit": code_commit(_REPO_ROOT),
    }


def build_optimizer(model, args: argparse.Namespace):
    params = [p for p in model.parameters() if p.requires_grad]
    lr = args.lr if args.lr is not None else (
        DEFAULT_LR_ADAMW if args.optimizer == "adamw" else DEFAULT_LR_SGD)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(args.weight_decay))
    else:
        optimizer = torch.optim.SGD(params, lr=float(lr), momentum=float(args.momentum),
                                    weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    return optimizer, scheduler, float(lr)


def train_one_epoch(model, loader, optimizer, scaler, device: str, args: argparse.Namespace,
                    epoch: int, use_amp: bool) -> tuple[dict, int]:
    """一轮训练; 返回 (平均 loss 分解, 实际 step 数)。非有限 loss 的 batch 跳过。"""
    model.train()
    totals: dict[str, float] = {}
    steps = 0
    skipped = 0
    for index, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{key: (value.to(device) if torch.is_tensor(value) else value)
                    for key, value in target.items()} for target in targets]
        with amp_context(device, use_amp):
            loss_dict = model(images, targets)
            loss = sum(value for value in loss_dict.values())
        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.clip_grad and args.clip_grad > 0:
            if use_amp and device.startswith("cuda"):
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(args.clip_grad))
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        for key, value in loss_dict.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().float().cpu())
        if args.print_freq and args.print_freq > 0 and (index + 1) % args.print_freq == 0:
            print(f"  [epoch {epoch}] batch {index + 1}/{len(loader)} "
                  f"loss={float(loss.detach().float().cpu()):.4f}", flush=True)
    if skipped:
        print(f"  [warn] epoch {epoch}: {skipped} 个 batch 出现非有限 loss, 已跳过", flush=True)
    mean = {key: value / max(1, steps) for key, value in totals.items()}
    mean["total"] = float(sum(mean.values()))
    return mean, steps


def validate(model, items: list[dict], args: argparse.Namespace, device: str) -> dict:
    dataset = TacoDetectionDataset(items, raw_root=args.raw, hflip=False, seed=args.seed)
    predictions, ground_truths = run_inference(model, dataset, device=device,
                                              batch_size=args.eval_batch,
                                              score_thresh=args.score_thresh)
    return evaluate_detections(predictions, ground_truths, num_classes=NUM_CLASSES,
                               iou_threshold=args.iou)


def class_counts(items: list[dict]) -> dict[str, int]:
    counts = {name: 0 for name in CLASSES[1:]}
    for item in items:
        for name, value in item.get("class_counts", {}).items():
            counts[name] = counts.get(name, 0) + int(value)
    return counts


def main(argv: list[str] | None = None) -> int:
    started = time.time()
    args = parse_args(argv)
    try:
        if args.smoke:
            apply_smoke_defaults(args)
        if args.report is None:
            args.report = not args.smoke
        if args.epochs <= 0:
            raise Train4Error(f"--epochs 必须为正, 当前 {args.epochs}")
        if args.batch <= 0:
            raise Train4Error(f"--batch 必须为正, 当前 {args.batch}")
        if not (0.0 < args.val_frac < 1.0):
            raise Train4Error(f"--val-frac 必须在 (0,1), 当前 {args.val_frac}")
        if args.threads and args.threads > 0:
            torch.set_num_threads(int(args.threads))
        device = resolve_device(args.device)
        paths = resolve_artifact_paths(args)
        set_seed(args.seed)

        ann = load_annotations(args.ann)
        mapping, mapping_source = resolve_mapping(args.unknown_policy)
        override = load_objects_csv(args.objects_csv)
        records, rec_stats = build_records(ann, mapping, override)
        items = group_images(records)
        items, missing = filter_existing(items, args.raw)
        items = limit_items(items, args.limit)
        if not items:
            raise Train4Error(f"没有可用图片 (raw={args.raw}, ann={args.ann})")
        split = make_split([it["image_id"] for it in items], args.val_frac, args.seed)
        train_items = subset(items, split["train"])
        val_items = subset(items, split["val"])
        if not train_items:
            raise Train4Error("训练划分为空 (limit 太小?)")
        split_path = write_split_csv(paths["split"], items, split)

        print(f"TACO det4: device={device} optimizer={args.optimizer} epochs={args.epochs} "
              f"batch={args.batch} limit={args.limit or 'all'} amp={not args.no_amp and device.startswith('cuda')}")
        print(f"mapping_source={mapping_source} unknown_policy={args.unknown_policy} "
              f"objects_csv={args.objects_csv if override else 'none'}")
        print(f"boxes: ann={rec_stats['n_annotations']} kept={rec_stats['n_records']} "
              f"dropped={rec_stats['n_dropped']} {rec_stats['dropped_by_cat'] if rec_stats['n_dropped'] else ''}")
        print(f"images: total={len(items)} train={len(train_items)} val={len(val_items)} "
              f"missing_on_disk={len(missing)}")
        print(f"train box counts {class_counts(train_items)}; val box counts {class_counts(val_items)}")
        print(f"split -> {split_path}")

        train_dataset = TacoDetectionDataset(train_items, raw_root=args.raw,
                                            hflip=not args.no_hflip, seed=args.seed)
        train_loader = DataLoader(train_dataset, batch_size=int(args.batch), shuffle=True,
                                  num_workers=int(args.workers), collate_fn=collate_detections,
                                  drop_last=False)
        model = build_model(num_classes=NUM_CLASSES, weights=args.weights,
                            min_size=args.min_size, max_size=args.max_size)
        model.to(device)
        optimizer, scheduler, lr = build_optimizer(model, args)
        use_amp = (not args.no_amp) and device.startswith("cuda")
        scaler = _NoScaler() if not use_amp else torch.amp.GradScaler("cuda", enabled=True)
        print(f"model={MODEL_NAME} lr={lr:g} momentum={args.momentum:g} wd={args.weight_decay:g} "
              f"amp={use_amp} clip_grad={args.clip_grad:g}")

        history: list[dict] = []
        best_map = float("-inf")
        best_epoch = 0
        best_state: dict | None = None
        best_report: dict | None = None
        bad_epochs = 0
        epochs_run = 0
        for epoch in range(1, int(args.epochs) + 1):
            t0 = time.time()
            losses, steps = train_one_epoch(model, train_loader, optimizer, scaler, device,
                                            args, epoch, use_amp)
            report = validate(model, val_items, args, device) if val_items else None
            map50 = float(report["map50"]) if report else float("nan")
            scheduler.step()
            epochs_run = epoch
            elapsed = time.time() - t0
            loss_txt = " ".join(f"{key}={value:.4f}" for key, value in sorted(losses.items()))
            print(f"[epoch {epoch}/{args.epochs}] {loss_txt} val_mAP@0.5={map50:.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.6g} steps={steps} {elapsed:.1f}s", flush=True)
            if report:
                per_class = " ".join(f"{row['class']}={row['ap50']:.3f}" for row in report["classes"])
                print(f"  val per-class AP@0.5: {per_class}", flush=True)
            history.append({
                "epoch": epoch,
                "train_loss": float(losses.get("total", 0.0)),
                "losses": {key: float(value) for key, value in losses.items()},
                "val_map50": map50,
                "val_per_class_ap50": ({row["class"]: float(row["ap50"]) for row in report["classes"]}
                                       if report else {}),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "steps": int(steps),
                "seconds": round(elapsed, 2),
            })
            if math.isfinite(map50) and map50 > best_map + 1e-9:
                best_map = map50
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_report = report
                bad_epochs = 0
                save_checkpoint(paths["ckpt"], best_state, checkpoint_meta(best_map, epoch))
            else:
                bad_epochs += 1
            if paths["log"]:
                _write_json(paths["log"], {
                    "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
                    "mapping_source": mapping_source,
                    "n_train": len(train_items), "n_val": len(val_items),
                    "train_class_counts": class_counts(train_items),
                    "val_class_counts": class_counts(val_items),
                    "history": history,
                })
            if args.patience and args.patience > 0 and bad_epochs >= int(args.patience):
                print(f"[early-stop] 连续 {bad_epochs} 轮 val mAP 无提升, 停在第 {epoch} 轮 (best={best_map:.4f})")
                break

        if best_state is None:  # 例如 val 为空: 至少落一个能用的 checkpoint
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_map = float("nan")
            best_epoch = epochs_run
        else:
            model.load_state_dict(best_state)
        ckpt_path = save_checkpoint(paths["ckpt"], best_state, checkpoint_meta(best_map, best_epoch))

        if val_items and args.report:
            final = validate(model, val_items, args, device)
            best_report = final
            write_map_table(paths["table"], final)
            plot_pr_curves(paths["figure"], final)
            print_report(final, split_name="val")
            print(f"table -> {paths['table']}")
            print(f"figure -> {paths['figure']}")
        print(f"best_epoch={best_epoch} best_val_mAP@0.5={best_map:.4f} epochs_run={epochs_run} "
              f"total_time={time.time() - started:.1f}s")
        print(f"checkpoint -> {ckpt_path}")
        print(f"checkpoint meta: {json.dumps(checkpoint_meta(best_map, best_epoch), ensure_ascii=False)}")
        return 0
    except (Train4Error, Det4Error) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI 兜底
        import traceback
        traceback.print_exc()
        print(f"[error] 未预期异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
