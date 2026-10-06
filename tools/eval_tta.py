"""tools/eval_tta - 多视图推理（TTA）与「新照片」域评测。

为什么需要它
------------
库内 test（garbage12/household30 同分布）上的 0.98 不能回答用户真正的问题：
**随手拍的新照片准不准**。本工具在 ``samples4v3.csv`` 定义的任意
``(dataset, split)`` 上评测，并可对比不同推理视图，用于：

1. 以**实测**判定 TTA 是否值得进服务（只认数字，不认直觉）；
2. 给出「新照片」域（household30:test / trashbox:test / realwaste:test / taco:test）
   的可用准确率，而不是只报库内数字；
3. 为论文提供"跨域/新照片"一列证据（T30）。

视图口径
--------
- ``none``   ：与训练 eval / 服务端**逐字一致**（短边 resize 至 int(S*1.14) -> 中心裁剪）。
- ``hflip``  ：在上面的基础上水平镜像。
- ``whole``  ：整图直接缩放到 SxS（不做中心裁剪）。对"主体不在画面中央"的手机照更稳。
多视图时对 **logits 求均值**（再 softmax），这是标准 TTA 口径。

用法
----
    python -m tools.eval_tta --run artifacts/clf4r/runs/gcnet_eb3-s0v3 \
        --domain household30:test --domain trashbox:test \
        --views none,hflip --device cuda

输出
----
- artifacts/clf4r/tables/T30_tta_domains.csv（逐 (域, 视图组合) 一行）
- artifacts/clf4r/tables/T30_tta_domains.json

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from clf4.data import IMAGENET_MEAN, IMAGENET_STD, DEFAULT_IMAGE_SIZE, load_samples
from clf4.mapping import CATEGORY_KEYS
from clf4.models import build_model
from clf4.train import resolve_device

DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_TABLES = "artifacts/clf4r/tables"
VIEWS = ("none", "hflip", "whole")


class EvalError(RuntimeError):
    """输入缺失或非法。"""


def _resize_shorter(img, size: int):
    """与 torchvision ``Resize(int)``（PIL 路径）逐字一致：**必须显式给 BILINEAR**。

    坑：``PIL.Image.resize`` 的默认重采样是 BICUBIC，不是 BILINEAR。漏掉这个参数会让
    输入分布与训练评测不一致（实测最大像素差 43/255），新照片数字全部作废。
    """
    from PIL import Image

    w, h = img.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_h, new_w = size, int(size * w / h)
    return img.resize((new_w, new_h), Image.BILINEAR)


def view_tensor(img, size: int, view: str) -> np.ndarray:
    """按视图口径把一个 PIL 图变成 (3,S,S) float32；与训练 eval 逐步一致。"""
    from PIL import Image

    if view == "whole":
        v = img.resize((size, size), Image.BILINEAR)
    else:
        v = _resize_shorter(img, int(size * 1.14))
        w, h = v.size
        left = int(round((w - size) / 2.0))
        top = int(round((h - size) / 2.0))
        v = v.crop((left, top, left + size, top + size))
        if view == "hflip":
            v = v.transpose(Image.FLIP_LEFT_RIGHT)
    arr = np.asarray(v, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(
        IMAGENET_STD, dtype=np.float32)
    return np.transpose(arr, (2, 0, 1))


def select_domain(rows, dataset: str, split: str, path_substr: str | None = None) -> list:
    out = [r for r in rows
           if r.get("dataset") == dataset and r.get("split") == split
           and (path_substr is None or path_substr in r["rel_path"])]
    if not out:
        raise EvalError(f"域 {dataset}:{split}"
                        + (f"（路径含 {path_substr!r}）" if path_substr else "") + " 无样本")
    return out


def confmat(labels, preds, n_classes: int = 4) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm


def metrics(cm: np.ndarray) -> dict:
    """acc / macro-F1（缺失类计 0，与 T8 同口径）/ 逐类 recall。"""
    n = int(cm.sum())
    acc = float(np.trace(cm) / n) if n else float("nan")
    f1s, recall = [], []
    for c in range(cm.shape[0]):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recall.append(rec)
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return {"acc": acc, "macro_f1": float(np.mean(f1s)),
            "recall": [round(float(x), 6) for x in recall],
            "support": [int(cm[c, :].sum()) for c in range(cm.shape[0])]}


def evaluate_torch(run_dir: Path, model_name: str, rows: list, raw_root: Path,
                   size: int, views: tuple, device: str, batch: int, workers: int) -> tuple:
    """逐 batch 多视图前向，logits 求均值。返回 (logits, labels)。"""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class ViewsDS(Dataset):
        def __init__(self, rows_):
            self.rows = list(rows_)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            from PIL import Image
            r = self.rows[i]
            img = Image.open(raw_root / r["rel_path"]).convert("RGB")
            stack = np.stack([view_tensor(img, size, v) for v in views])
            return torch.from_numpy(stack), int(r["category_id"])

    ckpt = run_dir / "best.pt"
    if not ckpt.is_file():
        raise EvalError(f"权重不存在：{ckpt}")
    model = build_model(model_name, n_classes=4, pretrained=False)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    dev = resolve_device(device)
    model.to(dev).eval()

    loader = DataLoader(ViewsDS(rows), batch_size=batch, shuffle=False,
                        num_workers=workers)
    logits_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev)
            acc_logits = None
            for vi in range(x.shape[1]):
                out = model(x[:, vi]).float()
                acc_logits = out if acc_logits is None else acc_logits + out
            logits_all.append((acc_logits / float(x.shape[1])).cpu().numpy())
            labels_all.append(y.numpy())
    return np.concatenate(logits_all), np.concatenate(labels_all)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TTA / 新照片域评测（四分类）")
    ap.add_argument("--run", default="", help="clf4 run 目录（含 best.pt）")
    ap.add_argument("--model", default="gcnet_eb3", help="模型名（须与 run 一致）")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=".", help="rel_path 的前缀根（samples 里已含 data4/raw/...）")
    ap.add_argument("--domain", action="append", default=[],
                    help="dataset:split，可重复；默认 household30:test/trashbox:test/"
                         "realwaste:test/taco:test/garbage12:test")
    ap.add_argument("--path-substr", default=None, help="只评 rel_path 含该子串的样本")
    ap.add_argument("--views", default="none,hflip",
                    help="逗号分隔：none,hflip,whole")
    ap.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader 进程数；沙箱/Windows 下 0 最稳")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="每域最多评多少张（0=全部）")
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--tag", default="T30", help="输出编号前缀")
    ap.add_argument("--save-logits", action="store_true",
                    help="把每域 logits/labels 存成 npz（便于事后做先验校正等离线分析）")
    ap.add_argument("--out-dir", default="", help="npz 输出目录（默认 artifacts/clf4r/logits）")
    return ap


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    bad = [v for v in views if v not in VIEWS]
    if bad:
        print(f"ERROR: 未知视图 {bad}（可选 {VIEWS}）", file=sys.stderr)
        return 2
    if not views:
        print("ERROR: --views 为空", file=sys.stderr)
        return 2

    try:
        rows = load_samples(args.samples)
        domains = args.domain or ["household30:test", "trashbox:test",
                                  "realwaste:test", "taco:test", "garbage12:test"]
        specs = []
        for d in domains:
            if ":" not in d:
                raise EvalError(f"域格式应为 dataset:split，收到 {d!r}")
            ds, sp = d.split(":", 1)
            sub = select_domain(rows, ds, sp, args.path_substr)
            if args.limit:
                sub = sub[: args.limit]
            specs.append((ds, sp, sub))
        raw_root = Path(args.raw)
        run_dir = Path(args.run)
        out_rows = []
        for ds, sp, sub in specs:
            labels = [int(r["category_id"]) for r in sub]
            logits, y = evaluate_torch(run_dir, args.model, sub, raw_root,
                                       args.image_size, views, args.device,
                                       args.batch, args.workers)
            preds = np.argmax(logits, axis=1)
            cm = confmat(y, preds)
            m = metrics(cm)
            rec = {
                "dataset": ds, "split": sp, "views": "+".join(views), "n": len(sub),
                "acc": round(m["acc"], 6), "macro_f1": round(m["macro_f1"], 6),
                "per_class_recall": m["recall"], "support": m["support"],
            }
            if args.save_logits:
                lg = Path(args.out_dir or "artifacts/clf4r/logits")
                lg.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    lg / f"{args.tag}_{ds}_{sp}_{'+'.join(views)}.npz",
                    logits=logits.astype(np.float32), labels=y,
                    rel_paths=np.array([r["rel_path"] for r in sub]))
            out_rows.append(rec)
            print(f"[{ds}:{sp}] views={'+'.join(views)} n={len(sub)} "
                  f"acc={m['acc']:.4f} macroF1={m['macro_f1']:.4f}")
            for i, k in enumerate(CATEGORY_KEYS):
                if rec["support"][i]:
                    print(f"    {k:<11} recall={rec['per_class_recall'][i]:.4f} "
                          f"(n={rec['support'][i]})")
    except (EvalError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    tables = Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)
    csv_path = tables / f"{args.tag}_tta_domains.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "split", "views", "n", "acc",
                                           "macro_f1", "per_class_recall", "support"])
        w.writeheader()
        for r in out_rows:
            w.writerow({**r, "per_class_recall": json.dumps(r["per_class_recall"]),
                        "support": json.dumps(r["support"])})
    json_path = tables / f"{args.tag}_tta_domains.json"
    json_path.write_text(json.dumps({"run": args.run, "views": list(views),
                                     "rows": out_rows}, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"written {csv_path.as_posix()}")
    print(f"written {json_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())