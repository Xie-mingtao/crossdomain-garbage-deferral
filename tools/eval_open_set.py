"""tools/eval_open_set - 数据集外新图的开集识别评测（多证据通道 + 决策模拟）。

回答什么问题
------------
"训练集里没有的垃圾照片，本系统到底能不能认出来？"（用户 2026-10-06 的核心诉求）

三条证据通道
------------
1. ``coarse``  ：四分类 ONNX 头（gcnet_eb3.onnx）的 softmax；
2. ``fine_map``：12 细类 ONNX 头（gcnet_eb3-fine.onnx）的概率按 GB/T 映射求和到四大类；
3. ``knn``     ：训练集全体样本的画像嵌入库 k 近邻投票（clf4.knn）。

两条融合通道
------------
- ``fuse_cf``  ：coarse 与 fine_map 的几何平均（头-头一致时置信度上升）；
- ``fuse_all`` ：三者几何平均（加入嵌入邻居证据）。

决策模拟（与 app/classify4.py 同口径）
--------------------------------------
对每条通道分别模拟：``accept``（置信度达标）/ ``defer -> 记忆命中 accept_memory``
/ ``defer -> unknown（转人工）``；统计**复核触发率、转人工率、以及系统最终给出标签的
准确率**。阈值默认读 configs/app.yaml 的 classifier4，可用 --tau-conf/--tau-entropy 覆盖。

诚实性约束（写进输出）
----------------------
- RealWaste 无"有害垃圾"类，其指标不代表有害垃圾识别能力；
- garbage12 的 test 划分从未参与训练，但与本工具的训练库同源，故默认标为"同源"，
  只有 realwaste / trashnet 才计为**域外**；
- 任何精度数字都必须与**多数类基线**、macro-F1、平衡准确率一起读，单看 accuracy 会被
  类别不均衡误导。

用法
----
    python -m tools.eval_open_set --dataset realwaste --split all --tta
    python -m tools.eval_open_set --dataset realwaste --split tgt --bank artifacts/clf4/knn/bank.npz
    python -m tools.eval_open_set --dataset trashnet --split test --limit 200

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
CATEGORY_ID = {k: i for i, k in enumerate(CATEGORY_KEYS)}


# ------------------------------------------------------------------ 预处理
def preprocess(img, image_size: int = 224) -> np.ndarray:
    """与 app.serve.preprocess_image 逐步一致：短边 -> int(S*1.14) -> 中心裁剪 -> 归一化。

    单独实现是为了让本工具不依赖 Flask 侧模块；一致性由
    tests/clf4/test_open_set.py 的逐值断言保证。
    """
    from PIL import Image
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB")
    w, h = img.size
    shorter = int(image_size * 1.14)
    if w <= h:
        new_w, new_h = shorter, int(shorter * h / w)
    else:
        new_h, new_w = shorter, int(shorter * w / h)
    img = img.resize((new_w, new_h), Image.BILINEAR)
    w, h = img.size
    left = int(round((w - image_size) / 2.0))
    top = int(round((h - image_size) / 2.0))
    img = img.crop((left, top, left + image_size, top + image_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None, ...].copy()


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=-1)


# ------------------------------------------------------------------ 指标
def confusion(y: np.ndarray, yhat: np.ndarray, n: int = 4) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y, yhat):
        if 0 <= t < n and 0 <= p < n:
            m[int(t), int(p)] += 1
    return m


def per_class_prf(m: np.ndarray) -> list[dict]:
    out = []
    for c in range(m.shape[0]):
        tp = int(m[c, c])
        fp = int(m[:, c].sum() - tp)
        fn = int(m[c, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out.append({"class_id": c, "class": CATEGORY_KEYS[c], "support": int(m[c, :].sum()),
                    "precision": prec, "recall": rec, "f1": f1})
    return out


def summarize_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    """accuracy / 平衡准确率 / macro-F1 / 各类 P-R-F1 / 混淆矩阵。"""
    y = np.asarray(y, dtype=np.int64)
    yhat = np.asarray(yhat, dtype=np.int64)
    m = confusion(y, yhat)
    prf = per_class_prf(m)
    present = [r for r in prf if r["support"] > 0]
    acc = float((y == yhat).mean()) if len(y) else 0.0
    bal = float(np.mean([r["recall"] for r in present])) if present else 0.0
    macro_f1 = float(np.mean([r["f1"] for r in prf])) if prf else 0.0
    macro_f1_present = float(np.mean([r["f1"] for r in present])) if present else 0.0
    cnt = Counter(int(x) for x in y)
    majority = max(cnt.values()) / len(y) if y.size else 0.0
    return {"n": int(len(y)), "accuracy": acc, "balanced_accuracy": bal,
            "macro_f1": macro_f1, "macro_f1_present": macro_f1_present,
            "majority_baseline": float(majority), "per_class": prf,
            "confusion": m.tolist()}


# ------------------------------------------------------------------ 行准备
def rows_realwaste(split: str = "all") -> list[dict]:
    from gbt.realwaste import RAW_ROOT, coarse4_of_realwaste
    if not RAW_ROOT.is_dir():
        raise FileNotFoundError(f"RealWaste 目录不存在：{RAW_ROOT}")
    assigned: dict[str, str] = {}
    csv_path = REPO / "data" / "splits" / "samples.csv"
    if csv_path.is_file() and split in ("tgt", "ood"):
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("dataset_tag") != "realwaste":
                    continue
                assigned[Path(r["rel_path"]).name] = r["split_name"]
    out = []
    for cls_dir in sorted(RAW_ROOT.iterdir()):
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            tag = assigned.get(p.name, "unused")
            if split == "all":
                pass
            elif split == "tgt" and tag not in ("tgt_val", "tgt_test"):
                continue
            elif split == "ood" and tag != "ood_test":
                continue
            elif split == "unused" and tag != "unused":
                continue
            elif split not in ("all", "tgt", "ood", "unused"):
                raise ValueError(f"未知 split：{split}")
            out.append({"path": str(p), "coarse": CATEGORY_ID[coarse4_of_realwaste(cls_dir.name)],
                        "orig": cls_dir.name, "assign": tag})
    return out


def rows_trashnet(split: str = "all") -> list[dict]:
    from gbt.trashnet import OUT_CSV
    if not OUT_CSV.is_file():
        raise FileNotFoundError(f"TrashNet 划分不存在：{OUT_CSV}")
    out = []
    with OUT_CSV.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if split != "all" and r["split"] != split:
                continue
            out.append({"path": str(REPO / r["path"]), "coarse": CATEGORY_ID[r["coarse4"]],
                        "orig": r["fine_code"], "assign": r["split"]})
    return out


def rows_garbage12(split: str = "test") -> list[dict]:
    from gbt.garbage12 import SAMPLES_CSV, RAW_ROOT
    if not SAMPLES_CSV.is_file():
        raise FileNotFoundError(f"samples4.csv 不存在：{SAMPLES_CSV}")
    out = []
    with SAMPLES_CSV.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if split != "all" and r["split"] != split:
                continue
            out.append({"path": str(RAW_ROOT / r["rel_path"]), "coarse": int(r["category_id"]),
                        "orig": r["fine_class"], "assign": r["split"]})
    return out


def rows_realwaste_split(split: str = "test") -> list[dict]:
    """RealWaste 9 类 70/15/15 独立划分（data4/splits/samples_realwaste_split.csv，D-21）。

    ``split=test`` 是 clf4 产品线的**诚实评测集**：内容 sha1 与训练池零重叠，
    9 类全覆盖（含厨余与其他垃圾），因此平衡准确率/宏 F1 才有意义。
    """
    p = REPO / "data4" / "splits" / "samples_realwaste_split.csv"
    if not p.is_file():
        raise FileNotFoundError(f"RealWaste 划分不存在：{p}（先跑 python -m tools.build_train_pool）")
    out = []
    with p.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if split != "all" and r["split"] != split:
                continue
            out.append({"path": str(REPO / r["rel_path"]), "coarse": CATEGORY_ID[r["coarse4"]],
                        "orig": r["orig_class"], "assign": r["split"]})
    return out


def rows_taco(split: str = "val") -> list[dict]:
    """TACO 派生 crop（真实场景垃圾照，D-21 第二批）。

    这是"任意真实照片"最接近的可用代理：图来自户外真实场景、按标注框裁成单目标，
    划分按**源图**分组，与训练池零内容重叠（构建时已校验）。
    """
    csv_path = REPO / "data4" / "splits" / "samples_taco.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"samples_taco.csv 不存在：{csv_path}")
    out = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if split != "all" and r["split"] != split:
                continue
            p = REPO / r["rel_path"]
            if not p.is_file():
                continue
            out.append({"path": str(p), "coarse": int(r["category_id"]),
                        "orig": r.get("orig_class", ""), "assign": r["split"]})
    return out


def rows_samples4v3(dataset_tag: str, split: str = "test") -> list[dict]:
    """D-24 扩样数据集的划分（household30 / trashbox），来源 data4/splits/samples4v3.csv。

    这两个数据集的 test 划分**从未进入训练池**（clf4.train 只读 train/val），
    因此是"模型没见过的真实照片"最直接的诚实评测集。
    """
    p = REPO / "data4" / "splits" / "samples4v3.csv"
    if not p.is_file():
        raise FileNotFoundError(f"samples4v3.csv 不存在：{p}（先跑 python -m tools.build_pool_v3）")
    out = []
    with p.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("dataset") != dataset_tag:
                continue
            if split != "all" and r.get("split") != split:
                continue
            fp = REPO / r["rel_path"]
            if not fp.is_file():
                continue
            out.append({"path": str(fp), "coarse": int(r["category_id"]),
                        "orig": r.get("orig_class", ""), "assign": r.get("split", "")})
    return out


def rows_household30(split: str = "test") -> list[dict]:
    return rows_samples4v3("household30", split)


def rows_trashbox(split: str = "test") -> list[dict]:
    return rows_samples4v3("trashbox", split)


DATASETS = {"realwaste": rows_realwaste, "realwaste_split": rows_realwaste_split,
            "trashnet": rows_trashnet, "garbage12": rows_garbage12, "taco": rows_taco,
            "household30": rows_household30, "trashbox": rows_trashbox}


# ------------------------------------------------------------------ 推理
def _batch(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def run_onnx(path: str | Path, rows: list[dict], image_size: int = 224,
             tta: bool = False, batch_size: int = 64, progress: bool = True):
    """跑 ONNX，返回 (probs, embeddings, keep_idx)。tta=True 时对原图与水平镜像取平均。"""
    import onnxruntime as ort
    from PIL import Image
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()[0].name
    outs = [o.name for o in sess.get_outputs()]
    has_emb = len(outs) > 1
    probs_all, emb_all = [], []
    n_batch = (len(rows) + batch_size - 1) // batch_size
    for bi, chunk in enumerate(_batch(rows, batch_size)):
        x = np.concatenate([preprocess(Image.open(r["path"]), image_size) for r in chunk], axis=0)
        if tta:
            xf = x[:, :, :, ::-1].copy()
            o1 = sess.run(outs, {ins: x})
            o2 = sess.run(outs, {ins: xf})
            logits = (softmax(o1[0]) + softmax(o2[0])) / 2.0
            logits = np.log(np.clip(logits, 1e-12, 1.0))
            emb = (o1[1] + o2[1]) / 2.0 if has_emb else None
        else:
            o1 = sess.run(outs, {ins: x})
            logits = o1[0]
            emb = o1[1] if has_emb else None
        probs_all.append(softmax(logits))
        if emb is not None:
            emb_all.append(np.asarray(emb, dtype=np.float32))
        if progress and (bi + 1) % 20 == 0:
            print(f"    ... {bi + 1}/{n_batch} 批", flush=True)
    p = np.concatenate(probs_all, axis=0)
    e = np.concatenate(emb_all, axis=0) if emb_all else None
    return p, e


# ------------------------------------------------------------------ 决策模拟
def simulate(y: np.ndarray, probs: np.ndarray, tau_conf: float, tau_entropy: float,
             knn: list[dict] | None = None, memory_accept: float = 0.90,
             memory_margin: float = 0.02) -> dict:
    """按 app/classify4.py 的口径模拟 accept / accept_memory / unknown。"""
    conf = probs.max(axis=1)
    ent = entropy(probs)
    yhat = probs.argmax(axis=1)
    states, final = [], []
    for i in range(len(y)):
        need = (conf[i] < tau_conf) or (ent[i] > tau_entropy)
        if not need:
            states.append("accept")
            final.append(int(yhat[i]))
            continue
        k = knn[i] if knn is not None else None
        if k is not None and k["cos1"] >= memory_accept and (
                k["margin"] is None or k["margin"] >= memory_margin):
            states.append("accept_memory")
            final.append(int(k["label"]))
        else:
            states.append("unknown")
            final.append(-1)
    states = np.array(states)
    final = np.array(final, dtype=np.int64)
    covered = final >= 0
    out = {
        "tau_conf": float(tau_conf), "tau_entropy": float(tau_entropy),
        "defer_rate": float(np.mean(states != "accept")),
        "unknown_rate": float(np.mean(states == "unknown")),
        "memory_rate": float(np.mean(states == "accept_memory")),
        "final_coverage": float(np.mean(covered)),
        "final_accuracy": (float((final[covered] == y[covered]).mean()) if covered.any() else 0.0),
        "state_counts": {s: int((states == s).sum()) for s in ("accept", "accept_memory", "unknown")},
    }
    # 端到端（把 unknown 记为错）：这才是"演示时用户感受"的准确率
    out["end_to_end_accuracy"] = (float((final == y).mean()) if len(y) else 0.0)
    return out


def sweep(y: np.ndarray, probs: np.ndarray, taus) -> list[dict]:
    rows = []
    for t in taus:
        conf = probs.max(axis=1)
        keep = conf >= t
        rows.append({
            "tau_conf": float(t), "coverage": float(keep.mean()),
            "selective_accuracy": (float((probs.argmax(axis=1)[keep] == y[keep]).mean())
                                   if keep.any() else None),
        })
    return rows


def fuse_weighted(pairs) -> np.ndarray:
    """带权几何平均融合；**实现见 clf4.fuse**（唯一副本，服务端同源）。

    历史：本函数原在此处实现，app/classify4.py 又抄了一份；2026-10-06 合并到
    clf4/fuse.py，避免「离线评测」与「线上服务」两套公式漂移。
    """
    from clf4.fuse import fuse_weighted as _impl
    return _impl(pairs)


def fuse(*prob_list: np.ndarray) -> np.ndarray:
    """等权几何平均（``fuse_weighted`` 的等权简写）。"""
    from clf4.fuse import fuse as _impl
    return _impl(*prob_list)


def fine_to_coarse(p12: np.ndarray) -> np.ndarray:
    from clf4.mapping import FINE_CLASSES, FINE_TO_CATEGORY
    out = np.zeros((p12.shape[0], 4), dtype=np.float64)
    for i, fine in enumerate(FINE_CLASSES):
        out[:, FINE_TO_CATEGORY[fine]] += p12[:, i]
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


# ------------------------------------------------------------------ 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="开集（域外新图）识别评测")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--onnx", default="artifacts/clf4/models/gcnet_eb3.onnx")
    ap.add_argument("--fine-onnx", default="artifacts/clf4/models/gcnet_eb3-fine.onnx")
    ap.add_argument("--no-fine", action="store_true")
    ap.add_argument("--bank", default="")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-mode", default="balanced",
                    choices=["vote", "balanced", "centroid"],
                    help="kNN 投票口径；balanced 抗类别不均衡（默认），vote 为历史口径")
    ap.add_argument("--knn-per-class", type=int, default=3)
    ap.add_argument("--knn-pool", type=int, default=100)
    ap.add_argument("--w-coarse", type=float, default=0.35)
    ap.add_argument("--w-fine", type=float, default=0.35)
    ap.add_argument("--w-knn", type=float, default=1.0)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tau-conf", type=float, default=None)
    ap.add_argument("--tau-entropy", type=float, default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--rows-out", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    rows = DATASETS[args.dataset](args.split)
    if not rows:
        print(f"[X] {args.dataset}/{args.split} 无样本", file=sys.stderr)
        return 2
    if args.limit:
        rows = rows[: args.limit]
    y = np.array([r["coarse"] for r in rows], dtype=np.int64)

    # 阈值：默认读 configs/app.yaml 的 classifier4
    tau_conf, tau_entropy = 0.559178, 1.15263
    cfg_path = REPO / "configs" / "app.yaml"
    if cfg_path.is_file():
        try:
            import yaml
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            c4 = cfg.get("classifier4") or {}
            tau_conf = float(c4.get("tau_conf", tau_conf))
            tau_entropy = float(c4.get("tau_entropy", tau_entropy))
        except Exception:                                            # noqa: BLE001
            pass
    if args.tau_conf is not None:
        tau_conf = args.tau_conf
    if args.tau_entropy is not None:
        tau_entropy = args.tau_entropy

    t0 = time.time()
    print(f"[i] {args.dataset}/{args.split}  n={len(rows)}  tta={args.tta}")
    p4, emb4 = run_onnx(args.onnx, rows, tta=args.tta, progress=not args.quiet)
    channels = {"coarse": p4.astype(np.float64)}
    p12 = None
    if not args.no_fine and Path(args.fine_onnx).is_file():
        p12, _ = run_onnx(args.fine_onnx, rows, tta=args.tta, progress=not args.quiet)
        channels["fine_map"] = fine_to_coarse(p12).astype(np.float64)
        channels["fuse_cf"] = fuse(channels["coarse"], channels["fine_map"])

    knn_out = None
    if args.bank and Path(args.bank).is_file():
        from clf4.knn import EmbeddingBank
        bank = EmbeddingBank.load(args.bank)
        if emb4 is None:
            print("[!] 模型无 embedding 输出，跳过 kNN 通道", file=sys.stderr)
        else:
            knn_out = bank.query(emb4, k=args.knn_k, mode=args.knn_mode,
                                 per_class=args.knn_per_class, pool_k=args.knn_pool)
            channels["knn"] = np.array([q["probs"] for q in knn_out], dtype=np.float64)
            if args.knn_mode != "vote":
                knn_vote = bank.query(emb4, k=args.knn_k, mode="vote")
                channels["knn_vote"] = np.array([q["probs"] for q in knn_vote],
                                                dtype=np.float64)

    if knn_out is not None and "fine_map" in channels:
        channels["fuse_all"] = fuse(channels["coarse"], channels["fine_map"], channels["knn"])
    elif knn_out is not None:
        channels["fuse_all"] = fuse(channels["coarse"], channels["knn"])
    if knn_out is not None:
        # 加权几何平均：嵌入邻居在真实照片上最可信（实测最优单通道，见 docs\37 §2），
        # 故权重更高；头部通道仅作约束，避免 kNN 在库内缺失类上乱答。
        parts = [(channels["coarse"], args.w_coarse), (channels["knn"], args.w_knn)]
        if "fine_map" in channels:
            parts.append((channels["fine_map"], args.w_fine))
        channels["fuse_w"] = fuse_weighted(parts)

    report = {"dataset": args.dataset, "split": args.split, "n": len(rows),
              "tta": bool(args.tta), "onnx": args.onnx,
              "fine_onnx": (None if args.no_fine else args.fine_onnx),
              "bank": args.bank or None, "knn_k": args.knn_k,
              "knn_mode": args.knn_mode, "knn_per_class": args.knn_per_class,
              "knn_pool": args.knn_pool,
              "weights": {"coarse": args.w_coarse, "fine": args.w_fine, "knn": args.w_knn},
              "tau_conf": tau_conf, "tau_entropy": tau_entropy,
              "elapsed_s": None, "channels": {}, "decisions": {}, "sweep": {},
              "same_source_as_training": args.dataset == "garbage12",
              "source_scope": ("同源（garbage12 为训练集上游）" if args.dataset == "garbage12"
                               else "域外真实照片"),
              "note": ("RealWaste 不含有害垃圾类，指标不代表有害垃圾识别能力；"
                       "accuracy 必须与多数类基线、macro-F1、平衡准确率同读。")}

    for name, p in channels.items():
        report["channels"][name] = summarize_metrics(y, p.argmax(axis=1))

    # 决策模拟：默认用 fuse_cf（有细类头时）否则 coarse
    if "fuse_w" in channels:
        primary = "fuse_w"
    elif "fuse_cf" in channels:
        primary = "fuse_cf"
    else:
        primary = "coarse"
    for name, p in channels.items():
        report["decisions"][name] = simulate(y, p, tau_conf, tau_entropy,
                                             knn=knn_out if name.startswith("fuse_all") else None)
    report["primary_channel"] = primary
    rows_sweep = sweep(y, channels[primary], [round(0.30 + 0.05 * i, 2) for i in range(13)])
    report["sweep"][primary] = rows_sweep
    report["elapsed_s"] = round(time.time() - t0, 1)

    # ---------------- 打印 ----------------
    def fmt(d):
        return ("acc=%.4f  bal=%.4f  macroF1=%.4f  (多数类基线 %.4f)"
                % (d["accuracy"], d["balanced_accuracy"], d["macro_f1"], d["majority_baseline"]))

    print(f"\n=== {args.dataset}/{args.split}  通道指标（域外={not report['same_source_as_training']}）===")
    for name, d in report["channels"].items():
        print(f"  {name:<9} {fmt(d)}")
    print(f"\n=== 决策模拟（tau_conf={tau_conf:.4f} tau_entropy={tau_entropy:.4f}）===")
    for name, d in report["decisions"].items():
        print(f"  {name:<9} 复核率={d['defer_rate']:.4f} 转人工={d['unknown_rate']:.4f} "
              f"记忆={d['memory_rate']:.4f} 覆盖={d['final_coverage']:.4f} "
              f"覆盖内准确={d['final_accuracy']:.4f} 端到端准确={d['end_to_end_accuracy']:.4f}")
    print(f"\n=== {primary} 阈值扫描（覆盖率 vs 选择性准确率）===")
    for r in rows_sweep:
        sa = "  n/a " if r["selective_accuracy"] is None else f"{r['selective_accuracy']:.4f}"
        print(f"  tau={r['tau_conf']:.2f}  覆盖={r['coverage']:.4f}  选择准确={sa}")
    print(f"\n[i] 耗时 {report['elapsed_s']}s")

    out = Path(args.out) if args.out else (
        REPO / "artifacts" / "clf4" / "tables" / f"T20_open_set_{args.dataset}_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i] 已写 {out}")

    rows_out = Path(args.rows_out) if args.rows_out else out.with_name(out.stem + "_rows.csv")
    with rows_out.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        head = ["path", "orig", "assign", "y", "coarse_pred", "coarse_conf", "coarse_entropy"]
        if "fine_map" in channels:
            head += ["fine_pred", "fine_conf"]
        if knn_out is not None:
            head += ["knn_pred", "knn_cos1", "knn_margin"]
        head += ["fuse_pred", "fuse_conf", "state", "final_pred"]
        head += ["knn_mode", "primary_channel"]
        wr.writerow(head)
        for i, r in enumerate(rows):
            line = [r["path"], r["orig"], r["assign"], int(y[i]),
                    int(channels["coarse"][i].argmax()), float(channels["coarse"][i].max()),
                    float(entropy(channels["coarse"][i:i + 1])[0])]
            if "fine_map" in channels:
                line += [int(channels["fine_map"][i].argmax()), float(channels["fine_map"][i].max())]
            if knn_out is not None:
                line += [int(knn_out[i]["label"]), float(knn_out[i]["cos1"]),
                         ("" if knn_out[i]["margin"] is None else float(knn_out[i]["margin"]))]
            if primary in channels:
                p = channels[primary][i]
                line += [int(p.argmax()), float(p.max())]
                d = report["decisions"][primary]
                need = (p.max() < tau_conf) or (entropy(p[None, :])[0] > tau_entropy)
                line += ["accept" if not need else "review", int(p.argmax())]
                line += [getattr(args, "knn_mode", ""), primary]
            else:
                line += ["", "", "", ""]
            wr.writerow(line)
    print(f"[i] 已写 {rows_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
