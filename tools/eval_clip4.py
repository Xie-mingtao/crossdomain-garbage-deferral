# -*- coding: utf-8 -*-
"""tools.eval_clip4 - CLIP 零样本四分类评测 + 类先验偏置校正（D-39）。

为什么需要偏置校正
------------------
CLIP 零样本的类概率取决于**文本向量的几何分布**，而不是真实类先验。实测
ViT-B/32 在 household30:test+trashbox:test（n=2528）上 acc=0.504，其中有害垃圾
召回 0.983 / 精确率 0.239 —— 明显在过度预测"有害垃圾"。这是零样本分类的已知
问题，标准解法是在**仅有标签的验证域**上拟合一个每类加性偏置（logit bias），
把决策面拉回平衡，**绝不使用测试域拟合**。

两遍结构
--------
1. 对"拟合域"与"评测域"分别编码，得到 logits 并**缓存到 npz**（避免重复编码图像）；
2. 在拟合域上做坐标上升最大化准确率 → 每类偏置 b；
3. 在评测域上应用 b 后报 Acc / macro-F1 / 每类 P/R/F1。

用法：
    python -m tools.eval_clip4 --datasets household30:test,trashbox:test \
        --fit-bias-from garbage12:val,trashbox:val --tta --bias-out artifacts/clip/bias_vitb32.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH          # noqa: E402
from clf4.clip_zoo import ClipZeroShot, ClipError            # noqa: E402


def _rows(csv_path: str, datasets: list[str], limit: int | None, seed: int) -> list[dict]:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if datasets and datasets != ["all"]:
        want = set(datasets)
        rows = [r for r in rows if "%s:%s" % (r["dataset"], r["split"]) in want]
    if limit and limit < len(rows):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=int(limit), replace=False)
        rows = [rows[i] for i in sorted(idx.tolist())]
    return rows


def _encode(clf, rows, tta: bool, tag: str, cache: str | None, views=None):
    """编码一批样本 -> (logits[n,4], y[n], obj_zh[n], obj_cos[n])。带磁盘缓存。

    views 非空时走 predict_views（D-40 多视图，向量空间平均）；否则走单视图 predict，
    此时 tta 表示是否叠加水平翻转。缓存键必须包含视图集合，否则换视图会命中旧缓存。
    """
    from PIL import Image
    vkey = ",".join(views) if views else ("flip" if tta else "center")
    cpath = Path(cache) if cache else None
    if cpath is not None and cpath.is_file():
        with np.load(cpath, allow_pickle=True) as z:
            L = z["logits"]
            zk = str(z["vkey"]) if "vkey" in z.files else ("flip" if int(z["tta"]) else "center")
            if zk == vkey and L.shape[0] == len(rows):
                print("  命中缓存 %s（n=%d, views=%s）" % (cpath, L.shape[0], vkey))
                return L, z["y"], list(z["obj_zh"]), z["obj_cos"]
    L = np.zeros((len(rows), 4), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.int64)
    obj = []
    cos = np.zeros(len(rows), dtype=np.float64)
    t0 = time.perf_counter()
    for i, r in enumerate(rows):
        img = Image.open(r["rel_path"])
        if views:
            res = clf.predict_views(img, views=views, topk=3)
            s = np.asarray(res["class_logits"], dtype=np.float64)
        else:
            res = clf.predict(img, topk=3)
            s = np.asarray(res["_class_logits"] if "_class_logits" in res
                           else np.log(np.maximum(res["probs"], 1e-12)), dtype=np.float64)
            if tta:
                rf = clf.predict(img.transpose(Image.FLIP_LEFT_RIGHT), topk=3)
                sf = np.asarray(rf["_class_logits"] if "_class_logits" in rf
                                else np.log(np.maximum(rf["probs"], 1e-12)), dtype=np.float64)
                s = (s + sf) / 2.0
        L[i] = s
        y[i] = int(float(r["category_id"]))
        obj.append(res["obj_best_zh"])
        cos[i] = float(res["obj_cos"] or 0.0)
        if (i + 1) % 300 == 0:
            print("    [%s] %d/%d  %.1fs" % (tag, i + 1, len(rows), time.perf_counter() - t0))
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cpath, logits=L, y=y, obj_zh=np.asarray(obj, dtype=object),
                            obj_cos=cos, tta=int(bool(tta)), vkey=vkey)
    return L, y, obj, cos


def _softmax(L):
    z = L - L.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _acc(L, y):
    return float((L.argmax(axis=1) == y).mean())


def _macro_f1(L, y, n_cls: int = 4) -> float:
    p = L.argmax(axis=1)
    f1s = []
    for c in range(n_cls):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def _balanced_acc(L, y, n_cls: int = 4) -> float:
    p = L.argmax(axis=1)
    recs = [((y == c) & (p == c)).sum() / max(int((y == c).sum()), 1) for c in range(n_cls)]
    return float(np.mean(recs))


OBJECTIVES = {"acc": _acc, "macro_f1": _macro_f1, "balanced": _balanced_acc}


def _score(L, y, objective: str) -> float:
    return OBJECTIVES[objective](L, y)


def _fit_bias(L, y, rounds: int = 8, verbose: bool = True,
              objective: str = "macro_f1") -> np.ndarray:
    """坐标上升拟合每类加性偏置（仅在拟合域上）。

    目标函数默认 **macro-F1**，不是 accuracy：四类样本量极不均（可回收 1380 : 有害 179），
    按 accuracy 优化会让模型把「其他垃圾」整个放弃掉（实测 residual 召回 0.053），
    这对论文声明的宏平均口径是自相矛盾的。D-39 实测：acc 目标 0.6329/宏 0.5083；
    宏目标在同等数据上更均衡（见 eval_b32_*.json）。
    """
    score = OBJECTIVES[objective]
    b = np.zeros(4, dtype=np.float64)
    best = score(L + b, y)
    for k in range(rounds):
        step = 2.0 / (2 ** k)
        improved = False
        for c in range(4):
            for d in (step, -step):
                cand = b.copy()
                cand[c] += d
                a = score(L + cand, y)
                if a > best + 1e-12:
                    best, b, improved = a, cand, True
        if verbose:
            print("  偏置第 %d 轮 step=%.4f -> %s=%.4f  b=%s" %
                  (k + 1, step, objective, best, np.round(b, 3).tolist()))
        if not improved:
            break
    return b


def _metrics(y, p, n_cls=4) -> dict:
    acc = float((y == p).mean()) if len(y) else float("nan")
    per, f1s = {}, []
    for c in range(n_cls):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[CATEGORY_KEYS[c]] = {"zh": CATEGORY_ZH[CATEGORY_KEYS[c]], "n": int((y == c).sum()),
                                 "precision": round(prec, 4), "recall": round(rec, 4),
                                 "f1": round(f1, 4),
                                 "pred_n": int((p == c).sum())}
        f1s.append(f1)
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean(f1s)), 4),
            "per_class": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CLIP 零样本四分类评测（含先验偏置校正）")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--datasets", default="household30:test,trashbox:test")
    ap.add_argument("--fit-bias-from", default="",
                    help="用于拟合每类偏置的域（如 garbage12:val,trashbox:val）；留空则不校正")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--views", default="", choices=["", "center", "flip", "full", "all"],
                    help="多视图零样本（D-40）：center=官方单视图；flip=中心+翻转；"
                         "full=再加整图缩放；all=再加等比例宽视图。留空=沿用 --tta")
    ap.add_argument("--weights", default="artifacts/clip/ViT-B-32.pt")
    ap.add_argument("--bias-in", default="")
    ap.add_argument("--bias-out", default="")
    ap.add_argument("--cache-dir", default="artifacts/clip/cache")
    ap.add_argument("--tag", default="b32")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--dump", default="")
    ap.add_argument("--show-errors", type=int, default=0)
    ap.add_argument("--objective", default="macro_f1",
                    choices=["acc", "macro_f1", "balanced"],
                    help="偏置拟合的优化目标（默认 macro_f1，理由见 _fit_bias 文档）")
    args = ap.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    rows = _rows(args.samples, datasets, args.limit or None, args.seed)
    if not rows:
        print("没有匹配的样本")
        return 2
    try:
        clf = ClipZeroShot(weights_path=args.weights)
        clf._ensure_loaded()
    except ClipError as exc:
        print("CLIP 不可用：%s" % exc)
        return 3

    from clf4.clip_zoo import (VIEW_SET_ALL, VIEW_SET_CENTER, VIEW_SET_FLIP,
                               VIEW_SET_FULL)
    views = {"center": VIEW_SET_CENTER, "flip": VIEW_SET_FLIP,
             "full": VIEW_SET_FULL, "all": VIEW_SET_ALL}.get(args.views)
    cdir = None if args.no_cache else args.cache_dir
    tag = args.tag + (("_v" + args.views) if views else ("_tta" if args.tta else ""))
    print("== 编码评测域 %s (n=%d, tta=%s, views=%s) =="
          % (datasets, len(rows), args.tta, args.views or "-"))
    L, y, obj, cos = _encode(clf, rows,
                             args.tta, "eval",
                             (str(Path(cdir) / ("%s_%s.npz" % (tag, "_".join(
                                 d.replace(':', '_') for d in datasets)))) if cdir else None),
                             views=views)

    bias = np.zeros(4, dtype=np.float64)
    fit_report = None
    if args.bias_in:
        bias = np.asarray(json.loads(Path(args.bias_in).read_text(encoding="utf-8"))["bias"],
                          dtype=np.float64)
        print("== 载入偏置 %s -> %s" % (args.bias_in, np.round(bias, 3).tolist()))
    elif args.fit_bias_from:
        fds = [d.strip() for d in args.fit_bias_from.split(",") if d.strip()]
        frows = _rows(args.samples, fds, None, args.seed)
        print("== 编码拟合域 %s (n=%d) ==" % (fds, len(frows)))
        Lf, yf, _, _ = _encode(clf, frows, args.tta, "fit",
                               (str(Path(cdir) / ("%s_fit_%s.npz" % (tag, "_".join(
                                   d.replace(':', '_') for d in fds)))) if cdir else None),
                               views=views)
        print("== 拟合每类偏置（目标=%s）==" % args.objective)
        bias = _fit_bias(Lf, yf, objective=args.objective)
        fit_report = {"datasets": fds, "n": int(len(frows)), "objective": args.objective,
                      "acc_before": round(_acc(Lf, yf), 4),
                      "acc_after": round(_acc(Lf + bias, yf), 4),
                      "macro_f1_before": round(_macro_f1(Lf, yf), 4),
                      "macro_f1_after": round(_macro_f1(Lf + bias, yf), 4),
                      "bias": [round(float(v), 4) for v in bias]}
        if args.bias_out:
            Path(args.bias_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.bias_out).write_text(json.dumps(
                {"weights": args.weights, "tta": bool(args.tta),
                 "views": (list(views) if views else None), "fit": fit_report},
                ensure_ascii=False, indent=2), encoding="utf-8")
            print("已写偏置 %s" % args.bias_out)

    p0 = L.argmax(axis=1)
    p1 = (L + bias).argmax(axis=1)
    out = {"datasets": datasets, "n": int(len(y)), "tta": bool(args.tta),
           "views": (list(views) if views else ("flip" if args.tta else "center")),
           "weights": args.weights, "bias": [round(float(v), 4) for v in bias],
           "objective": args.objective, "fit": fit_report,
           "raw": _metrics(y, p0), "calibrated": _metrics(y, p1)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    ca = np.asarray(cos, dtype=np.float64)
    print("词表贴近度 top-1 余弦：mean=%.4f p05=%.4f p25=%.4f p50=%.4f" %
          (ca.mean(), np.percentile(ca, 5), np.percentile(ca, 25), np.percentile(ca, 50)))
    if args.show_errors:
        bad = np.where(p1 != y)[0][:args.show_errors]
        for i in bad:
            print("  错例 %s | 真值=%s 预测=%s 物体=%s cos=%.3f" %
                  (rows[int(i)]["rel_path"], CATEGORY_ZH[CATEGORY_KEYS[y[int(i)]]],
                   CATEGORY_ZH[CATEGORY_KEYS[p1[int(i)]]], obj[int(i)], cos[int(i)]))
    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写 %s" % args.dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())