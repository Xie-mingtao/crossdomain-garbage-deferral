# -*- coding: utf-8 -*-
"""tools/eval_fusion - 四分类**多通道融合**的离线评测（D-41）。

为什么需要它：`app/classify4.py` 在线上融合 4 个通道（coarse / fine / kNN / CLIP），
但此前没有离线工具能在**同一批样本**上把各通道贡献拆开。带来的问题是：
只能拿到"系统整体看起来对/错"，无法判断某个通道到底有没有正贡献，也无法在
**验证域**上标定融合权重。`tools/eval_clf4_cross.py` 只针对 TrashNet 单域写死。

本工具的输入全部是**已落盘的产物**，不重新推理（因此秒级出结果）：
  --run     : 训练 run 目录，需含 test_logits.npz（必须有）与 test_embed.npz（用 kNN 时必须有）
  --bank    : kNN 嵌入库（bank_v3.npz 等）
  --clip-cache : tools/eval_clip4 落盘的 npz（同一批 --datasets，按行对齐）
  --clip-bias  : 偏置 json（支持顶层 bias 与 eval_clip4 的 fit.bias 两种格式）

口径纪律：**默认权重取自 configs/app.yaml 的线上值**，此时报出的数字是"线上系统在
该域上的表现"，可以直接引用。`--sweep` 会在**评测域本身**上搜索最优权重，其结果是
**oracle 上界**，只能用于画曲线/说明可提升空间，不得当作系统精度。
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

EMB_DIM_DEFAULT = 1536


def _rows(samples: str, datasets: list[str]):
    from tools.eval_clip4 import _rows as _r
    return _r(samples, datasets, None, 0)


def _load_run(run_dir: str, datasets: list[str], samples: str):
    """读 run 的 logits/embedding，并按 --datasets 过滤、按 sample_id 对齐。"""
    d = Path(run_dir)
    with np.load(d / "test_logits.npz", allow_pickle=True) as z:
        logits = np.asarray(z["logits"], dtype=np.float64)
        labels = np.asarray(z["labels"], dtype=np.int64)
        sids = [str(s) for s in z["sample_ids"]]
    emb = None
    p = d / "test_embed.npz"
    if p.is_file():
        with np.load(p, allow_pickle=True) as z2:
            e_sids = [str(s) for s in z2["sample_ids"]]
            e = np.asarray(z2["embedding"], dtype=np.float32)
        pos = {s: i for i, s in enumerate(e_sids)}
        if all(s in pos for s in sids):
            emb = e[[pos[s] for s in sids]]
    rows = _rows(samples, datasets)
    want = {r["sample_id"]: r for r in rows}
    keep = [i for i, s in enumerate(sids) if s in want]
    if not keep:
        raise SystemExit("run 产物与 --datasets 无交集；确认 samples 与 run 是否同一划分")
    return {"logits": logits[keep], "labels": labels[keep],
            "emb": (None if emb is None else emb[keep]),
            "sample_ids": [sids[i] for i in keep]}


def _probs(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def _metrics(y, p) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    return {"acc": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "per_f1": [round(float(v), 4) for v in f1_score(y, p, average=None)]}


def _knn_probs(bank_path: str, emb: np.ndarray, k: int, mode: str,
               per_class: int, pool: int, n_classes: int = 4) -> np.ndarray:
    from clf4.knn import EmbeddingBank
    bank = EmbeddingBank.load(bank_path)
    res = bank.query(emb, k=k, mode=mode, per_class=per_class, pool_k=pool,
                     n_classes=n_classes)
    return np.asarray([r["probs"] for r in res], dtype=np.float64)


def _clip_logits(cache: str, sample_ids: list[str], bias_path: str, samples: str,
                 datasets: list[str]):
    """读 CLIP 缓存并**按 sample_id 对齐**（缓存行序 = _rows 行序）。"""
    with np.load(cache, allow_pickle=True) as z:
        L = np.asarray(z["logits"], dtype=np.float64)
    rows = _rows(samples, datasets)
    if len(rows) != L.shape[0]:
        raise SystemExit("CLIP 缓存行数 %d 与 --datasets 采样行数 %d 不一致；"
                         "请用相同 --datasets 重新运行 tools.eval_clip4"
                         % (L.shape[0], len(rows)))
    pos = {r["sample_id"]: i for i, r in enumerate(rows)}
    try:
        idx = [pos[s] for s in sample_ids]
    except KeyError as exc:
        raise SystemExit("CLIP 缓存与 run 产物的 sample_id 不匹配：%s" % exc)
    bias = None
    if bias_path:
        from app.clip4 import _extract_bias
        bias = _extract_bias(json.loads(Path(bias_path).read_text(encoding="utf-8")))
        if bias is None:
            raise SystemExit("偏置文件无法解析出 4 维向量：%s" % bias_path)
    L = L[idx]
    return (L + bias) if bias is not None else L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="四分类多通道融合离线评测")
    ap.add_argument("--run", required=True, help="训练 run 目录（含 test_logits.npz）")
    ap.add_argument("--datasets", required=True, help="如 household30:test")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--bank", default="")
    ap.add_argument("--knn-mode", default="balanced")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-per-class", type=int, default=3)
    ap.add_argument("--knn-pool", type=int, default=100)
    ap.add_argument("--clip-cache", default="")
    ap.add_argument("--clip-bias", default="")
    ap.add_argument("--w-coarse", type=float, default=0.50)
    ap.add_argument("--w-knn", type=float, default=0.25)
    ap.add_argument("--w-clip", type=float, default=0.25)
    ap.add_argument("--sweep", action="store_true",
                    help="在**评测域**上搜权重（结果=oracle 上界，不得当作系统精度）")
    ap.add_argument("--dump", default="")
    args = ap.parse_args(argv)

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    run = _load_run(args.run, datasets, args.samples)
    y = run["labels"]
    n = len(y)
    print("== 载入 run 产物 %s：n=%d ==" % (args.run, n))

    ch = {"coarse": _probs(run["logits"])}
    if args.bank:
        if run["emb"] is None:
            raise SystemExit("--bank 需要 run 目录里有 test_embed.npz")
        ch["knn"] = _knn_probs(args.bank, run["emb"], args.knn_k, args.knn_mode,
                               args.knn_per_class, args.knn_pool)
        print("   kNN 通道 ok（bank=%s mode=%s）" % (args.bank, args.knn_mode))
    if args.clip_cache:
        ch["clip"] = _probs(_clip_logits(args.clip_cache, run["sample_ids"],
                                         args.clip_bias, args.samples, datasets))
        print("   CLIP 通道 ok（cache=%s bias=%s）"
              % (args.clip_cache, args.clip_bias or "-"))

    print("\n-- 单通道 --")
    for name, p in ch.items():
        m = _metrics(y, p.argmax(1))
        print("  %-8s acc=%.4f macro_f1=%.4f per_f1=%s"
              % (name, m["acc"], m["macro_f1"], m["per_f1"]))

    w = {"coarse": args.w_coarse, "knn": args.w_knn, "clip": args.w_clip}
    from clf4.fuse import fuse_weighted
    pairs = [(ch[k], w[k]) for k in ("coarse", "knn", "clip") if k in ch and w[k] > 0]
    if len(pairs) < 2:
        print("\n（可用通道 < 2，跳过融合）")
        return 0
    fused = fuse_weighted(pairs)
    m = _metrics(y, fused.argmax(1))
    used = {k: w[k] for k in w if k in ch and w[k] > 0}
    print("\n-- 融合（线上权重 %s）--" % used)
    print("  fused    acc=%.4f macro_f1=%.4f per_f1=%s" % (m["acc"], m["macro_f1"], m["per_f1"]))

    out = {"run": args.run, "datasets": datasets, "n": n,
           "channels": {k: _metrics(y, v.argmax(1)) for k, v in ch.items()},
           "weights": used, "fused": m}
    if args.sweep:
        best = None
        grid = np.arange(0.0, 2.01, 0.25)
        for wc in grid:
            for wk in grid:
                for wl in grid:
                    ps = [x for x in ((ch.get("coarse"), wc), (ch.get("knn"), wk),
                                      (ch.get("clip"), wl)) if x[0] is not None and x[1] > 0]
                    if len(ps) < 2:
                        continue
                    f = fuse_weighted(ps)
                    from sklearn.metrics import f1_score
                    s = float(f1_score(y, f.argmax(1), average="macro"))
                    if best is None or s > best[0]:
                        best = (s, wc, wk, wl)
        print("\n-- oracle 上界（权重在**评测域**上搜得；仅用于说明可提升空间）--")
        print("  macro_f1=%.4f  @ w_coarse=%.2f w_knn=%.2f w_clip=%.2f" % best)
        out["oracle_sweep"] = {"macro_f1": round(best[0], 4),
                               "w_coarse": best[1], "w_knn": best[2], "w_clip": best[3],
                               "note": "在评测域上拟合，仅作上界参考，不得引用为系统精度"}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print("已写 %s" % args.dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
