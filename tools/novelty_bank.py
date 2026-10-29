"""tools/novelty_bank - 构建嵌入 kNN 新颖度库（T-L10 A 的 bank.npz）。

为什么需要它
------------
四分类头是闭集 softmax：训练池里没有的物体（不锈钢盆、库外杂物）也会被自信地
答成某个已知类。app.novelty.NoveltyGate 用**嵌入空间 top-1 余弦**判断
"这张图在训练库里有没有近亲"，与置信度是独立信号。

本工具把训练池按大类分层抽样（默认每类 1250，共 ~5000 张；--n-prototypes 可覆盖）
过一次 T1 多任务 ONNX（mobilenet_v3_large-kd-fp16，输出 logits_coarse /
logits_fine / embedding），取第三路 **embedding**，做截断 SVD 降到 128 维并
L2 归一化，存成 float16 小库。推理时同口径投影 + 归一化后与库内向量做点积即余弦。

rev2（默认 --no-centre）
------------------------
rev1 用"减均值 + PCA"，实测 OOD 与库内最难 3% 在余弦上几乎不可分（tau=0.64 时
OOD 拒识仅 0.196）。rev2 改为**未中心化截断 SVD**：pca_mean 存零向量，投影公式仍是
(emb - mean) @ comp.T，app.novelty.NoveltyGate 无需任何改动；实测 OOD 拒识显著提升。
需要 rev1 口径时显式传 --centre。

产物（app.novelty.NoveltyGate 直接消费）
---------------------------------------
bank.npz 键：
- vectors   float16 (N, 128)  -- 投影 + L2 归一化后的库向量
- labels    int8    (N,)      -- 大类 id（0..3，与 clf4.mapping.CATEGORY_KEYS 同序）
- sha1      <U40    (N,)      -- 来源图内容 sha1（可回显"最像哪张已标注图"）
- pca_mean  float32 (D,)      -- 原始 embedding 维（T1 = 1280）上的均值；
                                 --no-centre 时全零（等价于未中心化截断 SVD）
- pca_comp  float32 (128, D)  -- 主成分（行向量），投影 = (emb - mean) @ comp.T

bank_meta.json：来源计数、每类计数、解释方差、库大小、耗时等。

用法
----
    python -m tools.novelty_bank                          # rev2 默认：5000 张，未中心化
    python -m tools.novelty_bank --n-prototypes 8000      # 更大覆盖
    python -m tools.novelty_bank --centre --per-class 200  # rev1 口径 / 烟测

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_ONNX = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_OUT = "artifacts/clf4/novelty/bank.npz"
DEFAULT_META = "artifacts/clf4/novelty/bank_meta.json"
CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------- 数据读取
def read_samples(path: str | Path) -> list[dict]:
    """读 samples CSV（data4/splits/samples4v3.csv 口径：split/category_id/rel_path/file_sha1）。"""
    q = Path(path)
    if not q.is_file():
        raise FileNotFoundError(f"samples CSV 不存在：{q}")
    with q.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sha1_file(path: str | Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect_split(samples: str | Path, split: str = "train", per_class: int = 1250,
                  seed: int = 0, limit: int = 0) -> list[dict]:
    """按 split 取行 -> 按内容 sha1 去重 -> 按大类分层等量抽样（确定性）。"""
    rows = read_samples(samples)
    pool: list[dict] = []
    seen: set[str] = set()
    for r in rows:
        if r.get("split") != split:
            continue
        rel = str(r.get("rel_path") or "")
        fp = REPO / rel
        if not fp.is_file():
            continue
        sha = str(r.get("file_sha1") or "")[:40]
        if not sha:
            sha = sha1_file(fp)
        if sha in seen:                     # 同一内容只留一条（副本会垄断近邻）
            continue
        seen.add(sha)
        try:
            label = int(r["category_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if label not in (0, 1, 2, 3):
            continue
        pool.append({"path": str(fp), "label": label, "sha1": sha,
                     "dataset": str(r.get("dataset") or ""), "rel_path": rel})
    if not pool:
        raise ValueError(f"split={split!r} 下没有任何可用样本（samples={samples}）")

    # 分层等量抽样：每个大类内部先按 rel_path 排序以保证确定性，再随机取 per_class 张
    rng = np.random.default_rng(seed)
    chosen: list[dict] = []
    for label in range(4):
        grp = sorted((r for r in pool if r["label"] == label), key=lambda x: x["rel_path"])
        if not grp:
            continue
        if per_class and len(grp) > per_class:
            idx = np.sort(rng.permutation(len(grp))[:per_class])
            grp = [grp[int(i)] for i in idx]
        chosen.extend(grp)
    chosen.sort(key=lambda x: x["rel_path"])
    if limit:
        chosen = chosen[:limit]
    return chosen


def sample_rows(samples: str | Path, split: str = "val", n: int = 0,
                seed: int = 0) -> list[dict]:
    """取某一划分的行（按 rel_path 排序后用 rng 确定性抽样 n 张），供标定工具复用。"""
    rows = [r for r in read_samples(samples) if r.get("split") == split]
    rows = [r for r in rows if (REPO / str(r.get("rel_path") or "")).is_file()]
    if not rows:
        raise ValueError(f"samples={samples} 的 split={split!r} 为空")
    rows.sort(key=lambda r: r["rel_path"])
    if n and len(rows) > n:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.permutation(len(rows))[:n])
        rows = [rows[int(i)] for i in idx]
    return rows


# ---------------------------------------------------------------- 推理
def _load_session(onnx: str | Path, providers: list | None = None):
    import onnxruntime as ort

    q = Path(onnx)
    if not q.is_file():
        raise FileNotFoundError(f"ONNX 不存在：{q}")
    return ort.InferenceSession(str(q), providers=providers or ["CPUExecutionProvider"])


def _output_names(session) -> tuple[str, str]:
    """返回 (logits_name, emb_name)。T1 多任务模型输出 logits_coarse/logits_fine/embedding。"""
    names = [o.name for o in session.get_outputs()]
    emb = "embedding" if "embedding" in names else (names[2] if len(names) > 2 else names[-1])
    logits = "logits_coarse" if "logits_coarse" in names else names[0]
    return logits, emb


def preprocess_paths(paths: list[str], image_size: int = 224) -> np.ndarray:
    """与 app.cascade.preprocess 逐字一致的批量预处理（短边 int(S*1.14) -> 中心裁剪 -> ImageNet 归一化）。"""
    from app.cascade import preprocess

    return np.concatenate([preprocess(Path(p).read_bytes(), image_size) for p in paths],
                          axis=0).astype(np.float32)


def embed_images(onnx: str | Path, paths: list[str], image_size: int = 224,
                 batch_size: int = 64, progress: bool = True) -> dict:
    """T1 前向：返回 {emb (N,D) float32, logits (N,4) float32}。"""
    if not paths:
        return {"emb": np.zeros((0, 0), dtype=np.float32),
                "logits": np.zeros((0, 4), dtype=np.float32)}
    sess = _load_session(onnx)
    iname = sess.get_inputs()[0].name
    logits_name, emb_name = _output_names(sess)
    embs, logits = [], []
    n_batch = (len(paths) + batch_size - 1) // batch_size
    for bi in range(n_batch):
        chunk = paths[bi * batch_size:(bi + 1) * batch_size]
        x = preprocess_paths(chunk, image_size)
        out = sess.run([logits_name, emb_name], {iname: x})
        logits.append(np.asarray(out[0], dtype=np.float32))
        embs.append(np.asarray(out[1], dtype=np.float32))
        if progress and (bi + 1) % 10 == 0:
            print(f"    ... {bi + 1}/{n_batch} 批", flush=True)
    return {"emb": np.concatenate(embs, axis=0), "logits": np.concatenate(logits, axis=0)}


# ---------------------------------------------------------------- PCA
def fit_pca(emb: np.ndarray, dim: int = 128,
            centre: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """在 embedding 上做截断 SVD/PCA（numpy）。返回 (mean [D], comp [dim, D], stats)。

    centre=False（rev2 默认）：直接对**未中心化**的 embedding 做截断 SVD，mean 存零向量，
    投影仍为 (emb - mean) @ comp.T，app.novelty.NoveltyGate 无需改动。
    动机：减均值会抹掉嵌入的公共方向/范数信号，实测使 OOD 与库内几乎不可分。
    """
    X = np.asarray(emb, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"embedding 矩阵非法：{X.shape}")
    n, d = X.shape
    if not (1 <= dim <= min(n, d)):
        raise ValueError(f"pca dim 非法：{dim}（需 1..{min(n, d)}）")
    mean = X.mean(axis=0, dtype=np.float32) if centre else np.zeros(d, dtype=np.float32)
    Xc = X - mean
    # 只算前 dim 个奇异向量：full_matrices=False 的 Vt 已是 (min(n,d), d)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    comp = np.asarray(vt[:dim], dtype=np.float32)
    var = (np.asarray(s, dtype=np.float64) ** 2)
    total = float(var.sum()) or 1.0
    stats = {
        "embed_dim": int(d),
        "pca_dim": int(dim),
        "centre": bool(centre),
        "explained_variance_ratio": round(float(var[:dim].sum() / total), 6),
        "singular_values_head": [round(float(v), 4) for v in s[:min(8, len(s))]],
        "n_fit": int(n),
    }
    return mean, comp, stats


def project_emb(emb: np.ndarray, mean: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """(emb - mean) @ comp.T 后 L2 归一化（与 app.novelty.NoveltyGate 同口径）。"""
    z = (np.asarray(emb, dtype=np.float32) - np.asarray(mean, dtype=np.float32)) @ \
        np.asarray(comp, dtype=np.float32).T
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.clip(norm, 1e-12, None)).astype(np.float32)


# ---------------------------------------------------------------- 主流程
def build_bank(onnx: str, samples: str, split: str = "train", per_class: int = 1250,
               pca: int = 128, out: str = DEFAULT_OUT, meta: str = DEFAULT_META,
               seed: int = 0, batch_size: int = 64, image_size: int = 224,
               limit: int = 0, progress: bool = True, centre: bool = False,
               n_prototypes: int = 0) -> dict:
    t0 = time.time()
    import math

    if n_prototypes and n_prototypes > 0:      # 按总条数覆盖默认 5000（每类向上取整）
        per_class = max(1, int(math.ceil(float(n_prototypes) / 4.0)))
    pool = collect_split(samples, split=split, per_class=per_class, seed=seed, limit=limit)
    counts = {CATEGORY_KEYS[c]: sum(1 for r in pool if r["label"] == c) for c in range(4)}
    print(f"[i] 训练池分层抽样：{len(pool)} 张（{counts}）", flush=True)
    paths = [r["path"] for r in pool]
    print(f"[i] T1 前向提 embedding：{onnx}", flush=True)
    feats = embed_images(onnx, paths, image_size=image_size, batch_size=batch_size,
                         progress=progress)
    emb = feats["emb"]
    if emb.ndim != 2 or emb.shape[0] != len(pool):
        raise RuntimeError(f"embedding 输出异常：{emb.shape}（期望 ({len(pool)}, D)）")
    print(f"[i] embedding {emb.shape}，拟合截断 SVD -> {pca} 维"
          f"（centre={centre}）...", flush=True)
    mean, comp, pca_stats = fit_pca(emb, pca, centre=centre)
    vec = project_emb(emb, mean, comp).astype(np.float16)
    labels = np.asarray([r["label"] for r in pool], dtype=np.int8)
    sha1s = np.asarray([r["sha1"] for r in pool], dtype="<U40")

    out_p = REPO / out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, vectors=vec, labels=labels, sha1=sha1s,
                        pca_mean=mean.astype(np.float32), pca_comp=comp.astype(np.float32))
    bank_mb = out_p.stat().st_size / 1e6

    meta_p = REPO / meta
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = {
        "tool": "tools/novelty_bank",
        "onnx": str(onnx), "samples": str(samples), "split": split,
        "seed": int(seed), "per_class_requested": int(per_class),
        "n_prototypes_requested": int(n_prototypes),
        "centre": bool(centre), "pca_mode": ("pca_centred" if centre else "svd_uncentred"),
        "n": int(len(pool)), "class_counts": counts,
        "dataset_counts": {ds: sum(1 for r in pool if r["dataset"] == ds)
                           for ds in sorted({r["dataset"] for r in pool})},
        "embed_dim": int(pca_stats["embed_dim"]), "pca_dim": int(pca_stats["pca_dim"]),
        "explained_variance_ratio": pca_stats["explained_variance_ratio"],
        "singular_values_head": pca_stats["singular_values_head"],
        "vectors_dtype": "float16", "vectors_shape": list(vec.shape),
        "pca_mean_shape": list(mean.shape), "pca_comp_shape": list(comp.shape),
        "bank_bytes": int(out_p.stat().st_size), "bank_mb": round(bank_mb, 3),
        "bank_path": str(out_p), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8")
    print(f"[i] 已写 {out_p}（{bank_mb:.2f} MB）")
    print(f"[i] 已写 {meta_p}")
    print(f"[i] 解释方差 {pca_stats['explained_variance_ratio']:.3f}，"
          f"耗时 {meta_dict['elapsed_s']}s")
    return meta_dict


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建嵌入 kNN 新颖度库（PCA 128 维 + float16）")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--split", default="train")
    ap.add_argument("--per-class", type=int, default=1250)
    ap.add_argument("--n-prototypes", type=int, default=0,
                    help="库总条数（覆盖默认 4*1250=5000；每类向上取整，受类别可用量限制）")
    ap.add_argument("--centre", dest="centre", action="store_true", default=False,
                    help="标准 PCA（减均值）；默认关闭，见 --no-centre")
    ap.add_argument("--no-centre", dest="centre", action="store_false",
                    help="未中心化截断 SVD（rev2 默认）：mean 存零向量，保留公共方向/范数信号")
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 张（烟测用）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        build_bank(args.onnx, args.samples, split=args.split, per_class=args.per_class,
                   pca=args.pca, out=args.out, meta=args.meta, seed=args.seed,
                   batch_size=args.batch_size, image_size=args.image_size,
                   limit=args.limit, progress=not args.quiet, centre=args.centre,
                   n_prototypes=args.n_prototypes)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
