"""tools/build_knn_bank - 构建画像嵌入库（clf4.knn.EmbeddingBank 的 .npz 产物）。

用途
----
四分类头是"闭集 softmax"，对训练分布外的新照片容易过度自信/过度弃权。嵌入库把
**训练池全体样本**的 1536 维画像存下来，推理时用 k 近邻投票作为第二条证据通道；
它不改动任何既有模型，且结论可回显"最像哪张已标注图、余弦多少"，可解释、可审计。

训练池组成（默认，均与评测集严格不相交）
----------------------------------------
1. ``garbage12`` 的 **train** 划分（samples4.csv, split=train）；
2. ``trashnet`` 的 **train** 划分（samples_trashnet.csv, split=train）；
3. ``--realwaste-unused``：RealWaste 中**未被 data/splits/samples.csv 使用**的样本
   （即论文主线 tgt_val / tgt_test / ood_test 之外的 2152 张）。

**泄漏防护（硬约束）**：构建前按内容 sha1 与评测集比对，任何哈希命中的图片一律排除，
并在输出中报告排除条数。评测集 = samples.csv 的 realwaste 全部 2600 行 +
samples_trashnet.csv 的 val/test + samples4.csv 的 val/test。

产物
----
- ``artifacts/clf4/knn/bank.npz``（默认，已 gitignore）
- ``artifacts/clf4/knn/bank_report.json``（来源、计数、排除统计、耗时）

用法
----
    python -m tools.build_knn_bank --tta
    python -m tools.build_knn_bank --out artifacts/clf4/knn/bank_g12.npz --no-realwaste

退出码：0 成功；2 输入缺失。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_ONNX = "artifacts/clf4/models/gcnet_eb3.onnx"
DEFAULT_OUT = "artifacts/clf4/knn/bank.npz"
CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
CATEGORY_ID = {k: i for i, k in enumerate(CATEGORY_KEYS)}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def sha1_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


SHA1_LEN = 16   # 与 data/splits/samples.csv 的 file_sha1 一致（截断存储）


def _sha1_key(path: Path) -> str:
    return sha1_file(path)[:SHA1_LEN]


def eval_sha1s() -> set:
    """评测集图片的内容 sha1 前缀集合（用于泄漏防护；统一 16 位十六进制）。"""
    out = set()
    p = REPO / "data" / "splits" / "samples.csv"
    if p.is_file():
        for r in _read_csv(p):
            # 只有 realwaste 行属于本工具的评测集；TrashNet 的 src_* 是论文主线训练数据，
            # 把它们算进评测集会误删 1769 张可用的 TrashNet 训练图（2026-10-06 修）。
            if r.get("dataset_tag") == "realwaste" and r.get("file_sha1"):
                out.add(str(r["file_sha1"])[:SHA1_LEN])
    for rel in ("data4/splits/samples_trashnet.csv", "data4/splits/samples4.csv"):
        q = REPO / rel
        if not q.is_file():
            continue
        rows = _read_csv(q)
        need = ("val", "test")
        for r in rows:
            if r.get("split") in need and r.get("file_sha1"):
                out.add(str(r["file_sha1"])[:SHA1_LEN])
        if "samples_trashnet" in rel:
            # TrashNet CSV 无 sha1 列 -> 现算 val/test 的
            for r in rows:
                if r.get("split") in need:
                    fp = REPO / r["path"]
                    if fp.is_file():
                        out.add(_sha1_key(fp))
    return out


def collect_garbage12(split: str = "train") -> list[dict]:
    from gbt.garbage12 import RAW_ROOT, SAMPLES_CSV
    rows = [r for r in _read_csv(SAMPLES_CSV) if r["split"] == split]
    out = []
    for r in rows:
        p = RAW_ROOT / r["rel_path"]
        if p.is_file():
            out.append({"path": str(p), "coarse": int(r["category_id"]),
                        "fine": int(r["class_id"]), "src": f"garbage12/{split}",
                        "sha1": r.get("file_sha1", "")})
    return out


def collect_trashnet(split: str = "train") -> list[dict]:
    from gbt.trashnet import OUT_CSV
    from clf4.mapping import FINE_CLASSES
    rows = [r for r in _read_csv(OUT_CSV) if r["split"] == split]
    out = []
    for r in rows:
        p = REPO / r["path"]
        if not p.is_file():
            continue
        fc = r["fine_code"]
        fine = FINE_CLASSES.index(fc) if fc in FINE_CLASSES else -1
        out.append({"path": str(p), "coarse": CATEGORY_ID[r["coarse4"]], "fine": fine,
                    "src": f"trashnet/{split}", "sha1": ""})
    return out


def collect_realwaste_unused() -> list[dict]:
    from gbt.realwaste import RAW_ROOT, coarse4_of_realwaste
    from clf4.mapping import FINE_CLASSES, resolve_fine
    used = set()
    p = REPO / "data" / "splits" / "samples.csv"
    if p.is_file():
        used = {Path(r["rel_path"]).name for r in _read_csv(p)
                if r.get("dataset_tag") == "realwaste"}
    out = []
    for cls_dir in sorted(RAW_ROOT.iterdir()):
        if not cls_dir.is_dir():
            continue
        coarse = CATEGORY_ID[coarse4_of_realwaste(cls_dir.name)]
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() not in IMAGE_SUFFIXES or f.name in used:
                continue
            key = None
            rw = {"Cardboard": "cardboard", "Paper": "paper", "Plastic": "plastic",
                  "Metal": "metal", "Glass": "white-glass", "Textile Trash": "clothes",
                  "Food Organics": "biological", "Vegetation": "biological",
                  "Miscellaneous Trash": "trash"}.get(cls_dir.name)
            if rw and rw in FINE_CLASSES:
                key = FINE_CLASSES.index(rw)
            out.append({"path": str(f), "coarse": coarse, "fine": (-1 if key is None else key),
                        "src": "realwaste/unused", "sha1": ""})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建画像嵌入库")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default="")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--no-realwaste", action="store_true")
    ap.add_argument("--no-trashnet", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    onnx = REPO / args.onnx
    if not onnx.is_file():
        print(f"[X] ONNX 不存在：{onnx}", file=sys.stderr)
        return 2

    pool: list[dict] = []
    pool += collect_garbage12("train")
    if not args.no_trashnet:
        pool += collect_trashnet("train")
    if not args.no_realwaste:
        pool += collect_realwaste_unused()
    if args.limit:
        pool = pool[: args.limit]
    if not pool:
        print("[X] 训练池为空", file=sys.stderr)
        return 2

    t0 = time.time()
    print(f"[i] 全量 {len(pool)} 张，开始按内容 sha1 去重与泄漏核查 ...")
    # 同一内容只保留一条（避免近邻被同一张图的副本垄断）
    seen: dict[str, int] = {}
    deduped: list[dict] = []
    dup = 0
    need_sha = [i for i, r in enumerate(pool) if not r.get("sha1")]
    for i in need_sha:
        pool[i]["sha1"] = _sha1_key(Path(pool[i]["path"]))
    for r in pool:
        h = str(r["sha1"])[:SHA1_LEN]
        if h in seen:
            dup += 1
            continue
        seen[h] = len(deduped)
        deduped.append(r)

    ev = eval_sha1s()
    leak = [r for r in deduped if str(r["sha1"])[:SHA1_LEN] in ev]
    kept = [r for r in deduped if str(r["sha1"])[:SHA1_LEN] not in ev]
    print(f"[i] 去重丢 {dup}；与评测集哈希冲突排除 {len(leak)}；保留 {len(kept)}")

    sys.path.insert(0, str(REPO))
    from tools.eval_open_set import run_onnx
    from clf4.knn import EmbeddingBank

    print("[i] 前向提特征 ...")
    _, emb = run_onnx(str(onnx), kept, tta=args.tta, batch_size=args.batch_size)
    if emb is None:
        print("[X] 该 ONNX 无 embedding 输出，无法建库", file=sys.stderr)
        return 2
    label = np.array([r["coarse"] for r in kept], dtype=np.int32)
    fine = np.array([r.get("fine", -1) for r in kept], dtype=np.int32)
    meta = {
        "onnx": args.onnx, "tta": bool(args.tta), "n": len(kept),
        "n_before_dedup": len(pool), "n_dup_dropped": dup, "n_leak_excluded": len(leak),
        "sources": {s: sum(1 for r in kept if r["src"] == s)
                    for s in sorted({r["src"] for r in kept})},
        "class_counts": {CATEGORY_KEYS[c]: int((label == c).sum()) for c in range(4)},
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    bank = EmbeddingBank(emb, label, fine, meta)
    path = bank.save(REPO / args.out)
    rep = REPO / (args.report or (str(Path(args.out).with_suffix("")) + "_report.json"))
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i] 已写 {path}（{path.stat().st_size / 1e6:.1f} MB）")
    print(f"[i] 已写 {rep}")
    print(f"[i] 类别分布 {meta['class_counts']}")
    print(f"[i] 耗时 {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
