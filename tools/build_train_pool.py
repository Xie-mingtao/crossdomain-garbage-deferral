"""tools/build_train_pool - 构造"混合真实照片"训练池 + RealWaste 独立评测集（D-21）。

问题（2026-10-06 实测）
----------------------
现有四分类/细类模型只在 Kaggle garbage12（影棚单物体照）微调。在 4752 张 RealWaste
**真实生活照**上：平衡准确率 0.3935、kitchen 召回 0.137、residual 召回 0.071
（见 artifacts/clf4/tables/T20_open_set_realwaste_all.json）。也就是说：只要不是训练集
里那种"干净背景的单物体照"，模型基本只会答"可回收物"。这正是用户反馈的
"不锈钢盆识别不出来"的根因。

修法（治本，而非只调阈值）
------------------------
把**真实照片**并入训练池，并给出一个**干净的留出测试集**用于诚实评测。

本工具定义 clf4 产品线的独立协议（**不改动论文主线的 data/splits/samples.csv**）
--------------------------------------------------------------------------------
1. ``RealWaste`` 全 4752 张：按内容 sha1 分组（防同图跨划分泄漏）→ 按 9 个原始类
   分层 → 70/15/15 划 train/val/test（seed 固定 0）；
2. 训练池 ``samples4r.csv`` = garbage12 train+val + trashnet train+val
   + RealWaste train+val；
3. 诚实评测集 ``samples_realwaste_split.csv`` 的 ``split=test`` 部分
   （约 713 张，9 类全覆盖，**绝不进入训练池**，构建后按 sha1 复验）。

产物
----
- ``data4/splits/samples4r.csv``            训练池（列与 samples4.csv 兼容）
- ``data4/splits/samples_realwaste_split.csv``  RealWaste 9 类 70/15/15 划分（含 test）
- ``data4/splits/samples4r_manifest.json``  来源计数 / 排除统计 / 评测协议声明

用法
----
    python -m tools.build_train_pool
    python -m tools.build_train_pool --no-trashnet

退出码：0 成功；2 输入缺失。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT_CSV = REPO / "data4" / "splits" / "samples4r.csv"
OUT_RW = REPO / "data4" / "splits" / "samples_realwaste_split.csv"
OUT_MANIFEST = REPO / "data4" / "splits" / "samples4r_manifest.json"
TACO_CSV = REPO / "data4" / "splits" / "samples_taco.csv"
CSV_FIELDS = ("sample_id", "dataset", "fine_class", "class_id", "category_id", "orig_class",
              "rel_path", "file_sha1", "width", "height", "split", "split_seed")
RW_FIELDS = ("sample_id", "dataset", "fine_class", "class_id", "category_id", "coarse4",
             "orig_class", "rel_path", "file_sha1", "split", "split_seed")
SHA1_LEN = 16
SEED = 0
RATIOS = (0.70, 0.15, 0.15)
SPLITS = ("train", "val", "test")

# RealWaste 目录名 -> 12 细类（glass 无细分，统一 white-glass；见 docstring 说明）
RW_FINE = {
    "Cardboard": "cardboard", "Paper": "paper", "Plastic": "plastic", "Metal": "metal",
    "Glass": "white-glass", "Textile Trash": "clothes", "Food Organics": "biological",
    "Vegetation": "biological", "Miscellaneous Trash": "trash",
}


def sha1_key(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:SHA1_LEN]


def _rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def garbage_test_keys() -> set:
    """garbage12 / trashnet 的 **test** 划分内容 sha1 前缀（训练池必须绕开）。"""
    keys: set = set()
    q = REPO / "data4" / "splits" / "samples4.csv"
    if q.is_file():
        for r in _rows(q):
            if r.get("split") == "test" and r.get("file_sha1"):
                keys.add(str(r["file_sha1"])[:SHA1_LEN])
    t = REPO / "data4" / "splits" / "samples_trashnet.csv"
    if t.is_file():
        for r in _rows(t):
            if r.get("split") == "test":
                fp = REPO / r["path"]
                if fp.is_file():
                    keys.add(sha1_key(fp))
    return keys


# --------------------------------------------------------------- RealWaste 划分
def scan_realwaste() -> list[dict]:
    from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES
    from gbt.realwaste import RAW_ROOT, coarse4_of_realwaste
    cid = {k: i for i, k in enumerate(CATEGORY_KEYS)}
    out = []
    for cls_dir in sorted(RAW_ROOT.iterdir()):
        if not cls_dir.is_dir():
            continue
        coarse = coarse4_of_realwaste(cls_dir.name)
        fine = RW_FINE[cls_dir.name]
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            key = sha1_key(f)
            out.append({
                "sample_id": f"realwaste:{cls_dir.name}:{key[:10]}", "dataset": "realwaste",
                "fine_class": fine, "class_id": FINE_CLASSES.index(fine),
                "category_id": cid[coarse], "coarse4": coarse, "orig_class": cls_dir.name,
                "rel_path": f.relative_to(REPO).as_posix(), "file_sha1": key,
                "split": None, "split_seed": str(SEED),
            })
    return out


def plan_realwaste_split(rows: list[dict]) -> dict:
    """按内容 sha1 分组 + 按原始类分层 + 70/15/15（seed 固定）。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["file_sha1"]].append(r)
    by_class: dict[str, list[str]] = defaultdict(list)
    for key, items in groups.items():
        by_class[items[0]["orig_class"]].append(key)
    rng = random.Random(SEED)
    counts = Counter()
    for cls in sorted(by_class):
        keys = sorted(by_class[cls])
        rng.shuffle(keys)
        n = len(keys)
        n_train = int(round(n * RATIOS[0]))
        n_val = int(round(n * RATIOS[1]))
        for i, k in enumerate(keys):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            for r in groups[k]:
                r["split"] = split
                counts[split] += 1
    return {"groups": len(groups), "counts": dict(counts)}


# --------------------------------------------------------------- 训练池来源
def collect_garbage12() -> list[dict]:
    path = REPO / "data4" / "splits" / "samples4.csv"
    out = []
    for r in _rows(path):
        if r["split"] not in ("train", "val"):
            continue
        out.append({
            "sample_id": r["sample_id"], "dataset": "garbage12",
            "fine_class": r["fine_class"], "class_id": int(r["class_id"]),
            "category_id": int(r["category_id"]), "orig_class": r["orig_class"],
            "rel_path": f"data4/raw/garbage12/{r['rel_path']}",
            "file_sha1": str(r.get("file_sha1") or "")[:SHA1_LEN],
            "width": r.get("width", ""), "height": r.get("height", ""),
            "split": r["split"], "split_seed": r.get("split_seed", "0"),
        })
    return out


def collect_trashnet() -> list[dict]:
    from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES
    path = REPO / "data4" / "splits" / "samples_trashnet.csv"
    cid = {k: i for i, k in enumerate(CATEGORY_KEYS)}
    out = []
    for r in _rows(path):
        if r["split"] not in ("train", "val"):
            continue
        fp = REPO / r["path"]
        if not fp.is_file():
            continue
        fc = r["fine_code"]
        out.append({
            "sample_id": r["sample_id"], "dataset": "trashnet", "fine_class": fc,
            "class_id": (FINE_CLASSES.index(fc) if fc in FINE_CLASSES else -1),
            "category_id": cid[r["coarse4"]], "orig_class": fc,
            "rel_path": r["path"].replace("\\", "/"),
            "file_sha1": sha1_key(fp), "width": "", "height": "",
            "split": r["split"], "split_seed": "0",
        })
    return out


def collect_taco() -> list[dict]:
    """TACO 派生 crop（真实场景垃圾照）；由 tools/build_taco_clf_pool.py 生成。

    coarse4 与细类映射在生成阶段已冻结（gbt.taxonomy + build_taco_clf_pool 的
    TACO_FINE 表），这里只做格式对齐与存在性过滤，不做二次类别判定。
    """
    if not TACO_CSV.is_file():
        return []
    out = []
    for r in _rows(TACO_CSV):
        if r["split"] not in ("train", "val"):
            continue
        if not (REPO / r["rel_path"]).is_file():
            continue
        row = {k: r.get(k, "") for k in CSV_FIELDS}
        # 来自 CSV 的两个标签列必须还原为 int：否则 manifest 的类分布统计会漏掉
        # 整批 TACO（字符串 == int 恒 False），2026-10-06 实测踩到
        row["category_id"] = int(r["category_id"])
        row["class_id"] = int(r["class_id"])
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构造混合真实照片训练池 + RealWaste 独立评测集")
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--no-trashnet", action="store_true")
    ap.add_argument("--no-realwaste", action="store_true")
    ap.add_argument("--taco", action="store_true",
                    help="并入 TACO 真实场景 crop（需先跑 tools.build_taco_clf_pool）")
    args = ap.parse_args(argv)

    t0 = time.time()
    rw = [] if args.no_realwaste else scan_realwaste()
    if not rw:
        print("[X] 未扫描到 RealWaste 图片", file=sys.stderr)
        return 2
    rw_info = plan_realwaste_split(rw)

    # RealWaste 划分清单（含 test，独立于论文主线）
    OUT_RW.parent.mkdir(parents=True, exist_ok=True)
    with OUT_RW.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=RW_FIELDS)
        wr.writeheader()
        for r in rw:
            wr.writerow({k: r.get(k, "") for k in RW_FIELDS})

    pool = collect_garbage12()
    n_g12 = len(pool)
    if not args.no_trashnet:
        pool += collect_trashnet()
    n_tn = len(pool) - n_g12
    rw_pool = [r for r in rw if r["split"] in ("train", "val")]
    rw_test = [r for r in rw if r["split"] == "test"]
    pool += [{k: r.get(k, "") for k in CSV_FIELDS} for r in rw_pool]
    n_taco = 0
    if args.taco:
        taco_pool = collect_taco()
        n_taco = len(taco_pool)
        pool += taco_pool

    # 只绕开 garbage12/trashnet 的 test 划分（RealWaste 的 train/val 本就允许训练）
    gt = set() if args.no_trashnet else garbage_test_keys()
    before = len(pool)
    leak = [r for r in pool if str(r.get("file_sha1") or "")[:SHA1_LEN] in gt]
    pool = [r for r in pool if str(r.get("file_sha1") or "")[:SHA1_LEN] not in gt]

    seen, kept = set(), []
    for r in pool:
        k = str(r.get("file_sha1") or r.get("sample_id"))
        if k in seen:
            continue
        seen.add(k)
        kept.append(r)
    pool = kept
    dedup = before - len(leak) - len(pool)

    # 硬校验：评测集（RealWaste test）与训练池无内容重叠
    pool_keys = {str(r.get("file_sha1")) for r in pool}
    test_keys = {r["file_sha1"] for r in rw_test}
    overlap = pool_keys & test_keys

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out          # --out 给相对路径时也要能 relative_to(REPO)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for r in pool:
            wr.writerow({k: r.get(k, "") for k in CSV_FIELDS})

    split_counts = Counter(r["split"] for r in pool)
    src_counts = Counter(r["dataset"] for r in pool)
    manifest = {
        "schema": "samples4r/2.0.0", "seed": SEED,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out": out.relative_to(REPO).as_posix(),
        "realwaste_split_csv": OUT_RW.relative_to(REPO).as_posix(),
        "n_total": len(pool), "n_before_filter": before,
        "n_garbage_test_overlap_excluded": len(leak), "n_dup_dropped": dedup,
        "n_taco": n_taco,
        "sources": dict(src_counts), "splits": dict(split_counts),
        "train_class_counts": {str(c): sum(1 for r in pool
                                           if r["category_id"] == c and r["split"] == "train")
                               for c in range(4)},
        "realwaste_split": rw_info,
        "realwaste_test_n": len(rw_test),
        "eval_overlap_check": ("PASS(0)" if not overlap else f"FAIL({len(overlap)})"),
        "eval_protocol": (
            "诚实评测集 = samples_realwaste_split.csv 中 split=test 的 RealWaste 图片"
            "（9 类全覆盖、约 713 张，内容 sha1 与训练池零重叠，构建时已复验）；"
            "另有 garbage12 test / trashnet test 作为同源对照。论文主线的 "
            "data/splits/samples.csv 未被本工具改动，其 2600 张 RealWaste 语义保持原样。"),
        "fine_merge_note": ("RealWaste Glass -> white-glass；Food Organics/Vegetation -> biological；"
                            "Textile Trash -> clothes；Miscellaneous Trash -> trash。"),
        "realwaste_license": "CC BY 4.0（须署名，见 gbt/realwaste.py 的引用）",
    }
    # 清单跟随输出文件名（samples4r.csv -> samples4r_manifest.json，与历史一致）
    manifest_path = out.with_name(out.stem + "_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")

    print(f"[i] RealWaste 划分 {rw_info}")
    print(f"[i] 训练池 {out}  n={len(pool)}  splits={dict(split_counts)}")
    print(f"[i] 来源 {dict(src_counts)}")
    print(f"[i] 训练类分布 {manifest['train_class_counts']}")
    print(f"[i] 排除：garbage/trashnet test 重叠 {len(leak)}；池内重复 {dedup}")
    print(f"[i] 评测集重叠校验：{manifest['eval_overlap_check']}（test n={len(rw_test)}）")
    print(f"[i] 已写 {OUT_RW.relative_to(REPO)} 与 {manifest_path.relative_to(REPO)}")
    print(f"[i] 耗时 {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
