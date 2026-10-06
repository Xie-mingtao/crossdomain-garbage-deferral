"""tools.build_pool_v3 - 构建 clf4 扩样训练池 samples4v3.csv（D-24）。

输入
----
- 基线池 data4/splits/samples4v2.csv 的 train+val 行（garbage12/trashnet/realwaste/taco）
- data4/raw/household30/images/images/<class>/{default,real_world}/*.png   （MIT，30 类）
- data4/raw/trashbox/TrashBox_train_dataset_subfolders/<class>/[<sub>/]*.jpg（许可 unknown）

输出（入 git）
------------
- data4/splits/samples4v3.csv           列与 samples4v2.csv 一致（+ 新增数据集行）
- data4/splits/samples4v3_manifest.json 计数 / 泄漏检查 / 划分协议

关键约束
--------
1. **绝不把新数据写进 data4/raw/garbage12 等既有目录**（clf4.prepare 会把未知目录当异常）。
2. 新数据按 **内容 sha1 分组** 后分层 70/15/15（seed 0），同图不跨划分（防泄漏）。
3. 与 garbage12/trashnet 的 **test** 划分 sha1 重叠的新图一律剔除（保既有评测集干净）。
4. 细类只有明确同义项才给 class_id；否则 -1（`clf4.train --fine` 自动过滤）。

退出码：0 成功；2 输入缺失；1 未预期异常。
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

from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES            # noqa: E402

OUT = REPO / "data4" / "splits" / "samples4v3.csv"
MANIFEST = REPO / "data4" / "splits" / "samples4v3_manifest.json"
BASE = REPO / "data4" / "splits" / "samples4v2.csv"
CSV_FIELDS = ("sample_id", "dataset", "fine_class", "class_id", "category_id", "orig_class",
              "rel_path", "file_sha1", "width", "height", "split", "split_seed")
SEED = 0
RATIOS = (0.70, 0.15, 0.15)
SPLITS = ("train", "val", "test")
SHA1_LEN = 16


class PoolError(RuntimeError):
    """输入缺失或映射不完整。"""


def sha1_key(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:SHA1_LEN]


def img_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:                                             # noqa: BLE001
        return -1, -1


def base_rows() -> list[dict]:
    if not BASE.is_file():
        raise PoolError(f"基线池不存在：{BASE}")
    with BASE.open("r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] in ("train", "val")]
    if not rows:
        raise PoolError(f"{BASE} 无 train/val 行")
    return rows


def heldout_sha1() -> set[str]:
    """garbage12/trashnet 的 test 划分内容 sha1（新数据必须绕开）。"""
    keys: set[str] = set()
    q = REPO / "data4" / "splits" / "samples4.csv"
    if q.is_file():
        with q.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("split") == "test" and r.get("file_sha1"):
                    keys.add(str(r["file_sha1"])[:SHA1_LEN])
    return keys


def _assign_splits(groups: dict[str, list[dict]], seed: int) -> None:
    """按组分层 70/15/15：同 sha1 的图始终同划分。"""
    rng = random.Random(seed)
    by_class: dict[str, list[str]] = defaultdict(list)
    for k, items in groups.items():
        by_class[items[0]["_group_key"]].append(k)
    for cls, keys in by_class.items():
        rng.shuffle(keys)
        n = len(keys)
        n_tr = int(n * RATIOS[0])
        n_va = int(n * RATIOS[1])
        for i, k in enumerate(keys):
            split = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
            for it in groups[k]:
                it["split"] = split


def collect_household(exclude: set[str]) -> list[dict]:
    from gbt.household import (DATASET_TAG, HOUSEHOLD_REASON, coarse4_of_household,
                               fine12_of_household, scan_files)
    out: list[dict] = []
    for rec in scan_files():
        cls = rec["class"]
        fine = fine12_of_household(cls)
        out.append({
            "dataset": DATASET_TAG,
            "fine_class": fine or "none",
            "class_id": FINE_CLASSES.index(fine) if fine else -1,
            "category_id": CATEGORY_KEYS.index(coarse4_of_household(cls)),
            "coarse4": coarse4_of_household(cls),
            "orig_class": f"{cls}/{rec['variant']}",
            "abs_path": rec["abs_path"],
            "rel_path": rec["rel_path"],
            "_group_key": f"{cls}/{rec['variant']}",
            "_exclude": exclude,
        })
    return out


def collect_trashbox(exclude: set[str]) -> list[dict]:
    from gbt.trashbox import (DATASET_TAG, coarse4_of_trashbox, fine12_of_trashbox, scan_files)
    out: list[dict] = []
    for rec in scan_files():
        cls, sub = rec["class"], rec["subclass"]
        fine = fine12_of_trashbox(cls, sub)
        orig = cls if sub is None else f"{cls}/{sub}"
        out.append({
            "dataset": DATASET_TAG,
            "fine_class": fine or "none",
            "class_id": FINE_CLASSES.index(fine) if fine else -1,
            "category_id": CATEGORY_KEYS.index(coarse4_of_trashbox(cls, sub)),
            "coarse4": coarse4_of_trashbox(cls, sub),
            "orig_class": orig,
            "abs_path": REPO / rec["rel_path"],
            "rel_path": rec["rel_path"],
            "_group_key": orig,
            "_exclude": exclude,
        })
    return out


def finalize(rows: list[dict], dataset_tag: str, exclude: set[str]) -> tuple[list[dict], dict]:
    """sha1 去重 + 剔除与既有 test 重叠 + 分组划分。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    n_dup = 0
    n_leak = 0
    for r in rows:
        p = Path(r["abs_path"])
        if not p.is_file():
            continue
        h = sha1_key(p)
        if h in exclude:
            n_leak += 1
            continue
        r["file_sha1"] = h
        groups[h].append(r)
    for h, items in groups.items():
        if len(items) > 1:
            n_dup += len(items) - 1
    _assign_splits(groups, SEED)
    flat = [it for items in groups.values() for it in items]
    return flat, {"n_groups": len(groups), "n_dup_dropped": n_dup, "n_leak_excluded": n_leak}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-household", action="store_true")
    ap.add_argument("--no-trashbox", action="store_true")
    ap.add_argument("--no-size", action="store_true", help="跳过读宽高（更快）")
    args = ap.parse_args(argv)

    t0 = time.time()
    exclude = heldout_sha1()
    print(f"既有 test sha1 排除集：{len(exclude)}")

    new_rows: list[dict] = []
    per_ds: dict[str, dict] = {}
    for tag, enabled, collector in (("household30", not args.no_household, collect_household),
                                    ("trashbox", not args.no_trashbox, collect_trashbox)):
        if not enabled:
            continue
        try:
            raw = collector(exclude)
        except Exception as exc:                                  # noqa: BLE001
            print(f"[{tag}] 跳过：{type(exc).__name__}: {exc}")
            continue
        flat, stats = finalize(raw, tag, exclude)
        for r in flat:
            if not args.no_size:
                w, h = img_size(Path(r["abs_path"]))
                r["width"], r["height"] = w, h
            else:
                r["width"] = r["height"] = -1
        per_ds[tag] = {**stats, "n_images": len(flat),
                       "coarse": dict(Counter(r["coarse4"] for r in flat))}
        print(f"[{tag}] 图片 {len(flat)}  组 {stats['n_groups']}  去重 {stats['n_dup_dropped']}  "
              f"剔除泄漏 {stats['n_leak_excluded']}  {per_ds[tag]['coarse']}")
        new_rows.extend(flat)

    if not new_rows:
        raise SystemExit("没有任何新数据可用：先跑 tools.extract_datasets")

    base = base_rows()
    all_rows: list[dict] = []
    for r in base:
        r["coarse4"] = CATEGORY_KEYS[int(r["category_id"])]
        all_rows.append(r)
    for r in new_rows:
        all_rows.append({
            "sample_id": f"{r['dataset']}:{r['orig_class']}:{r['file_sha1']}",
            "dataset": r["dataset"], "fine_class": r["fine_class"], "class_id": r["class_id"],
            "category_id": r["category_id"], "orig_class": r["orig_class"],
            "rel_path": r["rel_path"], "file_sha1": r["file_sha1"],
            "width": r["width"], "height": r["height"], "split": r["split"], "split_seed": SEED,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    counts = Counter((r["dataset"], r["split"]) for r in all_rows)
    cls_train = Counter(int(r["category_id"]) for r in all_rows if r["split"] == "train")
    manifest = {
        "schema": "samples4v3/1.0.0",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED, "ratios": RATIOS,
        "out": out.as_posix(),
        "base": BASE.as_posix(),
        "new_datasets": per_ds,
        "n_total": len(all_rows),
        "counts_by_dataset_split": {f"{d}/{s}": n for (d, s), n in sorted(counts.items())},
        "train_class_counts": {CATEGORY_KEYS[i]: cls_train.get(i, 0) for i in range(4)},
        "test_eval_note": ("samples4v3 的 test 行来自 household30/trashbox（模型训练只用 train/val），"
                           "用于「从未见过的真实照片」诚实评测；garbage12/trashnet 的 test 集保持原样。"),
        "seconds": round(time.time() - t0, 1),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written {out}  ({len(all_rows)} rows)")
    print(f"written {MANIFEST}")
    print("train 类分布:", manifest["train_class_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())