"""gbt.trashnet - TrashNet (6 类) 跨域评测清单与分层划分。

数据来源 (已联网核实, 2026-10-05):
    GitHub garythung/trashnet (MIT), https://github.com/garythung/trashnet
    数据集卡 https://huggingface.co/datasets/garythung/trashnet (license: mit)
    出处: Thung, G. & Yang, M. (2016). Classification of Trash for Recyclability Status.
          Stanford CS229 Project Report.
    官方计数 2527 张: glass 501 / paper 594 / cardboard 403 / plastic 482 / metal 410 / trash 137
    (与本机 data4/raw/trashnet 实测逐类一致)

输入:  data4/raw/trashnet/<cardboard|glass|metal|paper|plastic|trash>/*.jpg
输出:  data4/splits/samples_trashnet.csv
       列: sample_id,path,split,fine_code,coarse4

划分策略 (seed 固定 0):
- 按细类分层, 目标 70/15/15;
- **先按内容 sha1 分组**: 同一图片内容的副本整组进入同一个 split, 杜绝跨 split 泄漏
  (实测本数据集有 3 组同内容跨类副本: glass/metal、glass/plastic x2);
- 组内首个 (自然序最小) 文件名所在细类即该组的分层细类;
- 随机只在 rng(seed=0) 的组内洗牌阶段发生 -> 相同输入永远得到相同产物。

另附: 官方随仓发布的 one-indexed-files-notrash_*.txt 划分 (1768/328/431, 即 70/13/17),
     由 read_official_split() 读取, 供跨域评测做"官方口径"对照, 不写入本 CSV。
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from pathlib import Path

from gbt.taxonomy import COARSE4_ZH, TRASHNET_ORDER, TRASHNET_TO_COARSE4

__all__ = [
    "REPO_ROOT", "RAW_ROOT", "OUT_CSV", "SPLITS", "SEED", "RATIOS", "CSV_FIELDS",
    "OFFICIAL_LISTS", "TrashNetError", "scan_images", "plan_split", "build_rows",
    "write_csv", "read_official_split", "summarize", "main",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data4" / "raw" / "trashnet"
OUT_CSV = REPO_ROOT / "data4" / "splits" / "samples_trashnet.csv"
SPLITS = ("train", "val", "test")
SEED = 0
RATIOS = (0.70, 0.15, 0.15)
CSV_FIELDS = ("sample_id", "path", "split", "fine_code", "coarse4")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

OFFICIAL_LISTS = {
    "train": "one-indexed-files-notrash_train.txt",
    "val": "one-indexed-files-notrash_val.txt",
    "test": "one-indexed-files-notrash_test.txt",
}


class TrashNetError(RuntimeError):
    """输入缺失或非法。"""


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def sha1_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def scan_images(raw_root: str | Path | None = None) -> list[dict]:
    """扫描 6 个类目录, 返回 {fine_code, file_name, path, sha1, size} 列表 (自然序)。"""
    root = Path(raw_root) if raw_root is not None else RAW_ROOT
    if not root.is_dir():
        raise TrashNetError(f"TrashNet 目录不存在: {root}")
    out: list[dict] = []
    for fine in TRASHNET_ORDER:
        cdir = root / fine
        if not cdir.is_dir():
            raise TrashNetError(f"缺少类目录: {cdir}")
        files = [p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if not files:
            raise TrashNetError(f"类目录为空: {cdir}")
        for p in sorted(files, key=lambda x: _natural_key(x.name)):
            out.append({
                "fine_code": fine,
                "file_name": p.name,
                "path": f"data4/raw/trashnet/{fine}/{p.name}",
                "sha1": sha1_of_file(p),
                "size": p.stat().st_size,
            })
    return out


def _targets(n: int, ratios=RATIOS) -> dict:
    """n 个样本按比例分到 train/val/test, 余数给 test, 保证总和 = n。"""
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    n_test = n - n_train - n_val
    if n_test < 0:                      # 极端小类兜底
        n_train = max(0, n_train + n_test)
        n_test = n - n_train - n_val
    return {"train": n_train, "val": n_val, "test": n_test}


def plan_split(images: list[dict], seed: int = SEED, ratios=RATIOS) -> list[dict]:
    """分层 + 内容分组划分; 返回带 split 的行 (输入顺序不变)。"""
    groups: dict[str, list[dict]] = {}
    for img in images:
        groups.setdefault(img["sha1"], []).append(img)

    # 每组的分层细类 = 自然序最小的成员所在类
    by_fine: dict[str, list[list[dict]]] = {fine: [] for fine in TRASHNET_ORDER}
    for members in groups.values():
        members = sorted(members, key=lambda x: (_natural_key(x["file_name"]), x["path"]))
        primary = members[0]["fine_code"]
        if primary not in by_fine:
            raise TrashNetError(f"未知细类: {primary!r}")
        by_fine[primary].append(members)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for fine in TRASHNET_ORDER:
        gs = sorted(by_fine[fine], key=lambda g: _natural_key(g[0]["file_name"]))
        rng.shuffle(gs)
        n = sum(len(g) for g in gs)
        target = _targets(n, ratios)
        current = {s: 0 for s in SPLITS}
        for group in gs:
            # 剩余容量最大者优先; 全部超额时选缺口最小者
            best = max(SPLITS, key=lambda s: (target[s] - current[s], -SPLITS.index(s)))
            for member in group:
                assignment[member["sha1"] + "|" + member["path"]] = best
            current[best] += len(group)

    rows = []
    for img in images:
        key = img["sha1"] + "|" + img["path"]
        split = assignment[key]
        fine = img["fine_code"]
        rows.append({
            "sample_id": f"trashnet:{fine}:{img['sha1'][:10]}",
            "path": img["path"],
            "split": split,
            "fine_code": fine,
            "coarse4": TRASHNET_TO_COARSE4[fine],
        })
    return rows


def build_rows(raw_root: str | Path | None = None, seed: int = SEED) -> list[dict]:
    return plan_split(scan_images(raw_root), seed=seed)


def write_csv(rows: list[dict], out_path: str | Path | None = None) -> Path:
    out = Path(out_path) if out_path is not None else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (r["fine_code"], _natural_key(Path(r["path"]).name)))
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for row in ordered:
            writer.writerow({k: row[k] for k in CSV_FIELDS})
    return out


def load_rows(csv_path: str | Path | None = None) -> list[dict]:
    """读回 samples_trashnet.csv (校验列齐全)。"""
    path = Path(csv_path) if csv_path is not None else OUT_CSV
    if not path.is_file():
        raise TrashNetError(f"清单不存在: {path}")
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CSV_FIELDS if c not in (reader.fieldnames or ())]
        if missing:
            raise TrashNetError(f"清单缺列: {missing}")
        return [dict(r) for r in reader]


def read_official_split(raw_root: str | Path | None = None) -> dict:
    """官方随仓划分 (1768/328/431) -> {file_name: split}; 用于跨域对照。"""
    root = Path(raw_root) if raw_root is not None else RAW_ROOT
    out: dict[str, str] = {}
    for split, name in OFFICIAL_LISTS.items():
        path = root / name
        if not path.is_file():
            raise TrashNetError(f"缺少官方划分文件: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out[line.split()[0]] = split
    return out


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    per_split: dict[str, int] = {s: 0 for s in SPLITS}
    per_fine: dict[str, int] = {}
    per_fine_split: dict[str, dict] = {}
    for r in rows:
        per_split[r["split"]] = per_split.get(r["split"], 0) + 1
        per_fine[r["fine_code"]] = per_fine.get(r["fine_code"], 0) + 1
        per_fine_split.setdefault(r["fine_code"], {s: 0 for s in SPLITS})[r["split"]] += 1
    return {
        "n_total": total,
        "n_per_split": per_split,
        "ratio_per_split": {s: round(c / total, 4) for s, c in per_split.items()},
        "n_per_fine": dict(sorted(per_fine.items())),
        "n_per_fine_split": {k: per_fine_split[k] for k in sorted(per_fine_split)},
        "n_per_coarse4": {
            key: sum(1 for r in rows if r["coarse4"] == key)
            for key in sorted({r["coarse4"] for r in rows})
        },
        "coarse4_zh": {k: COARSE4_ZH[k] for k in sorted({r["coarse4"] for r in rows})},
    }


def main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="构建 TrashNet 70/15/15 分层清单")
    parser.add_argument("--raw", default=str(RAW_ROOT))
    parser.add_argument("--out", default=str(OUT_CSV))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    rows = build_rows(args.raw, seed=args.seed)
    out = write_csv(rows, args.out)
    print(f"written {out} ({len(rows)} rows)")
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
