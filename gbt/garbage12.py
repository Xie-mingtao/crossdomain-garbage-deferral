"""gbt.garbage12 - Kaggle Garbage Classification (12 细类) 清单读取层。

数据来源 (已联网核实, 2026-10-05):
    Kaggle mostafaabla/garbage-classification, "Garbage Classification (12 classes)", v1
    https://www.kaggle.com/datasets/mostafaabla/garbage-classification
    许可: Database: Open Database License (ODbL), Contents: (c) Original Authors

输入 (只读, 由 clf4.prepare 生成, 本模块绝不改写):
    data4/splits/samples4.csv   每图一行, 含 split (seed 固定 0)

输出 (本模块提供):
    list[Row]  -> 每行补齐 coarse4 / fine_zh / abs_path, 供后端、评测与训练消费

设计:
- 12 细类 -> 4 大类映射取自 gbt.taxonomy.FINE12_TO_COARSE4 (与冻结的 clf4.mapping 一致)。
- 未登记细类 -> 抛 Garbage12Error, 绝不猜。
- CSV 内的 category_id 必须与 taxonomy 推算的 coarse4 一致; 不一致时 record 到 anomalies。
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from gbt.taxonomy import (
    COARSE4, COARSE4_CATEGORY_ID, COARSE4_ZH, FINE12_TO_COARSE4, FINE12_ZH,
)

__all__ = [
    "REPO_ROOT", "SAMPLES_CSV", "RAW_ROOT", "SPLITS", "CSV_FIELDS", "ROW_FIELDS",
    "Row", "Garbage12Error", "load_rows", "summarize", "split_counts", "fine_counts",
    "coarse_counts", "iter_rows",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_CSV = REPO_ROOT / "data4" / "splits" / "samples4.csv"
RAW_ROOT = REPO_ROOT / "data4" / "raw" / "garbage12"
SPLITS = ("train", "val", "test")
CSV_FIELDS = (
    "sample_id", "dataset", "fine_class", "class_id", "category_id", "orig_class",
    "rel_path", "file_sha1", "width", "height", "split", "split_seed",
)
ROW_FIELDS = (
    "sample_id", "dataset", "fine_code", "fine_zh", "class_id", "category_id", "coarse4",
    "coarse4_zh", "orig_class", "rel_path", "abs_path", "exists", "file_sha1",
    "width", "height", "split", "split_seed",
)


class Garbage12Error(RuntimeError):
    """samples4.csv 不可消费 (缺列/未知细类/非法 split)。"""


@dataclass(frozen=True)
class Row:
    sample_id: str
    dataset: str
    fine_code: str
    fine_zh: str
    class_id: int
    category_id: int
    coarse4: str
    coarse4_zh: str
    orig_class: str
    rel_path: str
    abs_path: str
    exists: bool
    file_sha1: str
    width: int
    height: int
    split: str
    split_seed: int


def _int_or(value: object, default: int = -1) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def load_rows(csv_path: str | Path | None = None, check_exists: bool = False) -> list[Row]:
    """读取 samples4.csv, 补齐 coarse4 与中文名。

    check_exists=True 时逐行 os.path.isfile 检查 (15515 次 stat, 约 1-2 秒);
    默认关闭, 由调用方按需开启。
    """
    path = Path(csv_path) if csv_path is not None else SAMPLES_CSV
    if not path.is_file():
        raise Garbage12Error(f"samples4.csv 不存在: {path}")
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CSV_FIELDS if c not in (reader.fieldnames or ())]
        if missing:
            raise Garbage12Error(f"samples4.csv 缺列: {missing}")
        rows: list[Row] = []
        for lineno, raw in enumerate(reader, start=2):
            fine = (raw.get("fine_class") or "").strip()
            if fine not in FINE12_TO_COARSE4:
                raise Garbage12Error(f"第 {lineno} 行未知细类: {fine!r} (禁止猜测, 请更新 taxonomy)")
            split = (raw.get("split") or "").strip()
            if split not in SPLITS:
                raise Garbage12Error(f"第 {lineno} 行非法 split: {split!r}")
            coarse4 = FINE12_TO_COARSE4[fine]
            cat_id = _int_or(raw.get("category_id"))
            original = RAW_ROOT / (raw.get("rel_path") or "")
            rows.append(Row(
                sample_id=(raw.get("sample_id") or "").strip(),
                dataset=(raw.get("dataset") or "garbage12").strip(),
                fine_code=fine,
                fine_zh=FINE12_ZH[fine],
                class_id=_int_or(raw.get("class_id")),
                category_id=cat_id,
                coarse4=coarse4,
                coarse4_zh=COARSE4_ZH[coarse4],
                orig_class=(raw.get("orig_class") or "").strip(),
                rel_path=(raw.get("rel_path") or "").strip(),
                abs_path=str(original),
                exists=original.is_file() if check_exists else True,
                file_sha1=(raw.get("file_sha1") or "").strip(),
                width=_int_or(raw.get("width")),
                height=_int_or(raw.get("height")),
                split=split,
                split_seed=_int_or(raw.get("split_seed")),
            ))
    return rows


def iter_rows(csv_path: str | Path | None = None):
    """流式产出 (不用一次性载入 15515 行时使用)。"""
    yield from load_rows(csv_path)


def split_counts(rows) -> dict:
    return {s: sum(1 for r in rows if r.split == s) for s in SPLITS}


def fine_counts(rows) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[r.fine_code] = out.get(r.fine_code, 0) + 1
    return dict(sorted(out.items()))


def coarse_counts(rows) -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[r.coarse4] = out.get(r.coarse4, 0) + 1
    return {k: out.get(k, 0) for k in COARSE4}


def summarize(rows, anomalies: list | None = None) -> dict:
    """计数 + 一致性核对 (category_id vs taxonomy, 内容重复 vs 跨 split 泄漏)。"""
    anomalies = anomalies if anomalies is not None else []
    bad_cat = [r.sample_id for r in rows if r.category_id != COARSE4_CATEGORY_ID[r.coarse4]]
    if bad_cat:
        anomalies.append(
            f"category_id 与 taxonomy 不一致 {len(bad_cat)} 行, 例: {bad_cat[:3]} "
            "(clf4 映射或 taxonomy 被改过, 必须排查)"
        )
    by_hash: dict[str, list] = {}
    for r in rows:
        by_hash.setdefault(r.file_sha1, []).append(r)
    dup = {h: v for h, v in by_hash.items() if len(v) > 1}
    leak = {h: v for h, v in dup.items() if len({x.split for x in v}) > 1}
    cross = {h: v for h, v in dup.items() if len({x.fine_code for x in v}) > 1}
    if leak:
        anomalies.append(
            f"samples4.csv 存在跨 split 内容重复 {len(leak)} 组 (既有问题, 由 clf4.prepare 拥有; "
            "gbt 只读不改, 评测时必须按 sha1 去重或披露)"
        )
    splits = split_counts(rows)
    total = len(rows)
    return {
        "n_total": total,
        "n_per_split": splits,
        "ratio_per_split": {s: round(c / total, 4) if total else 0.0 for s, c in splits.items()},
        "n_per_fine": fine_counts(rows),
        "n_per_coarse4": coarse_counts(rows),
        "split_seed": sorted({r.split_seed for r in rows}),
        "duplicate_groups": len(dup),
        "cross_split_leakage_groups": len(leak),
        "cross_class_duplicate_groups": len(cross),
        "anomalies": anomalies,
    }


def row_dicts(rows) -> list[dict]:
    """给 DataFrame/JSON 用的字典列表。"""
    return [asdict(r) for r in rows]
