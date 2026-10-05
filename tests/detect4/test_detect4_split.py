"""划分: 按图 80/20, seed 0, 可复现, 无重叠, T13 落盘可回读。"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tools.eval_detect4 import (
    build_records,
    filter_existing,
    group_images,
    load_annotations,
    make_split,
    read_split_csv,
    resolve_mapping,
    subset,
    write_split_csv,
)

REPO = Path(__file__).resolve().parents[2]
ANN_PATH = REPO / "data4" / "raw" / "taco" / "annotations.json"
RAW = REPO / "data4" / "raw" / "taco"
needs_ann = pytest.mark.skipif(not ANN_PATH.is_file(), reason="TACO annotations.json 不在仓库中")


def test_make_split_is_deterministic_and_disjoint():
    ids = list(range(100))
    first = make_split(ids, 0.2, 0)
    second = make_split(ids, 0.2, 0)
    assert first == second, "同 seed 必须完全可复现"
    assert set(first["train"]) & set(first["val"]) == set()
    assert sorted(first["train"] + first["val"]) == sorted(ids)
    assert len(first["val"]) == 20
    assert len(first["train"]) == 80


def test_make_split_seed_changes_partition():
    assert make_split(range(50), 0.2, 0) != make_split(range(50), 0.2, 1)


def test_make_split_ratio_edges():
    assert make_split([], 0.2, 0) == {"train": [], "val": []}
    assert make_split([7], 0.2, 0) == {"train": [7], "val": []}
    split = make_split([3, 1, 2], 0.5, 0)
    assert set(split["train"]) | set(split["val"]) == {1, 2, 3}
    assert len(split["val"]) == 2 and len(split["train"]) == 1
    # 输入顺序不影响结果 (先排序再洗牌)
    assert make_split([3, 1, 2], 0.5, 0) == make_split([1, 2, 3], 0.5, 0)


def _items(n: int) -> list[dict]:
    return [{
        "image_id": i, "file_name": f"batch_1/{i:06d}.jpg", "width": 100, "height": 100,
        "boxes": [(0.0, 0.0, 10.0, 10.0)], "labels": [1], "coarse_names": ["recyclable"],
        "class_counts": {"recyclable": 1, "hazardous": 0, "kitchen": 0, "residual": 0},
        "n_boxes": 1,
    } for i in range(n)]


def test_split_csv_roundtrip(tmp_dir):
    items = _items(10)
    split = make_split([it["image_id"] for it in items], 0.2, 0)
    path = write_split_csv(tmp_dir / "T13_detect4_split.csv", items, split)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10
    assert {r["split"] for r in rows} == {"train", "val"}
    assert sum(1 for r in rows if r["split"] == "val") == 2
    assert all(int(r["n_boxes"]) == 1 and int(r["n_recyclable"]) == 1 for r in rows)
    back = read_split_csv(path)
    assert back == split
    subset_items = subset(items, back["val"])
    assert [it["image_id"] for it in subset_items] == back["val"]


@needs_ann
def test_real_taco_split_by_image_no_overlap():
    ann = load_annotations(ANN_PATH)
    mapping, _ = resolve_mapping("residual")
    records, _ = build_records(ann, mapping)
    items, missing = filter_existing(group_images(records), RAW)
    assert missing == [], "仓库内 1500 张图都应存在"
    split = make_split([it["image_id"] for it in items], 0.2, 0)
    assert len(items) == 1500
    assert len(split["val"]) == 300 and len(split["train"]) == 1200
    assert set(split["train"]) & set(split["val"]) == set()
    val_items = subset(items, split["val"])
    assert sum(it["n_boxes"] for it in val_items) > 0
    # hazardous/kitchen 在 TACO 中样本极少, 划分后可能只有个位数框: 记录但不设阈值
    assert sum(it["class_counts"]["hazardous"] for it in items) == 12
    assert sum(it["class_counts"]["kitchen"] for it in items) == 8


def test_images_without_mapped_boxes_never_enter_split():
    ann = {
        "images": [{"id": 0, "file_name": "batch_1/a.jpg", "width": 10, "height": 10},
                   {"id": 1, "file_name": "batch_1/b.jpg", "width": 10, "height": 10}],
        "categories": [{"id": 0, "name": "Unlabeled litter"}],
        "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "bbox": [0, 0, 5, 5]}],
    }
    mapping = {"Unlabeled litter": None}
    records, _ = build_records(ann, mapping)
    items = group_images(records)
    assert items == []
    assert make_split([it["image_id"] for it in items], 0.2, 0) == {"train": [], "val": []}
