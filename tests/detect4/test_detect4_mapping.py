"""映射: TACO 60 类 -> 四大类, unknown 策略, 逐框记录与整图丢弃。"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.eval_detect4 import (
    COARSE_CLASSES,
    TACO_COARSE_FALLBACK,
    build_records,
    group_images,
    load_annotations,
    load_objects_csv,
    normalize_coarse,
    resolve_mapping,
)

REPO = Path(__file__).resolve().parents[2]
ANN_PATH = REPO / "data4" / "raw" / "taco" / "annotations.json"
needs_ann = pytest.mark.skipif(not ANN_PATH.is_file(), reason="TACO annotations.json 不在仓库中")


def _tiny_ann() -> dict:
    return {
        "images": [
            {"id": 0, "file_name": "batch_1/a.jpg", "width": 100, "height": 100},
            {"id": 1, "file_name": "batch_1/b.jpg", "width": 100, "height": 100},
        ],
        "categories": [{"id": 0, "name": "Unlabeled litter"}, {"id": 1, "name": "Battery"}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0, "bbox": [1, 2, 3, 4]},
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
        ],
    }


def test_fallback_table_covers_60_categories_with_valid_values():
    assert len(TACO_COARSE_FALLBACK) == 60
    assert set(TACO_COARSE_FALLBACK.values()) <= set(COARSE_CLASSES) | {"unknown"}
    assert TACO_COARSE_FALLBACK["Battery"] == "hazardous"
    assert TACO_COARSE_FALLBACK["Aerosol"] == "hazardous"
    assert TACO_COARSE_FALLBACK["Food waste"] == "kitchen"
    assert TACO_COARSE_FALLBACK["Cigarette"] == "residual"
    assert TACO_COARSE_FALLBACK["Unlabeled litter"] == "unknown"
    assert TACO_COARSE_FALLBACK["Other plastic"] == "unknown"


@needs_ann
def test_fallback_names_match_repository_annotations():
    names = [str(c["name"]) for c in load_annotations(ANN_PATH)["categories"]]
    assert len(names) == 60
    assert set(names) == set(TACO_COARSE_FALLBACK), "内嵌回退表必须覆盖 annotations.json 的全部 60 类"


def test_gbt_taxonomy_agrees_with_embedded_fallback():
    tx = pytest.importorskip("gbt.taxonomy")
    assert dict(tx.TACO_TO_COARSE4) == dict(TACO_COARSE_FALLBACK), (
        "内嵌回退表与 gbt.taxonomy.TACO_TO_COARSE4 不一致: 需同步 tools/eval_detect4.py")


def test_resolve_mapping_unknown_policies():
    mapping, source = resolve_mapping("residual")
    assert source in ("gbt.taxonomy", "embedded_fallback")
    assert set(mapping) == set(TACO_COARSE_FALLBACK)
    assert mapping["Unlabeled litter"] == "residual", "spec: Unlabeled litter 归 residual"
    assert mapping["Other plastic"] == "residual"
    dropped, _ = resolve_mapping("drop")
    assert dropped["Unlabeled litter"] is None
    assert dropped["Other plastic"] is None
    assert dropped["Battery"] == "hazardous"
    with pytest.raises(Exception):
        resolve_mapping("bogus-policy")


def test_normalize_coarse_accepts_keys_zh_ids_and_aliases():
    assert normalize_coarse("recyclable") == "recyclable"
    assert normalize_coarse("Hazardous") == "hazardous"
    assert normalize_coarse("可回收物") == "recyclable"
    assert normalize_coarse("厨余垃圾") == "kitchen"
    assert normalize_coarse("干垃圾") == "residual"
    assert normalize_coarse(0) == "recyclable"
    assert normalize_coarse(3) == "residual"
    assert normalize_coarse("other") == "residual"
    assert normalize_coarse("wet") == "kitchen"
    assert normalize_coarse("unknown") is None
    assert normalize_coarse("") is None
    assert normalize_coarse(None) is None
    assert normalize_coarse(9) is None


@needs_ann
def test_build_records_box_geometry_hand_checked():
    ann = load_annotations(ANN_PATH)
    mapping, _ = resolve_mapping("residual")
    records, stats = build_records(ann, mapping)
    assert stats["n_annotations"] == 4784
    assert stats["n_records"] == 4784, "residual 策略下全部 4784 框都应有归属"
    rec = next(r for r in records if r["ann_id"] == 1)
    assert rec["image_id"] == 0
    assert rec["cat_name"] == "Glass bottle"
    assert rec["coarse"] == "recyclable"
    # bbox [x=517, y=127, w=447, h=1322] -> xyxy (517, 127, 964, 1449)
    assert rec["box_xyxy"] == (517.0, 127.0, 964.0, 1449.0)


@needs_ann
def test_group_images_keeps_all_images_under_residual_policy():
    ann = load_annotations(ANN_PATH)
    mapping, _ = resolve_mapping("residual")
    records, _ = build_records(ann, mapping)
    items = group_images(records)
    assert len(items) == 1500
    assert sum(it["n_boxes"] for it in items) == 4784
    by_id = {it["image_id"]: it for it in items}
    assert by_id[0]["n_boxes"] == len(by_id[0]["boxes"]) > 0
    assert all(set(it["class_counts"]) == set(COARSE_CLASSES) for it in items)
    counts = {name: sum(it["class_counts"][name] for it in items) for name in COARSE_CLASSES}
    assert counts == {"recyclable": 1779, "hazardous": 12, "kitchen": 8, "residual": 2985}


def test_drop_policy_removes_images_without_mapped_boxes():
    ann = _tiny_ann()
    mapping, _ = resolve_mapping("drop")
    records, stats = build_records(ann, mapping)
    assert stats["n_records"] == 1
    assert stats["dropped_by_cat"] == {"Unlabeled litter": 1}
    items = group_images(records)
    assert [it["image_id"] for it in items] == [1], "整图无剩余框时必须丢弃该图"


def test_objects_csv_override_wins(tmp_dir):
    csv_path = tmp_dir / "taco_objects.csv"
    csv_path.write_text("ann_id,cat_name,coarse\n0,Unlabeled litter,recyclable\n", encoding="utf-8")
    override = load_objects_csv(csv_path)
    assert override == {0: "recyclable"}
    mapping, _ = resolve_mapping("drop")
    records, _ = build_records(_tiny_ann(), mapping, override)
    assert {r["ann_id"]: r["coarse"] for r in records} == {0: "recyclable", 1: "hazardous"}
    assert [it["image_id"] for it in group_images(records)] == [0, 1]


OBJECTS_CSV = REPO / "data4" / "splits" / "taco_objects.csv"


@pytest.mark.skipif(not OBJECTS_CSV.is_file(), reason="data-eng 的 taco_objects.csv 尚未生成")
def test_taco_objects_csv_coarse4_agrees_with_taxonomy():
    """与 data-eng 产物对账: 逐框清单的 coarse4 必须与冻结映射表逐条一致。"""
    import csv as _csv

    with OBJECTS_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(_csv.DictReader(fh))
    assert len(rows) == 4784
    assert "coarse4" in rows[0] and "cat_name" in rows[0]
    mismatched = [r for r in rows if r["coarse4"] != TACO_COARSE_FALLBACK.get(r["cat_name"])]
    assert mismatched == [], f"taco_objects.csv 与 gbt 映射分歧: {mismatched[:3]}"


def test_objects_csv_without_coarse_column_is_ignored(tmp_dir):
    csv_path = tmp_dir / "taco_objects.csv"
    csv_path.write_text("img_id,ann_id,x,y,width,height,area\n0,0,1,2,3,4,12\n", encoding="utf-8")
    assert load_objects_csv(csv_path) == {}
    assert load_objects_csv(tmp_dir / "missing.csv") == {}
