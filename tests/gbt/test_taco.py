"""tests/gbt/test_taco.py - TACO 解析计数/bbox 合理性/多目标分布/报告产物。"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from gbt import taco as TA
from gbt.taxonomy import COARSE4_ALL, TACO_TO_COARSE4

REPO = Path(TA.__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def coco():
    return TA.load_coco()


@pytest.fixture(scope="module")
def objects(coco):
    return TA.build_objects(coco)


@pytest.fixture(scope="module")
def images(coco, objects):
    return TA.build_images(coco, objects)


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


# ---------------------------------------------------------------- 与 annotations.json 对齐
def test_coco_baseline_counts(coco):
    assert len(coco["images"]) == 1500
    assert len(coco["annotations"]) == 4784
    assert len(coco["categories"]) == 60
    assert {c["id"] for c in coco["categories"]} == set(range(60))
    supers = {c["supercategory"] for c in coco["categories"]}
    assert len(supers) == 28, "论文声明 60 categories / 28 supercategories"


def test_every_image_file_exists_on_disk(coco):
    missing = [im["file_name"] for im in coco["images"] if not (TA.RAW_ROOT / im["file_name"]).is_file()]
    assert missing == []


def test_objects_csv_matches_annotations_json(objects):
    rows = _read_csv(TA.OBJECTS_CSV)
    assert len(rows) == len(objects) == 4784
    with open(TA.OBJECTS_CSV, "r", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh)) == list(TA.OBJECT_FIELDS)
    assert rows[0].keys() == set(TA.OBJECT_FIELDS)
    per_cat_csv = Counter(int(r["cat_id"]) for r in rows)
    per_cat_json = Counter(int(a["cat_id"]) for a in objects)
    assert per_cat_csv == per_cat_json
    per_file_csv = Counter(r["file_name"] for r in rows)
    per_file_json = Counter(r["file_name"] for r in objects)
    assert per_file_csv == per_file_json


def test_objects_coarse4_and_bbox_are_valid(coco, objects):
    """bbox 允许 <=2px 的左/上越界 (多边形取整), 但不允许尺寸非正或右下越界。"""
    img_by_name = {im["file_name"]: im for im in coco["images"]}
    out_of_bounds = []
    for row in objects:
        assert row["coarse4"] in COARSE4_ALL
        assert row["coarse4"] == TACO_TO_COARSE4[row["cat_name"]]
        x, y, w, h = (float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        im = img_by_name[row["file_name"]]
        assert w > 0 and h > 0
        assert x >= -2.0 and y >= -2.0
        assert x + w <= im["width"] + 1e-6
        assert y + h <= im["height"] + 1e-6
        if x < 0 or y < 0:
            out_of_bounds.append(row)
    assert len(out_of_bounds) == 7, "越界数量变化 -> 需同步 mapping_report4_taco.md §4.2"


def test_clamp_bbox_helper_fixes_the_known_outliers():
    assert TA.clamp_bbox(-1.0, -1.3167, 100.0, 50.0, 200, 100) == (0.0, 0.0, 100.0, 50.0)
    assert TA.clamp_bbox(10.0, 20.0, 500.0, 500.0, 200, 100) == (10.0, 20.0, 190.0, 80.0)


def test_images_csv_consistent(coco, images, objects):
    rows = _read_csv(TA.IMAGES_CSV)
    assert len(rows) == len(images) == 1500
    with open(TA.IMAGES_CSV, "r", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh)) == list(TA.IMAGE_FIELDS)
    assert sum(int(r["n_objects"]) for r in rows) == len(objects) == 4784
    per_file = Counter(r["file_name"] for r in objects)
    coarse_by_file: dict[str, set] = defaultdict(set)
    for o in objects:
        coarse_by_file[o["file_name"]].add(o["coarse4"])
    for row in rows:
        assert int(row["n_objects"]) == per_file.get(row["file_name"], 0)
        assert row["coarse4_set"] == "|".join(
            k for k in COARSE4_ALL if k in coarse_by_file[row["file_name"]])


# ---------------------------------------------------------------- 多目标 (本数据集的核心)
def test_multi_object_distribution(images):
    counts = Counter(int(r["n_objects"]) for r in images)
    assert counts[1] == 610
    multi = sum(n for k, n in counts.items() if k >= 2)
    assert multi == 890
    assert max(counts) == 90
    assert len([r for r in images if int(r["n_objects"]) > 1]) == 890
    # 多标签 (跨 coarse4) 图像必须存在, 这是"一张图多个垃圾"的证据
    multi_label = [r for r in images if len(r["coarse4_set"].split("|")) > 1]
    assert len(multi_label) > 500


# ---------------------------------------------------------------- 数据质量
def test_duplicate_annotation_ids_are_reported(coco):
    ids = Counter(int(a["id"]) for a in coco["annotations"])
    dups = sorted(i for i, n in ids.items() if n > 1)
    assert len(coco["annotations"]) == 4784
    assert len(ids) == 4782
    assert dups == [309, 4040]


def test_cross_check_meta_df_is_identical_and_flags_dups(coco, objects):
    cross = TA.cross_check_meta(coco, None, objects)
    assert cross["meta_rows"] == 4784
    assert cross["records_multiset_identical"] is True
    assert cross["bbox_mismatch_count"] == 0
    assert cross["cat_name_mismatch"] == 0
    assert cross["image_size_mismatch"] == 0
    assert cross["duplicate_ann_ids_json"] == [309, 4040]
    assert cross["duplicate_ann_ids_meta"] == [309, 4040]


def test_unresolved_categories_have_a_home_in_the_report(coco, objects):
    rows = _read_csv(TA.OBJECTS_CSV)
    unknown_cats = {r["cat_name"] for r in rows if r["coarse4"] == "unknown"}
    assert unknown_cats == {"Other plastic", "Unlabeled litter"}
    content = TA.REPORT_MD.read_text(encoding="utf-8")
    for name in unknown_cats:
        assert name in content


# ---------------------------------------------------------------- 报告产物
def test_mapping_report_exists_with_required_sections(objects, images):
    content = TA.REPORT_MD.read_text(encoding="utf-8")
    assert content.startswith("# TACO 第三数据集映射报告")
    for section in ("## 1. 数据概览", "## 2. 类别计数与四分类映射", "## 3. 多目标分布",
                    "## 4. 与 meta_df.csv 的交叉核对", "### 4.1 数据质量",
                    "### 4.2 数据质量", "## 5. 与 garbage12 / TrashNet 的口径差异"):
        assert section in content
    assert "无 coarse4 归属的类别" in content
    assert "CC BY 4.0" in content
    assert "zenodo" in content.lower()
    # 60 行类别表 (id 0..59)
    for cat in ("Aluminium foil", "Battery", "Other plastic", "Unlabeled litter", "Cigarette"):
        assert cat in content


def test_build_all_is_reproducible():
    """整链路重建必须逐字节一致。

    这里不用 pytest 的 tmp_path 夹具: 仓库 pytest.ini 把 basetemp 固定为 .pytest_tmp,
    多人/多进程同时跑 pytest 时会互相清理而报 FileExistsError (本仓已知问题)。
    """
    import tempfile

    base = REPO / ".tmp"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base), prefix="gbt_taco_") as tmp:
        tmp_path = Path(tmp)
        summary = TA.build_all(tmp_path)
        assert Path(summary["objects_csv"]).is_file()
        assert Path(summary["images_csv"]).is_file()
        assert Path(summary["report_md"]).is_file()
        assert (tmp_path / "taco_objects.csv").read_bytes() == TA.OBJECTS_CSV.read_bytes()
        assert (tmp_path / "taco_images.csv").read_bytes() == TA.IMAGES_CSV.read_bytes()
        assert (tmp_path / "mapping_report4_taco.md").read_text(encoding="utf-8") == \
            TA.REPORT_MD.read_text(encoding="utf-8")
