"""tests/gbt/test_taxonomy.py - 冻结映射: 覆盖完备、互斥、与 clf4 口径一致。"""

from __future__ import annotations

import json

import pytest

from gbt import taxonomy as T


def _annotations_path():
    from pathlib import Path
    return Path(T.__file__).resolve().parents[1] / "data4" / "raw" / "taco" / "annotations.json"


# ---------------------------------------------------------------- 四大类
def test_coarse4_canonical_order_and_unknown():
    assert T.COARSE4 == ("recyclable", "hazardous", "kitchen", "residual")
    assert T.COARSE4_ALL == ("recyclable", "hazardous", "kitchen", "residual", "unknown")
    assert list(T.COARSE4_CATEGORY_ID.values()) == [0, 1, 2, 3]
    # 概率字典键序冻结 (documented contract)
    assert tuple(T.COARSE4_CATEGORY_ID) == T.COARSE4


def test_colors_are_the_frozen_semantic_tokens():
    assert T.COARSE4_COLORS["recyclable"] == "#2563EB"
    assert T.COARSE4_COLORS["hazardous"] == "#DC2626"
    assert T.COARSE4_COLORS["kitchen"] == "#16A34A"
    assert T.COARSE4_COLORS["residual"] == "#6E7A93"
    assert T.COARSE4_COLORS["unknown"] == "#6E7A93"


def test_other_is_only_an_input_alias():
    assert T.normalize_coarse4("other") == "residual"
    assert T.normalize_coarse4("other-waste") == "residual"
    assert T.normalize_coarse4("RESIDUAL") == "residual"
    assert T.normalize_coarse4("unresolved") == "unknown"
    assert T.normalize_coarse4("garbage") == "unknown"
    assert T.normalize_coarse4(None) == "unknown"
    assert "other" not in T.COARSE4


def test_zh_en_names_and_guidance_complete():
    for key in T.COARSE4_ALL:
        assert T.COARSE4_ZH[key].strip()
        assert T.COARSE4_EN[key].strip()
        g = T.guidance_for(key)
        assert g["title_zh"].strip()
        assert len(g["steps_zh"]) == 3
        assert all(s.strip() for s in g["steps_zh"])
        assert g["bin_color_zh"].strip()
        assert g["color"] == T.COARSE4_COLORS[key]


def test_gbt_reference_is_sourced_and_not_fabricated():
    meta = T.GB_STANDARD_META
    assert meta["standard_no"] == "GB/T 19095-2019"
    assert meta["issued"] == "2019-10-18"
    assert meta["effective"] == "2019-12-01"
    assert "19095-2008" in meta["replaces"]
    assert meta["verified_on"]
    assert meta["source_url"].startswith("https://openstd.samr.gov.cn")
    assert "Residual Waste" in T.GB_REFERENCE_ZH
    assert "PANTONE" in T.GB_REFERENCE_ZH


def test_self_check_runs_and_tables_are_keyed_consistently():
    T.assert_taxonomy_complete()
    assert set(T.COARSE4_ZH) == set(T.COARSE4_ALL)
    assert set(T.GB_STANDARD_COLORS) == set(T.COARSE4)


# ---------------------------------------------------------------- garbage12
def test_fine12_covers_all_and_is_mutually_exclusive():
    assert len(T.FINE12_ORDER) == 12
    assert set(T.FINE12_TO_COARSE4) == set(T.FINE12_ORDER)
    for fine, key in T.FINE12_TO_COARSE4.items():
        assert key in T.COARSE4
        assert T.FINE12_ZH[fine].strip()
    # 互斥: 一个细类只能有一个大类 -> dict 天然满足; 反向分组数之和 = 12
    assert sum(1 for k in T.FINE12_TO_COARSE4.values()) == 12


def test_fine12_matches_frozen_clf4_mapping():
    """gbt 与 clf4 (训练队列依赖的冻结映射) 必须逐条一致。"""
    from clf4 import mapping as M

    M.assert_mapping_complete()
    assert tuple(T.FINE12_ORDER) == tuple(M.FINE_CLASSES)
    assert tuple(T.COARSE4) == tuple(M.CATEGORY_KEYS)
    for fine in M.FINE_CLASSES:
        assert T.FINE12_TO_COARSE4[fine] == M.CATEGORY_KEYS[M.FINE_TO_CATEGORY[fine]]
        assert T.FINE12_ZH[fine] == M.FINE_CLASS_ZH[fine]
        assert T.COARSE4_CATEGORY_ID[T.FINE12_TO_COARSE4[fine]] == M.FINE_TO_CATEGORY[fine]


# ---------------------------------------------------------------- TrashNet
def test_trashnet_six_classes_mapped():
    assert len(T.TRASHNET_ORDER) == 6
    assert set(T.TRASHNET_TO_COARSE4) == set(T.TRASHNET_ORDER)
    assert T.TRASHNET_TO_COARSE4["trash"] == "residual"
    for fine in ("cardboard", "glass", "metal", "paper", "plastic"):
        assert T.TRASHNET_TO_COARSE4[fine] == "recyclable"


# ---------------------------------------------------------------- TACO
def test_taco_covers_all_sixty_categories_with_reasons():
    assert len(T.TACO_CATEGORY_ORDER) == 60
    assert len(set(T.TACO_CATEGORY_ORDER)) == 60
    assert set(T.TACO_TO_COARSE4) == set(T.TACO_CATEGORY_ORDER)
    assert set(T.TACO_MAPPING_REASON) == set(T.TACO_CATEGORY_ORDER)
    for name, key in T.TACO_TO_COARSE4.items():
        assert key in T.COARSE4_ALL
        assert T.TACO_MAPPING_REASON[name].strip()


def test_taco_category_order_matches_annotations_json():
    path = _annotations_path()
    if not path.is_file():
        pytest.skip(f"原始数据缺失: {path}")
    coco = json.loads(path.read_text(encoding="utf-8"))
    by_id = sorted(coco["categories"], key=lambda c: c["id"])
    assert [c["id"] for c in by_id] == list(range(60))
    assert [c["name"] for c in by_id] == list(T.TACO_CATEGORY_ORDER)


def test_taco_unresolved_is_explicit():
    assert set(T.TACO_UNRESOLVED) == {"Other plastic", "Unlabeled litter"}
    for name in T.TACO_UNRESOLVED:
        assert T.TACO_TO_COARSE4[name] == "unknown"
        assert T.TACO_UNRESOLVED[name].strip()
    # 除显式 unresolved 外, 不允许有未知类别
    assert T.coarse4_of_taco("Not a real category") == "unknown"
    assert T.coarse4_of_taco("Battery") == "hazardous"


def test_package_is_a_real_package_with_lazy_exports():
    """gbt 必须是带 __init__.py 的真实包 (不能退化成 namespace package), 子模块惰性导出。"""
    import gbt

    assert gbt.__file__ is not None and gbt.__file__.endswith("__init__.py")
    assert gbt.__version__
    assert set(gbt.__all__) == {"taxonomy", "garbage12", "trashnet", "taco", "__version__"}
    assert gbt.garbage12.SAMPLES_CSV.name == "samples4.csv"
    assert gbt.taco.OBJECTS_CSV.name == "taco_objects.csv"
    assert gbt.trashnet.SEED == 0
    with pytest.raises(AttributeError):
        _ = gbt.definitely_not_a_module


def test_coverage_report_shape():
    rep = T.coverage_report()
    assert rep["gb_standard"] == "GB/T 19095-2019"
    assert rep["garbage12"]["n_fine"] == 12
    assert rep["trashnet"]["n_fine"] == 6
    assert rep["taco"]["n_categories"] == 60
    assert sum(rep["taco"]["per_coarse4"].values()) == 60
    assert rep["taco"]["unresolved"] == ["Other plastic", "Unlabeled litter"]
