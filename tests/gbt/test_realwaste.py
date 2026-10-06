"""gbt.realwaste - RealWaste 9 类到 GB/T 四大类映射（D-21）的回归测试。"""

from __future__ import annotations

import pytest

from gbt import realwaste as rw
from gbt.taxonomy import COARSE4_ZH


def test_nine_classes_and_official_counts():
    assert len(rw.REALWASTE_CLASSES) == 9
    assert sorted(rw.REALWASTE_CLASSES) == list(rw.REALWASTE_CLASSES)
    assert sum(rw.OFFICIAL_COUNTS.values()) == 4752
    assert set(rw.OFFICIAL_COUNTS) == set(rw.REALWASTE_CLASSES)


def test_mapping_complete_and_deterministic():
    rw.assert_mapping_complete()
    for name in rw.REALWASTE_CLASSES:
        assert rw.REALWASTE_TO_COARSE4[name] in COARSE4_ZH
    assert rw.coarse4_of_realwaste("Cardboard") == "recyclable"
    assert rw.coarse4_of_realwaste("Miscellaneous Trash") == "residual"
    assert rw.coarse4_of_realwaste("Food Organics") == "kitchen"
    assert rw.coarse4_of_realwaste("Vegetation") == "kitchen"
    assert rw.coarse4_of_realwaste("Textile Trash") == "recyclable"


def test_normalize_matches_disk_style_names():
    assert rw.resolve_realwaste("food_organics") == "Food Organics"
    assert rw.resolve_realwaste("Miscellaneous-Trash") == "Miscellaneous Trash"
    assert rw.resolve_realwaste("  TEXTILE   TRASH ") == "Textile Trash"


def test_unknown_class_raises_not_guess():
    assert rw.resolve_realwaste("banana") is None
    with pytest.raises(KeyError):
        rw.coarse4_of_realwaste("banana")


def test_mapping_table_shape():
    table = rw.mapping_table()
    assert len(table) == 9
    assert {row["coarse4"] for row in table} == {"recyclable", "kitchen", "residual"}
    total = sum(row["count"] for row in table)
    assert total == 4752


def test_coverage_note_declares_hazardous_gap():
    note = rw.coverage_note()
    assert "有害垃圾" in note
    assert "不含有害垃圾" in note or "无样本" in note
