"""gbt.household / gbt.trashbox 的冻结映射与目录扫描单测（D-24）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES            # noqa: E402
from gbt import household, trashbox                             # noqa: E402


# ------------------------------------------------------------------ household
def test_household_coarse4_keys_are_legal():
    assert set(household.HOUSEHOLD_TO_COARSE4.values()) <= set(CATEGORY_KEYS)


def test_household_fine_and_coarse_tables_align():
    assert set(household.HOUSEHOLD_TO_FINE12) == set(household.HOUSEHOLD_TO_COARSE4)


def test_household_fine_values_are_known_classes_or_none():
    for name, fine in household.HOUSEHOLD_TO_FINE12.items():
        assert fine is None or fine in FINE_CLASSES, f"{name} -> {fine}"


def test_household_fine_coarse_consistency():
    """登记的细类必须与其大类一致（禁止细类/大类互相矛盾）。"""
    from clf4.mapping import FINE_TO_CATEGORY
    for name, fine in household.HOUSEHOLD_TO_FINE12.items():
        if fine is None:
            continue
        coarse = household.HOUSEHOLD_TO_COARSE4[name]
        assert CATEGORY_KEYS[FINE_TO_CATEGORY[fine]] == coarse, f"{name}: fine={fine} coarse={coarse}"


def test_household_frozen_class_list_is_the_datasets_30(tmp_path: Path):
    """D-26：冻结名单必须与 Kaggle 文件清单核对的 30 类逐字一致（防止改名漂移）。"""
    assert len(household.HOUSEHOLD_CLASSES) == 30
    assert len(set(household.HOUSEHOLD_CLASSES)) == 30
    assert set(household.HOUSEHOLD_CLASSES) == set(household.HOUSEHOLD_TO_COARSE4)
    # 数据集实际使用的是 clothing / disposable_plastic_cutlery，不是 clothes / plastic cutlery
    assert "clothing" in household.HOUSEHOLD_CLASSES
    assert "clothes" not in household.HOUSEHOLD_CLASSES
    assert "disposable_plastic_cutlery" in household.HOUSEHOLD_CLASSES
    # 数据集不含下列类目（覆盖缺口必须如实声明，禁止登记不存在的类）
    for absent in ("batteries", "light_bulbs", "ceramic_dishes", "medicines"):
        assert absent not in household.HOUSEHOLD_CLASSES, absent


def test_household_gbt_examples_present():
    """GB/T 明示例项中本数据集能覆盖的部分必须在映射中有落点。"""
    assert household.HOUSEHOLD_TO_COARSE4["aerosol_cans"] == "hazardous"    # 油漆桶/杀虫剂同形态压力罐
    for k in ("eggshells", "food_waste", "tea_bags", "coffee_grounds"):
        assert household.HOUSEHOLD_TO_COARSE4[k] == "kitchen", k
    for k in ("paper_cups", "plastic_straws", "styrofoam_cups", "styrofoam_food_containers",
              "disposable_plastic_cutlery", "plastic_trash_bags", "shoes"):
        assert household.HOUSEHOLD_TO_COARSE4[k] == "residual", k
    for k in ("aluminum_soda_cans", "steel_food_cans", "clothing", "office_paper",
              "glass_food_jars", "plastic_water_bottles"):
        assert household.HOUSEHOLD_TO_COARSE4[k] == "recyclable", k


def test_household_fine12_covers_new_classes():
    """四个新增类必须有细类落点或显式 None（不得漏登记）。"""
    assert household.HOUSEHOLD_TO_FINE12["clothing"] == "clothes"
    assert household.HOUSEHOLD_TO_FINE12["plastic_water_bottles"] == "plastic"
    assert household.HOUSEHOLD_TO_FINE12["plastic_cup_lids"] == "plastic"
    assert household.HOUSEHOLD_TO_FINE12["styrofoam_food_containers"] == "trash"
    assert household.HOUSEHOLD_TO_FINE12["disposable_plastic_cutlery"] == "trash"


def test_household_unknown_class_raises():
    with pytest.raises(household.HouseholdError):
        household.coarse4_of_household("definitely_not_a_class")


def test_household_scan_synthetic(tmp_path: Path):
    root = tmp_path / "images"
    for cls, variant in (("clothing", "default"), ("clothing", "real_world"),
                         ("eggshells", "default"), ("eggshells", "real_world")):
        d = root / cls / variant
        d.mkdir(parents=True)
        (d / "Image_1.png").write_bytes(b"x")
    rows = household.scan_files(root)
    assert len(rows) == 4
    assert {r["class"] for r in rows} == {"clothing", "eggshells"}


def test_household_scan_unknown_dir_raises(tmp_path: Path):
    root = tmp_path / "images"
    d = root / "mystery_class" / "default"
    d.mkdir(parents=True)
    (d / "Image_1.png").write_bytes(b"x")
    with pytest.raises(household.HouseholdError, match="mystery_class"):
        household.scan_files(root)


def test_household_scan_missing_variant_raises(tmp_path: Path):
    root = tmp_path / "images"
    d = root / "clothing" / "default"
    d.mkdir(parents=True)
    (d / "Image_1.png").write_bytes(b"x")
    with pytest.raises(household.HouseholdError, match="real_world"):
        household.scan_files(root)


# ------------------------------------------------------------------- trashbox
def test_trashbox_coarse4_keys_are_legal():
    assert set(trashbox.TRASHBOX_TO_COARSE4.values()) <= set(CATEGORY_KEYS)


def test_trashbox_fine_and_coarse_tables_align():
    assert set(trashbox.TRASHBOX_TO_FINE12) == set(trashbox.TRASHBOX_TO_COARSE4)


def test_trashbox_fine_values_are_known_classes_or_none():
    for key, fine in trashbox.TRASHBOX_TO_FINE12.items():
        assert fine is None or fine in FINE_CLASSES, f"{key} -> {fine}"


def test_trashbox_fine_coarse_consistency():
    from clf4.mapping import FINE_TO_CATEGORY
    for key, fine in trashbox.TRASHBOX_TO_FINE12.items():
        if fine is None:
            continue
        assert CATEGORY_KEYS[FINE_TO_CATEGORY[fine]] == trashbox.TRASHBOX_TO_COARSE4[key], key


def test_trashbox_flat_class_ignores_subclass():
    assert trashbox.coarse4_of_trashbox("cardboard") == "recyclable"
    assert trashbox.coarse4_of_trashbox("glass") == "recyclable"


def test_trashbox_non_flat_class_requires_subclass():
    with pytest.raises(trashbox.TrashboxError):
        trashbox.coarse4_of_trashbox("medical")


def test_trashbox_unknown_dirs_raise():
    with pytest.raises(trashbox.TrashboxError):
        trashbox.coarse4_of_trashbox("nope", "nope")
    with pytest.raises(trashbox.TrashboxError):
        trashbox.coarse4_of_trashbox("medical", "unknown_sub")


def test_trashbox_medical_medicines_hazardous():
    assert trashbox.coarse4_of_trashbox("medical", "medicines") == "hazardous"
    assert trashbox.coarse4_of_trashbox("metal", "spray cans") == "hazardous"


def test_trashbox_cigarette_butt_residual():
    assert trashbox.coarse4_of_trashbox("plastic", "cigarette butt") == "residual"


def test_trashbox_scan_synthetic(tmp_path: Path):
    root = tmp_path / "tb"
    (root / "cardboard").mkdir(parents=True)
    (root / "cardboard" / "a.jpg").write_bytes(b"x")
    (root / "medical" / "medicines").mkdir(parents=True)
    (root / "medical" / "medicines" / "b.jpg").write_bytes(b"x")
    rows = trashbox.scan_files(root)
    assert len(rows) == 2
    keys = sorted((r["class"], r["subclass"]) for r in rows)
    assert keys == [("cardboard", None), ("medical", "medicines")]


def test_trashbox_scan_unknown_subdir_raises(tmp_path: Path):
    root = tmp_path / "tb"
    (root / "medical" / "mystery").mkdir(parents=True)
    (root / "medical" / "mystery" / "b.jpg").write_bytes(b"x")
    with pytest.raises(trashbox.TrashboxError, match="mystery"):
        trashbox.scan_files(root)