"""tests/gbt/test_data_sources.py - 来源/许可/引用/计数已回填 + 四份清单产物存在。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gbt import garbage12 as G
from gbt import taco as TA
from gbt import trashnet as TN

REPO = Path(G.__file__).resolve().parents[1]
SPLITS = REPO / "data4" / "splits"
SOURCES = SPLITS / "data_sources4.json"


@pytest.fixture(scope="module")
def sources():
    return json.loads(SOURCES.read_text(encoding="utf-8"))


def test_clf4_compatible_top_level_keys_are_preserved(sources):
    """clf4.prepare / clf4.card 只读这些顶层键, 不得删改语义。"""
    for key in ("dataset", "dataset_zh", "url", "license_zh", "license_spdx", "citation",
                "download_date", "counts_official", "n_classes_fine", "n_classes_category",
                "gb_standard", "data_quality", "reference"):
        assert key in sources, key
    assert sources["dataset"] == "garbage12"
    assert sources["n_classes_fine"] == 12
    assert sources["n_classes_category"] == 4
    assert "GB/T 19095-2019" in sources["gb_standard"]


def test_three_datasets_have_url_license_citation_date_counts(sources):
    assert set(sources["datasets"]) == {"garbage12", "trashnet", "taco"}
    for name, entry in sources["datasets"].items():
        for field in ("url", "license", "citation", "download_date", "counts_official"):
            value = entry.get(field)
            assert value not in (None, "", "待核实", "unknown"), (name, field)
        assert entry["counts_official"]
        assert str(entry["url"]).startswith("http")


def test_verified_license_facts(sources):
    ds = sources["datasets"]
    assert "CC BY 4.0" in ds["taco"]["license"]
    assert ds["taco"]["doi"] == "10.5281/zenodo.3242434"
    assert ds["taco"]["license_spdx"] == "CC-BY-4.0 (dataset) / MIT (toolkit code)"
    assert ds["trashnet"]["license_spdx"] == "MIT"
    assert "Open Database" in ds["garbage12"]["license"]
    # 计数: TrashNet / TACO 与官方一致; garbage12 页面声明与实测不一致必须如实记录
    assert ds["trashnet"]["counts_official"]["match"] is True
    assert ds["taco"]["counts_official"]["match"] is True
    assert ds["garbage12"]["counts_official"]["match"] is False
    assert ds["garbage12"]["counts_official"]["local_verified_total"] == 15515
    assert ds["garbage12"]["counts_official"]["declared_total"] == 15150


def test_no_unverified_placeholders_remain_for_filled_fields(sources):
    text = SPLITS.joinpath("data_sources4.json").read_text(encoding="utf-8")
    for placeholder in ("待核实：Kaggle", "待核实：按数据集页"):
        assert placeholder not in text


def test_all_four_split_csvs_and_report_exist():
    for path in (SPLITS / "samples4.csv", SPLITS / "samples_trashnet.csv",
                 SPLITS / "taco_objects.csv", SPLITS / "taco_images.csv",
                 SPLITS / "mapping_report4_taco.md", SPLITS / "gbt_manifest4.json"):
        assert path.is_file(), path
        assert path.stat().st_size > 0, path


def test_manifest_matches_module_paths():
    manifest = json.loads((SPLITS / "gbt_manifest4.json").read_text(encoding="utf-8"))
    assert manifest["datasets"]["trashnet"]["manifest"].endswith(TN.OUT_CSV.name)
    assert manifest["datasets"]["taco"]["manifest"].endswith(TA.OBJECTS_CSV.name)
    assert manifest["taxonomy"]["taco"]["n_categories"] == 60
    assert manifest["datasets"]["taco"]["summary"]["n_multi_object_images"] == 890
    assert manifest["datasets"]["trashnet"]["split_seed"] == 0
