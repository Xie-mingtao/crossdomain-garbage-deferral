"""tests/app4：app.taxonomy4 必须是 gbt.taxonomy 的薄适配层（无自有分类语义）。

Lead 裁决：四分类语义单一来源 = gbt/taxonomy.py（键序 recyclable/hazardous/kitchen/residual，
other 仅入参别名，unknown 为弃权态）。本测试锁定：
- app 层表与 gbt 表逐项一致（无副本、无漂移）；
- 细类索引顺序 = gbt.FINE12_ORDER = clf4.mapping.FINE_CLASSES（训练 class_id 顺序）；
- 入参归一（含 gbt 别名与中英文名）与出参整形（probs 键序、guidance、fine_space）。
"""

from __future__ import annotations

from gbt import taxonomy as gt

from app import taxonomy4 as t


def test_source_is_gbt_and_no_own_tables():
    assert t.source() == "gbt.taxonomy"
    # 本模块不得自带任何分类语义表（防止两套语义漂移）
    for name in ("FINE_ZH", "FINE_TO_COARSE4", "ALIASES", "COVERAGE_GAPS", "GUIDANCE_STEPS"):
        assert not hasattr(t, name), "app.taxonomy4 不应自带语义表：" + name
    assert t.COARSE4_CODES == tuple(gt.COARSE4)
    assert t.COARSE4_ZH == dict(gt.COARSE4_ZH)
    assert t.COARSE4_EN == dict(gt.COARSE4_EN)
    assert t.COARSE4_COLORS == dict(gt.COARSE4_COLORS)
    assert t.GB_T_STANDARD == gt.GB_STANDARD == "GB/T 19095-2019"
    assert t.statement_zh() == gt.GB_REFERENCE_ZH
    assert t.gb_standard_meta()["standard_no"] == "GB/T 19095-2019"


def test_canonical_key_is_residual_not_other():
    assert t.COARSE4_CODES == ("recyclable", "hazardous", "kitchen", "residual")
    probs = t.coarse4_probs([0.1, 0.2, 0.3, 0.4])
    assert list(probs) == ["recyclable", "hazardous", "kitchen", "residual"]
    assert "other" not in probs
    assert probs["residual"] == 0.4
    info = t.coarse4_info("residual")
    assert info["label_zh"] == "其他垃圾"
    assert info["color"] == gt.COARSE4_COLORS["residual"]
    assert t.coarse4_info("other")["code"] == "residual"      # 入参别名 -> 规范 key


def test_coarse4_index_normalization():
    assert t.coarse4_index("residual") == 3
    assert t.coarse4_index("other") == 3                       # Lead 裁决：入参别名
    assert t.coarse4_index("dry") == 3                          # gbt 别名
    assert t.coarse4_index("wet") == 2
    assert t.coarse4_index("food") == 2
    assert t.coarse4_index("厨余垃圾") == 2
    assert t.coarse4_index("Residual Waste") == 3
    assert t.coarse4_index(0) == 0 and t.coarse4_index("2") == 2
    assert t.coarse4_index("unlabeled") is None                # unknown 不是可确认类别
    assert t.coarse4_index("nope") is None
    assert t.coarse4_index(None) is None and t.coarse4_index(True) is None
    assert t.coarse4_index(9) is None
    assert t.coarse4_code(3) == "residual" and t.coarse4_code(None) is None
    assert t.coarse4_code(9) is None


def test_fine_index_order_matches_training_side():
    from clf4.mapping import FINE_CLASSES
    assert t.fine_codes() == tuple(gt.FINE12_ORDER) == tuple(FINE_CLASSES)
    assert len(t.fine_space()) == 12
    for row in t.fine_space():
        assert row["code"] in gt.FINE12_ORDER
        assert row["label_zh"] == gt.FINE12_ZH[row["code"]]
        assert row["coarse4"] == gt.FINE12_TO_COARSE4[row["code"]]
        assert row["label_en"] and row["label_zh"]
    assert t.fine_to_coarse4("shoes") == "residual"
    assert t.fine_to_coarse4("battery") == "hazardous"
    assert t.fine_label_zh("battery") == gt.FINE12_ZH["battery"]
    assert t.fine_english("battery") == "Battery"
    assert t.fine_info(None)["code"] is None


def test_guidance_comes_from_gbt():
    for key in gt.COARSE4:
        g = t.guidance4(key)
        ref = gt.guidance_for(key)
        assert g["title_zh"] == ref["title_zh"]
        assert g["steps_zh"] == list(ref["steps_zh"])
        assert g["bin_color"] == ref["color"]
        assert g["category"] == key and g["code"] == key
    assert t.guidance4(None) is None
    assert t.guidance4("unknown") is None


def test_coverage_gaps_derived_from_gbt_report():
    per = gt.coverage_report()["garbage12"]["per_coarse4"]
    gaps = t.coverage_gaps()
    assert len(gaps) >= 4
    assert any(str(per["hazardous"]) + "/12" in s for s in gaps)
    assert any(str(per["kitchen"]) + "/12" in s for s in gaps)
    assert any("无覆盖" in s for s in gaps)
