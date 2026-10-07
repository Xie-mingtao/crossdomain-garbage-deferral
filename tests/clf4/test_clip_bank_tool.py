# -*- coding: utf-8 -*-
"""Pure-function tests for tools/clip_bank.py (no CLIP, no data needed)."""
import pytest

from tools.clip_bank import _split_specs, _variant_of


@pytest.mark.parametrize("rel_path,expected", [
    (r"data4/raw/household30/images/images/aerosol_cans/real_world/Image_1.png", "real_world"),
    (r"data4\raw\household30\images\images\aerosol_cans\default\Image_2.png", "default"),
    (r"data4/raw/garbage12/paper/paper1.jpg", ""),
    ("", ""),
    (None, ""),
])
def test_variant_of(rel_path, expected):
    assert _variant_of({"rel_path": rel_path}) == expected


def test_variant_of_prefers_real_world_when_both_tokens_present():
    # a path that mentions both tokens must not be classed as studio art
    assert _variant_of({"rel_path": "x/default/real_world/a.png"}) == "real_world"


def test_split_specs_parses_multiple_specs():
    assert _split_specs("garbage12:train,household30:train") == [
        ("garbage12", "train"), ("household30", "train")]


def test_split_specs_defaults_split_to_train_and_skips_blanks():
    # a bare dataset name means its train split (so --bank-from garbage12 is useful)
    assert _split_specs("garbage12") == [("garbage12", "train")]
    assert _split_specs(" a:val , ,b ") == [("a", "val"), ("b", "train")]
    assert _split_specs("") == []
