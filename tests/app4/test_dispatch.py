"""tests/app4/test_dispatch.py - 分拣线指令映射（sort / temp_zone）。"""
from __future__ import annotations

import pytest

from app.pipeline import TEMP_ZONE, dispatch


def _body(state, code="recyclable", conf=0.9):
    return {"decision": {"state": state}, "coarse4": {"code": code},
            "prediction": {"confidence": conf}}


@pytest.mark.parametrize("code", ["recyclable", "hazardous", "kitchen", "residual"])
def test_accept_maps_to_sort_target(code):
    out = dispatch(_body("accept", code))
    assert out["action"] == "sort" and out["sort_target"] == code
    assert out["temp_zone"] is False


def test_accept_memory_also_sorts():
    out = dispatch(_body("accept_memory", "hazardous"))
    assert out["action"] == "sort" and out["sort_target"] == "hazardous"
    assert out["reason"] == "human_confirmed"


def test_unknown_goes_to_temp_zone():
    out = dispatch(_body("unknown", "recyclable", 0.4))
    assert out["action"] == "temp_zone" and out["sort_target"] == TEMP_ZONE
    assert out["temp_zone"] is True and out["label_zh"] == "临时分类区"


def test_missing_fields_go_to_temp_zone():
    assert dispatch({})["action"] == "temp_zone"
    assert dispatch({"decision": {}})["action"] == "temp_zone"


def test_illegal_code_goes_to_temp_zone():
    out = dispatch(_body("accept", "unknown"))
    assert out["action"] == "temp_zone"


def test_dispatch_does_not_mutate():
    body = _body("accept", "kitchen")
    dispatch(body)
    assert "dispatch" not in body and body["coarse4"]["code"] == "kitchen"
