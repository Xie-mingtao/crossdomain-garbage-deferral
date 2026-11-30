"""app.pipeline - 分拣线场景指令映射：把分类结论翻译成分拣动作。

分拣线的三种动作：
- sort：结论确定，按四大类分拣；
- temp_zone：结论不确定（无法识别/低置信），送入临时分类区，等人分拣并标注；
- （人工确认后由审核台写回，不在此处产生）
"""

from __future__ import annotations

from gbt.taxonomy import COARSE4_ZH

SORT_TARGETS = ("recyclable", "hazardous", "kitchen", "residual")
TEMP_ZONE = "temp_zone"
TEMP_ZONE_ZH = "临时分类区"


def dispatch(body: dict) -> dict:
    """纯函数：不修改入参，任何字段缺失都退化为 temp_zone。"""
    decision = body.get("decision") if isinstance(body, dict) else None or {}
    pred = body.get("coarse4") if isinstance(body, dict) else None or {}
    state = str((decision or {}).get("state") or "")
    code = str((pred or {}).get("code") or "")
    conf = (body.get("prediction") or {}).get("confidence") if isinstance(body, dict) else None
    base = {"confidence": conf, "decision_state": state or None}

    if state in ("accept", "accept_memory") and code in SORT_TARGETS:
        return dict(base, action="sort", sort_target=code,
                    label_zh=COARSE4_ZH.get(code, code), temp_zone=False,
                    reason="conclusion_ready" if state == "accept" else "human_confirmed")
    return dict(base, action="temp_zone", sort_target=TEMP_ZONE,
                label_zh=TEMP_ZONE_ZH, temp_zone=True,
                reason=("unknown" if state == "unknown" else (state or "missing_decision")))
