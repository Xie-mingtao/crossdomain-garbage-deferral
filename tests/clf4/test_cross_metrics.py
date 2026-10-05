"""跨域指标口径单测：absent 类不得把 present 类的主指标带偏（E-003 / D-18）。

背景：2026-10-05 实测 T17 —— TrashNet 测试集只有 可回收物(359) / 其他垃圾(20) 两类，
旧实现把 absent 两类按 F1=0 计入 macro，得 0.2429；而同表 accuracy=0.9420 看似良好。
正确读法必须同时给出"多数类基线"，否则两个数字都会误导论文读者。
"""

from __future__ import annotations

import numpy as np
import pytest

from clf4.mapping import CATEGORY_KEYS
from tools.eval_clf4_cross import (load_cross_rows, load_tau_conf, metrics_from_logits,
                                   selective_breakdown)


def onehot(preds, n_classes=4, hi=8.0, lo=-8.0):
    lg = np.full((len(preds), n_classes), lo, dtype=float)
    for i, c in enumerate(preds):
        lg[i, c] = hi
    return lg


def test_all_four_present_two_metrics_coincide():
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 0, 1, 2, 2, 2, 3, 3])
    m = metrics_from_logits(onehot(p), y)
    assert m["classes_absent"] == []
    assert len(m["classes_present"]) == 4
    assert m["macro_f1"] == m["macro_f1_present"]
    assert m["accuracy_majority_baseline"] == 0.25
    assert m["accuracy"] == 0.875
    assert m["accuracy_lift_over_majority"] == pytest.approx(0.625)


def test_absent_classes_do_not_deflate_present_macro():
    """2 类 present、2 类 absent：all4 口径 = (f1+f2)/4，present 口径 = (f1+f2)/2。"""
    y = np.array([0] * 9 + [3])
    p = np.array([0] * 8 + [3] + [3])          # 1 个 0 误判成 3
    m = metrics_from_logits(onehot(p), y)
    assert m["classes_absent"] == ["hazardous", "kitchen"]
    assert m["classes_present"] == ["recyclable", "residual"]
    assert m["macro_f1"] == pytest.approx(m["macro_f1_present"] / 2)
    assert m["n"] == 10


def test_majority_collapse_is_exposed_by_baseline_and_pred_counts():
    """全 predict 多数类：accuracy == 多数类基线、lift == 0、pred_counts 塌成一列。"""
    y = np.array([0] * 359 + [3] * 20)
    p = np.zeros(len(y), dtype=int)
    m = metrics_from_logits(onehot(p), y)
    assert m["accuracy"] == pytest.approx(359 / 379)
    assert m["accuracy_majority_baseline"] == pytest.approx(359 / 379)
    assert m["accuracy_lift_over_majority"] == 0.0
    assert m["pred_counts"] == [379, 0, 0, 0]
    assert m["per_class"]["residual"]["recall"] == 0.0
    assert m["macro_f1_present"] == pytest.approx(m["per_class"]["recyclable"]["f1"] / 2)


def test_confusion_matrix_rows_sum_to_support():
    y = np.array([0, 0, 1, 2, 3, 3, 3])
    p = np.array([0, 1, 1, 3, 3, 0, 3])
    m = metrics_from_logits(onehot(p), y)
    cm = np.asarray(m["confusion_matrix"])
    assert cm.shape == (4, 4)
    np.testing.assert_array_equal(cm.sum(1), [int((y == c).sum()) for c in range(4)])
    for c, key in enumerate(CATEGORY_KEYS):
        assert m["per_class"][key]["support"] == int((y == c).sum())


def test_per_class_present_flag_marks_absent_classes():
    y = np.array([0, 0, 0, 0])
    m = metrics_from_logits(onehot(np.zeros(4, dtype=int)), y)
    assert m["per_class"]["recyclable"]["present"] is True
    for key in ("hazardous", "kitchen", "residual"):
        assert m["per_class"][key]["present"] is False
        assert m["per_class"][key]["f1"] == 0.0


def test_other_alias_maps_to_residual(tmp_path):
    """`coarse4=other` 是 gbt 的入参别名，必须归到规范 key residual。"""
    csv = tmp_path / "t.csv"
    csv.write_text("sample_id,path,split,fine_code,coarse4\n"
                   "a,a.jpg,test,trash,other\n"
                   "b,b.jpg,test,paper,\n",
                   encoding="utf-8")
    rows = load_cross_rows(csv, tmp_path, split="test")
    by_id = {r["sample_id"]: r for r in rows}
    assert by_id["a"]["label"] == CATEGORY_KEYS.index("residual")
    assert by_id["b"]["label"] == CATEGORY_KEYS.index("recyclable")


# ---------------------------------------------------------------- 弃权口径（接论文主线）
def softmax_logits(rows, n_classes=4):
    """rows = [(正确类, 该类 logit, 其他类 logit)] -> 可控置信度的 logits。"""
    lg = np.zeros((len(rows), n_classes), dtype=float)
    for i, (c, hi, lo) in enumerate(rows):
        lg[i, :] = lo
        lg[i, c] = hi
    return lg


def test_selective_catches_errors_when_confidence_is_low():
    """错的那批置信度低 -> 应被 tau 捞回；对的那批置信度高 -> 不该被弃权。"""
    y = np.array([0, 0, 2, 2])
    lg = softmax_logits([(0, 4.0, 0.0), (0, 4.0, 0.0), (1, 0.2, 0.0), (1, 0.1, 0.0)])
    out = selective_breakdown(lg, y, tau_conf=0.5)
    assert out["n"] == 4 and out["n_errors"] == 2
    assert out["defer_rate"] == 0.5
    assert out["errors_caught_rate"] == 1.0        # 两个错全被捞回
    assert out["accuracy_on_kept"] == 1.0
    assert out["accuracy_on_deferred"] == 0.0


def test_selective_exposes_confident_errors_as_missed():
    """模型自信地错：错误的置信度反而更高 -> 不会被 tau 捞回（过度自信的硬证据）。"""
    y = np.array([0, 1, 1, 1])                     # 第 1 个对，后 3 个真值是 1
    lg = softmax_logits([
        (0, 2.0, 0.0),                             # 对：conf≈0.881（低于 tau）
        (0, 6.0, 0.0), (0, 6.0, 0.0), (0, 6.0, 0.0),   # 错：conf≈0.998（高于 tau）
    ])
    out = selective_breakdown(lg, y, tau_conf=0.9)
    assert out["n_errors"] == 3
    assert out["defer_rate"] == pytest.approx(0.25)      # 只弃权了那个"对但没把握"的
    assert out["errors_caught_rate"] == 0.0              # 三个错一个都没捞回
    assert out["accuracy_on_kept"] == 0.0
    assert out["mean_conf_wrong"] > out["mean_conf_correct"]


def test_selective_per_class_marks_absent_class_as_none():
    y = np.array([0, 0, 3, 3])
    out = selective_breakdown(softmax_logits([(0, 5.0, 0.0)] * 4), y, tau_conf=0.5)
    assert out["per_class"]["hazardous"]["n"] == 0
    assert out["per_class"]["hazardous"]["defer_rate"] is None
    assert out["per_class"]["residual"]["accuracy"] == 0.0


def test_load_tau_conf_reads_matching_run_only(tmp_path):
    js = tmp_path / "T15.json"
    js.write_text('{"runs": [{"run_id": "a-s0", "tau_conf": 0.559178}, '
                  '{"run_id": "b-s0"}]}', encoding="utf-8")
    assert load_tau_conf(js, "a-s0") == pytest.approx(0.559178)
    assert load_tau_conf(js, "b-s0") is None      # 缺字段 -> None，不猜
    assert load_tau_conf(js, "missing") is None
    assert load_tau_conf(tmp_path / "nope.json", "a-s0") is None
