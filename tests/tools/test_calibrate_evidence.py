"""tests/tools：D-23 标定工具的两件关键事。

1. ``evaluate`` / ``pick_operating_point`` 的数值语义（自主准确率、域约束、最小可行 tau）。
2. **口径一致性**：标定与部署必须用同一条打分公式（``fuse_weighted``）。
   历史缺陷：本工具用等权 ``fuse`` 标定，而服务端用加权 —— 标出来的 tau 与线上
   评分不是同一个分布（D-22 同类教训）。

多数用例直接构造 ``prep`` 的产物（conf / ent / yhat / y），这样阈值行为可精确断言，
不受 softmax 形状的干扰；另有单独用例覆盖 ``prep`` 自身（熵由概率算出）。
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

import tools.calibrate_evidence as ce
from tools.calibrate_evidence import (evaluate, parse_spec, pick_operating_point, prep,
                                          search_weights, weighted_from_parts)

REPO = Path(__file__).resolve().parents[2]


def _prepped(conf, ent, yhat, y):
    return {"conf": np.array(conf, dtype=np.float64),
            "ent": np.array(ent, dtype=np.float64),
            "yhat": np.array(yhat, dtype=np.int64),
            "y": np.array(y, dtype=np.int64),
            "n": len(y)}


def test_prep_derives_entropy_from_probs():
    probs = np.array([[0.9, 0.1], [0.5, 0.5]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)
    q = prep(probs, y)
    assert q["conf"].tolist() == pytest.approx([0.9, 0.5])
    assert q["ent"][0] == pytest.approx(0.325083, abs=1e-5)
    assert q["ent"][1] == pytest.approx(np.log(2), abs=1e-9)
    assert q["yhat"].tolist() == [0, 0]     # 0.5 vs 0.5 平手时 argmax 取前一个
    assert q["n"] == 2


def test_evaluate_semantics():
    q = _prepped(conf=[0.9, 0.8, 0.6, 0.7], ent=[0.1, 0.2, 0.9, 1.0],
                 yhat=[0, 1, 1, 0], y=[0, 1, 0, 0])
    r = evaluate(q, tau_conf=0.5, tau_ent=0.5)
    assert r["n"] == 4
    assert r["coverage"] == pytest.approx(0.5)          # 前两条过阈
    assert r["selective_accuracy"] == pytest.approx(1.0)
    assert r["autonomous_accuracy"] == pytest.approx(0.5)
    assert r["deferred_n"] == 2
    assert r["all_coverage_accuracy"] == pytest.approx(0.75)   # 4 条里答对 3 条
    # 熵门收紧后只剩第一条（conf 0.9 / ent 0.1）
    assert evaluate(q, 0.5, 0.15)["coverage"] == pytest.approx(0.25)
    # conf 门收紧后只剩第一条
    assert evaluate(q, 0.85, 0.5)["coverage"] == pytest.approx(0.25)


def test_autonomous_accuracy_is_coverage_times_selective():
    q = _prepped(conf=[0.99, 0.9, 0.7], ent=[0.01, 0.2, 0.6],
                 yhat=[0, 0, 1], y=[0, 0, 1])
    r = evaluate(q, 0.5, 5.0)
    assert r["coverage"] == pytest.approx(1.0)
    assert r["selective_accuracy"] == pytest.approx(1.0)
    assert r["autonomous_accuracy"] == pytest.approx(1.0)
    q2 = _prepped(conf=[0.99, 0.9, 0.7], ent=[0.01, 0.2, 0.6],
                  yhat=[0, 1, 1], y=[0, 0, 1])
    r2 = evaluate(q2, 0.5, 5.0)
    assert r2["selective_accuracy"] == pytest.approx(2 / 3)
    assert r2["autonomous_accuracy"] == pytest.approx(2 / 3)


def test_pick_operating_point_respects_every_domain():
    """域 A 高分但含 2 个错；域 B 低分且一半是错的。

    正确行为：tau 抬到刚好把域 B 的错误项（conf 0.55）挡在外面、又保留其正确项
    （conf 0.62）—— 既不能为域 B 把 tau 压到 0.55 以下，也不能压到 0.62 以上。
    """
    dom_a = _prepped(conf=[0.95] * 8 + [0.90] * 2, ent=[0.1] * 8 + [0.5] * 2,
                     yhat=[0] * 8 + [1] * 2, y=[0] * 10)
    dom_b = _prepped(conf=[0.62] * 6 + [0.55] * 4, ent=[0.9] * 6 + [1.0] * 4,
                     yhat=[0] * 6 + [1] * 4, y=[0] * 10)
    ent_grid = [0.5, 0.9, 1.0, 1.0 + 1e-9]
    conf_grid = [round(0.30 + 0.01 * i, 4) for i in range(70)]

    tau_c, tau_e, feasible, stats = pick_operating_point(
        [dom_a, dom_b], conf_grid, ent_grid, floor=0.80, min_cov=0.20)

    assert feasible is True
    assert tau_c == pytest.approx(0.56, abs=1e-9)
    for s in stats:
        assert s["selective_accuracy"] >= 0.80
        assert s["coverage"] >= 0.20
    assert np.mean([s["autonomous_accuracy"] for s in stats]) == pytest.approx(0.70)


def test_pick_operating_point_reports_infeasible_instead_of_silently_lying():
    """任何 tau 都达不到 floor 时必须返回 feasible=False，而不是编一个数。"""
    dom = _prepped(conf=[0.9] * 10, ent=[0.1] * 10, yhat=[1] * 10, y=[0] * 10)
    tau_c, tau_e, feasible, _ = pick_operating_point(
        [dom], [0.3, 0.5, 0.9], [0.5, 1.0], floor=0.80, min_cov=0.20)
    assert feasible is False
    assert tau_c in (0.3, 0.5, 0.9)
    assert tau_e in (0.5, 1.0)


def test_tau_ent_prefers_the_loosest_tie():
    """同分时偏好熵门更松（弃权更少）——否则会在无关维度上白白丢覆盖率。"""
    dom = _prepped(conf=[0.99, 0.98, 0.97], ent=[0.1, 0.2, 0.3],
                   yhat=[0, 0, 0], y=[0, 0, 0])
    tau_c, tau_e, feasible, _ = pick_operating_point(
        [dom], [0.30, 0.50], [0.1, 0.3, 10.0], floor=0.80, min_cov=0.20)
    assert feasible is True
    assert tau_e == pytest.approx(10.0)


def test_calibration_uses_the_same_formula_as_serving():
    """口径纪律：标定与部署必须共用 fuse_weighted（等权 fuse 是历史缺陷）。"""
    src = io.open(REPO / "tools" / "calibrate_evidence.py", encoding="utf-8").read()
    assert "from clf4.fuse import fuse_weighted" in src
    assert "fuse_weighted(" in src
    # 等权 fuse 是历史缺陷来源（标定用等权、服务用加权），必须一处都不用
    assert " fuse(" not in src and "fuse(*" not in src


def test_parse_spec():
    assert parse_spec("taco:val") == ("taco", "val", None)
    assert parse_spec("taco:val@1") == ("taco", "val", 1)
    assert parse_spec("garbage12") == ("garbage12", "all", None)
    with pytest.raises(ValueError):
        parse_spec("nope:val")

# ----------------------------------------------------------- D-25 权重搜索
def _parts():
    """两条通道的合成证据：coarse 与 knn，用来验证加权/搜索的数值行为。"""
    import numpy as np
    a = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1]], dtype=np.float64)
    b = np.array([[0.6, 0.2, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1]], dtype=np.float64)
    return [("coarse", a), ("knn", b)]


def test_weighted_from_parts_skips_zero_weight_channels():
    import numpy as np
    parts = _parts()
    only_coarse = weighted_from_parts(parts, {"coarse": 1.0, "knn": 0.0})
    assert np.allclose(only_coarse, parts[0][1])


def test_weighted_from_parts_rejects_all_zero():
    with pytest.raises(ValueError):
        weighted_from_parts(_parts(), {"coarse": 0.0, "knn": 0.0})


def test_weighted_from_parts_matches_fuse_weighted():
    import numpy as np
    from clf4.fuse import fuse_weighted
    parts = _parts()
    w = {"coarse": 0.25, "knn": 1.0}
    got = weighted_from_parts(parts, w)
    exp = fuse_weighted([(parts[0][1], 0.25), (parts[1][1], 1.0)])
    assert np.allclose(got, exp)


def test_search_weights_picks_balanced_when_tied():
    """两通道证据等价时，搜索应给出「平手偏好均衡」的结果，而不是把某一路清零。"""
    import numpy as np
    y = np.array([0, 1, 0, 1, 2, 3, 2, 3], dtype=np.int64)
    p = np.eye(4, dtype=np.float64)[y]
    parts = [("coarse", p.copy()), ("knn", p.copy())]
    w, tau_c, tau_e, feasible, stats, info = search_weights(
        [("d1", parts, y)], [0.0, 0.5, 1.0], floor=0.80, min_cov=0.20, verbose=False)
    assert feasible is True
    assert w["coarse"] > 0 and w["knn"] > 0
    assert stats[0]["selective_accuracy"] == pytest.approx(1.0)


def test_search_weights_never_uses_report_domains():
    """源码级断言：search_weights 只接受标定域，报告域在后段单独计算。"""
    import io
    src = io.open(REPO / "tools" / "calibrate_evidence.py", encoding="utf-8").read()
    seg = src[src.index("def search_weights"):src.index("def main(")]
    assert "report" not in seg.lower()


# --------------------------------------------------------------- D-27 配置回填
FAKE_CFG = """model:
  onnx_path: artifacts/models/old.onnx
  backbone: efficientnet_b0
classifier4:
  enabled: true
  onnx_path: "artifacts/clf4/models/old4.onnx"
  run_id: "old-run"
  tau_conf: 0.61
  tau_entropy: 1.00
  fine_run_id: "old-fine"
  fuse_w_coarse: 0.35
"""


def test_replace_in_section_only_touches_its_own_section():
    """model.onnx_path 与 classifier4.onnx_path 同名：必须只改后者。"""
    out, ok = ce.replace_in_section(FAKE_CFG, "classifier4", "onnx_path", "new4.onnx")
    assert ok is True
    assert "  onnx_path: artifacts/models/old.onnx" in out          # model 段未被动
    assert "  onnx_path: new4.onnx" in out
    assert "old4.onnx" not in out


def test_replace_in_section_handles_quoted_and_plain_values():
    out, ok = ce.replace_in_section(FAKE_CFG, "classifier4", "run_id", "gcnet_eb3-s0v3")
    assert ok and '  run_id: gcnet_eb3-s0v3' in out
    out2, ok2 = ce.replace_in_section(out, "classifier4", "fuse_w_coarse", "0.2500")
    assert ok2 and "  fuse_w_coarse: 0.2500" in out2


def test_replace_in_section_reports_missing_key_instead_of_silently_passing():
    out, ok = ce.replace_in_section(FAKE_CFG, "classifier4", "definitely_absent", "1")
    assert ok is False
    assert out == FAKE_CFG


def test_replace_in_section_stops_at_next_top_level_key():
    """块外同名键不得被改到（classifier4 之后若还有别的段）。"""
    txt = FAKE_CFG + "server:\n  onnx_path: keep-me\n"
    out, ok = ce.replace_in_section(txt, "classifier4", "onnx_path", "new4.onnx")
    assert ok and "  onnx_path: keep-me" in out
    assert out.count("  onnx_path: new4.onnx") == 1

