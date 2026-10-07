# -*- coding: utf-8 -*-
"""tests.tools.test_fusion_sweep - 融合权重选择工具的单元测试（无数据/无 ONNX/无 CLIP）。

重点断言
--------
1. 网格搜索的 argmax **必须**与 ``clf4.fuse.fuse_weighted`` 的 argmax 逐位一致 ——
   否则"标定用一条公式、部署用另一条"的老缺陷（D-22）会以新形式复发。
2. ``set_yaml_key`` 必须在**段内有界**替换：``app.yaml`` 里
   ``model.onnx_path`` 与 ``classifier4.onnx_path`` 同名，越界会改错对象（D-27）。
3. ``VIEW_SETS`` 必须与 ``clf4.clip_zoo`` 的常量同源，防止视图口径悄悄漂移。
"""

from __future__ import annotations

import numpy as np

from clf4.fuse import fuse_weighted
from tools import fusion_sweep as fs


def _onehot(label, n=4, hi=0.7, lo=0.1):
    p = np.full((len(label), n), lo, dtype=np.float64)
    p[np.arange(len(label)), label] = hi
    return p / p.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ 指标
def test_macro_f1_analytic():
    """宏平均在**全部 4 类**上取（缺席类记 0）——与 tools.eval_clip4._metrics 同口径。"""
    y = np.array([0, 1, 2, 3])
    assert fs._macro_f1(y, y) == 1.0
    # 全判类 0：类0 P=0.25 R=1 -> F1=0.4；类1/2/3 F1=0 -> 均值 0.1
    assert abs(fs._macro_f1(y, np.zeros(4, dtype=int)) - 0.1) < 1e-9
    # 只有两类出现时，另外两类按 F1=0 计入 -> 完美也只能得 0.5（口径一致性证据）
    y2 = np.array([0, 0, 1, 1])
    assert fs._macro_f1(y2, y2) == 0.5


def test_accuracy_and_balanced_differ_under_imbalance():
    y = np.array([0] * 10 + [1])
    yhat = np.array([0] * 11)
    assert fs._accuracy(y, yhat) == 10 / 11
    assert abs(fs._balanced(y, yhat) - 0.5) < 1e-12


def test_metrics_block_counts():
    y = np.array([0, 0, 1, 1])
    p = _onehot(np.array([0, 1, 1, 1]))
    m = fs.metrics_block(p, y)
    assert m["n"] == 4 and m["accuracy"] == 0.75
    assert m["per_class"]["0"]["n"] == 2 and m["per_class"]["0"]["recall"] == 0.5
    assert m["per_class"]["1"]["pred_n"] == 3 and m["per_class"]["1"]["recall"] == 1.0
    assert m["per_class"]["2"]["n"] == 0 and m["per_class"]["2"]["recall"] == 0.0


def test_score_of_objectives():
    y = np.array([0] * 10 + [1])
    yhat = np.array([0] * 11)
    assert fs.score_of("acc", y, yhat) == 10 / 11
    assert fs.score_of("balanced", y, yhat) == 0.5
    assert fs.score_of("macro_f1", y, yhat) == fs._macro_f1(y, yhat)


# ------------------------------------------------------------------ 网格搜索
def test_grid_search_drops_a_misleading_channel():
    """A 弱但正确、B 强但错误 -> B 的权重必须被压到 0。"""
    y = np.tile(np.arange(4), 10)
    good = _onehot(y, hi=0.55, lo=0.15)
    bad = _onehot((y + 1) % 4, hi=0.9, lo=0.0333)
    dom = {"y": y, "good": good, "bad": bad}

    class A:
        objective = "macro_f1"
        grid = "0,0.25,0.5,1"
    w, sc, n = fs.grid_search(dom, ["good", "bad"], A(), min_active=1)
    assert w["bad"] == 0.0, w
    assert w["good"] > 0.0
    assert abs(sc - 1.0) < 1e-12 and n >= 1


def test_min_active_blocks_single_channel_solutions():
    """min_active=2 是服务可部署形态；=1 才允许单通道（诊断上界）。"""
    y = np.array([0, 1] * 20)
    good = _onehot(y, hi=0.55, lo=0.15)
    bad = _onehot(1 - y, hi=0.9, lo=0.0333)
    dom = {"y": y, "good": good, "bad": bad}

    class A:
        objective = "macro_f1"
        grid = "0,0.25,0.5,1"
    w1, s1, _ = fs.grid_search(dom, ["good", "bad"], A(), min_active=1)
    w2, s2, _ = fs.grid_search(dom, ["good", "bad"], A(), min_active=2)
    assert sorted(k for k, v in w1.items() if v > 0) == ["good"]
    assert all(v > 0 for v in w2.values())          # 两条通道都必须非零
    assert s1 >= s2                                  # 放宽约束不可能更差


def test_grid_search_requires_two_active_channels():
    y = np.array([0, 1] * 5)
    dom = {"y": y, "a": _onehot(y), "b": _onehot(y)}

    class A:
        objective = "macro_f1"
        grid = "0,1"
    # 只有 2 条通道却要求 >= 3 条非零 -> 没有任何合法候选
    try:
        fs.grid_search(dom, ["a", "b"], A(), min_active=3)
        raised = False
    except SystemExit:
        raised = True
    assert raised, "活性通道数达不到下限时应判为无合法候选"


# ------------------------------------------------------------------ 与部署同解（关键）
def test_grid_argmax_equals_fuse_weighted():
    """网格搜索用的加权 log 求和，必须与部署 fuse_weighted 的 argmax 逐位一致。"""
    rng = np.random.default_rng(7)
    for trial in range(20):
        n = 40
        y = rng.integers(0, 4, n)
        dom = {"y": y}
        for c in ("a", "b", "c"):
            p = rng.random((n, 4)) + 1e-3
            dom[c] = p / p.sum(axis=1, keepdims=True)

        class A:
            objective = "macro_f1"
            grid = "0,0.25,0.5,1,2"
        w, _, _ = fs.grid_search(dom, ["a", "b", "c"], A())
        # 网格搜索的判定
        S = sum(w[c] * np.log(np.clip(dom[c], 1e-12, 1.0))
                for c in ("a", "b", "c") if w[c] > 0)
        mine = S.argmax(axis=1)
        # 部署实现（加权几何平均）
        pairs = [(dom[c], w[c]) for c in ("a", "b", "c") if w[c] > 0]
        theirs = fuse_weighted(pairs).argmax(axis=1)
        assert np.array_equal(mine, theirs), (trial, mine, theirs)


def test_fused_with_matches_fuse_weighted_probabilities():
    rng = np.random.default_rng(11)
    dom = {"y": np.array([0, 1])}
    for c in ("a", "b"):
        p = rng.random((2, 4)) + 1e-3
        dom[c] = p / p.sum(axis=1, keepdims=True)
    w = {"a": 0.25, "b": 1.0}
    got = fs.fused_with(dom, ["a", "b"], w)
    exp = fuse_weighted([(dom["a"], 0.25), (dom["b"], 1.0)])
    assert np.allclose(got, exp, atol=0, rtol=0)


def test_fused_with_single_channel_is_identity():
    dom = {"y": np.array([0]), "a": _onehot(np.array([0]))}
    got = fs.fused_with(dom, ["a"], {"a": 1.0})
    assert np.allclose(got, dom["a"])


# ------------------------------------------------------------------ pooled
def test_pooled_concatenates_channel_and_labels():
    d1 = {"y": np.array([0]), "a": np.ones((1, 4))}
    d2 = {"y": np.array([1, 2]), "a": np.zeros((2, 4))}
    out = fs.pooled([d1, d2], ["a"])
    assert out["a"].shape == (3, 4) and out["y"].tolist() == [0, 1, 2]


# ------------------------------------------------------------------ yaml 回填
CFG = "model:\n  onnx_path: a.onnx\nclassifier4:\n  enabled: true\n  fuse_w_coarse: 0.5000  # keep me\n  fuse_w_knn: 0.2500\nfine4:\n  fuse_w_coarse: 9.9999\n"


def test_set_yaml_key_is_section_scoped():
    out, hit = fs.set_yaml_key(CFG, "classifier4", "fuse_w_coarse", "0.3125")
    assert hit
    lines = out.split("\n")
    assert "  fuse_w_coarse: 0.3125  # keep me" in lines        # 段内已改、注释保留
    assert "  fuse_w_coarse: 9.9999" in lines                   # 别的段一字未动
    assert "  onnx_path: a.onnx" in lines


def test_set_yaml_key_reports_miss():
    out, hit = fs.set_yaml_key(CFG, "classifier4", "fuse_w_nope", "1")
    assert not hit and out == CFG


def test_set_yaml_key_stops_at_next_top_level_section():
    out, hit = fs.set_yaml_key(CFG, "fine4", "fuse_w_coarse", "0.1")
    assert hit
    assert "  fuse_w_coarse: 0.1" in out.split("\n")


def test_read_section_keys_scoped_and_typed(tmp_path):
    p = tmp_path / "app.yaml"
    p.write_text(CFG, encoding="utf-8")
    got = fs.read_section_keys(str(p), "classifier4", "fuse_w_")
    assert got == {"fuse_w_coarse": 0.5, "fuse_w_knn": 0.25}
    assert fs.read_section_keys(str(tmp_path / "nope.yaml"), "x", "y") == {}


# ------------------------------------------------------------------ 口径同源
def test_view_sets_match_clip_zoo():
    from clf4 import clip_zoo as cz
    assert fs.VIEW_SETS["center"] == cz.VIEW_SET_CENTER
    assert fs.VIEW_SETS["flip"] == cz.VIEW_SET_FLIP
    assert fs.VIEW_SETS["full"] == cz.VIEW_SET_FULL
    assert fs.VIEW_SETS["all"] == cz.VIEW_SET_ALL


def test_channel_names_match_service_keys():
    """通道名必须与 app/classify4.py::_evidence 的权重键一致。"""
    import io
    from pathlib import Path
    src = io.open(Path(__file__).resolve().parents[2] / "app" / "classify4.py",
                  encoding="utf-8").read()
    for c in fs.CHANNELS:
        assert ('"fuse_w_%s"' % c) in src, c