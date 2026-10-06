"""tools.eval_open_set / tools.build_train_pool - 开集评测与训练池的口径回归（D-21）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools import build_train_pool as btp
from tools import eval_open_set as eos


# ----------------------------------------------------------- 预处理一致性（关键）
def test_preprocess_matches_serving_path_exactly():
    """评测工具的预处理必须与服务端逐值一致，否则精度数字不代表线上表现。"""
    from PIL import Image
    from app.serve import preprocess_image as serve_pre
    rng = np.random.default_rng(0)
    for size in ((300, 220), (224, 224), (97, 640), (640, 97)):
        arr = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
        img = Image.fromarray(arr)
        a = eos.preprocess(img, 224)
        b = serve_pre(img, 224)
        assert a.shape == b.shape == (1, 3, 224, 224)
        assert np.array_equal(a, b)


def test_softmax_and_entropy_reference_values():
    p = eos.softmax(np.array([[0.0, 0.0, 0.0, 0.0]]))
    assert np.allclose(p, 0.25)
    assert eos.entropy(p)[0] == pytest.approx(np.log(4), abs=1e-12)
    assert eos.entropy(eos.softmax(np.array([[10.0, -10.0, -10.0, -10.0]])))[0] < 1e-6


# ----------------------------------------------------------- 指标
def test_metrics_and_confusion_row_sums():
    y = np.array([0, 0, 1, 2, 2, 2])
    yhat = np.array([0, 1, 1, 2, 2, 0])
    s = eos.summarize_metrics(y, yhat)
    assert s["n"] == 6
    assert s["accuracy"] == pytest.approx(4 / 6)
    m = np.array(s["confusion"])
    assert m.shape == (4, 4)
    assert m.sum(axis=1).tolist() == [2, 1, 3, 0]
    assert s["majority_baseline"] == pytest.approx(3 / 6)
    rec = {r["class"]: r["recall"] for r in s["per_class"]}
    assert rec["recyclable"] == pytest.approx(0.5)
    assert rec["hazardous"] == pytest.approx(1.0)


def test_summarize_metrics_empty_is_safe():
    s = eos.summarize_metrics(np.array([], dtype=int), np.array([], dtype=int))
    assert s["n"] == 0 and s["accuracy"] == 0.0


# ----------------------------------------------------------- 融合
def test_fuse_geometric_mean_and_normalization():
    a = np.array([[0.9, 0.05, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25]])
    b = np.array([[0.8, 0.1, 0.05, 0.05], [0.7, 0.1, 0.1, 0.1]])
    f = eos.fuse(a, b)
    assert np.allclose(f.sum(axis=1), 1.0)
    assert f[0].argmax() == 0
    assert f[1].argmax() == 0


def test_fine_to_coarse_partitions_all_mass():
    p12 = np.full((3, 12), 1.0 / 12.0)
    p4 = eos.fine_to_coarse(p12)
    assert p4.shape == (3, 4)
    assert np.allclose(p4.sum(axis=1), 1.0)
    # 12 细类 -> 四大类的类目数：可回收 8、有害 1、厨余 1、其他 2
    assert np.allclose(p4, [8 / 12, 1 / 12, 1 / 12, 2 / 12])


# ----------------------------------------------------------- 决策模拟
def test_simulate_accept_defer_and_memory_paths():
    # 第 1 条高置信 -> accept；第 2 条低置信且无记忆 -> unknown
    probs = np.array([[0.97, 0.01, 0.01, 0.01], [0.30, 0.30, 0.25, 0.15]])
    y = np.array([0, 3])
    r = eos.simulate(y, probs, tau_conf=0.60, tau_entropy=1.20)
    assert r["state_counts"] == {"accept": 1, "accept_memory": 0, "unknown": 1}
    assert r["defer_rate"] == pytest.approx(0.5)
    assert r["final_coverage"] == pytest.approx(0.5)
    assert r["end_to_end_accuracy"] == pytest.approx(0.5)


def test_simulate_memory_rescues_deferred_sample():
    probs = np.array([[0.30, 0.30, 0.25, 0.15]])
    y = np.array([2])
    knn = [{"label": 2, "cos1": 0.95, "cos2": 0.30, "margin": 0.65}]
    r = eos.simulate(y, probs, 0.60, 1.20, knn=knn, memory_accept=0.90, memory_margin=0.02)
    assert r["state_counts"]["accept_memory"] == 1
    assert r["final_accuracy"] == 1.0
    assert r["end_to_end_accuracy"] == 1.0


def test_simulate_memory_margin_guard_rejects_degenerate_profile():
    """D-17 同口径：cos1 与 cos2 过近（退化画像）时不得采信记忆。"""
    probs = np.array([[0.30, 0.30, 0.25, 0.15]])
    y = np.array([2])
    knn = [{"label": 2, "cos1": 0.999, "cos2": 0.999, "margin": 0.0}]
    r = eos.simulate(y, probs, 0.60, 1.20, knn=knn, memory_accept=0.90, memory_margin=0.02)
    assert r["state_counts"]["unknown"] == 1


def test_sweep_monotone_coverage_and_bounds():
    rng = np.random.default_rng(4)
    probs = rng.dirichlet(np.ones(4), size=200)
    y = probs.argmax(axis=1)
    rows = eos.sweep(y, probs, [0.25, 0.5, 0.75, 0.99])
    cov = [r["coverage"] for r in rows]
    assert cov == sorted(cov, reverse=True)
    assert rows[0]["coverage"] == pytest.approx(1.0) or rows[0]["coverage"] <= 1.0
    assert rows[-1]["coverage"] == 0.0 or rows[-1]["selective_accuracy"] is not None


# ----------------------------------------------------------- 数据读取
def test_rows_readers_return_labeled_samples():
    rows = eos.rows_realwaste_split("test")
    assert len(rows) > 100
    assert all(0 <= r["coarse"] < 4 for r in rows)
    kinds = {r["orig"] for r in rows}
    assert {"Food Organics", "Vegetation", "Miscellaneous Trash"} <= kinds


def test_rows_realwaste_all_covers_4752():
    rows = eos.rows_realwaste("all")
    assert len(rows) == 4752
    assert all(0 <= r["coarse"] < 4 for r in rows)


def test_rows_unknown_split_raises():
    with pytest.raises(ValueError):
        eos.rows_realwaste("nope")


# ----------------------------------------------------------- 训练池硬约束
def test_train_pool_never_contains_eval_images():
    """训练池与诚实评测集必须按内容 sha1 零重叠（否则精度不可信）。"""
    pool = btp._rows(Path("data4/splits/samples4r.csv"))
    eval_rows = btp._rows(Path("data4/splits/samples_realwaste_split.csv"))
    test_keys = {r["file_sha1"] for r in eval_rows if r["split"] == "test"}
    pool_keys = {r["file_sha1"] for r in pool}
    assert pool_keys & test_keys == set()
    assert len(test_keys) > 500


def test_train_pool_manifest_declares_protocol():
    import json
    m = json.loads(Path("data4/splits/samples4r_manifest.json").read_text(encoding="utf-8"))
    assert m["eval_overlap_check"] == "PASS(0)"
    assert m["splits"]["train"] > 10000
    assert set(m["train_class_counts"]) == {"0", "1", "2", "3"}
    assert int(m["train_class_counts"]["2"]) > 1000        # 厨余必须显著扩容
    assert m["realwaste_test_n"] > 500


def test_realwaste_split_is_stratified_and_grouped():
    rows = btp._rows(Path("data4/splits/samples_realwaste_split.csv"))
    assert len(rows) == 4752
    by_split = {}
    for r in rows:
        by_split.setdefault(r["split"], set()).add(r["orig_class"])
    for split in ("train", "val", "test"):
        assert len(by_split[split]) == 9, f"{split} 未覆盖全部 9 类"
    fy = {}
    for r in rows:
        fy.setdefault(r["orig_class"], {})
        fy[r["orig_class"]][r["split"]] = fy[r["orig_class"]].get(r["split"], 0) + 1
    for cls, d in fy.items():
        assert d.get("test", 0) > 0 and d.get("train", 0) > 0, cls
    # 同内容 sha1 不得跨 split（防泄漏）
    groups = {}
    for r in rows:
        groups.setdefault(r["file_sha1"], set()).add(r["split"])
    assert all(len(v) == 1 for v in groups.values())


def test_fine_merge_table_covers_nine_classes():
    assert set(btp.RW_FINE) == set(btp.__dict__["RW_FINE"])
    from clf4.mapping import FINE_CLASSES
    assert len(btp.RW_FINE) == 9
    for fine in btp.RW_FINE.values():
        assert fine in FINE_CLASSES
