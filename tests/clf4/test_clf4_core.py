"""tests/clf4：映射 / 划分 / 数据 / 指标 四分类核心单测。"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from clf4 import mapping as M
from clf4.data import (Data4Error, category_counts, filter_split, inverse_frequency_weights,
                       load_samples)
from clf4.evaluate import confusion_matrix, per_class_prf, summarize_logits
from clf4.prepare import (Prepare4Error, assign_splits, detect_duplicate_content, prepare,
                          scan_dataset, split_leakage)
from clf4.synth import make_synthetic_tree


# ---------------------------------------------------------------- 映射
def test_mapping_covers_all_twelve_and_is_mutually_exclusive():
    M.assert_mapping_complete()
    assert len(M.FINE_CLASSES) == 12 and len(set(M.FINE_CLASSES)) == 12
    assert set(M.FINE_TO_CATEGORY) == set(M.FINE_CLASSES)
    for fine, cid in M.FINE_TO_CATEGORY.items():
        assert 0 <= cid < 4
    # 每个细类只属于一个大类（COVERED 无重复）
    flat = [f for cat in M.CATEGORY_KEYS for f in M.COVERED[cat]]
    assert sorted(flat) == sorted(M.FINE_CLASSES)


def test_mapping_matches_gbt_categories():
    assert M.FINE_TO_CATEGORY["battery"] == 1          # 有害垃圾
    assert M.FINE_TO_CATEGORY["biological"] == 2       # 厨余垃圾
    assert M.FINE_TO_CATEGORY["shoes"] == 3            # 其他垃圾（争议口径已注明）
    for f in ("cardboard", "paper", "plastic", "metal", "clothes",
              "brown-glass", "green-glass", "white-glass"):
        assert M.FINE_TO_CATEGORY[f] == 0              # 可回收物
    assert set(M.CATEGORY_COLORS) == set(M.CATEGORY_KEYS)


def test_coverage_gap_statement_is_explicit():
    note = M.coverage_note()
    assert "无覆盖" in note and "有害垃圾" in note
    assert len(M.UNCOVERED_NOTES) == 4
    assert M.mapping_table()[0]["fine"] == M.FINE_CLASSES[0]


# ---------------------------------------------------------------- 划分与去重
def _tree(tmp_path, per_class=10, size=32):
    root = tmp_path / "raw"
    make_synthetic_tree(root, per_class=per_class, size=size, seed=7)
    return root


def test_prepare_stratified_split_no_leakage(tmp_path):
    root = _tree(tmp_path)
    res = prepare(root, tmp_path / "splits", seed=0)
    rows = load_samples(tmp_path / "splits" / "samples4.csv")
    assert len(rows) == len(res.samples)
    counts = {s: len(filter_split(rows, s)) for s in ("train", "val", "test")}
    total = sum(counts.values())
    assert total == 12 * 10
    assert abs(counts["train"] / total - 0.70) < 0.12
    assert abs(counts["val"] / total - 0.15) < 0.10
    assert abs(counts["test"] / total - 0.15) < 0.10
    assert split_leakage(res.samples) == {}
    # 每个细类都被划到三个 split（分层）
    for fine in M.FINE_CLASSES:
        splits = {r["split"] for r in rows if r["fine_class"] == fine}
        assert splits == {"train", "val", "test"}


def test_prepare_is_deterministic_for_fixed_seed(tmp_path):
    root = _tree(tmp_path, per_class=6)
    a = prepare(root, tmp_path / "s1", seed=0)
    b = prepare(root, tmp_path / "s2", seed=0)
    key = lambda r: (r.sample_id, r.split)
    assert sorted(key(r) for r in a.samples) == sorted(key(r) for r in b.samples)


def test_duplicate_content_never_splits_across_train_test(tmp_path):
    """回归（D-16）：同 sha1 的图片必须整体落进同一 split。

    原实现按"样本"独立分配，实测 15 515 张里有 6 组同内容图片被拆到 train/test（测试集污染）。
    现按 sha1 分组分配：组是不可分割单元，split_leakage() 必须恒为空。
    """
    root = _tree(tmp_path, per_class=12)
    # 2 组同细类内复制 + 1 组跨细类复制
    shutil.copyfile(root / "paper" / "img_0000.jpg", root / "paper" / "img_0001.jpg")
    shutil.copyfile(root / "paper" / "img_0002.jpg", root / "paper" / "img_0003.jpg")
    shutil.copyfile(root / "metal" / "img_0000.jpg", root / "plastic" / "img_0000.jpg")
    anomalies = []
    samples, _ = scan_dataset(root, anomalies)
    assert len(detect_duplicate_content(samples)) >= 3
    assign_splits(samples, seed=0)
    assert split_leakage(samples) == {}, "同 sha1 图片被拆到不同 split（跨 split 泄漏）"
    by_sha: dict = {}
    for s in samples:
        by_sha.setdefault(s.file_sha1, set()).add(s.split)
    assert all(len(v) == 1 for v in by_sha.values())


def test_prepare_reports_zero_leakage_with_duplicates(tmp_path):
    """端到端口径：含重复内容的数据集 prepare 后 manifest 泄漏组必须为 0。"""
    root = _tree(tmp_path, per_class=10)
    shutil.copyfile(root / "trash" / "img_0000.jpg", root / "trash" / "img_0005.jpg")
    res = prepare(root, tmp_path / "splits", seed=0)
    assert split_leakage(res.samples) == {}
    import json
    manifest = json.loads((tmp_path / "splits" / "split_manifest4.json").read_text(encoding="utf-8"))
    assert manifest["cross_split_leakage_groups"] == 0


def test_duplicate_detection_flags_cross_class(tmp_path):
    root = _tree(tmp_path, per_class=4)
    dup = root / "paper" / "img_0000.jpg"
    shutil.copyfile(dup, root / "metal" / "img_0000.jpg")
    anomalies = []
    samples, per_fine = scan_dataset(root, anomalies)
    groups = detect_duplicate_content(samples)
    cross = [g for g in groups if g["cross_class"]]
    assert cross and set(cross[0]["fine_classes"]) == {"metal", "paper"}
    assert per_fine["paper"] == 4


def test_prepare_missing_dir_raises():
    with pytest.raises(Prepare4Error):
        prepare("no/such/dir", "out")


def test_unknown_class_dir_is_reported_not_silently_dropped(tmp_path):
    root = _tree(tmp_path, per_class=2)
    (root / "unknown_thing").mkdir()
    (root / "unknown_thing" / "a.jpg").write_bytes(b"x")
    anomalies = []
    scan_dataset(root, anomalies)
    assert any("unknown_thing" in a for a in anomalies)


# ---------------------------------------------------------------- 数据
def test_class_weights_are_inverse_frequency(tmp_path):
    rows = ([{"category_id": 0}] * 8 + [{"category_id": 1}] * 1
            + [{"category_id": 2}] * 1 + [{"category_id": 3}] * 2)
    w = inverse_frequency_weights(rows, normalize=False)
    # n=12, k=4 -> w0 = 12/(4*8) = 0.375, w1 = 12/(4*1) = 3.0
    assert w[0] == pytest.approx(0.375)
    assert w[1] == pytest.approx(3.0)
    assert w[1] > w[3] > w[0]


def test_class_weights_for_missing_class_is_zero():
    rows = [{"category_id": 0}] * 3 + [{"category_id": 3}] * 3
    w = inverse_frequency_weights(rows, normalize=False)
    assert w[1] == 0.0 and w[2] == 0.0 and w[0] > 0


def test_transforms_and_dataset_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    root = _tree(tmp_path, per_class=2, size=40)
    prepare(root, tmp_path / "splits", seed=0)
    rows = load_samples(tmp_path / "splits" / "samples4.csv")
    from clf4.data import Garbage4Dataset, build_transforms
    ds = Garbage4Dataset(rows, raw_root=root, image_size=32, train=False)
    x, y, i = ds[0]
    assert tuple(x.shape) == (3, 32, 32) and 0 <= y < 4 and i == 0
    assert len(ds.labels()) == len(rows)
    counts = category_counts(rows)
    assert sum(counts.values()) == len(rows)
    from PIL import Image
    pil = Image.open(root / rows[0]["rel_path"]).convert("RGB")
    for t in (build_transforms(32, True), build_transforms(32, False)):
        assert tuple(t(pil).shape) == (3, 32, 32)


def test_load_samples_rejects_missing_file(tmp_path):
    with pytest.raises(Data4Error):
        load_samples(tmp_path / "nope.csv")


# ---------------------------------------------------------------- 指标
def test_confusion_matrix_row_sums_equal_class_counts():
    y = [0, 0, 1, 2, 2, 2, 3]
    p = [0, 3, 1, 2, 2, 1, 3]
    cm = confusion_matrix(y, p)
    assert cm.sum(axis=1).tolist() == [2, 1, 3, 1]
    assert cm.sum() == len(y)


def test_metrics_match_sklearn_when_available():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=200)
    logits = rng.normal(size=(200, 4)) + np.eye(4)[y] * 1.5
    s = summarize_logits(logits, y)
    prf = per_class_prf(s["confmat"])
    assert s["accuracy"] == pytest.approx((logits.argmax(1) == y).mean())
    present = prf["support"] > 0
    assert s["macro_f1"] == pytest.approx(prf["f1"][present].mean())
    try:
        from sklearn.metrics import accuracy_score, f1_score
    except Exception:                                       # noqa: BLE001
        pytest.skip("sklearn 不可用")
    pred = logits.argmax(1)
    assert s["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert s["macro_f1"] == pytest.approx(
        f1_score(y, pred, labels=list(range(4)), average="macro", zero_division=0))
    assert s["weighted_f1"] == pytest.approx(
        f1_score(y, pred, labels=list(range(4)), average="weighted", zero_division=0))


def test_perfect_and_worst_predictions():
    y = np.array([0, 1, 2, 3])
    assert summarize_logits(np.eye(4) * 10, y)["macro_f1"] == pytest.approx(1.0)
    worst = np.full((4, 4), -10.0)
    worst[:, 0] = 10.0
    s = summarize_logits(worst, y)
    assert s["macro_f1"] < 0.2 and s["accuracy"] == 0.25
