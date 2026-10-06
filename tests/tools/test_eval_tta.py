"""tests/tools：T30 多视图/新照片域评测工具的最小契约。

这些断言锁的是**口径**，不是具体数值：
- 逐字对齐训练 eval 的预处理（否则新照片数字与训练报告不可比）；
- 视图选择必须是显式白名单（错拼不能被静默当成 none）；
- macro-F1 缺失类按 0 计（与 T8 同口径）；
- 域选择必须严格按 (dataset, split)，不能把 train 混进 test。
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import tools.eval_tta as et


def test_view_tensor_matches_training_eval_preprocess():
    """none 视图必须与 clf4.data 的评测变换逐值一致（同一张图同一口径）。"""
    import torch
    from clf4.data import build_transforms

    rng = np.random.default_rng(0)
    img = Image.fromarray((rng.random((300, 400, 3)) * 255).astype(np.uint8))
    mine = et.view_tensor(img, 224, "none")
    ref = build_transforms(224, train=False)(img).numpy()
    assert mine.shape == ref.shape == (3, 224, 224)
    assert np.allclose(mine, ref, atol=1e-6)


def test_hflip_view_is_exact_mirror_of_none_view():
    rng = np.random.default_rng(1)
    img = Image.fromarray((rng.random((256, 256, 3)) * 255).astype(np.uint8))
    a = et.view_tensor(img, 224, "none")
    b = et.view_tensor(img, 224, "hflip")
    assert np.allclose(b, a[:, :, ::-1], atol=1e-6)


def test_whole_view_keeps_full_frame():
    """whole 视图不做裁剪：极端宽高比的图也不会丢掉画面两端。"""
    rng = np.random.default_rng(2)
    img = Image.fromarray((rng.random((100, 900, 3)) * 255).astype(np.uint8))
    v = et.view_tensor(img, 224, "whole")
    assert v.shape == (3, 224, 224)
    none_v = et.view_tensor(img, 224, "none")
    assert not np.allclose(v, none_v)


def test_domain_selection_is_strict_about_dataset_and_split():
    rows = [
        {"dataset": "household30", "split": "test", "rel_path": "a/real_world/x.png",
         "category_id": 0},
        {"dataset": "household30", "split": "train", "rel_path": "a/default/y.png",
         "category_id": 1},
        {"dataset": "garbage12", "split": "test", "rel_path": "b/z.jpg", "category_id": 2},
    ]
    got = et.select_domain(rows, "household30", "test")
    assert [r["category_id"] for r in got] == [0]
    got = et.select_domain(rows, "household30", "test", "real_world")
    assert [r["category_id"] for r in got] == [0]
    with pytest.raises(et.EvalError):
        et.select_domain(rows, "household30", "test", "default")
    with pytest.raises(et.EvalError):
        et.select_domain(rows, "household30", "val")


def test_macro_f1_counts_absent_classes_as_zero():
    """只有两类有样本时，macro-F1 仍按 4 类平均（与 T8 同口径，不能私自改分母）。"""
    cm = np.zeros((4, 4), dtype=np.int64)
    cm[0, 0] = 5
    cm[1, 1] = 5
    m = et.metrics(cm)
    assert m["acc"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(0.5)
    assert m["support"] == [5, 5, 0, 0]


def test_unknown_view_is_rejected_not_silently_treated_as_none():
    """错拼的视图名必须报错退出（2），不能静默降级成 none 把口径搞乱。"""
    assert et.main(["--run", "x", "--views", "flipx", "--domain", "a:b"]) == 2


def test_empty_views_is_rejected():
    assert et.main(["--run", "x", "--views", "", "--domain", "a:b"]) == 2