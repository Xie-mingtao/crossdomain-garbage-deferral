"""tests/clf4：clf4.fuse —— 多证据通道**唯一**融合实现（D-21 合并副本后新增）。

为什么单测：融合公式的三个通道权重决定线上判定，历史上"评测一份、服务端一份"
是缺陷温床；合并后此处用闭式解把行为钉死，任何一侧改动都会立刻失败。
"""

from __future__ import annotations

import numpy as np
import pytest

from clf4.fuse import fuse, fuse_weighted


def test_equal_weights_is_geometric_mean():
    a = np.array([[0.9, 0.1], [0.2, 0.8]])
    b = np.array([[0.5, 0.5], [0.3, 0.7]])
    got = fuse(a, b)
    want = np.sqrt(a * b)
    want = want / want.sum(axis=1, keepdims=True)
    assert np.allclose(got, want)
    assert np.allclose(got.sum(axis=1), 1.0)


def test_weight_ratio_moves_result_toward_heavier_channel():
    a = np.array([0.9, 0.1])      # 偏向 0
    b = np.array([0.1, 0.9])      # 偏向 1
    heavy_a = fuse_weighted([(a, 3.0), (b, 1.0)])
    heavy_b = fuse_weighted([(b, 3.0), (a, 1.0)])
    assert heavy_a[0] > heavy_a[1] and heavy_b[1] > heavy_b[0]
    assert np.isclose(heavy_a[0], heavy_b[1])       # 对称性


def test_scale_invariance_of_weights():
    """权重只有相对比例有意义：整体放大不应改变结果。"""
    a, b = np.array([0.7, 0.3]), np.array([0.4, 0.6])
    x = fuse_weighted([(a, 1.0), (b, 2.0)])
    y = fuse_weighted([(a, 3.0), (b, 6.0)])
    assert np.allclose(x, y)


def test_supports_1d_and_2d():
    assert fuse(np.array([0.6, 0.4])).shape == (2,)
    assert fuse(np.array([[0.6, 0.4], [0.5, 0.5]])).shape == (2, 2)


def test_zero_probability_is_clipped_not_nan():
    got = fuse(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert np.all(np.isfinite(got))
    assert np.isclose(got.sum(), 1.0)


def test_errors_are_explicit():
    with pytest.raises(ValueError):
        fuse_weighted([])
    with pytest.raises(ValueError):
        fuse_weighted([(np.zeros((2, 3)), 1.0), (np.zeros((4, 3)), 1.0)])
    with pytest.raises(ValueError):
        fuse_weighted([(np.zeros((2, 3)), 1.0), (np.zeros((2, 3, 1)), 1.0)])
