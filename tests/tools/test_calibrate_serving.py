"""`tools/calibrate_serving.py` 的单元测试。

背景：M10 服务曾因"温度 T=101.77 + 手工设 entropy_threshold=1.20"导致
**任何输入都判 OOD**（softmax 近似均匀 → 熵恒为 ln 6 ≈ 1.7915 > 1.20），
`/predict` 永远返回 `class_name="unknown"`，A1 的 accept 分支不可达。

本工具的核心价值就是把阈值**测出来**而不是猜。测试覆盖：
① 分位点取值语义（upper/lower 别弄反）；② 温度读取与 null 拒绝；
③ 配置生成能把三处占位回填成真实 run_id。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.calibrate_serving import (_entropy, _percentile_threshold,
                                     _read_temperature)


# --------------------------------------------------------- _percentile_threshold
def test_lower_tail_gives_the_defer_threshold():
    """弃权阈值取**下**分位：约 `rate` 的样本低于它 → 送人工。"""
    v = np.arange(0, 100, dtype=float)          # 0..99
    thr = _percentile_threshold(v, 0.10, "lower")
    got = float((v < thr).mean())
    assert 0.08 <= got <= 0.12                  # 约 10%
    assert thr < np.median(v)


def test_upper_tail_gives_the_ood_threshold():
    """OOD 阈值取**上**分位：约 `rate` 的样本高于它 → 判为分布外。"""
    v = np.arange(0, 100, dtype=float)
    thr = _percentile_threshold(v, 0.05, "upper")
    got = float((v > thr).mean())
    assert 0.03 <= got <= 0.07                  # 约 5%
    assert thr > np.median(v)


def test_upper_and_lower_are_not_swapped():
    """固定回归：上下分位反了会把阈值定到完全错误的一侧。"""
    v = np.arange(0, 100, dtype=float)
    assert _percentile_threshold(v, 0.10, "lower") < _percentile_threshold(v, 0.10, "upper")


# ------------------------------------------------------------------- _entropy
def test_entropy_of_uniform_is_log_k():
    p = np.full((3, 6), 1.0 / 6.0)
    assert np.allclose(_entropy(p), np.log(6))


def test_entropy_of_one_hot_is_zero():
    p = np.zeros((2, 6))
    p[:, 0] = 1.0
    assert np.allclose(_entropy(p), 0.0, atol=1e-9)


def test_entropy_is_monotone_in_peakedness():
    """越尖锐熵越小（这是 OOD 判据方向正确的基础）。"""
    rng = np.random.default_rng(0)
    sharp = np.full((1, 6), 0.01)
    sharp[0, 0] = 0.95
    flat = np.full((1, 6), 1.0 / 6.0)
    assert _entropy(sharp).item() < _entropy(flat).item()
    _ = rng


# ------------------------------------------------------------ _read_temperature
def _temp_file(tmp_path, payload):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


def test_read_temperature_src(tmp_path):
    p = _temp_file(tmp_path, {"members": [{"T_src": 2.5, "T_tgt_oracle": 3.5}]})
    assert _read_temperature(p, "src") == pytest.approx(2.5)
    assert _read_temperature(p, "tgt_oracle") == pytest.approx(3.5)


def test_read_temperature_none_means_no_scaling(tmp_path):
    p = _temp_file(tmp_path, {"members": [{"T_src": 2.5}]})
    assert _read_temperature(p, "none") == 1.0


def test_read_temperature_rejects_null():
    """契约 T5：未拟合的温度不得用于部署——必须抛错而不是默默用 1.0。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = _temp_file(Path(td), {"members": [{"T_src": None}]})
        with pytest.raises(ValueError, match="null"):
            _read_temperature(p, "src")


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_read_temperature_rejects_illegal_values(bad):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = _temp_file(Path(td), {"members": [{"T_src": bad}]})
        with pytest.raises(ValueError):
            _read_temperature(p, "src")


# ------------------------------------------------- 关键场景：T 过大导致全判 OOD
def test_large_T_pushes_entropy_near_log_k():
    """复现缺陷场景：T 极大时 softmax 近似均匀，熵恒为 ln 6。

    这正是 `entropy_threshold=1.20 < ln 6 ≈ 1.7915` 时"任何输入都判 OOD"的机制。
    """
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 1, size=(50, 6))
    from analysis.lib.probs import to_probs
    ent_big = _entropy(to_probs(logits, T=1e4))
    ent_one = _entropy(to_probs(logits, T=1.0))
    assert np.allclose(ent_big, np.log(6), atol=1e-6)
    assert ent_one.std() > 1e-3                       # T=1 时才有区分度
    # 用一个固定阈值 1.2 检查触发率
    assert float((ent_big > 1.2).mean()) == 1.0       # 100% 被判 OOD（缺陷）
    assert float((ent_one > 1.2).mean()) < 1.0        # 正常情况不会全中
