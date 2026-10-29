"""tests/app4: T-L10 可靠性三件套（A 新颖度门 / B 温度标定 / C TTA 一致性门）。

全部离线：不联网、不依赖仓库里真实 ONNX 或 bank.npz（用临时小库与 mock session）。
"""

from __future__ import annotations

import io
import types

import numpy as np
import pytest

from app.novelty import NoveltyGate
from app.tta import consistency_ok, tta_probs
from tools.calibrate_temp import accuracy, ece, fit_temperature, nll


# ---------------------------------------------------------------- 夹具
def _make_bank(tmp_path, name="bank.npz", n=8, dim_in=16, pca=4, seed=0):
    """造一个与 tools.novelty_bank 同格式的小库（PCA 投影 + L2 归一化 + float16）。"""
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=dim_in).astype(np.float32)
    comp = np.linalg.qr(rng.normal(size=(dim_in, pca)))[0].T.astype(np.float32)
    emb = rng.normal(size=(n, dim_in)).astype(np.float32)
    z = (emb - mean) @ comp.T
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    labels = (np.arange(n) % 4).astype(np.int8)
    sha1 = np.asarray(["sha%04d" % i for i in range(n)])
    path = tmp_path / name
    np.savez_compressed(path, vectors=z.astype(np.float16), labels=labels, sha1=sha1,
                        pca_mean=mean, pca_comp=comp)
    return {"path": path, "emb": emb, "mean": mean, "comp": comp, "z": z,
            "labels": labels, "sha1": sha1}


def _png_bytes(color=(120, 60, 30), size=(96, 64)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _pattern_png_bytes(size=(90, 70)):
    """带空间梯度/色块的图：中心裁剪与整图缩放必然不同（纯色图两者会一样）。"""
    from PIL import Image

    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    arr[: h // 2, : w // 2, 2] = 230
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _MockSession:
    """onnxruntime InferenceSession 的最小替身：记录输入，按回调产生 logits。"""

    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def get_inputs(self):
        return [types.SimpleNamespace(name="input")]

    def get_outputs(self):
        return [types.SimpleNamespace(name="logits_coarse", shape=[None, 4])]

    def run(self, names, feeds):
        x = np.array(feeds["input"], copy=True)
        self.calls.append(x)
        out = np.asarray(self.fn(x, len(self.calls)), dtype=np.float32)
        # TTA 现在把三视图拼成一次 batch 前向；单行返回值自动铺满 batch
        if out.ndim == 2 and out.shape[0] == 1 and x.shape[0] > 1:
            out = np.repeat(out, x.shape[0], axis=0)
        return [out]


def _softmax_t(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- A. 新颖度门
def test_unavailable_bank_degrades_without_raising(tmp_path):
    gate = NoveltyGate({"bank_path": str(tmp_path / "nope.npz"), "tau_cos": 0.7})
    assert gate.available is False
    assert gate.available is False            # 幂等，不重复炸
    assert gate.n_bank == 0
    assert gate.error
    out = gate.score(np.zeros(16, dtype=np.float32))
    assert out["available"] is False
    assert out["cos1"] is None and out["cos2"] is None and out["margin"] is None
    assert out["novel"] is False              # 量不出来 -> 绝不拒识
    assert out["tau_cos"] == 0.7
    assert out["neighbors"] == []


def test_corrupt_bank_degrades_without_raising(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz at all")
    gate = NoveltyGate({"bank_path": str(bad)})
    assert gate.available is False
    assert isinstance(gate.score(np.zeros(4, dtype=np.float32)), dict)

    missing_keys = tmp_path / "missing.npz"
    np.savez_compressed(missing_keys, foo=np.zeros(3, dtype=np.float32))
    gate2 = NoveltyGate({"bank_path": str(missing_keys)})
    assert gate2.available is False


def test_score_ranges_and_top3_neighbors(tmp_path):
    bank = _make_bank(tmp_path)
    gate = NoveltyGate({"bank_path": str(bank["path"]), "tau_cos": 0.0})
    assert gate.available is True
    assert gate.n_bank == 8 and gate.dim == 16
    out = gate.score(bank["emb"][0])
    assert -1.0 - 1e-6 <= out["cos1"] <= 1.0 + 1e-6
    assert out["cos1"] >= out["cos2"]
    cos = [n["cos"] for n in out["neighbors"]]
    assert cos == sorted(cos, reverse=True) and len(cos) == 3
    for nb in out["neighbors"]:
        assert 0 <= nb["label"] <= 3
        assert isinstance(nb["sha1"], str) and nb["sha1"]
    assert out["margin"] == pytest.approx(out["cos1"] - out["cos2"])
    assert out["available"] is True and out["reason"] == "ok"
    assert out["novel"] is False


def test_novel_flips_at_tau(tmp_path):
    bank = _make_bank(tmp_path)
    # 用"库外查询"（随机向量，不是库内向量），cos1 < 1，才能把阈值卡在 cos1 两侧
    rng = np.random.default_rng(7)
    emb = rng.normal(size=16).astype(np.float32)
    cos1 = NoveltyGate({"bank_path": str(bank["path"]), "tau_cos": 0.0}).score(emb)["cos1"]
    assert cos1 < 0.999
    above = NoveltyGate({"bank_path": str(bank["path"]),
                         "tau_cos": cos1 + 1e-3}).score(emb)
    assert above["novel"] is True
    assert above["reason"] == "novelty_below_threshold"
    below = NoveltyGate({"bank_path": str(bank["path"]),
                         "tau_cos": cos1 - 1e-3}).score(emb)
    assert below["novel"] is False
    assert below["reason"] == "ok"


def test_pca_projection_consistency(tmp_path):
    bank = _make_bank(tmp_path)
    gate = NoveltyGate({"bank_path": str(bank["path"]), "tau_cos": 0.0})
    # 1) project() 必须等于 (emb-mean)@comp.T 后 L2 归一化
    z_manual = (bank["emb"] - bank["mean"]) @ bank["comp"].T
    z_manual = z_manual / np.linalg.norm(z_manual, axis=1, keepdims=True)
    np.testing.assert_allclose(gate.project(bank["emb"][0]), z_manual[:1], atol=1e-5)
    # 2) score 的 cos1 必须等于"手工投影后与库向量的最大点积"
    emb = bank["emb"][3]
    z = (emb - bank["mean"]) @ bank["comp"].T
    z = z / np.linalg.norm(z)
    manual_cos = float(np.max(bank["z"] @ z))
    assert gate.score(emb)["cos1"] == pytest.approx(manual_cos, abs=2e-3)  # 库存 float16


def test_accepts_1d_and_2d_embedding(tmp_path):
    bank = _make_bank(tmp_path)
    gate = NoveltyGate({"bank_path": str(bank["path"]), "tau_cos": 0.0})
    a = gate.score(bank["emb"][2])
    b = gate.score(bank["emb"][2][None, :])
    assert a["cos1"] == pytest.approx(b["cos1"], abs=1e-12)
    assert a["neighbors"][0]["sha1"] == b["neighbors"][0]["sha1"]


def test_bad_embedding_raises(tmp_path):
    bank = _make_bank(tmp_path)
    gate = NoveltyGate({"bank_path": str(bank["path"])})
    with pytest.raises(ValueError):
        gate.score(np.zeros(15, dtype=np.float32))                 # 维度不符
    with pytest.raises(ValueError):
        gate.score(np.full(16, np.nan, dtype=np.float32))          # NaN
    with pytest.raises(ValueError):
        gate.score(np.zeros((2, 16), dtype=np.float32))            # 批量不给


def test_bank_without_pca_is_supported(tmp_path):
    """兼容"已是模型空间、已归一化"的小库（没有 pca_mean/pca_comp）。"""
    rng = np.random.default_rng(3)
    vec = rng.normal(size=(5, 12)).astype(np.float32)
    vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    p = tmp_path / "raw.npz"
    np.savez_compressed(p, vectors=vec.astype(np.float16),
                        labels=np.asarray([0, 1, 2, 3, 0], dtype=np.int8),
                        sha1=np.asarray(["a", "b", "c", "d", "e"]))
    gate = NoveltyGate({"bank_path": str(p), "tau_cos": 0.0})
    assert gate.available is True and gate.dim == 12
    out = gate.score(vec[0])
    assert out["cos1"] == pytest.approx(1.0, abs=1e-3)
    assert out["neighbors"][0]["sha1"] == "a"


# ---------------------------------------------------------------- C. TTA
def test_tta_identical_views_are_consistent():
    logits = np.array([[2.0, 1.0, 0.0, -1.0]], dtype=np.float32)
    sess = _MockSession(lambda x, i: logits)
    from app.cascade import preprocess

    out = tta_probs(sess, preprocess, _png_bytes())
    assert out["probs"].shape == (4,)
    assert out["probs"].sum() == pytest.approx(1.0, abs=1e-6)
    assert out["agreement"] is True
    assert out["dev"] == pytest.approx(0.0, abs=1e-9)
    assert set(out["views"]) == {"center", "full", "flip"}
    assert all(v["label"] == 0 for v in out["views"].values())
    np.testing.assert_allclose(out["probs"], _softmax_t(logits)[0], atol=1e-6)
    assert isinstance(out["elapsed_ms"], float) and out["elapsed_ms"] >= 0.0
    assert consistency_ok(out) is True


def test_tta_disagreeing_views_break_agreement():
    def fn(x, i):
        n = int(x.shape[0]) if np.ndim(x) == 4 else 1
        vec = np.zeros((n, 4), dtype=np.float32)
        vec[np.arange(n), np.arange(n) % 4] = 5.0
        return vec

    sess = _MockSession(fn)
    from app.cascade import preprocess

    out = tta_probs(sess, preprocess, _png_bytes(), views=("center", "full", "flip"))
    labels = [v["label"] for v in out["views"].values()]
    assert len(set(labels)) > 1
    assert out["agreement"] is False
    assert out["dev"] > 0.0
    assert consistency_ok(out) is False
    # probs 必须是逐视图 softmax 的均值（不是 logits 平均再 softmax）
    per_view = [_softmax_t((np.eye(4)[(i - 1) % 4] * 5.0).reshape(1, 4))[0]
                for i in range(1, 4)]
    np.testing.assert_allclose(out["probs"], np.mean(per_view, axis=0), atol=1e-6)


def test_tta_view_construction_matches_spec():
    def fn(x, i):
        return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    sess = _MockSession(fn)
    from app.cascade import preprocess

    img = _pattern_png_bytes(size=(90, 70))
    out = tta_probs(sess, preprocess, img, image_size=224)
    assert len(sess.calls) == 1                      # 三视图合并为一次 batch 前向
    batch = sess.calls[0]
    assert batch.shape[0] == 3
    center, full, flip = batch[0:1], batch[1:2], batch[2:3]
    np.testing.assert_allclose(center, preprocess(img, 224), atol=1e-6)
    np.testing.assert_allclose(flip, center[:, :, :, ::-1], atol=1e-6)
    assert not np.allclose(full, center)                 # 整图缩放 != 中心裁剪
    assert full.shape == center.shape == (1, 3, 224, 224)
    assert out["views"]["full"]["conf"] > 0.0


def test_tta_single_view_and_bad_views():
    def fn(x, i):
        return np.array([[3.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    sess = _MockSession(fn)
    from app.cascade import preprocess

    out = tta_probs(sess, preprocess, _png_bytes(), views=("center",))
    assert out["agreement"] is True and out["dev"] == 0.0
    assert list(out["views"]) == ["center"]
    with pytest.raises(ValueError):
        tta_probs(sess, preprocess, _png_bytes(), views=("center", "zoom"))
    with pytest.raises(ValueError):
        tta_probs(sess, preprocess, _png_bytes(), views=())


# ---------------------------------------------------------------- B. 温度标定
def _overconfident_set(n=2000, scale=3.0, seed=0):
    """按"真实温度 = scale"生成过自信数据：模型 logits = z*/scale（比贝叶斯最优锐 scale 倍）。

    关键是标签由 softmax(z*) 采样而非取 argmax —— 模型会犯一部分错，T>1 才能降 NLL。
    """
    rng = np.random.default_rng(seed)
    z_star = rng.normal(0.0, 2.0, size=(n, 4))
    p = _softmax_t(z_star)
    u = rng.random((n, 1))
    y = (p.cumsum(axis=1) < u).sum(axis=1).clip(0, 3).astype(np.int64)
    logits = z_star * scale                              # 过自信模型（真实最优 T ≈ scale）
    return logits, y


def test_temperature_reduces_nll_on_overconfident_logits():
    logits, y = _overconfident_set()
    before = nll(logits, y, 1.0)
    fit = fit_temperature(logits, y)
    after = nll(logits, y, fit["T"])
    assert fit["T"] > 1.0                                # 过自信 -> 降温（T>1）
    assert after < before
    assert accuracy(logits, y, 1.0) == accuracy(logits, y, fit["T"])


def test_temperature_reduces_ece_and_stays_in_range():
    logits, y = _overconfident_set(seed=1)
    fit = fit_temperature(logits, y)
    before = ece(_softmax_t(logits), y)
    after = ece(_softmax_t(logits / fit["T"]), y)
    assert 0.0 <= before["ece"] <= 1.0 and 0.0 <= after["ece"] <= 1.0
    assert after["ece"] < before["ece"]
    assert len(after["bins"]) == 15
    assert sum(b["n"] for b in after["bins"]) == len(y)


def test_temperature_fit_identity_when_nll_already_flat():
    """全零 logits：概率与 T 无关（均匀），NLL 恒定 —— 拟合不应崩或发散。"""
    logits = np.zeros((50, 4), dtype=np.float64)
    y = np.arange(50) % 4
    fit = fit_temperature(logits, y)
    assert 0.05 <= fit["T"] <= 20.0
    assert nll(logits, y, fit["T"]) == pytest.approx(nll(logits, y, 1.0), abs=1e-6)


def test_nll_rejects_bad_temperature():
    logits, y = _overconfident_set(n=20)
    with pytest.raises(ValueError):
        nll(logits, y, 0.0)
    with pytest.raises(ValueError):
        nll(logits, y, float("nan"))
