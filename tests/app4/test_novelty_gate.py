"""tests/app4：D-28 新颖度门（kNN 库 top-1 余弦作为拒识证据）。

为什么单独设门：acc-floor 标定会把 ``tau_conf`` 压到网格下界（实测 ~0.30），
弃权率随之降到 0.3% —— 于是「训练库里根本没有的物体」也会被自信地答成某个已知类
（用户实拍不锈钢盆/库外物品反馈的根因）。``cos1`` 衡量「上传图在训练池里有没有近亲」，
与置信度是两个独立信号；即使融合权重把它设为 0（不参与打分），它作为**拒识证据**依然有效。
"""

from __future__ import annotations

import pytest

from tests.app4._helpers4 import EMBED_DIM, c4_config, jpg, tiny_onnx_logits_emb
from tests.app4.test_evidence_fusion import _make_bank        # 复用同一建库夹具


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4nov")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


def _svc(tmp_path, onnx4, bank=None, **over):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    over.setdefault("evidence_fusion", True)
    # 把置信度/熵门关掉，保证只有新颖度门可能触发（隔离被测信号）
    over.setdefault("tau_conf", 0.0)
    over.setdefault("tau_entropy", 99.0)
    if bank is not None:
        over.setdefault("knn_bank", str(bank))
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image)


def _base_cos1(tmp_path, onnx4, bank):
    """先量出该图与库的 top-1 余弦，再据此设阈值 —— 避免把断言写死在具体数值上。"""
    svc = _svc(tmp_path, onnx4, bank)                    # memory_novelty_cos 缺省 0.0
    out = svc.classify(jpg((200, 60, 60)))
    assert out["decision"]["state"] == "accept"
    return float(out["evidence"]["knn"]["cos1"])


def test_gate_off_by_default_keeps_accept(tmp_path, onnx4):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    cos1 = _base_cos1(tmp_path / "a", onnx4, bank)
    assert 0.0 <= cos1 <= 1.0


def test_gate_above_cos1_defers_to_human(tmp_path, onnx4):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    cos1 = _base_cos1(tmp_path / "a", onnx4, bank)
    tau = min(0.999999, cos1 + 0.05)
    svc = _svc(tmp_path / "b", onnx4, bank, memory_novelty_cos=tau)
    out = svc.classify(jpg((200, 60, 60)))
    assert out["evidence"]["knn"]["cos1"] < tau
    assert out["decision"]["state"] == "unknown"
    assert out["decision"]["needs_review"] is True
    assert out["decision"]["assert_note"] == "novelty_below_threshold"
    assert out["decision"]["reason"] == "novelty_below_threshold"
    assert out["decision"]["label"].startswith("无法识别")
    assert "相似" in out["decision_reason_zh"]


def test_gate_below_cos1_keeps_accept(tmp_path, onnx4):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    cos1 = _base_cos1(tmp_path / "a", onnx4, bank)
    svc = _svc(tmp_path / "b", onnx4, bank, memory_novelty_cos=max(0.0, cos1 - 0.05))
    out = svc.classify(jpg((200, 60, 60)))
    assert out["decision"]["state"] == "accept"
    assert out["decision"]["assert_note"] is None


def test_gate_cannot_fire_without_a_bank(tmp_path, onnx4):
    """库不可用时 cos1 不存在，门必须保持沉默 —— 绝不能因为「量不出来」就拒识全部图片。"""
    # 显式指向不存在的库：不能依赖仓库里恰好存在默认库（否则测不到"库不可用"这条路径）
    svc = _svc(tmp_path, onnx4, bank=None, memory_novelty_cos=0.99,
               knn_bank=str(tmp_path / "no-such-bank.npz"))
    out = svc.classify(jpg((200, 60, 60)))
    assert out["decision"]["state"] == "accept"
    assert out["fallback_detail"]["knn_bank_loaded"] is False


def test_card_exposes_the_gate(tmp_path, onnx4):
    bank = _make_bank(tmp_path / "bank.npz", onnx4, 32, label=0)
    on = _svc(tmp_path / "a", onnx4, bank, memory_novelty_cos=0.55)
    g = on.card()["novelty_gate"]
    assert g["enabled"] is True and g["memory_novelty_cos"] == 0.55
    assert on.card()["decision_policy"]["memory_novelty_cos"] == 0.55
    off = _svc(tmp_path / "b", onnx4, bank)
    assert off.card()["novelty_gate"]["enabled"] is False