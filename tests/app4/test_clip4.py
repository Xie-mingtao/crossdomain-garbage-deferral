# -*- coding: utf-8 -*-
"""tests/app4：D-39/D-40 CLIP 零样本通道（开放词表 + 多视图）。

为什么必须单测：
1. ``clip_predict`` 被设计成「任何异常都返回 None」——这是**故意**的降级策略，
   但也意味着配置写错（键名笔误、权重路径空）时会**静默失效**。必须用测试把
   「静默失效」钉成可观测行为。
2. 多视图（D-40）是本轮提升手机近拍照准确率的主要手段，视图名解析与透传
   一旦回归，界面上的物体名与拒识门会一起失效，而主链路不会报错。
3. 偏置（bias）来自 ``tools/eval_clip4`` 的落盘 json，服务端只负责读取应用；
   读取失败必须等于「不校正」，绝不能等于「随机校正」。
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.app4._helpers4 import c4_config, jpg, tiny_onnx_logits_emb


# --------------------------------------------------------------- 单元：偏置读取
def test_load_bias_returns_none_for_missing_path():
    from app.clip4 import load_bias, reset_singletons
    reset_singletons()
    assert load_bias("") is None
    assert load_bias("artifacts/clip/__definitely_missing__.json") is None


def test_load_bias_parses_valid_json(tmp_path):
    from app.clip4 import load_bias, reset_singletons
    reset_singletons()
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"bias": [1.0, -0.5, 0.25, 0.0]}), encoding="utf-8")
    got = load_bias(str(p))
    assert got is not None and np.allclose(got, [1.0, -0.5, 0.25, 0.0])


def test_load_bias_rejects_wrong_shape_and_nonfinite(tmp_path):
    """形状/取值不合法必须退化为「不校正」，不能半应用。"""
    from app.clip4 import load_bias, reset_singletons
    reset_singletons()
    bad_shape = tmp_path / "s.json"
    bad_shape.write_text(json.dumps({"bias": [1.0, 2.0]}), encoding="utf-8")
    assert load_bias(str(bad_shape)) is None
    nan = tmp_path / "n.json"
    nan.write_text(json.dumps({"bias": [0.0, float("nan"), 0.0, 0.0]}), encoding="utf-8")
    assert load_bias(str(nan)) is None


def test_load_bias_accepts_eval_clip4_nested_layout(tmp_path):
    """tools/eval_clip4 把偏置写在 fit.bias 下；只认顶层 bias 会让服务端**静默不校正**。

    这是 D-40 实测到的真实缺陷：configs/app.yaml 指向偏置文件，形状检查却永远拿不到值，
    表现为「配置写了、行为没变」。此处把两种落盘格式都钉住。
    """
    from app.clip4 import load_bias, reset_singletons
    reset_singletons()
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({
        "weights": "artifacts/clip/ViT-B-32.pt", "tta": True,
        "fit": {"datasets": ["household30:val"], "n": 2184, "objective": "macro_f1",
                "bias": [1.0, -2.5, 0.25, 0.75]}}), encoding="utf-8")
    got = load_bias(str(nested))
    assert got is not None and np.allclose(got, [1.0, -2.5, 0.25, 0.75])


def test_load_bias_nested_wrong_shape_is_rejected(tmp_path):
    from app.clip4 import load_bias, reset_singletons
    reset_singletons()
    p = tmp_path / "n.json"
    p.write_text(json.dumps({"fit": {"bias": [1.0, 2.0, 3.0]}}), encoding="utf-8")
    assert load_bias(str(p)) is None


# --------------------------------------------------------------- 单元：clip_predict
class _FakeClip:
    """假 CLIP：记录调用参数并把输入的 class_logits 原样回放。"""

    def __init__(self, logits=(0.0, 0.0, 0.0, 0.0), obj_cos=0.31):
        self.logits = np.asarray(logits, dtype=np.float64)
        self.obj_cos = obj_cos
        self.calls: list[tuple] = []

    def predict(self, img, topk: int = 5):
        self.calls.append(("predict", topk))
        return self._out()

    def predict_views(self, img, views=None, topk: int = 5):
        self.calls.append(("predict_views", tuple(views or ()), topk))
        return self._out()

    def _out(self):
        return {"class_logits": self.logits, "probs": np.array([0.25] * 4),
                "label": 0, "conf": 0.25,
                "obj_top": [{"key": "steel_pot", "zh": "不锈钢锅/盆", "en": "steel pot",
                             "coarse": "recyclable", "cid": 0, "cos": self.obj_cos}],
                "obj_cos": self.obj_cos, "obj_best_key": "steel_pot",
                "obj_best_zh": "不锈钢锅/盆"}


def _with_fake(monkeypatch, fake):
    import app.clip4 as m
    monkeypatch.setattr(m, "get_clip", lambda *a, **k: fake)
    m.reset_singletons()
    return m


def test_clip_predict_disabled_returns_none(monkeypatch):
    fake = _FakeClip()
    m = _with_fake(monkeypatch, fake)
    assert m.clip_predict({"clip_enabled": False}, jpg()) is None
    assert fake.calls == []                      # 关闭时不得有任何推理开销


def test_clip_predict_missing_weights_degrades_to_none():
    """真实 ClipZeroShot 权重缺失 -> ClipError -> 被吞成 None（主链路必须继续）。"""
    from app.clip4 import clip_predict, reset_singletons
    reset_singletons()
    cfg = {"clip_enabled": True, "clip_weights": "artifacts/clip/__missing__.pt",
           "clip_topk": 3}
    assert clip_predict(cfg, jpg()) is None


def test_clip_predict_applies_bias_from_file(monkeypatch, tmp_path):
    fake = _FakeClip(logits=(0.0, 0.0, 0.0, 0.0))
    m = _with_fake(monkeypatch, fake)
    bias = tmp_path / "b.json"
    bias.write_text(json.dumps({"bias": [0.0, 3.0, 0.0, 0.0]}), encoding="utf-8")
    out = m.clip_predict({"clip_enabled": True, "clip_bias": str(bias),
                          "clip_weights": "w.pt", "clip_topk": 3}, jpg())
    assert out is not None
    assert out["bias_applied"] is True
    assert out["label"] == 1                     # 偏置把第 1 类顶上去
    assert abs(sum(out["probs"]) - 1.0) < 1e-9


def test_clip_predict_without_bias_is_unbiased(monkeypatch):
    fake = _FakeClip(logits=(0.5, 0.4, 0.3, 0.2))
    m = _with_fake(monkeypatch, fake)
    out = m.clip_predict({"clip_enabled": True, "clip_weights": "w.pt",
                          "clip_topk": 3}, jpg())
    assert out["bias_applied"] is False
    assert out["label"] == 0 and out["views"] == ["center"]


def test_clip_predict_parses_multi_views(monkeypatch):
    """clip_views 必须被解析成视图元组并透传，且回显在 payload（界面/日志可核对）。"""
    fake = _FakeClip()
    m = _with_fake(monkeypatch, fake)
    out = m.clip_predict({"clip_enabled": True, "clip_weights": "w.pt", "clip_topk": 2,
                          "clip_views": "center, full ,full_flip"}, jpg())
    assert out["views"] == ["center", "full", "full_flip"]
    assert fake.calls == [("predict_views", ("center", "full", "full_flip"), 2)]


def test_clip_predict_blank_views_uses_single_view(monkeypatch):
    fake = _FakeClip()
    m = _with_fake(monkeypatch, fake)
    out = m.clip_predict({"clip_enabled": True, "clip_weights": "w.pt", "clip_topk": 3,
                          "clip_views": "  ,  "}, jpg())
    assert out["views"] == ["center"]
    assert fake.calls == [("predict", 3)]


# --------------------------------------------------------------- 集成：服务侧
@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4clip")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


def _svc(tmp_path, onnx4, **over):
    from app.classify4 import Classifier4Service
    from app.review_store import ReviewStore
    from app.serve import decode_image, preprocess_image
    from tests.app4._helpers4 import EMBED_DIM
    over.setdefault("evidence_fusion", True)
    over.setdefault("tau_conf", 0.0)
    over.setdefault("tau_entropy", 99.0)
    # 必须隔离 kNN 库：缺省会加载 artifacts/clf4/knn/bank_v3.npz（1536 维真实库），
    # 与微型网 8 维画像不匹配 -> 融合通道抛 KnnError -> evidence 退化成 {"error":...}。
    over.setdefault("knn_bank", str(tmp_path / "no-bank.npz"))
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    return Classifier4Service(cfg, store, preprocess_image, decode_image)


def _fake_payload(**over):
    p = {"probs": [0.7, 0.1, 0.1, 0.1], "label": 0, "conf": 0.7,
         "logits": [1.0, 0.0, 0.0, 0.0], "bias_applied": True,
         "obj_top": [{"key": "steel_pot", "zh": "不锈钢锅/盆", "en": "steel pot",
                      "coarse": "recyclable", "cid": 0, "cos": 0.33},
                     {"key": "steel_bowl", "zh": "不锈钢碗/盆", "en": "steel bowl",
                      "coarse": "recyclable", "cid": 0, "cos": 0.32}],
         "obj_best_zh": "不锈钢锅/盆", "obj_best_key": "steel_pot", "obj_cos": 0.33,
         "views": ["center", "full", "full_flip"], "clip_model": "ViT-B-32"}
    p.update(over)
    return p


def test_object_hint_surfaces_specific_object_name(monkeypatch, tmp_path, onnx4):
    """用户核心诉求：不要只说「纸张」，要说「这是什么」。"""
    import app.classify4 as c4
    monkeypatch.setattr(c4, "clip_predict", lambda cfg, img: _fake_payload())
    svc = _svc(tmp_path, onnx4)
    out = svc.classify(jpg((200, 60, 60)))
    hint = out["object_hint"]
    assert hint is not None
    assert hint["zh"] == "不锈钢锅/盆"
    assert hint["source"] == "clip_zero_shot"
    assert "不锈钢碗/盆" in hint["alternatives"]


def test_object_hint_absent_when_clip_unavailable(monkeypatch, tmp_path, onnx4):
    import app.classify4 as c4
    monkeypatch.setattr(c4, "clip_predict", lambda cfg, img: None)
    svc = _svc(tmp_path, onnx4)
    out = svc.classify(jpg((200, 60, 60)))
    assert out["object_hint"] is None
    assert out["decision"]["state"] == "accept"      # 主链路不受影响


def test_clip_novelty_gate_forces_unknown(monkeypatch, tmp_path, onnx4):
    """词表贴近度低于阈值 -> 「词表里没有这个东西」-> 转人工，而不是硬答一个类。"""
    import app.classify4 as c4
    monkeypatch.setattr(c4, "clip_predict", lambda cfg, img: _fake_payload(obj_cos=0.05))
    svc = _svc(tmp_path, onnx4, clip_novelty_cos=0.20)
    out = svc.classify(jpg((200, 60, 60)))
    assert out["decision"]["state"] == "unknown"
    assert out["decision"]["needs_review"] is True
    assert out["decision"]["reason"] == "clip_novelty_below_threshold"
    assert out["decision"]["label"].startswith("无法识别")


def test_clip_novelty_gate_off_by_default(monkeypatch, tmp_path, onnx4):
    import app.classify4 as c4
    monkeypatch.setattr(c4, "clip_predict", lambda cfg, img: _fake_payload(obj_cos=0.05))
    svc = _svc(tmp_path, onnx4)                       # clip_novelty_cos 缺省 0.0
    out = svc.classify(jpg((200, 60, 60)))
    assert out["decision"]["state"] == "accept"


def test_evidence_exposes_clip_channel(monkeypatch, tmp_path, onnx4):
    import app.classify4 as c4
    monkeypatch.setattr(c4, "clip_predict", lambda cfg, img: _fake_payload())
    svc = _svc(tmp_path, onnx4, fuse_w_clip=0.25)
    out = svc.classify(jpg((200, 60, 60)))
    ev = out["evidence"]
    assert "clip" in ev["channels"]
    assert ev["clip"]["obj_best_zh"] == "不锈钢锅/盆"
    assert ev["clip"]["views"] == ["center", "full", "full_flip"]
    assert ev["clip"]["weight"] == 0.25


# --------------------------------------------------------------- 配置校验
def _write_cfg(tmp_path, c4, name="a.yaml"):
    """写一份**完整**配置（load_app_config 会校验 model/method 等必填段）。"""
    import yaml
    from tests.app4._helpers4 import app_config
    full = app_config(tmp_path, c4)
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(full, allow_unicode=True), encoding="utf-8")
    return p


def test_clip_views_validation(tmp_path):
    from app.serve import ConfigError, load_app_config
    from tests.app4._helpers4 import c4_config
    ok = c4_config(tmp_path / "ok", tmp_path / "x.onnx",
                   clip_enabled=True, clip_views="center,full,full_flip,wide_flip")
    load_app_config(str(_write_cfg(tmp_path / "o", ok)))
    bad = c4_config(tmp_path / "bad", tmp_path / "x.onnx",
                    clip_enabled=True, clip_views="center,bogus")
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "b", bad)))


def test_clip_device_validation(tmp_path):
    from app.serve import ConfigError, load_app_config
    from tests.app4._helpers4 import c4_config
    bad = c4_config(tmp_path / "d", tmp_path / "x.onnx",
                    clip_enabled=True, clip_device="tpu")
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "d2", bad)))


def test_fuse_w_clip_negative_rejected(tmp_path):
    from app.serve import ConfigError, load_app_config
    from tests.app4._helpers4 import c4_config
    bad = c4_config(tmp_path / "f", tmp_path / "x.onnx", fuse_w_clip=-1.0)
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "f2", bad)))


def test_clip_topk_zero_falls_back_and_negative_is_rejected(tmp_path):
    """0 是「未填」语义 -> 回落到默认 3；负数才是非法值，必须被拒。

    这条测试同时钉住一个容易误读的行为：serve.py 用 ``c4.get("clip_topk") or 3``
    读取，所以 0 不会走到 ``<= 0`` 的分支。要让校验生效只能喂负数。
    """
    from app.serve import ConfigError, load_app_config
    from tests.app4._helpers4 import c4_config
    zero = c4_config(tmp_path / "k", tmp_path / "x.onnx", clip_topk=0)
    cfg = load_app_config(str(_write_cfg(tmp_path / "k2", zero)))
    assert cfg["classifier4"]["clip_topk"] == 3
    bad = c4_config(tmp_path / "k3", tmp_path / "x.onnx", clip_topk=-2)
    with pytest.raises(ConfigError):
        load_app_config(str(_write_cfg(tmp_path / "k4", bad)))
