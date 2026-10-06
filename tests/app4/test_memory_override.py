"""tests/app4：D-36 强记忆覆盖——人工确认过的近邻画像可覆盖模型「过度自信」的结论。

背景（用户实拍反馈）：不锈钢盆被自信判成「有害垃圾」，即使人工已确认过同一张图，
/classify 仍返回错类，只附一个 hint chip。根因：记忆仅在 needs_review 时查询。

覆盖：
1. 自信 accept + 记忆强冲突 -> accept_memory（override）；
2. 记忆强弱（override 关闭）时不覆盖；
3. margin 守卫：两条不同标签原型近重合 -> 不覆盖；
4. 记忆块如实回显 n_prototypes / margin（不再因未弃权而显示 0）；
5. REST /review -> /classify 立即覆盖（无需重启）。
"""

from __future__ import annotations

import numpy as np
import pytest

from app.classify4 import UNKNOWN_LABEL
from app.review_store import ReviewStore
from tests.app4._helpers4 import (EMBED_DIM, app_config, c4_config, classify, jpg,
                                  make_client, tiny_onnx_logits_emb, tiny_onnx_research6)

CODES = ["recyclable", "hazardous", "kitchen", "residual"]


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    return tiny_onnx_logits_emb(tmp_path_factory.mktemp("onnx4ov") / "tiny4.onnx", classes=4)


@pytest.fixture(scope="module")
def onnx6(tmp_path_factory):
    return tiny_onnx_research6(tmp_path_factory.mktemp("onnx6ov") / "tiny6.onnx")


def _service(tmp_path, onnx4, confident_class: int = 0, **over):
    """构造服务，并用固定 logits/emb 替换推理（不依赖随机权重）。"""
    from app.classify4 import Classifier4Service
    from app.serve import decode_image, preprocess_image
    cfg = c4_config(tmp_path, onnx4, **over)
    store = ReviewStore(cfg["review_dir"], embed_dim=EMBED_DIM)
    svc = Classifier4Service(cfg, store, preprocess_image, decode_image)
    logits = np.full((1, 4), -4.0, dtype=np.float32)
    logits[0, confident_class] = 8.0                      # 模型强自信
    emb = np.zeros((1, EMBED_DIM), dtype=np.float32)
    emb[0, 0] = 1.0                                       # 固定画像：与已存储向量 cos=1.0
    svc._run = lambda _x: (logits, emb)                   # noqa: ARG005
    return svc, store, emb


def test_confident_accept_is_overridden_by_human_confirmed_memory(onnx4, tmp_path):
    svc, store, _ = _service(tmp_path, onnx4)
    img = jpg((11, 22, 33))
    first = svc.classify(img)
    assert first["decision"]["state"] == "accept"
    assert first["coarse4"]["code"] == "recyclable"
    assert first["coarse4"]["conf"] > 0.9                            # 确实是「自信 accept」

    store.submit_review(first["sha1"], 1)                  # 人工改判为 有害垃圾
    again = svc.classify(img)
    assert again["decision"]["state"] == "accept_memory"    # D-36：记忆覆盖
    assert again["memory"]["override"] is True
    assert again["memory"]["hit"] is True
    assert again["memory"]["cos"] >= 0.99
    assert again["coarse4"]["code"] == "hazardous"
    assert again["decision"]["needs_review"] is False
    assert again["decision"]["assert_note"] == "memory_override_overconfident"
    assert "过度自信" in again["decision_reason_zh"]


def test_override_threshold_is_inclusive(onnx4, tmp_path):
    svc, store, _ = _service(tmp_path, onnx4)
    img = jpg((44, 55, 66))
    first = svc.classify(img)
    store.submit_review(first["sha1"], 2)

    svc.cfg["memory_override_cos"] = 1.0 + 1e-6            # 严格高于 cos -> 不覆盖
    assert svc.classify(img)["decision"]["state"] == "accept"
    svc.cfg["memory_override_cos"] = 1.0                   # 恰好等于 -> 覆盖（>= 语义）
    assert svc.classify(img)["decision"]["state"] == "accept_memory"


def test_margin_guard_blocks_override(onnx4, tmp_path):
    """两条不同标签的原型与查询几乎重合（cos1=cos2）-> margin 失败 -> 不得覆盖。"""
    svc, store, _ = _service(tmp_path, onnx4)
    a = svc.classify(jpg((1, 2, 3)))
    store.submit_review(a["sha1"], 1)
    b = svc.classify(jpg((4, 5, 6)))
    store.submit_review(b["sha1"], 2)

    c = svc.classify(jpg((7, 8, 9)))
    assert c["memory"]["n_prototypes"] == 2                 # 记忆块如实回显
    assert c["memory"]["margin_ok"] is False
    assert c["decision"]["state"] == "accept"               # 不被模糊记忆覆盖
    assert c["memory"]["override"] is False


def test_unknown_path_still_reports_unknown_label(onnx4, tmp_path):
    """未收录图片（无记忆、低置信）必须回「无法识别」，不得猜一个已知类。"""
    svc, store, _ = _service(tmp_path, onnx4, confident_class=0)
    uniform = np.zeros((1, 4), dtype=np.float32)            # 均匀分布 -> 必弃权
    emb = np.zeros((1, EMBED_DIM), dtype=np.float32)
    emb[0, 1] = 1.0
    svc._run = lambda _x: (uniform, emb)                    # noqa: ARG005
    out = svc.classify(jpg((120, 10, 200)))
    assert out["decision"]["state"] == "unknown"
    assert out["decision"]["label"] == UNKNOWN_LABEL
    assert out["guidance"] is None


def test_route_review_then_classify_overrides(onnx4, onnx6, tmp_path):
    """REST：/review 人工确认后，下一次 /classify 立即采用人工结论。"""
    c4 = c4_config(tmp_path, onnx4, tau_conf=0.0, tau_entropy=100.0)   # 恒走 accept
    cli = make_client(app_config(tmp_path, c4, onnx6=onnx6))
    img = jpg((9, 200, 120))
    first = classify(cli, img).get_json()
    assert first["decision"]["state"] == "accept"

    pred = first["coarse4"]["code"]
    human = next(c for c in CODES if c != pred)
    rv = cli.post("/review", json={"sha1": first["sha1"], "coarse4": human,
                                   "reviewer": "d36-test"})
    assert rv.status_code == 200 and rv.get_json()["prototypes_rebuilt"] is True

    again = classify(cli, img).get_json()
    assert again["decision"]["state"] == "accept_memory"
    assert again["memory"]["override"] is True
    assert again["coarse4"]["code"] == human
    assert again["decision_reason_zh"]
