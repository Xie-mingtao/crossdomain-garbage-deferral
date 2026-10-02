"""M04 真骨干导出验证（本机 CPU）：EfficientNet-B0 + opset17 + dynamic batch 往返。

不下载预训练权重（pretrained=False）；只验证"导出 → onnxruntime 推理"链路与数值一致性。
判据：logits 最大偏差 < 1e-4（契约 C12 同款判据）；dynamic batch 生效。
"""

from __future__ import annotations

import numpy as np

from train.export_logits import _onnx_export
from train.finetune import _build_model


def test_efficientnet_b0_onnx_roundtrip(tmp_path):
    import onnxruntime as ort
    import torch

    cfg = {"backbone": "efficientnet_b0", "pretrained": False}
    model = _build_model(cfg)
    onnx_path = tmp_path / "b0.onnx"
    rep = _onnx_export(model, 32, onnx_path, 17)
    assert onnx_path.is_file()
    assert rep["dynamic_batch_ok"] is True
    assert rep["max_abs_diff_bs1"] < 1e-4 and rep["max_abs_diff_bs3"] < 1e-4

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    model.eval()
    for batch in (1, 3):
        x = torch.randn(batch, 3, 32, 32)
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run([out], {inp: x.numpy()})[0]
        assert got.shape == (batch, 6)
        assert np.max(np.abs(got - ref)) < 1e-4
