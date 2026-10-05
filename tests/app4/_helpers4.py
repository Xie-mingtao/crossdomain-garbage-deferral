"""tests/app4 共用夹具：自建微型 ONNX（4 类 + 画像 / 12 细类 / 6 类研究线）。

真实 GCNet-EB3 的权重不在仓库内，单测用微型网络跑通全链路；真实模型的等价验证由
tests/clf4/test_clf4_models.py 的导出往返测试承担。
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

EMBED_DIM = 8
IMAGE_SIZE = 32
N_FINE = 12
N_RESEARCH = 6


def jpg(color=(200, 60, 60), size=(64, 64), quality=95) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def tiny_onnx_logits_emb(path, classes: int = 4, image_size: int = IMAGE_SIZE,
                         embed: int = EMBED_DIM, seed: int = 0):
    """双输出 (logits, embedding) 的微型网（4 类或 12 类）。"""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(seed)          # 权重可复现：单测不得依赖未固定的随机初始化
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, embed, 3, stride=2, padding=1)
            self.fc = nn.Linear(embed, classes)

        def forward(self, x):
            f = torch.flatten(nn.functional.adaptive_avg_pool2d(torch.relu(self.conv(x)), 1), 1)
            return self.fc(f), f

    model = Tiny().eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model, dummy, str(path), input_names=["input"],
                          output_names=["logits", "embedding"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"},
                                        "embedding": {0: "batch"}}, dynamo=False)
    return path


def tiny_onnx_research6(path, image_size: int = IMAGE_SIZE, classes: int = N_RESEARCH,
                        seed: int = 0):
    """六类研究线微型 ONNX（GAP -> Flatten -> Gemm），输出名 logits。"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                      ["batch", 3, image_size, image_size])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", classes])
    nodes = [helper.make_node("GlobalAveragePool", ["input"], ["gap"]),
             helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
             helper.make_node("Gemm", ["flat", "W", "B"], ["logits"], transB=1)]
    rng = np.random.RandomState(seed)
    w = (rng.randn(classes, 3) * 1.5).astype(np.float32)
    b = (rng.randn(classes) * 0.1).astype(np.float32)
    inits = [helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten()),
             helper.make_tensor("B", TensorProto.FLOAT, b.shape, b.flatten())]
    graph = helper.make_graph(nodes, "tiny_research6", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def c4_config(tmp_path, onnx4, **over) -> dict:
    """四分类服务配置；默认把细类/检测目录指向空目录，保证 fine=None 的可判定性。"""
    cfg = {
        "enabled": True, "onnx_path": str(onnx4), "run_id": "tiny-gcnet-s0",
        "backbone": "gcnet_eb3", "image_size": IMAGE_SIZE,
        "tau_conf": 0.60, "tau_entropy": 1.20,
        "memory_accept_cos": 0.90, "memory_hint_cos": 0.95, "calibrated": False,
        "review_dir": str(tmp_path / "review"),
        "fine_models_dir": str(tmp_path / "no-fine-models"),
        "fine_runs_dir": str(tmp_path / "no-fine-runs"),
        "detector_checkpoint_path": str(tmp_path / "no-detector.pt"),
        "embed_dim": EMBED_DIM,          # 微型网画像宽度；必须与 ReviewStore 一致
    }
    cfg.update(over)
    return cfg


def app_config(tmp_path, c4cfg, onnx6=None) -> dict:
    return {
        "model": {"method": "msp", "run_id": "tiny-6cls",
                  "onnx_path": str(onnx6 or (tmp_path / "no6.onnx")),
                  "backbone": "efficientnet_b0", "image_size": IMAGE_SIZE,
                  "preprocess": "tiny"},
        "temperature": {"ts_setting": "none", "file": ""},
        "deferral": {"threshold": 0.5, "entropy_threshold": 1.6,
                     "estimated_review_rate_pct": None, "work_point_note": ""},
        "server": {"host": "127.0.0.1", "port": 5097, "max_content_mb": 10},
        "classifier4": c4cfg,
    }


def make_client(cfg):
    from app.serve import create_app
    app, _svc = create_app(cfg, log_name="serve4_v2_test")
    app.config.update(TESTING=True)
    return app.test_client()


def classify(client, data: bytes):
    return client.post("/classify", data={"image": (io.BytesIO(data), "a.jpg")},
                       content_type="multipart/form-data")
