"""验证 torch -> ONNX 导出 -> onnxruntime CPU 推理 的完整往返。

对应模块：M04（train.export_logits 的 ONNX 分支）、M10（app.serve 的推理后端）。
判据（docs\\00 §8）：ONNX 输出与 PyTorch 概率最大偏差 < 1e-4；CPU 延迟可测。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class TinyClassifier(nn.Module):
    """占位分类器：结构与 EfficientNet-B0 输出层一致（6 类），用于验证导出通路。"""

    def __init__(self, in_ch: int = 3, size: int = 32, n_cls: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(16, n_cls)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)
    fails = 0

    print("=" * 74)
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    import onnxruntime as ort
    print("onnxruntime:", ort.__version__)
    print("=" * 74)

    model = TinyClassifier().eval()
    x = torch.randn(2, 3, 32, 32)

    with torch.no_grad():
        torch_logits = model(x).numpy()
    torch_probs = torch.softmax(torch.from_numpy(torch_logits), dim=-1).numpy()

    # ---- 导出 ONNX（opset 17 + dynamic batch，契约 §6.5 C4 / docs\\00 M04）----
    # 复用 M04 的导出函数：C12 自检与真实导出必须走同一条代码路径（含 dynamo=False 兼容处理）。
    from train.export_logits import _onnx_export

    path = "artifacts/_tmp_model.onnx"
    os.makedirs("artifacts", exist_ok=True)
    rep = _onnx_export(model, 32, Path(path), 17)
    size_mb = os.path.getsize(path) / 1e6
    print(f"[INFO ] ONNX 导出成功: {path}  ({size_mb:.3f} MB)")
    print(f"[INFO ] 内置往返：bs1={rep.get('max_abs_diff_bs1')} bs3={rep.get('max_abs_diff_bs3')} "
          f"dynamic_batch={rep.get('dynamic_batch_ok')}")
    if not rep.get("dynamic_batch_ok", False):
        print(f"[FAIL ] 内置 dynamic batch 检查失败：{rep.get('onnxruntime_error')}")
        fails += 1

    # ---- onnxruntime CPU 推理 ----
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    ort_logits = sess.run(None, {inp: x.numpy()})[0]
    ort_probs = torch.softmax(torch.from_numpy(ort_logits), dim=-1).numpy()

    d_logit = float(np.max(np.abs(ort_logits - torch_logits)))
    d_prob = float(np.max(np.abs(ort_probs - torch_probs)))
    print(f"[{'PASS ' if d_logit < 1e-4 else 'FAIL '}] logits 最大偏差 = {d_logit:.3e}")
    print(f"[{'PASS ' if d_prob < 1e-4 else 'FAIL '}] 概率最大偏差   = {d_prob:.3e}   (判据 < 1e-4)")
    if max(d_logit, d_prob) >= 1e-4:
        fails += 1

    # ---- 动态 batch：换 batch size 再推理 ----
    try:
        x5 = torch.randn(5, 3, 32, 32).numpy()
        out5 = sess.run(None, {inp: x5})[0]
        assert out5.shape[0] == 5, out5.shape
        print(f"[PASS ] dynamic batch 生效：batch=5 -> 输出 shape {out5.shape}")
    except Exception as exc:
        print(f"[FAIL ] dynamic batch 失败: {type(exc).__name__}: {exc}")
        fails += 1

    # ---- 延迟基准（E7 口径：预热 10 次 + 计时）----
    # 注意：占位网络的输入是 32x32（与导出时一致）；真实 EfficientNet-B0 走 224x224
    x1 = torch.randn(1, 3, 32, 32).numpy()
    for _ in range(10):
        sess.run(None, {inp: x1})
    ts = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, {inp: x1})
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    print(f"[INFO ] 延迟(1x3x32x32, 200 次): p50={np.percentile(ts,50):.2f} ms "
          f"p95={np.percentile(ts,95):.2f} ms  (CPU 线程 {so.intra_op_num_threads})")
    print("        注：这是占位网络，不代表 EfficientNet-B0 的真实延迟；"
          "真实值（1x3x224x224）待 W1 训练后回填 docs\\00 §8.3")

    # ---- 清理临时产物（torch 2.14 可能把权重外置成 .onnx.data）----
    for p in (path, path + ".data"):
        try:
            os.remove(p)
        except OSError:
            pass
    print("=" * 74)
    print("结论:", "全部通过" if fails == 0 else f"{fails} 项失败")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
