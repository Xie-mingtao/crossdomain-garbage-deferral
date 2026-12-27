"""clf4.export_onnx - 四分类最优模型导出（opset 17 + dynamic batch，双输出）。

导出内容
--------
- 输入：``input`` (N,3,S,S) float32，dynamic batch；
- 输出1：``logits``    (N,4)   —— 部署端决策用；
- 输出2：``embedding`` (N,D)   —— 分类头前的池化特征，**人工审核的原型记忆画像**来源。

单次前向同时给出两者，避免部署端跑两遍。

自检（导出后立即执行，失败即退出码 2）
------------------------------------
1. onnxruntime 与 PyTorch 的 logits 最大绝对偏差 < 1e-4；
2. embedding 最大绝对偏差 < 1e-4；
3. dynamic batch：2 → 5 张输入，输出形状随之变化。

退出码：0 成功；2 校验失败/输入非法；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from clf4.models import MODEL_NAMES, ExportWrapper, build_model

DEFAULT_OUT = "artifacts/clf4/models"
TOL = 1e-4


class Export4Error(RuntimeError):
    """输入非法或导出自检失败（CLI 退出码 2）。"""


def export(model_name: str, weights: str, out_path: str, image_size: int = 224,
           n_classes: int = 4, opset: int = 17, tol: float = TOL) -> dict:
    import torch

    wpath = Path(weights)
    if not wpath.is_file():
        raise Export4Error(f"权重不存在：{wpath}（先跑 python -m clf4.train）")
    payload = torch.load(wpath, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload)
    meta = payload.get("meta", {}) if isinstance(payload, dict) else {}

    model = build_model(model_name, n_classes=n_classes, pretrained=False)
    model.load_state_dict(state)
    model.eval()
    wrapper = ExportWrapper(model)

    dummy = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
    with torch.no_grad():
        ref_logits, ref_emb = wrapper(dummy)
    ref_logits = ref_logits.numpy()
    ref_emb = ref_emb.numpy()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    import warnings
    with warnings.catch_warnings():
        # torch 2.9+ 的 TorchScript 导出弃用提示；导出结果已验证，不影响正确性
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        try:
            torch.onnx.export(
                wrapper, dummy, str(out), input_names=["input"],
                output_names=["logits", "embedding"], opset_version=opset,
                dynamic_axes={"input": {0: "batch"},
                              "logits": {0: "batch"}, "embedding": {0: "batch"}},
                do_constant_folding=True, dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                wrapper, dummy, str(out), input_names=["input"],
                output_names=["logits", "embedding"], opset_version=opset,
                dynamic_axes={"input": {0: "batch"},
                              "logits": {0: "batch"}, "embedding": {0: "batch"}},
                do_constant_folding=True,
            )

    report = verify_and_report(out, ref_logits, ref_emb, model.feature_dim, image_size, tol)
    report.update({"model": model_name, "weights": str(wpath), "onnx": str(out),
                   "n_classes": n_classes, "opset": opset,
                   "train_meta": {"run_id": meta.get("run_id"), "seed": meta.get("seed"),
                                  "best_val_macro_f1": meta.get("best_val_macro_f1"),
                                  "code_commit": meta.get("code_commit")}})
    side = out.with_suffix(".json")
    side.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def verify_and_report(onnx_path: Path, ref_logits: np.ndarray, ref_emb: np.ndarray,
                      feature_dim: int, image_size: int, tol: float = TOL) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    if names[:2] != ["logits", "embedding"]:
        raise Export4Error(f"ONNX 输出名非法：{names}（期望 ['logits','embedding',...]）")
    x = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    got = sess.run(["logits", "embedding"], {"input": x})
    d_logits = float(np.max(np.abs(got[0] - ref_logits)))
    d_emb = float(np.max(np.abs(got[1] - ref_emb)))
    if d_logits >= tol or d_emb >= tol:
        raise Export4Error(f"ONNX 校验失败：Δlogits={d_logits:.3e} Δemb={d_emb:.3e} (tol {tol:g})")

    x5 = np.zeros((5, 3, image_size, image_size), dtype=np.float32)
    o5 = sess.run(["logits", "embedding"], {"input": x5})
    if tuple(o5[0].shape) != (5, ref_logits.shape[1]) or tuple(o5[1].shape) != (5, feature_dim):
        raise Export4Error(f"dynamic batch 失败：logits={o5[0].shape} emb={o5[1].shape}")
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
    return {"delta_logits": d_logits, "delta_embedding": d_emb, "tol": tol,
            "dynamic_batch": "ok", "feature_dim": feature_dim,
            "onnx_size_mb": round(onnx_mb, 3), "outputs": names,
            "status": "ok"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="clf4 最优模型导出 ONNX（opset 17 + dynamic batch）")
    ap.add_argument("--model", default="gcnet_eb3", choices=list(MODEL_NAMES))
    ap.add_argument("--weights", required=True,
                    help="如 artifacts/clf4/runs/gcnet_eb3-s0/best.pt")
    ap.add_argument("--out", default=None, help="缺省 artifacts/clf4/models/<model>.onnx")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--n-classes", type=int, default=4)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tol", type=float, default=TOL,
                    help="ONNX 数值自检容差（默认 1e-4；12 类细类头可放宽到 5e-4）")
    args = ap.parse_args(argv)
    out = args.out or f"{DEFAULT_OUT}/{args.model}.onnx"
    try:
        rep = export(args.model, args.weights, out, args.image_size, args.n_classes, args.opset, args.tol)
    except Export4Error as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[clf4.export_onnx] {rep['onnx']}（{rep['onnx_size_mb']} MB）"
          f" Δlogits={rep['delta_logits']:.3e} Δemb={rep['delta_embedding']:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
