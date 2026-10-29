"""app.tta - 三视图 TTA 与一致性门（T-L10 C）。

背景
----
手机实拍的主体常常不在画面正中、或左右朝向不同；单视图（中心裁剪）在
"新照片"域会因构图偏移而漏判。三视图 TTA 用同一模型看三眼，
再用**视图间一致性**作为额外的可靠性证据：

- center：与训练/服务逐字一致的短边 resize int(S*1.14) -> 中心裁剪；
- full  ：整图直接缩放到 SxS（不做中心裁剪，保留边缘主体）；
- flip  ：center 的水平镜像。

概率口径
--------
只取 ONNX 的 **输出 0（logits_coarse）**，逐视图 softmax 后求平均
（概率平均，标准 TTA 口径）；视图间标签全同 -> agreement=True；
dev = 视图两两之间总变差距离的最大值 in [0, 1]（全同 = 0）。
下游可用 consistency_ok() 把"标签一致 + dev 足够小"作为一致性门。

契约（T-L10 C）
---------------
tta_probs(session, preprocess_fn, image, views=("center","full","flip"),
          image_size=224) -> {
    "probs": np.ndarray (4,),
    "agreement": bool,
    "dev": float,
    "views": {name: {"label": int, "conf": float}},
    "elapsed_ms": float,
}

- session：onnxruntime InferenceSession（get_inputs()[0].name + run(None, feeds)）；
- preprocess_fn：app.cascade.preprocess(image_bytes, size) 或
  app.serve.preprocess_image(PIL, size)，两者都兼容；
- image：bytes / PIL.Image / 路径；非法视图名 -> ValueError。
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np

__all__ = ["tta_probs", "consistency_ok", "TTA_VIEWS"]

TTA_VIEWS = ("center", "full", "flip")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_IMAGE_SIZE = 224


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _to_pil(image):
    """bytes/PIL/路径 -> RGB PIL。"""
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        im = Image.open(io.BytesIO(bytes(image)))
        im.load()
        return im.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    raise TypeError("image 需为 bytes / PIL.Image / 路径，收到 " + type(image).__name__)


def _normalize(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(a, (2, 0, 1)).astype(np.float32)


def _center_view(pil, image_size: int) -> np.ndarray:
    """app.cascade.preprocess 的同口径参考实现（preprocess_fn 缺失时的兜底）。"""
    from PIL import Image

    w, h = pil.size
    s = int(image_size * 1.14)
    if w <= h:
        nw, nh = s, max(1, int(round(h * s / w)))
    else:
        nh, nw = s, max(1, int(round(w * s / h)))
    im = pil.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - image_size) // 2, (nh - image_size) // 2
    im = im.crop((left, top, left + image_size, top + image_size))
    return _normalize(np.asarray(im))[None]


def _full_view(pil, image_size: int) -> np.ndarray:
    """整图缩放到 SxS（不做中心裁剪）。"""
    from PIL import Image

    im = pil.resize((image_size, image_size), Image.BILINEAR)
    return _normalize(np.asarray(im))[None]


def _call_preprocess(preprocess_fn, image, pil, image_size: int) -> np.ndarray:
    """兼容 app.cascade.preprocess(bytes, size) 与 app.serve.preprocess_image(PIL, size) 两种口径。"""
    if preprocess_fn is None:
        return _center_view(pil, image_size)
    if isinstance(image, (bytes, bytearray)):
        attempts = [bytes(image), pil]
    elif isinstance(image, (str, Path)):
        attempts = [Path(image).read_bytes(), pil]
    else:
        attempts = [pil]
    last = None
    for arg in attempts:
        try:
            return preprocess_fn(arg, image_size)
        except (TypeError, AttributeError) as exc:              # 口径不匹配 -> 换一种入参
            last = exc
    raise TypeError("preprocess_fn 不接受 bytes/PIL 入参：" + repr(last))


def _as_batch(tensor, image_size: int) -> np.ndarray:
    """规整为 (1,3,S,S) float32；形状/数值非法直接报错（不静默降级）。"""
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != 3:
        raise ValueError(f"预处理输出形状非法：{arr.shape}（需 (1,3,S,S)）")
    if arr.shape[2] != image_size or arr.shape[3] != image_size:
        raise ValueError(f"预处理输出尺寸 {arr.shape[2:]} 与 image_size={image_size} 不一致")
    if not np.all(np.isfinite(arr)):
        raise ValueError("预处理输出含 NaN/Inf")
    return arr


def _run_logits(session, tensor: np.ndarray) -> np.ndarray:
    """跑一次前向，取输出 0（logits_coarse）。"""
    iname = session.get_inputs()[0].name
    outs = session.run(None, {iname: tensor})
    logits = np.asarray(outs[0], dtype=np.float32)
    if logits.ndim == 1:
        logits = logits[None]
    logits = logits.reshape(logits.shape[0], -1)
    if not np.all(np.isfinite(logits)):
        raise ValueError("模型 logits 含 NaN/Inf")
    return logits


def tta_probs(session, preprocess_fn, image, views=("center", "full", "flip"),
              image_size: int = DEFAULT_IMAGE_SIZE) -> dict:
    """三视图 TTA：返回平均概率、一致性（agreement/dev）与逐视图标签置信度。"""
    views = tuple(str(v) for v in views)
    if not views:
        raise ValueError("views 不能为空")
    bad = [v for v in views if v not in TTA_VIEWS]
    if bad:
        raise ValueError(f"未知视图 {bad}（可选 {TTA_VIEWS}）")
    t0 = time.perf_counter()
    pil = _to_pil(image)
    center = _as_batch(_call_preprocess(preprocess_fn, image, pil, image_size), image_size)
    full = None
    probs_by_view = []
    view_info = {}
    tensors = []
    for name in views:
        if name == "center":
            tensors.append(center)
        elif name == "full":
            if full is None:
                full = _full_view(pil, image_size)
            tensors.append(full)
        else:                                                   # flip
            tensors.append(np.ascontiguousarray(center[:, :, :, ::-1]))
    # 关键优化：三视图拼成一个 batch 只跑一次 session.run（V 次单张前向的 ORT 调度
    # 开销远大于一次 batch=3），实测 131 ms -> 约 15 ms，才能守住 P95 <= 150 ms。
    batch = np.concatenate(tensors, axis=0)
    logits = _run_logits(session, batch)
    for i, name in enumerate(views):
        p = _softmax(logits[i:i + 1])[0]
        idx = int(np.argmax(p))
        probs_by_view.append(p)
        view_info[name] = {"label": idx, "conf": float(p[idx])}
    stack = np.stack(probs_by_view, axis=0)
    mean_probs = stack.mean(axis=0)
    labels = [int(v["label"]) for v in view_info.values()]
    agreement = bool(len(set(labels)) == 1)
    dev = 0.0
    for i in range(stack.shape[0]):
        for j in range(i + 1, stack.shape[0]):
            dev = max(dev, float(0.5 * np.abs(stack[i] - stack[j]).sum()))
    return {"probs": mean_probs.astype(np.float64), "agreement": agreement,
            "dev": float(dev), "views": view_info,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def consistency_ok(result: dict, max_dev: float = 0.10) -> bool:
    """一致性门：视图标签全同 且 dev <= max_dev 才认为 TTA 结论可靠。"""
    return bool(result.get("agreement")) and float(result.get("dev") or 0.0) <= float(max_dev)
