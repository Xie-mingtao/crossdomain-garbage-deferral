# -*- coding: utf-8 -*-
"""app.clip4 - CLIP 零样本通道的服务侧适配（D-39）。

为什么单独一层
--------------
1. **进程内单例**：CLIP 权重 338 MB，`ClipZeroShot` 每次构造都要重新算 392 条文本
   向量。服务只应该加载一次，故用模块级缓存按 (weights, device) 复用。
2. **类先验偏置**：CLIP 零样本的类概率受文本几何影响而系统性偏向某一类。实测
   ViT-B/32 在 household30:test+trashbox:test 上有害垃圾精确率仅 0.24（过度预测）。
   偏置由 `tools/eval_clip4` 在**验证域**上拟合、落盘 json，服务只负责读取应用。
3. **失败必须降级**：CLIP 缺失/权重损坏时返回 None，主链路（coarse/fine/kNN）继续，
   绝不因新增通道而 500。

配置键（`configs/app.yaml` 的 classifier4 段）：
    clip_enabled    bool    是否启用（默认 false，关闭时行为与 D-37 完全一致）
    clip_weights    str     权重路径（默认 artifacts/clip/ViT-B-32.pt）
    clip_bias       str     偏置 json 路径（留空 = 不校正）
    clip_device     str     "cpu"（默认）
    clip_topk       int     物体候选数（默认 3）
    clip_novelty_cos float  词表贴近度低于它 -> 视为"词表里没有"（<=0 关闭）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["get_clip", "load_bias", "clip_predict", "reset_singletons", "ClipUnavailable",
           "clip_last_error"]

_SINGLETONS: dict = {}
_BIAS_CACHE: dict = {}
_LAST_ERROR: dict = {}


class ClipUnavailable(RuntimeError):
    """CLIP 不可用（未启用 / 权重缺失 / 依赖缺失）。"""


def reset_singletons() -> None:
    """仅测试使用：清空单例与偏置缓存。"""
    _SINGLETONS.clear()
    _BIAS_CACHE.clear()
    _LAST_ERROR.clear()


def _note_error(exc: BaseException) -> None:
    """记录 CLIP 降级原因：首次打印一次，同因去重。"""
    key = "%s: %s" % (type(exc).__name__, exc)
    if _LAST_ERROR.get("key") == key:
        return
    _LAST_ERROR["key"] = key
    _LAST_ERROR["type"] = type(exc).__name__
    _LAST_ERROR["message"] = str(exc)
    import sys
    sys.stderr.write("[clip4] CLIP channel degraded -> %s" % key)
    sys.stderr.write(chr(10))
    sys.stderr.flush()


def clip_last_error() -> dict | None:
    """最近一次 CLIP 降级原因（None = 未失败）。"""
    return dict(_LAST_ERROR) if _LAST_ERROR.get("key") else None


def get_clip(weights_path: str, device: str = "cpu"):
    """按 (weights, device) 复用 CLIP 实例。"""
    key = (str(weights_path), str(device))
    obj = _SINGLETONS.get(key)
    if obj is None:
        from clf4.clip_zoo import ClipZeroShot
        obj = ClipZeroShot(weights_path=weights_path, device=device)
        _SINGLETONS[key] = obj
    return obj


def _extract_bias(obj) -> np.ndarray | None:
    """从偏置 json 里取出 4 维向量。

    必须兼容两种落盘格式（D-40 实测的静默失效）：
      A) 顶层 ``{"bias": [...]}``                       —— 手工/精简写法
      B) ``{"weights":..., "fit": {"bias": [...]}}``    —— tools/eval_clip4 的实际输出
    只认 A 会让服务端**静默地不校正**（配置里写着路径、形状检查却拿不到值），
    这正是本项目反复出现的「关键路径缺断言」缺陷类型，故显式支持并单测。
    """
    if not isinstance(obj, dict):
        return None
    cand = obj.get("bias")
    if cand is None and isinstance(obj.get("fit"), dict):
        cand = obj["fit"].get("bias")
    try:
        arr = np.asarray(cand, dtype=np.float64)
    except Exception:                                           # noqa: BLE001
        return None
    if arr.shape == (4,) and np.all(np.isfinite(arr)):
        return arr
    return None


def load_bias(path: str | None):
    """读取每类偏置；缺失/非法一律返回 None（= 不校正，绝不含糊应用）。"""
    if not path:
        return None
    key = str(path)
    if key in _BIAS_CACHE:
        return _BIAS_CACHE[key]
    bias = None
    try:
        p = Path(path)
        if p.is_file() and p.stat().st_mtime != (_BIAS_CACHE.get(key + "#mtime") or 0):
            bias = _extract_bias(json.loads(p.read_text(encoding="utf-8")))
    except Exception:                                           # noqa: BLE001
        bias = None
    _BIAS_CACHE[key] = bias
    try:
        _BIAS_CACHE[key + "#mtime"] = Path(path).stat().st_mtime
    except Exception:                                           # noqa: BLE001
        pass
    return bias


def clip_predict(cfg: dict, img) -> dict | None:
    """跑一次 CLIP 零样本；任何异常都返回 None（调用方继续主链路）。

    返回（已应用偏置）：
        probs      : list[4]   四大类概率（与 coarse 同口径，可直接融合）
        label/conf : int/float
        obj_top    : list[dict]  具体物体候选（zh/cos/coarse）
        obj_best_zh: str         最像的物体名（界面"具体是什么东西"）
        obj_cos    : float       词表贴近度（max 余弦）
        bias_applied: bool
    """
    if not cfg.get("clip_enabled"):
        return None
    try:
        clf = get_clip(cfg.get("clip_weights") or "artifacts/clip/ViT-B-32.pt",
                       cfg.get("clip_device") or "cpu")
        _views = [v.strip() for v in str(cfg.get("clip_views") or "").split(",") if v.strip()]
        if _views:
            res = clf.predict_views(img, views=tuple(_views),
                                    topk=int(cfg.get("clip_topk") or 3))
        else:
            res = clf.predict(img, topk=int(cfg.get("clip_topk") or 3))
        logits = np.asarray(res["class_logits"], dtype=np.float64)
        bias = load_bias(cfg.get("clip_bias"))
        if bias is not None:
            logits = logits + bias
        z = logits - logits.max()
        p = np.exp(z)
        p = p / p.sum()
        label = int(np.argmax(p))
        # D-45: the kNN bank query uses the FIXED bank view set (decoupled from the
        # zero-shot views). Reuse the same forward pass when the view keys match.
        _knn_views = [v.strip() for v in str(cfg.get("clip_knn_views") or "").split(",")
                      if v.strip()]
        _knn_emb = None
        if _knn_views:
            _cur = list(_views) if _views else ["center"]
            if _knn_views == _cur:
                _knn_emb = (None if res.get("image_emb") is None
                            else np.asarray(res["image_emb"], dtype=np.float32))
            else:
                try:
                    _knn_emb = np.asarray(
                        clf.predict_views(img, views=tuple(_knn_views), topk=1)["image_emb"],
                        dtype=np.float32)
                except Exception as exc:                            # noqa: BLE001
                    _note_error(exc)
                    _knn_emb = None
        return {"probs": [float(v) for v in p], "label": label, "conf": float(p[label]),
                "logits": [float(v) for v in logits], "bias_applied": bias is not None,
                "obj_top": res["obj_top"], "obj_best_zh": res["obj_best_zh"],
                "obj_best_key": res["obj_best_key"], "obj_cos": res["obj_cos"],
                "views": (list(_views) if _views else ["center"]),
                "clip_model": Path(str(cfg.get("clip_weights") or "")).stem,
                "image_emb": (None if res.get("image_emb") is None
                              else np.asarray(res["image_emb"], dtype=np.float32)),
                "knn_emb": _knn_emb,
                "knn_views": (_knn_views or None)}
    except Exception as exc:                                    # noqa: BLE001
        # 说明（D-43 复盘）：静默降级是本通道最贵的缺陷——服务端 GPU venv 缺
        # ftfy/regex 时 CLIP 整条通道消失，接口仍 200、evidence.clip 只是 null，
        # 排查成本极高。保留"绝不 500"的降级语义，但必须把原因记下来。
        _note_error(exc)
        return None