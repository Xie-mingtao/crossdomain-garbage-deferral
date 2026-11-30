"""app.cascade - 三级决策的 T2 兜底：轻量学生不确定时升级到重型教师。

设计（docs\\51 §13）
--------------------
- T1 学生：多任务轻量模型，conf >= tau_conf 且 entropy <= tau_entropy -> 直接接受；
- T2 教师：T1 不确定（或 unknown）时，把同一张图送重型 ONNX 教师复核，
  教师置信度足够则给出结论，否则仍判 unknown 转 T3 人工；
- 安全阀：升级率上限 max_rate（滑动窗口）、单张超时 timeout_ms、教师缺失则整体降级为不升级。
- 硬约束：不改变 T1 的可接受结论（accept / accept_memory 不升级），只处理不确定样本。
"""

from __future__ import annotations

import collections
import io
import threading
import time
from pathlib import Path

import numpy as np

from gbt.taxonomy import COARSE4, COARSE4_EN, COARSE4_ZH, COARSE4_COLORS

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_SIZE = 224


def preprocess(image_bytes: bytes, size: int = DEFAULT_SIZE) -> np.ndarray:
    """与训练/部署端逐字一致：短边 resize 到 int(size*1.14) -> 中心裁剪 -> ImageNet 归一化。"""
    from PIL import Image

    im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = im.size
    s = int(size * 1.14)
    if w <= h:
        nw, nh = s, max(1, int(round(h * s / w)))
    else:
        nh, nw = s, max(1, int(round(w * s / h)))
    im = im.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - size) // 2, (nh - size) // 2
    im = im.crop((left, top, left + size, top + size))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None].astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _entropy(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    return float(-(p * np.log(p)).sum())


class CascadeRouter:
    """T2 教师兜底。线程安全；会话懒加载，缺失时整体降级。"""

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.teacher_onnx = str(cfg.get("teacher_onnx") or "")
        self.tau_conf = float(cfg.get("tau_conf", 0.60))
        self.tau_entropy = float(cfg.get("tau_entropy", 1.20))
        self.teacher_accept = float(cfg.get("teacher_accept", 0.60))
        self.max_rate = float(cfg.get("max_rate", 0.15))
        self.timeout_ms = int(cfg.get("timeout_ms", 400))
        self.size = int(cfg.get("image_size", DEFAULT_SIZE))
        self.window = int(cfg.get("window", 100))
        self._recent = collections.deque(maxlen=self.window)
        self._sess = None
        self._err = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 状态
    @property
    def available(self) -> bool:
        if not self.enabled:
            return False
        if self._sess is not None:
            return True
        if self._err is not None:
            return False
        return self._load()

    def _load(self) -> bool:
        path = Path(self.teacher_onnx)
        if not self.teacher_onnx or not path.is_file():
            self._err = "teacher_onnx 不存在：" + self.teacher_onnx
            return False
        try:
            import onnxruntime as ort

            self._sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            # 预热：首次前向要建 ORT 执行计划/内存池（实测 150 ms），不预热会让第一张
            # 升级请求直接撞上 timeout_ms 而被判成 teacher_infer_failed。
            try:
                iname = self._sess.get_inputs()[0].name
                oname = [o.name for o in self._sess.get_outputs()][0]
                self._sess.run([oname], {iname: np.zeros((1, 3, self.size, self.size),
                                                          dtype=np.float32)})
            except Exception:                                     # noqa: BLE001
                pass
            return True
        except Exception as exc:                                  # noqa: BLE001
            self._err = type(exc).__name__ + ": " + str(exc)
            return False

    def _rate_ok(self) -> bool:
        if len(self._recent) < self.window:
            return True
        return (sum(self._recent) / float(len(self._recent))) <= self.max_rate

    # ---------------------------------------------------------------- 决策
    def should_escalate(self, body: dict) -> tuple:
        """返回 (是否升级, 原因)。只对 T1 不确定样本升级。"""
        if not self.available:
            return False, "teacher_unavailable"
        decision = body.get("decision") or {}
        state = str(decision.get("state") or "")
        if state == "accept_memory":
            return False, "memory_hit"            # 人工确认过的结论不推翻
        pred = body.get("prediction") or {}
        conf = float(pred.get("confidence") or 0.0)
        ent = pred.get("entropy")
        ent = None if ent is None else float(ent)
        if state == "accept" and conf >= self.tau_conf and (ent is None or ent <= self.tau_entropy):
            return False, "confident"
        if not self._rate_ok():
            return False, "rate_cap"
        if state == "unknown":
            return True, "unknown_state"
        if conf < self.tau_conf:
            return True, "low_conf"
        return True, "high_entropy"

    def infer(self, image_bytes: bytes) -> dict | None:
        """教师前向；失败/超时返回 None（调用方按降级契约处理）。"""
        if not self.available:
            return None
        t0 = time.perf_counter()
        try:
            x = preprocess(image_bytes, self.size)
            with self._lock:
                names = [o.name for o in self._sess.get_outputs()]
                iname = self._sess.get_inputs()[0].name
                out = self._sess.run([names[0]], {iname: x})[0]
            probs = _softmax(out)[0]
        except Exception as exc:                                  # noqa: BLE001
            self._err = type(exc).__name__ + ": " + str(exc)
            return None
        ms = (time.perf_counter() - t0) * 1000.0
        if ms > self.timeout_ms:
            return None                                           # 超时即放弃升级
        idx = int(np.argmax(probs))
        code = str(COARSE4[idx])
        return {"code": code, "index": idx, "conf": float(probs[idx]),
                "probs": [float(v) for v in probs], "entropy": _entropy(probs),
                "ms": round(ms, 2)}

    def apply(self, body: dict, image_bytes: bytes) -> dict:
        """在 /classify 结果上执行 T2；无论成功失败都写入 body['cascade']。"""
        escalate, reason = self.should_escalate(body)
        self._recent.append(1 if escalate else 0)
        cascade = {"enabled": self.enabled, "escalated": False, "reason": reason,
                   "teacher_onnx": self.teacher_onnx, "final_model": "student"}
        if not escalate:
            body["cascade"] = cascade
            return body
        stage1_ms = None
        try:
            stage1_ms = (body.get("timing") or {}).get("total_ms")
        except Exception:                                         # noqa: BLE001
            pass
        t = self.infer(image_bytes)
        if t is None:
            cascade.update({"escalated": False, "reason": reason + "+teacher_infer_failed",
                            "error": self._err})
            body["cascade"] = cascade
            return body
        cascade.update({"escalated": True, "stage1_ms": stage1_ms, "stage2_ms": t["ms"],
                        "teacher": t, "final_model": "teacher",
                        "teacher_conf": round(t["conf"], 6),
                        "teacher_label_zh": COARSE4_ZH[t["code"]],
                        "agree": bool((body.get("prediction") or {}).get("category") == t["code"])})
        # 教师置信足够 -> 采信教师；否则维持 unknown 交人工（两模型冲突）
        if t["conf"] >= self.teacher_accept:
            idx = t["index"]
            order = sorted(range(len(t["probs"])), key=lambda i: float(t["probs"][i]),
                           reverse=True)
            topk = [{"category": COARSE4[i], "category_id": int(i),
                     "category_zh": COARSE4_ZH[COARSE4[i]],
                     "prob": round(float(t["probs"][i]), 6)} for i in order]
            body["coarse4"] = {"code": t["code"], "label_zh": COARSE4_ZH[t["code"]],
                               "label_en": COARSE4_EN[t["code"]],
                               "conf": round(t["conf"], 6),
                               "probs": {COARSE4[i]: round(t["probs"][i], 6) for i in range(len(COARSE4))}}
            body["prediction"] = dict(body.get("prediction") or {})
            body["prediction"].update({"category": t["code"], "category_id": idx,
                                       "category_zh": COARSE4_ZH[t["code"]],
                                       "confidence": round(t["conf"], 6),
                                       "entropy": round(t["entropy"], 6),
                                       "topk": topk})
            body["decision_basis"] = {"pred": idx, "conf": round(t["conf"], 6),
                                      "entropy": round(t["entropy"], 6),
                                      "source": "cascade_teacher"}
            body["decision"] = {"state": "accept", "label": COARSE4_ZH[t["code"]],
                                "needs_review": False, "reason": "cascade_teacher"}
            body["decision_reason_zh"] = (
                f"轻量模型不确定，已由兜底模型复核为{COARSE4_ZH[t['code']]}"
                f"（置信度 {t['conf'] * 100:.1f}%）。")
            # lite profile 的检测是整图单框；教师接管后同步框标签，避免界面出现
            #「结论=其他垃圾、检测框=无法识别」的矛盾展示。
            detections = body.get("detections")
            if (body.get("detection_backend") == "full_image_fallback"
                    and isinstance(detections, list) and len(detections) == 1
                    and isinstance(detections[0], dict)):
                det = dict(detections[0])
                det.update({"code": t["code"], "coarse4": t["code"],
                            "label_zh": COARSE4_ZH[t["code"]],
                            "label_en": COARSE4_EN[t["code"]],
                            "score": round(t["conf"], 6)})
                body["detections"] = [det]
            try:
                from app.taxonomy4 import guidance4

                body["guidance"] = guidance4(t["code"])
            except Exception:                                     # noqa: BLE001
                pass
        else:
            body["decision"] = {"state": "unknown", "label": "无法识别 · 待人工补充",
                                "needs_review": True, "reason": "cascade_conflict"}
        body["cascade"] = cascade
        return body
