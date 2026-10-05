"""app.classify4 - 四分类识别 + 人工审核决策（M12 分支，与 /predict 平行）。

与 `/predict` 的关系
--------------------
`/predict` 是论文主线（六类 + 弃权，契约 docs\\04 §7）**一字不改**；
本模块服务 `/classify`：GB/T 19095-2019 **四大类**识别 + 投放引导 + 人工审核闭环。

决策策略（docs\\30 §2，写死）
---------------------------
1. 前向一次，得到 logits 与画像 embedding；``conf4``、``entropy4`` 由
   ``analysis.lib.probs.to_probs``（概率唯一出口）计算；
2. ``conf4 < tau_conf`` 或 ``entropy4 > tau_entropy`` → 需要人工复核（defer）；
3. defer 时查原型记忆（人工已确认样本的画像最近邻）：
   - ``max_cos >= memory_accept_cos`` → ``accept_memory``（类别取记忆标签，回显相似度）；
   - 否则 → ``unknown``：主标签「无法识别 · 待人工补充」，模型猜测降级为次要 chip；
4. 未 defer（accept）时，若 ``max_cos >= memory_hint_cos`` 且与预测不一致 → 附提示 chip。

所有阈值来自配置；未标定时用默认值并在模型卡中如实标注（不静默）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from analysis.lib.probs import predictive_entropy, to_probs
from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH, GUIDANCE

SCHEMA4_VERSION = "1.0.0"
UNKNOWN_LABEL = "无法识别 · 待人工补充"
DEFAULT_TAU_CONF = 0.60
DEFAULT_TAU_ENTROPY = 1.20
DEFAULT_MEMORY_ACCEPT = 0.90
DEFAULT_MEMORY_HINT = 0.95


class Classifier4NotLoaded(RuntimeError):
    """四分类 ONNX 缺失/非法（HTTP 422 classifier_not_loaded）。"""


class Classify4Error(RuntimeError):
    """推理失败（HTTP 500 由上层转 internal_error）。"""


def guidance_for(cid: int | None) -> dict | None:
    if cid is None:
        return None
    key = CATEGORY_KEYS[int(cid)]
    g = GUIDANCE[key]
    return {"category": key, "category_zh": CATEGORY_ZH[key],
            "tip": g["tip"], "examples": list(g["examples"])}


class Classifier4Service:
    """四分类 ONNX（双输出：logits + embedding）与决策策略。"""

    def __init__(self, cfg: dict, store, preprocess_fn, decode_fn) -> None:
        self.cfg = {
            "onnx_path": str(cfg.get("onnx_path") or ""),
            "run_id": str(cfg.get("run_id") or ""),
            "backbone": str(cfg.get("backbone") or "gcnet_eb3"),
            "image_size": int(cfg.get("image_size") or 224),
            "tau_conf": float(cfg.get("tau_conf", DEFAULT_TAU_CONF)),
            "tau_entropy": float(cfg.get("tau_entropy", DEFAULT_TAU_ENTROPY)),
            "memory_accept_cos": float(cfg.get("memory_accept_cos", DEFAULT_MEMORY_ACCEPT)),
            "memory_hint_cos": float(cfg.get("memory_hint_cos", DEFAULT_MEMORY_HINT)),
            "calibrated": bool(cfg.get("calibrated", False)),
        }
        self.store = store
        self._preprocess = preprocess_fn
        self._decode = decode_fn
        self.session = None
        self.input_name = None
        self.logits_name = None
        self.emb_name = None
        self.load_error = None
        self._load()

    # ---------------- 装载 ----------------
    def _load(self) -> None:
        path = Path(self.cfg["onnx_path"])
        try:
            if not path.is_file():
                raise Classifier4NotLoaded(f"四分类 ONNX 不存在：{path}")
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inputs = self.session.get_inputs()
            outputs = {o.name: o for o in self.session.get_outputs()}
            if len(inputs) != 1 or len(inputs[0].shape) != 4:
                raise Classifier4NotLoaded(f"ONNX 输入非法：{[i.shape for i in inputs]}")
            if "logits" not in outputs or "embedding" not in outputs:
                raise Classifier4NotLoaded(
                    f"ONNX 缺少 logits/embedding 双输出：{list(outputs)}（用 clf4.export_onnx 导出）")
            self.input_name = inputs[0].name
            self.logits_name = "logits"
            self.emb_name = "embedding"
        except Classifier4NotLoaded as exc:
            self.load_error = str(exc)
            self.session = None
        except Exception as exc:                                    # noqa: BLE001
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.session = None

    @property
    def loaded(self) -> bool:
        return self.session is not None

    # ---------------- 推理 ----------------
    def _run(self, x: np.ndarray) -> tuple:
        outs = self.session.run([self.logits_name, self.emb_name], {self.input_name: x})
        logits = np.asarray(outs[0], dtype=np.float32)
        emb = np.asarray(outs[1], dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != len(CATEGORY_KEYS):
            raise Classify4Error(f"logits shape 非法：{logits.shape}（期望 (N,4)）")
        if not np.all(np.isfinite(logits)):
            raise Classify4Error("logits 含 NaN/Inf")
        return logits, emb

    def classify(self, image_bytes: bytes) -> dict:
        if not self.loaded:
            raise Classifier4NotLoaded(self.load_error or "四分类模型未装载")
        t0 = time.perf_counter()
        img = self._decode(image_bytes)
        t1 = time.perf_counter()
        x = self._preprocess(img, self.cfg["image_size"])
        logits, emb = self._run(x)
        t2 = time.perf_counter()
        probs = to_probs(logits)[0]
        entropy = float(predictive_entropy(to_probs(logits))[0])
        order = np.argsort(probs)[::-1]
        pred = int(order[0])
        conf = float(probs[pred])
        topk = [{"category_id": int(c), "category": CATEGORY_KEYS[int(c)],
                 "category_zh": CATEGORY_ZH[CATEGORY_KEYS[int(c)]], "prob": round(float(probs[c]), 6)}
                for c in order]

        needs_review = bool(conf < self.cfg["tau_conf"] or entropy > self.cfg["tau_entropy"])
        reason = None
        if needs_review:
            reason = ("calibrated_confidence_below_threshold" if conf < self.cfg["tau_conf"]
                      else "predictive_entropy_above_threshold")

        memory = None
        if needs_review:
            memory = self.store.memory_query(emb[0])
        state, category_id, assert_note = "accept", pred, None
        memory_hit = False
        if needs_review:
            if memory is not None and memory["cos"] >= self.cfg["memory_accept_cos"]:
                state, category_id, memory_hit = "accept_memory", int(memory["category"]), True
                assert_note = "memory_prototype_match"
            else:
                state, category_id = "unknown", None
                assert_note = "deferred_to_human"
        hint = None
        if state == "accept":
            m = self.store.memory_query(emb[0])
            if m is not None and m["cos"] >= self.cfg["memory_hint_cos"] and \
                    int(m["category"]) != pred:
                hint = {"category_id": int(m["category"]),
                        "category_zh": CATEGORY_ZH[CATEGORY_KEYS[int(m["category"])]],
                        "cos": round(float(m["cos"]), 6),
                        "note": "人工确认过的相似画像给出不同类别（提示，不改变模型结论）"}

        from app.review_store import sha1_16
        sha1 = sha1_16(image_bytes)
        try:
            self.store.save_image(sha1, image_bytes)
        except Exception:                                          # noqa: BLE001
            pass
        action = self.store.record_classification(
            sha1, decision=state, embedding=emb[0], predicted_category=pred,
            conf4=round(conf, 6), entropy4=round(entropy, 6), topk=topk,
            memory_category=(int(memory["category"]) if memory_hit else None),
            memory_cos=(round(float(memory["cos"]), 6) if memory_hit else None),
            model_run_id=self.cfg["run_id"] or None)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "schema_version": SCHEMA4_VERSION,
            "sha1": sha1,
            "model": {"backbone": self.cfg["backbone"], "run_id": self.cfg["run_id"],
                      "image_size": self.cfg["image_size"], "n_classes": 4,
                      "thresholds": {"tau_conf": self.cfg["tau_conf"],
                                     "tau_entropy": self.cfg["tau_entropy"],
                                     "memory_accept_cos": self.cfg["memory_accept_cos"],
                                     "memory_hint_cos": self.cfg["memory_hint_cos"],
                                     "calibrated": self.cfg["calibrated"]}},
            "prediction": {
                "category_id": category_id,
                "category": (CATEGORY_KEYS[category_id] if category_id is not None else None),
                "category_zh": (CATEGORY_ZH[CATEGORY_KEYS[category_id]]
                                if category_id is not None else UNKNOWN_LABEL),
                "confidence": round(conf, 6),
                "entropy": round(entropy, 6),
                "topk": topk,
                "model_guess": {"category_id": pred, "category": CATEGORY_KEYS[pred],
                                "category_zh": CATEGORY_ZH[CATEGORY_KEYS[pred]],
                                "prob": round(conf, 6)},
            },
            "decision": {"state": state, "reason": reason, "needs_review": state == "unknown",
                         "assert_note": assert_note,
                         "label": (CATEGORY_ZH[CATEGORY_KEYS[category_id]]
                                   if category_id is not None else UNKNOWN_LABEL)},
            "memory": {"hit": memory_hit, "cos": (round(float(memory["cos"]), 6)
                                                  if memory is not None else None),
                       "n_prototypes": int((memory or {}).get("n_prototypes", 0)),
                       "source_sha1": (memory or {}).get("sha1")},
            "hint": hint,
            "guidance": guidance_for(category_id),
            "review": {"sha1": sha1, "status": "pending",
                       "image_url": f"/review/image/{sha1}", "action": action},
            "timing": {"preprocess_ms": round((t1 - t0) * 1000.0, 3),
                       "inference_ms": round((t2 - t1) * 1000.0, 3),
                       "total_ms": round(total_ms, 3)},
        }

    # ---------------- 模型卡 ----------------
    def card(self) -> dict:
        from clf4.card import build_card
        card = build_card(run_id=self.cfg["run_id"] or None, backbone=self.cfg["backbone"],
                          image_size=self.cfg["image_size"], tau_conf=self.cfg["tau_conf"],
                          tau_ent=self.cfg["tau_entropy"],
                          memory_accept=self.cfg["memory_accept_cos"],
                          memory_hint=self.cfg["memory_hint_cos"],
                          onnx_path=self.cfg["onnx_path"])
        card["model_loaded"] = self.loaded
        card["load_error"] = self.load_error
        try:
            card["review_stats"] = self.store.stats()
        except Exception as exc:                                    # noqa: BLE001
            card["review_stats"] = {"error": f"{type(exc).__name__}: {exc}"}
        return card
