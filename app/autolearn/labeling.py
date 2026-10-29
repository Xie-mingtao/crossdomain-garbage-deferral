"""app.autolearn.labeling - D3 自动标注：T1+T2 双模型共识门（无人工，但非无校验）。

接受条件（docs/52 §3，产品负责人 2026-10-29 复核）
------------------------------------------------
1. T1 与 T2 的 **coarse argmax 一致**，且该类别与检索关键词的 taxonomy 映射一致；
2. min(conf1, conf2) >= conf 阈值（默认 0.80），consensus = mean(conf1, conf2)；
3. 若 query_class 能解析到 **12 细类**（如 battery），额外要求两个模型的 fine argmax
   都等于它且 min(fine_conf) >= fine 阈值（默认 0.50）——细类标签是比大类更强的断言，
   不满足则拒绝；若 query_class 只能解析到大类（如 灯管 -> hazardous），
   label 只写大类（label_level='coarse'），绝不把「大类共识」冒充成未验证的细类标签；
4. 任何模型缺失 / 推理失败 / 图像缺失 -> accepted=False，绝不抛异常给上层。

taxonomy 映射来源（不新造分类语义）
----------------------------------
- 12 细类：gbt.taxonomy.FINE12_ORDER / FINE12_ZH；
- 四大类：gbt.taxonomy.normalize_coarse4（含 other/wet/... 别名）；
- 开放词表（灯管/陶瓷/大骨头/尿不湿等数据集未单列的物体）：clf4.prompts4.OBJECTS
  的中文名/英文名子串匹配，要求命中的物体**全部属于同一大类**，否则判为 ambiguous
  并拒绝（避免把 大骨头(其他) 与 小骨头(厨余) 混为一类）。

返回契约（auto_label）
----------------------
{"label", "source", "consensus", "accepted", "label_level", "query", "query_coarse",
 "reason", "conf1", "conf2", "t1", "t2", "image_path", "error"}
- source：accepted 时 "consensus:t1+t2:fine|coarse"；rejected 时 "rejected:<reason>"；
- consensus：mean(conf1, conf2)（两个模型都跑成功时才有值）；
- 模型未通过时 label 为 None 或双方一致的模型预测（仅供审计，绝不会被写成 accepted）。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from gbt.taxonomy import COARSE4, FINE12_ORDER, FINE12_ZH, normalize_coarse4

__all__ = [
    "DEFAULT_T1_ONNX", "DEFAULT_T2_ONNX", "DEFAULT_IMAGE_SIZE", "CONF_THRESHOLD",
    "FINE_MIN_CONF", "OnnxRunner", "auto_label", "resolve_query",
]

DEFAULT_T1_ONNX = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_T2_ONNX = "artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx"
DEFAULT_IMAGE_SIZE = 224
CONF_THRESHOLD = 0.80
FINE_MIN_CONF = 0.50

_FINE_ZH = dict(FINE12_ZH)
_RUNNER_CACHE: dict = {}
_OBJECTS = None


def _default_preprocess(image_bytes: bytes, size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """复用 app.cascade.preprocess（短边 resize int(224*1.14) -> 中心裁剪 -> ImageNet 归一化）。"""
    from app.cascade import preprocess
    return preprocess(image_bytes, int(size))


def _softmax(logits) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    x = x - float(x.max())
    e = np.exp(x)
    return e / float(e.sum())


def _objects() -> tuple:
    """clf4.prompts4.OBJECTS 的开放词表（导入失败则退回空表，不影响细类/大类解析）。"""
    global _OBJECTS
    if _OBJECTS is None:
        try:
            from clf4.prompts4 import OBJECTS
            _OBJECTS = tuple(OBJECTS)
        except Exception:                                       # noqa: BLE001
            _OBJECTS = ()
    return _OBJECTS


def resolve_query(query_class) -> dict:
    """把检索用的类别名解析成 taxonomy 坐标。

    返回 {"input", "coarse", "fine", "level", "unmapped", "ambiguous", "matches"}：
    - level='fine'：query 命中 12 细类（code 或中文名），coarse 由 FINE12 映射推出；
    - level='coarse'：query 命中四大类（含别名）或开放词表里**同一大类**的物体名；
    - level=None：无法解析（unmapped）或开放词表命中跨大类（ambiguous）——都不可接受。
    """
    q = "" if query_class is None else str(query_class).strip()
    out = {"input": q or None, "coarse": None, "fine": None, "level": None,
           "unmapped": True, "ambiguous": False, "matches": []}
    if not q:
        return out
    ql = q.lower()

    # 1) 12 细类：code / 中文名
    fine = None
    if ql in FINE12_ORDER:
        fine = ql
    else:
        for code, zh in _FINE_ZH.items():
            if q == zh:
                fine = code
                break
    if fine:
        out.update({"fine": fine, "coarse": _fine_coarse4(fine), "level": "fine",
                    "unmapped": False, "matches": [fine]})
        return out

    # 2) 四大类（含 gbt 别名）
    c = normalize_coarse4(q)
    if c in COARSE4:
        out.update({"coarse": c, "level": "coarse", "unmapped": False,
                    "matches": [c]})
        return out

    # 3) 开放词表：中文名子串 / 英文词元子集匹配，要求命中物体同属一个大类
    cids, matches = [], []
    q_tokens = _en_tokens(q)
    for obj in _objects():
        try:
            key, cid, en, zh = obj[0], int(obj[1]), str(obj[2]), str(obj[3])
        except Exception:                                       # noqa: BLE001
            continue
        zh_hit = bool(zh) and (q in zh or zh in q)
        en_tokens = _en_tokens(en)
        en_hit = bool(q_tokens) and q_tokens.issubset(en_tokens)
        if zh_hit or en_hit:
            cids.append(cid)
            if key not in matches:
                matches.append(key)
    if not cids:
        return out
    uniq = sorted(set(cids))
    if len(uniq) > 1:
        out.update({"ambiguous": True, "matches": matches})
        return out
    if not (0 <= uniq[0] < len(COARSE4)):
        return out
    out.update({"coarse": COARSE4[uniq[0]], "level": "coarse", "unmapped": False,
                "matches": matches})
    return out


def _en_tokens(text) -> set:
    """英文关键词归一为词元集合（忽略 the/a/of 等停用词与标点）。"""
    import re
    tokens = set(re.findall(r"[a-z0-9]+", str(text or "").lower()))
    return tokens - {"a", "an", "the", "of", "and", "or", "in", "on", "for",
                     "with", "used", "old", "photo", "image"}


def _fine_coarse4(fine: str) -> str | None:
    try:
        from gbt.taxonomy import FINE12_TO_COARSE4
        return FINE12_TO_COARSE4.get(fine)
    except Exception:                                           # noqa: BLE001
        return None


class OnnxRunner:
    """多任务 ONNX 推理器（logits_coarse / logits_fine / embedding 三输出，懒加载）。"""

    def __init__(self, onnx_path: str | Path, *, size: int = DEFAULT_IMAGE_SIZE,
                 preprocess_fn=None) -> None:
        self.path = str(onnx_path)
        self.size = int(size)
        self._preprocess = preprocess_fn or _default_preprocess
        self._sess = None
        self._names: list = []
        self._input = None
        self._err: str | None = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        try:
            self._ensure()
            return True
        except Exception as exc:                                # noqa: BLE001
            self._err = type(exc).__name__ + ": " + str(exc)
            return False

    def _ensure(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            if not Path(self.path).is_file():
                raise FileNotFoundError("ONNX 不存在：" + self.path)
            import onnxruntime as ort
            sess = ort.InferenceSession(self.path, providers=["CPUExecutionProvider"])
            self._names = [o.name for o in sess.get_outputs()]
            self._input = sess.get_inputs()[0].name
            self._sess = sess

    def predict(self, image_bytes: bytes) -> dict:
        """单张前向：返回 coarse/fine 预测与置信度（失败向上抛 RuntimeError）。"""
        self._ensure()
        x = self._preprocess(image_bytes, self.size)
        with self._lock:
            outs = self._sess.run(self._names, {self._input: x})
        by_name = dict(zip(self._names, outs))
        lc = by_name.get("logits_coarse")
        if lc is None and self._names:
            lc = by_name[self._names[0]]
        lf = by_name.get("logits_fine")
        if lf is None and len(self._names) > 1:
            lf = by_name[self._names[1]]
        return _shape_prediction(lc, lf)

    def predict_path(self, image_path: str | Path) -> dict:
        return self.predict(Path(image_path).read_bytes())


def _shape_prediction(logits_coarse, logits_fine) -> dict:
    pc = _softmax(np.asarray(logits_coarse)[0])
    ci = int(pc.argmax())
    out = {
        "coarse": COARSE4[ci],
        "coarse_index": ci,
        "coarse_conf": float(pc[ci]),
        "coarse_probs": {COARSE4[i]: round(float(pc[i]), 6) for i in range(len(COARSE4))},
        "fine": None,
        "fine_conf": None,
    }
    if logits_fine is not None:
        pf = _softmax(np.asarray(logits_fine)[0])
        if pf.size >= len(FINE12_ORDER):
            fi = int(pf.argmax())
            out["fine"] = FINE12_ORDER[fi]
            out["fine_conf"] = float(pf[fi])
    return out


def _load_runner(onnx_path, *, size: int = DEFAULT_IMAGE_SIZE) -> OnnxRunner:
    """按路径缓存推理器（一次进程只加载一次 ONNX；单测会 monkeypatch 本函数）。"""
    key = (str(Path(onnx_path)), int(size))
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        runner = OnnxRunner(onnx_path, size=int(size))
        _RUNNER_CACHE[key] = runner
    return runner


def _predict(onnx_path, image_bytes: bytes, size: int):
    """执行一次前向；返回 (pred_dict, error_str)，绝不向上抛。"""
    try:
        runner = _load_runner(onnx_path, size=int(size))
        pred = runner.predict(image_bytes)
    except Exception as exc:                                    # noqa: BLE001
        return None, type(exc).__name__ + ": " + str(exc)[:300]
    if not isinstance(pred, dict) or pred.get("coarse") not in COARSE4:
        return None, "invalid_prediction: " + repr(pred)[:200]
    return pred, None


def _base_result(image_path, query_class) -> dict:
    return {
        "label": None,
        "source": "rejected:error",
        "consensus": None,
        "accepted": False,
        "label_level": None,
        "query": None if query_class is None else str(query_class),
        "query_coarse": None,
        "query_level": None,
        "reason": "",
        "conf1": None,
        "conf2": None,
        "t1": None,
        "t2": None,
        "image_path": str(image_path),
        "error": None,
    }


def _reject(result: dict, reason: str, label=None, level=None) -> dict:
    result["accepted"] = False
    result["reason"] = reason
    result["source"] = "rejected:" + reason
    result["label"] = label
    result["label_level"] = level
    return result


def auto_label(image_path, query_class=None,
               t1_onnx=DEFAULT_T1_ONNX, t2_onnx=DEFAULT_T2_ONNX, *,
               min_conf: float = CONF_THRESHOLD,
               fine_min_conf: float = FINE_MIN_CONF,
               size: int = DEFAULT_IMAGE_SIZE) -> dict:
    """T1+T2 共识自动标注（返回契约见模块 docstring；任何失败都不抛异常）。"""
    result = _base_result(image_path, query_class)
    q = resolve_query(query_class)
    result["query_coarse"] = q["coarse"]
    result["query_level"] = q["level"]

    path = Path(str(image_path))
    if not path.is_file():
        result["error"] = "image not found: " + str(path)
        return _reject(result, "missing_image")
    try:
        data = path.read_bytes()
    except Exception as exc:                                    # noqa: BLE001
        result["error"] = type(exc).__name__ + ": " + str(exc)
        return _reject(result, "read_failed")

    p1, err1 = _predict(t1_onnx, data, int(size))
    if p1 is None:
        result["error"] = "t1: " + (err1 or "unknown")
        return _reject(result, "t1_failed")
    p2, err2 = _predict(t2_onnx, data, int(size))
    if p2 is None:
        result["error"] = "t2: " + (err2 or "unknown")
        return _reject(result, "t2_failed")

    conf1, conf2 = float(p1["coarse_conf"]), float(p2["coarse_conf"])
    result.update({"conf1": round(conf1, 6), "conf2": round(conf2, 6),
                   "consensus": round((conf1 + conf2) / 2.0, 6),
                   "t1": _brief(p1), "t2": _brief(p2)})
    agree = p1["coarse"] == p2["coarse"]
    common = p1["coarse"] if agree else None

    if query_class is None or not str(query_class).strip():
        # 无检索关键词时的通用标注：只凭两个模型的一致意见（仍必须过共识门）
        if not agree:
            return _reject(result, "models_disagree")
        if min(conf1, conf2) < float(min_conf):
            return _reject(result, "low_conf", label=common)
        result.update({"label": common, "label_level": "coarse", "accepted": True,
                       "reason": "consensus", "source": "consensus:t1+t2:auto"})
        return result

    if not q["coarse"]:
        return _reject(result, "query_ambiguous" if q.get("ambiguous") else "query_unmapped",
                       label=common)
    if not agree:
        return _reject(result, "models_disagree")
    if common != q["coarse"]:
        return _reject(result, "query_mismatch", label=common)
    if min(conf1, conf2) < float(min_conf):
        return _reject(result, "low_conf", label=common)

    if q["level"] == "fine":
        f1, f2 = p1.get("fine"), p2.get("fine")
        if not (f1 == f2 == q["fine"]):
            return _reject(result, "fine_mismatch", label=f1 if f1 == f2 else None,
                           level="fine" if f1 == f2 else None)
        fine_conf = min(float(p1.get("fine_conf") or 0.0),
                        float(p2.get("fine_conf") or 0.0))
        if fine_conf < float(fine_min_conf):
            return _reject(result, "low_fine_conf", label=q["fine"], level="fine")
        result.update({"label": q["fine"], "label_level": "fine", "accepted": True,
                       "reason": "consensus",
                       "source": "consensus:t1+t2:fine"})
        return result

    result.update({"label": q["coarse"], "label_level": "coarse", "accepted": True,
                   "reason": "consensus",
                   "source": "consensus:t1+t2:coarse"})
    return result


def _brief(pred: dict) -> dict:
    return {
        "coarse": pred.get("coarse"),
        "coarse_conf": round(float(pred.get("coarse_conf") or 0.0), 6),
        "fine": pred.get("fine"),
        "fine_conf": None if pred.get("fine_conf") is None else round(
            float(pred["fine_conf"]), 6),
    }
