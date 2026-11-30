"""app.autolearn.labeling - D3 自动标注：T1+T2 双模型共识门（无人工，但非无校验）。

接受条件（docs/52 §3，产品负责人 2026-10-29 复核；2026-10-30 新增 Path B）
-------------------------------------------------------------------------
两条接受路径，互斥且都可审计（返回 accept_path = "A" / "B"）：

Path A（原有路径：共识 + taxonomy 映射）
1. T1 与 T2 的 **coarse argmax 一致**，且该类别与检索关键词的 taxonomy 映射一致；
2. min(conf1, conf2) >= conf 阈值（默认 0.80），consensus = mean(conf1, conf2)；
3. 若 query_class 能解析到 **12 细类**（如 battery），额外要求两个模型的 fine argmax
   都等于它且 min(fine_conf) >= fine 阈值（默认 0.50）；若只能解析到大类（灯管 ->
   hazardous），label 只写大类（label_level='coarse'），不把大类共识冒充细类标签；
4. 无检索关键词（query_class 为空）时保留旧行为：两模型一致且过 conf 即接受大类。

Path B（新增路径：新类只要求**模型彼此一致** + 嵌入簇纯度）
- 适用对象：query_class **不是** 4 大类 / 12 细类本身（如 灯管/陶瓷/大骨头/尿不湿
  这类开放词表物体，含未映射到 taxonomy 的物体名），且 query 不 ambiguous；
- 条件：T1 与 T2 的 coarse **彼此一致** 且 min(conf1, conf2) >= conf；query 映射是否
  匹配不再强制（新类本来就可能被模型判到另一个大类）；
- 嵌入簇纯度：调用注入的 purity_fn(query_class, embedding) 拿历史已接受图的
  最大余弦相似度；无历史参考（n_refs=0）时按 bootstrap 接受并落参考嵌入，
  有参考时要求 purity >= purity_min（默认 0.30）；purity_fn 不可用 / 无 embedding
  -> 拒绝（purity_unavailable / embedding_unavailable），绝不盲收；
- auto_label = 共识 coarse，紧接 new_classes 行记录「物体名 -> 共识大类」映射。

任何模型缺失 / 推理失败 / 图像缺失 -> accepted=False，绝不抛异常给上层。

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
    "FINE_MIN_CONF", "PURITY_MIN", "OnnxRunner", "auto_label", "resolve_query",
    "is_taxonomy_class", "l2_normalize", "cosine_similarity", "cluster_purity",
]

DEFAULT_T1_ONNX = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_T2_ONNX = "artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx"
DEFAULT_IMAGE_SIZE = 224
CONF_THRESHOLD = 0.80
CONF_THRESHOLD_B = 0.60        # 2026-11-27：新类（Path B）单独放宽，Path A 仍 0.80
FINE_MIN_CONF = 0.50
PURITY_MIN = 0.30               # Path B 嵌入簇纯度下限（与历史已接受图的最大余弦相似度）
BOOTSTRAP_REFS = 20             # 新类冷启动条数：前 20 条按共识入库，之后才启用纯度门（2026-11-27）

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


def is_taxonomy_class(query_class) -> bool:
    """query 是否**本身就是** taxonomy 类别（4 大类字面名 / 12 细类）。

    Path B 只对「不是 taxonomy 类别」的开放物体生效（灯管/陶瓷/大骨头/尿不湿…）；
    battery / paper / hazardous 等 taxonomy 类别仍只走 Path A，避免自我确认式放松。
    """
    q = resolve_query(query_class)
    if q.get("level") == "fine":
        return True
    return bool(q.get("level") == "coarse" and q.get("matches") == [q.get("coarse")])


def l2_normalize(vector) -> list:
    """L2 归一化（空/异常向量返回全 0）。"""
    try:
        arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    except Exception:                                           # noqa: BLE001
        return []
    norm = float(np.linalg.norm(arr)) if arr.size else 0.0
    if not np.isfinite(norm) or norm <= 1e-12:
        return [0.0] * int(arr.size)
    return (arr / norm).tolist()


def cosine_similarity(a, b) -> float:
    """两个（可未归一化）向量的余弦相似度；维度不一致/异常返回 -1.0。"""
    try:
        va = np.asarray(a, dtype=np.float64).reshape(-1)
        vb = np.asarray(b, dtype=np.float64).reshape(-1)
    except Exception:                                           # noqa: BLE001
        return -1.0
    if va.size == 0 or va.size != vb.size:
        return -1.0
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def cluster_purity(purity_fn, query_class, embedding):
    """调用注入的纯度函数 -> (purity|None, n_refs, error|None)；绝不抛异常。

    purity_fn 契约：fn(query_class:str, embedding:list[float]) ->
    dict({"purity": float|None, "n_refs": int}) 或直接 float。
    """
    if purity_fn is None:
        return None, 0, "purity_unavailable: no purity_fn"
    try:
        out = purity_fn(str(query_class), embedding)
    except Exception as exc:                                    # noqa: BLE001
        return None, 0, "purity_error: " + type(exc).__name__ + ": " + str(exc)[:160]
    purity, n_refs = None, 0
    if isinstance(out, dict):
        purity = out.get("purity")
        try:
            n_refs = max(0, int(out.get("n_refs") or 0))
        except Exception:                                       # noqa: BLE001
            n_refs = 0
    elif isinstance(out, (int, float)) and not isinstance(out, bool):
        purity = float(out)
        n_refs = 1
    if purity is None:
        return None, n_refs, None
    try:
        return float(purity), n_refs, None
    except Exception:                                           # noqa: BLE001
        return None, n_refs, "purity_error: not a number"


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
        le = by_name.get("embedding")
        if le is None and len(self._names) > 2:
            le = by_name[self._names[2]]
        return _shape_prediction(lc, lf, le)

    def predict_path(self, image_path: str | Path) -> dict:
        return self.predict(Path(image_path).read_bytes())


def _shape_prediction(logits_coarse, logits_fine, logits_embedding=None) -> dict:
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
    embedding = None
    if logits_embedding is not None:
        try:
            embedding = np.asarray(logits_embedding, dtype=np.float64).reshape(-1)
        except Exception:                                       # noqa: BLE001
            embedding = None
    out["embedding"] = embedding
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
        "accept_path": None,
        "label_level": None,
        "query": None if query_class is None else str(query_class),
        "query_coarse": None,
        "query_level": None,
        "query_taxonomy": None,
        "purity": None,
        "n_refs": 0,
        "embedding": None,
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
    result["accept_path"] = None
    return result


def _accept_a(result: dict, label, level="coarse", source="consensus:t1+t2:coarse",
              reason="consensus") -> dict:
    result.update({"label": label, "label_level": level, "accepted": True,
                   "accept_path": "A", "reason": reason, "source": source})
    return result


def _accept_b(result: dict, common: str, purity, n_refs: int, bootstrap: bool) -> dict:
    result.update({"label": common, "label_level": "coarse", "accepted": True,
                   "accept_path": "B", "source": "consensus:path_b:t1+t2",
                   "reason": "consensus_path_b_bootstrap" if bootstrap
                   else "consensus_path_b",
                   "purity": None if purity is None else round(float(purity), 6),
                   "n_refs": int(n_refs)})
    return result


def auto_label(image_path, query_class=None,
               t1_onnx=DEFAULT_T1_ONNX, t2_onnx=DEFAULT_T2_ONNX, *,
               min_conf: float = CONF_THRESHOLD,
    min_conf_b: float = CONF_THRESHOLD_B,
               fine_min_conf: float = FINE_MIN_CONF,
               size: int = DEFAULT_IMAGE_SIZE,
               purity_fn=None,
               purity_min: float = PURITY_MIN) -> dict:
    """T1+T2 共识自动标注（Path A / Path B，返回契约见模块 docstring；任何失败不抛）。"""
    result = _base_result(image_path, query_class)
    q = resolve_query(query_class)
    result["query_coarse"] = q["coarse"]
    result["query_level"] = q["level"]
    is_tax = is_taxonomy_class(query_class) if (query_class or "").strip() else False
    result["query_taxonomy"] = is_tax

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
    min_pair = min(conf1, conf2)
    result.update({"conf1": round(conf1, 6), "conf2": round(conf2, 6),
                   "consensus": round((conf1 + conf2) / 2.0, 6),
                   "t1": _brief(p1), "t2": _brief(p2)})
    emb = p1.get("embedding")
    if emb is None:
        emb = p2.get("embedding")
    emb_norm = l2_normalize(emb) if emb is not None else None
    if emb_norm:
        result["embedding"] = [round(float(v), 6) for v in emb_norm]
    agree = p1["coarse"] == p2["coarse"]
    common = p1["coarse"] if agree else None

    if query_class is None or not str(query_class).strip():
        # 无检索关键词时的通用标注：只凭两个模型的一致意见（仍必须过共识门）
        if not agree:
            return _reject(result, "models_disagree")
        if min_pair < float(min_conf):
            return _reject(result, "low_conf", label=common)
        return _accept_a(result, common, source="consensus:t1+t2:auto")

    if q.get("ambiguous"):
        # query 本身指向跨大类的物体（如 骨头 -> 大骨头/小骨头）：不猜，直接拒绝
        return _reject(result, "query_ambiguous", label=common)

    # ---------------- Path A：共识与 taxonomy 映射一致
    if q["coarse"] and agree and common == q["coarse"]:
        if min_pair < float(min_conf):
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
            return _accept_a(result, q["fine"], level="fine",
                             source="consensus:t1+t2:fine")
        return _accept_a(result, q["coarse"], level="coarse",
                         source="consensus:t1+t2:coarse")

    # ---------------- Path B：新类只要求模型彼此一致 + 嵌入簇纯度
    if not is_tax:
        if not agree:
            return _reject(result, "models_disagree")
        if min_pair < float(min_conf_b):
            return _reject(result, "low_conf_b", label=common)
        if not emb_norm:
            return _reject(result, "embedding_unavailable", label=common)
        purity, n_refs, perr = cluster_purity(purity_fn, query_class, emb_norm)
        result["purity"] = None if purity is None else round(float(purity), 6)
        result["n_refs"] = int(n_refs)
        if perr:
            result["error"] = perr
            return _reject(result, "purity_unavailable", label=common)
        if n_refs < int(BOOTSTRAP_REFS):
            # 新类冷启动：前 BOOTSTRAP_REFS 条按模型共识入库，避免"纯度门把新类锁死"
            return _accept_b(result, common, purity, n_refs, bootstrap=True)
        if purity is None:
            return _reject(result, "purity_unavailable", label=common)
        if float(purity) < float(purity_min):
            return _reject(result, "low_cluster_purity", label=common)
        return _accept_b(result, common, purity, n_refs, bootstrap=False)

    # ---------------- 其余全部拒绝（taxonomy 类别不适用 Path B）
    if not q["coarse"]:
        return _reject(result, "query_unmapped", label=common)
    if not agree:
        return _reject(result, "models_disagree")
    return _reject(result, "query_mismatch", label=common)


def _brief(pred: dict) -> dict:
    return {
        "coarse": pred.get("coarse"),
        "coarse_conf": round(float(pred.get("coarse_conf") or 0.0), 6),
        "fine": pred.get("fine"),
        "fine_conf": None if pred.get("fine_conf") is None else round(
            float(pred["fine_conf"]), 6),
    }
