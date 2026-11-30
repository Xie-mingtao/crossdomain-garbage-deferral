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
4. 未 defer（accept）时，若 ``max_cos >= memory_override_cos`` 且与预测不一致 → **记忆覆盖**（D-36）：
   模型自信却与人工确认过的近邻画像冲突时采用人工结论（过度自信的犰实落地）；
   ``memory_override_cos <= 0`` 表示关闭覆盖，退回历史行为（``max_cos >= memory_hint_cos`` 时仅附提示 chip）。

所有阈值来自配置；未标定时用默认值并在模型卡中如实标注（不静默）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from analysis.lib.probs import predictive_entropy, to_probs
from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH, GUIDANCE
from app import taxonomy4
from app.clip4 import clip_predict
from app.detect4 import Detector4
from app.fine4 import FineHead

SCHEMA4_VERSION = "1.0.0"          # /review 等历史字段沿用的版本串
SCHEMA4_CONTRACT_VERSION = 2       # 契约 v2（/classify 的 schema_version）
UNKNOWN_LABEL = "无法识别 · 待人工补充"
UNKNOWN_LABEL_ZH = "无法识别"
DEFAULT_TAU_CONF = 0.60
DEFAULT_TAU_ENTROPY = 1.20
DEFAULT_MEMORY_ACCEPT = 0.90
DEFAULT_MEMORY_HINT = 0.95
DEFAULT_MEMORY_MARGIN = 0.02        # D-17：cos1 - cos2 的最小间距（退化画像保护）
DEFAULT_MEMORY_OVERRIDE = 0.90     # D-36：模型"自信接受"但人工确认近邻 cos >= 它且类别冲突 -> 记忆覆盖
DEFAULT_MEMORY_NOVELTY = 0.0        # D-28：新颖度门；<=0 表示关闭（阈值由 tools.calibrate_evidence 在标定域上拟合后回填）


class Classifier4NotLoaded(RuntimeError):
    """四分类 ONNX 缺失/非法（HTTP 422 classifier_not_loaded）。"""


class Classify4Error(RuntimeError):
    """推理失败（HTTP 500 由上层转 internal_error）。"""


def guidance_for(cid: int | None) -> dict | None:
    """历史字段（category/category_zh/tip/examples）+ 契约 v2 的 title_zh/steps_zh/bin_color。"""
    if cid is None:
        return None
    key = CATEGORY_KEYS[int(cid)]
    g = GUIDANCE[key]
    code = taxonomy4.coarse4_code(int(cid))
    payload = {"category": key, "category_zh": CATEGORY_ZH[key],
               "tip": g["tip"], "examples": list(g["examples"])}
    v2 = taxonomy4.guidance4(code)
    if v2:
        payload.update({"title_zh": v2["title_zh"], "steps_zh": v2["steps_zh"],
                        "bin_color": v2["bin_color"], "code": code,
                        "label_zh": v2["label_zh"], "label_en": v2["label_en"]})
    return payload


def decision_reason_zh(state: str, conf: float, memory: dict | None, tau_conf: float,
                       assert_note: str | None = None,
                       margin_threshold: float | None = None) -> str:
    if state == "accept":
        return "置信度 %.2f 不低于阈值 %.2f 且不确定性正常，可直接投放。" % (conf, tau_conf)
    if assert_note == "memory_override_overconfident":
        cos = float((memory or {}).get("cos") or 0.0)
        return ("模型虽自信（置信度 %.2f 不低于阈值 %.2f），但人工确认过的近邻画像给出"
                "不同类别（cos=%.3f），判定为过度自信，采用人工结论。" % (conf, tau_conf, cos))
    if state == "accept_memory":
        cos = float((memory or {}).get("cos") or 0.0)
        return "模型置信度不足，但原型记忆命中人工确认样本（cos=%.3f），采用人工结论。" % cos
    if assert_note == "novelty_below_threshold":
        return ("与训练库里任何一张图都不相似（kNN 库 top-1 余弦低于新颖度门），"
                "判为「无法识别 · 待人工补充」，已转人工复核。")
    if assert_note == "memory_margin_too_small":
        cos1 = float((memory or {}).get("cos") or 0.0)
        cos2 = (memory or {}).get("cos2")
        delta = (None if cos2 is None else cos1 - float(cos2))
        return ("模型置信度不足；原型记忆虽命中，但与次近邻过近"
                "（cos1=%.3f，cos2=%.3f，间距=%.3f < margin=%.3f），"
                "不足以确认，已转人工复核。" % (cos1, float(cos2 or 0.0),
                                              float(delta or 0.0),
                                              float(margin_threshold or 0.0)))
    return "模型置信度不足且原型记忆未命中，已转人工复核（待人工补充类别）。"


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
            # D-17 二级守卫：最近邻与次近邻的最小间距（configs/app.yaml classifier4.memory_margin）
            "memory_margin": float(cfg.get("memory_margin", DEFAULT_MEMORY_MARGIN)),
            # D-36：强记忆覆盖阈值（人工确认画像 vs 过度自信的模型结论）
            "memory_override_cos": float(cfg.get("memory_override_cos",
                                                DEFAULT_MEMORY_OVERRIDE)),
            # D-28 新颖度门：kNN 库 top-1 余弦低于它 -> 不猜，直接转人工（<=0 关闭）
            "memory_novelty_cos": float(cfg.get("memory_novelty_cos",
                                                DEFAULT_MEMORY_NOVELTY)),
            "calibrated": bool(cfg.get("calibrated", False)),
            # ---- 契约 v2：细类头与检测器（缺失即降级，绝不阻断主链路） ----
            "fine_enabled": bool(cfg.get("fine_enabled", True)),
            "fine_onnx_path": str(cfg.get("fine_onnx_path") or ""),
            "fine_run_id": str(cfg.get("fine_run_id") or ""),
            "fine_fallback_run": str(cfg.get("fine_fallback_run") or ""),
            "fine_topk": int(cfg.get("fine_topk") or 3),
            "fine_models_dir": str(cfg.get("fine_models_dir") or "artifacts/clf4/models"),
            "fine_runs_dir": str(cfg.get("fine_runs_dir") or "artifacts/clf4/runs"),
            "detector_enabled": bool(cfg.get("detector_enabled", True)),
            # D-13 方案 1：PyTorch checkpoint（tools/eval_detect4 同款），不走 ONNX/YOLO
            "detector_checkpoint_path": str(
                cfg.get("detector_checkpoint_path")
                or "artifacts/clf4/models/detect4_taco.pt"),
            "detector_image_size": int(cfg.get("detector_image_size") or 320),
            "detector_device": str(cfg.get("detector_device") or "cpu"),
            "detector_conf": float(cfg.get("detector_conf", 0.25)),
            "detector_iou": float(cfg.get("detector_iou", 0.5)),
            "detector_max_items": int(cfg.get("detector_max_items") or 20),
            # ---- D-21 多证据融合：四分类头 + 12 细类头（映射到四大类）+ 嵌入 k 近邻 ----
            # 默认关闭；只有 configs/app.yaml 显式打开 evidence_fusion 时才改变决策口径，
            # 因此既有单测与冻结契约不受影响。
            "evidence_fusion": bool(cfg.get("evidence_fusion", False)),
            "knn_enabled": bool(cfg.get("knn_enabled", True)),
            "knn_bank": str(cfg.get("knn_bank") or "artifacts/clf4/knn/bank.npz"),
            "knn_mode": str(cfg.get("knn_mode") or "balanced"),
            "knn_k": int(cfg.get("knn_k") or 15),
            "knn_per_class": int(cfg.get("knn_per_class") or 3),
            "knn_pool": int(cfg.get("knn_pool") or 100),
            # D-37：人工确认样本（原型记忆）并入 kNN 证据库的目录
            "review_dir": str(cfg.get("review_dir") or "artifacts/review"),
            # D-37：画像宽度（与四分类 ONNX 的 embedding 输出一致，GCNet-EB3 = 1536）。
            # 缺失会使原型库加载报 KeyError 而静默降级（由 D-37 单测披露）。
            "embed_dim": int(cfg.get("embed_dim") or 1536),
            "fuse_w_coarse": float(cfg.get("fuse_w_coarse", 0.35)),
            "fuse_w_fine": float(cfg.get("fuse_w_fine", 0.35)),
            "fuse_w_knn": float(cfg.get("fuse_w_knn", 1.0)),
            # ---- D-39 CLIP 零样本通道（开放词表）----
            "clip_enabled": bool(cfg.get("clip_enabled", False)),
            "clip_weights": str(cfg.get("clip_weights") or "artifacts/clip/ViT-B-32.pt"),
            "clip_bias": str(cfg.get("clip_bias") or ""),
            "clip_device": str(cfg.get("clip_device") or "cpu"),
            "clip_topk": int(cfg.get("clip_topk") or 3),
            "clip_novelty_cos": float(cfg.get("clip_novelty_cos", 0.0)),
            "clip_views": str(cfg.get("clip_views") or ""),
            "fuse_w_clip": float(cfg.get("fuse_w_clip", 0.0)),
            # ---- D-45 CLIP-embedding kNN bank (retrieval side of the open vocabulary;
            # independent of the zero-shot channel and complementary to it) ----
            "clip_knn_enabled": bool(cfg.get("clip_knn_enabled", False)),
            "clip_knn_bank": str(cfg.get("clip_knn_bank")
                                 or "artifacts/clip/bank_clip_live.npz"),
            "clip_knn_k": int(cfg.get("clip_knn_k") or 20),
            "clip_knn_beta": float(cfg.get("clip_knn_beta", 20.0)),
            "clip_knn_bias": str(cfg.get("clip_knn_bias") or ""),
            "clip_knn_views": str(cfg.get("clip_knn_views") or ""),
            "fuse_w_clipknn": float(cfg.get("fuse_w_clipknn", 0.0)),
        }
        self.store = store
        self._preprocess = preprocess_fn
        self._decode = decode_fn
        self.session = None
        self.input_name = None
        self.logits_name = None
        self.emb_name = None
        # 单模型多任务（lite profile）：一次前向输出 logits_coarse / logits_fine / embedding
        self.mt = False
        self.fine_logits_name = None
        self._last_fine_logits = None
        self.load_error = None
        self._load()
        # 细类头与检测器：构造自身不抛错（内部全部 try/except），失败只降级
        self.fine = FineHead(self.cfg)
        self.detector = Detector4(self.cfg)
        # ---- 可靠性三件套（lite profile 可选）：A 新颖度门 / C TTA 一致性门 ----
        self.novelty = None
        if cfg.get("novelty_enabled"):
            try:
                from app.novelty import NoveltyGate

                self.novelty = NoveltyGate({
                    "bank_path": cfg.get("novelty_bank") or "artifacts/clf4/novelty/bank.npz",
                    "tau_cos": cfg.get("novelty_tau") or 0.0,
                    "margin": cfg.get("novelty_margin") or 0.0,
                })
            except Exception:                                   # noqa: BLE001
                self.novelty = None
        self.tta_enabled = bool(cfg.get("tta_enabled", False))
        self.tta_views = tuple(cfg.get("tta_views") or ("center", "full", "flip"))
        self.bank = None
        self.bank_error = None
        self._load_bank()
        # D-37：人工确认原型库（热加载，参与 kNN 投票）
        self._review_bank = None
        self._review_bank_mtime = None
        self.review_bank_error = None
        self._combined_bank = None
        self._combined_key = None
        # D-45: CLIP-embedding kNN bank (independent of the coarse embedding bank)
        self.clip_bank = None
        self.clip_bank_error = None
        self._clip_bank_mtime = None
        self._load_clip_bank()
        # D-49: human-confirmed CLIP prototypes merged into the CLIP kNN channel
        self._review_clip_bank = None
        self._review_clip_bank_mtime = None
        self.review_clip_bank_error = None
        self._combined_clip_bank = None
        self._combined_clip_key = None

    # ---------------- 装载 ----------------
    def _load(self) -> None:
        path = Path(self.cfg["onnx_path"])
        try:
            if not path.is_file():
                raise Classifier4NotLoaded(f"四分类 ONNX 不存在：{path}")
            import onnxruntime as ort
            # 与 bench_light 对齐：ORT 默认会按物理核开满线程，单张前向实测 40 ms；
            # 固定 4 线程后同一模型单张约 4-6 ms（阈值来自 docs/51 §14 的 CPU 基准口径）。
            _so = ort.SessionOptions()
            _so.intra_op_num_threads = int(self.cfg.get("intra_op_threads") or 4)
            _so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(path), sess_options=_so, providers=["CPUExecutionProvider"])
            inputs = self.session.get_inputs()
            outputs = {o.name: o for o in self.session.get_outputs()}
            if len(inputs) != 1 or len(inputs[0].shape) != 4:
                raise Classifier4NotLoaded(f"ONNX 输入非法：{[i.shape for i in inputs]}")
            self.input_name = inputs[0].name
            if {"logits_coarse", "logits_fine", "embedding"} <= set(outputs):
                self.mt = True
                self.logits_name = "logits_coarse"
                self.fine_logits_name = "logits_fine"
                self.emb_name = "embedding"
            elif {"logits", "embedding"} <= set(outputs):
                self.mt = False
                self.logits_name = "logits"
                self.emb_name = "embedding"
            else:
                raise Classifier4NotLoaded(
                    f"ONNX 输出非法：{list(outputs)}（需 logits+embedding 或 "
                    f"logits_coarse+logits_fine+embedding）")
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
        names = [self.logits_name, self.emb_name] + ([self.fine_logits_name] if self.mt else [])
        outs = self.session.run(names, {self.input_name: x})
        logits = np.asarray(outs[0], dtype=np.float32)
        emb = np.asarray(outs[1], dtype=np.float32)
        if self.mt:
            self._last_fine_logits = np.asarray(outs[2], dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != len(CATEGORY_KEYS):
            raise Classify4Error(f"logits shape 非法：{logits.shape}（期望 (N,4)）")
        if not np.all(np.isfinite(logits)):
            raise Classify4Error("logits 含 NaN/Inf")
        return logits, emb

    def _mt_fine_payload(self, override_code=None, override_conf=None):
        """单模型多任务：用第二个头的 logits 生成契约 v2 的 fine 字段（不加载额外模型）。"""
        lg = self._last_fine_logits
        if lg is None:
            return None
        from analysis.lib.probs import to_probs

        probs = to_probs(lg)[0]
        order = np.argsort(probs)[::-1]
        codes = taxonomy4.fine_codes()
        topk = []
        for idx in order[:3]:
            i = int(idx)
            code = codes[i] if i < len(codes) else ("class_%d" % i)
            info = taxonomy4.fine_info(code)
            topk.append({"code": info["code"], "label_zh": info["label_zh"],
                         "label_en": info["label_en"], "conf": round(float(probs[i]), 6)})
        if override_code is not None:
            info = taxonomy4.fine_info(override_code)
            return {"code": info["code"], "label_zh": info["label_zh"],
                    "label_en": info["label_en"],
                    "conf": (None if override_conf is None else round(float(override_conf), 6)),
                    "topk": topk, "source": "human_memory"}
        best = topk[0]
        return {"code": best["code"], "label_zh": best["label_zh"],
                "label_en": best["label_en"], "conf": best["conf"], "topk": topk,
                "source": "model", "backend": "multi_task"}

    # ---------------- D-21：嵌入库与多证据融合 ----------------
    def _load_bank(self) -> None:
        """装载训练池画像嵌入库；缺失/非法只降级为 None，绝不阻断主链路。"""
        if not self.cfg["evidence_fusion"] or not self.cfg["knn_enabled"]:
            return
        try:
            from clf4.knn import EmbeddingBank
            from app.fine4 import _resolve
            path = _resolve(self.cfg["knn_bank"])
            if not Path(path).is_file():
                self.bank_error = "嵌入库不存在：" + str(path)
                return
            self.bank = EmbeddingBank.load(path)
        except Exception as exc:                                    # noqa: BLE001
            self.bank = None
            self.bank_error = type(exc).__name__ + ": " + str(exc)

    # ---------------- D-37：人工确认样本并入 kNN 证据库 ----------------
    def _load_review_bank(self):
        """读取 ``<review_dir>/prototypes.npz``（人工确认画像）。

        mtime 热加载：``/review`` 重建原型库后，下一次 ``/classify`` 立即可用。
        维度不匹配 / 文件缺失 / 读取异常一律降级为 None（绝不阻断主链路）。
        """
        if not self.cfg["evidence_fusion"] or not self.cfg["knn_enabled"]:
            return None
        try:
            path = Path(self.cfg["review_dir"]) / "prototypes.npz"
            if not path.is_file():
                self._review_bank = None
                self._review_bank_mtime = None
                return None
            mtime = path.stat().st_mtime
            if self._review_bank is not None and self._review_bank_mtime == mtime:
                return self._review_bank
            with np.load(path, allow_pickle=True) as z:
                emb = np.asarray(z["emb"], dtype=np.float32)
                labels = np.asarray(z["labels"], dtype=np.int32)
            if (emb.ndim != 2 or emb.shape[0] == 0
                    or emb.shape[1] != self.cfg["embed_dim"]
                    or emb.shape[0] != labels.shape[0]):
                self._review_bank = None
                self._review_bank_mtime = mtime
                self.review_bank_error = ("原型库形状非法：emb=%s labels=%s "
                                          "embed_dim=%d" % (emb.shape, labels.shape,
                                                            self.cfg["embed_dim"]))
                return None
            from clf4.knn import EmbeddingBank
            self._review_bank = EmbeddingBank(emb, labels, None,
                                              {"source": "review_prototypes"})
            self._review_bank_mtime = mtime
            self.review_bank_error = None
            return self._review_bank
        except Exception as exc:                                    # noqa: BLE001
            self._review_bank = None
            self.review_bank_error = type(exc).__name__ + ": " + str(exc)
            return None

    # ---------------- D-45: CLIP-embedding kNN bank ----------------
    def _load_clip_bank(self):
        """Load the CLIP-embedding kNN bank (hot reload by mtime).

        Missing file / malformed npz degrade to None: the channel is additive
        and must never break ``/classify`` (same contract as ``clip``).
        """
        if not self.cfg["clip_enabled"] or not self.cfg["clip_knn_enabled"]:
            return None
        try:
            from app.fine4 import _resolve
            path = Path(_resolve(self.cfg["clip_knn_bank"]))
            if not path.is_file():
                self.clip_bank = None
                self._clip_bank_mtime = None
                self.clip_bank_error = "CLIP bank missing: " + str(path)
                return None
            mtime = path.stat().st_mtime
            if self.clip_bank is not None and self._clip_bank_mtime == mtime:
                return self.clip_bank
            from clf4.clip_bank import ClipBank
            self.clip_bank = ClipBank.load(path)
            self._clip_bank_mtime = mtime
            self.clip_bank_error = None
            return self.clip_bank
        except Exception as exc:                                    # noqa: BLE001
            self.clip_bank = None
            self.clip_bank_error = type(exc).__name__ + ": " + str(exc)
            return None

    def _bank_for_query(self):
        """合并 kNN 库：训练池库 + 人工确认原型（后者优先参与投票）。

        合并结果按 (原型库 mtime, 两边行数) 缓存，避免每次请求重复 vstack。
        """
        rb = self._load_review_bank()
        if rb is None or len(rb) == 0:
            return self.bank
        if self.bank is None:
            return rb
        key = (self._review_bank_mtime, len(rb), len(self.bank))
        if self._combined_bank is not None and self._combined_key == key:
            return self._combined_bank
        from clf4.knn import EmbeddingBank
        emb = np.concatenate([self.bank.emb, rb.emb], axis=0)
        label = np.concatenate([self.bank.label, rb.label], axis=0)
        self._combined_bank = EmbeddingBank(emb, label, None,
                                            {"merged": "train_bank+review_prototypes"})
        self._combined_key = key
        return self._combined_bank

    # ---------------- D-49 人工确认样本并入 CLIP kNN 证据库 ----------------
    def _load_review_clip_bank(self):
        """读取 ``<review_dir>/prototypes_clip.npz``（人工确认样本的 CLIP 画像）。

        与 D-37 的 CNN 原型库**并列且独立**：宽度与训练 CLIP 库不一致的文件一律忽略
        并记录原因，绝不阻断 ``/classify``。mtime 热加载：``/review`` 重建后下一
        次 ``/classify`` 立即生效。
        """
        if not self.cfg["clip_enabled"] or not self.cfg["clip_knn_enabled"]:
            return None
        try:
            from app.fine4 import _resolve
            path = Path(_resolve(self.cfg["review_dir"])) / "prototypes_clip.npz"
            if not path.is_file():
                self._review_clip_bank = None
                self._review_clip_bank_mtime = None
                return None
            mtime = path.stat().st_mtime
            if (self._review_clip_bank is not None
                    and self._review_clip_bank_mtime == mtime):
                return self._review_clip_bank
            bank_dim = None
            if self.clip_bank is not None:
                try:
                    bank_dim = int(self.clip_bank.dim)
                except Exception:                                   # noqa: BLE001
                    bank_dim = None
            with np.load(path, allow_pickle=True) as z:
                emb = np.asarray(z["emb"], dtype=np.float32)
                labels = np.asarray(z["labels"], dtype=np.int64)
                declared = (int(np.asarray(z["dim"]).reshape(-1)[0])
                            if "dim" in z.files else None)
            bad = (emb.ndim != 2 or emb.shape[0] == 0
                   or emb.shape[0] != labels.shape[0]
                   or (bank_dim is not None and emb.shape[1] != bank_dim)
                   or (declared is not None and declared != emb.shape[1]))
            if bad:
                self._review_clip_bank = None
                self._review_clip_bank_mtime = mtime
                self.review_clip_bank_error = (
                    "CLIP 原型库形状不合法：emb=%s labels=%s bank_dim=%s"
                    % (emb.shape, labels.shape, bank_dim))
                return None
            from clf4.clip_bank import ClipBank
            self._review_clip_bank = ClipBank(emb, labels)
            self._review_clip_bank_mtime = mtime
            self.review_clip_bank_error = None
            return self._review_clip_bank
        except Exception as exc:                                    # noqa: BLE001
            self._review_clip_bank = None
            self.review_clip_bank_error = type(exc).__name__ + ": " + str(exc)
            return None

    def _clip_bank_for_query(self):
        """合并 CLIP kNN 库：训练库 + 人工确认 CLIP 原型（人工修正与训练票同权）。"""
        rb = self._load_review_clip_bank()
        if rb is None or len(rb) == 0:
            return self.clip_bank
        if self.clip_bank is None:
            return rb
        key = (self._review_clip_bank_mtime, len(rb), len(self.clip_bank))
        if self._combined_clip_bank is not None and self._combined_clip_key == key:
            return self._combined_clip_bank
        from clf4.clip_bank import ClipBank
        emb = np.concatenate([self.clip_bank.emb, rb.emb], axis=0)
        label = np.concatenate([self.clip_bank.label, rb.label], axis=0)
        self._combined_clip_bank = ClipBank(emb, label)
        self._combined_clip_key = key
        return self._combined_clip_bank

    @staticmethod
    def _fine_to_coarse(p12) -> np.ndarray:
        """12 细类概率按 GB/T 映射求和到四大类（与 tools/eval_open_set 同口径）。"""
        from app import taxonomy4
        from gbt import taxonomy as T
        out = np.zeros(4, dtype=np.float64)
        codes = taxonomy4.fine_codes()
        for i, v in enumerate(np.asarray(p12, dtype=np.float64)):
            if i >= len(codes):
                break
            out[CATEGORY_KEYS.index(T.coarse4_of_fine12(codes[i]))] += float(v)
        tot = out.sum()
        return out / tot if tot > 0 else np.full(4, 0.25)

    def _evidence(self, x, img, emb, coarse_probs):
        """加权几何平均融合三通道；可用通道 < 2 时不做融合。

        返回三元组 ``(payload, probs, clip)``：``clip`` 是 CLIP 的原始结果（可能为 None），
        与 ``payload`` 是否成立**无关**——物体名（"这是什么"）与词表贴近度门在未融合时
        也必须可用，否则配置里把 fuse_w_clip 设成 0 会连带丢掉整个开放词表能力。
        """
        w = {"coarse": self.cfg["fuse_w_coarse"], "fine": self.cfg["fuse_w_fine"],
             "knn": self.cfg["fuse_w_knn"], "clip": self.cfg["fuse_w_clip"],
             "clipknn": self.cfg["fuse_w_clipknn"]}
        parts = [(np.asarray(coarse_probs, dtype=np.float64), w["coarse"])]
        fine_probs = None
        if self.fine.loaded:
            fx = x
            if self.fine.image_size != self.cfg["image_size"]:
                fx = self._preprocess(img, self.fine.image_size)
            fp = self.fine.predict(fx, self.fine.image_size)
            if fp and fp.get("probs"):
                fine_probs = self._fine_to_coarse(fp["probs"])
                parts.append((fine_probs, w["fine"]))
        knn = None
        bank = self._bank_for_query()          # D-37：训练库 + 人工确认原型
        if bank is not None:
            knn = bank.query(np.asarray(emb, dtype=np.float32), k=self.cfg["knn_k"],
                             mode=self.cfg["knn_mode"],
                             per_class=self.cfg["knn_per_class"],
                             pool_k=self.cfg["knn_pool"])[0]
            parts.append((np.asarray(knn["probs"], dtype=np.float64), w["knn"]))
        # D-39：CLIP 零样本（开放词表）。**无论权重是否为 0 都算一次**——它的物体名与
        # 词表贴近度是界面与新颖度门要用的独立信息，不只是打分通道。
        clip = clip_predict(self.cfg, img)
        if clip is not None and w["clip"] > 0.0:
            parts.append((np.asarray(clip["probs"], dtype=np.float64), w["clip"]))
        # D-45: CLIP-embedding kNN channel. Computed whenever the CLIP encode
        # succeeded, regardless of the zero-shot fusion weight, so the payload
        # can still report it (same invariant as `clip` above).
        clipknn = None
        self._load_clip_bank()
        clip_bank = self._clip_bank_for_query()
        if (clip is not None and clip_bank is not None
                and clip.get("knn_emb") is not None):
            try:
                from app.clip4 import load_bias as _load_clip_bias
                kb = (_load_clip_bias(self.cfg["clip_knn_bias"])
                      if self.cfg["clip_knn_bias"] else None)
                kp = np.asarray(
                    clip_bank.probs(clip["knn_emb"], k=self.cfg["clip_knn_k"],
                                    beta=self.cfg["clip_knn_beta"], bias=kb),
                    dtype=np.float64)[0]
                clipknn = {"probs": [round(float(v), 6) for v in kp],
                           "label": int(np.argmax(kp)),
                           "conf": round(float(np.max(kp)), 6),
                           "bank_size": len(clip_bank),
                           "dim": int(clip_bank.dim),
                           "k": int(self.cfg["clip_knn_k"]),
                           "beta": float(self.cfg["clip_knn_beta"]),
                           "bias_applied": kb is not None,
                           "views": clip.get("knn_views"),
                           "review_bank_size": (len(self._review_clip_bank)
                                                if self._review_clip_bank is not None else 0)}
                if w["clipknn"] > 0.0:
                    parts.append((kp, w["clipknn"]))
            except Exception as exc:                            # noqa: BLE001
                clipknn = {"error": type(exc).__name__ + ": " + str(exc)}
        if len(parts) < 2:
            return None, np.asarray(coarse_probs, dtype=np.float64), clip
        from clf4.fuse import fuse_weighted
        fused = fuse_weighted(parts)      # 与评测/自检工具**同一实现**
        payload = {
            "channels": [c for c in ("coarse", "fine", "knn", "clip", "clipknn")
                         if (c == "coarse") or (c == "fine" and fine_probs is not None)
                         or (c == "knn" and knn is not None)
                         or (c == "clip" and clip is not None and w["clip"] > 0.0)
                         or (c == "clipknn" and clipknn is not None
                             and w["clipknn"] > 0.0 and "error" not in clipknn)],
            "weights": w, "fused_probs": [round(float(v), 6) for v in fused],
            "clip": (None if clip is None else {
                "probs": [round(float(v), 6) for v in clip["probs"]],
                "label": int(clip["label"]), "conf": round(float(clip["conf"]), 6),
                "obj_best_zh": clip["obj_best_zh"], "obj_best_key": clip["obj_best_key"],
                "obj_cos": clip["obj_cos"], "obj_top": clip["obj_top"],
                "views": clip.get("views"),
                "bias_applied": bool(clip["bias_applied"]),
                "model": clip["clip_model"], "weight": w["clip"]}),
            "knn": (None if knn is None else {
                "label": int(knn["label"]), "cos1": round(float(knn["cos1"]), 6),
                "cos2": (None if knn["cos2"] is None else round(float(knn["cos2"]), 6)),
                "margin": (None if knn["margin"] is None else round(float(knn["margin"]), 6)),
                "mode": knn["mode"],
                "bank_size": (len(bank) if bank is not None else 0),
                "base_bank_size": (len(self.bank) if self.bank else 0),
                "review_bank_size": (len(self._review_bank)
                                     if self._review_bank is not None else 0)}),
            "clipknn": (None if clipknn is None
                        else dict(clipknn, weight=w["clipknn"])),
            "agreement": (knn is not None
                          and int(knn["label"]) == int(np.argmax(np.asarray(coarse_probs)))),
        }
        return payload, fused, clip

    def classify(self, image_bytes: bytes) -> dict:
        if not self.loaded:
            raise Classifier4NotLoaded(self.load_error or "四分类模型未装载")
        t0 = time.perf_counter()
        img = self._decode(image_bytes)
        t1 = time.perf_counter()
        x = self._preprocess(img, self.cfg["image_size"])
        logits, emb = self._run(x)
        # B：温度标定（ECE 最优 T，只压置信度不改 argmax；tau 已按同一 T 重新标定）
        _temp = float(self.cfg.get("temperature") or 1.0)
        if _temp > 0.0 and abs(_temp - 1.0) > 1e-6:
            logits = logits / _temp
        t2 = time.perf_counter()
        probs = to_probs(logits)[0]
        entropy = float(predictive_entropy(to_probs(logits))[0])
        order = np.argsort(probs)[::-1]
        pred = int(order[0])
        conf = float(probs[pred])
        topk = [{"category_id": int(c), "category": CATEGORY_KEYS[int(c)],
                 "category_zh": CATEGORY_ZH[CATEGORY_KEYS[int(c)]], "prob": round(float(probs[c]), 6)}
                for c in order]

        # ---- D-21：多证据融合（默认关闭）；关闭时 dec_* 与 coarse 完全相同 ----
        evidence, dec_probs, clip_meta = None, np.asarray(probs, dtype=np.float64), None
        if self.cfg["evidence_fusion"]:
            try:
                evidence, dec_probs, clip_meta = self._evidence(x, img, emb, probs)
            except Exception as exc:                                # noqa: BLE001
                evidence = {"error": type(exc).__name__ + ": " + str(exc)}
                dec_probs = np.asarray(probs, dtype=np.float64)
        dec_pred = int(np.argmax(dec_probs))
        dec_conf = float(dec_probs[dec_pred])
        dec_entropy = float(predictive_entropy(np.asarray([dec_probs]))[0])

        # ---- D-28 新颖度门 ----------------------------------------------------
        # 为什么需要它：acc-floor 目标会把 tau_conf 压到网格下界（~0.30），实测弃权率降到
        # 0.3%，于是「库里没有的物体」也会被自信地答成某个已知类（用户实拍反馈的根因）。
        # kNN 库 top-1 余弦衡量「这张图在训练池里有没有近亲」，与置信度是**两个独立信号**：
        # 即使融合权重把它设为 0（不参与打分），它作为**拒识证据**依然有效。
        nov_cos1, novelty_fail = None, False
        if isinstance(evidence, dict) and isinstance(evidence.get("knn"), dict):
            nov_cos1 = evidence["knn"].get("cos1")
        novelty_tau = float(self.cfg["memory_novelty_cos"] or 0.0)
        if nov_cos1 is not None and novelty_tau > 0.0:
            novelty_fail = bool(float(nov_cos1) < novelty_tau)
        # D-39 词表贴近度门：kNN 只能回答「训练池里有没有近亲」，对训练池外的全新物体
        # 一律偏低；CLIP 词表能回答「这像不像我认识的某个东西」。二者互补：前者判"熟悉"，
        # 后者判"可命名"。低于阈值 = 词表里也对不上 -> 明确转人工，不猜。
        clip_obj_cos = None
        _clip_for_gate = None
        if isinstance(evidence, dict) and isinstance(evidence.get("clip"), dict):
            _clip_for_gate = evidence["clip"]
        elif isinstance(clip_meta, dict):
            _clip_for_gate = clip_meta
        if isinstance(_clip_for_gate, dict):
            clip_obj_cos = _clip_for_gate.get("obj_cos")
        clip_novelty_tau = float(self.cfg["clip_novelty_cos"] or 0.0)
        clip_novelty_fail = bool(clip_obj_cos is not None and clip_novelty_tau > 0.0
                                 and float(clip_obj_cos) < clip_novelty_tau)
        if clip_novelty_fail:
            novelty_fail = True

        # ---- A：嵌入 kNN 新颖度门（lite profile；与 evidence 的 kNN 通道独立）----
        novelty_payload = None
        if self.novelty is not None and self.novelty.available:
            try:
                novelty_payload = self.novelty.score(emb[0])
                if novelty_payload.get("novel"):
                    novelty_fail = True
                    if nov_cos1 is None:
                        nov_cos1 = novelty_payload.get("cos1")
            except Exception as exc:                                # noqa: BLE001
                novelty_payload = {"error": type(exc).__name__ + ": " + str(exc)}

        # ---- C：TTA 三视图一致性门（lite profile；默认关闭，开启后 +8~12 ms）----
        # 按需 TTA：只在基础判定已不确定（低置信/高熵）时多跑三视图，避免每张 +85 ms
        tta_payload = None
        if self.tta_enabled and (dec_conf < float(self.cfg["tau_conf"])
                                 or dec_entropy > float(self.cfg["tau_entropy"])):
            try:
                from app.tta import tta_probs

                tta_payload = tta_probs(
                    self.session,
                    lambda im, s=None: self._preprocess(im, s or self.cfg["image_size"]),
                    img, views=self.tta_views, image_size=self.cfg["image_size"])
                # tta_probs 的内部契约保留 ndarray 便于计算；进入响应体前必须转成
                # JSON 原生类型，否则 Flask 在低置信样本触发 TTA 时会 500。
                tta_payload = dict(tta_payload)
                tta_payload["probs"] = [
                    round(float(v), 6)
                    for v in np.asarray(tta_payload.get("probs"), dtype=np.float64).reshape(-1)
                ]
                if not tta_payload.get("agreement"):
                    novelty_fail = True
            except Exception as exc:                                # noqa: BLE001
                tta_payload = {"error": type(exc).__name__ + ": " + str(exc)}

        needs_review = bool(dec_conf < self.cfg["tau_conf"]
                            or dec_entropy > self.cfg["tau_entropy"]
                            or novelty_fail)
        reason = None
        if needs_review:
            if dec_conf < self.cfg["tau_conf"]:
                reason = "calibrated_confidence_below_threshold"
            elif dec_entropy > self.cfg["tau_entropy"]:
                reason = "predictive_entropy_above_threshold"
            elif tta_payload is not None and not tta_payload.get("agreement") \
                    and isinstance(tta_payload, dict) and "error" not in tta_payload:
                reason = "tta_inconsistent"
            else:
                reason = ("clip_novelty_below_threshold" if clip_novelty_fail
                          else "novelty_below_threshold")

        # ---- D-36：原型记忆（人工确认过的图）作为「过度自信」的独立证据 --------------
        # 原实现只在 needs_review 时查询记忆，于是模型**自信答错**时，人工已确认的正确
        # 结论永远无法生效（用户实拍：不锈钢盆被自信判成有害垃圾，而记忆里已有 cos=1.0
        # 的正确结论，却只显示一个提示 chip）。现改为：原型库非空就查询一次；若模型未
        # 弃权（accept）而记忆强冲突（cos >= memory_override_cos 且 margin 达标），则由
        # 人工确认的结论**覆盖**模型结论，并把理由写进响应（可审计）。
        memory = self.store.memory_query(emb[0]) if self.store is not None else None
        state, category_id, assert_note = "accept", dec_pred, None
        memory_hit = False
        memory_override = False
        margin_value = None
        margin_ok = None
        if memory is not None:
            cos1 = float(memory["cos"])
            cos2 = memory.get("cos2")
            margin_value = None if cos2 is None else cos1 - float(cos2)
            # D-17 二级守卫：只有 1 条原型时无法算 margin -> 维持旧口径（margin=null）
            margin_ok = (None if margin_value is None
                         else bool(margin_value >= self.cfg["memory_margin"]))
        if needs_review:
            cos_ok = bool(memory is not None and margin_ok is not False
                          and float(memory["cos"]) >= self.cfg["memory_accept_cos"])
            if cos_ok:
                state, category_id, memory_hit = "accept_memory", int(memory["category"]), True
                assert_note = "memory_prototype_match"
            else:
                state, category_id = "unknown", None
                assert_note = ("memory_margin_too_small"
                               if (memory is not None and margin_ok is False
                                   and float(memory["cos"]) >= self.cfg["memory_accept_cos"])
                               else ("clip_novelty_below_threshold" if clip_novelty_fail
                                     else ("novelty_below_threshold" if novelty_fail
                                           else "deferred_to_human")))
        elif (memory is not None and margin_ok is not False
              and float(self.cfg["memory_override_cos"]) > 0.0      # <=0 表示关闭覆盖
              and float(memory["cos"]) >= self.cfg["memory_override_cos"]
              and int(memory["category"]) != dec_pred):
            # D-36：模型自信但人工确认的记忆强烈冲突 -> 采用人工结论
            state, category_id, memory_hit = "accept_memory", int(memory["category"]), True
            memory_override = True
            assert_note = "memory_override_overconfident"
        hint = None
        if state == "accept":
            m = memory
            if m is not None and m["cos"] >= self.cfg["memory_hint_cos"] and \
                    int(m["category"]) != dec_pred:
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

        # ---- 契约 v2：细类头（缺失 -> fine=None，不报错） ----
        fine_payload = None
        try:
            if self.mt:
                mem_fine = (memory or {}).get("fine")
                if state == "accept_memory" and mem_fine:
                    fine_payload = self._mt_fine_payload(
                        override_code=mem_fine,
                        override_conf=float((memory or {}).get("cos") or 0.0))
                else:
                    fine_payload = self._mt_fine_payload()
            elif self.fine.loaded:
                fx = x
                if self.fine.image_size != self.cfg["image_size"]:
                    fx = self._preprocess(img, self.fine.image_size)
                mem_fine = (memory or {}).get("fine")
                if state == "accept_memory" and mem_fine:
                    fine_payload = self.fine.payload(
                        fx, self.fine.image_size, override_code=mem_fine,
                        override_conf=float((memory or {}).get("cos") or 0.0))
                else:
                    fine_payload = self.fine.payload(fx, self.fine.image_size)
        except Exception:                                          # noqa: BLE001
            fine_payload = None
        t3 = time.perf_counter()

        # ---- 契约 v2：多目标检测（无权重 -> 全图单框回退，n_items=1） ----
        sel_code = taxonomy4.coarse4_code(category_id)
        sel_info = (taxonomy4.coarse4_info(sel_code) if sel_code
                    else {"code": "unknown", "label_zh": UNKNOWN_LABEL_ZH, "label_en": "Unknown"})
        try:
            detect_payload = self.detector.detect(
                img, coarse_code=sel_info["code"], label_zh=sel_info["label_zh"],
                label_en=sel_info["label_en"], score=conf)
        except Exception as exc:                                    # noqa: BLE001
            detect_payload = {"detections": [], "n_items": 0, "backend": "error",
                              "note": type(exc).__name__ + ": " + str(exc)}
        t4 = time.perf_counter()

        # D-49：把 CLIP 图像向量一并落库，人工确认后立即并入 CLIP kNN 证据库。
        # 取不到（CLIP 不可用、视图集为空）时静默跳过：该通道本来就是附加项。
        _clip_emb = None
        _clip_views = None
        if isinstance(clip_meta, dict) and clip_meta.get("knn_emb") is not None:
            _clip_emb = clip_meta.get("knn_emb")
            _cv = clip_meta.get("knn_views")
            _clip_views = ",".join(_cv) if isinstance(_cv, (list, tuple)) else None
        action = self.store.record_classification(
            sha1, decision=state, embedding=emb[0], predicted_category=pred,
            conf4=round(conf, 6), entropy4=round(entropy, 6), topk=topk,
            memory_category=(int(memory["category"]) if memory_hit else None),
            memory_cos=(round(float(memory["cos"]), 6) if memory_hit else None),
            model_run_id=self.cfg["run_id"] or None,
            clip_embedding=_clip_emb, clip_views=_clip_views)

        total_ms = (time.perf_counter() - t0) * 1000.0
        coarse4 = {
            "code": sel_info["code"],
            "label_zh": sel_info["label_zh"],
            "label_en": sel_info["label_en"],
            "conf": (round(float(memory["cos"]), 6)
                     if (state == "accept_memory" and memory is not None) else round(conf, 6)),
            "probs": taxonomy4.coarse4_probs(probs),
        }
        mem_label = None
        if memory is not None:
            mem_label = taxonomy4.coarse4_info(
                taxonomy4.coarse4_code(int(memory["category"])))["label_zh"]
        fallback_reasons = []
        if not self.detector.loaded:
            fallback_reasons.append("detector_unavailable:full_image_fallback")
        if not self.fine.loaded:
            fallback_reasons.append("fine_head_unavailable")
        if not self.cfg["calibrated"]:
            fallback_reasons.append("classifier_not_calibrated")
        if self.cfg["evidence_fusion"] and self._bank_for_query() is None:
            fallback_reasons.append("knn_bank_unavailable")
        fallback_detail = {
            "detector": detect_payload.get("backend"),
            "detector_loaded": bool(self.detector.loaded),
            "detector_error": self.detector.load_error,
            "fine_head_loaded": bool(self.fine.loaded),
            "fine_head_backend": self.fine.backend,
            "fine_head_error": self.fine.load_error,
            "calibrated": self.cfg["calibrated"],
            "knn_bank_loaded": bool(self.bank is not None),
            "knn_bank_error": self.bank_error,
            "knn_bank_path": self.cfg["knn_bank"],
            "evidence_fusion": self.cfg["evidence_fusion"],
            "reasons": fallback_reasons,
            "note": "fallback=True 表示未走完整 v2 链路（检测/细类权重缺失）；"
                    "检测回退为覆盖全图的单框并直接采用四分类结论。",
        }
        # D-39：具体物体名——回答「不要只说纸张，要说这是什么」。CLIP 开放词表给出
        # 最像的物体候选，即使四分类头不确定，界面也能显示「疑似：不锈钢盆」。
        object_hint = None
        clip_blk = None
        if isinstance(evidence, dict) and isinstance(evidence.get("clip"), dict):
            clip_blk = evidence["clip"]
        elif isinstance(clip_meta, dict):
            clip_blk = clip_meta
        if isinstance(clip_blk, dict) and clip_blk.get("obj_best_zh"):
            object_hint = {
                "zh": clip_blk["obj_best_zh"], "cos": clip_blk.get("obj_cos"),
                "source": "clip_zero_shot", "model": clip_blk.get("model"),
                "alternatives": [o.get("zh") for o in (clip_blk.get("obj_top") or [])[1:3]],
                "note": "CLIP 开放词表给出的具体物体候选（含训练池外的物体），供界面提示",
            }
        return {
            # ---- 契约 v2 ----
            "schema_version": SCHEMA4_CONTRACT_VERSION,
            "image_sha1": sha1,
            "object_hint": object_hint,
            # fallback 只表示「细类能力缺失」；检测器在 lite profile 是**主动关闭**，不算降级
            "fallback": bool(not (self.fine.loaded or self.mt)),
            # 可靠性三件套的可观测输出（未启用 -> null）
            "novelty": novelty_payload,
            "tta": tta_payload,
            "fallback_detail": fallback_detail,
            "coarse4": coarse4,
            # ---- D-21：多证据通道（关闭时 evidence=None，字段保留以便前端统一处理） ----
            "evidence": evidence,
            "decision_basis": {
                "pred": dec_pred,
                "conf": round(dec_conf, 6),
                "entropy": round(dec_entropy, 6),
                "source": ("fused" if (evidence and evidence.get("channels")
                                       and len(evidence["channels"]) >= 2) else "coarse"),
            },
            "fine": fine_payload,
            "detections": detect_payload.get("detections") or [],
            "n_items": int(detect_payload.get("n_items") or 0),
            "detection_backend": detect_payload.get("backend"),
            "detection_note": detect_payload.get("note"),
            "decision": {"state": state, "reason": reason, "needs_review": state == "unknown",
                         "assert_note": assert_note, "code": state,
                         "label": (CATEGORY_ZH[CATEGORY_KEYS[category_id]]
                                   if category_id is not None else UNKNOWN_LABEL)},
            "decision_reason_zh": decision_reason_zh(state, conf, memory,
                                                     self.cfg["tau_conf"], assert_note,
                                                     self.cfg["memory_margin"]),
            "memory": {"hit": memory_hit,
                       "override": memory_override,
                       "override_cos": self.cfg["memory_override_cos"],
                       "cos": (round(float(memory["cos"]), 6) if memory is not None else None),
                       "cos1": (round(float(memory["cos"]), 6) if memory is not None else None),
                       "cos2": (None if (memory or {}).get("cos2") is None
                                else round(float(memory["cos2"]), 6)),
                       # D-17：margin=null 表示原型库只有 1 条（无法守卫，沿用旧口径）
                       "margin": (None if margin_value is None else round(margin_value, 6)),
                       "margin_ok": margin_ok,
                       "margin_threshold": self.cfg["memory_margin"],
                       "accept_cos": self.cfg["memory_accept_cos"],
                       "label_zh": mem_label,
                       "source": (memory or {}).get("sha1"),
                       "fine": (memory or {}).get("fine"),
                       "second_label_zh": (
                           taxonomy4.coarse4_info(taxonomy4.coarse4_code(
                               int((memory or {})["second_category"])))["label_zh"]
                           if (memory or {}).get("second_category") is not None else None),
                       "n_prototypes": int((memory or {}).get("n_prototypes", 0)),
                       "source_sha1": (memory or {}).get("sha1")},
            "guidance": guidance_for(category_id),
            "research6": None,          # 由 app.serve 注入六类研究线结果（本模块不依赖 M10）
            "timing_ms": {"preprocess": round((t1 - t0) * 1000.0, 3),
                          "forward": round((t4 - t1) * 1000.0, 3),
                          "fine": round((t3 - t2) * 1000.0, 3),
                          "detect": round((t4 - t3) * 1000.0, 3),
                          "total": round((time.perf_counter() - t0) * 1000.0, 3)},
            # ---- 历史字段（冻结，向后兼容） ----
            "sha1": sha1,
            "model": {"backbone": self.cfg["backbone"], "run_id": self.cfg["run_id"],
                      "image_size": self.cfg["image_size"], "n_classes": 4,
                      "calibrated": self.cfg["calibrated"],
                      "tau_conf": self.cfg["tau_conf"], "tau_ent": self.cfg["tau_entropy"],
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
            "hint": hint,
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
        # ---- 轻量化指标（面板③ 直接展示）：体积取自 ONNX 文件，延迟取自同名 bench 报告 ----
        try:
            import json as _json
            from pathlib import Path as _Path

            _p = _Path(self.cfg["onnx_path"])
            _perf = {
                "model_size_mb": round(_p.stat().st_size / 1048576, 3) if _p.is_file() else None,
                "precision": ("fp16" if "-fp16" in _p.name else
                              ("int8" if "-int8" in _p.name else "fp32")),
                "p50_ms": None, "p95_ms": None, "bench_source": None,
            }
            for _jf in sorted(_Path("artifacts/clf4/tables").glob("*bench*.json")):
                try:
                    _j = _json.loads(_jf.read_text(encoding="utf-8"))
                except Exception:                                   # noqa: BLE001
                    continue
                if _Path(str(_j.get("onnx") or "")).name == _p.name:
                    _lat = _j.get("latency_ms") or {}
                    _perf.update({"p50_ms": _lat.get("p50"), "p95_ms": _lat.get("p95"),
                                  "throughput_img_s": _j.get("throughput_qps"),
                                  "bench_source": _jf.name})
                    break
            card["performance"] = _perf
        except Exception as exc:                                    # noqa: BLE001
            card["performance"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            card["review_stats"] = self.store.stats()
        except Exception as exc:                                    # noqa: BLE001
            card["review_stats"] = {"error": f"{type(exc).__name__}: {exc}"}

        # ---- D-17 二级守卫：阈值必须在模型卡中可见（不静默） ----
        card.setdefault("decision_policy", {})["memory_margin"] = self.cfg["memory_margin"]
        card["decision_policy"]["memory_novelty_cos"] = self.cfg["memory_novelty_cos"]
        card["memory_guard"] = {
            "enabled": True,
            "memory_accept_cos": self.cfg["memory_accept_cos"],
            "memory_margin": self.cfg["memory_margin"],
            "memory_hint_cos": self.cfg["memory_hint_cos"],
            "rule": "accept_memory 需 cos1 >= memory_accept_cos 且 (cos1 - cos2) >= memory_margin",
        "memory_override_cos": self.cfg["memory_override_cos"],
            "cos2": "全部原型中的次近邻余弦（不区分是否同类别）",
            "single_prototype": "原型库只有 1 条时无法计算 margin，沿用旧口径并在响应中回显 margin=null",
            "fallback_reason": "memory_margin_too_small -> decision=unknown（与次近邻过近，转人工）",
        }
        card["novelty_gate"] = {
            "enabled": bool(float(self.cfg["memory_novelty_cos"] or 0.0) > 0.0),
            "memory_novelty_cos": self.cfg["memory_novelty_cos"],
            "signal": "kNN 库 top-1 余弦（库内最近训练图与上传图的相似度）",
            "rule": "cos1 < memory_novelty_cos -> decision=unknown（不入库外物体的猜测）",
            "calibration": "阈值由 tools/calibrate_evidence --novelty-quantile 在标定域上"
                           "按分位点拟合，随 --write-config 一并回填；禁止手工拍。",
            "why": "acc-floor 标定会把 tau_conf 压低到几乎不弃权，单靠置信度无法发现库外物体。",
        }

        # ---- 契约 v2 顶层字段（additive；历史字段全部保留） ----
        card["contract_schema_version"] = SCHEMA4_CONTRACT_VERSION
        card["calibrated"] = bool(self.cfg["calibrated"])
        card["gbt_standard"] = taxonomy4.GB_T_STANDARD
        card["gbt_standard_detail"] = {
            "code": taxonomy4.GB_T_STANDARD, "name": "生活垃圾分类标志",
            "categories": [{"key": c, "label_zh": taxonomy4.COARSE4_ZH[c],
                            "label_en": taxonomy4.COARSE4_EN[c],
                            "color": taxonomy4.COARSE4_COLORS[c]}
                           for c in taxonomy4.COARSE4_CODES],
            "note": "第 4 类 canonical key = residual（Lead 裁决，与 clf4.mapping 一致）；"
                    "other 仅作为输入别名。",
        }
        card["fine_space"] = taxonomy4.fine_space()
        card["coarse4_map"] = {row["code"]: row["coarse4"] for row in card["fine_space"]}
        card["coverage_gaps"] = taxonomy4.coverage_gaps()
        card["fine_head"] = self.fine.status()
        card["detector"] = {"loaded": bool(self.detector.loaded),
                            "backend": self.detector.backend,
                            "checkpoint": self.detector.checkpoint,
                            "load_error": self.detector.load_error,
                            "classes": list(self.detector.classes),
                            "image_size": self.detector.image_size,
                            "config_image_size": self.detector.config_image_size,
                            "score_threshold": self.detector.conf_thr,
                            "max_items": self.detector.max_items,
                            "note": "D-13 方案 1：torchvision FasterRCNN-TACO checkpoint；"
                                    "权重缺失（含只有 _smoke）时 backend=full_image_fallback。"}
        card["taxonomy_source"] = taxonomy4.source()
        if self.fine.loaded:
            card["fine_head_meta"] = self.fine.load_meta()
        card["known_limitations"] = list(card.get("known_limitations") or []) + [
            "多目标检测权重缺失时，detections 退化为覆盖全图的单框（n_items=1），"
            "不构成真实的多目标检测能力（见 detector 字段与 fallback_detail）。",
            "细类（12 类）为附录实验；权重缺失时 fine=null，接口不报错、页面自动隐藏细类。",
            "第 4 类 canonical key 为 residual（其他垃圾）；other 仅为输入别名。",
            "原型记忆为近邻检索 + 二级 margin 守卫（D-17）；退化画像下 cos1≈cos2 会转人工，"
            "不再给出『错误且自信』的 accept_memory。",
            "recovered_accuracy 口径见 /review/stats 的 definitions（记忆自动恢复准确率）。",
        ]
        return card
