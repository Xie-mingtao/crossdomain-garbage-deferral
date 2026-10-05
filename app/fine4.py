"""app.fine4 - 12 细类附录头（可选；缺失时 fine=null 且绝不报错）。

契约 v2
-------
- 细类头来自 clf4 的附录实验：run_id 形如 gcnet_eb3-s0-fine，产物
  artifacts/clf4/runs/<run_id>/best.pt 与 test_logits_fine.npz。
- 部署端优先加载导出的 ONNX（clf4.export_onnx --n-classes 12 --out .../<model>-fine.onnx）；
  没有 ONNX 时才尝试 torch 权重（best.pt），两条路都失败则 loaded=False、fine=null。
- 细类中文/英文名统一来自 app.taxonomy4（其上游为 gbt.taxonomy）。

设计约束
--------
- 任何异常都不向上抛：/classify 的主链路（四分类）不因细类缺失而失败。
- 概率唯一出口 analysis.lib.probs.to_probs（契约 P5）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.lib.probs import to_probs
from app import taxonomy4

N_FINE = 12
DEFAULT_TOPK = 3


def _resolve(raw) -> Path:
    """相对路径先按 CWD，再按项目根解析（serve 可能在别处启动）。"""
    p = Path(str(raw))
    if p.is_file():
        return p
    try:
        from analysis.lib.config import project_path
        q = Path(project_path(str(raw)))
        if q.is_file():
            return q
    except Exception:                                               # noqa: BLE001
        pass
    return p


def _first_existing(candidates) -> Path | None:
    for cand in candidates:
        if not cand:
            continue
        p = _resolve(cand)
        if p.is_file():
            return p
    return None


class FineHead:
    """12 细类推理头；loaded=False 时 payload() 返回 None。"""

    def __init__(self, cfg, runs_dir: str = "artifacts/clf4/runs",
                 models_dir: str = "artifacts/clf4/models") -> None:
        cfg = cfg or {}
        self.backbone = str(cfg.get("backbone") or "gcnet_eb3")
        self.run_id = str(cfg.get("fine_run_id") or cfg.get("run_id") or "")
        # configs/app.yaml 的 fine_fallback_run：无 ONNX 时直接 torch 加载该 run 的 best.pt
        self.fallback_run = str(cfg.get("fine_fallback_run") or "")
        self.image_size = int(cfg.get("image_size") or 224)
        self.topk = int(cfg.get("fine_topk") or DEFAULT_TOPK)
        self.enabled = bool(cfg.get("fine_enabled", True))
        self._explicit = str(cfg.get("fine_onnx_path") or "")
        self.runs_dir = Path(str(cfg.get("fine_runs_dir") or runs_dir))
        self.models_dir = Path(str(cfg.get("fine_models_dir") or models_dir))
        self.load_error: str | None = None
        self.backend: str | None = None
        self.source_path: str | None = None
        self.n_classes = N_FINE
        self.session = None
        self.input_name = None
        self.output_name = None
        self.model = None
        self.torch = None
        self._load()

    # ---------------- 装载 ----------------
    def _onnx_candidates(self) -> list:
        explicit = self.cfg_path
        if explicit:
            return [explicit]
        run_name = self.run_id or self.fallback_run or (self.backbone + "-s0-fine")
        return [
            self.models_dir / (self.backbone + "-fine.onnx"),
            self.models_dir / (run_name + ".onnx"),
            self.models_dir / "fine.onnx",
        ] + sorted(self.models_dir.glob("*-fine.onnx"))

    @property
    def cfg_path(self) -> str:
        return self._explicit

    def _torch_candidates(self) -> list:
        """torch 兜底候选（按 `*-fine` 命名约定过滤）。

        为什么必须过滤（2026-10-05 实测踩到）：`fine_run_id` 为空时
        `self.run_id` 会退回配置里的 `run_id`，而那是**四类粗模型**的 run。
        于是兜底会拿 4 类 head 去 load 12 类模型，报出难懂的
        `size mismatch for head.3.weight: [4,1536] vs [12,1536]`。
        细类 run 的命名约定就是 `<model>-s<seed>-fine`（见 docs\\28 §6），
        不满足该约定的候选一律不试；一个都没有时再按 glob 找 `*-fine/best.pt`。
        """
        cands = []
        for rid in (self.fallback_run, self.run_id):
            if rid and str(rid).endswith("-fine"):
                cands.append(self.runs_dir / rid / "best.pt")
        if cands:
            return cands
        return sorted(self.runs_dir.glob("*-fine/best.pt"))

    def _load(self) -> None:
        if not self.enabled:
            self.load_error = "fine head disabled by config"
            return
        path = _first_existing(self._onnx_candidates())
        if path is not None:
            if self._load_onnx(path):
                return
        pt = _first_existing(self._torch_candidates())
        if pt is not None:
            if self._load_torch(pt):
                return
            return
        if self.load_error is None:
            runs = [r for r in (self.fallback_run, self.run_id) if r]
            onnx_hint = (self._explicit or
                         str(self.models_dir / (self.backbone + "-fine.onnx")))
            run_hint = runs[0] if runs else "<run_id>-fine"
            self.load_error = ("细类权重缺失（查找 " + onnx_hint + " 或 "
                               + str(self.runs_dir / run_hint / "best.pt") + "）")

    def _load_onnx(self, path: Path) -> bool:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inputs = sess.get_inputs()
            outputs = sess.get_outputs()
            if len(inputs) != 1 or len(inputs[0].shape) != 4:
                raise RuntimeError("ONNX 输入非法：" + str([i.shape for i in inputs]))
            out = None
            for o in outputs:
                if o.name == "logits":
                    out = o
                    break
            if out is None:
                out = outputs[0]
            shape = out.shape
            if len(shape) == 2 and isinstance(shape[1], int) and shape[1] != N_FINE:
                raise RuntimeError("ONNX logits 宽度 " + str(shape[1]) + " != " + str(N_FINE))
            self.session = sess
            self.input_name = inputs[0].name
            self.output_name = out.name
            self.backend = "onnx"
            self.source_path = str(path)
            self.load_error = None
            return True
        except Exception as exc:                                    # noqa: BLE001
            self.load_error = "细类 ONNX 装载失败：" + type(exc).__name__ + ": " + str(exc)
            self.session = None
            return False

    def _load_torch(self, path: Path) -> bool:
        try:
            import torch
            from clf4.models import MODEL_NAMES, build_model
            name = self.backbone if self.backbone in MODEL_NAMES else self._model_name_from_run()
            if name not in MODEL_NAMES:
                raise RuntimeError("无法从 run_id 推断模型名：" + repr(self.run_id))
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
            state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            model = build_model(name, n_classes=N_FINE, pretrained=False)
            model.load_state_dict(state)
            model.eval()
            self.torch = torch
            self.model = model
            self.backend = "torch"
            self.source_path = str(path)
            self.load_error = None
            return True
        except Exception as exc:                                    # noqa: BLE001
            self.load_error = "细类 torch 权重装载失败：" + type(exc).__name__ + ": " + str(exc)
            self.model = None
            return False

    def _model_name_from_run(self) -> str:
        rid = self.fallback_run or self.run_id
        if rid.endswith("-fine"):
            rid = rid[:-5]
        for sep in ("-s", "_s"):
            if sep in rid:
                rid = rid.split(sep)[0]
        return rid

    @property
    def loaded(self) -> bool:
        return self.session is not None or self.model is not None

    # ---------------- 推理 ----------------
    def _logits(self, x: np.ndarray) -> np.ndarray:
        if self.session is not None:
            outs = self.session.run([self.output_name], {self.input_name: x})
            logits = np.asarray(outs[0], dtype=np.float32)
        else:
            import torch
            with torch.no_grad():
                got = self.model(torch.from_numpy(np.ascontiguousarray(x)))
            logits = np.asarray(got[0] if isinstance(got, (tuple, list)) else got,
                                dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != N_FINE:
            raise RuntimeError("细类 logits shape 非法：" + str(logits.shape))
        if not np.all(np.isfinite(logits)):
            raise RuntimeError("细类 logits 含 NaN/Inf")
        return logits

    def predict(self, x: np.ndarray, image_size: int | None = None) -> dict | None:
        """x 为 (1,3,S,S) 预处理张量；失败返回 None（不抛错）。"""
        if not self.loaded:
            return None
        if image_size is not None and int(image_size) != self.image_size:
            return None
        try:
            probs = to_probs(self._logits(x))[0]
        except Exception:                                           # noqa: BLE001
            return None
        order = np.argsort(probs)[::-1]
        codes = taxonomy4.fine_codes()
        topk = []
        for idx in order[:max(1, self.topk)]:
            i = int(idx)
            code = codes[i] if i < len(codes) else ("class_%d" % i)
            info = taxonomy4.fine_info(code)
            topk.append({"code": info["code"], "label_zh": info["label_zh"],
                         "label_en": info["label_en"], "conf": round(float(probs[i]), 6)})
        best = topk[0]
        return {"code": best["code"], "label_zh": best["label_zh"],
                "label_en": best["label_en"], "conf": best["conf"], "topk": topk,
                "probs": [round(float(p), 6) for p in probs]}

    def payload(self, x: np.ndarray, image_size: int | None = None,
                override_code: str | None = None, override_conf: float | None = None) -> dict | None:
        """契约 v2 的 fine 字段；未装载返回 None。

        override_code 用于人工记忆命中的场景：细类以人工确认的结论为准。
        """
        if override_code is not None:
            info = taxonomy4.fine_info(override_code)
            pred = self.predict(x, image_size)
            return {"code": info["code"], "label_zh": info["label_zh"],
                    "label_en": info["label_en"],
                    "conf": (None if override_conf is None else round(float(override_conf), 6)),
                    "topk": (pred["topk"] if pred else []),
                    "source": "human_memory"}
        pred = self.predict(x, image_size)
        if pred is None:
            return None
        pred = dict(pred)
        pred.pop("probs", None)
        pred["source"] = "model"
        return pred

    # ---------------- 状态（模型卡） ----------------
    def status(self) -> dict:
        return {"enabled": self.enabled, "loaded": self.loaded, "backend": self.backend,
                "run_id": self.run_id or None, "fallback_run": self.fallback_run or None,
                "onnx_path": self._explicit or None,
                "n_classes_fine": N_FINE,
                "path": self.source_path, "load_error": self.load_error,
                "fine_space_source": taxonomy4.source()}

    def load_meta(self) -> dict:
        """读 clf4 侧写下的 JSON 元数据（存在时），供模型卡展示；缺失返回 {}。"""
        if not self.source_path:
            return {}
        side = Path(self.source_path).with_suffix(".json")
        if not side.is_file():
            return {}
        try:
            return json.loads(side.read_text(encoding="utf-8"))
        except Exception:                                           # noqa: BLE001
            return {}
