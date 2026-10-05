"""M10：原型推理服务（Flask REST，契约 docs\\04 §7）。

职责
----
- ``POST /predict``：multipart 上传单图 → ONNX Runtime（CPU）推理 → 返回预测类别、
  原始/校准置信度、不确定性分数、弃权决策与耗时（契约 §7.1 的 A1–A5）。
- ``GET /healthz``：模型装载状态。
- ``GET /model_card``：模型卡 JSON（训练数据、评估摘要、已知限制）。
- ``POST /predict_batch``：可选端点，≤32 张；超出时 400 ``batch_too_large``
  （契约未给该可选端点定义错误码，此处为显式扩展，已写入测试）。
- ``GET /``：M11 单页前端（``app/web/index.html``）。
- ``GET /dashboard``：M12 Dashboard（``app/web2/index.html``，四分类 + 六类研究面板并列）；
  ``GET /`` 仍返回 M11 页面（契约 §7.2 不变），``/legacy`` 与 ``/`` 等价（便于回退）。

M12 四分类分支（additive，不影响上面任何契约）
--------------------------------------------
- ``POST /classify``：四分类识别 + 投放引导 + 原型记忆命中信息（docs\\30）。
- ``POST /review``：人工确认落库（幂等：同一 sha1 更新而非重复插入）。
- ``GET /review/queue`` / ``GET /review/image/<sha1>`` / ``GET /review/stats``。
- ``GET /classifier_card``：四分类模型卡（含 12→4 映射、GB/T 依据、覆盖缺口、人工审核统计）。
  该分支与 ``/predict`` 完全独立：``/predict`` 一行未改。

口径
----
- 概率唯一出口 = ``analysis.lib.probs.to_probs``（契约 P5）；温度 T 只作用于 logits。
- 预处理与训练/导出完全一致：短边 resize 至 ``int(image_size*1.14)`` → 中心裁剪 →
  ImageNet 归一化（``train/finetune.py`` 的 eval 变换）。
- 部署为单个 ONNX 模型：``msp`` 的 score = 1 - max p_cal；``mcd``/``ens`` 在单次前向下
  只能得到预测熵，将其作为**单模型代理**（``mcd_mutual_information`` 恒为 null），
  该限制在 ``/model_card`` 的 ``known_limitations`` 中声明。
- 弃权：先 OOD 拒识（``entropy > deferral.entropy_threshold`` → ``unknown``/``defer``），
  再按校准置信度与 ``deferral.threshold`` 比较（契约 A1/A2/A4）。
- ``estimated_review_budget_used_pct`` 取自 ``deferral.estimated_review_rate_pct``（E5 实验
  结果回填）；未配置时如实返回 null，不猜测。

CLI
---
    python -m app.serve --config configs/app.yaml [--host 127.0.0.1] [--port 5000]
    python -m app.serve --config configs/app.yaml --check      # 只做装载自检，不起服务

退出码：0 正常退出；4 配置非法。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from analysis.lib.config import code_commit, project_path
from analysis.lib.probs import predictive_entropy, to_probs
from analysis.lib.runlog import RunLogger
from analysis.validate_artifact import CLASS_NAMES
from app.classify4 import SCHEMA4_VERSION, Classifier4NotLoaded, Classifier4Service
from app.review_store import ReviewStore, ReviewStoreError

SCHEMA_VERSION = "1.0.0"
METHODS = ("msp", "mcd", "ens")
TS_SETTINGS = ("none", "src", "tgt_oracle")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_BATCH = 32
MAX_PIXELS = 40_000_000  # 超尺寸保护：>4000 万像素直接拒绝（invalid_image）


class ConfigError(ValueError):
    """配置文件非法（CLI 退出码 4）。"""


class ModelNotLoadedError(RuntimeError):
    """ONNX 或温度文件缺失/不可用（HTTP 422 model_not_loaded）。"""


class ImageError(ValueError):
    """非图片/损坏/超尺寸（HTTP 400 invalid_image）。"""


def load_app_config(path: str | Path) -> dict:
    """读取并校验 ``configs/app.yaml``；任何非法值抛 ConfigError。"""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"配置必须是映射：{path}")

    model = raw.get("model") or {}
    if not isinstance(model, dict):
        raise ConfigError("model 段必须是映射")
    method = model.get("method")
    if method not in METHODS:
        raise ConfigError(f"model.method 必须是 {METHODS} 之一，得到 {method!r}")
    run_id = str(model.get("run_id") or "").strip()
    if not run_id:
        raise ConfigError("model.run_id 必填")
    onnx_path = str(model.get("onnx_path") or "").strip()
    if not onnx_path:
        raise ConfigError("model.onnx_path 必填")
    image_size = model.get("image_size", 224)
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
        raise ConfigError(f"model.image_size 必须是正整数，得到 {image_size!r}")
    backbone = str(model.get("backbone") or "efficientnet_b0")
    preprocess = str(model.get("preprocess") or f"resize{image_size}_centercrop_imagenet_norm")

    temp = raw.get("temperature") or {}
    if not isinstance(temp, dict):
        raise ConfigError("temperature 段必须是映射")
    ts_setting = temp.get("ts_setting", "none")
    if ts_setting not in TS_SETTINGS:
        raise ConfigError(f"temperature.ts_setting 必须是 {TS_SETTINGS} 之一，得到 {ts_setting!r}")
    temp_file = str(temp.get("file") or "").strip()
    if ts_setting != "none" and not temp_file:
        raise ConfigError("temperature.ts_setting != none 时 temperature.file 必填")

    defer = raw.get("deferral") or {}
    if not isinstance(defer, dict):
        raise ConfigError("deferral 段必须是映射")
    threshold = defer.get("threshold")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not \
            (0.0 <= float(threshold) <= 1.0):
        raise ConfigError(f"deferral.threshold 必须在 [0,1]，得到 {threshold!r}")
    entropy_threshold = defer.get("entropy_threshold")
    if not isinstance(entropy_threshold, (int, float)) or isinstance(entropy_threshold, bool) or \
            float(entropy_threshold) <= 0.0:
        raise ConfigError(f"deferral.entropy_threshold 必须 > 0，得到 {entropy_threshold!r}")
    rate = defer.get("estimated_review_rate_pct")
    if rate is not None and (not isinstance(rate, (int, float)) or isinstance(rate, bool)
                             or not (0.0 <= float(rate) <= 100.0)):
        raise ConfigError(f"deferral.estimated_review_rate_pct 必须在 [0,100] 或为 null，得到 {rate!r}")

    server = raw.get("server") or {}
    if not isinstance(server, dict):
        raise ConfigError("server 段必须是映射")
    host = str(server.get("host", "127.0.0.1"))
    port = server.get("port", 5000)
    if not isinstance(port, int) or isinstance(port, bool) or not (0 < port < 65536):
        raise ConfigError(f"server.port 非法：{port!r}")
    max_mb = server.get("max_content_mb", 10)
    if not isinstance(max_mb, (int, float)) or isinstance(max_mb, bool) or not \
            (0.0 < float(max_mb) <= 4096.0):
        raise ConfigError(f"server.max_content_mb 非法：{max_mb!r}")

    c4 = raw.get("classifier4") or {}
    if not isinstance(c4, dict):
        raise ConfigError("classifier4 段必须是映射")
    classifier4 = {
        # 只有配置文件显式写了 classifier4 段才默认启用（避免无关调用创建审核库）
        "enabled": bool(c4.get("enabled", "classifier4" in raw)),
        "onnx_path": str(c4.get("onnx_path") or "artifacts/clf4/models/gcnet_eb3.onnx"),
        "run_id": str(c4.get("run_id") or ""),
        "backbone": str(c4.get("backbone") or "gcnet_eb3"),
        "image_size": int(c4.get("image_size") or 224),
        "tau_conf": float(c4.get("tau_conf", 0.60)),
        "tau_entropy": float(c4.get("tau_entropy", 1.20)),
        "memory_accept_cos": float(c4.get("memory_accept_cos", 0.90)),
        "memory_hint_cos": float(c4.get("memory_hint_cos", 0.95)),
        "calibrated": bool(c4.get("calibrated", False)),
        "review_dir": str(c4.get("review_dir") or "artifacts/review"),
    }
    for key in ("tau_conf", "memory_accept_cos", "memory_hint_cos"):
        if not (0.0 <= classifier4[key] <= 1.0):
            raise ConfigError(f"classifier4.{key} 必须在 [0,1]，得到 {classifier4[key]!r}")
    if classifier4["tau_entropy"] <= 0.0:
        raise ConfigError(f"classifier4.tau_entropy 必须 > 0，得到 {classifier4['tau_entropy']!r}")
    if classifier4["image_size"] <= 0:
        raise ConfigError(f"classifier4.image_size 必须 > 0，得到 {classifier4['image_size']!r}")

    return {
        "model": {"method": method, "run_id": run_id, "onnx_path": onnx_path,
                  "backbone": backbone, "image_size": image_size, "preprocess": preprocess},
        "temperature": {"ts_setting": ts_setting, "file": temp_file},
        "deferral": {"threshold": float(threshold),
                     "entropy_threshold": float(entropy_threshold),
                     "estimated_review_rate_pct": None if rate is None else float(rate),
                     "work_point_note": str(defer.get("work_point_note") or "")},
        "server": {"host": host, "port": int(port), "max_content_mb": float(max_mb)},
        "classifier4": classifier4,
    }


def _resize_shorter_side(img: Image.Image, size: int) -> Image.Image:
    """与 torchvision ``Resize(int)`` 的 PIL 路径一致：短边缩到 size，长边按比例 int() 截断。"""
    w, h = img.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_h, new_w = size, int(size * w / h)
    return img.resize((new_w, new_h), Image.BILINEAR)


def preprocess_image(img: Image.Image, image_size: int) -> np.ndarray:
    """返回 float32 ``(1,3,S,S)``；与训练/导出的 eval 预处理逐步一致。"""
    shorter = int(image_size * 1.14)
    img = _resize_shorter_side(img, shorter)
    w, h = img.size
    left = int(round((w - image_size) / 2.0))
    top = int(round((h - image_size) / 2.0))
    img = img.crop((left, top, left + image_size, top + image_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None, ...].copy()


def decode_image(data: bytes) -> Image.Image:
    """字节 → RGB PIL；非法/损坏/超尺寸抛 ImageError。"""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = img.convert("RGB")
    except Exception as exc:                                    # noqa: BLE001
        raise ImageError(f"非图片或已损坏：{type(exc).__name__}: {exc}") from exc
    w, h = img.size
    if w < 8 or h < 8 or w * h > MAX_PIXELS:
        raise ImageError(f"尺寸非法（{w}x{h}）：最小边 ≥8 且像素数 ≤{MAX_PIXELS}")
    return img


class ModelService:
    """ONNX + 温度文件的装载与单次推理。"""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.session = None
        self.input_name: str | None = None
        self.output_name: str | None = None
        self.T: float | None = None
        self.load_error: str | None = None
        self._metrics_path: Path | None = None
        self._load()

    # ---------- 装载 ----------

    def _load(self) -> None:
        model_cfg = self.cfg["model"]
        onnx_path = project_path(model_cfg["onnx_path"])
        try:
            if not onnx_path.is_file():
                raise ModelNotLoadedError(f"ONNX 不存在：{onnx_path}")
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(onnx_path), sess_options=ort.SessionOptions(),
                providers=["CPUExecutionProvider"])
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            if len(inputs) != 1 or len(outputs) < 1:
                raise ModelNotLoadedError(
                    f"ONNX 输入/输出数量非法：{len(inputs)}/{len(outputs)}")
            if len(inputs[0].shape) != 4:
                raise ModelNotLoadedError(f"ONNX 输入维度非法：{inputs[0].shape}")
            self.input_name = inputs[0].name
            self.output_name = outputs[0].name

            ts_setting = self.cfg["temperature"]["ts_setting"]
            if ts_setting == "none":
                self.T = 1.0
            else:
                self.T = self._load_temperature(ts_setting)
        except ModelNotLoadedError as exc:
            self.load_error = str(exc)
            self.session = None
            self.T = None
        except Exception as exc:                                # noqa: BLE001
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.session = None
            self.T = None

    def _load_temperature(self, ts_setting: str) -> float:
        temp_file = project_path(self.cfg["temperature"]["file"])
        if not temp_file.is_file():
            raise ModelNotLoadedError(f"温度文件不存在：{temp_file}")
        payload = json.loads(temp_file.read_text(encoding="utf-8"))
        members = payload.get("members") or []
        value = members[0].get(f"T_{ts_setting}") if (members and isinstance(members[0], dict)) else None
        if value is None:
            raise ModelNotLoadedError(
                f"温度文件不含 T_{ts_setting}（契约 T5）；未拟合的温度不得用于部署")
        T = float(value)
        if not np.isfinite(T) or T <= 0.0:
            raise ModelNotLoadedError(f"温度非法：T_{ts_setting}={value!r}")
        return T

    @property
    def loaded(self) -> bool:
        return self.session is not None

    # ---------- 推理 ----------

    def _run_logits(self, x: np.ndarray) -> np.ndarray:
        outs = self.session.run([self.output_name], {self.input_name: x})  # type: ignore[union-attr]
        logits = np.asarray(outs[0], dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != len(CLASS_NAMES):
            raise RuntimeError(f"ONNX 输出 shape 非法：{logits.shape}（期望 (N,{len(CLASS_NAMES)})）")
        if not np.all(np.isfinite(logits)):
            raise RuntimeError("ONNX 输出含 NaN/Inf")
        return logits

    def predict_one(self, image_bytes: bytes) -> dict:
        """单图预测；调用方负责 method 校验。抛 ModelNotLoadedError/ImageError。"""
        if not self.loaded:
            raise ModelNotLoadedError(self.load_error or "模型未装载")
        model_cfg = self.cfg["model"]
        t0 = time.perf_counter()
        img = decode_image(image_bytes)
        t1 = time.perf_counter()
        x = preprocess_image(img, model_cfg["image_size"])
        logits = self._run_logits(x)[0]
        t2 = time.perf_counter()

        p_raw = to_probs(logits)
        p_cal = to_probs(logits, self.T)
        cls = int(np.argmax(p_raw))
        conf_raw = float(p_raw[cls])
        conf_cal = float(p_cal[cls])
        entropy = float(predictive_entropy(p_cal[None, :])[0])
        msp_score = float(1.0 - np.max(p_cal))
        method = model_cfg["method"]
        score = msp_score if method == "msp" else entropy
        score_name = {"msp": "msp", "mcd": "predictive_entropy", "ens": "predictive_entropy_proxy"}[method]

        threshold = self.cfg["deferral"]["threshold"]
        if entropy > self.cfg["deferral"]["entropy_threshold"]:
            decision, reason, class_id, class_name = "defer", "out_of_distribution", None, "unknown"
        elif conf_cal < threshold:
            decision, reason = "defer", "calibrated_confidence_below_threshold"
            class_id, class_name = cls, CLASS_NAMES[cls]
        else:
            decision, reason, class_id, class_name = "accept", None, cls, CLASS_NAMES[cls]

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": {"backbone": model_cfg["backbone"], "method": method,
                      "run_id": model_cfg["run_id"],
                      "ts_setting": self.cfg["temperature"]["ts_setting"],
                      "T": self.T, "code_commit": code_commit()},
            "prediction": {"class_id": class_id, "class_name": class_name,
                           "confidence_raw": round(conf_raw, 6),
                           "confidence_calibrated": round(conf_cal, 6)},
            "uncertainty": {"score_name": score_name, "score": round(score, 6),
                            "entropy": round(entropy, 6),
                            "mcd_mutual_information": None},
            "deferral": {"threshold": threshold, "decision": decision, "reason": reason,
                         "estimated_review_budget_used_pct":
                             self.cfg["deferral"]["estimated_review_rate_pct"]},
            "timing": {"preprocess_ms": round((t1 - t0) * 1000.0, 3),
                       "inference_ms": round((t2 - t1) * 1000.0, 3),
                       "total_ms": round(total_ms, 3)},
        }

    # ---------- 模型卡 ----------

    def _evaluation_summary(self) -> dict | None:
        ts_setting = self.cfg["temperature"]["ts_setting"]
        path = project_path(f"artifacts/metrics/{self.cfg['model']['run_id']}__{ts_setting}.json")
        if not path.is_file():
            return None
        self._metrics_path = path
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            return None
        wanted = {"accuracy", "ece_15bin", "aurc", "nll"}
        summary: dict = {"source": str(path), "ts_setting": ts_setting, "splits": {}}
        for row in payload.get("rows", []):
            if row.get("metric") not in wanted or row.get("subset") != "in6":
                continue
            if row.get("ts_setting") != ts_setting or row.get("value") is None:
                continue
            summary["splits"].setdefault(row.get("split"), {})[row["metric"]] = {
                "value": row["value"], "n": row.get("n"),
                "ci_low": row.get("ci_low"), "ci_high": row.get("ci_high")}
        return summary

    def model_card(self) -> dict:
        model_cfg = self.cfg["model"]
        card = {
            "schema_version": SCHEMA_VERSION,
            "service": "app.serve (M10 研究原型)",
            "run_id": model_cfg["run_id"], "method": model_cfg["method"],
            "backbone": model_cfg["backbone"], "image_size": model_cfg["image_size"],
            "preprocess": model_cfg["preprocess"],
            "ts_setting": self.cfg["temperature"]["ts_setting"],
            "T": self.T, "code_commit": code_commit(),
            "model_loaded": self.loaded, "load_error": self.load_error,
            "training_data": {
                "source": "TrashNet（源域 src_train/src_val）",
                "classes": CLASS_NAMES,
                "note": "仅源域训练；tgt_val/tgt_test/ood_test 仅用于评估（契约 §1）。",
            },
            "deferral": dict(self.cfg["deferral"]),
            "evaluation_summary": self._evaluation_summary(),
            "known_limitations": [
                "研究原型：仅用于论文实验与答辩演示，不得用于实际投放指导。",
                "跨域性能以 E1–E5 实验报告为准；阈值取自固定实验工作点（O5/D10）。",
                "部署为单模型 ONNX：mcd/ens 的成员分歧不可得，uncertainty 为单次前向代理"
                "（预测熵），mcd_mutual_information 恒为 null。",
                "类别集合固定为 TrashNet 六类；OOD 输入仅拒识，不做类别语义推断。",
                "服务端预处理与训练 eval 一致（短边 resize 至 int(S*1.14) + 中心裁剪 + "
                "ImageNet 归一化）；不接收已裁剪/已归一化张量。",
            ],
        }
        return card


def create_app(cfg: dict, log_name: str = "serve"):
    """Flask app 工厂；返回 ``(app, service)``。"""
    from flask import Flask, jsonify, request, send_file, send_from_directory
    from werkzeug.exceptions import HTTPException

    app = Flask(__name__, static_folder=None)
    max_bytes = int(cfg["server"]["max_content_mb"] * 1024 * 1024)
    app.config["MAX_CONTENT_LENGTH"] = max_bytes
    service = ModelService(cfg)
    logger = RunLogger(log_name, run_id=str(cfg["model"]["run_id"]), echo=False)
    app.extensions["wood_service"] = service
    app.extensions["wood_logger"] = logger
    web_dir = Path(__file__).resolve().parent / "web"
    web2_dir = Path(__file__).resolve().parent / "web2"

    # ---------- M12 四分类分支（additive；失败不阻断 /predict） ----------
    service4 = None
    store4 = None
    service4_error = None
    c4cfg = cfg.get("classifier4") or {}
    if c4cfg.get("enabled", True):
        try:
            store4 = ReviewStore(c4cfg.get("review_dir") or "artifacts/review")
            service4 = Classifier4Service(c4cfg, store4, preprocess_image, decode_image)
            service4_error = service4.load_error
        except Exception as exc:                                # noqa: BLE001
            service4_error = f"{type(exc).__name__}: {exc}"
            store4 = None
            service4 = None
    app.extensions["wood_store4"] = store4
    app.extensions["wood_service4"] = service4
    app.extensions["wood_service4_error"] = service4_error

    def _rid() -> str:
        return uuid.uuid4().hex[:12]

    def _error(code: str, message: str, status: int, rid: str):
        return jsonify({"error": {"code": code, "message": message, "request_id": rid}}), status

    @app.get("/healthz")
    def healthz():
        body = {"status": "ok" if service.loaded else "degraded",
                "model_loaded": bool(service.loaded), "run_id": cfg["model"]["run_id"]}
        if not service.loaded:
            body["reason"] = service.load_error
        return jsonify(body)

    @app.get("/model_card")
    def model_card():
        return jsonify(service.model_card())

    @app.get("/")
    def index():
        if (web_dir / "index.html").is_file():
            return send_from_directory(web_dir, "index.html")
        return jsonify({"service": "wood-serve", "run_id": cfg["model"]["run_id"],
                        "note": "M11 前端未部署（app/web/index.html 缺失）"})

    @app.get("/legacy")
    def legacy_index():
        if (web_dir / "index.html").is_file():
            return send_from_directory(web_dir, "index.html")
        return jsonify({"note": "M11 前端未部署（app/web/index.html 缺失）"}), 404

    @app.get("/dashboard")
    def dashboard():
        if (web2_dir / "index.html").is_file():
            return send_from_directory(web2_dir, "index.html")
        return jsonify({"note": "M12 Dashboard 未部署（app/web2/index.html 缺失）"}), 404

    def _check_method(rid: str):
        """请求 method 缺省 = 部署方法；显式指定时必须是部署方法。"""
        deployed = cfg["model"]["method"]
        requested = (request.form.get("method") or "").strip() or None
        if requested is not None and requested not in METHODS:
            return None, _error("invalid_method", f"method 必须是 {METHODS} 之一：{requested!r}", 400, rid)
        if requested is not None and requested != deployed:
            return None, _error(
                "invalid_method",
                f"本服务仅部署 method={deployed}；请求 {requested!r} 未部署。", 400, rid)
        return deployed, None

    @app.post("/predict")
    def predict():
        rid = _rid()
        if request.content_length and request.content_length > max_bytes:
            logger.log("predict_failed", level="warning", request_id=rid, code="payload_too_large")
            return _error("payload_too_large", f"请求体超过 {max_bytes} 字节", 413, rid)
        method, err = _check_method(rid)
        if err is not None:
            logger.log("predict_failed", level="warning", request_id=rid, code="invalid_method")
            return err
        if not service.loaded:
            logger.log("predict_failed", level="warning", request_id=rid, code="model_not_loaded",
                       msg=service.load_error)
            return _error("model_not_loaded", service.load_error or "模型未装载", 422, rid)
        file = request.files.get("image")
        if file is None:
            return _error("invalid_image", "缺少 multipart 字段 image", 400, rid)
        data = file.read(max_bytes + 1)
        if len(data) > max_bytes:
            logger.log("predict_failed", level="warning", request_id=rid, code="payload_too_large")
            return _error("payload_too_large", f"图片超过 {max_bytes} 字节", 413, rid)
        try:
            body = service.predict_one(data)
        except ImageError as exc:
            logger.log("predict_failed", level="warning", request_id=rid, code="invalid_image",
                       msg=str(exc))
            return _error("invalid_image", str(exc), 400, rid)
        except ModelNotLoadedError as exc:
            return _error("model_not_loaded", str(exc), 422, rid)
        out = {"schema_version": SCHEMA_VERSION, "request_id": rid, **body}
        logger.log("predict", request_id=rid, method=method,
                   decision=out["deferral"]["decision"], reason=out["deferral"]["reason"],
                   class_name=out["prediction"]["class_name"],
                   T=out["model"]["T"], total_ms=out["timing"]["total_ms"])
        return jsonify(out)

    @app.post("/predict_batch")
    def predict_batch():
        rid = _rid()
        if request.content_length and request.content_length > max_bytes * MAX_BATCH:
            return _error("payload_too_large", "批量请求体过大", 413, rid)
        method, err = _check_method(rid)
        if err is not None:
            return err
        if not service.loaded:
            return _error("model_not_loaded", service.load_error or "模型未装载", 422, rid)
        files = request.files.getlist("images")
        if not files:
            return _error("invalid_image", "缺少 multipart 字段 images", 400, rid)
        if len(files) > MAX_BATCH:
            logger.log("predict_failed", level="warning", request_id=rid, code="batch_too_large",
                       n=len(files))
            return _error("batch_too_large", f"批量上限 {MAX_BATCH} 张，收到 {len(files)} 张", 400, rid)
        results = []
        for i, file in enumerate(files):
            data = file.read(max_bytes + 1)
            if data is None or len(data) == 0:
                return _error("invalid_image", f"第 {i} 张为空", 400, rid)
            try:
                body = service.predict_one(data)
            except ImageError as exc:
                return _error("invalid_image", f"第 {i} 张：{exc}", 400, rid)
            results.append({"index": i, **body})
        logger.log("predict_batch", request_id=rid, method=method, count=len(results))
        return jsonify({"schema_version": SCHEMA_VERSION, "request_id": rid,
                        "count": len(results), "results": results})

    # ---------------- M12：四分类识别 + 人工审核 ----------------

    def _require_classifier4(rid: str):
        if service4 is None:
            return _error("classifier_not_loaded", service4_error or "四分类服务未启用", 422, rid)
        if not service4.loaded:
            return _error("classifier_not_loaded", service4.load_error or "四分类模型未装载",
                          422, rid)
        return None

    def _parse_category4(value):
        """接受 0..3、category key（recyclable…）或中文类名；非法返回 None。"""
        from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if 0 <= value < len(CATEGORY_KEYS) else None
        s = str(value).strip()
        if s.isdigit():
            i = int(s)
            return i if 0 <= i < len(CATEGORY_KEYS) else None
        if s in CATEGORY_KEYS:
            return CATEGORY_KEYS.index(s)
        for i, key in enumerate(CATEGORY_KEYS):
            if s == CATEGORY_ZH[key]:
                return i
        return None

    @app.post("/classify")
    def classify4():
        rid = _rid()
        err = _require_classifier4(rid)
        if err is not None:
            return err
        file = request.files.get("image")
        if file is None:
            return _error("invalid_image", "缺少 multipart 字段 image", 400, rid)
        data = file.read(max_bytes + 1)
        if not data:
            return _error("invalid_image", "上传内容为空", 400, rid)
        if len(data) > max_bytes:
            return _error("payload_too_large", f"图片超过 {max_bytes} 字节", 413, rid)
        try:
            body = service4.classify(data)
        except ImageError as exc:
            logger.log("classify_failed", level="warning", request_id=rid, code="invalid_image",
                       msg=str(exc))
            return _error("invalid_image", str(exc), 400, rid)
        except Classifier4NotLoaded as exc:
            return _error("classifier_not_loaded", str(exc), 422, rid)
        out = {"request_id": rid, **body}
        logger.log("classify", request_id=rid, sha1=body["sha1"],
                   state=body["decision"]["state"],
                   category_zh=body["prediction"]["category_zh"],
                   conf=body["prediction"]["confidence"],
                   total_ms=body["timing"]["total_ms"])
        return jsonify(out)

    @app.post("/review")
    def review():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            payload = request.form.to_dict()
        sha1 = str(payload.get("sha1") or "").strip()
        if not sha1:
            return _error("invalid_review", "缺少 sha1", 400, rid)
        cat = _parse_category4(payload.get("category_id", payload.get("category")))
        if cat is None:
            return _error("invalid_review",
                          "category 必须是 0..3 / recyclable|hazardous|kitchen|residual / 中文类名",
                          400, rid)
        try:
            res = store4.submit_review(sha1, cat, human_fine=payload.get("fine"),
                                       note=payload.get("note"),
                                       reviewer=payload.get("reviewer"))
        except ReviewStoreError as exc:
            return _error("invalid_review", str(exc), 400, rid)
        res.update({"schema_version": SCHEMA4_VERSION, "request_id": rid,
                    "stats": store4.stats()})
        logger.log("review", request_id=rid, sha1=sha1, category=cat, action=res["action"])
        return jsonify(res)

    @app.get("/review/queue")
    def review_queue():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        status = (request.args.get("status") or "").strip() or None
        if status not in (None, "pending", "reviewed"):
            return _error("invalid_request", "status 必须是 pending|reviewed", 400, rid)
        try:
            limit = int(request.args.get("limit", 50))
        except ValueError:
            return _error("invalid_request", "limit 必须是整数", 400, rid)
        limit = max(1, min(limit, 200))
        rows = store4.queue(status=status, limit=limit)
        items = []
        from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH
        for r in rows:
            item = dict(r)
            item.pop("topk", None)
            try:
                item["topk"] = json.loads(r["topk"]) if r.get("topk") else None
            except Exception:                                   # noqa: BLE001
                item["topk"] = None
            item["image_url"] = f"/review/image/{r['sha1']}"
            for field, idx_key in (("predicted_category", "predicted_category_zh"),
                                   ("human_category", "human_category_zh")):
                v = r.get(field)
                item[idx_key] = CATEGORY_ZH[CATEGORY_KEYS[v]] if v is not None else None
            items.append(item)
        return jsonify({"schema_version": SCHEMA4_VERSION, "request_id": rid,
                        "count": len(items), "items": items})

    @app.get("/review/image/<sha1>")
    def review_image(sha1: str):
        if store4 is None:
            return _error("classifier_not_loaded", "审核库未启用", 422, _rid())
        if not all(c in "0123456789abcdef" for c in sha1.lower()) or len(sha1) > 64:
            return _error("invalid_request", "sha1 非法", 400, _rid())
        path = store4.image_path(sha1)
        if path is None:
            return _error("not_found", f"无此图片：{sha1}", 404, _rid())
        return send_file(path, mimetype="image/jpeg")

    @app.get("/review/stats")
    def review_stats():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        return jsonify({"schema_version": SCHEMA4_VERSION, "request_id": rid,
                        "stats": store4.stats()})

    @app.get("/classifier_card")
    def classifier_card():
        rid = _rid()
        if service4 is None:
            return _error("classifier_not_loaded", service4_error or "四分类服务未启用", 422, rid)
        return jsonify(service4.card())

    @app.errorhandler(HTTPException)
    def _http_error(exc: HTTPException):
        rid = _rid()
        code = {400: "invalid_request", 404: "not_found", 405: "method_not_allowed",
                413: "payload_too_large", 415: "unsupported_media_type"}.get(
                    exc.code or 500, f"http_{exc.code or 500}")
        logger.log("http_error", level="warning", request_id=rid, status=exc.code, reason=str(exc))
        return _error(code, exc.description or str(exc), exc.code or 500, rid)

    @app.errorhandler(Exception)
    def _internal_error(exc: Exception):
        rid = _rid()
        logger.log("internal_error", level="error", request_id=rid,
                   msg=f"{type(exc).__name__}: {exc}")
        return _error("internal_error", f"{type(exc).__name__}: {exc}", 500, rid)

    return app, service


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M10 原型推理服务（契约 §7）")
    ap.add_argument("--config", default="configs/app.yaml")
    ap.add_argument("--host", default=None, help="覆盖 configs/app.yaml 的 server.host")
    ap.add_argument("--port", type=int, default=None, help="覆盖 server.port")
    ap.add_argument("--check", action="store_true", help="只做配置与装载自检，不起服务")
    args = ap.parse_args(argv)

    try:
        cfg = load_app_config(args.config)
    except Exception as exc:                                    # noqa: BLE001
        print(f"CONFIG ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    app, service = create_app(cfg)
    service4 = app.extensions.get("wood_service4")
    service4_error = app.extensions.get("wood_service4_error")
    if args.check:
        status = {"model_loaded": service.loaded, "run_id": cfg["model"]["run_id"],
                  "T": service.T, "load_error": service.load_error,
                  "classifier4_loaded": bool(service4 and service4.loaded),
                  "classifier4_run_id": (cfg.get("classifier4") or {}).get("run_id"),
                  "classifier4_error": service4_error}
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0 if service.loaded else 2

    host = args.host or cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]
    print(f"M10 serve 启动：http://{host}:{port}（method={cfg['model']['method']}，"
          f"run_id={cfg['model']['run_id']}，model_loaded={service.loaded}）")
    if not service.loaded:
        print(f"[WARN] 模型未装载：{service.load_error}；/predict 将返回 422。", file=sys.stderr)
    app.run(host=host, port=port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
