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

自动增量版本指针（docs/52，additive）
------------------------------------
- ``classifier4.auto_model`` 让服务消费 ``artifacts/clf4/models/auto/current.json``：
  ``/healthz`` 与 ``/classifier_card`` 暴露 ``auto_model`` 状态；指针缺失/损坏只降级、不崩。
- canary：按图片 sha1 前 8 位十六进制的整数桶（``int(sha1[:8],16) % 1000``）与
  ``canary_share`` 比较，命中时把 ``/classify`` 路由到 current.json 指向的第二份
  ``Classifier4Service``（同 cfg，仅覆盖 onnx_path/run_id；惰性构建）。
  ``/classify`` 因此多返回 ``model_source``（baseline / auto:<version>）。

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
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from analysis.lib.config import code_commit, project_path
from analysis.lib.probs import predictive_entropy, to_probs
from analysis.lib.runlog import RunLogger
from analysis.validate_artifact import CLASS_NAMES
from app.classify4 import (SCHEMA4_CONTRACT_VERSION, SCHEMA4_VERSION, Classifier4NotLoaded,
                            Classifier4Service)
from app import taxonomy4
from app.canary import CanaryMonitor
from app.auth import install_auth
from app.feedback import FeedbackStore, FeedbackError
from app.review_store import ReviewStore, ReviewStoreError, sha1_16
from app import pipeline
from app.infer import (InferenceTimeout, pin_thread_env, submit_inference,
                       thread_report)

SCHEMA_VERSION = "1.0.0"
METHODS = ("msp", "mcd", "ens")
TS_SETTINGS = ("none", "src", "tgt_oracle")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_BATCH = 32
MAX_PIXELS = 40_000_000  # 超尺寸保护：>4000 万像素直接拒绝（invalid_image）
# server.cors_origins 合法来源：scheme + host[:port]，不支持路径与通配符（D-55）
CORS_ORIGIN_RE = re.compile(r"^https?://[A-Za-z0-9.\-]+(:\d+)?$")
# ---- 自动增量版本指针（docs/52）：``classifier4.auto_model`` 的缺省值 ----
AUTO_CURRENT_JSON = "artifacts/clf4/models/auto/current.json"
CANARY_BUCKETS = 1000          # sha1 前 8 位十六进制 -> [0, 999] 整数桶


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

    cors_origins = server.get("cors_origins") or []
    if not isinstance(cors_origins, list) or not all(isinstance(o, str) for o in cors_origins):
        raise ConfigError(f"server.cors_origins 必须是字符串列表，得到 {cors_origins!r}")
    for origin in cors_origins:
        if not CORS_ORIGIN_RE.match(origin):
            raise ConfigError(f"server.cors_origins 含非法来源：{origin!r}")

    c4 = raw.get("classifier4") or {}
    if not isinstance(c4, dict):
        raise ConfigError("classifier4 段必须是映射")
    auto_raw = c4.get("auto_model") or {}
    if not isinstance(auto_raw, dict):
        raise ConfigError("classifier4.auto_model 段必须是映射")
    auto_current_json = str(auto_raw.get("current_json") or AUTO_CURRENT_JSON).strip()
    if not auto_current_json:
        raise ConfigError("classifier4.auto_model.current_json 不能为空")
    monitor_raw = auto_raw.get("monitor") or {}
    if not isinstance(monitor_raw, dict):
        raise ConfigError("classifier4.auto_model.monitor 段必须是映射")
    auto_model = {
        # 默认关闭：只有配置显式 enabled 才消费版本指针，既有 app.yaml 行为不变。
        "enabled": bool(auto_raw.get("enabled", False)),
        "current_json": auto_current_json,
        "canary": bool(auto_raw.get("canary", True)),
        # 在线护栏：按来源统计 unknown/error 与延迟；触发后服务层立即回退。
        "monitor": dict(monitor_raw),
    }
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
        # D-17 二级守卫：最近邻与次近邻的最小间距（退化画像保护）
        "memory_margin": float(c4.get("memory_margin", 0.02)),
        # D-36 强记忆覆盖（得到人工确认的近邻画像可覆盖模型的过度自信）
        "memory_override_cos": float(c4.get("memory_override_cos", 0.90)),
        # D-28 新颖度门：kNN 库 top-1 余弦低于它 -> 转人工（<=0 关闭）
        "memory_novelty_cos": float(c4.get("memory_novelty_cos", 0.0)),
        "calibrated": bool(c4.get("calibrated", False)),
        "review_dir": str(c4.get("review_dir") or "artifacts/review"),
        # ---- 契约 v2（细类附录头 / 多目标检测，缺省即降级，全部可选） ----
        "fine_enabled": bool(c4.get("fine_enabled", True)),
        "fine_onnx_path": str(c4.get("fine_onnx_path") or ""),
        "fine_run_id": str(c4.get("fine_run_id") or ""),
        "fine_fallback_run": str(c4.get("fine_fallback_run") or ""),
        "fine_topk": int(c4.get("fine_topk") or 3),
        "fine_models_dir": str(c4.get("fine_models_dir") or "artifacts/clf4/models"),
        "fine_runs_dir": str(c4.get("fine_runs_dir") or "artifacts/clf4/runs"),
        # D-13 方案 1：PyTorch checkpoint（tools/eval_detect4 同款，不走 ONNX/YOLO）。
        # 配置键以 configs/app.yaml 为准（detect_*）；括号里的 detector_* 为兼容别名。
        # 只认配置里的确切路径，_smoke 等变体一律不参与（缺失即单框回退）。
        "detector_enabled": bool(c4.get("detect_enabled", c4.get("detector_enabled", True))),
        "detector_checkpoint_path": str(
            c4.get("detect_weights") or c4.get("detector_checkpoint_path")
            or "artifacts/clf4/models/detect4_taco.pt"),
        "detector_image_size": int(c4.get("detect_image_size")
                                   or c4.get("detector_image_size") or 320),
        "detector_device": str(c4.get("detector_device") or "cpu"),
        "detector_conf": float(c4.get("detect_score_threshold",
                                      c4.get("detector_conf", 0.25))),
        "detector_iou": float(c4.get("detector_iou", 0.5)),
        "detector_max_items": int(c4.get("detect_max_items")
                                  or c4.get("detector_max_items") or 20),
        "research6": bool(c4.get("research6", True)),
        # 单模型多任务（lite profile）：ONNX 三输出，一次前向给 coarse/fine/embedding
        "multi_task": bool(c4.get("multi_task", False)),
        # T2 教师兜底（三级决策）：原样透传，由 app.cascade.CascadeRouter 解析
        "cascade": (dict(c4.get("cascade") or {})
                    if isinstance(c4.get("cascade"), dict) else {}),
        # ---- 可靠性三件套：A 新颖度门 / C TTA 一致性门（B 温度标定走 temp 文件）----
        "novelty_enabled": bool(c4.get("novelty_enabled", False)),
        "novelty_bank": str(c4.get("novelty_bank") or "artifacts/clf4/novelty/bank.npz"),
        "novelty_tau": float(c4.get("novelty_tau", 0.0) or 0.0),
        "novelty_margin": float(c4.get("novelty_margin", 0.0) or 0.0),
        "tta_enabled": bool(c4.get("tta_enabled", False)),
        "tta_views": list(c4.get("tta_views") or ["center", "full", "flip"]),
        # B 温度标定：ECE 最优 T（1.0 = 不标定）
        "temperature": float(c4.get("temperature", 1.0) or 1.0),
        # ONNX Runtime 线程数：须与 bench 口径一致（默认按物理核开满会让单张变慢 4 倍）
        "intra_op_threads": int(c4.get("intra_op_threads") or 4),
        "export_dir": str(c4.get("export_dir") or ""),
        # 画像维度：须与四分类 ONNX 的 embedding 宽度一致（GCNet-EB3 = 1536）。
        # 不一致时原型记忆会静默为空（reviewed_embeddings 会按维度过滤），故显式配置。
        "embed_dim": int(c4.get("embed_dim") or 1536),
        # ---- D-21 多证据融合（coarse + fine + 嵌入 kNN）：此前漏过白名单，
        # 导致 configs/app.yaml 写了 evidence_fusion=true 却被静默降级为单通道（D-22）。
        # 键名与 configs/app.yaml 的 classifier4 段严格一致。
        "evidence_fusion": bool(c4.get("evidence_fusion", False)),
        "knn_enabled": bool(c4.get("knn_enabled", True)),
        "knn_bank": str(c4.get("knn_bank") or "artifacts/clf4/knn/bank.npz"),
        "knn_mode": str(c4.get("knn_mode") or "balanced"),
        "knn_k": int(c4.get("knn_k") or 15),
        "knn_per_class": int(c4.get("knn_per_class") or 3),
        "knn_pool": int(c4.get("knn_pool") or 100),
        "fuse_w_coarse": float(c4.get("fuse_w_coarse", 0.35)),
        "fuse_w_fine": float(c4.get("fuse_w_fine", 0.35)),
        "fuse_w_knn": float(c4.get("fuse_w_knn", 1.0)),
        # ---- D-39 CLIP 零样本通道（开放词表：补训练池里没有的物体，如不锈钢盆）----
        # 关闭时行为与 D-37 完全一致；开启后作为第 4 条证据参与加权几何平均。
        "clip_enabled": bool(c4.get("clip_enabled", False)),
        "clip_weights": str(c4.get("clip_weights") or "artifacts/clip/ViT-B-32.pt"),
        "clip_bias": str(c4.get("clip_bias") or ""),
        "clip_device": str(c4.get("clip_device") or "cpu"),
        "clip_topk": int(c4.get("clip_topk") or 3),
        # 词表贴近度门：CLIP 与全词表的最大余弦低于它 -> 「词表里没有这个东西」-> 转人工
        "clip_novelty_cos": float(c4.get("clip_novelty_cos", 0.0)),
        # D-40 多视图：逗号分隔的视图名（center/full/wide，可加 _flip）；空 = 官方单视图
        "clip_views": str(c4.get("clip_views") or ""),
        "fuse_w_clip": float(c4.get("fuse_w_clip", 0.0)),
        # ---- D-45 CLIP-embedding kNN bank (retrieval side of the open vocabulary).
        # Views must match the bank build (tools/clip_bank.py), NOT necessarily
        # clip_views: the bank stores vectors encoded with its own view set.
        "clip_knn_enabled": bool(c4.get("clip_knn_enabled", False)),
        "clip_knn_bank": str(c4.get("clip_knn_bank")
                             or "artifacts/clip/bank_clip_live.npz"),
        "clip_knn_k": int(c4.get("clip_knn_k") or 20),
        "clip_knn_beta": float(c4.get("clip_knn_beta", 20.0)),
        "clip_knn_bias": str(c4.get("clip_knn_bias") or ""),
        "clip_knn_views": str(c4.get("clip_knn_views") or ""),
        "fuse_w_clipknn": float(c4.get("fuse_w_clipknn", 0.0)),
        # ---- 自动增量版本指针（docs/52）：current.json + canary 分流 ----
        # 默认关闭；configs/app_lite.yaml 显式开启后，服务端才消费该指针。
        "auto_model": auto_model,
    }
    for key in ("tau_conf", "memory_accept_cos", "memory_hint_cos", "memory_margin",
                "memory_override_cos", "detector_conf", "detector_iou"):
        if not (0.0 <= classifier4[key] <= 1.0):
            raise ConfigError(f"classifier4.{key} 必须在 [0,1]，得到 {classifier4[key]!r}")
    # 余弦相似度取值域是 [-1, 1]，不能套用上面 [0,1] 的检查
    if not (-1.0 <= classifier4["memory_novelty_cos"] <= 1.0):
        raise ConfigError(f"classifier4.memory_novelty_cos 必须在 [-1,1]，"
                          f"得到 {classifier4['memory_novelty_cos']!r}")
    if not (-1.0 <= classifier4["clip_novelty_cos"] <= 1.0):
        raise ConfigError(f"classifier4.clip_novelty_cos 必须在 [-1,1]，"
                          f"得到 {classifier4['clip_novelty_cos']!r}")
    if classifier4["clip_topk"] <= 0:
        raise ConfigError(f"classifier4.clip_topk 必须 > 0，得到 {classifier4['clip_topk']!r}")
    if classifier4["tau_entropy"] <= 0.0:
        raise ConfigError(f"classifier4.tau_entropy 必须 > 0，得到 {classifier4['tau_entropy']!r}")
    if classifier4["image_size"] <= 0:
        raise ConfigError(f"classifier4.image_size 必须 > 0，得到 {classifier4['image_size']!r}")
    if classifier4["fine_topk"] <= 0:
        raise ConfigError(f"classifier4.fine_topk 必须 > 0，得到 {classifier4['fine_topk']!r}")
    if classifier4["detector_max_items"] <= 0:
        raise ConfigError(
            f"classifier4.detect_max_items 必须 > 0，得到 {classifier4['detector_max_items']!r}")
    if classifier4["detector_image_size"] <= 0:
        raise ConfigError(
            f"classifier4.detect_image_size 必须 > 0，得到 {classifier4['detector_image_size']!r}")
    if classifier4["embed_dim"] <= 0:
        raise ConfigError(f"classifier4.embed_dim 必须 > 0，得到 {classifier4['embed_dim']!r}")
    if classifier4["knn_mode"] not in ("vote", "balanced", "centroid"):
        raise ConfigError(
            f"classifier4.knn_mode 必须是 vote/balanced/centroid，得到 {classifier4['knn_mode']!r}")
    for key in ("knn_k", "knn_per_class", "knn_pool"):
        if classifier4[key] <= 0:
            raise ConfigError(f"classifier4.{key} 必须 > 0，得到 {classifier4[key]!r}")
    for key in ("fuse_w_coarse", "fuse_w_fine", "fuse_w_knn", "fuse_w_clip",
                "fuse_w_clipknn"):
        if classifier4[key] < 0.0:
            raise ConfigError(f"classifier4.{key} 必须 >= 0，得到 {classifier4[key]!r}")
    if (classifier4["fuse_w_coarse"] + classifier4["fuse_w_fine"]
            + classifier4["fuse_w_knn"] + classifier4["fuse_w_clip"]
            + classifier4["fuse_w_clipknn"]) <= 0.0:
        raise ConfigError("classifier4 的 fuse_w_* 不能全为 0")
    for key in ("clip_knn_k",):
        if classifier4[key] <= 0:
            raise ConfigError(f"classifier4.{key} 必须 > 0，得到 {classifier4[key]!r}")
    if classifier4["clip_knn_beta"] <= 0.0:
        raise ConfigError(f"classifier4.clip_knn_beta 必须 > 0，"
                          f"得到 {classifier4['clip_knn_beta']!r}")
    _allowed_views = {"center", "full", "wide",
                      "center_flip", "full_flip", "wide_flip"}
    for _v in [x.strip() for x in classifier4["clip_views"].split(",") if x.strip()]:
        if _v not in _allowed_views:
            raise ConfigError(f"classifier4.clip_views 含未知视图 {_v!r}；"
                              f"允许：{sorted(_allowed_views)}")
    for _v in [x.strip() for x in classifier4["clip_knn_views"].split(",") if x.strip()]:
        if _v not in _allowed_views:
            raise ConfigError(f"classifier4.clip_knn_views 含未知视图 {_v!r}；"
                              f"允许：{sorted(_allowed_views)}")
    if classifier4["clip_enabled"] and classifier4["clip_device"] not in ("cpu", "cuda"):
        raise ConfigError(f"classifier4.clip_device 必须是 cpu/cuda，"
                          f"得到 {classifier4['clip_device']!r}")

    return {
        "model": {"method": method, "run_id": run_id, "onnx_path": onnx_path,
                  "backbone": backbone, "image_size": image_size, "preprocess": preprocess},
        "temperature": {"ts_setting": ts_setting, "file": temp_file},
        "deferral": {"threshold": float(threshold),
                     "entropy_threshold": float(entropy_threshold),
                     "estimated_review_rate_pct": None if rate is None else float(rate),
                     "work_point_note": str(defer.get("work_point_note") or "")},
        "server": {"host": host, "port": int(port), "max_content_mb": float(max_mb),
                   "cors_origins": list(cors_origins)},
        "classifier4": classifier4,
    }


def canary_bucket(sha1: str) -> int:
    """sha1 前 8 位十六进制 -> [0, 999] 整数桶（确定性，跨进程/跨请求稳定）。

    非法/空 sha1 返回 ``CANARY_BUCKETS``（1000），保证任何 share < 1 都落回基线。
    """
    s = str(sha1 or "").strip().lower()
    try:
        return int(s[:8], 16) % CANARY_BUCKETS
    except (TypeError, ValueError):
        return CANARY_BUCKETS


def disable_canary_pointer(current_json: str, reason: str, *,
                           expected_version: str | None = None) -> dict:
    """把 current.json 的 canary_share 原子置 0，并写入回退审计字段。

    仅修改版本指针的 canary 路由比例，不删除任何权重；服务重启后仍保持基线。
    指针缺失/损坏或版本已变化时抛错，由调用方决定是否只做进程内回退。
    """
    path = project_path(current_json)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("current.json 必须是 JSON 对象")
    if expected_version and str(payload.get("version") or "") != str(expected_version):
        raise ValueError("current.json 版本已变化，拒绝覆盖新指针")
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["canary_share"] = 0.0
    payload["rollback"] = {"at": at, "reason": str(reason), "automatic": True}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    return payload


def auto_model_state(c4cfg: dict) -> dict:
    """解析 ``classifier4.auto_model`` 与 current.json，返回 JSON 安全的健康状态。

    绝不抛错：指针缺失/损坏/字段非法都只体现在 ``status`` / ``error`` 上，
    服务继续以基线模型正常对外（docs/52 的「指针永远可回退」口径）。
    """
    auto = c4cfg.get("auto_model") if isinstance(c4cfg, dict) else None
    auto = auto if isinstance(auto, dict) else {}
    state = {
        "enabled": bool(auto.get("enabled", False)),
        "canary_enabled": bool(auto.get("canary", True)),
        "current_json": str(auto.get("current_json") or AUTO_CURRENT_JSON),
        "status": "disabled",
        "version": None,
        "onnx": None,
        "onnx_path": None,
        "onnx_exists": False,
        "canary_share": 0.0,
        "since": None,
        "previous": None,
        "rollback": None,
        "error": None,
    }
    if not state["enabled"]:
        return state
    path = project_path(state["current_json"])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        state["status"] = "missing"
        return state
    except (OSError, ValueError) as exc:
        state["status"] = "corrupt"
        state["error"] = f"{type(exc).__name__}: {exc}"
        return state
    if not isinstance(payload, dict):
        state["status"] = "corrupt"
        state["error"] = "current.json 必须是 JSON 对象"
        return state
    onnx = str(payload.get("onnx") or "").strip()
    if not onnx:
        state["status"] = "corrupt"
        state["error"] = "current.json 缺少 onnx 字段"
        return state
    raw_share = payload.get("canary_share")
    try:
        share = float(raw_share) if raw_share is not None else 0.0
    except (TypeError, ValueError):
        share = 0.0
        state["error"] = f"canary_share 非法（{raw_share!r}），按 0 处理"
    if not math.isfinite(share):
        share = 0.0
        state["error"] = "canary_share 非有限数，按 0 处理"
    share = min(1.0, max(0.0, share))
    onnx_path = project_path(onnx)
    exists = onnx_path.is_file()
    state.update({
        "status": "ready" if exists else "missing_onnx",
        "version": str(payload.get("version") or "").strip() or None,
        "onnx": onnx,
        "onnx_path": str(onnx_path),
        "onnx_exists": exists,
        "canary_share": share,
        "since": payload.get("since"),
        "previous": payload.get("previous"),
        "rollback": payload.get("rollback"),
    })
    if not exists and state["error"] is None:
        state["error"] = f"current.json 指向的 ONNX 不存在：{onnx_path}"
    return state


def _should_route_auto(state: dict, sha1: str) -> bool:
    """canary 分流判定：share<=0 恒基线；share>=1 恒 auto；其余按 sha1 整数桶。"""
    if not state or not state.get("enabled") or not state.get("canary_enabled"):
        return False
    if state.get("status") != "ready":
        return False
    share = float(state.get("canary_share") or 0.0)
    if share <= 0.0:
        return False
    if share >= 1.0:
        return True
    return canary_bucket(sha1) < share * CANARY_BUCKETS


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
        self.temperature_fit: dict | None = None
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
            # 仅供研究面板标注口径：尽力读取离线拟合 T，不参与部署推理（契约 P2/P4）
            self.temperature_fit = self._peek_fitted_temperature()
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

    def _peek_fitted_temperature(self) -> dict | None:
        """尽力读取该 run 的离线拟合温度，仅供研究面板标注口径；缺失返回 None。

        服务口径由 ``temperature.ts_setting`` 决定（当前为 ``none`` → T=1.0，即不施加
        温度校准）；本方法不参与任何推理，只把论文分析层实际拟合出的 T 如实呈现出来
        （契约 P2/P4：T 仅在分析层施加、不写回 npz）。优先取 ``src``（源域验证集标定，
        非 oracle）；``tgt_oracle`` 使用目标域标签，只作上限分析，不作为部署口径。
        """
        path = project_path(f"artifacts/temperatures/{self.cfg['model']['run_id']}.json")
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            return None
        members = payload.get("members") or []
        member = members[0] if (members and isinstance(members[0], dict)) else {}
        fits: dict[str, float] = {}
        for key, value in member.items():
            if not isinstance(key, str) or not key.startswith("T_"):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number) and number > 0.0:
                fits[key[2:]] = number
        if not fits:
            return None
        primary = "src" if "src" in fits else sorted(fits)[0]
        return {"source": str(path), "primary": primary, "T": fits[primary],
                "settings": fits}

    def _calibration_variants(self, logits: np.ndarray) -> dict | None:
        """按离线拟合温度算出的校准概率，供研究面板做三态对比；无拟合文件返回 None。

        与 ``calibrated_probs``（服务口径，由 ts_setting 决定）分列：本方法只反映论文
        分析层拟合出的 T（契约 P2/P4：T 仅在分析层施加、不写回 npz）。概率一律走唯一
        出口 ``to_probs``（契约 P5）；温度 > 1 会把分布压平，即削弱过度自信。
        """
        settings = (self.temperature_fit or {}).get("settings") or {}
        if not settings:
            return None
        variants: dict[str, dict] = {}
        for setting, value in settings.items():
            try:
                T = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(T) or T <= 0.0:
                continue
            probs = to_probs(logits, T)
            variants[str(setting)] = {
                "T": T,
                "probs": {CLASS_NAMES[i]: round(float(probs[i]), 6)
                          for i in range(len(CLASS_NAMES))},
            }
        return variants or None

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

    def research_probs(self, image_bytes: bytes) -> dict | None:
        """六类研究线的概率画像（/classify 的 research6 字段）；未装载返回 None。

        本方法**不影响 /predict 的任何行为**（独立前向，独立返回体）。
        """
        if not self.loaded:
            return None
        model_cfg = self.cfg["model"]
        img = decode_image(image_bytes)
        x = preprocess_image(img, model_cfg["image_size"])
        logits = self._run_logits(x)[0]
        p_raw = to_probs(logits)
        p_cal = to_probs(logits, self.T)
        cls = int(np.argmax(p_raw))
        defer_cfg = self.cfg["deferral"]
        conf_cal = float(p_cal[cls])
        entropy_value = float(predictive_entropy(p_cal[None, :])[0])
        if entropy_value > defer_cfg["entropy_threshold"]:
            decision, reason = "defer", "out_of_distribution"
        elif conf_cal < defer_cfg["threshold"]:
            decision, reason = "defer", "calibrated_confidence_below_threshold"
        else:
            decision, reason = "accept", None
        return {
            "run_id": model_cfg["run_id"], "method": model_cfg["method"],
            "raw_top1": {"class_id": cls, "class_name": CLASS_NAMES[cls],
                         "confidence_raw": round(float(p_raw[cls]), 6)},
            "classes": list(CLASS_NAMES),
            "raw_probs": {CLASS_NAMES[i]: round(float(p_raw[i]), 6)
                          for i in range(len(CLASS_NAMES))},
            "calibrated_probs": {CLASS_NAMES[i]: round(float(p_cal[i]), 6)
                                 for i in range(len(CLASS_NAMES))},
            "calibration_variants": self._calibration_variants(logits),
            "confidence_calibrated": round(float(p_cal[cls]), 6),
            "entropy": round(entropy_value, 6),
            "tau_conf": float(defer_cfg["threshold"]),
            "tau_ent": float(defer_cfg["entropy_threshold"]),
            "decision": decision,
            "decision_reason": reason,
            "T": self.T,
            "temperature_fit": dict(self.temperature_fit) if self.temperature_fit else None,
            "note": "六类研究线（TrashNet）结果，仅作研究面板对照，不参与四分类决策。",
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
            "temperature_fit": self.temperature_fit,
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
    pin_thread_env()   # D-53：务必早于任何 torch/onnxruntime import
    from flask import Flask, jsonify, request, send_file, send_from_directory
    from werkzeug.exceptions import HTTPException

    app = Flask(__name__, static_folder=None)
    max_bytes = int(cfg["server"]["max_content_mb"] * 1024 * 1024)
    app.config["MAX_CONTENT_LENGTH"] = max_bytes

    # D-55：CORS 白名单（仅在 Origin 命中时回应跨域头；不碰任何已有端点语义）
    _allowed = set(cfg["server"].get("cors_origins") or [])

    @app.after_request
    def _cors(resp):
        _o = request.headers.get("Origin")
        if _o and _o in _allowed:
            resp.headers["Access-Control-Allow-Origin"] = _o
            resp.headers["Vary"] = "Origin"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, ngrok-skip-browser-warning"
            resp.headers["Access-Control-Max-Age"] = "600"
        return resp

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
            store4 = ReviewStore(c4cfg.get("review_dir") or "artifacts/review",
                                 embed_dim=int(c4cfg.get("embed_dim") or 1536))
            service4 = Classifier4Service(c4cfg, store4, preprocess_image, decode_image)
            service4_error = service4.load_error
        except Exception as exc:                                # noqa: BLE001
            service4_error = f"{type(exc).__name__}: {exc}"
            store4 = None
            service4 = None
    app.extensions["wood_store4"] = store4
    app.extensions["wood_service4"] = service4
    app.extensions["wood_service4_error"] = service4_error

    # ---------- 自动增量版本指针（docs/52）：current.json -> canary 分流 ----------
    # 指针缺失/损坏只让 auto_model.status 变成 missing/corrupt，不影响基线服务。
    auto_state = auto_model_state(c4cfg)
    app.extensions["wood_auto_model"] = auto_state
    canary_monitor = CanaryMonitor((c4cfg.get("auto_model") or {}).get("monitor") or {})
    app.extensions["wood_canary_monitor"] = canary_monitor
    _auto_lock = threading.Lock()
    _auto_slot = {"attempted": False, "service": None, "error": None}

    def _auto_health() -> dict:
        out = dict(auto_state)
        out["canary_monitor"] = canary_monitor.snapshot()
        return out

    def _get_auto_service():
        """惰性构建 current.json 指向的第二份 Classifier4Service（同一 cfg/审核库）。

        只在 canary 命中时调用；构建/装载失败只记一条 warning 并永久回落基线，
        避免每个请求都重试（一次失败 = 该进程内 canary 关闭）。
        """
        if (not auto_state.get("enabled") or auto_state.get("status") != "ready"
                or store4 is None):
            return None
        with _auto_lock:
            if not _auto_slot["attempted"]:
                _auto_slot["attempted"] = True
                acfg = dict(c4cfg)
                acfg["onnx_path"] = auto_state["onnx_path"]
                acfg["run_id"] = auto_state.get("version") or ""
                try:
                    svc = Classifier4Service(acfg, store4, preprocess_image,
                                             decode_image)
                    err = getattr(svc, "load_error", None)
                    if err is None and not getattr(svc, "loaded", False):
                        err = "auto 模型未装载"
                    if err is not None:
                        _auto_slot["error"] = err
                        logger.log("auto_model_load_failed", level="warning",
                                   version=auto_state.get("version"),
                                   onnx=auto_state.get("onnx_path"), msg=str(err))
                    else:
                        _auto_slot["service"] = svc
                except Exception as exc:                        # noqa: BLE001
                    _auto_slot["error"] = f"{type(exc).__name__}: {exc}"
                    logger.log("auto_model_load_failed", level="warning",
                               version=auto_state.get("version"),
                               onnx=auto_state.get("onnx_path"),
                               msg=_auto_slot["error"])
            return _auto_slot["service"]

    def _observe_canary(model_source: str, state: str, *,
                        latency_ms=None, error: str | None = None) -> None:
        """记录一次真实结果；首次异常自动回退到基线并持久化 canary_share=0。"""
        try:
            event = canary_monitor.record(model_source, state,
                                          latency_ms=latency_ms, error=error)
            if event is None or auto_state.get("status") == "rolled_back":
                return
            rollback = event.get("rollback") or {}
            reasons = rollback.get("reasons") or ["canary monitor triggered"]
            old_share = float(auto_state.get("canary_share") or 0.0)
            auto_state.update({
                "status": "rolled_back",
                "canary_share": 0.0,
                "rolled_back_from_share": old_share,
                "rolled_back_at": rollback.get("at"),
                "rollback_reason": "; ".join(str(r) for r in reasons),
            })
            persisted = False
            try:
                disable_canary_pointer(auto_state["current_json"], auto_state["rollback_reason"],
                                       expected_version=auto_state.get("version"))
                persisted = True
            except Exception as exc:                            # noqa: BLE001
                logger.log("canary_rollback_persist_failed", level="warning",
                           version=auto_state.get("version"),
                           msg=f"{type(exc).__name__}: {exc}")
            logger.log("auto_model_rollback", level="warning",
                       version=auto_state.get("version"),
                       reason=auto_state["rollback_reason"],
                       persisted=persisted,
                       metrics=rollback.get("metrics_at_trigger"))
        except Exception as exc:                                # noqa: BLE001
            logger.log("canary_monitor_failed", level="warning",
                       msg=f"{type(exc).__name__}: {exc}")

    # ---------- T2 教师兜底（docs\51 §13 三级决策；配置 classifier4.cascade） ----------
    cascade4 = None
    try:
        from app.cascade import CascadeRouter

        cascade4 = CascadeRouter(c4cfg.get("cascade") or {})
    except Exception:                                           # noqa: BLE001
        cascade4 = None
    app.extensions["wood_cascade4"] = cascade4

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
        # 自动增量版本指针（docs/52）：只读快照，指针缺失/损坏不改变 /healthz 的 200
        body["auto_model"] = _auto_health()
        # D-53：线程泄漏会先在这里暴露，而不是等到进程因 commit 上限崩掉
        body["threads"] = thread_report()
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

    @app.get("/community")
    def community():
        """社区投放引导页：与分拣线共用 /classify，只展示投放建议，不下发分拣动作。"""
        if (web2_dir / "community.html").is_file():
            return send_from_directory(web2_dir, "community.html")
        return jsonify({"note": "社区版未部署（app/web2/community.html 缺失）"}), 404

    feedback_path = ((cfg.get("feedback") or {}).get("path")
                     or os.environ.get("WOOD_FEEDBACK_FILE") or None)
    feedback_store = FeedbackStore(feedback_path)
    app.extensions["wood_feedback_store"] = feedback_store

    @app.get("/feedback")
    def feedback_page():
        if (web2_dir / "feedback.html").is_file():
            return send_from_directory(web2_dir, "feedback.html")
        return jsonify({"note": "反馈页未部署"}), 404

    @app.post("/feedback/submit")
    def feedback_submit():
        payload = request.get_json(silent=True) or request.form.to_dict() or {}
        try:
            rec = feedback_store.add(name=payload.get("name"), role=payload.get("role"),
                                     rating=payload.get("rating"), message=payload.get("message"),
                                     contact=payload.get("contact"))
        except FeedbackError as exc:
            return _error("invalid_feedback", str(exc), 400, _rid())
        return jsonify({"ok": True, "id": rec["id"], "created_at": rec["created_at"]})

    @app.get("/feedback/list")
    def feedback_list():
        try:
            limit = max(1, min(int(request.args.get("limit", 200)), 1000))
        except ValueError:
            limit = 200
        items = feedback_store.list(limit=limit)
        return jsonify({"count": len(items), "items": items})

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
            body = submit_inference(service.predict_one, data)
        except InferenceTimeout as exc:
            return _error("inference_timeout", str(exc), 504, rid)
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
                body = submit_inference(service.predict_one, data)
            except InferenceTimeout as exc:
                return _error("inference_timeout", f"第 {i} 张：{exc}", 504, rid)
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
        """接受 0..3、recyclable/hazardous/kitchen/residual（+别名 other）或中英文名。

        非法返回 None。canonical 第 4 类 = residual（Lead 裁决）；other 仅作输入别名。
        """
        try:
            return taxonomy4.coarse4_index(value)
        except Exception:                                           # noqa: BLE001
            from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH
            if value is None or isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value if 0 <= value < len(CATEGORY_KEYS) else None
            s = str(value).strip()
            if s in CATEGORY_KEYS:
                return CATEGORY_KEYS.index(s)
            if s == "other":
                return 3
            for i, key in enumerate(CATEGORY_KEYS):
                if s == CATEGORY_ZH[key]:
                    return i
            return None

    def _parse_fine4(value):
        """细类：接受 code（shoes）、中文名或数字索引；空/未知原样保留字符串。"""
        if value is None:
            return None
        s = str(value).strip()
        if not s:
            return None
        if s.isdigit():
            codes = taxonomy4.fine_codes()
            i = int(s)
            return codes[i] if 0 <= i < len(codes) else s
        for row in taxonomy4.fine_space():
            if s == row["code"] or s == row["label_zh"]:
                return row["code"]
        return s

    @app.post("/classify")
    def classify4():
        rid = _rid()
        scene = (request.form.get("scene") or request.args.get("scene") or "line").strip().lower()
        if scene not in ("community", "line"):
            scene = "line"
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
        # ---- 自动增量 canary（docs/52）：整数桶由图片 sha1 决定，跨请求稳定 ----
        # 桶 = int(sha1[:8], 16) % 1000；body 里的 sha1 就是 sha1_16(图片字节)，
        # 所以分流结果与分类器无关、同图必同桶（可复现，便于审计/对账）。
        sha1 = sha1_16(data)
        model_source = "baseline"
        canary_svc = _get_auto_service() if _should_route_auto(auto_state, sha1) else None
        if canary_svc is not None:
            model_source = f"auto:{auto_state.get('version') or 'unknown'}"
        try:
            if canary_svc is not None:
                body = submit_inference(canary_svc.classify, data)
            else:
                body = submit_inference(service4.classify, data)
        except InferenceTimeout as exc:
            _observe_canary(model_source, "unknown", error="inference_timeout")
            return _error("inference_timeout", str(exc), 504, rid)
        except ImageError as exc:
            logger.log("classify_failed", level="warning", request_id=rid, code="invalid_image",
                       msg=str(exc))
            return _error("invalid_image", str(exc), 400, rid)
        except Classifier4NotLoaded as exc:
            return _error("classifier_not_loaded", str(exc), 422, rid)
        # ---- 契约 v2：注入六类研究线结果（失败 -> null，不影响四分类结论） ----
        if service.loaded and (cfg.get("classifier4") or {}).get("research6", True):
            try:
                body["research6"] = submit_inference(service.research_probs, data)
            except Exception as exc:                                # noqa: BLE001
                body["research6"] = None
                body.setdefault("fallback_detail", {})["research6_error"] = (
                    f"{type(exc).__name__}: {exc}")
        # ---- T2 教师兜底：只处理 T1 不确定样本；任何异常都不影响主结论 ----
        if cascade4 is not None:
            try:
                body = cascade4.apply(body, data)
            except Exception as exc:                            # noqa: BLE001
                body["cascade"] = {"enabled": False,
                                   "error": f"{type(exc).__name__}: {exc}"}
        _observe_canary(model_source, (body.get("decision") or {}).get("state") or "unknown",
                        latency_ms=(body.get("timing") or {}).get("total_ms"))
        # 分拣线指令：把“结论/不确定”翻译成 sort / temp_zone（异常不影响主结论）
        try:
            body["dispatch"] = pipeline.dispatch(body)
        except Exception as exc:                                # noqa: BLE001
            body["dispatch"] = {"action": "temp_zone", "sort_target": "temp_zone",
                                "label_zh": "临时分类区", "temp_zone": True,
                                "error": f"{type(exc).__name__}: {exc}"}
        out = {"request_id": rid, "model_source": model_source,
               "scene": {"mode": scene,
                         "audience": "resident" if scene == "community" else "operator"},
               **body}
        logger.log("classify", request_id=rid, sha1=body["sha1"],
                   model_source=model_source,
                   state=body["decision"]["state"],
                   category_zh=body["prediction"]["category_zh"],
                   conf=body["prediction"]["confidence"],
                   n_items=body.get("n_items"),
                   fallback=body.get("fallback"),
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
        # 契约 v2 用 coarse4（同时兼容历史的 category_id / category）
        raw_cat = payload.get("coarse4", payload.get("category_id", payload.get("category")))
        cat = _parse_category4(raw_cat)
        if cat is None:
            return _error("invalid_review",
                          "coarse4 必须是 0..3 / recyclable|hazardous|kitchen|residual"
                          "（other 为别名）/ 中文类名",
                          400, rid)
        dets = payload.get("detections")
        if dets is not None and not isinstance(dets, list):
            return _error("invalid_review", "detections 必须是数组", 400, rid)
        try:
            res = submit_inference(
                store4.submit_review, sha1, cat,
                human_fine=_parse_fine4(payload.get("fine")),
                note=payload.get("note"), reviewer=payload.get("reviewer"),
                detections=dets, decision=payload.get("decision"))
        except ReviewStoreError as exc:
            return _error("invalid_review", str(exc), 400, rid)
        res.update({
            "ok": True, "schema_version": SCHEMA4_CONTRACT_VERSION, "request_id": rid,
            "record_id": res.get("record_id", sha1), "created": bool(res.get("created")),
            "prototypes_rebuilt": bool(res.get("prototypes_rebuilt")),
            "n_prototypes": int(res.get("n_prototypes") or 0),
            "coarse4": taxonomy4.coarse4_code(cat),
            "stats": store4.stats(),
        })
        logger.log("review", request_id=rid, sha1=sha1, coarse4=taxonomy4.coarse4_code(cat),
                   action=res["action"], created=res["created"])
        return jsonify(res)

    @app.get("/review/queue")
    def review_queue():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        status = (request.args.get("status") or "").strip() or None
        # 契约 v2：pending|confirmed（历史 reviewed 仍接受）；invalid -> 400
        try:
            norm_status = store4.normalize_status(status)
        except ReviewStoreError as exc:
            return _error("invalid_request", str(exc), 400, rid)
        try:
            limit = int(request.args.get("limit", 50))
        except ValueError:
            return _error("invalid_request", "limit 必须是整数", 400, rid)
        limit = max(1, min(limit, 200))
        category = (request.args.get("category") or "").strip() or None
        try:
            store4.normalize_category(category)
        except ReviewStoreError as exc:
            return _error("invalid_request", str(exc), 400, rid)
        rows = store4.queue_filtered(status=norm_status, limit=limit, category=category)
        total = store4.queue_total(norm_status, category=category)
        counts = store4.queue_category_counts(norm_status)
        items = []
        from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH
        for r in rows:
            item = dict(r)
            try:
                item["topk"] = json.loads(r["topk"]) if r.get("topk") else None
            except Exception:                                   # noqa: BLE001
                item["topk"] = None
            item["image_url"] = f"/review/image/{r['sha1']}"
            for field, idx_key in (("predicted_category", "predicted_category_zh"),
                                   ("human_category", "human_category_zh")):
                v = r.get(field)
                item[idx_key] = CATEGORY_ZH[CATEGORY_KEYS[v]] if v is not None else None
            # ---- 契约 v2 字段名（与历史字段并存） ----
            item["model_coarse4"] = taxonomy4.coarse4_code(r.get("predicted_category"))
            item["model_coarse4_zh"] = taxonomy4.coarse4_info(
                item["model_coarse4"])["label_zh"] if item["model_coarse4"] else None
            item["model_fine"] = r.get("predicted_fine")
            item["human_coarse4"] = taxonomy4.coarse4_code(r.get("human_category"))
            item["human_coarse4_zh"] = item["human_category_zh"]
            item["human_fine"] = r.get("human_fine")
            item["decision"] = r.get("decision")
            item["image_sha1"] = r["sha1"]
            try:
                item["detections"] = (json.loads(r["detections"])
                                      if r.get("detections") else None)
            except Exception:                                   # noqa: BLE001
                item["detections"] = None
            items.append(item)
        return jsonify({"schema_version": SCHEMA4_CONTRACT_VERSION, "request_id": rid,
                        "count": len(items), "total": total, "items": items,
                        "category": category or "all", "category_counts": counts})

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

    @app.get("/demo/sample/<cls>")
    def demo_sample(cls):
        """演示用示例图：分拣线四类各一张（取训练池首张）+ 合成噪声图（触发临时区）。"""
        from flask import send_file

        rid = _rid()
        if cls == "noise":
            import io as _io

            from PIL import Image as _Image

            rng = np.random.default_rng(0)
            buf = _io.BytesIO()
            _Image.fromarray(rng.integers(0, 256, (600, 600, 3), dtype=np.uint8)).save(buf, format="PNG")
            buf.seek(0)
            return send_file(buf, mimetype="image/png", download_name="noise.png")
        mapping = {
            "paper": "data4/raw/garbage12/paper",
            "battery": "data4/raw/garbage12/battery",
            "biological": "data4/raw/garbage12/biological",
            "shoes": "data4/raw/garbage12/shoes",
        }
        if cls not in mapping:
            return _error("invalid_request", "未知示例类别", 400, rid)
        root_dir = Path(__file__).resolve().parent.parent
        files = sorted(p for p in (root_dir / mapping[cls]).rglob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        if not files:
            return _error("not_found", "示例图缺失", 404, rid)
        return send_file(str(files[0]))

    @app.get("/review/temp_zone")
    def temp_zone_list():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        try:
            limit = int(request.args.get("limit", 50))
        except ValueError:
            return _error("invalid_request", "limit 必须是整数", 400, rid)
        limit = max(1, min(limit, 200))
        rows = store4.queue(status="pending", limit=limit)
        items = [{"sha1": r["sha1"], "image_url": f"/review/image/{r['sha1']}",
                  "predicted_category": r.get("predicted_category"),
                  "created_at": r.get("created_at")} for r in rows]
        return jsonify({"request_id": rid, "n": len(items),
                        "total": store4.queue_total("pending"), "items": items})

    @app.get("/review/temp_zone.csv")
    def temp_zone_csv():
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, _rid())
        import csv as _csv
        import io as _io

        from flask import Response

        rows = store4.queue(status="pending", limit=10000)
        buf = _io.StringIO()
        buf.write("\ufeff")
        w = _csv.writer(buf)
        w.writerow(["sha1", "image_url", "predicted_category", "created_at"])
        for r in rows:
            w.writerow([r["sha1"], f"/review/image/{r['sha1']}",
                        r.get("predicted_category"), r.get("created_at")])
        return Response(buf.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition":
                                 "attachment; filename=temp_zone.csv"})

    @app.get("/review/stats")
    def review_stats():
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        st = store4.stats()
        out = {"schema_version": SCHEMA4_CONTRACT_VERSION, "request_id": rid, "stats": st}
        # 契约 v2：同名指标同时提到顶层（UI 两种读法都可用）
        for key in ("n_total", "n_confirmed", "n_pending", "defer_rate", "memory_hit_rate",
                    "recovered_accuracy", "by_coarse4", "by_fine", "n_prototypes"):
            out[key] = st.get(key)
        # 4x4 混淆矩阵（行 = 模型预测 coarse4，列 = 人工确认 coarse4，
        # 顺序 [recyclable, hazardous, kitchen, residual]，仅统计已确认记录，空则全 0）
        out["confusion"] = st.get("confusion") or [[0] * 4 for _ in range(4)]
        out["confusion_labels"] = st.get("confusion_labels") or [
            "recyclable", "hazardous", "kitchen", "residual"]
        # D-17：原型记忆阈值必须可见（判定 accept_memory 的三个门槛）
        c4cfg = cfg.get("classifier4") or {}
        out["memory_thresholds"] = {
            "memory_accept_cos": float(c4cfg.get("memory_accept_cos", 0.90)),
            "memory_margin": float(c4cfg.get("memory_margin", 0.02)),
            "memory_hint_cos": float(c4cfg.get("memory_hint_cos", 0.95)),
            # D-28：新颖度门（kNN 库 top-1 余弦），0 或负值表示关闭
            "memory_novelty_cos": float(c4cfg.get("memory_novelty_cos", 0.0)),
            "novelty_enabled": bool(float(c4cfg.get("memory_novelty_cos", 0.0) or 0.0) > 0.0),
            "rule": "accept_memory 需 cos1 >= memory_accept_cos 且 (cos1 - cos2) >= memory_margin",
            "single_prototype": "原型库只有 1 条时 margin=null，沿用 cos1 >= memory_accept_cos",
        }
        out["memory_accept_cos"] = out["memory_thresholds"]["memory_accept_cos"]
        out["memory_margin"] = out["memory_thresholds"]["memory_margin"]
        return jsonify(out)

    @app.get("/review/export")
    def review_export():
        """已确认纠正样本导出（再训练输入）。契约 v2：format=jsonl -> text/plain JSONL。"""
        rid = _rid()
        if store4 is None:
            return _error("classifier_not_loaded", service4_error or "审核库未启用", 422, rid)
        fmt = (request.args.get("format") or "jsonl").strip().lower()
        if fmt != "jsonl":
            return _error("invalid_request", "format 仅支持 jsonl（导出即为 JSONL）", 400, rid)
        status = request.args.get("status") or "reviewed"
        try:
            text = store4.export_jsonl(status=status)
        except ReviewStoreError as exc:
            return _error("invalid_request", str(exc), 400, rid)
        # 落一份快照到 review_dir/exports（持久、可追溯；可用 classifier4.export_dir 覆盖）
        snapshot = None
        try:
            base = (cfg.get("classifier4") or {}).get("export_dir") or ""
            out_dir = project_path(base) if base else (Path(store4.root) / "exports")
            out_dir.mkdir(parents=True, exist_ok=True)
            snapshot = out_dir / "review_corrections.jsonl"
            snapshot.write_text(text, encoding="utf-8")
        except Exception as exc:                                    # noqa: BLE001
            snapshot = None
            logger.log("review_export_snapshot_failed", level="warning", request_id=rid,
                       msg=f"{type(exc).__name__}: {exc}")
        resp = app.response_class(text, mimetype="text/plain")
        resp.headers["Content-Disposition"] = 'attachment; filename="review_corrections.jsonl"'
        if snapshot is not None:
            resp.headers["X-Export-Path"] = str(snapshot)
        logger.log("review_export", request_id=rid, n_lines=text.count(chr(10)),
                   path=(str(snapshot) if snapshot else None))
        return resp

    @app.get("/classifier_card")
    def classifier_card():
        rid = _rid()
        if service4 is None:
            return _error("classifier_not_loaded", service4_error or "四分类服务未启用", 422, rid)
        card = service4.card()
        card = dict(card) if isinstance(card, dict) else {"card": card}
        # 自动增量版本指针（docs/52）：模型卡与 /healthz 用同一份快照
        card["auto_model"] = _auto_health()
        return jsonify(card)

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

    install_auth(app)
    return app, service


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M10 原型推理服务（契约 §7）")
    ap.add_argument("--config", default="configs/app.yaml")
    ap.add_argument("--host", default=None, help="覆盖 configs/app.yaml 的 server.host")
    ap.add_argument("--port", type=int, default=None, help="覆盖 server.port")
    ap.add_argument("--check", action="store_true", help="只做配置与装载自检，不起服务")
    args = ap.parse_args(argv)
    pin_thread_env()       # D-53：进程级固定 OMP/BLAS 线程行为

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
                  "classifier4_error": service4_error,
                  "contract_schema_version": SCHEMA4_CONTRACT_VERSION,
                  "fine_head_loaded": bool(service4 and service4.fine.loaded),
                  "fine_head_error": (service4.fine.load_error if service4 else None),
                  "detector_loaded": bool(service4 and service4.detector.loaded),
                  "detector_error": (service4.detector.load_error if service4 else None),
                  "taxonomy_source": taxonomy4.source()}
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
