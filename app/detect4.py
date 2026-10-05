"""app.detect4 - 多目标检测（可选检测器 + 无权重时的声明式回退 + 离线评测）。

契约 v2
-------
/classify 的 detections 元素形如
    {box:[x,y,w,h], code, label_zh, label_en, coarse4, score}
box 为原图像素坐标（左上角 x,y + 宽高），coarse4 为其所属大类 code。

检测器（Lead 裁决 D-13 方案 1：PyTorch checkpoint，不走 ONNX/YOLO 解码）
------------------------------------------------------------------------
- 权重：artifacts/clf4/models/detect4_taco.pt = {state_dict, meta}，由 tools/train_detect4.py
  写出；本模块**复用 tools/eval_detect4.py 的 load_model_from_checkpoint**（同一份
  预处理/后处理），不另写一套。
- 模型：torchvision fasterrcnn_mobilenet_v3_large_320_fpn，框预测头 5 类：
  classes = (background, recyclable, hazardous, kitchen, residual)，与 meta.classes 一致。
- 预处理（与 tools/eval_detect4.py 逐位一致，禁止自行 letterbox/归一化）：
  PIL RGB -> np.uint8 -> torch (1,3,H,W) float / 255；缩放由模型自带
  GeneralizedRCNNTransform(min_size=meta.image_size=320, max_size) 负责，
  因此输出框**已经是原图像素 xyxy**。
- 输出：box 用绝对像素 [x,y,w,h]；coarse4 取 meta.classes 的下标名；
  score 取检测置信度；label_zh/label_en 从 gbt.taxonomy 取（经 app.taxonomy4）。

无权重时的回退（务必如实声明）
-----------------------------
权重缺失（**包括只有 _smoke 版本**；只认配置里的确切路径，绝不模糊匹配）时，
Detector4.loaded=False，detect() 返回**单框覆盖全图**（box=[0,0,W,H]，score 取四分类
置信度，code/coarse4 取四分类结论），n_items=1，并带 backend='full_image_fallback' 与
note 说明，绝不假装做了检测。

离线评测
--------
evaluate_taco(csv_path, predict_fn, iou_thr=0.5) 读 data4/splits/taco_objects.csv
（COCO 导出式逐框标注），输出 mAP@0.5 + 逐类 AP + 逐框 IoU 匹配明细。标注文件缺失时
返回 status='annotations_missing'，不抛错。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
# 只认这一个确切路径（tools/eval_detect4.DEFAULT_CKPT）；不做 *_smoke 等模糊匹配
DEFAULT_CKPT = "artifacts/clf4/models/detect4_taco.pt"
# 与 tools/eval_detect4.CLASSES 一致；实际以 checkpoint meta.classes 为准
DEFAULT_CLASSES = ("background", "recyclable", "hazardous", "kitchen", "residual")

_IMAGE_KEYS = ("image", "image_path", "imagepath", "path", "file", "file_name", "filename",
               "rel_path", "img", "image_id")
_CODE_KEYS = ("code", "category", "class", "fine_class", "label", "class_name", "category_name")


def _resolve(raw) -> Path:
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


def iou_xywh(a, b) -> float:
    """两个 [x,y,w,h] 框的 IoU；非法/零面积返回 0.0。"""
    try:
        ax, ay, aw, ah = [float(v) for v in a]
        bx, by, bw, bh = [float(v) for v in b]
    except Exception:                                               # noqa: BLE001
        return 0.0
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def full_image_box(width: int, height: int) -> list:
    return [0, 0, int(width), int(height)]


class Detector4:
    """TACO 四分类检测器（PyTorch checkpoint）；权重缺失 -> 全图单框回退。"""

    def __init__(self, cfg=None) -> None:
        cfg = cfg or {}
        # 兼容历史配置键 detector_onnx_path（已废弃，指向 checkpoint 时仍可用）
        self.checkpoint = str(cfg.get("detector_checkpoint_path")
                              or cfg.get("detector_onnx_path") or DEFAULT_CKPT)
        self.conf_thr = float(cfg.get("detector_conf", DEFAULT_CONF))
        self.iou_thr = float(cfg.get("detector_iou", DEFAULT_IOU))
        self.enabled = bool(cfg.get("detector_enabled", True))
        self.max_items = int(cfg.get("detector_max_items") or 20)
        self.device = str(cfg.get("detector_device") or "cpu")
        # 配置声明值（configs/app.yaml detect_image_size）；实际以 checkpoint meta 为准
        self.config_image_size = int(cfg.get("detector_image_size") or 320)
        self.model = None
        self.meta: dict = {}
        self.classes: list = []
        self.image_size: int | None = None
        self.config_image_size: int = 320
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.enabled:
            self.load_error = "detector disabled by config"
            return
        path = _resolve(self.checkpoint)
        if not path.is_file():
            self.load_error = ("检测权重缺失（只认确切路径，_smoke 不参与），使用全图单框回退："
                               + str(path))
            return
        try:
            # 复用 det-eng 的公共核心：同一份模型构造/预处理/后处理，避免两套实现漂移
            from tools.eval_detect4 import load_model_from_checkpoint
            model, meta = load_model_from_checkpoint(path, device=self.device,
                                                     score_thresh=self.conf_thr)
            classes = [str(c) for c in (meta.get("classes") or [])]
            if not classes:
                raise RuntimeError("checkpoint meta 缺少 classes")
            self.model = model
            self.meta = dict(meta)
            self.classes = classes
            self.image_size = int(meta.get("image_size") or self.config_image_size)
            self.checkpoint = str(path)
            self.load_error = None
        except Exception as exc:                                    # noqa: BLE001
            self.load_error = ("检测 checkpoint 装载失败：" + type(exc).__name__ + ": "
                               + str(exc) + "（使用全图单框回退）")
            self.model = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def backend(self) -> str:
        return "torch" if self.loaded else "full_image_fallback"

    def _coarse_of_label(self, label: int) -> str | None:
        """meta.classes 下标 -> 规范大类 key（0=background -> None）。"""
        if 0 <= int(label) < len(self.classes):
            name = self.classes[int(label)]
            if name in ("background", "__background__"):
                return None
            return name
        return None

    def _preprocess_detector(self, img):
        """与 tools/eval_detect4.py 的推理预处理逐位一致（不做任何自行归一化/letterbox）。"""
        import torch
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0).to(self.device)

    def detect(self, img, coarse_code=None, label_zh=None, label_en=None, score=None) -> dict:
        """img 为 PIL RGB 图像；返回 {detections, n_items, backend, note}。

        检测路径：box 为**原图像素绝对坐标 [x,y,w,h]**（模型自带 transform 已映射回原图）。
        """
        from app import taxonomy4
        width, height = img.size
        if self.loaded:
            try:
                import torch
                from tools.eval_detect4 import set_inference_thresholds
                set_inference_thresholds(self.model, score_thresh=self.conf_thr,
                                         detections_per_img=max(1, self.max_items))
                tensor = self._preprocess_detector(img)
                with torch.no_grad():
                    out = self.model([tensor])[0]
                boxes = out["boxes"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
                labels = out["labels"].detach().cpu().numpy()
                dets = []
                for box, sc, lb in zip(boxes, scores, labels):
                    code = self._coarse_of_label(int(lb))
                    if code is None:
                        continue
                    info = taxonomy4.coarse4_info(code)
                    x1, y1, x2, y2 = [float(v) for v in box]
                    x1 = max(0.0, min(x1, float(width)))
                    y1 = max(0.0, min(y1, float(height)))
                    w = max(0.0, min(x2, float(width)) - x1)
                    h = max(0.0, min(y2, float(height)) - y1)
                    if w < 1.0 or h < 1.0:
                        continue
                    dets.append({"box": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                 "code": info["code"], "label_zh": info["label_zh"],
                                 "label_en": info["label_en"], "coarse4": info["code"],
                                 "score": round(float(sc), 6)})
                dets.sort(key=lambda d: -float(d["score"]))
                dets = dets[:self.max_items]
                return {"detections": dets, "n_items": len(dets), "backend": "torch",
                        "note": ("detect4_taco.pt（" + str(len(self.classes) - 1)
                                 + " 类 + background，image_size=" + str(self.image_size)
                                 + "）推理；box 为原图像素绝对 [x,y,w,h]，score_thresh="
                                 + str(self.conf_thr) + "。")}
            except Exception as exc:                                # noqa: BLE001
                reason = "检测推理失败(" + type(exc).__name__ + "): " + str(exc)
        else:
            reason = self.load_error or "检测权重缺失"
        det = {"box": full_image_box(width, height), "code": coarse_code,
               "label_zh": label_zh, "label_en": label_en,
               "coarse4": coarse_code, "score": (None if score is None else round(float(score), 6))}
        return {"detections": [det], "n_items": 1, "backend": "full_image_fallback",
                "note": ("无检测权重，返回覆盖全图的单框并直接采用四分类结论（n_items=1）。"
                         "原因：" + str(reason))}


# ---------------------------------------------------------------- 离线评测
def _pick(row: dict, keys) -> str | None:
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for k in keys:
        if k in lowered and str(lowered[k]).strip() != "":
            return str(lowered[k]).strip()
    return None


def load_taco_objects(csv_path) -> list:
    """读 COCO 导出式逐框 CSV -> [{image, box:[x,y,w,h], code}]；缺文件返回 []。"""
    path = _resolve(csv_path)
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            image = _pick(raw, _IMAGE_KEYS)
            code = _pick(raw, _CODE_KEYS)
            if image is None:
                continue
            if _pick(raw, ("bbox",)) is not None:
                try:
                    parts = json.loads(_pick(raw, ("bbox",)))
                except Exception:                                   # noqa: BLE001
                    parts = [p for p in str(_pick(raw, ("bbox",))).replace(";", ",").split(",")
                             if p.strip()]
                box = [float(v) for v in list(parts)[:4]]
            else:
                try:
                    box = [float(_pick(raw, ("x", "xmin", "left")) or 0),
                           float(_pick(raw, ("y", "ymin", "top")) or 0),
                           float(_pick(raw, ("w", "width")) or 0),
                           float(_pick(raw, ("h", "height")) or 0)]
                except (TypeError, ValueError):
                    continue
            rows.append({"image": image, "box": box, "code": code})
    return rows


def _ap(tp_flags, n_gt: int) -> float:
    """VOC 全点插值 AP。"""
    if n_gt <= 0:
        return 0.0
    tp = np.asarray(tp_flags, dtype=np.float32)
    if tp.size == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / float(n_gt)
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_boxes(gt_by_image: dict, pred_by_image: dict, iou_thr: float = DEFAULT_IOU) -> dict:
    """纯函数评测：gt/pred 均为 {image: [{box, code, score?}]}。"""
    per_class: dict = {}
    details = []
    n_gt = n_pred = n_match = 0
    ious = []
    images = sorted(set(gt_by_image) | set(pred_by_image))
    for img in images:
        gts = list(gt_by_image.get(img) or [])
        preds = sorted(list(pred_by_image.get(img) or []), key=lambda d: -float(d.get("score") or 0))
        used = [False] * len(gts)
        for p in preds:
            code = p.get("code")
            n_pred += 1
            best, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if used[gi] or (g.get("code") is not None and code is not None
                                and g["code"] != code):
                    continue
                v = iou_xywh(p.get("box"), g.get("box"))
                if v > best_iou:
                    best, best_iou = gi, v
            entry = per_class.setdefault(code, {"tp": [], "n_gt": 0})
            is_tp = best >= 0 and best_iou >= iou_thr
            entry["tp"].append(1.0 if is_tp else 0.0)
            if is_tp:
                used[best] = True
                n_match += 1
                ious.append(best_iou)
            details.append({"image": img, "code": code, "box": p.get("box"),
                            "score": p.get("score"), "iou": round(best_iou, 6),
                            "matched": bool(is_tp)})
        for g in gts:
            n_gt += 1
            per_class.setdefault(g.get("code"), {"tp": [], "n_gt": 0})["n_gt"] += 1
    # 只统计有 GT 的类的 AP（mAP 口径）
    ap_by_class = {}
    for code, entry in per_class.items():
        entry["n_gt"] = int(entry["n_gt"])
        entry["n_pred"] = int(len(entry["tp"]))
        entry["n_tp"] = int(sum(entry["tp"]))
        entry["ap"] = round(_ap(entry["tp"], entry["n_gt"]), 6)
        ap_by_class[code] = entry
    with_gt = [v for v in ap_by_class.values() if v["n_gt"] > 0]
    mean_iou = round(float(np.mean(ious)), 6) if ious else None
    return {
        "iou_threshold": iou_thr,
        "n_images": len(images), "n_gt": n_gt, "n_pred": n_pred, "n_matched": n_match,
        "precision": (round(n_match / n_pred, 6) if n_pred else None),
        "recall": (round(n_match / n_gt, 6) if n_gt else None),
        "f1": (round(2 * n_match / (n_pred + n_gt), 6) if (n_pred + n_gt) else None),
        "mean_matched_iou": mean_iou,
        "map_50": (round(float(np.mean([v["ap"] for v in with_gt])), 6) if with_gt else None),
        "per_class": ap_by_class,
        "boxes": details,
    }


def evaluate_taco(csv_path: str = "data4/splits/taco_objects.csv",
                  predict_fn=None, iou_thr: float = DEFAULT_IOU,
                  limit: int | None = None) -> dict:
    """对 data4/splits/taco_objects.csv 评测；predict_fn(image)->[{box,code,score}]。"""
    path = _resolve(csv_path)
    rows = load_taco_objects(path)
    if not rows:
        return {"status": "annotations_missing", "path": str(path),
                "note": "标注文件不存在或为空；有检测权重后再跑该评测（不阻塞开发）。",
                "map_50": None, "n_gt": 0, "n_pred": 0}
    gt_by_image: dict = {}
    for r in rows:
        gt_by_image.setdefault(r["image"], []).append({"box": r["box"], "code": r["code"]})
    if predict_fn is None:
        return {"status": "no_predict_fn", "path": str(path), "n_gt": len(rows),
                "n_images": len(gt_by_image), "map_50": None}
    images = sorted(gt_by_image)
    if limit:
        images = images[:int(limit)]
    pred_by_image = {}
    errors = []
    for img in images:
        try:
            pred_by_image[img] = list(predict_fn(img) or [])
        except Exception as exc:                                    # noqa: BLE001
            errors.append({"image": img, "error": type(exc).__name__ + ": " + str(exc)})
            pred_by_image[img] = []
    report = evaluate_boxes({k: gt_by_image[k] for k in images}, pred_by_image, iou_thr)
    report.update({"status": "ok", "path": str(path), "errors": errors,
                   "note": "mAP@0.5 为有 GT 类的 AP 均值；boxes 为逐框 IoU 匹配明细。"})
    return report
