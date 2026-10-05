"""tools.eval_detect4 - TACO 四分类多目标检测: 公共核心 + 评测 CLI.

为什么公共核心在本文件
----------------------
本任务写作用域只允许 tools/train_detect4.py 与 tools/eval_detect4.py 两个源码文件,
因此把两个 CLI 共用的定义 (类别映射 / 数据集 / 模型构造 / IoU 与 AP / 表格与图) 集中在本模块,
tools/train_detect4.py 单向导入本模块 (train -> eval), 不产生循环导入。

模型与契约
----------
torchvision fasterrcnn_mobilenet_v3_large_320_fpn (COCO_V1 预训练), box_predictor 换成
FastRCNNPredictor(in_features, 5); classes = (background, recyclable, hazardous, kitchen, residual)。
checkpoint: artifacts/clf4/models/detect4_taco.pt = {"state_dict":..., "meta":{...}}。
推理框为**原图像素坐标** [x, y, w, h], 供 app/detect4.py 直接消费。

映射来源 (优先级)
-----------------
1) --objects-csv (data4/splits/taco_objects.csv) 若存在且含 coarse 列, 按 ann_id 逐框覆盖;
2) gbt.taxonomy.TACO_TO_COARSE4 (data-eng 产出, 冻结表);
3) 本文件内嵌 TACO_COARSE_FALLBACK (gbt 不可导入时的回退, 与 gbt 表逐条一致)。
unknown (TACO 的 Unlabeled litter / Other plastic) 默认归入 residual (--unknown-policy residual);
选 drop 则丢弃这些框; 整图无剩余框的图片一律丢弃。

指标
----
自实现 VOC 风格 IoU 匹配 + 全点插值 AP@0.5 (不依赖 torchmetrics):
- 每类预测按分数降序做贪心匹配, 每个 GT 最多匹配一次, IoU >= 0.5 记 TP, 其余 FP;
- AP = sum_i (R[i+1]-R[i]) * P_interp[i+1]; 该类在评测集无 GT 时 AP = nan 且不计入 mAP;
- 报告中的 P/R 取 PR 曲线上 F1 最大的工作点。

产物
----
- artifacts/clf4/tables/T13_detect4_split.csv   按图 80/20 划分 (seed 0)
- artifacts/clf4/tables/T14_detect4_map.csv     每类 P/R/AP@0.5 + macro mAP
- artifacts/clf4/figures/F9_detect4_pr.png      PR 曲线 (英文标签, 避免中文字体缺字)
- artifacts/clf4/models/detect4_taco.pt         训练写出, 本模块只读取

CLI 退出码: 0 成功; 2 输入/配置非法; 1 未预期异常。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# ------------------------------------------------------------------ 常量与路径
DEFAULT_ANN = "data4/raw/taco/annotations.json"
DEFAULT_RAW = "data4/raw/taco"
DEFAULT_OBJECTS_CSV = "data4/splits/taco_objects.csv"
DEFAULT_OUT_DIR = "artifacts/clf4"
DEFAULT_SPLIT = "artifacts/clf4/tables/T13_detect4_split.csv"
DEFAULT_TABLE = "artifacts/clf4/tables/T14_detect4_map.csv"
DEFAULT_FIGURE = "artifacts/clf4/figures/F9_detect4_pr.png"
DEFAULT_CKPT = "artifacts/clf4/models/detect4_taco.pt"

MODEL_NAME = "fasterrcnn_mobilenet_v3_large_320_fpn"
IMAGE_SIZE = 320
DEFAULT_MIN_SIZE = 320
DEFAULT_MAX_SIZE = 640
DEFAULT_SCORE_THRESH = 0.005
DEFAULT_DETECTIONS_PER_IMG = 100
IOU_THRESHOLD = 0.5
VAL_FRAC = 0.2
SPLIT_SEED = 0

CLASSES: tuple[str, ...] = ("background", "recyclable", "hazardous", "kitchen", "residual")
COARSE_CLASSES: tuple[str, ...] = CLASSES[1:]
NUM_CLASSES = len(CLASSES)
COARSE_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(COARSE_CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASSES)}
CLASS_COLORS: dict[str, str] = {
    "recyclable": "#2563EB",
    "hazardous": "#DC2626",
    "kitchen": "#16A34A",
    "residual": "#6E7A93",
}
CLASS_ZH: dict[str, str] = {
    "background": "背景",
    "recyclable": "可回收物",
    "hazardous": "有害垃圾",
    "kitchen": "厨余垃圾",
    "residual": "其他垃圾",
}
REQUIRED_META_KEYS = ("classes", "image_size", "model", "map50", "epochs", "trained_at", "code_commit")

# ------------------------------------------------------------------ TACO 60 类回退映射
# 与 gbt.taxonomy.TACO_TO_COARSE4 逐条一致 (由 tests/detect4/test_detect4_mapping.py 比对);
# values 允许 "unknown", 运行时按 --unknown-policy 决议。顺序 = annotations.json categories[].id。
TACO_COARSE_FALLBACK: dict[str, str] = {
    "Aluminium foil": "recyclable", "Battery": "hazardous", "Aluminium blister pack": "residual",
    "Carded blister pack": "residual", "Other plastic bottle": "recyclable", "Clear plastic bottle": "recyclable",
    "Glass bottle": "recyclable", "Plastic bottle cap": "recyclable", "Metal bottle cap": "recyclable",
    "Broken glass": "recyclable", "Food Can": "recyclable", "Aerosol": "hazardous",
    "Drink can": "recyclable", "Toilet tube": "recyclable", "Other carton": "recyclable",
    "Egg carton": "recyclable", "Drink carton": "recyclable", "Corrugated carton": "recyclable",
    "Meal carton": "residual", "Pizza box": "residual", "Paper cup": "residual",
    "Disposable plastic cup": "residual", "Foam cup": "residual", "Glass cup": "recyclable",
    "Other plastic cup": "residual", "Food waste": "kitchen", "Glass jar": "recyclable",
    "Plastic lid": "recyclable", "Metal lid": "recyclable", "Other plastic": "unknown",
    "Magazine paper": "recyclable", "Tissues": "residual", "Wrapping paper": "recyclable",
    "Normal paper": "recyclable", "Paper bag": "recyclable", "Plastified paper bag": "residual",
    "Plastic film": "residual", "Six pack rings": "residual", "Garbage bag": "residual",
    "Other plastic wrapper": "residual", "Single-use carrier bag": "residual", "Polypropylene bag": "residual",
    "Crisp packet": "residual", "Spread tub": "recyclable", "Tupperware": "recyclable",
    "Disposable food container": "residual", "Foam food container": "residual", "Other plastic container": "recyclable",
    "Plastic glooves": "residual", "Plastic utensils": "residual", "Pop tab": "recyclable",
    "Rope & strings": "residual", "Scrap metal": "recyclable", "Shoe": "residual",
    "Squeezable tube": "residual", "Plastic straw": "residual", "Paper straw": "residual",
    "Styrofoam piece": "residual", "Unlabeled litter": "unknown", "Cigarette": "residual",
}

UNKNOWN_POLICIES = ("residual", "drop")
_COARSE_ALIASES: dict[str, str] = {
    "recycle": "recyclable", "recyclables": "recyclable", "recycleable": "recyclable",
    "other": "residual", "residual-waste": "residual", "residualwaste": "residual",
    "non-recyclable": "residual", "hazard": "hazardous", "harmful": "hazardous",
    "wet": "kitchen", "food": "kitchen", "food-waste": "kitchen", "foodwaste": "kitchen",
    "kitchen-waste": "kitchen", "dry": "residual",
}
_COARSE_ZH: dict[str, str] = {
    "可回收物": "recyclable", "有害垃圾": "hazardous", "厨余垃圾": "kitchen", "湿垃圾": "kitchen",
    "其他垃圾": "residual", "干垃圾": "residual",
}
_SPLIT_COLUMNS = ("image_id", "file_name", "split", "n_boxes",
                  "n_recyclable", "n_hazardous", "n_kitchen", "n_residual")
_MAP_COLUMNS = ("class", "class_id", "ap50", "precision", "recall", "f1",
                "n_gt", "n_pred", "tp", "fp", "fn", "images_with_gt")


class Det4Error(RuntimeError):
    """输入/配置非法 (CLI 退出码 2)。"""


# ------------------------------------------------------------------ 类别解析
def normalize_coarse(value: object) -> str | None:
    """任意输入 -> 规范大类 key; 无法识别返回 None (unknown)。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        i = int(value)
        return COARSE_CLASSES[i] if 0 <= i < len(COARSE_CLASSES) else None
    if isinstance(value, float) and float(value).is_integer():
        return normalize_coarse(int(value))
    text = str(value).strip()
    if not text:
        return None
    if text in _COARSE_ZH:
        return _COARSE_ZH[text]
    key = text.lower().replace(" ", "-")
    while "--" in key:
        key = key.replace("--", "-")
    if key in COARSE_TO_ID:
        return key
    return _COARSE_ALIASES.get(key)


def taxonomy_table() -> tuple[dict[str, str], str]:
    """(cat_name -> coarse/unknown 表, 来源名)。优先 gbt.taxonomy, 否则内嵌回退表。"""
    try:
        from gbt import taxonomy as _tx  # 只读依赖; 不可用则回退
        table = dict(getattr(_tx, "TACO_TO_COARSE4", {}) or {})
        if len(table) >= 60:
            return table, "gbt.taxonomy"
    except Exception:
        pass
    return dict(TACO_COARSE_FALLBACK), "embedded_fallback"


def resolve_mapping(unknown_policy: str = "residual",
                    table: dict[str, str] | None = None,
                    source: str | None = None) -> tuple[dict[str, str | None], str]:
    """cat_name -> 粗类 key (None 表示丢弃该框)。"""
    if unknown_policy not in UNKNOWN_POLICIES:
        raise Det4Error(f"unknown_policy 必须是 {UNKNOWN_POLICIES}, 当前 {unknown_policy!r}")
    if table is None:
        table, source = taxonomy_table()
    mapping: dict[str, str | None] = {}
    for name, key in table.items():
        coarse = normalize_coarse(key)
        if coarse is None:
            coarse = "residual" if unknown_policy == "residual" else None
        mapping[str(name)] = coarse
    return mapping, str(source)


def load_annotations(ann_path: str | Path) -> dict:
    path = Path(ann_path)
    if not path.is_file():
        raise Det4Error(f"annotations.json 不存在: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("images", "annotations", "categories"):
        if key not in data:
            raise Det4Error(f"annotations.json 缺少字段 {key}: {path}")
    return data


def image_index(ann: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for img in ann["images"]:
        out[int(img["id"])] = {
            "image_id": int(img["id"]),
            "file_name": str(img["file_name"]),
            "width": int(img.get("width") or 0),
            "height": int(img.get("height") or 0),
        }
    return out


def load_objects_csv(path: str | Path) -> dict[int, str | None]:
    """可选覆盖: data4/splits/taco_objects.csv, 需含 ann_id 与 coarse 类列。"""
    p = Path(path)
    if not p.is_file():
        return {}
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = [f.strip() for f in (reader.fieldnames or [])]
        ann_col = next((f for f in fields if f.lower() in ("ann_id", "annotation_id", "id")), None)
        coarse_col = next((f for f in fields if f.lower() in ("coarse", "coarse_class", "coarse4",
                                                              "coarse_key", "class4", "label4")), None)
        if ann_col is None or coarse_col is None:
            return {}
        out: dict[int, str | None] = {}
        for row in reader:
            try:
                ann_id = int(str(row[ann_col]).strip())
            except (TypeError, ValueError):
                continue
            out[ann_id] = normalize_coarse(row.get(coarse_col))
    return out


def build_records(ann: dict, mapping: dict[str, str | None],
                  objects_csv: dict[int, str | None] | None = None) -> tuple[list[dict], dict]:
    """COCO 标注 -> 逐框记录; 返回 (records, stats)。无归属的框计入 stats["dropped_by_cat"]。"""
    images = image_index(ann)
    cat_name = {int(c["id"]): str(c["name"]) for c in ann["categories"]}
    override = objects_csv or {}
    records: list[dict] = []
    dropped: dict[str, int] = {}
    for a in ann["annotations"]:
        ann_id = int(a["id"])
        cid = int(a["category_id"])
        name = cat_name.get(cid, f"cat_{cid}")
        coarse = override.get(ann_id) if ann_id in override else mapping.get(name)
        if coarse is None:
            dropped[name] = dropped.get(name, 0) + 1
            continue
        bbox = a.get("bbox")
        if not bbox or len(bbox) != 4:
            dropped[name] = dropped.get(name, 0) + 1
            continue
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0:
            dropped[name] = dropped.get(name, 0) + 1
            continue
        img = images.get(int(a["image_id"]))
        if img is None:
            dropped[name] = dropped.get(name, 0) + 1
            continue
        records.append({
            "ann_id": ann_id,
            "image_id": int(a["image_id"]),
            "file_name": img["file_name"],
            "width": img["width"],
            "height": img["height"],
            "cat_id": cid,
            "cat_name": name,
            "coarse": str(coarse),
            "box_xyxy": (x, y, x + w, y + h),
        })
    stats = {
        "n_annotations": int(len(ann["annotations"])),
        "n_records": len(records),
        "dropped_by_cat": dict(sorted(dropped.items(), key=lambda kv: -kv[1])),
        "n_dropped": int(sum(dropped.values())),
    }
    return records, stats


def group_images(records: list[dict]) -> list[dict]:
    """按 image_id 聚合; 无框图片被丢弃; 依据 raw 目录存在性过滤由调用方负责。"""
    by_id: dict[int, dict] = {}
    for rec in records:
        item = by_id.setdefault(rec["image_id"], {
            "image_id": rec["image_id"], "file_name": rec["file_name"],
            "width": rec["width"], "height": rec["height"],
            "boxes": [], "labels": [], "cat_names": [], "coarse_names": [],
        })
        item["boxes"].append(tuple(float(v) for v in rec["box_xyxy"]))
        item["labels"].append(COARSE_TO_ID[str(rec["coarse"])])
        item["cat_names"].append(rec["cat_name"])
        item["coarse_names"].append(str(rec["coarse"]))
    items = [by_id[k] for k in sorted(by_id)]
    for item in items:
        item["n_boxes"] = len(item["boxes"])
        counts = {name: 0 for name in COARSE_CLASSES}
        for name in item["coarse_names"]:
            counts[name] += 1
        item["class_counts"] = counts
    return items


def filter_existing(items: list[dict], raw_root: str | Path) -> tuple[list[dict], list[str]]:
    """保留磁盘上存在的图片; 返回 (items, missing_file_names)。"""
    raw = Path(raw_root)
    kept: list[dict] = []
    missing: list[str] = []
    for item in items:
        if (raw / item["file_name"]).is_file():
            kept.append(item)
        else:
            missing.append(item["file_name"])
    return kept, missing


def limit_items(items: list[dict], limit: int) -> list[dict]:
    """按 image_id 升序取前 limit 张 (确定性); limit <= 0 表示不限制。"""
    if limit and limit > 0:
        return list(items)[: int(limit)]
    return list(items)


# ------------------------------------------------------------------ 划分
def make_split(image_ids, val_frac: float = VAL_FRAC, seed: int = SPLIT_SEED) -> dict[str, list[int]]:
    """按图划分: 先升序固定顺序, 再用 seed 洗牌; 结果再升序输出 (可复现, 无重叠)。"""
    ids = sorted(int(i) for i in image_ids)
    if not ids:
        return {"train": [], "val": []}
    rng = random.Random(int(seed))
    shuffled = list(ids)
    rng.shuffle(shuffled)
    n_val = int(round(len(ids) * float(val_frac)))
    if len(ids) == 1:
        n_val = 0
    else:
        n_val = max(1, min(len(ids) - 1, n_val))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return {"train": train, "val": val}


def write_split_csv(path: str | Path, items: list[dict], split: dict[str, list[int]]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items_by_id = {int(it["image_id"]): it for it in items}
    rows = []
    for name in ("train", "val"):
        for image_id in split.get(name, []):
            item = items_by_id.get(int(image_id))
            if item is None:
                continue
            counts = item.get("class_counts", {})
            rows.append({
                "image_id": int(image_id),
                "file_name": item["file_name"],
                "split": name,
                "n_boxes": int(item.get("n_boxes", len(item.get("boxes", [])))),
                "n_recyclable": int(counts.get("recyclable", 0)),
                "n_hazardous": int(counts.get("hazardous", 0)),
                "n_kitchen": int(counts.get("kitchen", 0)),
                "n_residual": int(counts.get("residual", 0)),
            })
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_SPLIT_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return out


def read_split_csv(path: str | Path) -> dict[str, list[int]]:
    p = Path(path)
    if not p.is_file():
        raise Det4Error(f"划分文件不存在: {p}")
    split: dict[str, list[int]] = {"train": [], "val": []}
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            name = str(row.get("split", "")).strip()
            if name not in split:
                continue
            split[name].append(int(row["image_id"]))
    for name in split:
        split[name] = sorted(set(split[name]))
    return split


def subset(items: list[dict], image_ids) -> list[dict]:
    wanted = {int(i) for i in image_ids}
    return [it for it in items if int(it["image_id"]) in wanted]


# ------------------------------------------------------------------ 数据集 / 模型
class TacoDetectionDataset(Dataset):
    """返回 (float tensor CHW in [0,1], target); 框在目标中为原图像素 xyxy。

    缩放交给模型自带的 GeneralizedRCNNTransform (min_size/max_size), 因此 target 保留原图坐标。
    hflip=True 时训练期做 50% 水平翻转 (同步翻转框)。
    """

    def __init__(self, items: list[dict], raw_root: str | Path = DEFAULT_RAW,
                 hflip: bool = False, seed: int = 0):
        self.items = list(items)
        self.raw_root = Path(raw_root)
        self.hflip = bool(hflip)
        self.rng = random.Random(int(seed))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        from PIL import Image

        item = self.items[index]
        path = self.raw_root / item["file_name"]
        with Image.open(path) as im:
            image = im.convert("RGB")
        flip = bool(self.hflip and self.rng.random() < 0.5)
        if flip:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        width, height = image.size
        arr = np.asarray(image, dtype=np.uint8)
        tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)

        src_w = float(item.get("width") or width)
        src_h = float(item.get("height") or height)
        sx = width / src_w if src_w > 0 else 1.0
        sy = height / src_h if src_h > 0 else 1.0
        boxes = []
        labels = []
        for box, label in zip(item["boxes"], item["labels"]):
            x1, y1, x2, y2 = (float(v) for v in box)
            x1, x2 = x1 * sx, x2 * sx
            y1, y2 = y1 * sy, y2 * sy
            if flip:
                x1, x2 = width - x2, width - x1
            x1 = min(max(x1, 0.0), float(width))
            x2 = min(max(x2, 0.0), float(width))
            y1 = min(max(y1, 0.0), float(height))
            y2 = min(max(y2, 0.0), float(height))
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(label))
        if not boxes:
            boxes = [[0.0, 0.0, 1.0, 1.0]]
            labels = [COARSE_TO_ID["residual"]]
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.int64)
        area = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([int(item["image_id"])]),
            "area": area,
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return tensor, target


def collate_detections(batch):
    """torchvision 检测标准 collate: (images tuple, targets tuple)。"""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_model(num_classes: int = NUM_CLASSES, weights: str = "coco",
                min_size: int | None = None, max_size: int | None = None,
                allow_random_fallback: bool = True):
    """构造 fasterrcnn_mobilenet_v3_large_320_fpn 并把 box_predictor 换成 num_classes 类。"""
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    requested = str(weights or "none").strip().lower()
    weight_enum = None
    if requested not in ("none", "random", "", "scratch"):
        weight_enum = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
    try:
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weight_enum)
    except Exception as exc:  # 离线等场景: 明确告警后退化为随机初始化, 训练仍可继续
        if weight_enum is None or not allow_random_fallback:
            raise
        print(f"[warn] COCO 预训练权重加载失败 ({type(exc).__name__}: {exc}); 退化为随机初始化。",
              file=sys.stderr)
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None)
    if min_size or max_size:
        model.transform.min_size = (int(min_size or IMAGE_SIZE),)
        model.transform.max_size = int(max_size or DEFAULT_MAX_SIZE)
    in_features = int(model.roi_heads.box_predictor.cls_score.in_features)
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, int(num_classes))
    return model


def set_inference_thresholds(model, score_thresh: float = DEFAULT_SCORE_THRESH,
                             detections_per_img: int = DEFAULT_DETECTIONS_PER_IMG) -> None:
    model.roi_heads.score_thresh = float(score_thresh)
    model.roi_heads.detections_per_img = int(detections_per_img)


# ------------------------------------------------------------------ checkpoint
def code_commit(repo_root: str | Path = ".") -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def save_checkpoint(path: str | Path, state_dict: dict, meta: dict) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": state_dict, "meta": dict(meta)}
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[dict, dict]:
    p = Path(path)
    if not p.is_file():
        raise Det4Error(f"checkpoint 不存在: {p}")
    payload = torch.load(p, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload or "meta" not in payload:
        raise Det4Error(f"checkpoint 结构非法 (需 {{state_dict, meta}}): {p}")
    meta = dict(payload["meta"])
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise Det4Error(f"checkpoint meta 缺少字段 {missing}: {p}")
    return dict(payload["state_dict"]), meta


def load_model_from_checkpoint(path: str | Path, device: str = "cpu",
                               score_thresh: float | None = None):
    state_dict, meta = load_checkpoint(path, map_location="cpu")
    classes = list(meta["classes"])
    if list(classes) != list(CLASSES):
        print(f"[warn] checkpoint classes 与工具契约不同: {classes}", file=sys.stderr)
    model = build_model(num_classes=len(classes), weights="none")
    model.load_state_dict(state_dict)
    if score_thresh is not None:
        set_inference_thresholds(model, score_thresh=score_thresh)
    model.to(device)
    model.eval()
    return model, meta


# ------------------------------------------------------------------ IoU / AP
def box_iou_xyxy(boxes_a, boxes_b) -> np.ndarray:
    """(N,4) x (M,4) xyxy -> (N,M) IoU。空输入返回形状正确的空矩阵。"""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def match_predictions(pred_boxes, pred_scores, gt_boxes,
                      iou_threshold: float = IOU_THRESHOLD) -> list[tuple[int, int]]:
    """VOC 贪心匹配。返回 [(det_index, gt_index or -1)], 顺序=分数降序。"""
    scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    ious = box_iou_xyxy(pred_boxes, gt_boxes)
    taken = np.zeros(int(ious.shape[1]), dtype=bool)
    matches: list[tuple[int, int]] = []
    for det in order:
        best_gt = -1
        best_iou = -1.0
        for gt in range(ious.shape[1]):
            if taken[gt]:
                continue
            value = float(ious[det, gt])
            if value >= float(iou_threshold) and value > best_iou:
                best_gt, best_iou = int(gt), value
        if best_gt >= 0:
            taken[best_gt] = True
        matches.append((int(det), best_gt))
    return matches


def voc_ap(recall, precision) -> float:
    """全点插值 AP: sum_i (R[i+1]-R[i]) * max_{r'>=R[i+1]} P(r')。"""
    rec = np.asarray(recall, dtype=np.float64).reshape(-1)
    prec = np.asarray(precision, dtype=np.float64).reshape(-1)
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def best_f1_point(recall, precision) -> tuple[float, float, float]:
    """PR 曲线上 F1 最大的工作点 -> (precision, recall, f1)。空曲线返回 (0,0,0)。"""
    rec = np.asarray(recall, dtype=np.float64).reshape(-1)
    prec = np.asarray(precision, dtype=np.float64).reshape(-1)
    if rec.size == 0:
        return 0.0, 0.0, 0.0
    denom = prec + rec
    f1 = np.divide(2.0 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    k = int(np.argmax(f1))
    return float(prec[k]), float(rec[k]), float(f1[k])


def _as_det(pred: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = np.asarray(pred.get("boxes", []), dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(pred.get("scores", []), dtype=np.float64).reshape(-1)
    labels = np.asarray(pred.get("labels", []), dtype=np.int64).reshape(-1)
    return boxes, scores, labels


def evaluate_detections(predictions: list[dict], ground_truths: list[dict],
                        num_classes: int = NUM_CLASSES, iou_threshold: float = IOU_THRESHOLD) -> dict:
    """VOC AP@iou 评测。predictions/ground_truths 与图片一一对应。"""
    if len(predictions) != len(ground_truths):
        raise Det4Error("predictions 与 ground_truths 数量不一致")
    classes_out: list[dict] = []
    curves: dict[str, dict] = {}
    for class_id in range(1, int(num_classes)):
        name = ID_TO_CLASS.get(class_id, f"class_{class_id}")
        entries: list[tuple[float, bool]] = []
        n_gt = 0
        n_pred = 0
        images_with_gt = 0
        for pred, gt in zip(predictions, ground_truths):
            p_boxes, p_scores, p_labels = _as_det(pred)
            g_boxes, _, g_labels = _as_det(gt)
            mask_g = g_labels == class_id
            mask_p = p_labels == class_id
            gt_boxes = g_boxes[mask_g]
            n_gt += int(mask_g.sum())
            if int(mask_g.sum()) > 0:
                images_with_gt += 1
            det_boxes = p_boxes[mask_p]
            det_scores = p_scores[mask_p]
            n_pred += int(mask_p.sum())
            if det_scores.size == 0:
                continue
            matches = match_predictions(det_boxes, det_scores, gt_boxes, iou_threshold)
            for det_index, gt_index in matches:
                entries.append((float(det_scores[det_index]), gt_index >= 0))
        entries.sort(key=lambda kv: -kv[0])
        recalls: list[float] = []
        precisions: list[float] = []
        tp = 0
        fp = 0
        for _, is_tp in entries:
            if is_tp:
                tp += 1
            else:
                fp += 1
            recalls.append(tp / n_gt if n_gt > 0 else 0.0)
            precisions.append(tp / (tp + fp))
        ap = float("nan") if n_gt == 0 else voc_ap(recalls, precisions)
        prec_at, rec_at, f1_at = best_f1_point(recalls, precisions)
        classes_out.append({
            "class": name,
            "class_id": class_id,
            "ap50": ap,
            "precision": prec_at,
            "recall": rec_at,
            "f1": f1_at,
            "n_gt": int(n_gt),
            "n_pred": int(n_pred),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(max(n_gt - tp, 0)),
            "images_with_gt": int(images_with_gt),
        })
        curves[name] = {"recall": recalls, "precision": precisions, "ap50": ap}
    valid = [c["ap50"] for c in classes_out if not math.isnan(c["ap50"])]
    map50 = float(sum(valid) / len(valid)) if valid else float("nan")
    return {
        "iou_threshold": float(iou_threshold),
        "n_images": len(predictions),
        "classes": classes_out,
        "map50": map50,
        "pr_curves": curves,
    }


# ------------------------------------------------------------------ 推理
def run_inference(model, dataset: TacoDetectionDataset, device: str = "cpu",
                  batch_size: int = 1, score_thresh: float = DEFAULT_SCORE_THRESH) -> tuple[list[dict], list[dict]]:
    """逐图推理, 返回 (predictions, ground_truths); 框为原图像素 xyxy。"""
    set_inference_thresholds(model, score_thresh=score_thresh)
    model.eval()
    predictions: list[dict] = []
    ground_truths: list[dict] = []
    with torch.no_grad():
        for start in range(0, len(dataset), max(1, int(batch_size))):
            chunk = [dataset[i] for i in range(start, min(start + max(1, int(batch_size)), len(dataset)))]
            images = [img.to(device) for img, _ in chunk]
            outputs = model(images)
            for (_, target), out in zip(chunk, outputs):
                predictions.append({
                    "boxes": out["boxes"].detach().cpu().numpy(),
                    "scores": out["scores"].detach().cpu().numpy(),
                    "labels": out["labels"].detach().cpu().numpy(),
                })
                ground_truths.append({
                    "boxes": target["boxes"].numpy(),
                    "labels": target["labels"].numpy(),
                    "image_id": int(target["image_id"].item()),
                })
    return predictions, ground_truths


def xyxy_to_xywh(boxes) -> list[list[float]]:
    """模型输出 (xyxy, 原图像素) -> 契约格式 [x, y, w, h] 绝对像素。"""
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = []
    for x1, y1, x2, y2 in arr:
        out.append([float(x1), float(y1), float(max(x2 - x1, 0.0)), float(max(y2 - y1, 0.0))])
    return out


def predict_images(model, paths, device: str = "cpu",
                   score_thresh: float = DEFAULT_SCORE_THRESH) -> list[dict]:
    """对任意图片目录推理, 返回 [{path, width, height, detections:[{label,class,score,box_xywh}]}]。"""
    from PIL import Image

    set_inference_thresholds(model, score_thresh=score_thresh)
    model.eval()
    results: list[dict] = []
    with torch.no_grad():
        for path in paths:
            path = Path(path)
            with Image.open(path) as im:
                image = im.convert("RGB")
            arr = np.asarray(image, dtype=np.uint8)
            tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0).to(device)
            out = model([tensor])[0]
            boxes = xyxy_to_xywh(out["boxes"].detach().cpu().numpy())
            scores = out["scores"].detach().cpu().numpy().tolist()
            labels = out["labels"].detach().cpu().numpy().tolist()
            dets = []
            for box, score, label in zip(boxes, scores, labels):
                dets.append({
                    "label": int(label),
                    "class": ID_TO_CLASS.get(int(label), f"class_{label}"),
                    "score": float(score),
                    "box_xywh": box,
                })
            results.append({"path": str(path), "width": image.size[0], "height": image.size[1],
                            "detections": dets})
    return results


# ------------------------------------------------------------------ 表格与图
def _fmt(value: float, nd: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{value:.{nd}f}"


def write_map_table(path: str | Path, report: dict) -> Path:
    """T14: 每类一行 + 末行 macro (严格矩形 CSV, 便于 pandas 直接读取)。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(_MAP_COLUMNS))
        for row in report["classes"]:
            writer.writerow([
                row["class"], row["class_id"], _fmt(row["ap50"]), _fmt(row["precision"], 4),
                _fmt(row["recall"], 4), _fmt(row["f1"], 4), row["n_gt"], row["n_pred"],
                row["tp"], row["fp"], row["fn"], row["images_with_gt"],
            ])
        writer.writerow(["macro", -1, _fmt(report["map50"]), "", "", "", "", "", "", "", "", ""])
    return out


def plot_pr_curves(path: str | Path, report: dict) -> Path:
    """F9: 每类 PR 曲线 (英文标签, 避免中文字体缺字)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    curves = report.get("pr_curves", {})
    names = [c["class"] for c in report["classes"]]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.0))
    fig.suptitle(f"TACO detection PR curves @ IoU=0.50  (mAP={_fmt(report['map50'], 4)})",
                 fontsize=13)
    for ax, name in zip(axes.ravel(), names):
        curve = curves.get(name, {"recall": [], "precision": [], "ap50": float("nan")})
        color = CLASS_COLORS.get(name, "#334155")
        ax.set_title(f"{name}  AP@0.5={_fmt(curve.get('ap50', float('nan')), 4)}", fontsize=11)
        info = next((c for c in report["classes"] if c["class"] == name), {})
        if int(info.get("n_gt", 0)) == 0:
            ax.text(0.5, 0.55, "no ground truth in split", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#64748B")
            ax.text(0.5, 0.45, "(AP not defined / excluded from mAP)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="#94A3B8")
        elif curve["recall"]:
            ax.plot(curve["recall"], curve["precision"], color=color, lw=2, label="PR curve")
            ax.fill_between(curve["recall"], 0, curve["precision"], color=color, alpha=0.15)
        else:
            ax.text(0.5, 0.5, "no prediction above score threshold", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color="#64748B")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(alpha=0.3, linestyle=":")
        ax.legend([f"n_gt={info.get('n_gt', 0)}  n_pred={info.get('n_pred', 0)}"],
                  loc="lower left", fontsize=9, frameon=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def print_report(report: dict, split_name: str = "val") -> None:
    print(f"split={split_name}  n_images={report['n_images']}  IoU={report['iou_threshold']:.2f}")
    print(f"{'class':<12}{'P':>9}{'R':>9}{'AP@0.5':>11}{'n_gt':>8}{'n_pred':>9}{'TP':>7}{'FP':>7}{'FN':>7}")
    for row in report["classes"]:
        print(f"{row['class']:<12}{row['precision']:>9.4f}{row['recall']:>9.4f}"
              f"{_fmt(row['ap50'], 4):>11}{row['n_gt']:>8}{row['n_pred']:>9}"
              f"{row['tp']:>7}{row['fp']:>7}{row['fn']:>7}")
    print(f"mAP@0.5 (macro over classes with GT) = {_fmt(report['map50'], 4)}")


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.eval_detect4",
        description="TACO 四分类多目标检测: 在 val 划分上评测 checkpoint, 输出每类 P/R/AP@0.5 与 mAP。")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT, help="checkpoint 路径 (契约: state_dict+meta)")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda")
    parser.add_argument("--ann", default=DEFAULT_ANN, help="TACO annotations.json")
    parser.add_argument("--raw", default=DEFAULT_RAW, help="TACO 图片根目录 (batch_*/)")
    parser.add_argument("--objects-csv", default=DEFAULT_OBJECTS_CSV, help="可选逐框粗类覆盖表")
    parser.add_argument("--split-csv", default=DEFAULT_SPLIT, help="T13 划分表; 不存在则按 seed 现算")
    parser.add_argument("--split", default="val", choices=("val", "train"), help="评测用的划分")
    parser.add_argument("--unknown-policy", default="residual", choices=list(UNKNOWN_POLICIES))
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 张 (0=全部)")
    parser.add_argument("--score-thresh", type=float, default=DEFAULT_SCORE_THRESH)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--images", default=None, help="可选: 额外对某目录图片做无 GT 推理并打印结果")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--table", default=None, help=f"默认 {DEFAULT_TABLE}")
    parser.add_argument("--figure", default=None, help=f"默认 {DEFAULT_FIGURE}")
    parser.add_argument("--no-figure", action="store_true", help="不画 PR 图")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    return parser


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_split_or_build(args) -> tuple[list[dict], dict[str, list[int]], str]:
    """返回 (items, split, mapping_source)。优先复用 T13, 否则现算。"""
    ann = load_annotations(args.ann)
    mapping, source = resolve_mapping(args.unknown_policy)
    override = load_objects_csv(args.objects_csv)
    records, _ = build_records(ann, mapping, override)
    items = group_images(records)
    items, missing = filter_existing(items, args.raw)
    if missing:
        print(f"[warn] {len(missing)} 张图片在 {args.raw} 缺失, 已跳过 (例: {missing[0]})", file=sys.stderr)
    if not items:
        raise Det4Error(f"没有可用图片: raw={args.raw} ann={args.ann}")
    split_path = Path(args.split_csv)
    if split_path.is_file():
        split = read_split_csv(split_path)
        known = {int(it["image_id"]) for it in items}
        split = {name: [i for i in ids if i in known] for name, ids in split.items()}
        if not split.get("val"):
            split = make_split([it["image_id"] for it in items], VAL_FRAC, args.seed)
    else:
        split = make_split([it["image_id"] for it in items], VAL_FRAC, args.seed)
    return items, split, source


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        device = resolve_device(args.device)
        items, split, mapping_source = load_split_or_build(args)
        selected = subset(items, split.get(args.split, []))
        selected = limit_items(selected, args.limit)
        if not selected:
            raise Det4Error(f"划分 {args.split} 为空, 无法评测")
        if not Path(args.ckpt).is_file():
            raise Det4Error(f"checkpoint 不存在: {args.ckpt} (先跑 tools.train_detect4 或指定 --ckpt)")
        model, meta = load_model_from_checkpoint(args.ckpt, device=device, score_thresh=args.score_thresh)
        dataset = TacoDetectionDataset(selected, raw_root=args.raw, hflip=False, seed=args.seed)
        predictions, ground_truths = run_inference(model, dataset, device=device,
                                                  batch_size=args.batch, score_thresh=args.score_thresh)
        report = evaluate_detections(predictions, ground_truths, num_classes=len(CLASSES))
        print_report(report, split_name=args.split)
        table = Path(args.table or (Path(args.out_dir) / "tables" / Path(DEFAULT_TABLE).name))
        figure = Path(args.figure or (Path(args.out_dir) / "figures" / Path(DEFAULT_FIGURE).name))
        write_map_table(table, report)
        print(f"table -> {table}")
        print(f"meta: checkpoint={args.ckpt} (map50={_fmt(float(meta.get('map50', float('nan'))), 4)}) "
              f"split={args.split} score_thresh={args.score_thresh:g} "
              f"mapping_source={mapping_source} unknown_policy={args.unknown_policy}")
        if not args.no_figure:
            plot_pr_curves(figure, report)
            print(f"figure -> {figure}")

        if args.images:
            dir_path = Path(args.images)
            paths = sorted([p for p in dir_path.iterdir()
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")])                 if dir_path.is_dir() else [dir_path]
            if not paths:
                raise Det4Error(f"目录中没有图片: {dir_path}")
            results = predict_images(model, paths, device=device, score_thresh=args.score_thresh)
            print("--- inference on images (no GT) ---")
            for res in results:
                top = max(res["detections"], key=lambda d: d["score"], default=None)
                if top is None:
                    print(f"{Path(res['path']).name}: 0 detections")
                else:
                    x, y, w, h = top["box_xywh"]
                    print(f"{Path(res['path']).name}: {len(res['detections'])} dets, "
                          f"best={top['class']} {top['score']:.3f} box=[{x:.0f},{y:.0f},{w:.0f},{h:.0f}]")
        return 0
    except Det4Error as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI 兜底
        import traceback
        traceback.print_exc()
        print(f"[error] 未预期异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
