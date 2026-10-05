"""tests/app4：app.detect4 的多目标回退与离线评测（TACO CSV / IoU 匹配）。

无检测权重时 detect() 必须返回**覆盖全图的单框**并如实标注 backend=full_image_fallback；
评测侧支持 data4/splits/taco_objects.csv（缺失时返回 annotations_missing，不抛错）。
"""

from __future__ import annotations

import json

import pytest
from PIL import Image

from app.detect4 import (Detector4, evaluate_boxes, evaluate_taco, iou_xywh,
                         load_taco_objects)


def test_iou_xywh_basics():
    assert iou_xywh([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou_xywh([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert iou_xywh([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)
    assert iou_xywh([0, 0, 0, 10], [0, 0, 10, 10]) == 0.0        # 零面积 -> 0
    assert iou_xywh([0, 0, 10, 10], None) == 0.0


def test_detector_fallback_single_full_image_box(tmp_path):
    det = Detector4({"detector_checkpoint_path": str(tmp_path / "none.pt")})
    assert det.loaded is False and det.load_error
    assert det.backend == "full_image_fallback"
    out = det.detect(Image.new("RGB", (120, 80)), coarse_code="kitchen",
                     label_zh="厨余垃圾", label_en="Food / kitchen waste", score=0.42)
    assert out["backend"] == "full_image_fallback"
    assert out["n_items"] == 1 and len(out["detections"]) == 1
    d = out["detections"][0]
    assert d["box"] == [0, 0, 120, 80]
    assert d["code"] == "kitchen" and d["coarse4"] == "kitchen"
    assert d["score"] == pytest.approx(0.42)
    assert "全图" in out["note"]


def test_detector_disabled_by_config():
    det = Detector4({"detector_enabled": False})
    assert det.loaded is False
    out = det.detect(Image.new("RGB", (10, 10)), coarse_code=None, label_zh=None,
                     label_en=None, score=None)
    assert out["n_items"] == 1 and out["detections"][0]["score"] is None


def test_only_exact_checkpoint_path_is_accepted(tmp_path):
    """只有 _smoke 版本时必须回退：只认配置里的确切路径，绝不模糊匹配。"""
    (tmp_path / "detect4_taco_smoke.pt").write_bytes(b"not-a-checkpoint")
    det = Detector4({"detector_checkpoint_path": str(tmp_path / "detect4_taco.pt")})
    assert det.loaded is False
    assert det.backend == "full_image_fallback"
    assert "_smoke" in det.load_error
    out = det.detect(Image.new("RGB", (32, 16)), coarse_code="residual",
                     label_zh="其他垃圾", label_en="Residual waste", score=0.3)
    assert out["backend"] == "full_image_fallback" and out["n_items"] == 1


def test_broken_checkpoint_falls_back(tmp_path):
    bad = tmp_path / "detect4_taco.pt"
    bad.write_bytes(b"this is not a torch checkpoint")
    det = Detector4({"detector_checkpoint_path": str(bad)})
    assert det.loaded is False
    assert "装载失败" in (det.load_error or "")
    assert det.detect(Image.new("RGB", (20, 20)))["backend"] == "full_image_fallback"


def test_torch_checkpoint_detects_absolute_pixel_boxes(tmp_path):
    """真 checkpoint 路径：复用 tools.eval_detect4 的构造/预处理，输出原图像素 xywh。"""
    pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")            # noqa: F841
    from tools.eval_detect4 import CLASSES, build_model, save_checkpoint

    model = build_model(num_classes=len(CLASSES), weights="none")
    ckpt = tmp_path / "detect4_taco.pt"
    save_checkpoint(ckpt, model.state_dict(),
                    {"classes": list(CLASSES), "image_size": 320, "model": "test",
                     "map50": 0.0, "epochs": 1, "trained_at": "test", "code_commit": "test"})

    det = Detector4({"detector_checkpoint_path": str(ckpt), "detector_conf": 0.0,
                     "detector_max_items": 5})
    assert det.loaded is True, det.load_error
    assert det.backend == "torch"
    assert det.classes == list(CLASSES)
    assert det.image_size == 320

    img = Image.new("RGB", (90, 60), (120, 30, 200))
    out = det.detect(img, coarse_code="residual", label_zh="其他垃圾",
                     label_en="Residual waste", score=0.1)
    assert out["backend"] == "torch"
    assert out["n_items"] == len(out["detections"]) <= 5
    for d in out["detections"]:
        x, y, w, h = d["box"]
        assert 0.0 <= x <= 90.0 and 0.0 <= y <= 60.0
        assert w >= 1.0 and h >= 1.0 and x + w <= 90.5 and y + h <= 60.5
        assert d["coarse4"] in ("recyclable", "hazardous", "kitchen", "residual")
        assert d["label_zh"] and d["label_en"] and 0.0 <= d["score"] <= 1.0
        assert d["code"] == d["coarse4"]
    assert "image_size=320" in out["note"] and "原图像素" in out["note"]


def test_evaluate_boxes_perfect_match():
    gt = {"a.jpg": [{"box": [0, 0, 10, 10], "code": "battery"},
                    {"box": [20, 20, 5, 5], "code": "paper"}]}
    pred = {"a.jpg": [{"box": [0, 0, 10, 10], "code": "battery", "score": 0.9},
                      {"box": [20, 20, 5, 5], "code": "paper", "score": 0.8}]}
    rep = evaluate_boxes(gt, pred, iou_thr=0.5)
    assert rep["n_gt"] == 2 and rep["n_pred"] == 2 and rep["n_matched"] == 2
    assert rep["map_50"] == pytest.approx(1.0)
    assert rep["precision"] == pytest.approx(1.0) and rep["recall"] == pytest.approx(1.0)
    assert all(b["matched"] for b in rep["boxes"])


def test_evaluate_boxes_wrong_class_and_miss():
    gt = {"a.jpg": [{"box": [0, 0, 10, 10], "code": "battery"}]}
    pred = {"a.jpg": [{"box": [0, 0, 10, 10], "code": "paper", "score": 0.9}]}
    rep = evaluate_boxes(gt, pred, iou_thr=0.5)
    assert rep["n_matched"] == 0
    assert rep["per_class"]["battery"]["ap"] == 0.0
    assert rep["boxes"][0]["matched"] is False


def test_load_taco_objects_xywh_and_bbox(tmp_path):
    p = tmp_path / "taco_objects.csv"
    p.write_text("image,x,y,w,h,code\n"
                 "a.jpg,1,2,3,4,battery\n"
                 "b.jpg,0,0,10,10,paper\n", encoding="utf-8")
    rows = load_taco_objects(p)
    assert len(rows) == 2
    assert rows[0] == {"image": "a.jpg", "box": [1.0, 2.0, 3.0, 4.0], "code": "battery"}
    p2 = tmp_path / "coco.csv"
    p2.write_text('image_path,bbox,category\nb.jpg,"[0, 0, 10, 10]",paper\n',
                  encoding="utf-8")
    rows2 = load_taco_objects(p2)
    assert rows2[0]["box"] == [0.0, 0.0, 10.0, 10.0]
    assert rows2[0]["code"] == "paper"


def test_evaluate_taco_missing_annotations(tmp_path):
    rep = evaluate_taco(str(tmp_path / "nope.csv"), predict_fn=lambda _p: [])
    assert rep["status"] == "annotations_missing" and rep["map_50"] is None
    assert rep["n_gt"] == 0


def test_evaluate_taco_with_predict_fn(tmp_path):
    csv_path = tmp_path / "taco_objects.csv"
    csv_path.write_text("image,x,y,w,h,code\na.jpg,0,0,10,10,battery\n"
                        "a.jpg,20,20,5,5,paper\n", encoding="utf-8")
    boxes = {"a.jpg": [{"box": [0, 0, 10, 10], "code": "battery", "score": 0.9},
                       {"box": [20, 20, 5, 5], "code": "paper", "score": 0.7}]}
    rep = evaluate_taco(str(csv_path), predict_fn=lambda p: boxes[p], iou_thr=0.5)
    assert rep["status"] == "ok"
    assert rep["map_50"] == pytest.approx(1.0)
    assert rep["errors"] == []
    assert len(rep["boxes"]) == 2


def test_evaluate_taco_records_predict_errors(tmp_path):
    csv_path = tmp_path / "taco_objects.csv"
    csv_path.write_text("image,x,y,w,h,code\na.jpg,0,0,10,10,battery\n", encoding="utf-8")

    def boom(_p):
        raise RuntimeError("no weights")

    rep = evaluate_taco(str(csv_path), predict_fn=boom, iou_thr=0.5)
    assert rep["status"] == "ok"
    assert rep["errors"] and rep["errors"][0]["error"].startswith("RuntimeError")
    assert rep["map_50"] == 0.0


def test_evaluate_taco_default_path_is_repo_relative():
    """默认参数指向 data4/splits/taco_objects.csv；文件不存在也不能抛错。"""
    import inspect
    sig = inspect.signature(evaluate_taco)
    assert sig.parameters["csv_path"].default == "data4/splits/taco_objects.csv"
    rep = evaluate_taco()
    assert rep["status"] in ("ok", "annotations_missing", "no_predict_fn")
    assert json.dumps(rep) is not None
