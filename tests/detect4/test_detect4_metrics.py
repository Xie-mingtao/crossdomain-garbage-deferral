"""指标: 自实现 IoU / 贪心匹配 / VOC AP, 全部与手算答案逐位比对。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tools.eval_detect4 import (
    box_iou_xyxy,
    best_f1_point,
    evaluate_detections,
    match_predictions,
    voc_ap,
    xyxy_to_xywh,
)


def test_box_iou_hand_computed():
    a = [[0.0, 0.0, 10.0, 10.0]]
    assert box_iou_xyxy(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou_xyxy(a, [[20.0, 20.0, 30.0, 30.0]])[0, 0] == pytest.approx(0.0)
    # 10x10 与右移 5px 的 10x10: 交 50, 并 150 -> 1/3
    assert box_iou_xyxy(a, [[5.0, 0.0, 15.0, 10.0]])[0, 0] == pytest.approx(1.0 / 3.0)
    # 包含: 10x10 在 20x20 内 -> 100/400
    assert box_iou_xyxy(a, [[0.0, 0.0, 20.0, 20.0]])[0, 0] == pytest.approx(0.25)
    # 相切 -> 0
    assert box_iou_xyxy(a, [[10.0, 0.0, 20.0, 10.0]])[0, 0] == pytest.approx(0.0)
    # 形状与空输入
    matrix = box_iou_xyxy([[0, 0, 1, 1], [0, 0, 2, 2]], [[0, 0, 1, 1]])
    assert matrix.shape == (2, 1)
    assert box_iou_xyxy([], []).shape == (0, 0)
    assert box_iou_xyxy([[0, 0, 1, 1]], []).shape == (1, 0)


def test_match_predictions_greedy_and_one_to_one():
    gt = [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]
    preds = [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [21.0, 21.0, 31.0, 31.0]]
    scores = [0.9, 0.8, 0.7]
    matches = match_predictions(preds, scores, gt, 0.5)
    # 顺序 = 分数降序; 第 1 个命中 gt0, 第 2 个重复检测 -> FP, 第 3 个命中 gt1
    assert matches == [(0, 0), (1, -1), (2, 1)]
    # 每个 GT 只能匹配一次, 高 IoU 优先
    matches2 = match_predictions([[0, 0, 10, 10], [1, 0, 11, 10]], [0.5, 0.9], [[0, 0, 10, 10]], 0.5)
    assert matches2 == [(1, 0), (0, -1)]
    # 空 GT / 空预测
    assert match_predictions([], [], gt, 0.5) == []
    assert match_predictions(preds, scores, [], 0.5) == [(0, -1), (1, -1), (2, -1)]
    # 阈值边界: IoU 恰好 0.5 (shift 5 于 20x20 -> 300/500) 应判为 TP
    assert box_iou_xyxy([[0, 0, 20, 20]], [[5, 0, 25, 20]])[0, 0] == pytest.approx(0.6)
    assert box_iou_xyxy([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1.0 / 3.0)


def test_voc_ap_hand_computed():
    # 完美预测
    assert voc_ap([1.0], [1.0]) == pytest.approx(1.0)
    # 1 GT + 2 检测 (先 TP 后 FP): PR 曲线 (1,1),(0.5,1) -> AP 1.0
    assert voc_ap([1.0, 1.0], [1.0, 0.5]) == pytest.approx(1.0)
    # 2 GT 只召回 1 个 -> 0.5
    assert voc_ap([0.5], [1.0]) == pytest.approx(0.5)
    # 先 FP 后 TP -> 0.5
    assert voc_ap([0.0, 1.0], [0.0, 0.5]) == pytest.approx(0.5)
    # 空 -> 0.0
    assert voc_ap([], []) == pytest.approx(0.0)
    # 全错 -> 0.0
    assert voc_ap([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)


def test_best_f1_point():
    precision, recall, f1 = best_f1_point([1.0, 1.0], [1.0, 0.5])
    assert (precision, recall) == pytest.approx((1.0, 1.0))
    assert f1 == pytest.approx(1.0)
    precision, recall, f1 = best_f1_point([0.0, 1.0], [0.0, 0.5])
    assert precision == pytest.approx(0.5) and recall == pytest.approx(1.0)
    assert f1 == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert best_f1_point([], []) == (0.0, 0.0, 0.0)


def test_evaluate_detections_end_to_end_hand_computed():
    predictions = [
        {"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10]], dtype=float),
         "scores": np.array([0.9, 0.5, 0.8]), "labels": np.array([1, 1, 4])},
        {"boxes": np.array([[0, 0, 10, 10]], dtype=float),
         "scores": np.array([0.7]), "labels": np.array([4])},
    ]
    ground_truths = [
        {"boxes": np.array([[0, 0, 10, 10]], dtype=float), "labels": np.array([1])},
        {"boxes": np.array([[0, 0, 10, 10]], dtype=float), "labels": np.array([4])},
    ]
    report = evaluate_detections(predictions, ground_truths, num_classes=5, iou_threshold=0.5)
    by_class = {row["class"]: row for row in report["classes"]}
    assert by_class["recyclable"]["n_gt"] == 1 and by_class["recyclable"]["n_pred"] == 2
    assert by_class["recyclable"]["tp"] == 1 and by_class["recyclable"]["fp"] == 1
    assert by_class["recyclable"]["ap50"] == pytest.approx(1.0)
    assert by_class["recyclable"]["precision"] == pytest.approx(1.0)
    assert by_class["recyclable"]["recall"] == pytest.approx(1.0)
    assert by_class["residual"]["ap50"] == pytest.approx(0.5)
    assert by_class["residual"]["precision"] == pytest.approx(0.5)
    assert by_class["residual"]["recall"] == pytest.approx(1.0)
    assert by_class["residual"]["fn"] == 0
    assert math.isnan(by_class["hazardous"]["ap50"])
    assert by_class["hazardous"]["n_gt"] == 0
    # 无 GT 的类不计入 mAP: (1.0 + 0.5) / 2
    assert report["map50"] == pytest.approx(0.75)
    assert report["n_images"] == 2
    assert len(report["pr_curves"]["recyclable"]["recall"]) == 2


def test_evaluate_detections_no_gt_at_all_is_nan():
    report = evaluate_detections([], [], num_classes=5, iou_threshold=0.5)
    assert math.isnan(report["map50"])
    assert all(math.isnan(row["ap50"]) for row in report["classes"])


def test_evaluate_detections_iou_threshold_matters():
    predictions = [{"boxes": np.array([[5, 0, 15, 10]], dtype=float),
                    "scores": np.array([0.9]), "labels": np.array([1])}]
    ground_truths = [{"boxes": np.array([[0, 0, 10, 10]], dtype=float), "labels": np.array([1])}]
    strict = evaluate_detections(predictions, ground_truths, num_classes=5, iou_threshold=0.5)
    assert strict["classes"][0]["ap50"] == pytest.approx(0.0)  # IoU=1/3 < 0.5 -> 全 FP
    loose = evaluate_detections(predictions, ground_truths, num_classes=5, iou_threshold=0.3)
    assert loose["classes"][0]["ap50"] == pytest.approx(1.0)


def test_evaluate_detections_rejects_length_mismatch():
    with pytest.raises(Exception):
        evaluate_detections([{}], [], num_classes=5)


def test_xyxy_to_xywh_contract():
    assert xyxy_to_xywh([[10.0, 20.0, 30.0, 60.0]]) == [[10.0, 20.0, 20.0, 40.0]]
    assert xyxy_to_xywh([]) == []
    out = xyxy_to_xywh([[5, 5, 4, 4]])
    assert out == [[5.0, 5.0, 0.0, 0.0]], "反向框应被夹到 0 宽高而不是负数"
