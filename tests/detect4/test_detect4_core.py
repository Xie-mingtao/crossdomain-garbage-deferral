"""核心: 模型头 / 数据集契约 / collate / checkpoint 契约 / 冒烟配置 / 推理。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from tools.eval_detect4 import (
    CLASSES,
    COARSE_TO_ID,
    DEFAULT_CKPT,
    DEFAULT_FIGURE,
    DEFAULT_TABLE,
    IMAGE_SIZE,
    MODEL_NAME,
    NUM_CLASSES,
    REQUIRED_META_KEYS,
    TacoDetectionDataset,
    build_model,
    collate_detections,
    load_checkpoint,
    load_model_from_checkpoint,
    plot_pr_curves,
    predict_images,
    print_report,
    run_inference,
    save_checkpoint,
    write_map_table,
)
from tools.train_detect4 import (
    SMOKE_BATCH,
    SMOKE_LIMIT,
    apply_smoke_defaults,
    checkpoint_meta,
    parse_args,
    resolve_artifact_paths,
    train_one_epoch,
)

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def default_model():
    return build_model(num_classes=NUM_CLASSES, weights="none")


@pytest.fixture()
def small_model():
    model = build_model(num_classes=NUM_CLASSES, weights="none", min_size=64, max_size=64)
    model.eval()
    return model


def _write_image(path: Path, size=(96, 128), color=(120, 130, 140)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def _write_pattern(path: Path, size=(100, 40)) -> Path:
    """左右不对称的渐变图: 只有真正做了水平镜像才会与原件不同。"""
    width, height = size
    ramp = np.arange(width, dtype=np.uint8)[None, :].repeat(height, axis=0)
    arr = np.stack([ramp, np.full_like(ramp, 40), (255 - ramp)], axis=-1)
    Image.fromarray(arr).save(path)
    return path


def _item(image_id: int, file_name: str, width: int, height: int, boxes, labels) -> dict:
    names = [CLASSES[label] for label in labels]
    return {
        "image_id": image_id, "file_name": file_name, "width": width, "height": height,
        "boxes": [tuple(float(v) for v in box) for box in boxes],
        "labels": [int(v) for v in labels],
        "coarse_names": names, "cat_names": ["x"] * len(boxes), "n_boxes": len(boxes),
        "class_counts": {name: names.count(name) for name in CLASSES[1:]},
    }


def test_model_head_is_five_class_and_input_is_320(default_model):
    assert list(CLASSES) == ["background", "recyclable", "hazardous", "kitchen", "residual"]
    assert COARSE_TO_ID == {"recyclable": 1, "hazardous": 2, "kitchen": 3, "residual": 4}
    assert NUM_CLASSES == 5
    assert IMAGE_SIZE == 320
    assert MODEL_NAME == "fasterrcnn_mobilenet_v3_large_320_fpn"
    assert default_model.roi_heads.box_predictor.cls_score.out_features == 5
    assert default_model.roi_heads.box_predictor.bbox_pred.out_features == 20
    assert tuple(default_model.transform.min_size) == (320,)
    assert default_model.transform.max_size == 640


def test_artifact_paths_follow_lead_naming_and_smoke_suffix():
    args = parse_args([])
    paths = resolve_artifact_paths(args)
    assert paths["ckpt"] == Path(DEFAULT_CKPT)
    assert paths["split"].as_posix().endswith("artifacts/clf4/tables/T13_detect4_split.csv")
    assert paths["table"].as_posix().endswith("artifacts/clf4/tables/T14_detect4_map.csv")
    assert Path(DEFAULT_TABLE).as_posix().endswith("T14_detect4_map.csv")
    assert paths["figure"].as_posix().endswith("artifacts/clf4/figures/F9_detect4_pr.png")
    assert Path(DEFAULT_FIGURE).as_posix().endswith("F9_detect4_pr.png")

    smoke_args = parse_args(["--smoke"])
    apply_smoke_defaults(smoke_args)
    smoke = resolve_artifact_paths(smoke_args)
    assert smoke_args.epochs == 1 and smoke_args.batch == SMOKE_BATCH
    assert smoke_args.limit == SMOKE_LIMIT and smoke_args.report is False
    assert smoke["ckpt"].name.endswith("_smoke.pt")
    assert smoke["split"].name.endswith("_smoke.csv")
    assert smoke["table"].name.endswith("_smoke.csv")
    assert smoke["figure"].name.endswith("_smoke.png")
    assert "_smoke" not in Path(DEFAULT_CKPT).name, "冒烟不得覆盖正式 checkpoint 名"


def test_checkpoint_meta_contract():
    meta = checkpoint_meta(0.123456789, 7)
    assert set(meta) == set(REQUIRED_META_KEYS)
    assert meta["classes"] == list(CLASSES) and isinstance(meta["classes"], list)
    assert meta["image_size"] == 320 and isinstance(meta["image_size"], int)
    assert meta["model"] == MODEL_NAME
    assert isinstance(meta["map50"], float) and isinstance(meta["epochs"], int)
    assert isinstance(meta["trained_at"], str) and "T" in meta["trained_at"]
    assert isinstance(meta["code_commit"], str)
    assert checkpoint_meta(float("nan"), 1)["map50"] == 0.0, "NaN 必须落成可 JSON 化的 float"


def test_dataset_returns_torchvision_contract(tmp_dir):
    _write_image(tmp_dir / "a.png", (96, 128))
    item = _item(3, "a.png", 96, 128, [[10, 20, 40, 80], [1, 2, 5, 6]], [1, 4])
    dataset = TacoDetectionDataset([item], raw_root=tmp_dir, hflip=False, seed=0)
    image, target = dataset[0]
    assert image.shape == (3, 128, 96) and image.dtype == torch.float32
    assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
    assert target["boxes"].shape == (2, 4) and target["boxes"].dtype == torch.float32
    assert target["labels"].tolist() == [1, 4] and target["labels"].dtype == torch.int64
    assert target["boxes"][0].tolist() == [10.0, 20.0, 40.0, 80.0]
    assert target["image_id"].tolist() == [3]
    assert target["area"].tolist() == [30.0 * 60.0, 4.0 * 4.0]
    assert target["iscrowd"].tolist() == [0, 0]


def test_dataset_clamps_out_of_bounds_boxes(tmp_dir):
    _write_image(tmp_dir / "a.png", (100, 100))
    item = _item(1, "a.png", 100, 100, [[-20, -10, 50, 50], [90, 90, 200, 200]], [1, 4])
    image, target = TacoDetectionDataset([item], raw_root=tmp_dir)[0]
    assert target["boxes"].shape[0] == 2
    assert target["boxes"][0].tolist() == [0.0, 0.0, 50.0, 50.0]
    assert target["boxes"][1].tolist() == [90.0, 90.0, 100.0, 100.0]


def test_dataset_hflip_keeps_image_and_boxes_consistent(tmp_dir):
    src = _write_pattern(tmp_dir / "a.png", (100, 40))
    original = np.asarray(Image.open(src).convert("RGB"), dtype=np.uint8)
    assert not np.array_equal(original, original[:, ::-1]), "测试图必须左右不对称"
    item = _item(1, "a.png", 100, 40, [[10, 5, 30, 35]], [1])
    seen = set()
    for seed in range(20):
        dataset = TacoDetectionDataset([item], raw_root=tmp_dir, hflip=True, seed=seed)
        image, target = dataset[0]
        arr = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        box = target["boxes"][0].tolist()
        if np.array_equal(arr, original):
            assert box == [10.0, 5.0, 30.0, 35.0], "未翻转图像必须保留原框"
            seen.add(False)
        else:
            assert np.array_equal(arr, original[:, ::-1]), "翻转图像必须是水平镜像"
            assert box == [70.0, 5.0, 90.0, 35.0], "镜像后框必须同步翻转 (x1=width-x2)"
            seen.add(True)
    assert seen == {False, True}, "20 个 seed 中应同时出现翻转与不翻转"


def test_collate_detections():
    images = [torch.zeros(3, 8, 8), torch.ones(3, 8, 8)]
    targets = [{"boxes": torch.zeros(1, 4)}, {"boxes": torch.zeros(2, 4)}]
    batched_images, batched_targets = collate_detections(list(zip(images, targets)))
    assert len(batched_images) == 2 and len(batched_targets) == 2
    assert batched_targets[1]["boxes"].shape == (2, 4)


def test_checkpoint_roundtrip_and_loader(tmp_dir, small_model):
    meta = checkpoint_meta(0.42, 3)
    path = save_checkpoint(tmp_dir / "m.pt", small_model.state_dict(), meta)
    state, loaded = load_checkpoint(path)
    assert set(loaded) == set(REQUIRED_META_KEYS) and loaded["map50"] == 0.42
    assert set(state) == set(small_model.state_dict())
    model, meta2 = load_model_from_checkpoint(path, device="cpu", score_thresh=0.01)
    assert meta2["epochs"] == 3
    assert model.roi_heads.score_thresh == 0.01
    assert model.roi_heads.box_predictor.cls_score.out_features == 5
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert set(payload) == {"state_dict", "meta"}
    json.dumps(payload["meta"])


def test_load_checkpoint_rejects_bad_payload(tmp_dir):
    bad = tmp_dir / "bad.pt"
    torch.save({"state_dict": {}, "meta": {"classes": list(CLASSES)}}, bad)
    with pytest.raises(Exception):
        load_checkpoint(bad)
    missing = tmp_dir / "nope.pt"
    with pytest.raises(Exception):
        load_checkpoint(missing)


def test_train_one_epoch_runs_and_reports_finite_loss(tmp_dir):
    _write_image(tmp_dir / "a.png", (80, 80))
    _write_image(tmp_dir / "b.png", (80, 80))
    items = [
        _item(1, "a.png", 80, 80, [[5, 5, 40, 40]], [1]),
        _item(2, "b.png", 80, 80, [[10, 10, 60, 60]], [4]),
    ]
    dataset = TacoDetectionDataset(items, raw_root=tmp_dir, hflip=False, seed=0)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_detections)
    model = build_model(num_classes=NUM_CLASSES, weights="none", min_size=64, max_size=64)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=1e-4, momentum=0.9)
    args = parse_args(["--device", "cpu", "--epochs", "1"])
    losses, steps = train_one_epoch(model, loader, optimizer, _NoScalerForTest(), "cpu", args, 1, False)
    assert steps == 1
    assert np.isfinite(losses["total"]) and losses["total"] > 0
    assert "loss_objectness" in losses and "loss_box_reg" in losses


class _NoScalerForTest:
    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None


def test_run_inference_and_predict_images_contract(tmp_dir, small_model):
    _write_image(tmp_dir / "a.png", (96, 128))
    item = _item(5, "a.png", 96, 128, [[10, 20, 50, 90]], [1])
    dataset = TacoDetectionDataset([item], raw_root=tmp_dir)
    predictions, ground_truths = run_inference(small_model, dataset, device="cpu",
                                               batch_size=1, score_thresh=0.005)
    assert len(predictions) == len(ground_truths) == 1
    assert predictions[0]["boxes"].shape[1] == 4
    assert ground_truths[0]["labels"].tolist() == [1]
    boxes = predictions[0]["boxes"]
    if len(boxes):
        assert boxes[:, 0].min() >= -1.0 and boxes[:, 2].max() <= 96.0 + 1.0
    results = predict_images(small_model, [tmp_dir / "a.png"], device="cpu", score_thresh=0.005)
    assert results[0]["width"] == 96 and results[0]["height"] == 128
    for det in results[0]["detections"]:
        assert det["class"] in CLASSES[1:]
        assert det["box_xywh"][2] >= 0.0 and det["box_xywh"][3] >= 0.0


def _sample_report() -> dict:
    """迷你报告: 一类有 GT, 一类无 GT (AP=nan)。"""
    return {
        "iou_threshold": 0.5, "n_images": 3, "map50": 0.5,
        "classes": [
            {"class": "recyclable", "class_id": 1, "ap50": 0.75, "precision": 0.8, "recall": 0.6,
             "f1": 0.6857, "n_gt": 5, "n_pred": 7, "tp": 3, "fp": 4, "fn": 2, "images_with_gt": 2},
            {"class": "hazardous", "class_id": 2, "ap50": float("nan"), "precision": 0.0,
             "recall": 0.0, "f1": 0.0, "n_gt": 0, "n_pred": 0, "tp": 0, "fp": 0, "fn": 0,
             "images_with_gt": 0},
        ],
        "pr_curves": {"recyclable": {"recall": [0.6], "precision": [0.8], "ap50": 0.75},
                      "hazardous": {"recall": [], "precision": [], "ap50": float("nan")}},
    }


def test_write_map_table_and_print_report(tmp_dir, capsys):
    report = _sample_report()
    path = write_map_table(tmp_dir / "T14_detect4_map.csv", report)
    text = path.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    assert lines[0].startswith("class,class_id,ap50,precision,recall,f1,n_gt")
    assert lines[1].startswith("recyclable,1,0.750000")
    assert lines[2].startswith("hazardous,2,nan")
    assert lines[3].startswith("macro,-1,0.500000")
    assert all(len(line.split(",")) == len(lines[0].split(",")) for line in lines)
    print_report(report, split_name="val")
    out = capsys.readouterr().out
    assert "mAP@0.5" in out and "recyclable" in out


def test_plot_pr_curves_writes_png(tmp_dir):
    path = plot_pr_curves(tmp_dir / "F9_detect4_pr.png", _sample_report())
    assert path.is_file() and path.stat().st_size > 5000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_repo_root_and_defaults_are_consistent():
    assert (REPO / "tools" / "train_detect4.py").is_file()
    assert (REPO / "tools" / "eval_detect4.py").is_file()
