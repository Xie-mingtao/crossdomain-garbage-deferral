"""tests/clf4：模型结构 / 冻结开关 / 冒烟训练 / 导出 与 评估素材 单测。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from clf4 import models as Mo                      # noqa: E402
from clf4.data import load_samples                 # noqa: E402
from clf4.prepare import prepare                   # noqa: E402
from clf4.synth import make_synthetic_tree         # noqa: E402


# ---------------------------------------------------------------- GC 块
def test_global_context_block_preserves_shape_and_ratio():
    blk = Mo.GlobalContextBlock(32, ratio=16)
    x = torch.randn(2, 32, 16, 16)
    y = blk(x)
    assert tuple(y.shape) == tuple(x.shape)
    assert blk.hidden == 2
    assert blk.attn[0].out_channels == 2
    assert blk.transform.out_channels == 32


def test_global_context_block_hidden_floor_is_one():
    blk = Mo.GlobalContextBlock(8, ratio=16)        # 8//16 = 0 -> max(1,0) = 1
    assert blk.hidden == 1
    assert tuple(blk(torch.randn(1, 8, 4, 4)).shape) == (1, 8, 4, 4)


def test_channel_layer_norm_normalises_over_chw():
    ln = Mo.ChannelLayerNorm(6)
    x = torch.randn(3, 6, 5, 5) * 4 + 7
    y = ln(x)
    assert abs(float(y.mean().detach())) < 1e-4
    assert abs(float(y.std().detach()) - 1.0) < 1e-2


# ---------------------------------------------------------------- GCNet-EB3
def test_gcnet_eb3_structure_and_forward():
    m = Mo.build_model("gcnet_eb3", n_classes=4, pretrained=False)
    assert m.gc_after == [2, 3, 4, 5, 6, 7]
    assert len(m.gc_blocks) == 6
    assert [b.channels for b in m.gc_blocks] == [Mo.GC_CHANNELS[i] for i in m.gc_after]
    m.eval()
    with torch.no_grad():
        logits, emb = m.forward_embed(torch.zeros(2, 3, 96, 96))
    assert tuple(logits.shape) == (2, 4)
    assert tuple(emb.shape) == (2, 1536)
    assert m.feature_dim == 1536


def test_gcnet_param_increment_is_small_and_bounded():
    gc = Mo.build_model("gcnet_eb3", pretrained=False)
    base = Mo.build_model("efficientnet_b3", pretrained=False)
    n_gc = sum(p.numel() for p in gc.parameters())
    n_b3 = sum(p.numel() for p in base.parameters())
    delta = n_gc - n_b3
    assert 0 < delta < 0.5e6          # 6 个 GC 块（含 transform）应远小于 0.5M


def test_baselines_output_shape_and_feature_dim():
    for name, dim in (("efficientnet_b3", 1536), ("efficientnet_b0", 1280),
                      ("resnet50", 2048), ("mobilenet_v3_large", 1280)):
        m = Mo.build_model(name, n_classes=4, pretrained=False).eval()
        with torch.no_grad():
            out = m(torch.zeros(2, 3, 96, 96))
            emb = m.embed(torch.zeros(2, 3, 96, 96))
        assert tuple(out.shape) == (2, 4), name
        assert tuple(emb.shape) == (2, dim), name


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        Mo.build_model("vit_huge", pretrained=False)


# ---------------------------------------------------------------- 冻结与差分 lr
def test_freeze_unfreeze_toggles():
    m = Mo.build_model("gcnet_eb3", pretrained=False)
    Mo.set_frozen(m, True)
    p1 = Mo.trainable_parameter_count(m)
    assert p1 > 0
    # 注意：GC 块的参数在 `net.<i>.*` 下也可见（同一 Parameter 对象），故按 id 判定
    keep = {id(p) for p in m.head.parameters()} | {id(p) for p in m.gc_blocks.parameters()}
    frozen_backbone = [p for p in m.parameters() if id(p) not in keep and p.requires_grad]
    assert frozen_backbone == []
    assert p1 == sum(p.numel() for p in m.parameters() if id(p) in keep)
    assert any(p.requires_grad for p in m.gc_blocks.parameters())
    Mo.set_frozen(m, False)
    p2 = Mo.trainable_parameter_count(m)
    assert p2 > p1 * 5
    assert all(p.requires_grad for p in m.parameters())


def test_parameter_groups_have_differential_lr():
    m = Mo.build_model("gcnet_eb3", pretrained=False)
    Mo.set_frozen(m, False)
    groups = Mo.parameter_groups(m, backbone_lr=1e-4, head_lr=1e-3)
    by = {g["name"]: g for g in groups}
    assert set(by) == {"backbone", "head"}
    assert by["backbone"]["lr"] == 1e-4 and by["head"]["lr"] == 1e-3
    head_ids = {id(p) for p in m.head.parameters()} | {id(p) for p in m.gc_blocks.parameters()}
    assert all(id(p) in head_ids for p in by["head"]["params"])
    assert all(id(p) not in head_ids for p in by["backbone"]["params"])


# ---------------------------------------------------------------- 端到端冒烟
@pytest.fixture(scope="module")
def smoke_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("c4") / "raw"
    make_synthetic_tree(root, per_class=8, size=40, seed=3)
    splits = root.parent / "splits"
    prepare(root, splits, seed=0)
    return {"raw": root, "samples": splits / "samples4.csv", "root": root.parent}


def test_train_smoke_writes_artifacts(smoke_dataset, tmp_path):
    from clf4.train import build_argparser, train_one
    out = tmp_path / "art"
    args = build_argparser().parse_args([
        "--model", "gcnet_eb3", "--samples", str(smoke_dataset["samples"]),
        "--raw", str(smoke_dataset["raw"]), "--out", str(out),
        "--image-size", "64", "--batch", "8", "--epochs1", "1", "--epochs2", "1",
        "--smoke", "--no-pretrained", "--limit-train", "24", "--num-workers", "0",
        "--device", "cpu"])
    log = train_one(args)
    run = out / "runs" / "gcnet_eb3-s0"
    for name in ("best.pt", "last.pt", "log.json", "curves.json", "test_logits.npz"):
        assert (run / name).is_file(), name
    assert log["status"] == "ok" and log["epochs_run"] >= 2
    assert (out / "runs" / "index.csv").is_file()
    with np.load(run / "test_logits.npz", allow_pickle=True) as z:
        assert z["logits"].shape[1] == 4
        assert len(z["labels"]) == len(z["logits"]) == len(z["sample_ids"])
    data = json.loads((run / "log.json").read_text(encoding="utf-8"))
    assert data["config"]["n_classes"] == 4 and data["device"] == "cpu"
    assert len(data["epochs"]) == log["epochs_run"]


def test_evaluate_and_export_smoke(smoke_dataset, tmp_path):
    from clf4.evaluate import evaluate
    from clf4.export_onnx import export
    from clf4.train import build_argparser, train_one
    out = tmp_path / "art"
    args = build_argparser().parse_args([
        "--model", "gcnet_eb3", "--samples", str(smoke_dataset["samples"]),
        "--raw", str(smoke_dataset["raw"]), "--out", str(out),
        "--image-size", "64", "--batch", "8", "--epochs1", "1", "--epochs2", "1",
        "--smoke", "--no-pretrained", "--limit-train", "24", "--num-workers", "0",
        "--device", "cpu"])
    train_one(args)
    summary = evaluate(str(out / "runs"), str(out), figures=True)
    assert summary["n_models"] == 1 and summary["best_model"] == "gcnet_eb3"
    assert (out / "tables" / "T8_model_comparison.csv").is_file()
    assert (out / "tables" / "T9_per_class_metrics.csv").is_file()
    assert (out / "tables" / "T10_confusion_gcnet_eb3.csv").is_file()
    assert (out / "figures" / "F8_1_model_comparison.png").is_file()
    rep = export("gcnet_eb3", str(out / "runs" / "gcnet_eb3-s0" / "best.pt"),
                 str(out / "models" / "gcnet_eb3.onnx"), image_size=64)
    assert rep["status"] == "ok"
    assert rep["delta_logits"] < 1e-4 and rep["delta_embedding"] < 1e-4
    assert rep["dynamic_batch"] == "ok"
    assert Path(rep["onnx"]).is_file()
    assert (out / "models" / "gcnet_eb3.json").is_file()


def test_run_id_for_tag_matches_retrain_script_contract():
    """D-32: run_id must carry the version tag so --out can be a shared root.

    tools/retrain_v3.ps1 relies on this exact naming to find the coarse weights at
    ``<root>/runs/gcnet_eb3-s0v3/best.pt`` instead of a nested ``runs/.../runs/...``
    path (the 2026-10-06 chain break).
    """
    from clf4.train import run_id_for

    assert run_id_for("gcnet_eb3", 0) == "gcnet_eb3-s0"
    assert run_id_for("gcnet_eb3", 0, "v3") == "gcnet_eb3-s0v3"
    assert run_id_for("gcnet_eb3", 0, "v3", fine=True) == "gcnet_eb3-s0v3-fine"
    assert run_id_for("gcnet_eb3", 2, "v3", fine=True) == "gcnet_eb3-s2v3-fine"
    # tag normalisation: leading dashes/whitespace must not produce '--' or a stray '-'
    assert run_id_for("gcnet_eb3", 1, "-v4-") == "gcnet_eb3-s1v4"
    assert run_id_for("gcnet_eb3", 1, "") == "gcnet_eb3-s1"
    assert run_id_for("gcnet_eb3", 1, "   ") == "gcnet_eb3-s1"
