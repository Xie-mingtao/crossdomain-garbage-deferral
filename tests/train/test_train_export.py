"""M03/M04 单测：微调落盘、mcd 复用、导出契约与校验/隔离（契约 C3/C4）。

用合成小图 + 32px 输入在 CPU 上快速跑通，不依赖任何数据下载。
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from analysis.validate_artifact import validate_artifact
from train import export_logits as EX
from train import finetune as FT


def _make_png(path, w=64, h=48, color=(30, 60, 90)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), color).save(path)


@pytest.fixture()
def dataset(tmp_path):
    raw = tmp_path / "raw"
    rng = np.random.default_rng(0)
    rows = []
    for split, n, tag in (("src_train", 8, "trashnet"), ("src_val", 4, "trashnet"),
                          ("src_test", 4, "trashnet")):
        for i in range(n):
            cls = i % 6
            p = raw / tag / f"class_{cls}" / f"{split}_{i}.png"
            _make_png(p, color=tuple(int(x) for x in rng.integers(0, 255, 3)))
            rows.append({
                "sample_id": f"{tag}/class_{cls}/{split}_{i}", "dataset_tag": tag,
                "rel_path": p.relative_to(raw).as_posix(), "class_id": cls,
                "orig_class": f"class_{cls}", "split_name": split,
                "file_sha1": hashlib.sha1(p.read_bytes()).hexdigest()[:16],
                "width": 64, "height": 48,
            })
    csv_path = tmp_path / "samples.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return raw, csv_path


def _cfg(tmp_path, method="msp", **over):
    cfg = {
        "method": method, "backbone": "efficientnet_b0", "pretrained": False,
        "image_size": 32, "epochs": 1, "batch_size": 2, "lr": 0.001,
        "weight_decay": 0.0, "early_stop_patience": 1, "amp": False, "num_workers": 0,
        "label_smoothing": 0.0, "members": 3, "member_seed_offsets": [0, 1, 2],
        "mcd_samples": 3, "export": {"onnx": False, "opset": 17},
        "log_dir": str(tmp_path / "train_logs"),
    }
    cfg.update(over)
    return cfg


class TestFinetune:
    def test_train_msp_writes_weights_and_log(self, dataset, tmp_path):
        raw, csv_path = dataset
        wdir = tmp_path / "weights"
        cfg = _cfg(tmp_path)
        code = FT.train_one(cfg, 0, csv_path, raw, wdir, limit_train=8, limit_val=4)
        assert code == 0
        sides = list(wdir.glob("*.json"))
        assert len(sides) == 1
        meta = json.loads(sides[0].read_text(encoding="utf-8"))
        assert meta["method"] == "msp" and meta["seed"] == 0
        assert 0.0 <= meta["best_val_acc"] <= 1.0
        assert Path(meta["weights_path"]).is_file()
        assert (tmp_path / "train_logs" / f"{meta['run_id']}.jsonl").exists()

    def test_mcd_reuses_msp_weights(self, dataset, tmp_path):
        raw, csv_path = dataset
        wdir = tmp_path / "weights"
        assert FT.train_one(_cfg(tmp_path), 0, csv_path, raw, wdir,
                            limit_train=8, limit_val=4) == 0
        code = FT.train_one(_cfg(tmp_path, method="mcd"), 0, csv_path, raw, wdir)
        assert code == 0
        mcd_side = next(p for p in wdir.glob("*.json")
                        if json.loads(p.read_text(encoding="utf-8"))["method"] == "mcd")
        meta = json.loads(mcd_side.read_text(encoding="utf-8"))
        assert meta["reuse_of"] and Path(meta["weights_path"]).is_file()

    def test_mcd_without_msp_returns_2(self, dataset, tmp_path):
        raw, csv_path = dataset
        assert FT.train_one(_cfg(tmp_path, method="mcd"), 0, csv_path, raw,
                            tmp_path / "empty_weights") == 2


class TestExport:
    @pytest.fixture()
    def trained(self, dataset, tmp_path):
        raw, csv_path = dataset
        wdir = tmp_path / "weights"
        cfg = _cfg(tmp_path)
        assert FT.train_one(cfg, 0, csv_path, raw, wdir, limit_train=8, limit_val=4) == 0
        return raw, csv_path, wdir, cfg

    def test_export_msp_passes_validator_and_index(self, trained, tmp_path):
        raw, csv_path, wdir, cfg = trained
        out = tmp_path / "runs"
        code = EX.export_one(cfg, 0, "src_test", csv_path, raw, wdir, out, limit=4)
        assert code == 0
        npz = next(out.glob("*.npz"))
        rep = validate_artifact(npz, samples_csv=csv_path)
        assert rep.ok, rep.summary()
        with np.load(npz, allow_pickle=False) as d:
            assert d["logits"].shape == (1, 4, 6)
            assert d["method"].item() == "msp"
            assert str(d["meta_run_id"]) == npz.stem          # 勘误 E-003：不得截断
            assert str(d["config_hash"]) in npz.stem
        index = out / "index.csv"
        assert index.exists() and npz.stem in index.read_text(encoding="utf-8")

    def test_export_mcd_fields_and_logprob_equivalence(self, trained, tmp_path):
        raw, csv_path, wdir, cfg = trained
        mcd_cfg = _cfg(tmp_path, method="mcd")
        out = tmp_path / "runs_mcd"
        assert EX.export_one(mcd_cfg, 0, "src_test", csv_path, raw, wdir, out, limit=4) == 0
        npz = next(out.glob("*.npz"))
        rep = validate_artifact(npz, samples_csv=csv_path)
        assert rep.ok, rep.summary()
        with np.load(npz, allow_pickle=False) as d:
            assert d["logits"].shape == (1, 4, 6)
            assert d["mcd_probs_all"].shape == (3, 4, 6)
            assert int(d["mcd_T"]) == 3
            from analysis.lib.probs import to_probs
            p1 = to_probs(np.asarray(d["logits"]))[0]
            p2 = np.asarray(d["mcd_probs_all"], dtype=np.float64).mean(axis=0)
            assert np.max(np.abs(p1 - p2)) < 1e-5

    def test_export_ens_members(self, dataset, tmp_path):
        raw, csv_path = dataset
        wdir = tmp_path / "weights"
        base = _cfg(tmp_path, method="ens")
        for seed in (0, 1, 2):
            assert FT.train_one(base, seed, csv_path, raw, wdir,
                                limit_train=8, limit_val=4) == 0
        out = tmp_path / "runs_ens"
        assert EX.export_one(base, 0, "src_val", csv_path, raw, wdir, out, limit=4) == 0
        npz = next(out.glob("*.npz"))
        rep = validate_artifact(npz, samples_csv=csv_path)
        assert rep.ok, rep.summary()
        with np.load(npz, allow_pickle=False) as d:
            assert d["logits"].shape == (3, 4, 6)
            assert list(d["member_seeds"]) == [0, 1, 2]

    def test_export_missing_weights_returns_2(self, dataset, tmp_path):
        raw, csv_path = dataset
        with pytest.raises(FT.TrainInputError):
            EX.export_one(_cfg(tmp_path), 0, "src_test", csv_path, raw,
                          tmp_path / "empty", tmp_path / "runs", limit=4)

    def test_export_quarantines_on_validation_failure(self, trained, tmp_path, monkeypatch):
        raw, csv_path, wdir, cfg = trained
        out = tmp_path / "runs"   # 非默认 out_dir -> 隔离区落在 out/_quarantine（不污染 artifacts/）

        class _FakeRep:
            ok = False
            failed = ["V10"]
            def summary(self):
                return "FAIL fake"

        monkeypatch.setattr(EX, "validate_artifact", lambda *a, **k: _FakeRep())
        code = EX.export_one(cfg, 0, "src_test", csv_path, raw, wdir, out, limit=4)
        assert code == 2
        assert list((out / "_quarantine").glob("*.npz"))
        assert not list(out.glob("*.npz"))


class TestConfigGuards:
    def test_finetune_bad_config_exit4(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("method: msp\nbogus_key: 1\n", encoding="utf-8")
        assert FT.main(["--config", str(p), "--seed", "0"]) == 4

    def test_export_bad_config_exit4(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(_cfg(tmp_path, method="nope")), encoding="utf-8")
        assert EX.main(["--config", str(p), "--seed", "0", "--split", "src_test"]) == 4
