"""M02 单测：data.validate 的直通与 8 类人为破坏场景（契约 §1.2/§1.3、C2）。

所有场景都用合成目录树 + `data.prepare` 产出的真实 splits 做底，
再用"改一行 CSV / 改一个文件 / 改 manifest"的方式注入破坏，
断言对应检查项失败且退出码/报告语义正确。
"""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from PIL import Image

from data.prepare import SPLIT_NAMES, prepare
from data.validate import CSV_COLUMNS, main, validate_splits

TRASHNET_DIRS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
REALWASTE_DIRS = ["Cardboard", "Glass", "Metal", "Paper", "Plastic",
                  "Miscellaneous Trash", "Food Organics", "Vegetation", "Textile Trash"]
PER_CLASS = 4


def _make_png(path, w=8, h=6, color=(10, 20, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), color).save(path)


@pytest.fixture()
def prepared(tmp_path):
    raw = tmp_path / "raw"
    for cls in TRASHNET_DIRS:
        for i in range(PER_CLASS):
            _make_png(raw / "trashnet" / cls / f"t_{cls}_{i}.png")
    for cls in REALWASTE_DIRS:
        for i in range(PER_CLASS):
            _make_png(raw / "realwaste" / cls / f"r_{cls}_{i}.png")
    splits = tmp_path / "splits"
    prepare(raw, splits, split_seed=0, created_at="2026-10-02T00:00:00Z")
    return raw, splits


def _read_rows(splits):
    with open(splits / "samples.csv", encoding="utf-8", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def _write_rows(splits, rows, sync_manifest=True):
    with open(splits / "samples.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    if sync_manifest:                      # 让 D10 不因改 CSV 而连带失败，隔离被测检查项
        mp = splits / "split_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["samples_csv_sha1"] = hashlib.sha1((splits / "samples.csv").read_bytes()).hexdigest()
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def _codes(rep):
    return {c.code for c in rep.failed}


class TestPass:
    def test_valid_splits_pass(self, prepared):
        raw, splits = prepared
        rep = validate_splits(splits, raw)
        assert rep.ok, rep.summary()
        assert len(rep.checks) == 10


class TestCorruption:
    def test_duplicate_sample_id(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        rows[1]["sample_id"] = rows[0]["sample_id"]
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D3" in _codes(rep)

    def test_sha1_mismatch_after_file_tamper(self, prepared):
        raw, splits = prepared
        target = rows = _read_rows(splits)[0]
        f = raw / target["rel_path"]
        _make_png(f, color=(200, 10, 10))          # 同尺寸、内容变 -> 仅 sha 变
        rep = validate_splits(splits, raw)
        assert "D7" in _codes(rep)

    def test_size_mismatch_with_fixed_sha(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        target = rows[0]
        f = raw / target["rel_path"]
        _make_png(f, w=10, h=7, color=(1, 2, 3))
        target["file_sha1"] = hashlib.sha1(f.read_bytes()).hexdigest()[:16]
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw)
        assert "D8" in _codes(rep)
        assert "D7" not in _codes(rep)

    def test_split_union_break(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        victim = next(r for r in rows if r["split_name"] == "src_val")
        victim["split_name"] = "tgt_val"           # trashnet 样本进入目标域
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D5" in _codes(rep)

    def test_ood_label_equivalence_break(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        victim = next(r for r in rows if r["split_name"] == "src_train")
        victim["class_id"] = "-1"                  # 标签 -1 但 split 不是 ood_test
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D4" in _codes(rep)

    def test_manifest_count_tamper(self, prepared):
        raw, splits = prepared
        mp = splits / "split_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["counts"]["by_split"]["src_train"] += 1
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        rep = validate_splits(splits, raw, check_images=False)
        assert "D9" in _codes(rep)

    def test_class_mapping_break(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        victim = next(r for r in rows if r["class_id"] == "0")
        victim["orig_class"] = "Batteries"         # class_id 与原始类名不再一致
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D6" in _codes(rep)

    def test_ood_class_not_in_exclusion_list(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        victim = next(r for r in rows if r["class_id"] == "-1")
        victim["orig_class"] = "Cardboard"         # OOD 行伪装成可映射类
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D6" in _codes(rep)

    def test_empty_split(self, prepared):
        raw, splits = prepared
        rows = _read_rows(splits)
        for r in rows:
            if r["split_name"] == "tgt_test":
                r["split_name"] = "tgt_val"
        _write_rows(splits, rows)
        rep = validate_splits(splits, raw, check_images=False)
        assert "D4" in _codes(rep)

    def test_missing_artifacts(self, tmp_path):
        rep = validate_splits(tmp_path / "nowhere", tmp_path / "raw")
        assert "D1" in _codes(rep)


class TestCLI:
    def _cfg(self, tmp_path):
        p = tmp_path / "data.yaml"
        p.write_text("data:\n  raw_root: data/raw\n  out_dir: data/splits\n", encoding="utf-8")
        return p

    def test_cli_pass_and_fail(self, prepared, tmp_path):
        raw, splits = prepared
        cfg = self._cfg(tmp_path)
        assert main(["--config", str(cfg), "--raw-root", str(raw),
                     "--splits-dir", str(splits), "--skip-image-check"]) == 0
        rows = _read_rows(splits)
        rows[1]["sample_id"] = rows[0]["sample_id"]
        _write_rows(splits, rows)
        assert main(["--config", str(cfg), "--raw-root", str(raw),
                     "--splits-dir", str(splits), "--skip-image-check", "--dry-run"]) == 2

    def test_cli_bad_config(self, tmp_path):
        missing = tmp_path / "nope.yaml"
        assert main(["--config", str(missing)]) == 4

    def test_cli_unknown_config_key(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("data:\n  raw_root: data/raw\n  bogus: 1\n", encoding="utf-8")
        assert main(["--config", str(p)]) == 4
