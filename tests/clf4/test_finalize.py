"""`tools.clf4_finalize` 的选优/筛选/回填单测（全部离线，不碰真实产物）。"""

from __future__ import annotations

import json

import numpy as np

from tools import clf4_finalize as F


def make_run(root, name, *, best=True, logits=True, val_f1=None):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if best:
        (d / "best.pt").write_bytes(b"x")
    if logits:
        lg = np.zeros((8, 4), dtype=np.float32)
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        lg[np.arange(8), y] = 5.0                      # 完美预测 -> macro-F1 = 1.0
        np.savez(d / "test_logits.npz", logits=lg, labels=y)
    if val_f1 is not None:
        (d / "log.json").write_text(json.dumps({"best": {"val_macro_f1": val_f1}}, ensure_ascii=False),
                                    encoding="utf-8")
    return d


# ---------------------------------------------------------------- 筛选
def test_coarse_runs_excludes_fine_and_ft(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RUNS_DIR", tmp_path)
    make_run(tmp_path, "gcnet_eb3-s0")
    make_run(tmp_path, "gcnet_eb3-s1")
    make_run(tmp_path, "gcnet_eb3-s0-fine")                    # 12 类附录：排除
    make_run(tmp_path, "ft-20261005T090131Z-gcnet_eb3-s0")     # 纠正回流：排除
    make_run(tmp_path, "detect4_taco_smoke", best=False, logits=False)
    names = [d.name for d in F.coarse_runs()]
    assert names == ["gcnet_eb3-s0", "gcnet_eb3-s1"]


def test_fine_runs_only_picks_fine_with_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RUNS_DIR", tmp_path)
    make_run(tmp_path, "gcnet_eb3-s0")
    make_run(tmp_path, "gcnet_eb3-s0-fine", val_f1=0.81)
    make_run(tmp_path, "gcnet_eb3-s1-fine", best=False, logits=False)   # 无 best.pt：排除
    assert [d.name for d in F.fine_runs()] == ["gcnet_eb3-s0-fine"]


def test_run_without_test_logits_is_not_scorable(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RUNS_DIR", tmp_path)
    make_run(tmp_path, "gcnet_eb3-s2", logits=False)
    assert F.coarse_runs() == []
    assert F.test_macro_f1(tmp_path / "gcnet_eb3-s2") is None


# ---------------------------------------------------------------- 指标读取
def test_test_macro_f1_reads_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RUNS_DIR", tmp_path)
    d = make_run(tmp_path, "gcnet_eb3-s0")
    assert F.test_macro_f1(d) == 1.0


def test_val_macro_f1_missing_log_is_none(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    assert F.val_macro_f1(d) is None
    (d / "log.json").write_text('{"best": {}}', encoding="utf-8")
    assert F.val_macro_f1(d) is None


# ---------------------------------------------------------------- 选优
def test_best_seed_is_by_test_macro_f1(tmp_path, monkeypatch):
    """构造两个 seed：一个完美、一个有一处错 -> 应选完美者。"""
    monkeypatch.setattr(F, "RUNS_DIR", tmp_path)
    good = make_run(tmp_path, "gcnet_eb3-s0")
    bad = make_run(tmp_path, "gcnet_eb3-s1")
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    lg = np.zeros((8, 4), dtype=np.float32)
    lg[np.arange(8), y] = 5.0
    lg[2] = np.array([9.0, 0.0, 0.0, 0.0], dtype=np.float32)   # 真值 1 被判成 0
    np.savez(bad / "test_logits.npz", logits=lg, labels=y)
    scored = sorted([(F.test_macro_f1(d), d) for d in F.coarse_runs()], key=lambda t: t[0], reverse=True)
    assert scored[0][1].name == "gcnet_eb3-s0"
    assert F.test_macro_f1(good) > F.test_macro_f1(bad)


# ---------------------------------------------------------------- 回填
CFG = """model:
  run_id: "x"
classifier4:
  enabled: true
  fine_enabled: true
  fine_run_id: ""                   # 训练完成后填
  fine_onnx_path: artifacts/clf4/models/gcnet_eb3-fine.onnx
  calibrated: true
"""


def test_key_blank_recognises_empty_quoted_and_missing():
    assert F.key_blank(CFG, "fine_run_id") is True
    assert F.key_blank(CFG, "fine_onnx_path") is False
    assert F.key_blank(CFG, "no_such_key") is False
    assert F.key_blank("a:\n  k:\n", "k") is True


def test_backfill_fine_only_fills_blank_fields(tmp_path, monkeypatch):
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    res = F.backfill_fine("gcnet_eb3-s0-fine", "artifacts/clf4/models/gcnet_eb3-fine.onnx", dry=False)
    assert res["changed"] == ["fine_run_id"]
    text = cfg.read_text(encoding="utf-8")
    assert "gcnet_eb3-s0-fine" in text
    assert "fine_onnx_path: artifacts/clf4/models/gcnet_eb3-fine.onnx" in text


def test_backfill_fine_does_not_overwrite_human_value(tmp_path, monkeypatch):
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG.replace('fine_run_id: ""', 'fine_run_id: "gcnet_eb3-s1-fine"'), encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    res = F.backfill_fine("gcnet_eb3-s0-fine", "artifacts/clf4/models/gcnet_eb3-fine.onnx", dry=False)
    assert res["changed"] == []
    assert "gcnet_eb3-s1-fine" in cfg.read_text(encoding="utf-8")


def test_backfill_fine_dry_run_does_not_write(tmp_path, monkeypatch):
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    res = F.backfill_fine("gcnet_eb3-s0-fine", "artifacts/clf4/models/gcnet_eb3-fine.onnx", dry=True)
    assert res["changed"] == ["fine_run_id"] and res["note"] == "dry-run"
    assert cfg.read_text(encoding="utf-8") == CFG


def test_current_fine_run_id_reads_and_normalises(tmp_path, monkeypatch):
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG, encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    assert F.current_fine_run_id() is None                 # 空字符串 -> None
    cfg.write_text(CFG.replace('fine_run_id: ""', 'fine_run_id: "gcnet_eb3-s2-fine"'),
                   encoding="utf-8")
    assert F.current_fine_run_id() == "gcnet_eb3-s2-fine"


def test_backfill_fine_syncs_when_onnx_was_reexported(tmp_path, monkeypatch):
    """重新导出后，配置里的 run 必须跟着走，避免"配置写 s0、ONNX 实际是 s1"。"""
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG.replace('fine_run_id: ""', 'fine_run_id: "gcnet_eb3-s0-fine"'),
                   encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    res = F.backfill_fine("gcnet_eb3-s1-fine", "artifacts/clf4/models/gcnet_eb3-fine.onnx",
                          dry=False, sync_run_id=True)
    assert res["changed"] == ["fine_run_id"]
    assert res["previous_fine_run_id"] == "gcnet_eb3-s0-fine"
    assert "gcnet_eb3-s1-fine" in cfg.read_text(encoding="utf-8")


def test_backfill_fine_keeps_value_when_config_already_matches(tmp_path, monkeypatch):
    cfg = tmp_path / "app.yaml"
    cfg.write_text(CFG.replace('fine_run_id: ""', 'fine_run_id: "gcnet_eb3-s1-fine"'),
                   encoding="utf-8")
    monkeypatch.setattr(F, "CONFIG", cfg)
    res = F.backfill_fine("gcnet_eb3-s1-fine", "artifacts/clf4/models/gcnet_eb3-fine.onnx",
                          dry=False, sync_run_id=True)
    assert res["changed"] == []
