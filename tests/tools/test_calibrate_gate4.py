# -*- coding: utf-8 -*-
"""Offline tests for tools/calibrate_gate4 (no service, no torch)."""
import io
import os

import pytest

from tools import calibrate_gate4 as G


def _payload(conf, ent, probs, fused=True):
    ev = {"fused_probs": probs} if fused else {}
    p = {"decision_basis": {"conf": conf, "entropy": ent}, "evidence": ev}
    if not fused:
        from gbt.taxonomy import COARSE4
        p["coarse4"] = {"probs": {k: v for k, v in zip(COARSE4, probs)}}
    return p


def test_extract_reads_fused_probs():
    conf, ent, probs = G.extract(_payload(0.7, 0.4, [0.7, 0.1, 0.1, 0.1]))
    assert (conf, ent) == (0.7, 0.4)
    assert probs == [0.7, 0.1, 0.1, 0.1]


def test_extract_falls_back_to_coarse4_dict():
    _, _, probs = G.extract(_payload(0.6, 0.5, [0.6, 0.2, 0.1, 0.1], fused=False))
    assert probs == [0.6, 0.2, 0.1, 0.1]


def test_extract_rejects_missing_basis():
    with pytest.raises(ValueError):
        G.extract({"evidence": {"fused_probs": [0.25] * 4}})


def _rec(conf, ent, correct):
    return {"conf": conf, "entropy": ent, "correct": correct}


def test_sweep_matches_hand_computation():
    recs = [_rec(0.90, 0.20, True), _rec(0.80, 0.30, True),
            _rec(0.60, 1.80, False), _rec(0.40, 0.90, False)]
    best, grid = G.sweep(recs, [0.5], [1.0], target_acc=0.95)
    row = [g for g in grid if g["tau_conf"] == 0.5 and g["tau_entropy"] == 1.0][0]
    assert row["n_accepted"] == 2 and row["coverage"] == 0.5
    assert row["accuracy_accepted"] == 1.0
    assert best["tau_conf"] == 0.5 and best["coverage"] == 0.5


def test_sweep_prefers_higher_coverage_at_equal_accuracy():
    recs = [_rec(0.90, 0.20, True), _rec(0.55, 0.20, True)]
    best, _ = G.sweep(recs, [0.5, 0.8], [1.0], target_acc=0.95)
    assert best["tau_conf"] == 0.5 and best["coverage"] == 1.0


def test_sweep_falls_back_when_target_unreachable():
    recs = [_rec(0.90, 0.20, True), _rec(0.85, 0.25, False)]
    best, _ = G.sweep(recs, [0.5], [1.0], target_acc=0.99)
    assert best["accuracy_accepted"] == 0.5
    assert "note" in best


def test_sweep_entropy_gate_is_an_upper_bound():
    recs = [_rec(0.9, 1.9, False), _rec(0.9, 0.2, True)]
    _, grid = G.sweep(recs, [0.5], [1.0, 2.0], target_acc=0.5)
    lo = [g for g in grid if g["tau_entropy"] == 1.0][0]
    hi = [g for g in grid if g["tau_entropy"] == 2.0][0]
    assert lo["n_accepted"] == 1 and hi["n_accepted"] == 2


def test_write_config_rewrites_only_the_two_keys(tmp_path):
    cfg = tmp_path / "app.yaml"
    cfg.write_text("classifier4:\n  tau_conf: 0.52\n  tau_entropy: 1.1018\n"
                   "  knn_k: 15\n  tau_conf_note: keep\n", encoding="utf-8")
    lines = G.write_config(str(cfg), 0.42, 1.3)
    txt = cfg.read_text(encoding="utf-8")
    assert "tau_conf: 0.4200" in txt
    assert "tau_entropy: 1.3000" in txt
    assert "tau_conf_note: keep" in txt and "knn_k: 15" in txt
    assert len(lines) == 2


def test_write_config_preserves_indent_and_stays_valid_yaml(tmp_path):
    """回归：写回时必须保留缩进，否则 classifier4 块被拆坏、整份 app.yaml 变成非法 YAML。

    2026-10-07 实测事故：``--write-config`` 把 `tau_conf`/`tau_entropy` 写成顶格，服务启动即
    ``ScannerError: mapping values are not allowed here``（退出码 4）。
    """
    yaml = pytest.importorskip("yaml")
    cfg = tmp_path / "app.yaml"
    cfg.write_text("classifier4:\n"
                   "  tau_conf: 0.5200\n"
                   "  tau_entropy: 1.1018      # 尾注释必须保留\n"
                   "  memory_accept_cos: 0.90\n"
                   "model:\n  run_id: x\n", encoding="utf-8")
    G.write_config(str(cfg), 0.42, 1.3)
    txt = cfg.read_text(encoding="utf-8")
    assert "\n  tau_conf: 0.4200" in txt          # 缩进保留
    assert "\n  tau_entropy: 1.3000" in txt
    assert "尾注释必须保留" in txt
    parsed = yaml.safe_load(txt)                   # 关键：整份文件仍然合法
    assert parsed["classifier4"]["tau_conf"] == 0.42
    assert parsed["classifier4"]["tau_entropy"] == 1.3
    assert parsed["classifier4"]["memory_accept_cos"] == 0.90
    assert parsed["model"]["run_id"] == "x"


def test_write_config_rejects_missing_anchor(tmp_path):
    cfg = tmp_path / "app.yaml"
    cfg.write_text("classifier4:\n  knn_k: 15\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        G.write_config(str(cfg), 0.4, 1.2)


def test_pick_rows_filters_and_is_deterministic(tmp_path):
    raw = tmp_path / "img"
    raw.mkdir()
    for i in range(4):
        (raw / ("a%d.png" % i)).write_bytes(b"x")
    csv_path = tmp_path / "samples.csv"
    rows = ["dataset,split,rel_path,category_id"]
    for i in range(4):
        rows.append("ds,val,%s,0" % (raw / ("a%d.png" % i)))
    rows.append("ds,val,%s,1" % (raw / "a0.png"))
    rows.append("ds,test,%s,0" % (raw / "a1.png"))
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    got = G.pick_rows(str(csv_path), "ds:val", "", 10, 0)
    assert len(got) == 5
    again = G.pick_rows(str(csv_path), "ds:val", "", 10, 0)
    assert [r["rel_path"] for r in got] == [r["rel_path"] for r in again]


def test_pick_rows_variant_filter(tmp_path):
    raw = tmp_path / "img"
    (raw / "real_world").mkdir(parents=True)
    (raw / "real_world" / "a.png").write_bytes(b"x")
    (raw / "default").mkdir()
    (raw / "default" / "b.png").write_bytes(b"x")
    csv_path = tmp_path / "samples.csv"
    csv_path.write_text(
        "dataset,split,rel_path,category_id\n"
        "ds,val,%s,0\nds,val,%s,0\n" % (raw / "real_world" / "a.png",
                                        raw / "default" / "b.png"),
        encoding="utf-8")
    assert len(G.pick_rows(str(csv_path), "ds:val", "real_world", 5, 0)) == 1
    assert len(G.pick_rows(str(csv_path), "ds:val", "default", 5, 0)) == 1