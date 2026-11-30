"""D2（自动增量学习）单元测试：回归门禁 / 版本切换 / 回滚 / 调度器。

快速、CPU-only、不跑真实训练：
- decide() 的阈值边界（域内 -0.2% 通过 / -0.5% 拒绝、严格未见、新类、样本不足跳过）；
- swap() 的版本目录、current.json 字段与 previous 指针链、缺失文件拒绝；
- rollback() 恢复 previous、断链拒绝、audit.jsonl 留痕；
- evaluate() 在注入的小样本上的评测/跳过语义（现场构造极小 ONNX，不读真实数据集）；
- tools/autolearn_scheduler.ps1 的 YAML 解析与 -DryRun 决策（disabled/full/light/busy）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.incremental import (GateError, RegressionGate, _center_crop, _resize_short_edge,
                             load_gate_config, preprocess_image, resolve_onnx)
from tools.retrain_incremental import exclude_holdout, split_holdout

REPO = Path(__file__).resolve().parents[2]
SCHEDULER = REPO / "tools" / "autolearn_scheduler.ps1"


# --------------------------------------------------------------------- helpers
def _metrics(domain=None, unseen=None, new=None, skip_domain=False,
             skip_unseen=False, skip_new=True):
    def item(value, skipped, reason, fallback):
        if value is None and not skipped:
            value = fallback
        return {"acc": value, "n": 0 if skipped else 1000,
                "skipped": skipped, "reason": reason}

    return {
        "domain": item(domain, skip_domain,
                       "no domain images available" if skip_domain else None, 0.9),
        "strict_unseen": item(unseen, skip_unseen,
                              "n_unseen=10 < 50" if skip_unseen else None, 0.8),
        "new_class": item(new, skip_new, "n_new=5 < 30" if skip_new else None, 0.5),
    }


def _gate(tmp_path, **overrides):
    cfg = {"out": str(tmp_path / "auto")}
    cfg.update(overrides)
    return RegressionGate(cfg)


def _fake_onnx(path, payload=b"fake-onnx"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


# ------------------------------------------------------------- decide() 边界
def test_domain_drop_02pt_passes(tmp_path):
    gate = _gate(tmp_path)
    decision = gate.decide(_metrics(domain=0.900),
                           _metrics(domain=0.898))     # -0.2pt <= -0.3pt 阈值
    assert decision["pass"] is True
    assert any("domain" in reason for reason in decision["reasons"])


def test_domain_drop_05pt_fails(tmp_path):
    gate = _gate(tmp_path)
    decision = gate.decide(_metrics(domain=0.900), _metrics(domain=0.895))
    assert decision["pass"] is False
    assert any("domain" in reason and "drop" in reason for reason in decision["reasons"])


def test_strict_unseen_drop_04pt_passes(tmp_path):
    gate = _gate(tmp_path)
    assert gate.decide(_metrics(domain=0.900, unseen=0.800),
                       _metrics(domain=0.900, unseen=0.796))["pass"] is True


def test_strict_unseen_drop_06pt_fails(tmp_path):
    gate = _gate(tmp_path)
    assert gate.decide(_metrics(domain=0.900, unseen=0.800),
                       _metrics(domain=0.900, unseen=0.794))["pass"] is False


def test_strict_unseen_skipped_passes(tmp_path):
    gate = _gate(tmp_path)
    decision = gate.decide(_metrics(domain=0.900, skip_unseen=True),
                           _metrics(domain=0.900, skip_unseen=True))
    assert decision["pass"] is True
    assert any("strict_unseen: skipped" in reason for reason in decision["reasons"])


def test_new_class_gain_06pt_passes(tmp_path):
    gate = _gate(tmp_path)
    assert gate.decide(_metrics(domain=0.900, new=0.500, skip_new=False),
                       _metrics(domain=0.900, new=0.560, skip_new=False))["pass"] is True


def test_new_class_gain_02pt_fails(tmp_path):
    gate = _gate(tmp_path)
    decision = gate.decide(_metrics(domain=0.900, new=0.500, skip_new=False),
                           _metrics(domain=0.900, new=0.520, skip_new=False))
    assert decision["pass"] is False
    assert any("new_class" in reason for reason in decision["reasons"])


def test_new_class_skipped_passes(tmp_path):
    gate = _gate(tmp_path)
    decision = gate.decide(_metrics(domain=0.900, skip_new=True),
                           _metrics(domain=0.900, skip_new=True))
    assert decision["pass"] is True
    assert any("new_class: skipped" in reason for reason in decision["reasons"])


def test_domain_metric_missing_fails(tmp_path):
    gate = _gate(tmp_path)
    assert gate.decide({}, {"domain": {"acc": 0.9, "skipped": False}})["pass"] is False


# ------------------------------------------------------ swap / current.json
def test_swap_creates_version_artifacts_and_pointer(tmp_path):
    gate = _gate(tmp_path)
    src = _fake_onnx(tmp_path / "stage-v1" / "model_fp16.onnx", b"v1")
    version = tmp_path / "auto" / "auto_20261030_0005"
    pointer = gate.swap(src, version, metrics={"delta": 1}, run={"tag": version.name})

    assert (version / "model.onnx").is_file()
    assert json.loads((version / "metrics.json").read_text(encoding="utf-8")) == {"delta": 1}
    assert json.loads((version / "run.json").read_text(encoding="utf-8"))["tag"] == version.name
    current = json.loads(gate.current_path.read_text(encoding="utf-8"))
    assert set(current) == {"version", "onnx", "canary_share", "since", "previous"}
    assert current["version"] == version.name
    assert current["canary_share"] == pytest.approx(0.1)
    assert current["previous"] is None
    assert resolve_onnx(current["onnx"]).is_file()
    assert pointer == current


def test_swap_chains_previous_pointer(tmp_path):
    gate = _gate(tmp_path)
    first = _fake_onnx(tmp_path / "s1" / "m.onnx", b"v1")
    second = _fake_onnx(tmp_path / "s2" / "m.onnx", b"v2")
    gate.swap(first, tmp_path / "auto" / "v1")
    gate.swap(second, tmp_path / "auto" / "v2")
    current = gate.read_current()
    assert current["version"] == "v2"
    assert current["previous"]["version"] == "v1"
    assert resolve_onnx(current["previous"]["onnx"]).is_file()


def test_swap_rejects_missing_onnx(tmp_path):
    gate = _gate(tmp_path)
    with pytest.raises(GateError):
        gate.swap(tmp_path / "nope.onnx", tmp_path / "auto" / "v1")
    assert gate.read_current() is None


def test_swap_drops_broken_previous_pointer(tmp_path):
    gate = _gate(tmp_path)
    gate.swap(_fake_onnx(tmp_path / "s1" / "m.onnx"), tmp_path / "auto" / "v1")
    current = gate.read_current()
    (resolve_onnx(current["onnx"])).unlink()          # 人为制造断链
    gate.swap(_fake_onnx(tmp_path / "s2" / "m.onnx"), tmp_path / "auto" / "v2")
    current = gate.read_current()
    assert current["version"] == "v2"
    assert current["previous"] is None
    assert resolve_onnx(current["onnx"]).is_file()
    events = [json.loads(line)["event"] for line in
              gate.audit_path.read_text(encoding="utf-8").splitlines()]
    assert "previous_dropped" in events


# ---------------------------------------------------------------- rollback
def test_rollback_restores_previous(tmp_path):
    gate = _gate(tmp_path)
    gate.swap(_fake_onnx(tmp_path / "s1" / "m.onnx", b"v1"), tmp_path / "auto" / "v1")
    gate.swap(_fake_onnx(tmp_path / "s2" / "m.onnx", b"v2"), tmp_path / "auto" / "v2")
    restored = gate.rollback("canary unknown rate too high")
    assert restored["version"] == "v1"
    current = gate.read_current()
    assert current["version"] == "v1"
    assert current["previous"] is None
    assert resolve_onnx(current["onnx"]).read_bytes() == b"v1"
    events = [json.loads(line)["event"] for line in
              gate.audit_path.read_text(encoding="utf-8").splitlines()]
    assert "rollback" in events


def test_rollback_without_previous_rejected(tmp_path):
    gate = _gate(tmp_path)
    with pytest.raises(GateError):
        gate.rollback("nothing to roll back")


def test_rollback_refuses_broken_previous(tmp_path):
    gate = _gate(tmp_path)
    gate.swap(_fake_onnx(tmp_path / "s1" / "m.onnx", b"v1"), tmp_path / "auto" / "v1")
    gate.swap(_fake_onnx(tmp_path / "s2" / "m.onnx", b"v2"), tmp_path / "auto" / "v2")
    previous = gate.read_current()["previous"]
    resolve_onnx(previous["onnx"]).unlink()
    with pytest.raises(GateError):
        gate.rollback("bad canary")
    assert gate.read_current()["version"] == "v2"      # 指针保持不变
    events = [json.loads(line)["event"] for line in
              gate.audit_path.read_text(encoding="utf-8").splitlines()]
    assert "rollback_failed" in events


# ------------------------------------------------------- evaluate（注入样本）
def _tiny_onnx(path):
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(0)
    w = (rng.standard_normal((4, 3)) * 0.1).astype(np.float32)
    b = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    initializers = [
        helper.make_tensor("w", TensorProto.FLOAT, w.shape, w.tobytes(), raw=True),
        helper.make_tensor("b", TensorProto.FLOAT, b.shape, b.tobytes(), raw=True),
    ]
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"]),
        helper.make_node("Gemm", ["f", "w", "b"], ["logits_coarse"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "tiny_gate",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits_coarse", TensorProto.FLOAT, [1, 4])],
        initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _png(path, color):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 64), color).save(path)
    return path


def test_evaluate_scores_injected_rows_and_skips_small_sets(tmp_path):
    onnx = _tiny_onnx(tmp_path / "tiny.onnx")
    domain = [_png(tmp_path / "img" / ("d%d.png" % i), (i * 20, 30, 40)) for i in range(4)]
    gate = _gate(
        tmp_path,
        domain_rows=[{"path": str(p), "category_id": i % 2} for i, p in enumerate(domain)],
        strict_unseen_rows=[{"path": str(domain[0]), "category_id": 0}],   # 1 < 50 -> skip
        new_class_rows=[{"path": str(domain[0]), "label": "recyclable"}],  # 1 < 30 -> skip
        num_threads=1,
    )
    metrics = gate.evaluate(str(onnx))
    assert metrics["domain"]["skipped"] is False
    assert metrics["domain"]["n"] == 4
    assert 0.0 <= metrics["domain"]["acc"] <= 1.0
    assert metrics["strict_unseen"]["skipped"] is True
    assert "n_unseen=1 < 50" in metrics["strict_unseen"]["reason"]
    assert metrics["new_class"]["skipped"] is True
    assert resolve_onnx(metrics["onnx"]).is_file()
    decision = gate.decide(metrics, metrics)
    assert decision["pass"] is True


def test_evaluate_rejects_missing_onnx(tmp_path):
    gate = _gate(tmp_path)
    with pytest.raises(GateError):
        gate.evaluate(str(tmp_path / "nope.onnx"))


# ------------------------------------------------------------ preprocessing
def test_preprocess_matches_imagenet_pipeline(tmp_path):
    path = _png(tmp_path / "gray.png", (128, 128, 128))
    x = preprocess_image(path)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    expected = ((np.float32(128) / np.float32(255.0))
                - np.asarray([0.485, 0.456, 0.406], np.float32)) \
        / np.asarray([0.229, 0.224, 0.225], np.float32)
    for channel in range(3):
        assert np.allclose(x[0, channel], expected[channel], atol=1e-6)


def test_resize_and_center_crop_geometry():
    from PIL import Image

    resized = _resize_short_edge(Image.new("RGB", (320, 500)), 255)
    assert resized.size == (255, int(255 * 500 / 320))
    assert _center_crop(resized, 224).size == (224, 224)


# ------------------------------------------------------ gate config loading
def test_load_gate_config_merges_yaml_overrides(tmp_path):
    cfg_file = tmp_path / "autolearn.yaml"
    cfg_file.write_text(
        "autolearn:\n"
        "  enabled: true\n"
        "  gate:\n"
        "    domain_drop_max: 0.01\n"
        "    new_class_gain_min: 0.1\n", encoding="utf-8")
    cfg = load_gate_config(cfg_file)
    assert cfg["domain_drop_max"] == pytest.approx(0.01)
    assert cfg["new_class_gain_min"] == pytest.approx(0.1)
    assert cfg["unseen_drop_max"] == pytest.approx(0.005)   # 未覆盖项用默认
    assert load_gate_config(tmp_path / "missing.yaml")["domain_drop_max"] == pytest.approx(0.003)


# --------------------------------------- holdout 切分（tools/retrain_incremental）
def _accepted_rows(n):
    """模拟 build_new_train_rows 的 accepted 行（sample_id=auto:<sha1> 口径）。"""
    return [{"sample_id": "auto:%04d" % i, "rel_path": "x/%04d.jpg" % i,
             "category_id": i % 4, "class_id": -1, "auto_label": "recyclable",
             "abs_path": "D:/wood/data4/raw/garbage12/battery/accept%04d.jpg" % i}
            for i in range(n)]


def test_split_holdout_deterministic_by_seed():
    rows = _accepted_rows(100)
    train_a, hold_a = split_holdout(rows, 0.2, seed=7)
    assert len(hold_a) == 20 and len(train_a) == 80
    # 同 seed + 同一集合 -> 切分与输入顺序无关（确定性）
    train_b, hold_b = split_holdout(list(reversed(rows)), 0.2, seed=7)
    assert [r["sample_id"] for r in hold_a] == [r["sample_id"] for r in hold_b]
    assert sorted(r["sample_id"] for r in train_a) == sorted(r["sample_id"] for r in train_b)
    # train / holdout 互补且不重叠
    train_ids = {r["sample_id"] for r in train_a}
    hold_ids = {r["sample_id"] for r in hold_a}
    assert train_ids.isdisjoint(hold_ids)
    assert train_ids | hold_ids == {r["sample_id"] for r in rows}
    # 换 seed 换切分；holdout=0 关闭切分
    _, hold_c = split_holdout(rows, 0.2, seed=8)
    assert [r["sample_id"] for r in hold_c] != [r["sample_id"] for r in hold_a]
    assert split_holdout(rows, 0.0, seed=7) == (rows, [])


def test_holdout_excluded_from_training_and_replay():
    rows = _accepted_rows(40)
    train, hold = split_holdout(rows, 0.25, seed=3)
    assert len(hold) == 10
    hold_ids = {r["sample_id"] for r in hold}
    assert hold_ids.isdisjoint({r["sample_id"] for r in train})
    # 回放集里与 holdout 同图（resolved 路径相同）的样本被剔除，其它保留
    replay = [{"sample_id": "replay:" + r["sample_id"], "rel_path": r["abs_path"],
               "category_id": 0, "class_id": -1} for r in hold]
    replay += [{"sample_id": "keep:%d" % i,
                "rel_path": "D:/wood/data4/raw/garbage12/keep%d.jpg" % i,
                "category_id": 0, "class_id": -1} for i in range(5)]
    kept = exclude_holdout(replay, hold)
    assert len(kept) == 5
    assert all(r["sample_id"].startswith("keep:") for r in kept)
    # 训练清单 = 训练切分 + 过滤后的回放：holdout 一条都不能出现
    train_list = train + kept
    assert hold_ids.isdisjoint({r["sample_id"] for r in train_list})
    hold_paths = {str(Path(r["abs_path"]).resolve()) for r in hold}
    assert all(str(Path(r["rel_path"]).resolve()) not in hold_paths for r in kept)


# ------------------------------------------------------------- scheduler
def _powershell():
    exe = shutil.which("powershell")
    if exe:
        return exe
    fallback = Path(os.environ.get("SystemRoot", r"C:\Windows")) / \
        "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(fallback) if fallback.is_file() else None


def _write_sched_config(tmp_path, enabled, out, db):
    cfg = tmp_path / "autolearn.yaml"
    text = (
        "autolearn:\n"
        "  enabled: %s\n"
        "  daily_hour: 0\n"
        "  min_new: 300\n"
        "  out: %s\n"
        "  db: %s\n"
    ) % ("true" if enabled else "false", out.as_posix(), db.as_posix())
    cfg.write_text(text, encoding="utf-8")
    return cfg


def _run_scheduler(tmp_path, config, *extra):
    exe = _powershell()
    if exe is None:
        pytest.skip("Windows PowerShell not available")
    cmd = [exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCHEDULER),
           "-DryRun", "-ConfigPath", str(config),
           "-LogPath", str(tmp_path / "sched.log")] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=90)


def test_scheduler_dry_run_disabled(tmp_path):
    cfg = _write_sched_config(tmp_path, False, tmp_path / "auto", tmp_path / "a.db")
    proc = _run_scheduler(tmp_path, cfg)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=disabled" in proc.stdout


def test_scheduler_dry_run_full_at_daily_hour(tmp_path):
    cfg = _write_sched_config(tmp_path, True, tmp_path / "auto", tmp_path / "a.db")
    proc = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=full" in proc.stdout
    assert "PLAN=fetch tools/fetch_datasets.py --max-per-class 20" in proc.stdout
    assert "PLAN=retrain tools/retrain_incremental.py --min-new 300" in proc.stdout


def test_scheduler_dry_run_light_skip_then_retrain(tmp_path):
    cfg = _write_sched_config(tmp_path, True, tmp_path / "auto", tmp_path / "a.db")
    skip = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "13",
                          "-NewAcceptedOverride", "10")
    assert skip.returncode == 0, skip.stdout + skip.stderr
    assert "MODE=light ACTION=skip new=10 min_new=300" in skip.stdout
    run = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "13",
                         "-NewAcceptedOverride", "400")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "MODE=light ACTION=retrain new=400 min_new=300" in run.stdout


def test_scheduler_dry_run_busy(tmp_path):
    cfg = _write_sched_config(tmp_path, True, tmp_path / "auto", tmp_path / "a.db")
    proc = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "13", "-SimulateBusy")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=busy ACTION=skip" in proc.stdout


def test_scheduler_dry_run_missing_config_is_disabled(tmp_path):
    proc = _run_scheduler(tmp_path, tmp_path / "nope.yaml")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=disabled" in proc.stdout


def test_scheduler_script_is_ascii_only():
    raw = SCHEDULER.read_bytes()
    assert all(byte < 128 for byte in raw), "PowerShell 5.1 脚本必须纯 ASCII"


def test_scheduler_accepts_top_level_enabled_and_schedule_daily(tmp_path):
    """configs/autolearn.yaml 的现状是顶层 enabled + schedule.daily，两种形状都要认。"""
    cfg = tmp_path / "top.yaml"
    cfg.write_text(
        "enabled: true\n"
        "schedule:\n"
        "  daily: \"00:05\"\n"
        "store:\n"
        "  db_path: " + (tmp_path / "a.db").as_posix() + "\n",
        encoding="utf-8")
    proc = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=full" in proc.stdout


def test_scheduler_real_config_dry_run(tmp_path):
    cfg = REPO / "configs" / "autolearn.yaml"
    if not cfg.is_file():
        pytest.skip("configs/autolearn.yaml 不在")
    proc = _run_scheduler(tmp_path, cfg, "-NowHourOverride", "13",
                          "-NewAcceptedOverride", "0")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MODE=" in proc.stdout
    assert "ACTION=" in proc.stdout


def test_load_gate_config_supports_top_level_gate(tmp_path):
    f = tmp_path / "top.yaml"
    f.write_text("enabled: true\ngate:\n  unseen_drop_max: 0.02\n", encoding="utf-8")
    assert load_gate_config(f)["unseen_drop_max"] == pytest.approx(0.02)
