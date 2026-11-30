"""自动模型上线审计：门禁通过 / 人工放行 / 配置基线选择。"""

from __future__ import annotations

import json
from pathlib import Path

from tools.auto_model_audit import build_report, format_text
from tools.retrain_incremental import _production_baseline_onnx


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _fixture(tmp_path: Path, *, gate_pass: bool, reject: bool):
    version = "auto_test_v1"
    version_dir = tmp_path / "auto" / version
    onnx = version_dir / "model.onnx"
    onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.write_bytes(b"not-loaded-by-audit")
    decision = {"pass": gate_pass, "reasons": ["domain: ok", "new_class: test"]}
    _write_json(version_dir / "run.json", {"decision": decision})
    _write_json(version_dir / "metrics.json", {
        "old": {"domain": {"acc": 0.90, "n": 10},
                "strict_unseen": {"acc": 0.80, "n": 10},
                "new_class": {"acc": 0.50, "n": 10}},
        "new": {"domain": {"acc": 0.91, "n": 10},
                "strict_unseen": {"acc": 0.81, "n": 10},
                "new_class": {"acc": 0.56, "n": 10}},
        "decision": decision,
    })
    current = tmp_path / "auto" / "current.json"
    _write_json(current, {"version": version, "onnx": str(onnx),
                          "canary_share": 0.1, "previous": None})
    audit = tmp_path / "auto" / "audit.jsonl"
    rows = []
    if reject:
        rows.append({"event": "reject", "version": version})
    rows.append({"event": "swap", "version": version})
    audit.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return current, audit


def test_gate_pass_is_clean(tmp_path):
    current, audit = _fixture(tmp_path, gate_pass=True, reject=False)
    report = build_report(current, audit)
    assert report["promotion"]["mode"] == "gate_pass"
    assert report["status"] == "ok"
    assert report["metrics"]["delta"]["new_class"]["delta"] == 0.06
    assert "promotion: gate_pass" in format_text(report)


def test_reject_then_swap_is_manual_override(tmp_path):
    current, audit = _fixture(tmp_path, gate_pass=False, reject=True)
    report = build_report(current, audit)
    assert report["promotion"]["mode"] == "manual_override"
    assert report["promotion"]["counts_as_gate_pass"] is False
    assert report["audit"]["reject_before_swap"] is True
    assert any("不能写成" in warning for warning in report["warnings"])
    assert report["gate_review"]["replay"]["pass"] is True
    assert report["gate_review"]["policy_mismatch"] is True
    assert any("策略重放不一致" in warning for warning in report["warnings"])


def test_missing_swap_is_unverified(tmp_path):
    current, audit = _fixture(tmp_path, gate_pass=True, reject=False)
    audit.write_text("", encoding="utf-8")
    report = build_report(current, audit)
    assert report["promotion"]["mode"] == "pointer_unverified"
    assert report["audit"]["swap_found"] is False


def test_production_baseline_reads_lite_config(tmp_path):
    model = tmp_path / "models" / "main.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"onnx")
    cfg = tmp_path / "app_lite.yaml"
    cfg.write_text("classifier4:\n  onnx_path: %s\n" % model.as_posix(), encoding="utf-8")
    assert _production_baseline_onnx(cfg) == model
    assert _production_baseline_onnx(tmp_path / "missing.yaml") is None


def test_failed_checks_excludes_passing_reasons(tmp_path):
    current, audit = _fixture(tmp_path, gate_pass=False, reject=True)
    decision = {
        "pass": False,
        "reasons": [
            "domain: drop -0.0100 <= 0.0030",
            "strict_unseen: skipped (n=10 < 50)",
            "new_class: gain +0.0027 < +0.0500",
        ],
    }
    run_path = Path(current).parent / "auto_test_v1" / "run.json"
    _write_json(run_path, {"decision": decision})
    metrics_path = run_path.with_name("metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["decision"] = decision
    _write_json(metrics_path, metrics)
    report = build_report(current, audit)
    failed = report["gate_review"]["failed_checks"]
    assert failed == ["strict_unseen: skipped (n=10 < 50)",
                      "new_class: gain +0.0027 < +0.0500"]
