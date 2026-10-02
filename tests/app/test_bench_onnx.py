"""E7 效率基准工具的单测（M12 延伸）：schema 与 M07 消费口径一致。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.app.test_serve import _make_onnx

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_bench_writes_efficiency_schema(tmp_path):
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    out = tmp_path / "e7_efficiency.json"
    r = subprocess.run(
        [sys.executable, "tools/bench_onnx.py", "--onnx", str(onnx), "--method", "msp",
         "--run-id", "deadbeef0000-s0", "--image-size", "32", "--runs", "15",
         "--warmup", "3", "--params-m", "1.23", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    entry = payload["methods"]["msp"]
    for key in ("latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "model_size_mb",
                "params_m", "runs", "image_size"):
        assert key in entry, key
    assert entry["latency_p50_ms"] >= 0.0
    assert entry["latency_p95_ms"] >= entry["latency_p50_ms"]
    assert entry["model_size_mb"] > 0.0
    assert entry["params_m"] == 1.23
    assert payload["runs"]["deadbeef0000-s0"]["runs"] == 15


def test_bench_missing_onnx_exit2(tmp_path):
    r = subprocess.run(
        [sys.executable, "tools/bench_onnx.py", "--onnx", str(tmp_path / "missing.onnx"),
         "--method", "msp", "--runs", "5", "--warmup", "1",
         "--out", str(tmp_path / "o.json")],
        cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert r.returncode == 2
