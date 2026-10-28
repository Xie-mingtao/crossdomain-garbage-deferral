"""Unit tests for tools/quantize_onnx.py and tools/bench_light.py.

Tiny synthetic ONNX models (Conv -> Relu -> GlobalAveragePool -> Flatten -> Gemm)
keep the whole suite CPU-only, offline and fast.  Covered:
  * dynamic int8 round-trip + full report schema + CPU load;
  * static QDQ with a hand-written calibration reader fed by 3 temp images;
  * fp16 conversion (float32 I/O preserved, weights halved, self-check);
  * ImageNet eval preprocessing (short-edge 255 -> CenterCrop 224 -> Normalize);
  * bench report fields / CSV append semantics / --list handling / error codes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import bench_light, quantize_onnx  # noqa: E402

REPORT_KEYS = {"input", "out", "mode", "size_mb_fp32", "size_mb_out",
               "delta_max", "status"}
BENCH_KEYS = {"onnx", "size_mb", "params", "opset", "latency_ms",
              "throughput_qps", "cold_start_ms", "peak_rss_mb"}
LATENCY_KEYS = {"p50", "p95", "mean", "min", "max"}
TINY_PARAMS = 4 * 3 * 3 * 3 + 4 + 3 * 4 + 3          # 127


# ------------------------------------------------------------------- fixtures
def make_tiny_model(path):
    """FP32 classifier: Conv(3->4) -> Relu -> GAP -> Flatten -> Gemm(4->3)."""
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(0)
    w1 = (rng.standard_normal((4, 3, 3, 3)) * 0.1).astype(np.float32)
    b1 = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    # Gemm(transB=1): B is stored as (N, K) = (3, 4)
    w2 = (rng.standard_normal((3, 4)) * 0.1).astype(np.float32)
    b2 = (rng.standard_normal((3,)) * 0.1).astype(np.float32)
    initializers = [
        helper.make_tensor(name, TensorProto.FLOAT, arr.shape, arr.tobytes(), raw=True)
        for name, arr in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2))
    ]
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("GlobalAveragePool", ["r1"], ["g1"]),
        helper.make_node("Flatten", ["g1"], ["f1"]),
        helper.make_node("Gemm", ["f1", "w2", "b2"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))
    return path


def make_images(directory, count=3):
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for k in range(count):
        arr = rng.integers(0, 256, size=(240 + 8 * k, 300 + 8 * k, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(directory / ("img_%02d.png" % k))
    return directory


@pytest.fixture()
def tiny(tmp_path):
    return make_tiny_model(tmp_path / "tiny.onnx")


@pytest.fixture()
def images(tmp_path):
    return make_images(tmp_path / "images")


def _load_report(path, expected_keys):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    assert set(report) == expected_keys
    return report


# ------------------------------------------------------- quantize_onnx: modes
def test_dynamic_quantization_roundtrip(tiny, tmp_path):
    out = tmp_path / "tiny_int8.onnx"
    report_path = tmp_path / "int8.json"
    assert quantize_onnx.main(["--input", str(tiny), "--out", str(out),
                               "--mode", "dynamic",
                               "--report", str(report_path)]) == 0
    assert out.is_file()
    report = _load_report(report_path, REPORT_KEYS)
    assert report["mode"] == "dynamic"
    assert report["size_mb_fp32"] > 0 and report["size_mb_out"] > 0
    assert 0.0 <= report["delta_max"] <= quantize_onnx.DELTA_WARN
    assert report["status"] == "ok"

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"]
    y = sess.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})[0]
    assert y.shape == (1, 3)


def test_static_quantization_with_calibration_images(tiny, images, tmp_path):
    out = tmp_path / "tiny_static.onnx"
    report_path = tmp_path / "static.json"
    assert quantize_onnx.main(["--input", str(tiny), "--out", str(out),
                               "--mode", "static", "--calib-dir", str(images),
                               "--calib-n", "3", "--report", str(report_path)]) == 0
    assert out.is_file()
    report = _load_report(report_path, REPORT_KEYS)
    assert report["mode"] == "static"
    assert report["size_mb_out"] > 0
    # sanity only: static QDQ accuracy policy is decided upstream
    assert report["delta_max"] < 1.0

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})[0]
    assert y.shape == (1, 3)


def test_static_mode_requires_calibration_dir(tiny, tmp_path):
    rc = quantize_onnx.main(["--input", str(tiny), "--out", str(tmp_path / "x.onnx"),
                             "--mode", "static"])
    assert rc == 2


def test_fp16_conversion_roundtrip(tiny, tmp_path):
    out = tmp_path / "tiny_fp16.onnx"
    report_path = tmp_path / "fp16.json"
    assert quantize_onnx.main(["--input", str(tiny), "--out", str(out),
                               "--mode", "fp16",
                               "--report", str(report_path)]) == 0
    report = _load_report(report_path, REPORT_KEYS)
    assert report["mode"] == "fp16"
    assert report["size_mb_out"] < report["size_mb_fp32"]
    assert report["delta_max"] <= quantize_onnx.DELTA_WARN

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    # I/O stays float32 so deployment code keeps feeding float32 tensors
    assert sess.get_inputs()[0].type == "tensor(float)"
    y = sess.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})[0]
    assert y.dtype == np.float32 and y.shape == (1, 3)


def test_invalid_mode_is_rejected_by_argparse(tiny, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        quantize_onnx.main(["--input", str(tiny), "--out", str(tmp_path / "x.onnx"),
                            "--mode", "int4"])
    assert excinfo.value.code == 2


def test_quantize_help_exits_zero():
    with pytest.raises(SystemExit) as excinfo:
        quantize_onnx.main(["--help"])
    assert excinfo.value.code == 0


def test_missing_input_returns_2(tmp_path):
    rc = quantize_onnx.main(["--input", str(tmp_path / "nope.onnx"),
                             "--out", str(tmp_path / "out.onnx"),
                             "--mode", "dynamic"])
    assert rc == 2


# ------------------------------------------- preprocessing parity (ImageNet)
def test_preprocess_normalizes_a_constant_gray_image():
    from PIL import Image

    gray = 128
    x = quantize_onnx.preprocess_image(Image.new("RGB", (300, 500), (gray, gray, gray)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    expected = ((np.float32(gray) / np.float32(255.0))
                - np.asarray(quantize_onnx.IMAGENET_MEAN, np.float32)) \
        / np.asarray(quantize_onnx.IMAGENET_STD, np.float32)
    for channel in range(3):
        assert np.allclose(x[0, channel], expected[channel], atol=1e-6)


@pytest.mark.parametrize("size", [(100, 300), (300, 100), (224, 224), (255, 255)])
def test_preprocess_geometry_for_various_aspect_ratios(size):
    from PIL import Image

    w, h = size
    x = quantize_onnx.preprocess_image(Image.new("RGB", (w, h), (10, 20, 30)))
    assert x.shape == (1, 3, 224, 224)
    assert np.isfinite(x).all()


def test_resize_short_edge_matches_torchvision_formula():
    from PIL import Image

    img = Image.new("RGB", (320, 500))
    resized = quantize_onnx._resize_short_edge(img, 255)
    assert resized.size == (255, int(255 * 500 / 320))


# ------------------------------------------------------------- bench_light
def _run_bench(tiny, images, tmp_path, extra=None):
    report_path = tmp_path / "bench.json"
    csv_path = tmp_path / "bench.csv"
    argv = ["--onnx", str(tiny), "--images", str(images), "--n", "5",
            "--threads", "2", "--warmup", "1",
            "--report", str(report_path), "--csv", str(csv_path)]
    if extra:
        argv.extend(extra)
    assert bench_light.main(argv) == 0
    return json.loads(report_path.read_text(encoding="utf-8")), csv_path


def test_bench_report_fields_and_csv_append(tiny, images, tmp_path):
    report, csv_path = _run_bench(tiny, images, tmp_path)
    assert BENCH_KEYS <= set(report)
    assert report["params"] == TINY_PARAMS
    assert report["opset"] == 17
    assert report["threads"] == 2 and report["n"] == 5
    assert report["size_mb"] > 0
    assert set(report["latency_ms"]) == LATENCY_KEYS
    latency = report["latency_ms"]
    assert latency["p50"] > 0
    assert latency["min"] <= latency["p50"] <= latency["p95"] <= latency["max"]
    assert latency["mean"] >= latency["min"]
    assert report["throughput_qps"] > 0
    assert report["cold_start_ms"] > 0
    assert report["peak_rss_mb"] is None or report["peak_rss_mb"] > 0

    # second run appends: header + 2 data rows
    _run_bench(tiny, images, tmp_path)
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert lines[0].split(",") == bench_light.CSV_HEADER
    for row in lines[1:]:
        fields = row.split(",")
        assert len(fields) == len(bench_light.CSV_HEADER)
        assert float(fields[6]) > 0        # qps
        assert int(fields[8]) == 5         # n


def test_bench_accepts_list_file(tiny, images, tmp_path):
    list_file = tmp_path / "images.txt"
    list_file.write_text("\n".join(str(p) for p in sorted(images.glob("*.png"))) + "\n",
                         encoding="utf-8")
    report_path = tmp_path / "bench_list.json"
    rc = bench_light.main(["--onnx", str(tiny), "--list", str(list_file),
                           "--n", "3", "--threads", "1", "--warmup", "0",
                           "--report", str(report_path)])
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["images"] == 3 and report["n"] == 3


def test_bench_requires_exactly_one_image_source(tiny, images, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        bench_light.main(["--onnx", str(tiny)])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        bench_light.main(["--onnx", str(tiny), "--images", str(images),
                          "--list", str(tmp_path / "x.txt")])
    assert excinfo.value.code == 2


def test_bench_missing_model_returns_2(images, tmp_path):
    rc = bench_light.main(["--onnx", str(tmp_path / "nope.onnx"),
                           "--images", str(images), "--n", "1", "--warmup", "0"])
    assert rc == 2


def test_bench_help_exits_zero():
    with pytest.raises(SystemExit) as excinfo:
        bench_light.main(["--help"])
    assert excinfo.value.code == 0


def test_bench_rejects_bad_iteration_count(tiny, images):
    assert bench_light.main(["--onnx", str(tiny), "--images", str(images),
                             "--n", "0"]) == 2
    assert bench_light.main(["--onnx", str(tiny), "--images", str(images),
                             "--n", "1", "--threads", "0"]) == 2
