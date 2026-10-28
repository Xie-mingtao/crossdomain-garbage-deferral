"""tools/bench_light.py - lightweight ONNX CPU inference benchmark (no torch).

Measures, for a batch=1 classifier on CPU (CPUExecutionProvider):
  size_mb, params (sum of ONNX initializer elements), opset,
  latency_ms p50/p95/mean/min/max, throughput_qps, cold_start_ms,
  peak_rss_mb (psutil; null when psutil is unavailable).

Image preprocessing is reused verbatim from tools/quantize_onnx.py, i.e. the
eval pipeline of clf4.data.build_transforms(train=False):
short-edge Resize to int(224 * 1.14) -> CenterCrop(224) -> ToTensor ->
Normalize(ImageNet mean/std).  Preprocessing runs outside the timed region;
the timer wraps only session.run for one image.

Usage
-----
    python tools/bench_light.py --onnx int8.onnx --images data4/raw/garbage12 \
        --n 200 --threads 4 --warmup 20 --report artifacts/tables/bench.json \
        --csv artifacts/tables/bench.csv
    python tools/bench_light.py --onnx fp32.onnx --list images.txt --n 50

CSV is appended (header written when the file is new):
    onnx,size_mb,params,p50,p95,mean,qps,threads,n

Exit codes: 0 = ok; 2 = invalid input / model / image failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.quantize_onnx import (  # noqa: E402
    collect_image_paths,
    load_rgb,
    model_image_size,
    preprocess_image,
)

CSV_HEADER = ["onnx", "size_mb", "params", "p50", "p95", "mean", "qps", "threads", "n"]
EXIT_OK = 0
EXIT_FAIL = 2


class BenchError(RuntimeError):
    """Invalid input or failed benchmark (CLI exit code 2)."""


# --------------------------------------------------------------------- inputs
def _read_image_list(list_file):
    """Read one image path per line; relative paths resolve against cwd then the list dir."""
    p = Path(list_file).expanduser()
    if not p.is_file():
        raise BenchError("--list file not found: %s" % p)
    paths = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line)
        if candidate.is_absolute():
            options = [candidate]
        else:
            options = [Path.cwd() / candidate, p.parent / candidate]
        found = next((q for q in options if q.is_file()), None)
        if found is None:
            raise BenchError("%s:%d image not found: %s" % (p, lineno, line))
        paths.append(found)
    if not paths:
        raise BenchError("--list file has no image paths: %s" % p)
    return paths


def resolve_images(images_dir=None, list_file=None):
    if bool(images_dir) == bool(list_file):
        raise BenchError("provide exactly one of --images / --list")
    if images_dir:
        return collect_image_paths(images_dir)
    return _read_image_list(list_file)


# ---------------------------------------------------------------------- model
def model_info(onnx_path):
    """(params, opset) read from the ONNX file; params = initializer element count."""
    import onnx

    path = Path(onnx_path)
    if not path.is_file():
        raise BenchError("--onnx not found: %s" % path)
    try:
        model = onnx.load(str(path))
    except Exception as exc:  # noqa: BLE001
        raise BenchError("cannot read ONNX model %s: %s" % (path, exc)) from exc
    params = 0
    for init in model.graph.initializer:
        dims = list(init.dims)
        params += int(np.prod(dims)) if dims else 1
    opsets = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    return int(params), int(max(opsets) if opsets else 0)


def make_session(onnx_path, threads):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), so,
                                providers=["CPUExecutionProvider"])


def _feed_dtype(sess):
    return np.float16 if "float16" in str(sess.get_inputs()[0].type) else np.float32


def _feed(sess, image_path, image_size):
    x = preprocess_image(load_rgb(image_path), image_size)
    return x.astype(_feed_dtype(sess))


def peak_rss_mb():
    """Peak resident set size (MB) via psutil; None when unavailable."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        for attr in ("peak_wset", "peak_pagefile"):
            value = getattr(info, attr, None)
            if value:
                return round(float(value) / (1024.0 * 1024.0), 3)
        rss = getattr(info, "rss", None)
        return round(float(rss) / (1024.0 * 1024.0), 3) if rss else None
    except Exception:  # noqa: BLE001 - optional dependency / platform detail
        return None


# ----------------------------------------------------------------------- core
def _write_csv(csv_path, row):
    path = Path(csv_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = (not path.is_file()) or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(CSV_HEADER)
        writer.writerow(row)


def bench(onnx_path, images_dir=None, list_file=None, n=200, threads=4, warmup=20,
          report_path=None, csv_path=None):
    if int(n) < 1:
        raise BenchError("--n must be >= 1")
    if int(threads) < 1:
        raise BenchError("--threads must be >= 1")
    if int(warmup) < 0:
        raise BenchError("--warmup must be >= 0")
    image_paths = resolve_images(images_dir, list_file)
    params, opset = model_info(onnx_path)
    src = Path(onnx_path).expanduser()
    size_mb = round(src.stat().st_size / (1024.0 * 1024.0), 4)

    # cold start: a fresh session, its very first forward pass
    cold_sess = make_session(src, threads)
    image_size = model_image_size(cold_sess)
    x0 = _feed(cold_sess, image_paths[0], image_size)
    t0 = time.perf_counter()
    cold_sess.run(None, {cold_sess.get_inputs()[0].name: x0})
    cold_start_ms = (time.perf_counter() - t0) * 1000.0
    del cold_sess

    sess = make_session(src, threads)
    input_name = sess.get_inputs()[0].name
    image_size = model_image_size(sess)

    for k in range(int(warmup)):
        x = _feed(sess, image_paths[k % len(image_paths)], image_size)
        sess.run(None, {input_name: x})

    timings = np.empty(int(n), dtype=np.float64)
    for k in range(int(n)):
        x = _feed(sess, image_paths[k % len(image_paths)], image_size)
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        timings[k] = (time.perf_counter() - t0) * 1000.0

    total_s = float(timings.sum()) / 1000.0
    latency = {
        "p50": round(float(np.percentile(timings, 50)), 4),
        "p95": round(float(np.percentile(timings, 95)), 4),
        "mean": round(float(timings.mean()), 4),
        "min": round(float(timings.min()), 4),
        "max": round(float(timings.max()), 4),
    }
    throughput_qps = round(float(n) / total_s, 3) if total_s > 0 else 0.0
    report = {
        "onnx": str(onnx_path),
        "size_mb": size_mb,
        "params": params,
        "opset": opset,
        "image_size": image_size,
        "n": int(n),
        "warmup": int(warmup),
        "threads": int(threads),
        "images": len(image_paths),
        "latency_ms": latency,
        "throughput_qps": throughput_qps,
        "cold_start_ms": round(cold_start_ms, 4),
        "peak_rss_mb": peak_rss_mb(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if report_path:
        rp = Path(report_path).expanduser()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n",
                      encoding="utf-8")
    if csv_path:
        _write_csv(csv_path, [str(onnx_path), size_mb, params,
                              latency["p50"], latency["p95"], latency["mean"],
                              throughput_qps, int(threads), int(n)])

    print("[bench] %s | %.3f MB | params=%d | opset=%d | threads=%d | images=%d"
          % (onnx_path, size_mb, params, opset, int(threads), len(image_paths)))
    print("[bench] latency(ms) p50=%.2f p95=%.2f mean=%.2f min=%.2f max=%.2f | qps=%.1f"
          % (latency["p50"], latency["p95"], latency["mean"], latency["min"],
             latency["max"], throughput_qps))
    print("[bench] cold_start=%.2f ms | peak_rss=%s MB | n=%d warmup=%d"
          % (cold_start_ms, report["peak_rss_mb"], int(n), int(warmup)))
    return EXIT_OK


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="CPU latency/size benchmark for a batch=1 ONNX classifier.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--images", help="image directory (recursive)")
    group.add_argument("--list", dest="list_file",
                       help="text file with one image path per line")
    ap.add_argument("--onnx", required=True, help="ONNX model path")
    ap.add_argument("--n", type=int, default=200, help="timed iterations (default 200)")
    ap.add_argument("--threads", type=int, default=4,
                    help="onnxruntime intra_op_num_threads (default 4)")
    ap.add_argument("--warmup", type=int, default=20,
                    help="warmup iterations (default 20)")
    ap.add_argument("--report", default=None, help="JSON report path")
    ap.add_argument("--csv", default=None, help="CSV file to append one row to")
    args = ap.parse_args(argv)
    try:
        return bench(args.onnx, args.images, args.list_file, args.n, args.threads,
                     args.warmup, args.report, args.csv)
    except BenchError as exc:
        print("[bench] ERROR: %s" % exc, file=sys.stderr)
        return EXIT_FAIL
    except Exception as exc:  # noqa: BLE001 - contract: any failure -> exit 2
        print("[bench] ERROR: unexpected failure: %s: %s"
              % (type(exc).__name__, exc), file=sys.stderr)
        traceback.print_exc()
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
