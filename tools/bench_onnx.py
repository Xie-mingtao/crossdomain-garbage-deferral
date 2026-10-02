"""E7 效率基准（ONNX CPU）：延迟分布 / 模型体积 / 参数量 → `artifacts/tables/e7_efficiency.json`。

输出 schema（与 M07 `analysis/metrics.py` 的 `efficiency_file` 消费口径一致）：
    {"schema_version": "1.0.0", "created_at": "...",
     "methods": {"<method>": {"latency_p50_ms": ..., "latency_p95_ms": ...,
                              "latency_mean_ms": ..., "model_size_mb": ...,
                              "params_m": ..., "runs": ..., "image_size": ...,
                              "source": "...", "onnx_path": "...", "created_at": "..."}},
     "runs": {"<run_id>": {同上}}}

用法
----
    python tools/bench_onnx.py --onnx artifacts/models/<run_id>.onnx \
        --method msp --run-id <run_id> [--image-size 224] [--runs 200] [--warmup 20] \
        [--weights artifacts/weights/<run_id>.pt] [--out artifacts/tables/e7_efficiency.json]

说明
----
- 计时用 ``time.perf_counter``，默认 warmup 20 次、正式 200 次；报告 p50/p95/mean，**如实返回**。
- ``params_m`` 仅在给出 ``--weights``（或显式 ``--params-m``）时输出；无法读取时省略该字段。
- 已存在的输出文件按 method/run_id 合并（同一文件可由多条命令逐步补齐），写临时文件后原子替换。
退出码：0 成功；2 输入失败；3 基准失败；4 参数非法。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.lib.config import project_path, utc_now          # noqa: E402
from analysis.lib.runlog import write_json_atomic              # noqa: E402

SCHEMA_VERSION = "1.0.0"
DEFAULT_OUT = "artifacts/tables/e7_efficiency.json"


def _count_params_m(weights: Path) -> float:
    import torch

    payload = torch.load(weights, map_location="cpu")
    state = payload.get("model_state", payload)
    total = int(sum(int(v.numel()) for v in state.values() if hasattr(v, "numel")))
    return total / 1e6


def bench(onnx_path: Path, image_size: int, runs: int, warmup: int) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    name = inp.name
    x = np.random.default_rng(0).standard_normal((1, 3, image_size, image_size)).astype(np.float32)
    out_name = sess.get_outputs()[0].name
    for _ in range(warmup):
        sess.run([out_name], {name: x})
    lat = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run([out_name], {name: x})
        lat.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.array(lat, dtype=np.float64)
    return {
        "latency_p50_ms": float(np.percentile(lat_arr, 50)),
        "latency_p95_ms": float(np.percentile(lat_arr, 95)),
        "latency_mean_ms": float(lat_arr.mean()),
        "latency_std_ms": float(lat_arr.std(ddof=1)) if runs > 1 else 0.0,
        "runs": int(runs),
        "warmup": int(warmup),
        "image_size": int(image_size),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E7 ONNX 效率基准")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--weights", default=None, help="可选：计算参数量（.pt）")
    ap.add_argument("--params-m", type=float, default=None, help="可选：直接给定参数量（百万）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if args.runs <= 0 or args.warmup < 0 or args.image_size <= 0:
        print("ERROR: runs>0、warmup>=0、image-size>0", file=sys.stderr)
        return 4
    onnx_path = project_path(args.onnx)
    if not onnx_path.is_file():
        print(f"ERROR: ONNX 不存在：{onnx_path}", file=sys.stderr)
        return 2

    try:
        entry = bench(onnx_path, args.image_size, args.runs, args.warmup)
        entry["model_size_mb"] = onnx_path.stat().st_size / (1024 ** 2)
        if args.params_m is not None:
            entry["params_m"] = float(args.params_m)
        elif args.weights:
            wpath = project_path(args.weights)
            if wpath.is_file():
                entry["params_m"] = _count_params_m(wpath)
    except Exception as exc:                                    # noqa: BLE001
        print(f"BENCH ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    entry.update({"method": args.method, "run_id": args.run_id or onnx_path.stem,
                  "onnx_path": str(onnx_path), "created_at": utc_now()})
    out_path = project_path(args.out)
    payload = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(),
               "methods": {}, "runs": {}}
    if out_path.is_file():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                payload["methods"] = old.get("methods") or {}
                payload["runs"] = old.get("runs") or {}
        except Exception:                                       # noqa: BLE001
            pass
    key = entry["run_id"]
    payload["methods"][args.method] = {k: v for k, v in entry.items() if k != "method"}
    payload["runs"][key] = entry
    write_json_atomic(out_path, payload)
    print(f"效率基准完成：{out_path}（p50={entry['latency_p50_ms']:.3f} ms，"
          f"p95={entry['latency_p95_ms']:.3f} ms，size={entry['model_size_mb']:.2f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
