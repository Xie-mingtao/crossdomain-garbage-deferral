"""E7 效率基准（ONNX CPU）：延迟分布 / 吞吐 / 模型体积 / 参数量 → `artifacts/tables/e7_efficiency.json`。

输出 schema（v1.1.0；v1.0.0 的字段**全部保留、名字与语义不变**，新增字段一律为追加）：
    {"schema_version": "1.1.0", "created_at": "...",
     "methods": {"<method>": {
         # —— v1.0.0 遗留字段：口径固定为 batch=1（F7 图与 M07 `efficiency_file` 依赖它们）
         "latency_p50_ms": ..., "latency_p95_ms": ..., "latency_mean_ms": ...,
         "latency_std_ms": ..., "model_size_mb": ..., "params_m": ...,
         "runs": ..., "warmup": ..., "image_size": ...,
         "run_id": "...", "onnx_path": "...", "created_at": "...",
         # —— v1.1.0 新增
         "throughput_img_s": ...,                        # batch=1 的吞吐（= by_batch["1"] 同值）
         "input_shape": [1, 3, 224, 224],                # batch=1 的实际输入形状（= by_batch["1"]）
         "by_batch": {"1": {...}, "4": {...}, "16": {...}}}},   # 键为字符串化的 batch size
     "runs": {"<run_id>": {同上 + "method"}}}

`by_batch[<b>]` 的字段：`batch_size`、`input_shape`、`latency_p50_ms`、`latency_p95_ms`、
`latency_mean_ms`、`latency_std_ms`、`throughput_img_s`、`runs`、`warmup`、`image_size`。

`throughput_img_s = mean(batch_size / 单次耗时(s))`（**逐次取倒数再平均**）；它与
`batch_size / latency_mean_ms` 只是近似相等（调和平均 vs 算术平均），不要互相替代。

用法
----
    python tools/bench_onnx.py --onnx artifacts/models/<run_id>.onnx \
        --method msp --run-id <run_id> [--image-size 224] [--runs 200] [--warmup 20] \
        [--batch-sizes 1,4,16] [--weights artifacts/weights/<run_id>.pt] \
        [--out artifacts/tables/e7_efficiency.json]

说明
----
- 计时用 ``time.perf_counter``，默认 warmup 20 次、正式 200 次；报告 p50/p95/mean，**如实返回**。
- 逐个 batch size 升序**串行**测量；每个 batch size 各自 warmup + 计时，不共享计时样本。
- `batch=1` 是遗留字段的口径，**始终会测**：`--batch-sizes` 未列出 1 时自动补上（stderr 提示），
  以保证 `methods.<method>` 下既有字段的名字与语义不变。
- `--batch-sizes` >1 要求 ONNX 是 dynamic batch（契约 §6.5 C4）；固定 batch=1 的模型请传
  `--batch-sizes 1`，否则该 batch size 会明确报错退 3（不静默降级、不用 batch=1 数据冒充）。
- `params_m` 仅在给出 ``--weights``（或显式 ``--params-m``）时输出；无法读取时省略该字段。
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

SCHEMA_VERSION = "1.1.0"
DEFAULT_OUT = "artifacts/tables/e7_efficiency.json"
DEFAULT_BATCH_SIZES = "1,4,16"
# 单次前向的 batch 上限：仅用于挡住 `--batch-sizes 100000` 这类会先 OOM 再崩的输入
# （batch=256 时输入张量约 154 MB）。服务端点另有 ≤32 的约定（契约 §7.2），与本工具无关。
MAX_BATCH_SIZE = 256


def _count_params_m(weights: Path) -> float:
    import torch

    payload = torch.load(weights, map_location="cpu")
    state = payload.get("model_state", payload)
    total = int(sum(int(v.numel()) for v in state.values() if hasattr(v, "numel")))
    return total / 1e6


def parse_batch_sizes(text: str) -> list[int]:
    """解析 `--batch-sizes`（逗号分隔）→ 升序去重的正整数列表；非法则 ValueError。

    去重与容忍空白项（`1,4,` 的尾逗号）是**有意**的：`1,1,4` 与 `1,4` 等价，重复测同一
    batch 只会浪费时间。非法项（非整数 / ≤0 / 超过 `MAX_BATCH_SIZE`）一律在开跑前报错
    （调用方退 4），不做"跳过坏值"的静默降级；全空串同样报错。
    """
    items = [s.strip() for s in str(text).split(",")]
    items = [s for s in items if s]
    if not items:
        raise ValueError("batch-sizes 为空：至少要给一个正整数（如 1,4,16）")
    sizes: list[int] = []
    for s in items:
        try:
            b = int(s)
        except ValueError:
            raise ValueError(f"batch-sizes 含非整数项：{s!r}（应为逗号分隔的正整数，如 1,4,16）") from None
        if b <= 0:
            raise ValueError(f"batch-sizes 必须为正整数，收到 {b}")
        if b > MAX_BATCH_SIZE:
            raise ValueError(f"batch-sizes 单项不得超过 {MAX_BATCH_SIZE}，收到 {b}")
        sizes.append(b)
    return sorted(set(sizes))


def summarize_latencies(lat_ms, batch_size: int, runs: int, warmup: int,
                        image_size: int) -> dict:
    """把逐次耗时（ms）汇总成一个 batch size 的统计量（纯函数，便于单测）。

    `throughput_img_s = mean(batch_size / 单次耗时(s))`：对每次迭代分别折算再平均，
    等价于 `mean(batch_size * 1000 / lat_ms)`，即**每次迭代吞吐的算术平均**。
    """
    arr = np.asarray(lat_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("lat_ms 为空：没有计时样本")
    return {
        "batch_size": int(batch_size),
        "input_shape": [int(batch_size), 3, int(image_size), int(image_size)],
        "latency_p50_ms": float(np.percentile(arr, 50)),
        "latency_p95_ms": float(np.percentile(arr, 95)),
        "latency_mean_ms": float(arr.mean()),
        "latency_std_ms": float(arr.std(ddof=1)) if runs > 1 else 0.0,
        "throughput_img_s": float(np.mean(batch_size * 1000.0 / arr)),
        "runs": int(runs),
        "warmup": int(warmup),
        "image_size": int(image_size),
    }


def bench(onnx_path: Path, image_size: int, runs: int, warmup: int,
          batch_sizes: list[int] | None = None) -> dict:
    """逐 batch size 计时；返回遗留字段（=batch 1 口径）+ `by_batch` 明细。

    `batch_sizes` 省略时退化为只测 batch=1（与 v1.0.0 行为一致）。
    """
    import onnxruntime as ort

    sizes = sorted({int(b) for b in (batch_sizes or [1])})
    if sizes[0] <= 0:
        raise ValueError(f"batch_sizes 必须为正整数：{sizes}")
    # 遗留字段（latency_* / runs / warmup / image_size）的口径固定为 batch=1，
    # 因此 batch=1 必须被测量；main() 负责在缺 1 时补齐，这里只做防御。
    if 1 not in sizes:
        raise ValueError(f"bench() 需要测量 batch=1（遗留字段口径），收到 {sizes}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    name = inp.name
    out_name = sess.get_outputs()[0].name

    by_batch: dict[str, dict] = {}
    for bs in sizes:
        # 每个 batch size 用同一 seed 生成同分布输入（口径与 v1.0.0 的 batch=1 一致）
        x = np.random.default_rng(0).standard_normal(
            (bs, 3, image_size, image_size)).astype(np.float32)
        try:
            for _ in range(warmup):
                sess.run([out_name], {name: x})
            lat: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                sess.run([out_name], {name: x})
                lat.append((time.perf_counter() - t0) * 1000.0)
        except Exception as exc:                                # noqa: BLE001
            raise RuntimeError(
                f"batch={bs} 推理失败（{type(exc).__name__}: {exc}）；若该 ONNX 导出时 "
                f"batch 固定为 1，请用 --batch-sizes 1，或重新导出 dynamic batch"
                f"（见 tools/check_onnx_roundtrip.py）") from exc
        by_batch[str(bs)] = summarize_latencies(lat, bs, runs, warmup, image_size)

    # 遗留字段 = batch=1 的统计量（去掉 batch 专属的 batch_size），再挂上 by_batch
    base = {k: v for k, v in by_batch["1"].items() if k != "batch_size"}
    base["by_batch"] = by_batch
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E7 ONNX 效率基准")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch-sizes", default=DEFAULT_BATCH_SIZES,
                    help=f"逗号分隔的 batch size 列表（默认 {DEFAULT_BATCH_SIZES}）；"
                         "逐个计时，明细写入 by_batch；batch=1 为遗留字段口径，缺省会自动补上")
    ap.add_argument("--weights", default=None, help="可选：计算参数量（.pt）")
    ap.add_argument("--params-m", type=float, default=None, help="可选：直接给定参数量（百万）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if args.runs <= 0 or args.warmup < 0 or args.image_size <= 0:
        print("ERROR: runs>0、warmup>=0、image-size>0", file=sys.stderr)
        return 4
    try:
        batch_sizes = parse_batch_sizes(args.batch_sizes)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 4
    if 1 not in batch_sizes:
        # 遗留字段口径固定 batch=1（F7 图/M07 依赖），故自动补测并在 stderr 明示
        batch_sizes = sorted({1, *batch_sizes})
        print(f"提示：--batch-sizes 未含 1，已自动补上（遗留字段按 batch=1 口径）："
              f"{','.join(str(b) for b in batch_sizes)}", file=sys.stderr)

    onnx_path = project_path(args.onnx)
    if not onnx_path.is_file():
        print(f"ERROR: ONNX 不存在：{onnx_path}", file=sys.stderr)
        return 2

    try:
        entry = bench(onnx_path, args.image_size, args.runs, args.warmup, batch_sizes)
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
    print(f"效率基准完成：{out_path}（batch=1：p50={entry['latency_p50_ms']:.3f} ms，"
          f"p95={entry['latency_p95_ms']:.3f} ms，"
          f"throughput={entry['throughput_img_s']:.1f} img/s，"
          f"size={entry['model_size_mb']:.2f} MB）")
    for bs, sub in entry["by_batch"].items():
        print(f"  batch={bs}：p50={sub['latency_p50_ms']:.3f} ms，"
              f"p95={sub['latency_p95_ms']:.3f} ms，"
              f"throughput={sub['throughput_img_s']:.1f} img/s（runs={sub['runs']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
