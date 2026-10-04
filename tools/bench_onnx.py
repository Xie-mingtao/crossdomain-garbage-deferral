"""E7 效率基准（ONNX CPU）：延迟分布 / 吞吐 / 模型体积 / 参数量 → `artifacts/tables/e7_efficiency.json`。

输出 schema（v1.2.0；v1.0.0/v1.1.0 的字段**全部保留、名字与语义不变**，新增字段一律为追加）：
    {"schema_version": "1.2.0", "created_at": "...",
     # —— v1.2.0 新增：**本次执行**的运行环境快照（只读采集，见下方"runtime 块"）；
     #    下面是本机（未装 psutil）的真实样例，故 physical_cores 为 null
     "runtime": {"cpu_model": "13th Gen Intel(R) Core(TM) i9-13900HX",
                 "physical_cores": null, "logical_cores": 32,
                 "onnxruntime_version": "1.30.0", "intra_op_num_threads": 0,
                 "providers": ["CPUExecutionProvider"],
                 "platform": "Windows-11-10.0.26200-SP0", "python_version": "3.13.16"},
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

runtime 块（v1.2.0，顶层，**不属于任何 method**）
----------------------------------------------
ONNX CPU 吞吐对线程数极敏感，不记录就无法复现（契约 `docs\\07` §10："报告 CPU 型号与线程数"）。
因此每次执行都把环境**只读**采集到顶层 `"runtime"`（不塞进 `methods.<method>`，避免污染既有
字段语义），全部取值如实读取、**取不到一律 `null`，不估算、不用逻辑核数冒充物理核数**：

| 键 | 来源 | 取不到时 |
| --- | --- | --- |
| `cpu_model` | Windows：注册表 `HKLM\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\\ProcessorNameString`（`platform.processor()` 在 Windows 只给家族串，不含型号）；非 Windows 或读注册表失败：`platform.processor()` | `null` |
| `physical_cores` | 仅 `psutil.cpu_count(logical=False)`（psutil 缺失或返回 `None` → `null`） | `null` |
| `logical_cores` | `os.cpu_count()`（为 `None` 时退回 `psutil.cpu_count(logical=True)`） | `null` |
| `onnxruntime_version` | `onnxruntime.__version__` | `null` |
| `intra_op_num_threads` | 传给 session 的 `SessionOptions` 上的**设定值**；本工具不显式设置，故通常是 `0` = "由 ONNX Runtime 自决"（改它会改变与既有产物的可比性） | `null` |
| `providers` | `InferenceSession.get_providers()`（实际使用的 EP 列表） | `null` |
| `platform` | `platform.platform()`（含 OS 版本） | `null` |
| `python_version` | `platform.python_version()` | `null` |

`methods`/`runs` 可由多条命令**跨机合并**补齐，而 `runtime` 描述的是**最后一次写入**的执行环境：
两者语义不同，不要拿 `runtime` 去解释同一文件里更早写入的条目。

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
- 顶层 `runtime` 是**本次执行**的只读环境快照（CPU 型号/核数/ONNX Runtime 版本/线程数/EP 列表），
  采集过程不写任何配置、不改线程数，只读不猜：拿不到的项写 `null`。
- 已存在的输出文件按 method/run_id 合并（同一文件可由多条命令逐步补齐），写临时文件后原子替换；
  合并只发生在 `methods`/`runs`，`runtime` 每次都被本次执行覆盖。
退出码：0 成功；2 输入失败；3 基准失败；4 参数非法。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.lib.config import project_path, utc_now          # noqa: E402
from analysis.lib.runlog import write_json_atomic              # noqa: E402

SCHEMA_VERSION = "1.2.0"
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


def cpu_model() -> str | None:
    """CPU 型号字符串（只读）；拿不到返回 ``None``，**不编造**。

    Windows 注册表 `ProcessorNameString` 含真实型号（本机实测 "13th Gen Intel(R) Core(TM)
    i9-13900HX"），而 `platform.processor()` 在 Windows 只给家族串（本机实测 "Intel64 Family 6
    Model 183 Stepping 1, GenuineIntel"，看不到型号）——故 Windows 优先读注册表。非 Windows
    平台**不会**走到注册表分支（`winreg` 只在分支内 import，且整段 try/except），退回
    `platform.processor()`；该调用返回空串/空白时写 `null`，而不是拿机器架构
    （`platform.machine()`）冒充 CPU 型号。
    """
    try:
        if platform.system() == "Windows":
            try:
                import winreg                      # 仅 Windows 提供；非 Windows 下 ImportError
                with winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                    name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(name).strip():
                    return str(name).strip()
            except (ImportError, OSError, ValueError):
                pass                               # 无权限/键缺失/非 Windows → 走下面的兜底
        return platform.processor().strip() or None
    except Exception:                              # noqa: BLE001 —— 环境采集绝不能让基准失败
        return None


def core_counts() -> tuple[int | None, int | None]:
    """``(physical_cores, logical_cores)``；取不到写 ``None``，**不编造**。

    物理核只有 `psutil.cpu_count(logical=False)` 一个可信来源：psutil 未安装、调用抛错或返回
    `None` 时写 `null`（**不得**用 `os.cpu_count()` 的逻辑核数顶替，两者可能差一倍）。
    逻辑核用 `os.cpu_count()`，它为 `None` 时才退回 psutil。
    """
    psutil = None
    try:
        import psutil as _psutil                    # 可选依赖：未安装不是错误
        psutil = _psutil
    except Exception:                               # noqa: BLE001
        psutil = None

    physical: int | None = None
    if psutil is not None:
        try:
            n = psutil.cpu_count(logical=False)
            physical = int(n) if n else None         # psutil 可能返回 None → 如实写 null
        except Exception:                            # noqa: BLE001
            physical = None

    logical = os.cpu_count()
    if logical is None and psutil is not None:
        try:
            n = psutil.cpu_count(logical=True)
            logical = int(n) if n else None
        except Exception:                            # noqa: BLE001
            logical = None
    return physical, (None if logical is None else int(logical))


def collect_runtime_info(sess_options=None, providers=None) -> dict:
    """只读采集运行环境 → 顶层 `runtime` 块（契约 `docs\\07` §10 要求报告 CPU 型号与线程数）。

    参数都可省略（省略即该字段写 ``null`` 而不是猜一个值）：`sess_options` 用于读
    `intra_op_num_threads` 的**设定值**（本工具不显式设置 → 通常是 `0`，含义是"由 ONNX Runtime
    自决"，不要把它当成实际线程数）、`providers` 传 `InferenceSession.get_providers()` 的结果。
    纯只读：不写配置、不改线程数、不启动进程。
    """
    physical, logical = core_counts()
    intra_op = None
    if sess_options is not None:
        try:
            intra_op = int(sess_options.intra_op_num_threads)
        except (AttributeError, TypeError, ValueError):
            intra_op = None
    try:
        import onnxruntime as ort
        ort_version: str | None = str(ort.__version__)
    except Exception:                               # noqa: BLE001
        ort_version = None
    try:
        platform_str: str | None = platform.platform() or None
    except Exception:                               # noqa: BLE001
        platform_str = None
    try:
        py_version: str | None = platform.python_version() or None
    except Exception:                               # noqa: BLE001
        py_version = None
    return {
        "cpu_model": cpu_model(),
        "physical_cores": physical,
        "logical_cores": logical,
        "onnxruntime_version": ort_version,
        "intra_op_num_threads": intra_op,
        "providers": list(providers) if providers else None,
        "platform": platform_str,
        "python_version": py_version,
    }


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
    """逐 batch size 计时；返回遗留字段（=batch 1 口径）+ `by_batch` 明细 + `runtime` 环境块。

    `batch_sizes` 省略时退化为只测 batch=1（与 v1.0.0 行为一致）。
    返回值里的 `runtime` 由 `main()` 提到产物**顶层**（不写进 `methods`/`runs`）。
    """
    import onnxruntime as ort

    sizes = sorted({int(b) for b in (batch_sizes or [1])})
    if sizes[0] <= 0:
        raise ValueError(f"batch_sizes 必须为正整数：{sizes}")
    # 遗留字段（latency_* / runs / warmup / image_size）的口径固定为 batch=1，
    # 因此 batch=1 必须被测量；main() 负责在缺 1 时补齐，这里只做防御。
    if 1 not in sizes:
        raise ValueError(f"bench() 需要测量 batch=1（遗留字段口径），收到 {sizes}")

    # 显式持有 SessionOptions：只为把 intra_op_num_threads 的设定值**如实**写进 runtime，
    # 不设任何线程参数（行为与 v1.1.0 完全一致，否则与既有产物的数字不可比）。
    sess_options = ort.SessionOptions()
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_options,
                                providers=["CPUExecutionProvider"])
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

    # 遗留字段 = batch=1 的统计量（去掉 batch 专属的 batch_size），再挂上 by_batch 与 runtime
    base = {k: v for k, v in by_batch["1"].items() if k != "batch_size"}
    base["by_batch"] = by_batch
    base["runtime"] = collect_runtime_info(sess_options, sess.get_providers())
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
    # runtime 只放顶层：methods.<method> / runs.<run_id> 的字段语义（都是"测出来的"）保持不变
    runtime = entry.pop("runtime", None)
    out_path = project_path(args.out)
    payload = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(),
               "runtime": runtime, "methods": {}, "runs": {}}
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
    rt = runtime or {}
    print(f"  runtime：cpu={rt.get('cpu_model')!r}，physical_cores={rt.get('physical_cores')}，"
          f"logical_cores={rt.get('logical_cores')}，"
          f"intra_op_num_threads={rt.get('intra_op_num_threads')}，"
          f"ort={rt.get('onnxruntime_version')}，providers={rt.get('providers')}，"
          f"platform={rt.get('platform')!r}，python={rt.get('python_version')}")
    for bs, sub in entry["by_batch"].items():
        print(f"  batch={bs}：p50={sub['latency_p50_ms']:.3f} ms，"
              f"p95={sub['latency_p95_ms']:.3f} ms，"
              f"throughput={sub['throughput_img_s']:.1f} img/s（runs={sub['runs']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
