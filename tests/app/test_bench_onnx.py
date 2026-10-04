"""E7 效率基准工具的单测（M12 延伸 + batch/吞吐增强 + runtime 环境块）：schema 与 M07 消费口径一致。

为什么本文件放在 `tests/app/`、不新开 `tests/tools/test_bench_onnx_batch.py`：
① `docs\\09_测试与验收方案.md` §3 的用例映射表把 bench（E7）登记在 `tests/app/test_bench_onnx.py`，
   另开文件会让该表与代码对不上；
② 本文件复用 `tests/app/test_serve.py` 的动态 batch 合成 ONNX 夹具 `_make_onnx`；
   `tests/tools/` 下没有等价夹具，新文件要么重复实现、要么照样跨目录 import；
③ 同一工具的用例集中一处，改动 `tools/bench_onnx.py` 时不必在两个目录间跳。
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests.app.test_serve import IMAGE_SIZE, _make_onnx
from tools import bench_onnx

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# v1.0.0 遗留字段：F7 图（analysis/figures/builders.py）与 M07 efficiency_file 依赖
LEGACY_KEYS = ("latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "latency_std_ms",
               "model_size_mb", "runs", "warmup", "image_size", "run_id", "onnx_path",
               "created_at")
# v1.1.0 每个 batch size 的明细字段
BY_BATCH_KEYS = ("batch_size", "input_shape", "latency_p50_ms", "latency_p95_ms",
                 "latency_mean_ms", "latency_std_ms", "throughput_img_s", "runs",
                 "warmup", "image_size")
# v1.2.0 顶层 runtime 环境块（docs\07 §10：必须报告 CPU 型号与线程数，否则不可复现）
RUNTIME_KEYS = ("cpu_model", "physical_cores", "logical_cores", "onnxruntime_version",
                "intra_op_num_threads", "providers", "platform", "python_version")


def _run_bench(*args: str) -> subprocess.CompletedProcess:
    """跑 bench_onnx 子进程；强制 UTF-8（本机控制台默认 GBK，中文报错会解码失败）。"""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, "tools/bench_onnx.py", *args],
                          cwd=PROJECT_ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env)


def _make_static_batch_onnx(src: Path, dst: Path) -> Path:
    """把动态 batch 的合成 ONNX 改写为固定 batch=1（验证 batch>1 时明确报错、不静默降级）。"""
    import onnx

    model = onnx.load(str(src))
    for vi in list(model.graph.input) + list(model.graph.output):
        vi.type.tensor_type.shape.dim[0].dim_value = 1   # 赋 dim_value 会清掉 dim_param
    onnx.save(model, str(dst))
    return dst


def _bench_json(tmp_path: Path, *args: str) -> dict:
    out = tmp_path / "e7_efficiency.json"
    r = _run_bench(*args, "--out", str(out))
    assert r.returncode == 0, r.stderr
    return json.loads(out.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 遗留 schema（回归）

def test_bench_writes_efficiency_schema(tmp_path):
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    out = tmp_path / "e7_efficiency.json"
    r = _run_bench("--onnx", str(onnx), "--method", "msp",
                   "--run-id", "deadbeef0000-s0", "--image-size", "32", "--runs", "15",
                   "--warmup", "3", "--params-m", "1.23", "--out", str(out))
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


def test_bench_legacy_fields_stay_batch1_semantics(tmp_path):
    """遗留字段名与语义不变：全部存在、且与 by_batch["1"] 同值。"""
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    payload = _bench_json(tmp_path, "--onnx", str(onnx), "--method", "msp",
                          "--run-id", "deadbeef0000-s0", "--image-size", "32",
                          "--runs", "5", "--warmup", "1", "--batch-sizes", "1,4")
    entry = payload["methods"]["msp"]
    one = entry["by_batch"]["1"]
    for key in LEGACY_KEYS:
        assert key in entry, key
    for key in ("latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "latency_std_ms",
                "runs", "warmup", "image_size"):
        assert entry[key] == one[key], key
    assert entry["run_id"] == "deadbeef0000-s0"
    assert entry["onnx_path"].endswith("tiny.onnx")
    assert entry["runs"] == 5 and entry["warmup"] == 1 and entry["image_size"] == 32
    # runs 字典里是同一份 entry（+ method），字段同样齐
    run_entry = payload["runs"]["deadbeef0000-s0"]
    assert run_entry["method"] == "msp"
    for key in LEGACY_KEYS:
        assert run_entry[key] == entry[key], key


def test_bench_missing_onnx_exit2(tmp_path):
    r = _run_bench("--onnx", str(tmp_path / "missing.onnx"), "--method", "msp",
                   "--runs", "5", "--warmup", "1", "--out", str(tmp_path / "o.json"))
    assert r.returncode == 2
    assert not (tmp_path / "o.json").exists()


# ---------------------------------------------------------------- by_batch 明细

def test_bench_default_batch_sizes_are_1_4_16(tmp_path):
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    payload = _bench_json(tmp_path, "--onnx", str(onnx), "--method", "msp",
                          "--run-id", "deadbeef0000-s0", "--image-size", "32",
                          "--runs", "4", "--warmup", "1")
    entry = payload["methods"]["msp"]
    assert list(entry["by_batch"]) == ["1", "4", "16"]        # 键为字符串化的 batch size
    for bs, sub in entry["by_batch"].items():
        for key in BY_BATCH_KEYS:
            assert key in sub, (bs, key)
        assert sub["batch_size"] == int(bs)
        assert sub["runs"] == 4 and sub["warmup"] == 1 and sub["image_size"] == 32
        # 真的喂了 batch_size 张图（不是拿 batch=1 的数据冒充）
        assert sub["input_shape"] == [int(bs), 3, IMAGE_SIZE, IMAGE_SIZE]
    assert entry["throughput_img_s"] == entry["by_batch"]["1"]["throughput_img_s"]


def test_bench_by_batch_is_sorted_and_deduped(tmp_path):
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    payload = _bench_json(tmp_path, "--onnx", str(onnx), "--method", "msp",
                          "--run-id", "deadbeef0000-s0", "--image-size", "32",
                          "--runs", "3", "--warmup", "1", "--batch-sizes", "4,1,4")
    assert list(payload["methods"]["msp"]["by_batch"]) == ["1", "4"]


def test_bench_auto_adds_batch1_when_absent(tmp_path):
    """batch=1 是遗留字段口径，`--batch-sizes 4` 也必须把它测出来。"""
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    out = tmp_path / "e7_efficiency.json"
    r = _run_bench("--onnx", str(onnx), "--method", "msp", "--run-id", "deadbeef0000-s0",
                   "--image-size", "32", "--runs", "3", "--warmup", "1",
                   "--batch-sizes", "4", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert "已自动补上" in r.stderr
    entry = json.loads(out.read_text(encoding="utf-8"))["methods"]["msp"]
    assert list(entry["by_batch"]) == ["1", "4"]
    assert entry["latency_p50_ms"] == entry["by_batch"]["1"]["latency_p50_ms"]


def test_bench_fixed_batch_model_rejects_batch_gt1(tmp_path):
    """固定 batch=1 的 ONNX 遇到 batch=4 必须明确退 3（不静默用 batch=1 数据冒充）。"""
    dyn = _make_onnx(tmp_path / "tiny.onnx")
    static = _make_static_batch_onnx(dyn, tmp_path / "tiny_static.onnx")
    out = tmp_path / "o.json"
    r = _run_bench("--onnx", str(static), "--method", "msp", "--image-size", "32",
                   "--runs", "2", "--warmup", "0", "--batch-sizes", "1,4",
                   "--out", str(out))
    assert r.returncode == 3, r.stdout + r.stderr
    assert "batch=4" in r.stderr and "dynamic batch" in r.stderr
    assert not out.exists()          # 失败不留半成品产物
    ok = _run_bench("--onnx", str(static), "--method", "msp", "--image-size", "32",
                    "--runs", "2", "--warmup", "0", "--batch-sizes", "1",
                    "--out", str(out))
    assert ok.returncode == 0, ok.stderr


# ---------------------------------------------------------------- 吞吐定义

def test_summarize_latencies_throughput_definition():
    """throughput_img_s = mean(batch_size / 单次耗时(s))，逐次折算再平均。"""
    sub = bench_onnx.summarize_latencies([10.0, 20.0], batch_size=2, runs=2, warmup=0,
                                         image_size=224)
    assert sub["throughput_img_s"] == pytest.approx((2 * 1000 / 10.0 + 2 * 1000 / 20.0) / 2)
    assert sub["throughput_img_s"] == pytest.approx(150.0)
    # 不是 batch_size / mean 延迟（调和 vs 算术平均，Jensen 不等式：前者 >= 后者）
    assert sub["throughput_img_s"] > 2 * 1000 / sub["latency_mean_ms"]
    assert sub["latency_mean_ms"] == pytest.approx(15.0)
    assert sub["latency_p50_ms"] == pytest.approx(15.0)
    assert sub["latency_std_ms"] == pytest.approx(7.0710678, rel=1e-6)
    assert sub["runs"] == 2 and sub["warmup"] == 0 and sub["image_size"] == 224
    assert sub["input_shape"] == [2, 3, 224, 224]


def test_summarize_latencies_single_run_std_is_zero():
    sub = bench_onnx.summarize_latencies([8.0], batch_size=1, runs=1, warmup=20,
                                         image_size=32)
    assert sub["latency_std_ms"] == 0.0
    assert sub["throughput_img_s"] == pytest.approx(125.0)
    with pytest.raises(ValueError):
        bench_onnx.summarize_latencies([], batch_size=1, runs=0, warmup=0, image_size=32)


# ---------------------------------------------------------------- 参数校验

@pytest.mark.parametrize("bad", ["", "  ", "abc", "0", "-2", "1.5", "1,,x",
                                 str(bench_onnx.MAX_BATCH_SIZE + 1)])
def test_bench_invalid_batch_sizes_exit4(tmp_path, bad):
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    out = tmp_path / "o.json"
    r = _run_bench("--onnx", str(onnx), "--method", "msp", "--runs", "2", "--warmup", "0",
                   "--batch-sizes", bad, "--out", str(out))
    assert r.returncode == 4, r.stdout + r.stderr
    assert "ERROR" in r.stderr and "batch-sizes" in r.stderr
    assert not out.exists()


@pytest.mark.parametrize("text,expect", [("1,4,16", [1, 4, 16]), ("16,4,4,1", [1, 4, 16]),
                                         (" 1 , 4 ", [1, 4]), ("8", [8])])
def test_parse_batch_sizes_ok(text, expect):
    assert bench_onnx.parse_batch_sizes(text) == expect


def test_default_batch_sizes_constant_is_parsable():
    assert bench_onnx.parse_batch_sizes(bench_onnx.DEFAULT_BATCH_SIZES) == [1, 4, 16]


# ---------------------------------------------------------------- runtime 环境块（v1.2.0）

def test_bench_writes_top_level_runtime_block(tmp_path):
    """`runtime` 必须在**顶层**（docs\\07 §10：报告 CPU 型号与线程数），不污染 methods/runs 语义。"""
    onnx = _make_onnx(tmp_path / "tiny.onnx")
    payload = _bench_json(tmp_path, "--onnx", str(onnx), "--method", "msp",
                          "--run-id", "deadbeef0000-s0", "--image-size", "32",
                          "--runs", "3", "--warmup", "1", "--batch-sizes", "1")
    assert "runtime" in payload
    rt = payload["runtime"]
    for key in RUNTIME_KEYS:
        assert key in rt, key
    # 只读环境块：既不进 methods.<method>，也不进 runs.<run_id>
    assert "runtime" not in payload["methods"]["msp"]
    assert "runtime" not in payload["runs"]["deadbeef0000-s0"]
    # 实测值的类型/口径（跨机稳健：物理核允许 null，逻辑核必须等于 os.cpu_count()）
    assert rt["cpu_model"] is None or (isinstance(rt["cpu_model"], str) and rt["cpu_model"].strip())
    assert rt["physical_cores"] is None or (isinstance(rt["physical_cores"], int)
                                            and rt["physical_cores"] > 0)
    assert rt["logical_cores"] == os.cpu_count()
    assert isinstance(rt["onnxruntime_version"], str) and rt["onnxruntime_version"]
    assert rt["intra_op_num_threads"] is None or isinstance(rt["intra_op_num_threads"], int)
    assert rt["providers"] == ["CPUExecutionProvider"]      # 实际使用的 EP 列表
    assert isinstance(rt["platform"], str) and rt["platform"]
    assert rt["python_version"] == platform.python_version()


def test_collect_runtime_info_field_types():
    """不带参数调用：只读采集，读不到的写 null，不猜值。"""
    rt = bench_onnx.collect_runtime_info()
    for key in RUNTIME_KEYS:
        assert key in rt, key
    assert rt["intra_op_num_threads"] is None      # 没给 SessionOptions → null（不用 0 冒充）
    assert rt["providers"] is None                 # 没给 session → null
    assert rt["logical_cores"] == os.cpu_count()
    assert rt["python_version"] == platform.python_version()
    assert isinstance(rt["platform"], str) and rt["platform"]
    assert rt["physical_cores"] is None or isinstance(rt["physical_cores"], int)
    assert rt["cpu_model"] is None or isinstance(rt["cpu_model"], str)


def test_collect_runtime_info_non_windows_degrades(monkeypatch):
    """非 Windows 路径不得碰注册表、不得崩：退回 platform.processor()，空串则 null。"""
    monkeypatch.setattr(bench_onnx.platform, "system", lambda: "Linux")
    monkeypatch.setattr(bench_onnx.platform, "processor", lambda: "ARMv8 Processor rev 1")
    rt = bench_onnx.collect_runtime_info()          # 不抛异常即为通过
    assert rt["cpu_model"] == "ARMv8 Processor rev 1"
    assert rt["logical_cores"] == os.cpu_count()     # 其余字段照常采集

    monkeypatch.setattr(bench_onnx.platform, "processor", lambda: "   ")
    assert bench_onnx.collect_runtime_info()["cpu_model"] is None   # 取不到就 null


def test_collect_runtime_info_physical_cores_null_when_psutil_missing(monkeypatch):
    """psutil 未安装 → physical_cores 写 null，**不得拿 os.cpu_count() 的逻辑核数冒充**。"""
    monkeypatch.setitem(sys.modules, "psutil", None)      # import psutil → ImportError
    rt = bench_onnx.collect_runtime_info()
    assert rt["physical_cores"] is None
    assert rt["logical_cores"] == os.cpu_count()


def test_collect_runtime_info_physical_cores_null_when_psutil_returns_none(monkeypatch):
    """psutil 装了就存在、但它自己也不知道（返回 None）→ 同样写 null，不编造。"""
    fake = types.SimpleNamespace(cpu_count=lambda logical=True: None)
    monkeypatch.setitem(sys.modules, "psutil", fake)
    rt = bench_onnx.collect_runtime_info()
    assert rt["physical_cores"] is None
    assert rt["logical_cores"] == os.cpu_count()


def test_collect_runtime_info_physical_cores_from_psutil_when_available(monkeypatch):
    """psutil 可用时如实取物理核（证明上一条的 null 不是无脑写死）。"""
    fake = types.SimpleNamespace(cpu_count=lambda logical=True: 32 if logical else 8)
    monkeypatch.setitem(sys.modules, "psutil", fake)
    rt = bench_onnx.collect_runtime_info()
    assert rt["physical_cores"] == 8
    assert rt["logical_cores"] == os.cpu_count()


def test_collect_runtime_info_intra_op_threads_from_session_options():
    """intra_op_num_threads 读的是 SessionOptions 的**设定值**；未显式设置时为 0（ORT 自决）。"""
    import onnxruntime as ort

    so = ort.SessionOptions()
    assert bench_onnx.collect_runtime_info(sess_options=so)["intra_op_num_threads"] == 0
    so.intra_op_num_threads = 3
    rt = bench_onnx.collect_runtime_info(sess_options=so,
                                         providers=["CPUExecutionProvider"])
    assert rt["intra_op_num_threads"] == 3
    assert rt["providers"] == ["CPUExecutionProvider"]
