"""tests/app4：D-53 单所有者推理线程 —— 线程泄漏回归。

背景（2026-10-07 实测，详见 app/infer.py 模块 docstring）
--------------------------------------------------------
Flask ``threaded=True`` 下**每个请求都是一个新建的 Python 线程**；torch/onnxruntime
底下的 OpenMP 按 *master 线程* 维护线程池，于是每个请求都新建一支 team 且不被回收。
实测 ``/classify`` 每请求 +≈21 线程 / +≈78 MB 私有内存；20 分钟后 7846 线程 / 40.7 GB，
最终以 ``RuntimeError: Couldn't open shared file mapping ... 1455``（Windows commit 上限）
崩掉服务，并连带杀死同机训练。

本文件既测**机制**（``submit_inference``），也测**接线**（``app/serve.py`` 必须把重推理
交给工作线程）。后者是防回归的关键：谁把直接调用改回来，接线用例会立刻失败。
"""

from __future__ import annotations

import io
import re
import threading
import time
from pathlib import Path

import pytest

from app import infer


# ---------------- 机制 ----------------

def test_submit_runs_on_one_dedicated_thread():
    idents = [infer.submit_inference(lambda: threading.get_ident()) for _ in range(25)]
    assert len(set(idents)) == 1                  # 始终同一条线程
    assert idents[0] != threading.get_ident()     # 且不是调用线程
    assert idents[0] == infer.worker_ident()


def test_submit_does_not_grow_thread_count():
    infer.submit_inference(lambda: None)          # 预热：先把工作线程建好
    time.sleep(0.05)
    before = threading.active_count()
    for _ in range(50):
        assert infer.submit_inference(lambda: 1) == 1
    time.sleep(0.05)
    assert threading.active_count() == before     # 50 次调用不得新增任何线程


def test_exception_is_replayed_with_original_type():
    class Boom(ValueError):
        pass

    def boom():
        raise Boom("nope")

    with pytest.raises(Boom, match="nope"):
        infer.submit_inference(boom)
    assert infer.thread_report()["worker_alive"] is True      # 异常不得杀死工作线程
    assert infer.submit_inference(lambda: "still ok") == "still ok"


def test_reentrant_submit_runs_inline_without_deadlock():
    """工作线程内部再 submit 必须就地执行，否则会排队等自己 -> 死锁。"""

    def outer():
        me = threading.get_ident()
        inner = infer.submit_inference(lambda: threading.get_ident())
        return me, inner

    me, inner = infer.submit_inference(outer, timeout=5.0)
    assert me == inner


def test_timeout_raises_inference_timeout():
    def slow():
        time.sleep(1.0)

    with pytest.raises(infer.InferenceTimeout):
        infer.submit_inference(slow, timeout=0.2)
    assert infer.thread_report()["worker_timeout"] >= 1


def test_pin_thread_env_sets_passive_wait_and_respects_existing(monkeypatch):
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "OMP_WAIT_POLICY", "KMP_BLOCKTIME", "OMP_DYNAMIC")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    got = infer.pin_thread_env()
    assert got["OMP_WAIT_POLICY"] == "PASSIVE"    # 关键：默认 ACTIVE 会自旋烧核
    assert got["KMP_BLOCKTIME"] == "0"
    assert got["OMP_DYNAMIC"] == "FALSE"
    assert got["OMP_NUM_THREADS"] is None         # 不传 num_threads 就不写死 team 规模

    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    got2 = infer.pin_thread_env(num_threads=4)    # 已存在的不覆盖
    assert got2["OMP_WAIT_POLICY"] == "ACTIVE"
    assert got2["OMP_NUM_THREADS"] == "4"


def test_active_request_threads_counts_werkzeug_style_names():
    def worker():
        time.sleep(0.3)

    base = infer.active_request_threads()
    thread = threading.Thread(target=worker, name="Thread-99999")
    thread.start()
    try:
        assert infer.active_request_threads() == base + 1
    finally:
        thread.join()
    assert infer.active_request_threads() == base


def test_thread_report_shape():
    rep = infer.thread_report()
    for key in ("active_threads", "request_threads", "worker_alive", "worker_ident",
                "worker_queue_depth", "omp_wait_policy", "os_threads", "cpu_seconds"):
        assert key in rep
    assert rep["worker_alive"] is True


def test_os_thread_count_is_the_metric_that_sees_the_leak():
    """原始事故是 8,790 个 **OS** 线程（OpenMP 原生线程）。

    ``threading.active_count()`` 看不见它们，所以只测 Python 线程数的验收会在
    故障版本上"通过"。本测试固定 os_thread_count 可用且**不随调用增长**。
    """
    n0 = infer.os_thread_count()
    if n0 is None:
        import pytest
        pytest.skip("非 Windows：os_thread_count 返回 None")
    assert isinstance(n0, int) and n0 >= 1
    for _ in range(50):
        infer.submit_inference(lambda: 1)
    n1 = infer.os_thread_count()
    assert n1 <= n0 + 2, (n0, n1)          # 常驻工作线程只建一次，不应随请求增长


def test_process_cpu_seconds_is_monotonic():
    a = infer.process_cpu_seconds()
    assert isinstance(a, float) and a >= 0.0
    b = infer.process_cpu_seconds()
    assert b >= a


# ---------------- 接线（防回归） ----------------

SERVE_SRC = Path(__file__).resolve().parents[2] / "app" / "serve.py"


def _flat_serve() -> str:
    return re.sub(r"\s+", " ", SERVE_SRC.read_text(encoding="utf-8"))


def test_serve_routes_all_inference_through_worker():
    flat = _flat_serve()
    assert flat.count("submit_inference(service.predict_one, data)") == 2   # 单图 + 批量
    assert "submit_inference(service4.classify, data)" in flat
    assert "submit_inference(service.research_probs, data)" in flat
    assert "submit_inference( store4.submit_review, sha1, cat," in flat
    # 反面：裸调用一律不许再出现（这正是泄漏的写法）
    assert "body = service.predict_one(" not in flat
    assert "body = service4.classify(" not in flat
    assert 'body["research6"] = service.research_probs(' not in flat
    assert "res = store4.submit_review(" not in flat


def test_serve_pins_thread_env_and_exposes_thread_report():
    flat = _flat_serve()
    assert flat.count("pin_thread_env()") >= 2            # create_app + main
    assert 'body["threads"] = thread_report()' in flat


# ---------------- 集成：请求不得在请求线程上做推理 ----------------

@pytest.fixture(scope="module")
def tiny_app(tmp_path_factory):
    """自建微型 4 类服务（与 tests/app4 其余用例同一套夹具）。"""
    from app.serve import create_app
    from tests.app4._helpers4 import app_config, c4_config, tiny_onnx_logits_emb

    work = tmp_path_factory.mktemp("inferworker")
    onnx4 = tiny_onnx_logits_emb(work / "tiny4.onnx", classes=4)
    app, _svc = create_app(app_config(work, c4_config(work, onnx4)),
                           log_name="serve4_infer_test")
    app.config.update(TESTING=True)
    return app


def test_classify_executes_on_the_worker_thread(tiny_app):
    from tests.app4._helpers4 import jpg

    svc4 = tiny_app.extensions["wood_service4"]
    assert svc4 is not None and svc4.loaded is True
    seen: list[int] = []
    original = svc4.classify

    def spy(data):
        seen.append(threading.get_ident())
        return original(data)

    svc4.classify = spy
    try:
        client = tiny_app.test_client()
        resp = client.post("/classify", data={"image": (io.BytesIO(jpg()), "a.jpg")},
                           content_type="multipart/form-data")
    finally:
        svc4.classify = original

    assert resp.status_code == 200, resp.get_data(as_text=True)[:300]
    assert len(seen) == 1
    assert seen[0] == infer.worker_ident()        # 跑在常驻工作线程上
    assert seen[0] != threading.get_ident()       # 不在请求（调用）线程上


def test_healthz_exposes_thread_report(tiny_app):
    resp = tiny_app.test_client().get("/healthz")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "threads" in body
    assert body["threads"]["worker_alive"] is True