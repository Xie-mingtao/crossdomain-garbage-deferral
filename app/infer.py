# -*- coding: utf-8 -*-
r"""app.infer — 单所有者推理线程与线程池固定（D-53）。

为什么需要这一层
----------------
Flask 以 ``threaded=True`` 运行时，**每个请求都是一个新建的 Python 线程**。
torch / onnxruntime 底下的 OpenMP（libgomp / libiomp）是按 *master 线程* 维护线程池的：
一个新的 master 线程调进来，就**新建一支 thread team**（规模 = ``OMP_NUM_THREADS``，
未设置时 ≈ 逻辑核数）。请求结束、Python 线程退出后，这些 team 线程既不被回收，
在默认 ``OMP_WAIT_POLICY=ACTIVE`` 下还会**自旋烧核**。

2026-10-07 实测（本机 32 逻辑核，服务跑在 ``_venv\gpu``，torch 2.14.1+cu126）：

====================================  =========================================
现象                                  数值
====================================  =========================================
``/classify`` 每请求线程增量            ≈ 21
每请求私有内存增量                      ≈ 78 MB
空闲（无流量）时 30 s 线程增量          +161（≈5.4 线程/s）
30 s CPU 增量                           +456 s（≈15 核满载）
累计（运行 20 min、约 600 请求）        7846 线程 / 40.7 GB 私有内存
最终失败形态                            ``RuntimeError: Couldn't open shared
                                        file mapping ... 1455``（Windows commit
                                        上限），连带杀死同时段的训练进程
====================================  =========================================

做法
----
把所有重推理（torch / onnxruntime）固定到**一条常驻工作线程**上：

1. OpenMP 永远只看到同一个 master -> team 只建一次，不再随请求增长；
2. HTTP 请求线程只负责 I/O 与排队，自身不进入 BLAS/OMP；
3. 推理天然串行——单请求本来就把全核吃满，串行不损失吞吐，反而消除了线程抖动；
4. ``pin_thread_env()`` 在 import torch/onnxruntime **之前** 把 ``OMP_WAIT_POLICY``
   设为 ``PASSIVE``，空闲时不再自旋。

契约
----
* 同一 ``fn``/参数经过本模块与直接调用**结果逐位相同**（只是换了执行线程）。
* 工作线程内再调 ``submit_inference`` 不会死锁：检测到重入时**就地执行**。
* 工作线程内抛出的异常在调用线程**原样重放**（保留异常类型，便于上层 except）。
* 超时抛 ``InferenceTimeout``，不会静默吞掉。
"""

from __future__ import annotations

import os
import queue
import threading
import time

__all__ = [
    "pin_thread_env", "submit_inference", "InferenceTimeout", "worker_ident",
    "worker_thread", "thread_report", "active_request_threads", "INLINE_NAMES",
    "os_thread_count", "process_cpu_seconds",
]

_PINNED = False


def pin_thread_env(num_threads: int | None = None) -> dict:
    """在 import torch/onnxruntime **之前** 调一次，固定 BLAS/OMP 线程行为。

    已存在的环境变量不覆盖（用户/NVIDIA 运行时显式设置优先）。返回最终生效值，
    便于 ``--check`` 打印与测试断言。

    ``OMP_WAIT_POLICY=PASSIVE``：空闲即让出 CPU（默认 ACTIVE 会自旋烧核）。
    ``KMP_BLOCKTIME=0``：Intel OpenMP 的空闲等待同样归零。
    ``OMP_DYNAMIC=FALSE``：禁止运行时缩减 team，保证行为可复现。

    ``num_threads`` 为空时**不写** ``*_NUM_THREADS``——单所有者线程下 team 只建一次，
    规模取逻辑核数即可（本机 32）；若要给同机训练让路，显式传小值。
    """
    global _PINNED
    if num_threads is not None:
        value = str(max(1, int(num_threads)))
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(key, value)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    _PINNED = True
    return {k: os.environ.get(k) for k in
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "OMP_WAIT_POLICY", "KMP_BLOCKTIME", "OMP_DYNAMIC")}


class InferenceTimeout(RuntimeError):
    """工作线程在 ``timeout`` 秒内没有返回结果。"""


INLINE_NAMES = ("wood-infer",)


class _InferenceWorker:
    """单条常驻线程 + FIFO 队列；所有重推理都从这里走。"""

    def __init__(self, name: str = "wood-infer") -> None:
        self._q: queue.Queue = queue.Queue()
        self.name = name
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()
        self.n_ok = 0
        self.n_err = 0
        self.n_timeout = 0
        self.busy_s = 0.0

    # ---- 工作线程内部 ----
    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:                     # 关闭哨兵
                return
            fn, args, kwargs, box, done = item
            t0 = time.perf_counter()
            try:
                box["result"] = fn(*args, **kwargs)
                self.n_ok += 1
            except BaseException as exc:          # noqa: BLE001  原样重放
                box["error"] = exc
                self.n_err += 1
            finally:
                self.busy_s += time.perf_counter() - t0
                done.set()

    # ---- 调用线程侧 ----
    @property
    def thread(self) -> threading.Thread:
        return self._thread

    @property
    def ident(self):
        return self._thread.ident

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def queue_depth(self) -> int:
        return self._q.qsize()

    def run(self, fn, *args, timeout: float | None = None, **kwargs):
        if threading.current_thread() is self._thread:
            # 重入（例如 /review 内部再触发一次编码）：就地执行，绝不排队等自己
            return fn(*args, **kwargs)
        box: dict = {}
        done = threading.Event()
        self._q.put((fn, args, kwargs, box, done))
        if not done.wait(timeout):
            self.n_timeout += 1
            raise InferenceTimeout(
                "推理工作线程 %.1fs 未返回（队列深度 %d）" % (timeout, self._q.qsize()))
        if "error" in box:
            raise box["error"]
        return box["result"]

    def stop(self) -> None:
        self._q.put(None)


_WORKER: _InferenceWorker | None = None
_WORKER_LOCK = threading.Lock()


def worker_thread() -> _InferenceWorker:
    """返回（必要时惰性创建）进程内唯一的工作线程。"""
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None or not _WORKER.alive:
            _WORKER = _InferenceWorker()
        return _WORKER


def submit_inference(fn, *args, timeout: float | None = 300.0, **kwargs):
    """在推理工作线程上执行 ``fn(*args, **kwargs)`` 并返回其结果。"""
    return worker_thread().run(fn, *args, timeout=timeout, **kwargs)


def worker_ident():
    """工作线程的 ``threading.get_ident()``；用于单测断言"始终同一条线程"。"""
    return worker_thread().ident


def active_request_threads() -> int:
    """当前 ``Thread-*``（Werkzeug 每请求线程）的数量——泄漏回归用。"""
    return sum(1 for t in threading.enumerate() if t.name.startswith("Thread-"))


def os_thread_count() -> int | None:
    """本进程**操作系统级**线程数（仅 Windows；其它平台返回 None）。

    为什么必须单独测这个：原始事故是 **8,790 个 OS 线程**，而它们绝大多数是
    OpenMP/libgomp 建的**原生**线程，``threading.active_count()``（只数 Python 线程）
    **根本看不到**。只测 ``active_threads`` 的验收会在故障版本上照样"通过"。
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        TH32CS_SNAPTHREAD = 0x00000004

        class THREADENTRY32(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD),
                        ("cntUsage", wintypes.DWORD),
                        ("th32ThreadID", wintypes.DWORD),
                        ("th32OwnerProcessID", wintypes.DWORD),
                        ("tpBasePri", wintypes.LONG),
                        ("tpDeltaPri", wintypes.LONG),
                        ("dwFlags", wintypes.DWORD)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        k32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(THREADENTRY32)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
        if snap == wintypes.HANDLE(-1).value:
            return None
        try:
            entry = THREADENTRY32()
            entry.dwSize = ctypes.sizeof(THREADENTRY32)
            pid = os.getpid()
            count = 0
            alive = k32.Thread32First(snap, ctypes.byref(entry))
            while alive:
                if entry.th32OwnerProcessID == pid:
                    count += 1
                alive = k32.Thread32Next(snap, ctypes.byref(entry))
            return count
        finally:
            k32.CloseHandle(snap)
    except Exception:                                            # noqa: BLE001
        return None


def process_cpu_seconds() -> float:
    """本进程累计 CPU 时间（用户+系统，含全部线程）。

    与 ``os_threads`` 配对使用：两次采样求差即可算出**空闲时占用几个核**——
    原始事故的特征之一正是"没有流量也在烧 ~15 个核"。
    """
    return round(time.process_time(), 3)

def thread_report() -> dict:
    """线程/队列健康快照，供 /healthz 与验收脚本使用。"""
    w = worker_thread()
    return {
        "active_threads": threading.active_count(),
        "request_threads": active_request_threads(),
        "worker_alive": bool(w.alive),
        "worker_ident": w.ident,
        "worker_queue_depth": w.queue_depth(),
        "worker_ok": w.n_ok,
        "worker_err": w.n_err,
        "worker_timeout": w.n_timeout,
        "worker_busy_s": round(w.busy_s, 3),
        "pinned": _PINNED,
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        # 原始事故的真正指标：OS 线程数（含 OpenMP 原生线程）与累计 CPU。
        # 只数 Python 线程会在故障版本上照样"通过"，见 os_thread_count 的说明。
        "os_threads": os_thread_count(),
        "cpu_seconds": process_cpu_seconds(),
    }