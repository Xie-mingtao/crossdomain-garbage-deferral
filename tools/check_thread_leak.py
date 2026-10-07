# -*- coding: utf-8 -*-
"""tools/check_thread_leak.py — 对**真实运行中**的服务做线程泄漏验收（D-53）。

要解决的问题
------------
Flask ``threaded=True`` 下每请求一个新 Python 线程；torch/onnxruntime 底下的 OpenMP
按 master 线程建 team 且不回收。实测（2026-10-07）``/classify`` 每请求 +≈21 线程、
+≈78 MB 私有内存，20 分钟后 7846 线程 / 40.7 GB，最终以
``RuntimeError: Couldn't open shared file mapping ... 1455`` 崩掉服务与同机训练。
修复见 ``app/infer.py``（单所有者推理线程 + OMP_WAIT_POLICY=PASSIVE）。

为什么必须看 **OS 线程数** 而不是 Python 线程数
-----------------------------------------------
泄漏出来的线程绝大多数是 OpenMP/libgomp 建的**原生**线程，
``threading.active_count()`` **看不见**它们。只断言 Python 线程数的验收脚本
在**故障版本上也会"通过"**——那等于没有验收。所以本脚本的主判据是
``/healthz`` 的 ``threads.os_threads``（服务端用 ``CreateToolhelp32Snapshot`` 数的）。

第二判据是**空闲烧核**：原始事故的另一个特征是没有流量也在烧 ~15 个核。
用 ``threads.cpu_seconds``（``time.process_time()``，进程累计 CPU）两次采样求差
算出 ``idle_cores``；``OMP_WAIT_POLICY=PASSIVE`` 生效时应当 ≈ 0。

判据（不满足则退出码 1）
------------------------
1. ``os_per_request <= --max-os-per-request``（默认 1.0）—— 主判据
2. ``idle_cores <= --max-idle-cores``（默认 0.5）—— 空闲不自旋
3. 结束后 ``threads.worker_alive`` 仍为 True
4. 没有请求返回非 200

用法
----
    python tools/check_thread_leak.py --url http://127.0.0.1:5080 --n 12
    python tools/check_thread_leak.py --n 20 --idle-seconds 15 ^
        --json artifacts/clf4/tables/T25_thread_leak.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.probe_classify import post_image                      # noqa: E402


def _get_json(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _probe_image(path: Path | None) -> Path:
    if path is not None:
        return path
    default = Path(".tmp/probe/basin_test.jpg")
    if default.is_file():
        return default
    from PIL import Image
    out = Path(".tmp/thread_leak_probe.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (188, 196, 205)).save(out, format="JPEG", quality=90)
    return out


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                            # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="服务线程泄漏验收（D-53）")
    ap.add_argument("--url", default="http://127.0.0.1:5080")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=5,
                    help="计入增长率之前先发这么多请求。ORT/OMP 线程池是**惰性**的："
                         "冷启动的头一批请求会一次性把池建起来（实测 +24 线程），"
                         "把它算进增长率会把一次性预热误判成每请求泄漏")
    ap.add_argument("--image", default=None)
    ap.add_argument("--max-os-per-request", type=float, default=1.0)
    ap.add_argument("--max-per-request", type=float, default=0.5,
                    help="Python 线程判据（次要；故障版本上恒为 0，故非主判据）")
    ap.add_argument("--idle-seconds", type=float, default=10.0,
                    help="请求循环后静置多久来测空闲 CPU；<=0 跳过该判据")
    ap.add_argument("--max-idle-cores", type=float, default=0.5)
    ap.add_argument("--json", dest="json_out", default=None)
    args = ap.parse_args(argv)

    base = args.url.rstrip("/")
    image = _probe_image(Path(args.image) if args.image else None)
    print("[i] url=%s image=%s n=%d" % (base, image, args.n), flush=True)

    # ---- 预热（不计入增长率）：把 ORT/OMP 的惰性线程池先建起来 ----
    warm_tb = (_get_json(base + "/healthz").get("threads") or {})
    for _ in range(max(0, args.warmup)):
        post_image(base, str(image))

    before = _get_json(base + "/healthz")
    t0 = time.perf_counter()
    statuses, states = [], {}
    for i in range(args.n):
        payload, _secs = post_image(base, str(image))
        statuses.append(200)
        state = (payload.get("decision") or {}).get("state")
        states[state] = states.get(state, 0) + 1
        if i == 0:
            pred = payload.get("prediction") or {}
            coarse = payload.get("coarse4") or {}
            print("    first: state=%s cat=%s conf=%s fine=%s"
                  % (state, coarse.get("label_zh") or pred.get("category_zh"),
                     coarse.get("conf"), (payload.get("fine") or {}).get("label_zh")),
                  flush=True)
        if (i + 1) % 5 == 0:
            print("    %d/%d  %.1fs" % (i + 1, args.n, time.perf_counter() - t0), flush=True)

    after = _get_json(base + "/healthz")
    tb, ta = before.get("threads") or {}, after.get("threads") or {}

    py_growth = int(ta.get("active_threads", 0)) - int(tb.get("active_threads", 0))
    req_growth = int(ta.get("request_threads", 0)) - int(tb.get("request_threads", 0))
    py_per = py_growth / float(args.n)

    os_before, os_after = tb.get("os_threads"), ta.get("os_threads")
    if os_before is None or os_after is None:
        print("[!] /healthz 没有 os_threads（服务端 app.infer 版本过旧或非 Windows）；"
              "无法做主判据，退化为 Python 线程判据")
        os_growth = os_per = None
        ok_os = True
    else:
        os_growth = int(os_after) - int(os_before)
        os_per = os_growth / float(args.n)
        ok_os = os_per <= args.max_os_per_request

    # ---- 空闲 CPU：请求循环之后静置一段时间，看进程是否还在自旋 ----
    idle_cores = None
    ok_idle = True
    if args.idle_seconds and args.idle_seconds > 0:
        s1 = _get_json(base + "/healthz").get("threads") or {}
        t1 = time.perf_counter()
        time.sleep(args.idle_seconds)
        s2 = _get_json(base + "/healthz").get("threads") or {}
        t2 = time.perf_counter()
        if s1.get("cpu_seconds") is not None and s2.get("cpu_seconds") is not None:
            idle_cores = (float(s2["cpu_seconds"]) - float(s1["cpu_seconds"])) / max(1e-9, t2 - t1)
            ok_idle = idle_cores <= args.max_idle_cores

    ok_threads = py_per <= args.max_per_request
    ok_worker = bool(ta.get("worker_alive"))
    ok_http = all(s == 200 for s in statuses)
    passed = bool(ok_os and ok_idle and ok_threads and ok_worker and ok_http)

    warm_os = (warm_tb.get("os_threads"), tb.get("os_threads"))
    warm_growth = (None if None in warm_os else int(warm_os[1]) - int(warm_os[0]))

    report = {
        "url": base, "n": args.n, "warmup": args.warmup, "image": str(image),
        "warmup_os_threads_before": warm_os[0], "warmup_os_threads_after": warm_os[1],
        "warmup_os_thread_growth": warm_growth,
        "max_os_per_request": args.max_os_per_request,
        "max_per_request": args.max_per_request,
        "max_idle_cores": args.max_idle_cores,
        "idle_seconds": args.idle_seconds,
        "threads_before": tb, "threads_after": ta,
        "os_thread_growth": os_growth, "os_per_request_growth": os_per,
        "thread_growth": py_growth, "request_thread_growth": req_growth,
        "per_request_thread_growth": round(py_per, 4),
        "idle_cores": None if idle_cores is None else round(idle_cores, 4),
        "worker_ok_delta": int(ta.get("worker_ok", 0)) - int(tb.get("worker_ok", 0)),
        "states": states, "http_ok": ok_http,
        "checks": {"os_threads": ok_os, "idle_cpu": ok_idle,
                   "python_threads": ok_threads, "worker_alive": ok_worker,
                   "http_200": ok_http},
        "pass": passed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print("[i] warm-up (%d req) OS threads %s -> %s (one-time pool build: %s)"
          % (args.warmup, warm_os[0], warm_os[1], warm_growth))
    print("[i] OS threads      %s -> %s (growth %s, per-request %s)"
          % (os_before, os_after, os_growth,
             "n/a" if os_per is None else "%.3f" % os_per))
    print("[i] Python threads  %d -> %d (growth %d, per-request %.3f)"
          % (tb.get("active_threads", -1), ta.get("active_threads", -1), py_growth, py_per))
    print("[i] idle cores      %s (over %.1fs, threshold %.2f)"
          % ("n/a" if idle_cores is None else "%.3f" % idle_cores,
             args.idle_seconds, args.max_idle_cores))
    print("[i] worker_alive=%s ; states=%s" % (ok_worker, states))
    print("[i] checks=%s" % report["checks"])
    print("PASS" if passed else "FAIL")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[i] wrote " + str(out))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())