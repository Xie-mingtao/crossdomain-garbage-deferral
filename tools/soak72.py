"""tools/soak72.py - 72 小时长跑稳定性测试（服务 + 每秒请求 + 每分钟资源采样）。

用途
----
论文第 6.4 节需要「连续运行 72 小时、线程/句柄/内存无泄漏」的实测证据。本工具
启动（或附加到）lite profile 的 Flask 服务，按固定节拍持续请求 /classify，并每
--sample-seconds 采样一次服务进程的 RSS、VMS、线程数、句柄数、CPU 与 IO；每
--maintenance-seconds 访问一次 /review/stats、/classifier_card、/review/temp_zone，
覆盖读接口与 SQLite 读路径。

产物（--out-dir）
----------------
- metrics.csv      每分钟一行：时间、RSS、句柄、线程、请求数、错误数、延迟分位
- summary.json     结束时写：斜率、首末四分位、错误、重启、P95 漂移
- heartbeat.json   每次采样覆盖写，供外部看门狗判断存活
- server.log       被监督服务的 stdout/stderr
- supervisor.log  （由启动器重定向）本进程输出

退出码：0 正常跑满/收到停止文件；3 服务反复启动失败；2 输入非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CSV_HEADER = [
    "ts", "elapsed_h", "pid", "alive", "restarts",
    "rss_mb", "vms_mb", "threads", "handles", "procs", "cpu_pct", "sys_cpu_pct",
    "io_read_mb", "io_write_mb",
    "requests", "errors", "error_rate_pct",
    "p50_ms", "p95_ms", "p99_ms", "last_state", "last_model_source",
    "maint_ok", "maint_detail",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def pct(values, q: float):
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def pick_images(image_dir: Path, n: int = 8):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in exts)
    if not files:
        raise SystemExit(f"no image under {image_dir}")
    step = max(1, len(files) // n)
    return files[::step][:n]


def build_multipart(data: bytes, filename: str):
    boundary = "----soak" + uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return boundary, head + data + tail


def post_image(base: str, data: bytes, filename: str, timeout: float = 30.0) -> dict:
    boundary, body = build_multipart(data, filename)
    req = urllib.request.Request(
        base.rstrip("/") + "/classify", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(base: str, path: str, timeout: float = 15.0):
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Server:
    """启动/看护服务子进程；异常退出时重启并计数。"""

    def __init__(self, python: str, config: str, port: int, log_path: Path):
        self.python = python
        self.config = config
        self.port = int(port)
        self.log_path = log_path
        self.proc = None
        self.restarts = 0
        self._fh = None

    def start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(
            [self.python, "-u", "-m", "app.serve", "--config", self.config,
             "--port", str(self.port)],
            cwd=str(ROOT), stdout=self._fh, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        return self.proc.pid

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait_ready(self, timeout: float = 180.0) -> bool:
        deadline = time.time() + timeout
        url = f"http://127.0.0.1:{self.port}/classifier_card"
        while time.time() < deadline:
            if not self.alive():
                return False
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        return False

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def proc_metrics(pid: int) -> dict:
    """聚合服务进程树的资源（Windows 上 venv 启动器会再拉起真实解释器子进程）。

    只读父进程会得到 4 MB 的假象；因此对父进程及全部后代求和，并记录进程数。
    """
    empty = {"rss_mb": None, "vms_mb": None, "threads": None, "handles": None,
             "procs": None, "cpu_pct": None, "sys_cpu_pct": None,
             "io_read_mb": None, "io_write_mb": None}
    try:
        import psutil
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
        rss = vms = read = write = 0.0
        threads = handles = 0
        cpu = 0.0
        n = 0
        for p in procs:
            try:
                with p.oneshot():
                    mi = p.memory_info()
                    rss += mi.rss
                    vms += mi.vms
                    threads += int(p.num_threads())
                    if hasattr(p, "num_handles"):
                        handles += int(p.num_handles())
                    cpu += p.cpu_percent(interval=None)
                    try:
                        io = p.io_counters()
                        read += io.read_bytes
                        write += io.write_bytes
                    except Exception:  # noqa: BLE001
                        pass
                n += 1
            except Exception:  # noqa: BLE001
                continue
        return {
            "rss_mb": round(rss / 1048576.0, 2),
            "vms_mb": round(vms / 1048576.0, 2),
            "threads": threads,
            "handles": handles,
            "procs": n,
            "cpu_pct": round(cpu, 2),
            "sys_cpu_pct": round(psutil.cpu_percent(interval=None), 2),
            "io_read_mb": round(read / 1048576.0, 2),
            "io_write_mb": round(write / 1048576.0, 2),
        }
    except Exception:  # noqa: BLE001
        return empty


def summarize(rows, total_hours: float) -> dict:
    ok = [r for r in rows if r.get("alive")]
    rss = [float(r["rss_mb"]) for r in ok if r.get("rss_mb") not in (None, "")]
    handles = [int(r["handles"]) for r in ok if r.get("handles") not in (None, "")]
    threads = [int(r["threads"]) for r in ok if r.get("threads") not in (None, "")]
    def slope(xs, ys):
        n = len(xs)
        if n < 2:
            return None
        mx = sum(xs) / n; my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        if den == 0:
            return None
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    # 启动阶段（首个会话、模型装载、JIT）会把 RSS 从 230 MB 抬到 360 MB；
    # 长跑泄漏判据应排除启动段，取「稳定后」的样本做斜率。
    paired = [(float(r["elapsed_h"]), float(r["rss_mb"]))
              for r in ok if r.get("rss_mb") not in (None, "")]
    warm = min(1.0, max(0.0, total_hours) / 20.0)
    stable = [(x, y) for x, y in paired if x >= warm] or paired
    xs = [x for x, _ in stable]
    rss = [y for _, y in stable]
    rss_slope = slope(xs, rss) if xs and rss else None
    q = max(1, len(rss) // 4)
    first = statistics.mean(rss[:q]) if rss else None
    last = statistics.mean(rss[-q:]) if rss else None
    p95 = [float(r["p95_ms"]) for r in ok if r.get("p95_ms") not in (None, "")]
    qq = max(1, len(p95) // 4)
    return {
        "total_hours_planned": total_hours,
        "samples": len(rows),
        "alive_samples": len(ok),
        "requests": int(ok[-1]["requests"]) if ok else 0,
        "errors": int(ok[-1]["errors"]) if ok else 0,
        "restarts": int(ok[-1]["restarts"]) if ok else 0,
        "rss_mb_min": min(rss) if rss else None,
        "rss_mb_max": max(rss) if rss else None,
        "rss_mb_first_quarter_mean": round(first, 2) if first is not None else None,
        "rss_mb_last_quarter_mean": round(last, 2) if last is not None else None,
        "rss_mb_drift": round(last - first, 2) if first is not None and last is not None else None,
        "rss_mb_per_hour": round(rss_slope, 4) if rss_slope is not None else None,
        "threads_min": min(threads) if threads else None,
        "threads_max": max(threads) if threads else None,
        "handles_min": min(handles) if handles else None,
        "handles_max": max(handles) if handles else None,
        "p95_ms_first_quarter_mean": round(statistics.mean(p95[:qq]), 2) if p95 else None,
        "p95_ms_last_quarter_mean": round(statistics.mean(p95[-qq:]), 2) if p95 else None,
        "completed_at": now_iso(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="72h soak test for the lite classifier service")
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--interval", type=float, default=1.0, help="两次 classify 的间隔秒")
    ap.add_argument("--sample-seconds", type=float, default=60.0)
    ap.add_argument("--maintenance-seconds", type=float, default=300.0)
    ap.add_argument("--port", type=int, default=5192)
    ap.add_argument("--config", default="configs/app_lite.yaml")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--out-dir", default="artifacts/soak/run")
    ap.add_argument("--images-dir", default="artifacts/review/images")
    ap.add_argument("--no-server", action="store_true", help="附加到已运行服务（--base-url）")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--request-timeout", type=float, default=30.0)
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stop_file = Path(args.stop_file) if args.stop_file else out / "STOP"
    images = pick_images(Path(args.images_dir), 8)
    blobs = [(p.name, p.read_bytes()) for p in images]

    server = None
    base = args.base_url.rstrip("/")
    if not args.no_server:
        server = Server(args.python, args.config, args.port, out / "server.log")
        for attempt in range(3):
            if attempt:
                server.restarts += 1
            server.start()
            if server.wait_ready(180):
                break
            server.stop()
            if attempt == 2:
                print("[soak] server failed to become ready", flush=True)
                return 3
        base = f"http://127.0.0.1:{args.port}"
    if not base:
        print("[soak] --base-url required with --no-server", flush=True)
        return 2

    metrics_path = out / "metrics.csv"
    new = not metrics_path.exists() or metrics_path.stat().st_size == 0
    fh = open(metrics_path, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
    if new:
        writer.writeheader()
        fh.flush()

    start = time.time()
    plan_s = args.hours * 3600.0
    next_sample = start
    next_maint = start
    lat = deque(maxlen=900)
    errors = 0
    requests_n = 0
    consecutive_errors = 0
    last_state = ""
    last_source = ""
    maint_ok = 1
    maint_detail = ""

    print(f"[soak] base={base} hours={args.hours} images={len(blobs)} out={out}", flush=True)
    try:
        while True:
            now = time.time()
            elapsed = now - start
            if elapsed >= plan_s or stop_file.exists():
                break
            if server is not None and (not server.alive() or consecutive_errors >= 20):
                server.restarts += 1
                print(f"[soak] server unhealthy at {elapsed/3600:.2f}h "
                      f"(alive={server.alive()}, consecutive_errors={consecutive_errors}), "
                      f"restart #{server.restarts}", flush=True)
                server.stop()
                server.start()
                if not server.wait_ready(180):
                    print("[soak] restart failed", flush=True)
                    return 3
                consecutive_errors = 0

            name, blob = blobs[requests_n % len(blobs)]
            t0 = time.perf_counter()
            try:
                body = post_image(base, blob, name, timeout=args.request_timeout)
                ms = (time.perf_counter() - t0) * 1000.0
                lat.append(ms)
                last_state = ((body.get("decision") or {}).get("state") or "")
                last_source = body.get("model_source") or ""
                requests_n += 1
                consecutive_errors = 0
            except Exception as exc:  # noqa: BLE001
                errors += 1
                consecutive_errors += 1
                if consecutive_errors in (1, 10, 100):
                    print(f"[soak] request error x{consecutive_errors}: {type(exc).__name__}: {exc}", flush=True)

            now = time.time()
            if now >= next_sample:
                pm = proc_metrics(server.proc.pid if server is not None else -1)
                alive = 1
                if server is not None and not server.alive():
                    alive = 0
                if now >= next_maint:
                    try:
                        s = get_json(base, "/review/stats")
                        card = get_json(base, "/classifier_card")
                        tz = get_json(base, "/review/temp_zone")
                        maint_ok = 1
                        maint_detail = "decisions=%s size=%s temp=%s" % (
                            (s.get("totals") or {}).get("decisions"),
                            (card.get("performance") or {}).get("model_size_mb"),
                            tz.get("total"))
                    except Exception as exc:  # noqa: BLE001
                        maint_ok = 0
                        maint_detail = f"{type(exc).__name__}: {exc}"
                    next_maint = now + args.maintenance_seconds
                row = {
                    "ts": now_iso(),
                    "elapsed_h": round(elapsed / 3600.0, 4),
                    "pid": server.proc.pid if server is not None else -1,
                    "alive": alive,
                    "restarts": server.restarts if server is not None else 0,
                    "requests": requests_n,
                    "errors": errors,
                    "error_rate_pct": round(100.0 * errors / max(1, requests_n), 4),
                    "p50_ms": round(pct(lat, 0.50), 3) if lat else None,
                    "p95_ms": round(pct(lat, 0.95), 3) if lat else None,
                    "p99_ms": round(pct(lat, 0.99), 3) if lat else None,
                    "last_state": last_state,
                    "last_model_source": last_source,
                    "maint_ok": maint_ok,
                    "maint_detail": maint_detail,
                }
                row.update(pm)
                writer.writerow(row)
                fh.flush()
                (out / "heartbeat.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
                print("[soak] " + json.dumps({"h": row["elapsed_h"], "rss": row["rss_mb"],
                      "handles": row["handles"], "threads": row["threads"],
                      "req": requests_n, "err": errors, "p95": row["p95_ms"]},
                      ensure_ascii=False), flush=True)
                next_sample = now + args.sample_seconds

            sleep_for = min(next_sample, start + plan_s) - time.time()
            if sleep_for > 0:
                time.sleep(min(args.interval, sleep_for))
    finally:
        fh.close()
        if server is not None:
            server.stop()

    rows = list(csv.DictReader(open(metrics_path, encoding="utf-8")))
    summary = summarize(rows, args.hours)
    summary["error_rate_pct"] = round(100.0 * summary["errors"] / max(1, summary["requests"]), 4)
    summary["completed_normally"] = (time.time() - start) >= plan_s * 0.999
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print("[soak] done: " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
