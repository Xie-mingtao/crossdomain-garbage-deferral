"""tools/soak_report.py - 从 metrics.csv 生成 72h 长跑统计（RSS + VMS + 线程/句柄）。

为什么同时看 RSS 与 VMS：Windows 在内存压力下会回收工作集，RSS 可能从 360 MB 掉到
100 MB；VMS（提交内存）更能反映进程是否持续增长。泄漏判据以 VMS 斜率为主要依据，
RSS 与线程/句柄作为辅助。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def slope(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="artifacts/soak/soak72_20261214/metrics.csv")
    ap.add_argument("--out", default="artifacts/soak/soak72_20261214/summary_enriched.json")
    args = ap.parse_args(argv)
    path = Path(args.csv); path = path if path.is_absolute() else ROOT / path
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))
            if r.get("alive") == "1"]
    def vals(key):
        return [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    x = vals("elapsed_h")
    rss = vals("rss_mb"); vms = vals("vms_mb")
    thr = [int(v) for v in vals("threads")]; hnd = [int(v) for v in vals("handles")]
    p95 = vals("p95_ms")
    n = min(len(x), len(rss), len(vms), len(thr), len(hnd), len(p95))
    x, rss, vms, thr, hnd, p95 = x[:n], rss[:n], vms[:n], thr[:n], hnd[:n], p95[:n]
    warm = min(1.0, max(x) / 20.0) if x else 0.0
    idx = [i for i, v in enumerate(x) if v >= warm] or list(range(n))
    xs = [x[i] for i in idx]
    def stats(ys):
        yy = [ys[i] for i in idx]
        q = max(1, len(yy) // 4)
        return {"min": min(yy), "max": max(yy),
                "first_quarter_mean": round(statistics.mean(yy[:q]), 2),
                "last_quarter_mean": round(statistics.mean(yy[-q:]), 2),
                "drift": round(statistics.mean(yy[-q:]) - statistics.mean(yy[:q]), 2),
                "per_hour": round(slope(xs, yy), 4) if slope(xs, yy) is not None else None}
    rep = {"csv": str(path), "samples": n, "elapsed_h": round(max(x), 4) if x else 0,
           "requests": int(rows[-1]["requests"]) if rows else 0,
           "errors": int(rows[-1]["errors"]) if rows else 0,
           "restarts": int(rows[-1]["restarts"]) if rows else 0,
           "rss_mb": stats(rss), "vms_mb": stats(vms),
           "threads": {"min": min(thr), "max": max(thr)} if thr else {},
           "handles": {"min": min(hnd), "max": max(hnd)} if hnd else {},
           "p95_ms": {"first_quarter_mean": round(statistics.mean(p95[:max(1, n // 4)]), 2),
                      "last_quarter_mean": round(statistics.mean(p95[-max(1, n // 4):]), 2)}}
    rs, vs = rep["rss_mb"], rep["vms_mb"]
    rep.update({
        "total_hours_planned": rep["elapsed_h"],
        "completed_normally": rep["elapsed_h"] >= 71.9,
        "error_rate_pct": round(100.0 * rep["errors"] / max(1, rep["requests"]), 4),
        "rss_mb_min": rs["min"], "rss_mb_max": rs["max"],
        "rss_mb_drift": rs["drift"], "rss_mb_per_hour": rs["per_hour"],
        "vms_mb_min": vs["min"], "vms_mb_max": vs["max"],
        "vms_mb_drift": vs["drift"], "vms_mb_per_hour": vs["per_hour"],
        "threads_min": rep["threads"].get("min"), "threads_max": rep["threads"].get("max"),
        "handles_min": rep["handles"].get("min"), "handles_max": rep["handles"].get("max"),
        "p95_ms_first_quarter_mean": rep["p95_ms"]["first_quarter_mean"],
        "p95_ms_last_quarter_mean": rep["p95_ms"]["last_quarter_mean"],
    })
    out = Path(args.out); out = out if out.is_absolute() else ROOT / out
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:1600])
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
