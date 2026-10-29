"""tools/selection_table - 汇总 T-L1 选型表（fp32 / fp16 / int8 三种精度）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(r"D:\wood")
T = ROOT / "artifacts" / "clf4" / "tables"

ROWS = [
    # (label, model, precision, bench_json, eval_json, quant_json)
    ("EB0-s1", "efficientnet_b0", "fp32", "efficientnet_b0-s1-mt_bench_fp32.json", "T-L2_eb0_fp32.json", None),
    ("EB0-s1", "efficientnet_b0", "fp16", "eb0_s1_fp16_bench.json", "T-L2_eb0_fp16.json", "eb0_s1_fp16_quant.json"),
    ("EB0-s1", "efficientnet_b0", "int8-dynamic", "efficientnet_b0-s1-mt_bench_int8.json", "T-L2_eb0_dynamic.json", "efficientnet_b0-s1-mt_quant.json"),
    ("EB0-s1", "efficientnet_b0", "int8-static", "eb0_s1_static_bench.json", "T-L2_eb0_static.json", "eb0_s1_static_quant.json"),
    ("MBv3-s1", "mobilenet_v3_large", "fp32", "mobilenet_v3_large-s1-mt_bench_fp32.json", None, None),
    ("MBv3-s1", "mobilenet_v3_large", "fp16", "mbv3_s1_fp16_bench.json", "T-L2_mbv3_fp16.json", "mbv3_s1_fp16_quant.json"),
    ("MBv3-s1", "mobilenet_v3_large", "int8-dynamic", "mobilenet_v3_large-s1-mt_bench_int8.json", None, "mobilenet_v3_large-s1-mt_quant.json"),
]


def load(path):
    p = T / path
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                          # noqa: BLE001
        return None


def main() -> int:
    out_rows = []
    for label, model, prec, bench, evalj, quantj in ROWS:
        b = (load(bench) if bench else None) or {}
        e = (load(evalj) if evalj else None) or {}
        q = (load(quantj) if quantj else None) or {}
        lat = b.get("latency_ms") or {}
        out_rows.append({
            "model": label,
            "arch": model,
            "precision": prec,
            "size_mb": b.get("size_mb") or q.get("size_mb_out"),
            "p50_ms": lat.get("p50"),
            "p95_ms": lat.get("p95"),
            "qps": b.get("throughput_qps"),
            "acc_coarse_800": e.get("acc_coarse"),
            "macro_f1_800": e.get("macro_f1_coarse"),
            "acc_fine_800": e.get("acc_fine"),
            "quant_delta_max": q.get("delta_max"),
            "cold_start_ms": b.get("cold_start_ms"),
            "rss_mb": b.get("peak_rss_mb"),
        })
    dst = T / "T-L1_selection.csv"
    cols = list(out_rows[0].keys())
    with dst.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    print("[T-L1] " + str(dst))
    for r in out_rows:
        print("  %-8s %-12s size=%-7s p50=%-7s p95=%-7s acc=%-8s fine=%s" % (
            r["model"], r["precision"], r["size_mb"], r["p50_ms"], r["p95_ms"],
            r["acc_coarse_800"], r["acc_fine_800"]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
