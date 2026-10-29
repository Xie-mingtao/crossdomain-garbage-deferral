"""tools/selection_run - 轻量化选型实验驱动：导出 -> INT8 量化 -> CPU 基准 -> T-L1 汇总。"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable
ROOT = Path(r"D:\wood")
TABLES = ROOT / "artifacts" / "clf4" / "tables"
MODELS = ROOT / "artifacts" / "clf4" / "models"

RUNS = [
    ("efficientnet_b0-s1-mt", "efficientnet_b0"),
    ("mobilenet_v3_large-s1-mt", "mobilenet_v3_large"),
    ("efficientnet_b0-s0-mt", "efficientnet_b0"),
    ("mobilenet_v3_large-s0-mt", "mobilenet_v3_large"),
]


def run(cmd):
    print("[cmd] " + " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        print("[fail] rc=" + str(p.returncode) + "\n" + (p.stdout or "")[-800:] + (p.stderr or "")[-800:])
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    # 1) bench 图片清单（test 划分前 300 张绝对路径）
    from clf4.data import filter_split, load_samples

    rows = filter_split(load_samples(str(ROOT / "data4/splits/samples4v3.csv")), "test")
    img_list = TABLES / "T-L3_bench_images.txt"
    img_list.write_text("\n".join(str(ROOT / r["rel_path"]) for r in rows[:300]), encoding="utf-8")

    results = []
    for run_id, model in RUNS:
        w = ROOT / "artifacts/clf4/runs" / run_id / "best.pt"
        if not w.is_file():
            print("[skip] " + run_id)
            continue
        fp32 = MODELS / (run_id + ".onnx")
        int8 = MODELS / (run_id + "-int8.onnx")
        rc, _ = run([PY, "-m", "tools.export_mt", "--model", model, "--weights", str(w), "--out", str(fp32)])
        if rc != 0 or not fp32.is_file():
            continue
        rc, _ = run([PY, "tools/quantize_onnx.py", "--input", str(fp32), "--out", str(int8),
                     "--mode", "dynamic", "--report", str(TABLES / (run_id + "_quant.json"))])
        if rc != 0:
            int8 = None
        entry = {"run_id": run_id, "model": model, "fp32_mb": round(fp32.stat().st_size / 1048576, 3)}
        for tag, path in (("fp32", fp32), ("int8", int8)):
            if path is None or not Path(path).is_file():
                continue
            rep = TABLES / (run_id + "_bench_" + tag + ".json")
            csvp = TABLES / "T-L3_latency.csv"
            run([PY, "tools/bench_light.py", "--onnx", str(path), "--list", str(img_list),
                 "--n", "200", "--threads", "4", "--report", str(rep), "--csv", str(csvp)])
            if rep.is_file():
                j = json.loads(rep.read_text(encoding="utf-8"))
                for k in ("size_mb", "params", "p50_ms", "p95_ms", "mean_ms", "qps", "cold_start_ms", "peak_rss_mb"):
                    if k in j:
                        entry[tag + "_" + k] = j[k]
        results.append(entry)
        print("[done] " + json.dumps(entry, ensure_ascii=False), flush=True)

    if results:
        keys = sorted({k for r in results for k in r})
        out = TABLES / "T-L1_selection.csv"
        with out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow(r)
        print("[T-L1] " + str(out) + " rows=" + str(len(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
