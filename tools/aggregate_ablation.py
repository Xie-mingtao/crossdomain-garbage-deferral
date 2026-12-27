"""tools/aggregate_ablation.py - 汇总单任务 vs 多任务消融，生成论文用 JSON。

做三件事：
1. 读取 2 seeds × {stcoarse, stfine} 的 log.json 与既有 MT s0/s1 log.json；
2. 导出单任务 best.pt 为 ONNX 并转 FP16，用同一图片清单、同一线程数做延迟基准；
3. 产出 artifacts/thesis/ablation_summary.json（论文 5.4 节直接读取）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/clf4/runs"
MODELS = ROOT / "artifacts/clf4/models"
BENCH = ROOT / "artifacts/clf4/tables"
OUT = ROOT / "artifacts/thesis/ablation_summary.json"
IMAGE_LIST = ROOT / "artifacts/clf4/tables/T-L3_bench_images.txt"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def run(cmd):
    print("[cmd]", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=str(ROOT), check=True)


def export_one(run_id, n_classes):
    src = RUNS / run_id / "best.pt"
    fp32 = MODELS / f"{run_id}.onnx"
    fp16 = MODELS / f"{run_id}-fp16.onnx"
    if not fp32.is_file():
        cmd = [sys.executable, "-m", "clf4.export_onnx", "--model", "mobilenet_v3_large",
               "--weights", src, "--n-classes", n_classes, "--out", fp32]
        if int(n_classes) == 12:
            cmd += ["--tol", "5e-4"]
        run(cmd)
    if not fp16.is_file():
        run([sys.executable, "-m", "tools.quantize_onnx", "--input", fp32,
             "--mode", "fp16", "--out", fp16])
    return fp16


def bench_one(fp16, tag):
    report = BENCH / f"T-L5_{tag}_bench.json"
    if not report.is_file():
        run([sys.executable, "-m", "tools.bench_light", "--onnx", fp16,
             "--list", IMAGE_LIST, "--n", "200", "--threads", "4", "--warmup", "20",
             "--report", report])
    return load(report)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    st = {"coarse": [], "fine": []}
    for seed in seeds:
        for task in ("coarse", "fine"):
            p = RUNS / f"mobilenet_v3_large-s{seed}-st{task}" / "log.json"
            if not p.is_file():
                print("[skip] missing", p)
                continue
            d = load(p)
            st[task].append({"seed": seed, "acc": d["test"]["acc"], "f1": d["test"]["macro_f1"],
                             "params": d.get("n_params"), "seconds": d.get("seconds"),
                             "run_id": d["run_id"]})
    mt = []
    for seed in seeds:
        p = RUNS / f"mobilenet_v3_large-s{seed}-mt" / "log.json"
        if not p.is_file():
            continue
        d = load(p)
        mt.append({"seed": seed, "acc": d["test"]["acc_coarse"], "fine": d["test"]["acc_fine"],
                   "params": d.get("n_params"), "run_id": d["run_id"]})

    def mean(rows, key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 6) if vals else None

    lat = {}
    sizes = {}
    if not args.skip_bench and st["coarse"] and st["fine"]:
        sc = bench_one(export_one(st["coarse"][0]["run_id"], 4), "stcoarse")
        sf = bench_one(export_one(st["fine"][0]["run_id"], 12), "stfine")
        mt_onnx = MODELS / "mobilenet_v3_large-s0-mt-fp16.onnx"
        mtb = bench_one(mt_onnx, "mt") if mt_onnx.is_file() else None
        lat = {"st_p50": sc["latency_ms"]["p50"], "st_p95": sc["latency_ms"]["p95"],
               "mt_p50": mtb["latency_ms"]["p50"] if mtb else None,
               "mt_p95": mtb["latency_ms"]["p95"] if mtb else None}
        sizes = {"single": round(sc["size_mb"], 3), "fine": round(sf["size_mb"], 3),
                 "two": round(sc["size_mb"] + sf["size_mb"], 3),
                 "mt": round(mtb["size_mb"], 3) if mtb else None}

    summary = {
        "n_seeds": len(seeds),
        "st_coarse": {"acc_mean": mean(st["coarse"], "acc"), "f1_mean": mean(st["coarse"], "f1"),
                      "params": st["coarse"][0]["params"] if st["coarse"] else None,
                      "size_mb": sizes.get("single"), "per_seed": st["coarse"]},
        "st_fine": {"acc_mean": mean(st["fine"], "acc"), "f1_mean": mean(st["fine"], "f1"),
                    "params": st["fine"][0]["params"] if st["fine"] else None,
                    "size_mb": sizes.get("fine"), "per_seed": st["fine"]},
        "mt": {"acc_mean": mean(mt, "acc"), "fine_mean": mean(mt, "fine"),
               "params": mt[0]["params"] if mt else None, "per_seed": mt},
        "latency_ms": lat,
        "size_mb": {"single": sizes.get("single"), "two": sizes.get("two"), "mt": sizes.get("mt")},
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
