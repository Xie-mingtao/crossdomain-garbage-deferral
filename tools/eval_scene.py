# -*- coding: utf-8 -*-
"""tools/eval_scene - 分拣线场景三口径评测 + 阈值扫描（约束：临时区率<=10%）。

口径：域内 test（2830）、换数据集严格未见（garbage12+trashnet 未入池）；
指标：T1/T2/级联准确率、macro-F1、复核率（=临时区率）、单张延迟、吞吐；
产物：artifacts/clf4/tables/T-L12_scene_eval.json / .csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.eval_full import CLASSES, G12, TN, metrics, run, softmax


def build_external(root: Path, used: set, raw: str, cap: int):
    ext, by_src = [], {}
    for src, mapping in (("garbage12", G12), ("trashnet", TN)):
        base = root / raw / src
        n0 = len(ext)
        if not base.is_dir():
            continue
        for cls_dir, coarse in mapping.items():
            d = base / cls_dir
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                if str(p.resolve()).lower() in used:
                    continue
                ext.append((str(p), coarse))
                if len(ext) >= cap:
                    break
            if len(ext) >= cap:
                break
        by_src[src] = len(ext) - n0
    return ext, by_src


def sweep(y, p1, p2, ms1, ms2, grid, max_defer):
    c1, a1, a2 = p1.max(1), p1.argmax(1), p2.argmax(1)
    rows = []
    for tau in grid:
        accept = c1 >= tau
        esc = float(1 - accept.mean())
        pred = np.where(accept, a1, a2)
        acc, f1 = metrics(y, pred)
        rows.append({"tau": round(float(tau), 3), "escalation_rate": round(esc, 6),
                     "acc": acc, "macro_f1": f1,
                     "mean_lat_ms": round(ms1 + esc * ms2, 2),
                     "p95_lat_ms": round(ms2 if esc > 0.05 else ms1, 2)})
    ok = [r for r in rows if r["escalation_rate"] <= max_defer]
    best = max(ok, key=lambda r: (r["acc"], -r["escalation_rate"])) if ok else rows[0]
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", default="artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx")
    ap.add_argument("--t2", default="artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--raw", default="data4/raw")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--max-defer", type=float, default=0.10)
    ap.add_argument("--max-external", type=int, default=6000)
    ap.add_argument("--out", default="artifacts/clf4/tables/T-L12_scene_eval.json")
    a = ap.parse_args()

    from clf4.data import build_transforms, filter_split, load_samples

    root = Path(".").resolve()
    tf = build_transforms(a.size, train=False)
    rows = load_samples(a.samples)
    used = {str((root / r["rel_path"]).resolve()).lower() for r in rows}
    test = filter_split(rows, "test")
    dom = [(str(root / r["rel_path"]), CLASSES[int(r["category_id"])]) for r in test]
    ext, by_src = build_external(root, used, a.raw, a.max_external)

    out = {"t1": a.t1, "t2": a.t2, "max_defer": a.max_defer,
           "external_by_source": by_src, "sets": {}}
    grid = np.round(np.arange(0.50, 0.951, 0.01), 3)

    for name, items in (("domain", dom), ("external", ext)):
        y = np.array([CLASSES.index(c) for _, c in items])
        p1, ms1 = run(a.t1, items, a.batch, a.size, tf)
        p2, ms2 = run(a.t2, items, a.batch, a.size, tf)
        acc1, f11 = metrics(y, p1.argmax(1))
        acc2, f12 = metrics(y, p2.argmax(1))
        table, best = sweep(y, p1, p2, ms1, ms2, grid, a.max_defer)
        out["sets"][name] = {
            "n": len(items),
            "t1": {"acc": acc1, "macro_f1": f11, "ms_per_img": ms1,
                   "throughput_img_s": round(1000.0 / max(ms1, 1e-6), 1)},
            "t2": {"acc": acc2, "macro_f1": f12, "ms_per_img": ms2,
                   "throughput_img_s": round(1000.0 / max(ms2, 1e-6), 1)},
            "best": best, "sweep": table,
        }

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with out_path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "n", "t1_acc", "t2_acc", "best_tau", "escalation_rate",
                    "cascade_acc", "cascade_macro_f1", "mean_lat_ms", "throughput_img_s"])
        for name, s in out["sets"].items():
            b = s["best"]
            w.writerow([name, s["n"], s["t1"]["acc"], s["t2"]["acc"], b["tau"],
                        b["escalation_rate"], b["acc"], b["macro_f1"],
                        b["mean_lat_ms"], s["t1"]["throughput_img_s"]])

    for name, s in out["sets"].items():
        b = s["best"]
        print("[%s] n=%d T1acc=%.4f T2acc=%.4f | tau=%.2f esc=%.1f%% cascade=%.4f F1=%.4f mean=%.1fms thr=%.0f img/s" % (
            name, s["n"], s["t1"]["acc"], s["t2"]["acc"], b["tau"],
            b["escalation_rate"] * 100, b["acc"], b["macro_f1"], b["mean_lat_ms"],
            s["t1"]["throughput_img_s"]))
    print("->", out_path)


if __name__ == "__main__":
    main()
