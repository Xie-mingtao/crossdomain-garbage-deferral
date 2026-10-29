"""tools/eval_tier - 离线模拟三级决策的 T1/T2 级联，扫阈值出 T-L8 曲线。

与 tools/eval_cascade.py（T29 检测引导分类消融）不同，本工具只评估「学生主判 + 教师兜底」。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _run(onnx_path, rows, batch, image_size):
    import onnxruntime as ort
    from PIL import Image

    from clf4.data import build_transforms

    tf = build_transforms(image_size, train=False)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    iname = sess.get_inputs()[0].name
    probs = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        xs = np.stack([np.asarray(tf(Image.open(r["rel_path"]).convert("RGB"))) for r in chunk])
        out = sess.run(names, {iname: xs.astype(np.float32)})
        probs.append(_softmax(out[0]))
    return np.concatenate(probs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T1/T2 三级决策离线模拟")
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--lat1", type=float, default=4.2)
    ap.add_argument("--lat2", type=float, default=16.8)
    ap.add_argument("--out", default="artifacts/clf4/tables")
    args = ap.parse_args(argv)

    from clf4.data import filter_split, load_samples

    rows = filter_split(load_samples(args.samples), args.split)
    if args.limit:
        rows = rows[: args.limit]
    y = np.array([int(r["category_id"]) for r in rows])
    p1 = _run(args.t1, rows, args.batch, args.image_size)
    p2 = _run(args.t2, rows, args.batch, args.image_size)
    c1 = p1.max(axis=1)
    a1 = p1.argmax(axis=1)
    a2 = p2.argmax(axis=1)
    acc1 = float((a1 == y).mean())
    acc2 = float((a2 == y).mean())

    grid = np.round(np.arange(0.30, 1.001, 0.02), 3)
    rows_out = []
    for tau in grid:
        accept = c1 >= tau
        pred = np.where(accept, a1, a2)
        esc = float(1.0 - accept.mean())
        rows_out.append({
            "tau": float(tau),
            "coverage": round(float(accept.mean()), 6),
            "escalation_rate": round(esc, 6),
            "acc": round(float((pred == y).mean()), 6),
            "acc_t1_only": round(acc1, 6),
            "acc_t2_only": round(acc2, 6),
            "mean_lat_ms": round(args.lat1 + esc * args.lat2, 3),
            "p95_lat_ms": round(args.lat2 if esc > 0.05 else args.lat1, 3),
        })
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with (out / "T-L8_cascade.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    payload = {"t1": args.t1, "t2": args.t2, "n": len(rows),
               "acc_t1": round(acc1, 6), "acc_t2": round(acc2, 6),
               "lat1": args.lat1, "lat2": args.lat2, "grid": rows_out}
    (out / "T-L8_cascade.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print("[tier] n=%d  T1 acc=%.4f  T2 acc=%.4f" % (len(rows), acc1, acc2))
    for tau in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        r = next((x for x in rows_out if abs(x["tau"] - tau) < 1e-9), None)
        if r:
            print("  tau=%.2f coverage=%.3f esc=%.3f acc=%.4f mean=%.1fms" % (
                r["tau"], r["coverage"], r["escalation_rate"], r["acc"], r["mean_lat_ms"]))
    best = max(rows_out, key=lambda x: (x["acc"], -x["mean_lat_ms"]))
    print("[tier] best acc=%.4f @ tau=%.2f esc=%.3f mean=%.1fms" % (
        best["acc"], best["tau"], best["escalation_rate"], best["mean_lat_ms"]))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
