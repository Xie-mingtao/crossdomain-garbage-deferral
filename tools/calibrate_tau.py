"""tools/calibrate_tau - 在 val 划分上正式标定 T1 弃权阈值 tau，并给出级联收益。

目标：在「弃权率 <= max_defer」约束下最大化级联准确率。
产出 artifacts/clf4/tables/T-L9_calibration.json（含网格与推荐点），供 configs/app_lite.yaml 回填。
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


def _probs(onnx_path, rows, batch, image_size, temp=1.0):
    import onnxruntime as ort
    from PIL import Image

    from clf4.data import build_transforms

    tf = build_transforms(image_size, train=False)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    iname = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        xs = np.stack([np.asarray(tf(Image.open(r["rel_path"]).convert("RGB"))) for r in chunk])
        z = sess.run(names, {iname: xs.astype(np.float32)})[0]
        out.append(_softmax(np.asarray(z, dtype=np.float64) / float(temp)))
    return np.concatenate(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="标定 T1 弃权阈值 tau")
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", default="")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-defer", type=float, default=0.10)
    ap.add_argument("--temp", type=float, default=1.0, help="温度标定 T（与线上一致再标定 tau）")
    ap.add_argument("--out", default="artifacts/clf4/tables/T-L9_calibration.json")
    args = ap.parse_args(argv)

    from clf4.data import filter_split, load_samples

    rows = filter_split(load_samples(args.samples), args.split)
    if args.limit:
        rows = rows[: args.limit]
    y = np.array([int(r["category_id"]) for r in rows])
    p1 = _probs(args.t1, rows, args.batch, args.image_size, args.temp)
    c1, a1 = p1.max(axis=1), p1.argmax(axis=1)
    if args.t2:
        p2 = _probs(args.t2, rows, args.batch, args.image_size, args.temp)
        a2 = p2.argmax(axis=1)
    else:
        a2 = a1

    grid = []
    for tau in np.round(np.arange(0.30, 0.991, 0.01), 3):
        accept = c1 >= tau
        pred = np.where(accept, a1, a2)
        grid.append({
            "tau": float(tau),
            "coverage": round(float(accept.mean()), 6),
            "defer_rate": round(float(1 - accept.mean()), 6),
            "acc_t1_only": round(float((a1 == y).mean()), 6),
            "acc_cascade": round(float((pred == y).mean()), 6),
        })
    ok = [g for g in grid if g["defer_rate"] <= args.max_defer]
    # 约束内选准确率最高；并列取弃权率更低者
    best = max(ok, key=lambda g: (g["acc_cascade"], -g["defer_rate"])) if ok else grid[0]
    payload = {
        "t1": args.t1, "t2": args.t2, "split": args.split, "n": len(rows),
        "max_defer": args.max_defer,
        "acc_t1_only": round(float((a1 == y).mean()), 6),
        "recommended": best,
        "grid": grid,
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("[calib] split=%s n=%d  T1 acc=%.4f" % (args.split, len(rows), payload["acc_t1_only"]))
    print("[calib] recommended tau=%.2f defer=%.3f cascade_acc=%.4f" % (
        best["tau"], best["defer_rate"], best["acc_cascade"]))
    for tau in (0.60, 0.65, 0.68, 0.70, 0.75, 0.80):
        g = min(grid, key=lambda x: abs(x["tau"] - tau))
        print("  tau=%.2f defer=%.3f cascade_acc=%.4f" % (g["tau"], g["defer_rate"], g["acc_cascade"]))
    print("[calib] -> " + str(out))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
