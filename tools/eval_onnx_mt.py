"""tools/eval_onnx_mt - 在 v3 test 划分上评测多任务 ONNX（fp32 / int8）的精度。

用法::
    python -m tools.eval_onnx_mt --onnx artifacts/clf4/models/xx.onnx --limit 800
输出：coarse accuracy / macro-F1 / fine accuracy（掩码 -1），并写入 JSON。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="评测多任务 ONNX 精度")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)

    from PIL import Image

    from clf4.data import build_transforms, filter_split, load_samples

    rows = filter_split(load_samples(args.samples), args.split)
    if args.limit:
        rows = rows[: args.limit]
    tf = build_transforms(args.image_size, train=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    in_name = sess.get_inputs()[0].name
    yc = np.array([int(r["category_id"]) for r in rows])
    yf = np.array([int(r["class_id"]) for r in rows])
    pc, pf = [], []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        xs = np.stack([np.asarray(tf(Image.open(r["rel_path"]).convert("RGB"))) for r in chunk])
        outs = sess.run(out_names, {in_name: xs.astype(np.float32)})
        pc.append(np.argmax(outs[0], axis=1))
        pf.append(np.argmax(outs[1], axis=1))
    pc = np.concatenate(pc)
    pf = np.concatenate(pf)
    acc = float((pc == yc).mean())
    f1s = []
    for c in range(4):
        tp = int(((pc == c) & (yc == c)).sum())
        fp = int(((pc == c) & (yc != c)).sum())
        fn = int(((pc != c) & (yc == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    mask = yf >= 0
    acc_fine = float((pf[mask] == yf[mask]).mean()) if mask.any() else None
    rep = {"onnx": args.onnx, "split": args.split, "n": len(rows),
           "acc_coarse": round(acc, 6), "macro_f1_coarse": round(float(np.mean(f1s)), 6),
           "acc_fine": None if acc_fine is None else round(acc_fine, 6),
           "outputs": out_names, "size_mb": round(Path(args.onnx).stat().st_size / 1048576, 3)}
    print("[eval_onnx_mt] " + json.dumps(rep, ensure_ascii=False))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
