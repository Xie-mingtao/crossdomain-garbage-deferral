# -*- coding: utf-8 -*-
"""tools/eval_full - 收尾评测：域内 test + 换数据集的严格未见集，T1/T2/级联三行汇总。

输出 artifacts/clf4/tables/T-L11_full_eval.json 与 .csv，并打印 markdown 表格。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

G12 = {
    "battery": "hazardous", "biological": "kitchen",
    "brown-glass": "recyclable", "green-glass": "recyclable", "white-glass": "recyclable",
    "cardboard": "recyclable", "paper": "recyclable", "metal": "recyclable",
    "plastic": "recyclable", "clothes": "recyclable", "shoes": "recyclable",
    "trash": "residual",
}
TN = {"cardboard": "recyclable", "glass": "recyclable", "metal": "recyclable",
      "paper": "recyclable", "plastic": "recyclable", "trash": "residual"}
CLASSES = ["recyclable", "hazardous", "kitchen", "residual"]


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def metrics(y, pred):
    acc = float((pred == y).mean())
    f1s = []
    for c in range(4):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return round(acc, 6), round(float(np.mean(f1s)), 6)


def run(onnx_path, items, batch, size, tf):
    import onnxruntime as ort
    from PIL import Image

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    iname = sess.get_inputs()[0].name
    probs, in_t = [], 0.0
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        xs = np.stack([np.asarray(tf(Image.open(p).convert("RGB"))) for p, _ in chunk])
        t0 = time.perf_counter()
        z = sess.run(names, {iname: xs.astype(np.float32)})[0]
        in_t += time.perf_counter() - t0
        probs.append(softmax(z))
    return np.concatenate(probs), round(in_t * 1000.0 / max(1, len(items)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t1", default="artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx")
    ap.add_argument("--t2", default="artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--raw", default="data4/raw")
    ap.add_argument("--tau", type=float, default=0.80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--max-external", type=int, default=6000)
    ap.add_argument("--out", default="artifacts/clf4/tables/T-L11_full_eval.json")
    args = ap.parse_args()

    from clf4.data import build_transforms, filter_split, load_samples

    root = Path(".").resolve()
    tf = build_transforms(args.size, train=False)
    rows = load_samples(args.samples)
    used = {str((root / r["rel_path"]).resolve()).lower() for r in rows}

    test = filter_split(rows, "test")
    dom = [(str(root / r["rel_path"]), CLASSES[int(r["category_id"])]) for r in test]

    ext, by_src = [], {}
    for src, mapping in (("garbage12", G12), ("trashnet", TN)):
        base = root / args.raw / src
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
                if len(ext) >= args.max_external:
                    break
            if len(ext) >= args.max_external:
                break
        by_src[src] = len(ext) - n0

    out_rows = []
    for name, items in (("域内 test", dom), ("严格未见（换数据集）", ext)):
        y = np.array([CLASSES.index(c) for _, c in items])
        p1, ms1 = run(args.t1, items, args.batch, args.size, tf)
        p2, ms2 = run(args.t2, items, args.batch, args.size, tf)
        a1 = p1.argmax(1)
        a2 = p2.argmax(1)
        acc1, f11 = metrics(y, a1)
        acc2, f12 = metrics(y, a2)
        c1 = p1.max(1)
        acc_c, f1_c = metrics(y, np.where(c1 >= args.tau, a1, a2))
        esc = float((c1 < args.tau).mean())
        out_rows.append({
            "set": name, "n": len(items),
            "t1_acc": acc1, "t1_macro_f1": f11, "t1_ms": ms1,
            "t2_acc": acc2, "t2_macro_f1": f12, "t2_ms": ms2,
            "cascade_acc": acc_c, "cascade_macro_f1": f1_c,
            "review_rate": round(esc, 6), "tau": args.tau,
        })

    payload = {"rows": out_rows, "external_by_source": by_src,
               "t1": args.t1, "t2": args.t2, "tau": args.tau}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out.with_suffix(".csv")).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    print("| 数据集 | n | T1 acc | T1 F1 | T2 acc | T2 F1 | 级联 acc | 复核率 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print("| %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.1f%% |" % (
            r["set"], r["n"], r["t1_acc"], r["t1_macro_f1"], r["t2_acc"],
            r["t2_macro_f1"], r["cascade_acc"], r["review_rate"] * 100))
    print("external_by_source=", by_src)
    print("->", out)


if __name__ == "__main__":
    main()
