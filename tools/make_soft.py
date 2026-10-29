"""tools/make_soft - 用教师模型为训练池生成软标签（蒸馏用）。

支持两类教师：
1) 4 类单输出 ONNX（例如已部署的 gcnet_eb3v3.onnx）——输出名 logits；
2) 多任务 run 目录（含 best.pt）——取 logits_coarse。

产物：artifacts/clf4/soft/<name>.npz，字段 sample_ids(object)、probs(float16, N x 4)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成教师软标签")
    ap.add_argument("--teacher", required=True, help=".onnx 或 run 目录（含 best.pt）")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--out", default="artifacts/clf4/soft")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--cache-dir", default="data4/cache256")
    ap.add_argument("--limit", type=int, default=0, help="冒烟用：只处理前 N 条")
    args = ap.parse_args(argv)

    from clf4.data import filter_split, load_samples
    from clf4.mt import MTDataset

    rows = filter_split(load_samples(args.samples), "train")
    if args.limit:
        rows = rows[: args.limit]
    cache = Path(args.cache_dir) if args.cache_dir else None
    ds = MTDataset(rows, raw_root=".", image_size=args.image_size, train=False,
                   cache_npy=str(cache / "images.npy") if cache and (cache / "images.npy").is_file() else None,
                   cache_index=str(cache / "index.json") if cache and (cache / "index.json").is_file() else None)
    loader = None
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=False)

    probs_all = []
    tpath = Path(args.teacher)
    if tpath.suffix.lower() == ".onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(tpath), providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        for k, (x, yc, yf, _i) in enumerate(loader):
            logits = sess.run(["logits"], {iname: x.numpy().astype(np.float32)})[0]
            probs_all.append(_softmax(np.asarray(logits, dtype=np.float64)).astype(np.float16))
            if k % 50 == 0:
                print("[soft] batch " + str(k), flush=True)
    else:
        import torch
        from clf4.mt import build_mt_model
        log = json.loads((tpath / "log.json").read_text(encoding="utf-8"))
        name = log["config"]["model"]
        model = build_mt_model(name, pretrained=False)
        model.load_state_dict(torch.load(tpath / "best.pt", map_location="cpu", weights_only=False)["state_dict"])
        model.eval()
        with torch.no_grad():
            for k, (x, yc, yf, _i) in enumerate(loader):
                lc, _lf = model(x)
                probs_all.append(_softmax(lc.float().numpy().astype(np.float64)).astype(np.float16))
                if k % 50 == 0:
                    print("[soft] batch " + str(k), flush=True)

    probs = np.concatenate(probs_all)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = tpath.stem if tpath.is_file() else tpath.name
    dst = out / (tag + ".npz")
    np.savez_compressed(dst, sample_ids=np.array([r["sample_id"] for r in rows], dtype=object), probs=probs)
    print("[soft] done " + str(dst) + " n=" + str(len(probs)))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
