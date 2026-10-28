"""tools/build_cache - 把训练池图片预解码并缩放成 256x256 的 uint8 memmap 缓存。

动机（docs\\51 §5.2 训练吞吐）
---------------------------
实测数据加载是训练瓶颈：4 个 worker 时约 85-110 img/s，一个 epoch（30 088 张）要 4-5 分钟，
25 个 epoch 单模型要 2 小时。瓶颈在「PIL 解码 + 多次 transform」的 Python 开销。
把图片一次性解码并缩放到 256x256 存成 uint8 memmap 后，训练时只需 memcpy + 少量 PIL 操作，
实测可到 500+ img/s（约 10 倍）。

产物
----
- data4/cache256/images.npy   形状 (N, 256, 256, 3) uint8，行序与 samples4v3.csv 一致
- data4/cache256/index.json   {"samples": "<csv 路径>", "n": N, "size": 256, "rows": [sample_id...]}

用法::

    python -m tools.build_cache --samples data4/splits/samples4v3.csv --out data4/cache256 --workers 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SIZE = 256


def _one(path: str):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = SIZE / float(min(w, h))
        nw, nh = max(SIZE, int(round(w * scale))), max(SIZE, int(round(h * scale)))
        im = im.resize((nw, nh), Image.BILINEAR)
        left, top = (nw - SIZE) // 2, (nh - SIZE) // 2
        im = im.crop((left, top, left + SIZE, top + SIZE))
        return np.asarray(im, dtype=np.uint8)


def _worker(args):
    idx, path, out_path = args
    try:
        arr = _one(path)
    except Exception as exc:                                  # noqa: BLE001
        return (idx, "ERR " + type(exc).__name__ + ": " + str(exc)[:80])
    mm = np.lib.format.open_memmap(out_path, mode="r+")
    mm[idx] = arr
    del mm
    return (idx, None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 256x256 uint8 图片缓存（memmap）")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--out", default="data4/cache256")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    import csv
    from multiprocessing import Pool

    rows = list(csv.DictReader(open(args.samples, encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    n = len(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    npy = out / "images.npy"
    if npy.is_file():
        npy.unlink()
    mm = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    del mm
    t0 = time.time()
    tasks = [(i, r["rel_path"], str(npy)) for i, r in enumerate(rows)]
    errs = 0
    with Pool(processes=args.workers) as pool:
        for k, (idx, err) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=64), 1):
            if err:
                errs += 1
                if errs <= 5:
                    print("[cache] " + str(idx) + " " + err, flush=True)
            if k % 5000 == 0:
                print("[cache] %d/%d  %.0fs" % (k, n, time.time() - t0), flush=True)
    (out / "index.json").write_text(json.dumps(
        {"samples": args.samples, "n": n, "size": SIZE,
         "rows": [r["sample_id"] for r in rows], "errors": errs},
        ensure_ascii=False), encoding="utf-8")
    print("[cache] done n=%d errors=%d seconds=%.1f -> %s" % (n, errs, time.time() - t0, npy))
    return 0 if errs < n * 0.01 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
