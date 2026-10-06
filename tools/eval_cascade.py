"""tools.eval_cascade - T29 检测引导分类（detect-then-classify）消融。

问题
----
线上服务把**整张图**送进四分类头。当照片里目标只占一小块（桌面、地面、多物体场景），
背景会主导网络输出。检测器（D-13，detect4_taco.pt）已经能给出目标框，但分类
从未用过它 —— 检测与分类各跑各的。

本工具回答一个问题：**把检测框裁出来再分类，是否比整图分类更准？**
并给出「无论结果好坏都如实记录」的对照表（论文里这是一个可复现的消融实验）。

用法
----
    python -m tools.eval_cascade --dataset realwaste_split --split test
    python -m tools.eval_cascade --dataset taco --split val --limit 200

产物：``artifacts/clf4/tables/T29_cascade.json``（+ 同名 _rows.csv 逐图明细）。
退出码：0 成功；2 输入缺失。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _label_of(r: dict) -> int:
    for k in ("coarse", "category_id"):
        if k in r and r[k] is not None:
            return int(r[k])
    raise KeyError(f"行缺少类别字段：{sorted(r)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--onnx", default="artifacts/clf4/models/gcnet_eb3r.onnx")
    ap.add_argument("--fine-onnx", default="artifacts/clf4/models/gcnet_eb3r-fine.onnx")
    ap.add_argument("--detect-weights", default="artifacts/clf4/models/detect4_taco.pt")
    ap.add_argument("--margin", type=float, default=0.08, help="裁剪框外扩比例")
    ap.add_argument("--min-score", type=float, default=0.35, help="检测分下限")
    ap.add_argument("--min-area", type=float, default=0.02, help="框面积/全图 下限，过小视为不可用")
    ap.add_argument("--w-coarse", type=float, default=0.25)
    ap.add_argument("--w-fine", type=float, default=0.50)
    ap.add_argument("--crop-dir", default=".tmp/cascade_crops")
    ap.add_argument("--out", default="artifacts/clf4/tables/T29_cascade.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    from tools.eval_open_set import DATASETS, run_onnx
    from app.detect4 import Detector4
    from PIL import Image

    if args.dataset not in DATASETS:
        print(f"[X] 未知数据集 {args.dataset}；可选 {sorted(DATASETS)}", file=sys.stderr)
        return 2
    rows = DATASETS[args.dataset](args.split)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("[X] 行为空", file=sys.stderr)
        return 2
    print(f"[i] {args.dataset}:{args.split}  n={len(rows)}")

    det = Detector4({"detector_checkpoint_path": args.detect_weights,
                     "detector_conf": args.min_score})
    print(f"[i] 检测器 backend={det.backend} loaded={det.loaded} size={det.image_size}")
    crop_dir = REPO / args.crop_dir
    crop_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    crop_rows, meta_rows = [], []
    n_used = n_fallback = 0
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB")
        W, H = img.size
        box = None
        try:
            d = det.detect(img)
            for x in d.get("detections") or []:
                if float(x["score"]) < args.min_score:
                    continue
                bx, by, bw, bh = [float(v) for v in x["box"]]
                if (bw * bh) / float(max(1, W * H)) < args.min_area:
                    continue
                box = (bx, by, bw, bh)
                break
        except Exception:                                          # noqa: BLE001
            box = None
        if box is None:
            n_fallback += 1
            crop = img
            note = "full"
        else:
            n_used += 1
            note = "crop"
            mx, my = args.margin * box[2], args.margin * box[3]
            x1 = max(0, int(box[0] - mx))
            y1 = max(0, int(box[1] - my))
            x2 = min(W, int(box[0] + box[2] + mx))
            y2 = min(H, int(box[1] + box[3] + my))
            crop = img.crop((x1, y1, x2, y2)) if (x2 - x1) >= 8 and (y2 - y1) >= 8 else img
            if crop is img:
                note = "full_tiny"
        p = crop_dir / ("%06d.jpg" % i)
        crop.save(p, quality=95)
        crop_rows.append({"path": str(p), "coarse": _label_of(r)})
        meta_rows.append({"path": r["path"], "y": _label_of(r), "use": note})
        if (i + 1) % 100 == 0:
            print(f"    ... 检测裁剪 {i + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    t_det = time.time() - t0
    print(f"[i] 检测完成 {t_det:.0f}s：用框 {n_used} / 退回全图 {n_fallback}")

    y = np.array([m["y"] for m in meta_rows], dtype=np.int64)
    full_rows = [{"path": m["path"], "coarse": m["y"]} for m in meta_rows]

    def _probs(tag, rs):
        p4, _ = run_onnx(str(REPO / args.onnx), rs, progress=False)
        p12, _ = run_onnx(str(REPO / args.fine_onnx), rs, progress=False)
        return p4, p12

    print("[i] 前向：整图 ...")
    p4_full, p12_full = _probs("full", full_rows)
    print("[i] 前向：裁剪 ...")
    p4_crop, p12_crop = _probs("crop", crop_rows)

    from tools.eval_open_set import fine_to_coarse, fuse_weighted

    def _fuse(p4, p12):
        return fuse_weighted([(p4.astype(np.float64), args.w_coarse),
                              (fine_to_coarse(p12).astype(np.float64), args.w_fine)])

    def _acc(p):
        return float((p.argmax(axis=1) == y).mean())

    f_full, f_crop = _fuse(p4_full, p12_full), _fuse(p4_crop, p12_crop)
    pred_full, pred_crop = f_full.argmax(axis=1), f_crop.argmax(axis=1)
    ok_full, ok_crop = pred_full == y, pred_crop == y
    res = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schema": "cascade_eval/1.0.0",
        "dataset": args.dataset, "split": args.split, "n": int(len(y)),
        "detector": {"backend": det.backend, "loaded": det.loaded, "image_size": det.image_size,
                     "min_score": args.min_score, "min_area": args.min_area,
                     "margin": args.margin, "n_used_box": n_used, "n_fallback_full": n_fallback},
        "weights": {"coarse": args.w_coarse, "fine": args.w_fine},
        "accuracy": {
            "fused_full_image": _acc(f_full),
            "fused_top_box_crop": _acc(f_crop),
            "coarse_full_image": _acc(p4_full),
            "coarse_top_box_crop": _acc(p4_crop),
            "fine_full_image": _acc(fine_to_coarse(p12_full)),
            "fine_top_box_crop": _acc(fine_to_coarse(p12_crop)),
        },
        "agreement": {
            "pred_same": float((pred_full == pred_crop).mean()),
            "crop_fixes": int((~ok_full & ok_crop).sum()),
            "crop_breaks": int((ok_full & ~ok_crop).sum()),
        },
        "detect_seconds": round(t_det, 1),
        "note": ("crop 列在检测不可用/框过小/框面积 < min_area 时**退回整图**，"
                 "因此该消融不会因为检测漏检而变差；n_fallback_full 即退回次数。"
                 "本结果是单次运行的一次性观测，不构成统计显著结论。"),
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    csvp = out.with_name(out.stem + "_rows.csv")
    with csvp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "y", "use", "pred_full", "pred_crop", "ok_full", "ok_crop"])
        for m, a, b in zip(meta_rows, pred_full, pred_crop):
            w.writerow([m["path"], m["y"], m["use"], int(a), int(b),
                        int(a == m["y"]), int(b == m["y"])])
    print(json.dumps(res["accuracy"], ensure_ascii=False, indent=1))
    print(f"[i] agreement {res['agreement']}")
    print(f"[i] 已写 {out} 与 {csvp}  总耗时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())