# -*- coding: utf-8 -*-
"""Calibrate the four-class deferral gate (classifier4.tau_conf / tau_entropy).

Why a separate tool
-------------------
``tools/calibrate_serving.py`` tunes the *paper* six-class line
(``deferral.threshold`` / ``deferral.entropy_threshold``).  The four-class
product line abstains through two different keys of its own
(``classifier4.tau_conf`` / ``classifier4.tau_entropy``) and had no calibrator:
the shipped values were copied from an earlier fusion, so the gate fired on
images where two channels already agreed on the right answer (measured:
2 of 3 abstentions on the W1 probe were false abstentions).

Why record-then-sweep is exact
------------------------------
The gate is a pure function of the pair (conf, entropy) returned in
``decision_basis``: ``accepted = conf >= tau_conf and entropy <= tau_entropy``.
So one pass over the split records everything needed and the whole grid is
swept offline - no re-querying the service per candidate threshold.

Usage
-----
    python -m tools.calibrate_gate4 --split household30:val --variant real_world \
        --per-category 30 --target-acc 0.95 \
        --preds artifacts/clf4/tables/T24_gate_preds.csv \
        --out   artifacts/clf4/tables/T24_gate_calibration.json --write-config

Exit codes: 0 ok; 2 transport/shape error; 3 no image passed the filter.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import time

from gbt.taxonomy import COARSE4, COARSE4_CATEGORY_ID

DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
CONFIG = "configs/app.yaml"


def log(msg):
    print(msg, flush=True)


def pick_rows(samples, split_spec, variant, per_category, max_images, seed=0):
    """Same selection rule as tools.probe_classify (keeps probes comparable)."""
    parts = split_spec.split(":")
    want_ds, want_split = parts[0], parts[1]
    rows = []
    with io.open(samples, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("dataset") != want_ds or r.get("split") != want_split:
                continue
            rp = (r.get("rel_path") or "").replace("\\", "/")
            if variant == "real_world" and "real_world" not in rp:
                continue
            if variant == "default" and "/default/" not in rp:
                continue
            if not os.path.isfile(rp):
                continue
            rows.append(r)
    rng = random.Random(seed)
    out = []
    for cat in sorted({int(float(r["category_id"])) for r in rows}):
        pool = [r for r in rows if int(float(r["category_id"])) == cat]
        rng.shuffle(pool)
        out.extend(pool[:per_category])
    if max_images and len(out) > max_images:
        rng.shuffle(out)
        out = out[:max_images]
    return out


def extract(payload):
    """(conf, entropy, probs[4] in COARSE4 order) from a /classify payload."""
    basis = payload.get("decision_basis") or {}
    conf = basis.get("conf")
    ent = basis.get("entropy")
    ev = payload.get("evidence") or {}
    probs = ev.get("fused_probs")
    if probs is None:
        c4 = (payload.get("coarse4") or {}).get("probs") or {}
        probs = [c4.get(k) for k in COARSE4]
    if conf is None or ent is None or probs is None or len(probs) != 4:
        raise ValueError("payload missing decision_basis/fused_probs")
    return float(conf), float(ent), [float(v) for v in probs]


def sweep(recs, grid_conf, grid_ent, target_acc):
    best = None
    grid = []
    for tc in grid_conf:
        for te in grid_ent:
            acc = [r for r in recs if r["conf"] >= tc and r["entropy"] <= te]
            cov = len(acc) / len(recs)
            right = sum(1 for r in acc if r["correct"])
            a_acc = (right / len(acc)) if acc else 0.0
            grid.append({"tau_conf": tc, "tau_entropy": te, "coverage": cov,
                         "accuracy_accepted": a_acc, "n_accepted": len(acc)})
            if a_acc >= target_acc:
                key = (cov, a_acc)
                if best is None or key > (best["coverage"], best["accuracy_accepted"]):
                    best = dict(grid[-1])
    if best is None:                      # nothing reaches the floor: take argmax acc
        best = max(grid, key=lambda g: (g["accuracy_accepted"], g["coverage"]))
        best = dict(best)
        best["note"] = "no grid point reached target_acc; fell back to max accuracy"
    return best, grid


def write_config(path, tau_conf, tau_entropy):
    s = io.open(path, encoding="utf-8").read()
    touched = []
    for key, val in (("tau_conf", tau_conf), ("tau_entropy", tau_entropy)):
        anchor = None
        for line in s.splitlines():
            if line.strip().startswith(key + ":"):
                anchor = line
                break
        if anchor is None:
            raise SystemExit("config anchor not found: " + key)
        # 必须保留原行的**缩进**与尾注释。本函数曾把这两行写成顶格（`tau_conf: 0.3000`），
        # 直接把 `classifier4:` 块拆成两个顶层映射，configs/app.yaml 变成非法 YAML：
        #   ScannerError: mapping values are not allowed here  (line 43, column 20)
        # 服务随即起不来（CONFIG ERROR -> 退出码 4）。单测只断言子串包含，所以没拦住。
        indent = anchor[:len(anchor) - len(anchor.lstrip())]
        comment = anchor.split("#", 1)[1] if "#" in anchor else None
        new = "%s%s: %.4f" % (indent, key, val)
        if comment is not None:
            new += "   #" + comment
        s = s.replace(anchor, new, 1)
        touched.append(new.strip())
    io.open(path, "w", encoding="utf-8", newline="\n").write(s)
    return touched


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate classifier4 deferral gate")
    ap.add_argument("--url", default="http://127.0.0.1:5080")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--split", default="household30:val")
    ap.add_argument("--variant", default="", choices=["", "real_world", "default"])
    ap.add_argument("--per-category", type=int, default=30)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--target-acc", type=float, default=0.95)
    ap.add_argument("--grid-conf", default="0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65")
    ap.add_argument("--grid-ent", default="0.80,0.95,1.05,1.10,1.20,1.35,1.50,1.79")
    ap.add_argument("--preds", default="artifacts/clf4/tables/T24_gate_preds.csv")
    ap.add_argument("--out", default="artifacts/clf4/tables/T24_gate_calibration.json")
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    sys.path.insert(0, ".")
    from tools.probe_classify import post_image

    rows = pick_rows(args.samples, args.split, args.variant,
                     args.per_category, args.max_images)
    if not rows:
        log("[x] no image passed the filter for %s" % args.split)
        return 3
    log("[i] probing %d images from %s (variant=%r)" % (len(rows), args.split,
                                                        args.variant or "-"))
    recs, t0 = [], time.perf_counter()
    for i, r in enumerate(rows, 1):
        truth = int(float(r["category_id"]))
        try:
            payload, secs = post_image(args.url, r["rel_path"], timeout=args.timeout)
            conf, ent, probs = extract(payload)
        except Exception as exc:                                  # noqa: BLE001
            log("[x] %s -> %s" % (r["rel_path"], exc))
            return 2
        pred = int(max(range(4), key=lambda j: probs[j]))
        recs.append({"path": r["rel_path"], "truth": truth, "pred": pred,
                     "correct": bool(pred == truth), "conf": conf,
                     "entropy": ent, "probs": probs, "secs": secs})
        if i % 10 == 0 or i == len(rows):
            log("    %d/%d  %.0fs" % (i, len(rows), time.perf_counter() - t0))

    n = len(recs)
    base_acc = sum(1 for r in recs if r["correct"]) / n
    grid_conf = [float(x) for x in args.grid_conf.split(",")]
    grid_ent = [float(x) for x in args.grid_ent.split(",")]
    best, grid = sweep(recs, grid_conf, grid_ent, args.target_acc)

    os.makedirs(os.path.dirname(args.preds), exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.preds, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "truth", "pred", "correct", "conf", "entropy",
                    "p_recyclable", "p_hazardous", "p_kitchen", "p_residual"])
        for r in recs:
            w.writerow([r["path"], r["truth"], r["pred"], int(r["correct"]),
                        "%.6f" % r["conf"], "%.6f" % r["entropy"]]
                       + ["%.6f" % p for p in r["probs"]])

    report = {
        "split": args.split, "variant": args.variant or None, "n": n,
        "target_acc": args.target_acc,
        "accuracy_all_accepted": base_acc,
        "selected": best,
        "selected_defer_rate": 1.0 - best["coverage"],
        "grid": grid,
        "note": ("gate = accept iff conf >= tau_conf and entropy <= tau_entropy; "
                 "conf/entropy are the fused values reported in decision_basis"),
    }
    io.open(args.out, "w", encoding="utf-8", newline="\n").write(
        json.dumps(report, ensure_ascii=False, indent=1))

    log("")
    log("[i] images            n=%d" % n)
    log("[i] accuracy (all)    %.4f" % base_acc)
    log("[i] selected point    tau_conf=%.4f tau_entropy=%.4f"
        % (best["tau_conf"], best["tau_entropy"]))
    log("[i]   coverage        %.4f  (defer %.4f)" % (best["coverage"],
                                                      1.0 - best["coverage"]))
    log("[i]   acc|accepted    %.4f  (n_accepted=%d)"
        % (best["accuracy_accepted"], best["n_accepted"]))
    log("[ok] %s" % args.preds)
    log("[ok] %s" % args.out)
    if args.write_config:
        for line in write_config(CONFIG, best["tau_conf"], best["tau_entropy"]):
            log("[ok] configs/app.yaml -> %s" % line)
    return 0


if __name__ == "__main__":
    sys.exit(main())