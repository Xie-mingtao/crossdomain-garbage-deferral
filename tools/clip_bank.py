# -*- coding: utf-8 -*-
"""tools.clip_bank - CLIP image-embedding bank (kNN) + fusion eval (D-44).

Why
---
Zero-shot CLIP compares the image against *text descriptions*; on a never-trained
domain it reaches only 0.6458 (household30:test, bias fit off-domain; docs/43 §6).
But the training pool already contains **real photographs**. Turning their frozen
CLIP image vectors into a nearest-neighbour bank lets the system answer
"which labelled photo does this look like", which normally beats pure zero-shot
under domain shift.

What
----
1. Encode the CLIP image vector (L2-normalised) of each row of a split; cache per split.
2. Build a bank (concatenate splits); save npz (emb / label / sample_id / dataset).
3. Evaluate: kNN softmax probability, a per-class additive bias fit on a *validation
   domain only*, and a geometric-mean fusion with the zero-shot channel through the
   SAME `clf4.fuse.fuse_weighted` the service uses. alpha is swept and the whole
   curve is reported, so no single cherry-picked point can be quoted as "the" result.

Honest boundaries
-----------------
- The bank only holds labelled samples. `household30` is **synthetic**; putting it in
  the bank injects synthetic bias, so the default bank is real-photograph datasets only.
- beta / alpha are hyper-parameters: they may only be chosen on a validation domain,
  never on the test domain.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clf4.mapping import CATEGORY_KEYS, CATEGORY_ZH   # noqa: E402
from clf4.fuse import fuse_weighted                                 # noqa: E402
from clf4.clip_bank import knn_probs, ClipBank                      # noqa: E402
from clf4.clip_zoo import ClipZeroShot, ClipError                   # noqa: E402
from tools.eval_clip4 import _fit_bias, _metrics, _rows            # noqa: E402

N_CATEGORIES = len(CATEGORY_KEYS)

DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_BANK_FROM = "garbage12:train,realwaste:train,trashbox:train,trashnet:train"


def _vkey(views) -> str:
    return ",".join(views) if views else "center"


def encode_split(clf, rows, views, cache_dir, tag):
    """Encode one split -> (emb[n,d], zs_logits[n,4], y[n], sid[n], obj[n], cos[n])."""
    vkey = _vkey(views)
    cpath = None
    if cache_dir:
        cpath = Path(cache_dir) / ("emb_%s_%s_%s.npz" % (tag, len(rows), vkey.replace(",", "+")))
        if cpath.is_file():
            with np.load(cpath, allow_pickle=True) as z:
                if str(z["vkey"]) == vkey and z["emb"].shape[0] == len(rows):
                    print("  cache hit %s (n=%d, views=%s)" % (cpath.name, len(rows), vkey))
                    return (z["emb"], z["zs"], z["y"], list(z["sid"]),
                            list(z["obj"]), z["cos"])
    from PIL import Image
    E = np.zeros((len(rows), 512), dtype=np.float32)
    Z = np.zeros((len(rows), N_CATEGORIES), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.int64)
    sid = []
    obj = []
    cos = np.zeros(len(rows), dtype=np.float64)
    t0 = time.perf_counter()
    for i, r in enumerate(rows):
        img = Image.open(r["rel_path"])
        res = clf.predict_views(img, views=views, topk=1)
        E[i] = res["image_emb"]
        Z[i] = np.asarray(res["class_logits"], dtype=np.float64)
        y[i] = int(float(r["category_id"]))
        sid.append(r["sample_id"])
        obj.append(res["obj_best_zh"])
        cos[i] = float(res["obj_cos"] or 0.0)
        if (i + 1) % 500 == 0:
            print("    [%s] %d/%d %.1fs" % (tag, i + 1, len(rows), time.perf_counter() - t0))
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cpath, emb=E, zs=Z, y=y,
                            sid=np.asarray(sid, dtype=object),
                            obj=np.asarray(obj, dtype=object), cos=cos, vkey=vkey)
    return E, Z, y, sid, obj, cos


def _softmax(L):
    z = L - L.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _split_specs(spec: str):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        ds, _, sp = item.partition(":")
        out.append((ds, sp or "train"))
    return out


def _subset(rows, specs):
    want = {"%s:%s" % (d, s) for d, s in specs}
    return [r for r in rows if "%s:%s" % (r["dataset"], r["split"]) in want]


def _variant_of(row):
    """Sub-folder tag inside a dataset (e.g. household30 default vs real_world)."""
    rp = (row.get("rel_path") or "").replace("\\", "/")
    by = rp.lower()
    if "real_world" in by:
        return "real_world"
    if "/default/" in by:
        return "default"
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CLIP image-embedding bank + fusion eval")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--bank-from", default=DEFAULT_BANK_FROM)
    ap.add_argument("--bank-out", default="artifacts/clip/bank_clip_real.npz")
    ap.add_argument("--eval-on", default="household30:test")
    ap.add_argument("--fit-bias-from", default="garbage12:val")
    ap.add_argument("--save-bank", action="store_true")
    ap.add_argument("--bank-in", default="")
    ap.add_argument("--views", default="flip",
                    choices=["center", "flip", "full", "all"])
    ap.add_argument("--weights", default="artifacts/clip/ViT-B-32.pt")
    ap.add_argument("--cache-dir", default="artifacts/clip/cache")
    ap.add_argument("--limit-per-split", type=int, default=0)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--beta", type=float, default=20.0)
    ap.add_argument("--objective", default="macro_f1",
                    choices=["acc", "macro_f1", "balanced"])
    ap.add_argument("--dump", default="")
    ap.add_argument("--alpha", type=float, default=-1.0,
                    help="fixed fusion weight on the kNN branch; <0 keeps the oracle sweep (diagnostic only)")
    ap.add_argument("--dump-preds", default="",
                    help="CSV of per-sample predictions for auditing")
    args = ap.parse_args(argv)

    from clf4.clip_zoo import (VIEW_SET_ALL, VIEW_SET_CENTER, VIEW_SET_FLIP,
                               VIEW_SET_FULL)
    views = {"center": VIEW_SET_CENTER, "flip": VIEW_SET_FLIP,
             "full": VIEW_SET_FULL, "all": VIEW_SET_ALL}[args.views]
    try:
        clf = ClipZeroShot(weights_path=args.weights)
        clf._ensure_loaded()
    except ClipError as exc:
        print("CLIP unavailable: %s" % exc)
        return 3

    all_rows = list(__import__("csv").DictReader(open(args.samples, encoding="utf-8")))

    # ---------------- target + fit domains ----------------
    tspecs = _split_specs(args.eval_on)
    trows = _subset(all_rows, tspecs)
    if not trows:
        print("no target rows for %s" % args.eval_on)
        return 2
    print("== encoding target %s (n=%d, views=%s) ==" % (args.eval_on, len(trows), args.views))
    Et, Zt, yt, _, _, _ = encode_split(clf, trows, views, args.cache_dir,
                                       "tgt_" + args.eval_on.replace(":", "_").replace(",", "+"))
    variants = [_variant_of(r) for r in trows]

    fspecs = _split_specs(args.fit_bias_from) if args.fit_bias_from else []
    Zf = Lk_f = yf = None
    if fspecs:
        frows = _subset(all_rows, fspecs)
        if frows:
            print("== encoding fit domain %s (n=%d) ==" % (args.fit_bias_from, len(frows)))
            Ef, Zf, yf, _, _, _ = encode_split(clf, frows, views, args.cache_dir,
                                               "fit_" + args.fit_bias_from.replace(":", "_").replace(",", "+"))

    # ---------------- bank ----------------
    if args.bank_in:
        _bk = ClipBank.load(args.bank_in)
        B, Blab = _bk.emb, _bk.label
        print("== bank loaded %s: n=%d ==" % (args.bank_in, B.shape[0]))
    else:
        bs = _split_specs(args.bank_from)
        Es, Ls = [], []
        for ds, sp in bs:
            rr = _subset(all_rows, [(ds, sp)])
            if args.limit_per_split and len(rr) > args.limit_per_split:
                rng = np.random.default_rng(0)
                pick = rng.choice(len(rr), size=args.limit_per_split, replace=False)
                rr = [rr[i] for i in sorted(pick.tolist())]
            if not rr:
                print("  (skip) no rows for %s:%s" % (ds, sp))
                continue
            print("== encoding bank %s:%s (n=%d) ==" % (ds, sp, len(rr)))
            E, _, y, _, _, _ = encode_split(clf, rr, views, args.cache_dir,
                                            "bank_%s_%s" % (ds, sp))
            Es.append(E)
            Ls.append(y)
        if not Es:
            print("empty bank")
            return 2
        B = np.concatenate(Es, axis=0)
        Blab = np.concatenate(Ls, axis=0)
        print("== bank built: n=%d dim=%d ==" % (B.shape[0], B.shape[1]))
        if args.save_bank:
            Path(args.bank_out).parent.mkdir(parents=True, exist_ok=True)
            ClipBank(B, Blab).save(args.bank_out)
            print("wrote bank %s" % args.bank_out)

    # ---------------- score ----------------
    Pk = knn_probs(B, Blab, Et, k=args.k, beta=args.beta)
    Lk = np.log(np.maximum(Pk, 1e-12))

    bz = np.zeros(N_CATEGORIES)
    bk = np.zeros(N_CATEGORIES)
    fit_report = None
    if Zf is not None:
        print("== fitting per-class bias on %s (objective=%s) ==" % (args.fit_bias_from, args.objective))
        bz = _fit_bias(Zf, yf, objective=args.objective, verbose=False)
        Pkf = knn_probs(B, Blab, Ef, k=args.k, beta=args.beta)
        Lk_f = np.log(np.maximum(Pkf, 1e-12))
        bk = _fit_bias(Lk_f, yf, objective=args.objective, verbose=False)
        fit_report = {
            "zs_bias": [round(float(v), 4) for v in bz],
            "knn_bias": [round(float(v), 4) for v in bk],
            "fit_n": int(len(yf)),
        }
        print("   zs bias  %s" % np.round(bz, 3).tolist())
        print("   knn bias %s" % np.round(bk, 3).tolist())

    Pz = _softmax(Zt + bz)
    Pk_b = _softmax(Lk + bk)

    res = {"eval_on": args.eval_on, "n": int(len(yt)), "views": list(views),
           "bank_from": args.bank_from, "bank_n": int(B.shape[0]),
           "k": args.k, "beta": args.beta, "objective": args.objective,
           "fit": fit_report,
           "zeroshot": _metrics(yt, Pz.argmax(axis=1)),
           "knn": _metrics(yt, Pk_b.argmax(axis=1)),
           "fusion": {}}
    print("\n--- zeroshot  acc=%.4f macroF1=%.4f" % (res["zeroshot"]["accuracy"], res["zeroshot"]["macro_f1"]))
    print("--- knn+bias  acc=%.4f macroF1=%.4f" % (res["knn"]["accuracy"], res["knn"]["macro_f1"]))

    best = (None, -1.0)
    for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        if a == 0.0:
            Pf = Pz
        elif a == 1.0:
            Pf = Pk_b
        else:
            Pf = fuse_weighted([(Pk_b, a), (Pz, 1.0 - a)])
        m = _metrics(yt, Pf.argmax(axis=1))
        res["fusion"]["alpha=%.1f" % a] = m
        print("    alpha=%.1f  acc=%.4f  macroF1=%.4f" % (a, m["accuracy"], m["macro_f1"]))
        if m["accuracy"] > best[1]:
            best = (a, m["accuracy"])
    Pf_fixed = None
    if args.alpha is not None and args.alpha >= 0.0:
        a = float(args.alpha)
        if a <= 0.0:
            Pf_fixed = Pz
        elif a >= 1.0:
            Pf_fixed = Pk_b
        else:
            Pf_fixed = fuse_weighted([(Pk_b, a), (Pz, 1.0 - a)])
        mf = _metrics(yt, Pf_fixed.argmax(axis=1))
        res["fusion_alpha_fixed"] = {"alpha": a, "metrics": mf}
        print("    [fixed alpha=%.2f] acc=%.4f  macroF1=%.4f  (deployable)"
              % (a, mf["accuracy"], mf["macro_f1"]))

    labelled = sorted(set(v for v in variants if v))
    if labelled:
        res["per_variant"] = {}
        for v in labelled:
            idx = np.array([i for i, x in enumerate(variants) if x == v], dtype=int)
            if len(idx) == 0:
                continue
            blk = {"n": int(len(idx)),
                   "zeroshot": _metrics(yt[idx], Pz[idx].argmax(axis=1)),
                   "knn": _metrics(yt[idx], Pk_b[idx].argmax(axis=1))}
            line = "    variant %-11s n=%5d  zs=%.4f  knn=%.4f" % (
                v, len(idx), blk["zeroshot"]["accuracy"], blk["knn"]["accuracy"])
            if Pf_fixed is not None:
                blk["fusion_alpha_fixed"] = _metrics(yt[idx], Pf_fixed[idx].argmax(axis=1))
                line += "  fused=%.4f" % blk["fusion_alpha_fixed"]["accuracy"]
            res["per_variant"][v] = blk
            print(line)

    res["best_alpha_by_acc_on_this_domain"] = best[0]
    res["_warning"] = ("alpha chosen on the evaluation domain is ORACLE. Pick alpha on a "
                       "validation domain before quoting any number.")
    print("\nNOTE: best alpha above is oracle-selected on the eval domain; do not cite it as system accuracy.")

    if args.dump:
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote %s" % args.dump)
    if args.dump_preds:
        Path(args.dump_preds).parent.mkdir(parents=True, exist_ok=True)
        import csv as _csv
        _Pz = Pz.argmax(axis=1)
        _Pk = Pk_b.argmax(axis=1)
        _src = Pf_fixed if Pf_fixed is not None else Pk_b
        with open(args.dump_preds, "w", encoding="utf-8", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(["file_sha1", "dataset", "variant", "y", "zs_pred", "knn_pred",
                        "fused_pred", "fused_conf"])
            for i, r in enumerate(trows):
                w.writerow([r.get("file_sha1", ""), r.get("dataset", ""), variants[i],
                            int(yt[i]), int(_Pz[i]), int(_Pk[i]), int(_src[i].argmax()),
                            "%.6f" % float(_src[i].max())])
        print("wrote %s" % args.dump_preds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
