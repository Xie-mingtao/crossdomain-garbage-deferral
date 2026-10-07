# -*- coding: utf-8 -*-
"""tools.clip_knn_sweep - select CLIP-kNN hyper-parameters on a VALIDATION domain.

Why
---
`tools.clip_bank` sweeps the fusion weight alpha on the *evaluation* domain and
labels the result oracle. That is fine for a diagnostic table, but the deployed
`clip_knn_k` / `clip_knn_beta` / fusion weight must be chosen on data that is
never reported. docs/44 sec 3 and docs/07 both require this, and D-48 showed how
easy it is to quote a number that silently came from the test domain.

What
----
1. Load (or build) the CLIP image-embedding bank - same code path as clip_bank.
2. Encode the fit domain (bias), the SELECTION domain, and the REPORT domains,
   reusing clip_bank's on-disk feature cache (no repeat CLIP forwards).
3. Fit per-class bias on the fit domain only.
4. Sweep (k, beta) and the fusion weight alpha; rank candidates on the SELECTION
   domain by macro-F1; write the winner and its report-domain numbers.

Honest boundary
---------------
The winner is chosen on `--select-on`. `--report-on` numbers are output only -
they must not feed back into the choice. If you point both flags at the same
domain, the number becomes oracle and this tool warns loudly.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clf4.mapping import CATEGORY_KEYS                       # noqa: E402
from clf4.clip_bank import ClipBank, knn_probs               # noqa: E402
from clf4.clip_zoo import ClipZeroShot, ClipError, VIEW_SET_CENTER, VIEW_SET_FLIP, VIEW_SET_FULL, VIEW_SET_ALL  # noqa: E402
from clf4.fuse import fuse_weighted                          # noqa: E402
from tools.clip_bank import _softmax, _split_specs, _subset, encode_split  # noqa: E402
from tools.eval_clip4 import _fit_bias, _metrics             # noqa: E402

N = len(CATEGORY_KEYS)

VIEWS = {"center": VIEW_SET_CENTER, "flip": VIEW_SET_FLIP,
         "full": VIEW_SET_FULL, "all": VIEW_SET_ALL}

DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_CACHE = "artifacts/clip/cache"


def _tag(spec):
    return spec.replace(":", "_").replace(",", "+")


def _encode(clf, all_rows, spec, views, cache_dir, prefix):
    rows = _subset(all_rows, _split_specs(spec))
    if not rows:
        raise SystemExit("no rows for %s" % spec)
    E, Z, y, sid, obj, cos = encode_split(clf, rows, views, cache_dir,
                                          prefix + _tag(spec))
    return {"E": E, "Z": Z, "y": y, "n": len(y)}


def _load_bank(args, clf, all_rows, views):
    if args.bank_in:
        bk = ClipBank.load(args.bank_in)
        return bk.emb, bk.label
    Es, Ls = [], []
    for ds, sp in _split_specs(args.bank_from):
        rr = _subset(all_rows, [(ds, sp)])
        if not rr:
            continue
        E, _, y, _, _, _ = encode_split(clf, rr, views, args.cache_dir,
                                        "bank_%s_%s" % (ds, sp))
        Es.append(E)
        Ls.append(y)
    if not Es:
        raise SystemExit("empty bank")
    return np.concatenate(Es, 0), np.concatenate(Ls, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="select CLIP-kNN k/beta/alpha on validation data")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--bank-in", default="")
    ap.add_argument("--bank-from", default="garbage12:train,realwaste:train,trashbox:train,trashnet:train")
    ap.add_argument("--views", default="flip", choices=sorted(VIEWS))
    ap.add_argument("--weights", default="artifacts/clip/ViT-B-32.pt")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--fit-from", default="garbage12:val")
    ap.add_argument("--select-on", default="household30:val")
    ap.add_argument("--report-on", default="household30:test")
    ap.add_argument("--ks", default="5,10,20,40,80")
    ap.add_argument("--betas", default="5,10,20,40")
    ap.add_argument("--alphas", default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--objective", default="macro_f1", choices=["acc", "macro_f1"])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    views = VIEWS[a.views]
    try:
        clf = ClipZeroShot(weights_path=a.weights)
        clf._ensure_loaded()
    except ClipError as exc:
        print("CLIP unavailable: %s" % exc)
        return 3

    all_rows = list(csv.DictReader(open(a.samples, encoding="utf-8")))
    B, Blab = _load_bank(a, clf, all_rows, views)
    print("bank n=%d dim=%d" % (B.shape[0], B.shape[1]))

    fit = _encode(clf, all_rows, a.fit_from, views, a.cache_dir, "fit_")
    sel = _encode(clf, all_rows, a.select_on, views, a.cache_dir, "tgt_")
    rep = {}
    for spec in [s.strip() for s in a.report_on.split(",") if s.strip()]:
        rep[spec] = _encode(clf, all_rows, spec, views, a.cache_dir, "tgt_")
    print("fit=%d select=%d report=%s" % (fit["n"], sel["n"],
                                          {k: v["n"] for k, v in rep.items()}))

    # bias is fitted on the fit domain only
    bz = _fit_bias(fit["Z"], fit["y"], objective=a.objective, verbose=False)
    Lk_fit = np.log(np.maximum(knn_probs(B, Blab, fit["E"], k=20, beta=20.0), 1e-12))
    bk = _fit_bias(Lk_fit, fit["y"], objective=a.objective, verbose=False)
    print("zs bias  %s" % np.round(bz, 3).tolist())
    print("knn bias %s" % np.round(bk, 3).tolist())

    Pz_sel = _softmax(sel["Z"] + bz)
    Pz_rep = {k: _softmax(v["Z"] + bz) for k, v in rep.items()}

    rows = []
    for k in [int(x) for x in a.ks.split(",")]:
        for beta in [float(x) for x in a.betas.split(",")]:
            Pk_sel = _softmax(np.log(np.maximum(knn_probs(B, Blab, sel["E"], k=k, beta=beta), 1e-12)) + bk)
            for al in [float(x) for x in a.alphas.split(",")]:
                if al <= 0.0:
                    P_sel = Pz_sel
                elif al >= 1.0:
                    P_sel = Pk_sel
                else:
                    P_sel = fuse_weighted([(Pk_sel, al), (Pz_sel, 1.0 - al)])
                m = _metrics(sel["y"], P_sel.argmax(1))
                rows.append({"k": k, "beta": beta, "alpha": al,
                             "sel_acc": m["accuracy"], "sel_macro_f1": m["macro_f1"]})
    key = "sel_macro_f1" if a.objective == "macro_f1" else "sel_acc"
    rows.sort(key=lambda r: (-r[key], r["k"], r["beta"]))
    print("\n=== selection domain %s (ranked by %s) ===" % (a.select_on, key))
    print("| k | beta | alpha | sel_acc | sel_macro_f1 |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows[:12]:
        print("| %d | %.1f | %.2f | %.4f | %.4f |" % (r["k"], r["beta"], r["alpha"],
                                                       r["sel_acc"], r["sel_macro_f1"]))
    best = rows[0]
    print("\nWINNER k=%d beta=%.1f alpha=%.2f (chosen on %s)" % (best["k"], best["beta"],
                                                                best["alpha"], a.select_on))

    report = {}
    print("\n=== report domains (hyper-parameters frozen from the selection domain) ===")
    print("| domain | n | zeroshot acc | knn acc | fused acc | fused macro_f1 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for spec, d in rep.items():
        Pk = _softmax(np.log(np.maximum(knn_probs(B, Blab, d["E"], k=best["k"],
                                                  beta=best["beta"]), 1e-12)) + bk)
        Pz = Pz_rep[spec]
        al = best["alpha"]
        P = Pz if al <= 0 else (Pk if al >= 1 else fuse_weighted([(Pk, al), (Pz, 1 - al)]))
        mz = _metrics(d["y"], Pz.argmax(1))
        mk = _metrics(d["y"], Pk.argmax(1))
        mf = _metrics(d["y"], P.argmax(1))
        report[spec] = {"n": d["n"], "zeroshot": mz, "knn": mk, "fused": mf}
        print("| %s | %d | %.4f | %.4f | %.4f | %.4f |" % (spec, d["n"], mz["accuracy"],
                                                            mk["accuracy"], mf["accuracy"],
                                                            mf["macro_f1"]))
    if a.select_on in rep:
        print("\nWARNING: --select-on is also a report domain -> those numbers are ORACLE.")

    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"views": a.views, "bank_n": int(B.shape[0]),
                                 "fit_from": a.fit_from, "select_on": a.select_on,
                                 "zs_bias": [float(v) for v in bz],
                                 "knn_bias": [float(v) for v in bk],
                                 "winner": best, "ranked": rows[:24],
                                 "report": report}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
