# -*- coding: utf-8 -*-
"""tools.new_image_report - per-dataset "new image" accuracy table (D-50).

Why
---
`tools.clip_bank --dump-preds` writes one row per evaluated sample with its
dataset / variant / label / predictions. The overall number hides the fact that
different datasets are very different tasks (studio shots vs in-the-wild phone
photos). This tool turns that dump into the table the thesis and the model card
actually need: accuracy + macro-F1 per dataset and per variant, plus the
"never-trained real photograph" subset that is the honest headline.

Input contract
--------------
CSV produced by `tools.clip_bank --dump-preds`, columns:
    file_sha1, dataset, variant, y, zs_pred, knn_pred, fused_pred, fused_conf

The chosen prediction column is selectable (`--column`), default `fused_pred`.

Output
------
- markdown table on stdout
- optional CSV (`--out`) with columns: scope, dataset, variant, n, acc, macro_f1
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

N_CATEGORIES = 4
CATEGORY_ZH = {0: "可回收物", 1: "有害垃圾", 2: "厨余垃圾", 3: "其他垃圾"}


def _macro_f1(y, pred):
    f1s = []
    for c in range(N_CATEGORIES):
        tp = sum(1 for a, b in zip(y, pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, pred) if a == c and b != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s)


def _block(y, pred):
    n = len(y)
    if n == 0:
        return None
    acc = sum(1 for a, b in zip(y, pred) if a == b) / n
    return {"n": n, "acc": acc, "macro_f1": _macro_f1(y, pred)}


def load(preds, column):
    rows = []
    with open(preds, "r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["dataset"], r.get("variant") or "", int(r["y"]), int(r[column])))
    if not rows:
        raise SystemExit("no rows in %s" % preds)
    return rows


def build(rows):
    per_ds = defaultdict(list)
    per_dsvar = defaultdict(list)
    for ds, var, y, p in rows:
        per_ds[ds].append((y, p))
        per_dsvar[(ds, var)].append((y, p))
    out = []
    for ds in sorted(per_ds):
        y = [a for a, _ in per_ds[ds]]
        p = [b for _, b in per_ds[ds]]
        out.append(("dataset", ds, "", _block(y, p)))
        for var in sorted({v for (d, v) in per_dsvar if d == ds and v}):
            yv = [a for a, _ in per_dsvar[(ds, var)]]
            pv = [b for _, b in per_dsvar[(ds, var)]]
            out.append(("dataset", ds, var, _block(yv, pv)))
    y = [r[2] for r in rows]
    p = [r[3] for r in rows]
    out.append(("overall", "<all>", "", _block(y, p)))
    real = [(a, b) for ds, var, a, b in rows if var == "real_world"]
    if real:
        out.append(("subset", "<all>", "real_world", _block([a for a, _ in real],
                                                            [b for _, b in real])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="per-dataset new-image accuracy table")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--column", default="fused_pred",
                    choices=["zs_pred", "knn_pred", "fused_pred"])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rows = load(a.preds, a.column)
    table = build(rows)
    print("| scope | dataset | variant | n | acc | macro_f1 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for scope, ds, var, b in table:
        print("| %s | %s | %s | %d | %.4f | %.4f |"
              % (scope, ds, var or "-", b["n"], b["acc"], b["macro_f1"]))
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["scope", "dataset", "variant", "n", "acc", "macro_f1"])
            for scope, ds, var, b in table:
                w.writerow([scope, ds, var, b["n"], "%.6f" % b["acc"],
                            "%.6f" % b["macro_f1"]])
        print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
