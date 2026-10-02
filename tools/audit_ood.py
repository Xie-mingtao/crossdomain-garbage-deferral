"""独立复算 OOD 指标（AUROC / FPR@95TPR），对账 metrics.json。用完可留作复核工具。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from analysis.lib.probs import to_probs   # 只借概率口径（§2.4 唯一出口）

RUNS = Path("artifacts/_smoke/runs")
METRICS = Path("artifacts/_smoke/metrics")


def auc(idv: np.ndarray, oodv: np.ndarray) -> float:
    a = np.asarray(idv, float)
    b = np.asarray(oodv, float)
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size)
    xs = allv[order]
    i = 0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1, n0 = b.size, a.size
    return float((ranks[a.size:].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fpr95(idv: np.ndarray, oodv: np.ndarray) -> float:
    a = np.asarray(idv, float)
    b = np.asarray(oodv, float)
    for thr in np.sort(np.unique(b)):
        if float((b >= thr).mean()) >= 0.95 - 1e-12:
            return float((a >= thr).mean())
    return float("nan")


def load(rid: str):
    with np.load(RUNS / f"{rid}.npz", allow_pickle=False) as d:
        p = to_probs(np.asarray(d["logits"])).mean(axis=0)
        lab = np.asarray(d["labels"]).astype(int)
    return p, lab


def main() -> int:
    p_tt, lab_tt = load("smk000000003-s0")      # tgt_test，300 样本
    p_ood, lab_ood = load("smk000000005-s0")    # ood_test，120 样本

    m = lab_tt >= 0
    u_in = 1.0 - p_tt[m].max(axis=1)
    u_ood = 1.0 - p_ood.max(axis=1)
    print(f"n_id={u_in.size}  n_ood={u_ood.size}")

    mine_auc = auc(u_in, u_ood)
    mine_fpr = fpr95(u_in, u_ood)
    print(f"独立 AUROC       = {mine_auc:.12f}")
    print(f"独立 FPR@95TPR   = {mine_fpr:.12f}")

    rows = json.loads((METRICS / "smk000000003-s0__none.json").read_text(encoding="utf-8"))["rows"]
    out = [(r["metric"], r["value"], r.get("n"), r.get("ci_low"), r.get("ci_high"))
           for r in rows if r.get("subset") == "ood_vs_in6"]
    print("\nmetrics.json 的 ood_vs_in6 行：")
    for name, val, n, lo, hi in out:
        print(f"  {name:16s} value={val}  n={n}  ci=[{lo}, {hi}]")

    fails = 0
    d = {name: val for name, val, *_ in out}
    for name, mine in (("auroc", mine_auc), ("fpr@95tpr", mine_fpr)):
        if name in d and d[name] is not None:
            diff = abs(float(d[name]) - mine)
            ok = diff < 1e-12
            fails += 0 if ok else 1
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: metrics={float(d[name]):.12f} "
                  f"独立={mine:.12f} diff={diff:.2e}")
        else:
            print(f"[SKIP] {name}: metrics.json 无该行")

    # auroc_balanced 用类均值加权，这里只记录其定义检查（不做独立复算）
    if "auroc_balanced" in d:
        print(f"[INFO] auroc_balanced={d['auroc_balanced']}（按统一类别等权，需人工核对定义）")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
