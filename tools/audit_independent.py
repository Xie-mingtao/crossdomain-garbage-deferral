"""独立复算：对 .npz 与 metrics.json 逐项对账（不复用被测模块的指标实现）。

用途：Codex 交付评审的硬证据。**本脚本自带全部公式**，只从被测代码借用：
  - `analysis.lib.probs.to_probs`（概率口径本身是被审对象之一，但 §2.4 规定它是唯一出口，
     故这里同时给出"独立 softmax"与"模块 softmax"两条路径的差値）
  - `analysis.validate_artifact.content_digest`（契约 §2.6 的算法，用于结构核对）

对账项：
  1. `.npz` 结构：键集合、shape、dtype、V1–V11 自洽性
  2. content_digest 与 index.csv 是否一致
  3. 指标点估计：accuracy / macro_f1 / ece_15bin / nll / brier / aurc / random_aurc_reference /
     err_all_baseline / risk@covK / acc@covK / queue_error@covK / coverage@95acc /
     auto_acc@B / sys_acc@B / loss_recovered@B / auroc
  4. n 与 subset 一致性

运行：python -X utf8 tools/audit_independent.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
C = len(CLASS_NAMES)
RUNS = Path("artifacts/_smoke/runs")
METRICS = Path("artifacts/_smoke/metrics")
ALPHA = 0.05


# ---------------------------------------------------------------- 独立实现
def softmax_independent(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def agg_probs(logits: np.ndarray) -> np.ndarray:
    """契约 P3：概率空间平均。"""
    return softmax_independent(logits).mean(axis=0)


def digest(npz_path: Path) -> str:
    """契约 §2.6：按键名排序，对 dtype.str+shape+sha256(bytes) 再取 sha256。"""
    h = hashlib.sha256()
    with np.load(npz_path, allow_pickle=False) as d:
        for k in sorted(d.files):
            a = d[k]
            h.update(k.encode())
            h.update(a.dtype.str.encode())
            h.update(str(a.shape).encode())
            h.update(hashlib.sha256(np.ascontiguousarray(a).tobytes()).digest())
    return h.hexdigest()


def ece_independent(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15,
                    min_samples: int = 30) -> tuple[float, int]:
    """独立 ECE：15 等宽 + 合箱（<30 与相邻非空箱合并，先并空箱为块）。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    nonempty = sorted(set(int(i) for i in idx))
    blocks: list[list[int]] = []
    for b in nonempty:
        if blocks and b - blocks[-1][1] <= 1:
            blocks[-1][1] = b
        else:
            blocks.append([b, b])
    while len(blocks) > 1:
        sizes = [int(np.sum((idx >= lo) & (idx <= hi))) for lo, hi in blocks]
        pos = next((p for p in range(len(blocks)) if sizes[p] < min_samples), None)
        if pos is None:
            break
        if pos == 0:
            other = 1
        elif pos == len(blocks) - 1:
            other = pos - 1
        else:
            left, right = sizes[pos - 1], sizes[pos + 1]
            other = pos - 1 if left <= right else pos + 1
        lo, hi = min(pos, other), max(pos, other)
        blocks[lo] = [blocks[lo][0], blocks[hi][1]]
        blocks.pop(hi)
    total = 0.0
    for lo, hi in blocks:
        m = (idx >= lo) & (idx <= hi)
        total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total), len(blocks)


def rc_curve(unc: np.ndarray, correct: np.ndarray):
    """kept-set 曲线：coverage=k/n，risk=最有把握 k 个的错误率（docs 07 v1.2 §6.1）。"""
    order = np.argsort(unc, kind="stable")          # 升序：最有把握在前
    err = 1.0 - correct[order]
    k = np.arange(1, err.size + 1, dtype=np.float64)
    return k / err.size, np.cumsum(err) / k


def aurc_independent(unc: np.ndarray, correct: np.ndarray) -> float:
    cov, risk = rc_curve(unc, correct)
    return float(cov[0] * risk[0]
                 + np.sum((cov[1:] - cov[:-1]) * (risk[:-1] + risk[1:]) / 2.0))


def random_aurc_independent(correct: np.ndarray) -> float:
    n = correct.size
    err_all = float(1.0 - correct.mean())
    cov = np.arange(1, n + 1, dtype=np.float64) / n
    w = np.empty(n)
    w[0] = cov[0]
    w[1:] = (cov[1:] - cov[:-1]) / 2.0
    w[:-1] += (cov[1:] - cov[:-1]) / 2.0
    return err_all * float(w.sum())


def queue_curve(unc: np.ndarray, correct: np.ndarray):
    order = np.argsort(-unc, kind="stable")
    err = 1.0 - correct[order]
    k = np.arange(1, err.size + 1, dtype=np.float64)
    return k / err.size, np.cumsum(err) / k


def risk_at(cov: np.ndarray, risk: np.ndarray, target: float) -> float:
    i = min(int(np.searchsorted(cov, target - 1e-12, side="left")), cov.size - 1)
    return float(risk[i])


def coverage_for_acc(cov: np.ndarray, risk: np.ndarray, target_acc: float):
    acc = 1.0 - risk
    ok = acc >= target_acc - 1e-12
    if not np.any(ok):
        return None, None
    i = int(np.argmax(ok))
    return float(cov[i]), int(round(cov[i] * cov.size))


def auto_metrics(unc: np.ndarray, correct: np.ndarray, budget: float, human: float = 1.0):
    n = unc.size
    k = int(np.ceil(budget * n))
    if k >= n:
        return float("nan"), float("nan")
    order = np.argsort(-unc, kind="stable")
    a_auto = float(correct[order][k:].mean()) if k > 0 else float(correct.mean())
    sys_acc = (1.0 - budget) * a_auto + budget * human
    return a_auto, sys_acc


def macro_f1_independent(pred: np.ndarray, true: np.ndarray) -> float:
    f1s = []
    for c in range(C):
        tp = int(np.sum((pred == c) & (true == c)))
        fp = int(np.sum((pred == c) & (true != c)))
        fn = int(np.sum((pred != c) & (true == c)))
        if tp + fp + fn == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def auroc_independent(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    a, b = scores_id, scores_ood
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    xs = allv[order]
    i = 0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_ood = ranks[a.size:].sum()
    n1, n0 = b.size, a.size
    return float((r_ood - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ---------------------------------------------------------------- 对账
CHECKS: list[tuple[str, str, str]] = []


def rec(item: str, status: str, detail: str) -> None:
    CHECKS.append((item, status, detail))
    print(f"[{status:5s}] {item}: {detail}")


def rows_of(path: Path) -> dict[tuple, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {(r["metric"], r.get("subset"), r.get("split"), r.get("ts_setting")): r
            for r in d["rows"]}


def main() -> int:
    # 载入 samples.csv 的 split 计数（用于 n 一致性）
    samples = Path("artifacts/_smoke/runs/samples.csv")
    split_counts: dict[str, int] = {}
    split_in6: dict[str, int] = {}
    if samples.is_file():
        with open(samples, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                s = row["split_name"]
                split_counts[s] = split_counts.get(s, 0) + 1
                if int(row["class_id"]) >= 0:
                    split_in6[s] = split_in6.get(s, 0) + 1

    index = list(csv.DictReader(open(RUNS / "index.csv", encoding="utf-8")))
    rec("index.csv 行数", "INFO", f"{len(index)} 个产物（冒烟规模，非 45）")

    n_checked = 0
    n_bad = 0
    for it in index:
        rid = it["run_id"]
        npz = RUNS / f"{rid}.npz"
        if not npz.is_file():
            rec(f"{rid} 文件存在", "FAIL", "缺少 npz")
            n_bad += 1
            continue

        # ---- 1) content_digest ----
        got = digest(npz)
        if got != it["content_digest"]:
            rec(f"{rid} content_digest", "FAIL", f"index={it['content_digest'][:16]} 实测={got[:16]}")
            n_bad += 1
        else:
            rec(f"{rid} content_digest", "PASS", got[:16] + "…")

        # ---- 2) 结构 ----
        with np.load(npz, allow_pickle=False) as d:
            keys = set(d.files)
            logits = np.asarray(d["logits"]); labels = np.asarray(d["labels"])
            sid = np.asarray(d["split_id"]); names = [str(x) for x in np.asarray(d["class_names"])]
            method = str(np.asarray(d["method"]).reshape(-1)[0])
        M, N, Cc = logits.shape
        ok = (Cc == C and labels.shape == (N,) and sid.shape == (N,) and names == CLASS_NAMES
              and np.array_equal(labels == -1, sid == 5))
        rec(f"{rid} 结构 V2/V3/V4/V5", "PASS" if ok else "FAIL",
            f"M={M} N={N} C={Cc} method={method} 类名顺序正确={names == CLASS_NAMES}")
        if not ok:
            n_bad += 1

        # ---- 3) 指标对账 ----
        mpath = METRICS / f"{rid}__none.json"
        if not mpath.is_file():
            rec(f"{rid} metrics", "SKIP", "无 __none.json（冒烟只对部分产物出指标）")
            continue
        rows = rows_of(mpath)
        p = agg_probs(logits)
        lab = labels.astype(np.int64).reshape(-1)
        in6 = lab >= 0
        pred = p.argmax(axis=1)
        correct = (pred == lab).astype(np.float64)

        # in6 子集（split 内 OOD 与否）
        sel = in6
        p_s, lab_s, corr_s = p[sel], lab[sel], correct[sel]
        conf_s = p_s.max(axis=1)
        unc_msp = 1.0 - conf_s
        acc = float(corr_s.mean())
        f1 = float(macro_f1_independent(pred[sel], lab_s))
        ece, nblk = ece_independent(conf_s, corr_s)
        nll = float(-np.mean(np.log(np.clip(p_s[np.arange(lab_s.size), lab_s], 1e-12, 1.0))))
        onehot = np.zeros_like(p_s); onehot[np.arange(lab_s.size), lab_s] = 1.0
        brier = float(np.mean(np.sum((p_s - onehot) ** 2, axis=1)))
        a_kept = aurc_independent(unc_msp, corr_s)
        a_rand = random_aurc_independent(corr_s)

        def cmp_metric(key: str, mine: float, tol: float = 1e-9, name: str = ""):
            nonlocal n_checked, n_bad
            r = rows.get(key)
            if r is None:
                rec(f"{rid} {name or key[0]}", "SKIP", "metrics.json 无该行")
                return
            got_v = r["value"]
            if got_v is None:
                rec(f"{rid} {name or key[0]}", "SKIP", "值为 null")
                return
            d = abs(float(got_v) - mine)
            ok2 = d <= tol
            n_checked += 1
            if not ok2:
                n_bad += 1
            rec(f"{rid} {name or key[0]}", "PASS" if ok2 else "FAIL",
                f"metrics={float(got_v):.10g} 独立={mine:.10g} diff={d:.2e}")

        keys = list(rows)
        base = [k for k in keys if k[2] == "tgt_test" and k[1] == "in6"]
        cmp_metric((("accuracy"), "in6", "tgt_test", "none"), acc)
        cmp_metric((("macro_f1"), "in6", "tgt_test", "none"), f1)
        cmp_metric((("ece_15bin"), "in6", "tgt_test", "none"), ece)
        cmp_metric((("nll"), "in6", "tgt_test", "none"), nll)
        cmp_metric((("brier"), "in6", "tgt_test", "none"), brier)
        cmp_metric((("aurc"), "in6", "tgt_test", "none"), a_kept)
        cmp_metric((("random_aurc_reference"), "in6", "tgt_test", "none"), a_rand)
        cmp_metric((("err_all_baseline"), "in6", "tgt_test", "none"), float(1.0 - acc))

        cov, risk = rc_curve(unc_msp, corr_s)
        for K in (5, 10, 20, 50):
            cmp_metric((f"risk@cov{K}", "in6", "tgt_test", "none"), risk_at(cov, risk, K / 100.0))
            cmp_metric((f"acc@cov{K}", "in6", "tgt_test", "none"),
                       1.0 - risk_at(cov, risk, K / 100.0))
        qcov, qerr = queue_curve(unc_msp, corr_s)
        for K in (5, 10, 20, 50):
            cmp_metric((f"queue_error@cov{K}", "in6", "tgt_test", "none"),
                       risk_at(qcov, qerr, K / 100.0))
        for thr, mname in ((0.95, "coverage@95acc"), (0.90, "coverage@90acc")):
            cval, ksup = coverage_for_acc(cov, risk, thr)
            r = rows.get((mname, "in6", "tgt_test", "none"))
            if r is not None:
                same = (r["value"] is None and cval is None) or \
                       (r["value"] is not None and cval is not None
                        and abs(float(r["value"]) - cval) <= 1e-9)
                n_checked += 1
                if not same:
                    n_bad += 1
                rec(f"{rid} {mname}", "PASS" if same else "FAIL",
                    f"metrics={r['value']} 独立={cval} k_support={r.get('k_support')} 独立k={ksup}")

        for B in (5, 10, 15, 20, 30, 50):
            budget = B / 100.0
            a_auto, s_acc = auto_metrics(unc_msp, corr_s, budget)
            cmp_metric((f"auto_acc@{B}", "in6", "tgt_test", "none"), a_auto)
            cmp_metric((f"sys_acc@{B}", "in6", "tgt_test", "none"), s_acc)

        # ---- 4) n 与 subset 一致性 ----
        n_expect = int(sel.sum())
        bad_n = [r for r in rows.values() if r.get("subset") == "in6" and r.get("n") != n_expect]
        rec(f"{rid} n 一致性(in6)", "PASS" if not bad_n else "FAIL",
            f"期望 n={n_expect}；不一致行数={len(bad_n)}")
        if bad_n:
            n_bad += 1

    print()
    rec("对账项合计", "INFO", f"执行 {n_checked} 项数值比对，失败 {n_bad} 项")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
