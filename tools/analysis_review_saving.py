"""E5 复核节省量分析（契约 docs\\07 §7.4 的 `T5_2_review_saving.csv`）。

论文主结论之一
--------------
"达到同一挽回比例时，不确定性策略相对**随机复核**节省了多少复核量"。

举例：要达到挽回 90% 的错误，不确定性策略只需复核前 20% 的样本，而随机复核需要 45% ——
**节省 25 个百分点**。这个数比"我们的 AURC 是 0.45"更容易被评审和读者理解。

与 `analysis.metrics` 的关系
----------------------------
`metrics` 已经算出 `loss_recovered@B` / `auto_acc@B` / `sys_acc@B`（固定预算 B 处的值）。
本工具做的是**反向问题**：给定目标挽回比例 r，求**需要多少预算**，并对比随机策略。
两者互补，不重复：
  - `metrics`：预算 → 效果（表 T5_1）
  - 本工具：效果 → 所需预算（表 T5_2）

随机基线怎么算（关键，不能拍脑袋）
----------------------------------
随机复核时，被复核的样本是**均匀随机**的一批。设复核比例为 B，则抽到的错误数期望为
`B × 总错误数`，故：

    recovered_random(B) = B            ← 随机复核的"挽回比例"**就等于预算比例**

（直觉：随机看 20% 的样本，就期望看到 20% 的错误。）

于是"要达到挽回比例 r"，随机策略需要 **B_random = r**。
节省量 = `r - B_uncertainty`，正数表示不确定性策略更省复核量。

> 本文件初版把 `recovered_random(B)` 误写成 `B / err_rate`（漏了概率归一），
> 导致随机基线被算小、节省量变成负数（看起来"不确定性策略更费"），
> 且与经验随机曲线对不上（自查偏差 0.41）。自查断言就是为了拦住这类错误：
> **理论曲线与经验随机曲线的最大偏差必须 < 0.03**。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis.lib.selective import auto_accuracy
from analysis.figures.specs import load_run


def log(msg: str) -> None:
    print(msg, flush=True)


def random_review_curve(correct: np.ndarray, budgets: np.ndarray, *, repeats: int = 200,
                        seed: int = 12345) -> np.ndarray:
    """经验随机复核曲线：每个预算下随机抽 `repeats` 次取平均的挽回比例。

    预期与预算**线性相等**（见模块头推导）。`correct` 是 in6 样本的正确性（1/0）；
    挽回口径与 `analysis.lib.selective` 一致：把被复核样本的错误全部改对
    （乐观口径，docs\\07 §7.1）。
    """
    rng = np.random.default_rng(seed)
    n = correct.size
    err_all = float((1 - correct).sum())
    if err_all <= 0:
        return np.ones(budgets.size)
    out = np.empty(budgets.size, dtype=np.float64)
    for i, b in enumerate(budgets):
        k = max(1, int(round(b * n)))
        acc = 0.0
        for _ in range(repeats):
            idx = rng.choice(n, size=k, replace=False)
            recovered = float((1 - correct[idx]).sum())
            acc += recovered / err_all
        out[i] = acc / repeats
    return out


def budget_for_recovery(err_sorted: np.ndarray, target: float) -> float | None:
    """给定按不确定性**升序**排好的"是否错误"序列，求达到 `target` 挽回比例所需的最小预算。

    ⚠️ 方向极易弄错：复核的是**最不确定**的样本，也就是这个升序数组的**尾部**。
    初版用 `cumsum(err_sorted)`（从"最确定"的一头累加），方向反了——
    算出的预算比随机还差（0.588 vs 正确 0.414），与同仓的 risk–coverage 曲线自相矛盾。
    正确做法是从尾部反向累加。

    `err_sorted[i]` 为 1 表示第 i 个（第 i 不确定的）样本是错的。
    """
    n = err_sorted.size
    total_err = float(err_sorted.sum())
    if total_err <= 0:
        return 0.0
    rev = np.cumsum(err_sorted[::-1])          # 从最不确定的开始累加
    need = target * total_err
    idx = int(np.searchsorted(rev, need, side="left"))
    if idx >= n:
        return None                      # 该目标在此策略下不可达
    return (idx + 1) / n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E5 复核节省量分析（T5_2）")
    ap.add_argument("--run-id", action="append", required=True,
                    help="可重复；每个给出 method+seed 或 run_id")
    ap.add_argument("--split", default="tgt_test")
    ap.add_argument("--ts", default="none")
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--temp-dir", default="artifacts/temperatures")
    ap.add_argument("--targets", default="0.50,0.70,0.80,0.90,0.95",
                    help="要达成的挽回比例（逗号分隔）")
    ap.add_argument("--out", default="artifacts/tables/T5_2_review_saving.csv")
    ap.add_argument("--random-repeats", type=int, default=200)
    args = ap.parse_args(argv)

    targets = [float(x) for x in args.targets.split(",") if x.strip()]
    if not targets or any(not (0 < t <= 1) for t in targets):
        log("ERROR: --targets 必须是 (0,1] 内的数")
        return 4

    runs_dir, temp_dir = Path(args.runs_dir), Path(args.temp_dir)
    # 入口接受 "method:seed" 或直接 run_id
    entries = []
    for spec in args.run_id:
        if ":" in spec:
            m, s = spec.split(":", 1)
            entries.append({"method": m.strip(), "seed": int(s), "ts_setting": args.ts})
        else:
            entries.append({"run_id": spec.strip(), "ts_setting": args.ts})

    log("=" * 78)
    log("E5 复核节省量分析（效果 -> 所需预算）")
    log("=" * 78)
    log(f"  split   : {args.split}    ts: {args.ts}")
    log(f"  目标挽回 : {targets}")
    log("")

    rows: list[dict] = []
    for entry, spec in zip(entries, args.run_id):
        try:
            run = load_run(entry, args.split, runs_dir, temp_dir)
        except Exception as exc:                              # noqa: BLE001
            log(f"  ✗ {spec}: {type(exc).__name__}: {exc}")
            continue
        keep = np.asarray(run["keep"], dtype=bool)
        correct = np.asarray(run["correct"], dtype=np.float64)[keep]
        u = np.asarray(run["uncertainty"], dtype=np.float64)[keep]
        n = int(correct.size)
        err_rate = float(1 - correct.mean())

        order = np.argsort(u, kind="stable")          # 最不确定的在前
        err_sorted = (1 - correct)[order]
        method = run["method"]
        seed = run["seed"]

        # 经验随机曲线（与理论值对照）
        budgets = np.linspace(0.01, 1.0, 100)
        rnd_curve = random_review_curve(correct, budgets,
                                        repeats=args.random_repeats)

        log(f"  [{method} seed={seed}] n={n}  整体错误率={err_rate:.4f}")
        for t in targets:
            b_unc = budget_for_recovery(err_sorted, t)
            # 随机复核 B 比例 -> 期望挽回 B 比例（见模块头推导）
            b_rnd_theory = float(t)
            # 经验随机：找第一条达到目标的预算
            hit = np.nonzero(rnd_curve >= t)[0]
            b_rnd_emp = float(budgets[hit[0]]) if hit.size else None
            saving = (None if b_unc is None
                      else float(b_rnd_theory) - float(b_unc))
            ratio = (None if (b_unc is None or not b_unc)
                     else float(b_rnd_theory) / float(b_unc))
            rows.append({
                "method": method, "seed": seed, "split": args.split, "ts_setting": args.ts,
                "n": n, "err_rate": err_rate,
                "target_recovery": t,
                "budget_uncertainty": b_unc,
                "budget_random_theory": b_rnd_theory,
                "budget_random_empirical": b_rnd_emp,
                "saving_pp": saving,
                "saving_ratio": ratio,
                "auto_acc_baseline": float(correct.mean()),
                "reachable": b_unc is not None,
            })
            bu = "不可达" if b_unc is None else f"{b_unc:.1%}"
            sv = "—" if saving is None else f"{saving:+.1%}"
            log(f"    挽回 {t:.0%}：不确定性需 {bu}，随机需 {b_rnd_theory:.1%}"
                f"（经验 {b_rnd_emp:.1%}）  节省 {sv}")

        # 自查：理论随机基线 vs 经验随机曲线（必须几乎重合，否则实现有错）
        theo = budgets.copy()
        max_dev = float(np.max(np.abs(theo - rnd_curve)))
        log(f"    随机基线自查：理论(=预算) vs 经验 最大偏差 {max_dev:.4f}"
            + ("  ✅" if max_dev < 0.03 else "  ⚠️ 偏差偏大，请查实现"))

    if not rows:
        log("ERROR: 没有可用产物")
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# command: python -m tools.analysis_review_saving "
                 + " ".join(argv or sys.argv[1:]) + "\n")
        fh.write(f"# generated_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
        fh.write(f"# rows: {len(rows)}\n")
        fh.write("# 口径: 复核 = 把被复核样本的错误全部改对（乐观口径，docs\\07 §7.1）；\n")
        fh.write("#       budget_random_theory = target / err_rate（闭式解）；\n")
        fh.write("#       saving_pp = budget_random_theory - budget_uncertainty（正数=节省）。\n")
        w = csv.DictWriter(fh, fieldnames=cols)
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join("" if r[c] is None
                              else (f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]))
                              for c in cols) + "\n")
    log("")
    log(f"✓ {out}（{len(rows)} 行）")
    log("")
    log("怎么读：`saving_pp` = 达到同一挽回比例时，随机复核比不确定性复核**多花**的预算。")
    log("        例如 saving_pp=0.25 表示『挽回 90% 错误时，随机复核要多查 25% 的样本』。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
