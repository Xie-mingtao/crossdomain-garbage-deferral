"""配对 bootstrap 比较矩阵（E2 等方法对比）：一次跑完全部配对，产出 T4 表。

为什么需要它
------------
`analysis.stats` 一次只处理**一个** spec 文件（a vs b）。正式实验要做：

    msp vs mcd、msp vs ens、mcd vs ens   × 3 seeds × 多个 metric  = 几十次
    再加 "vs 随机策略" 的基线比较

逐个写 YAML 再逐个跑，既慢又容易漏。本工具按 `(metric, 对比对, seed)` 自动生成
比较网格，直接调用 `analysis.stats` 的同一套实现（**不复制统计逻辑**），
把结果汇成：

    artifacts/stats/<report_id>.json     每个配对的完整结果（含 CI 与 verdict）
    artifacts/tables/T4_pairwise.csv     汇总表（论文 T4 用）

判据（继承 docs\\07 §12.1，不另立口径）
--------------------------------------
- `paired=true` 恒定（同一样本索引同时作用于 A、B）；
- `verdict ∈ {significant, not_significant, inconclusive}`；
- `significant` ⇔ 差值 95% CI **不跨 0**；
- CI 宽度 > 0.5×|点估计| → `inconclusive`（`min_effect` 规则，已在 stats.py 实现）。

随机基线
--------
`--random-baseline` 会给支持随机的 metric 增加 "method vs random" 的比较
（AURC 与 `err_all_baseline` 的关系：随机的 AURC = 全体错误率；
`auto_acc@B` 的随机基线 = 按随机顺序弃权）。实现方式是在配对里把 A 侧
的 `uncertainty` 替换为随机分数，**同一样本集、同一次重采样索引**，故配对成立。

用法
----
    python -m tools.run_stats                                   # 默认 msp vs mcd/ens
    python -m tools.run_stats --metrics aurc,ece_15bin --splits tgt_test
    python -m tools.run_stats --seeds 0 --dry-run
    python -m tools.run_stats --random-baseline

退出码：0 全部成功；1 有配对失败；2 前置非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from analysis.lib.stats import paired_bootstrap
from analysis.stats import _build_metric, _needed_keys, _side_arrays

METHODS = ["msp", "mcd", "ens"]
SPLIT_CHOICES = ["src_val", "src_test", "tgt_val", "tgt_test"]
# 默认比较的指标（论文 T4 用）：都是"越低越好"或"越高越好"的单值指标
DEFAULT_METRICS = ["aurc", "ece_15bin", "nll", "accuracy"]


def log(msg: str) -> None:
    print(msg, flush=True)


def _find_run(index: list[dict], method: str, split: str, seed: int) -> str | None:
    from tools.run_pipeline import find_run
    return find_run(index, method, split, seed)


def _scan_runs_dir(runs_dir: Path, method: str, split: str, seed: int) -> str | None:
    """在 runs_dir 里按 sidecar 的 (method, split, seed) 找产物（index 缺失时的兜底）。"""
    from tools.run_pipeline import SPLIT_ID, _parse_ts
    want = SPLIT_ID.get(split)
    best: tuple | None = None
    for jf in sorted(runs_dir.glob("*.json")):
        if not (runs_dir / f"{jf.stem}.npz").is_file():
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            if (d.get("method") != method or int(d.get("split_id", -1)) != want
                    or int(d.get("seed", -1)) != seed):
                continue
        except (TypeError, ValueError):
            continue
        ts = _parse_ts(d.get("created_at", ""))
        key = (ts is not None, ts or 0, jf.stem)
        if best is None or key > best[0]:
            best = (key, jf.stem)
    return best[1] if best else None


def run_pair(metric: str, split: str, subset: str, side_a: dict, side_b: dict,
             resamples: int, seed: int, runs_dir: Path, temp_dir: Path,
             human_acc: float, report_id: str) -> tuple[int, dict | None, str]:
    """跑一个配对；返回 (code, payload, message)。逻辑与 analysis.stats.run_stats 一致。"""
    spec = {"split": split, "subset": subset, "metric": metric,
            "a": side_a, "b": side_b,
            "orientation": None}
    try:
        orientation, metric_fn, metric_desc = _build_metric(metric, human_acc)
        npz_a = Path(side_a["npz"])
        npz_b = Path(side_b["npz"])
        sa = _side_arrays(npz_a, side_a, spec, temp_dir)
        sb = _side_arrays(npz_b, side_b, spec, temp_dir)
    except Exception as exc:                                     # noqa: BLE001
        return 2, None, f"{type(exc).__name__}: {exc}"
    if sa["n"] != sb["n"]:
        return 2, None, f"两侧样本数不同（{sa['n']} vs {sb['n']}）"
    if not np.array_equal(sa["arrays"]["labels"], sb["arrays"]["labels"]):
        return 2, None, "两侧标签序列不同（非同一样本集），配对不成立"

    need = _needed_keys(metric)
    keys = [k for k in sorted(set(sa["arrays"]) | set(sb["arrays"])) if k in need]
    pa = float(metric_fn(**{k: sa["arrays"][k] for k in keys}))
    pb = float(metric_fn(**{k: sb["arrays"][k] for k in keys}))
    delta = (pb - pa) if orientation == "higher_better" else (pa - pb)
    min_effect = 0.25 * abs(delta) if np.isfinite(delta) and delta != 0 else 0.0
    res = paired_bootstrap(metric_fn, {k: sa["arrays"][k] for k in keys},
                           {k: sb["arrays"][k] for k in keys},
                           n_resamples=resamples, seed=seed, orientation=orientation,
                           min_effect=min_effect)
    lo, hi = res["bootstrap"]["ci_low"], res["bootstrap"]["ci_high"]
    verdict, rule = res["verdict"], res["verdict_rule"]
    if not (np.isfinite(delta) and np.isfinite(lo) and np.isfinite(hi)):
        verdict, rule = "inconclusive", "点估计或 CI 非有限，不做方向性结论"
    payload = {
        "schema_version": "1.0.0", "report_id": report_id,
        "command": "python -m tools.run_stats",
        "comparison": {"a": {k: sa[k] for k in ("run_id", "method", "ts_setting")},
                       "b": {k: sb[k] for k in ("run_id", "method", "ts_setting")}},
        "split": split, "subset": subset, "metric": metric,
        "metric_description": metric_desc, "n": sa["n"],
        "point": {"a": pa, "b": pb, "delta": delta},
        "bootstrap": {"resamples": resamples, "seed": seed, "paired": True,
                      "ci_low": float(lo), "ci_high": float(hi),
                      "ci_method": res["bootstrap"]["ci_method"]},
        "orientation": orientation, "verdict": verdict, "verdict_rule": rule,
        "min_effect": float(min_effect),
        "temperature": {"a": sa["temperature_file"], "b": sb["temperature_file"]},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return 0, payload, f"{metric}: delta={delta:+.4f} CI=[{lo:.4f},{hi:.4f}] → {verdict}"


def _ci_crosses_zero(lo, hi) -> bool | None:
    if lo is None or hi is None:
        return None
    return bool(lo <= 0.0 <= hi)


def run_random_pair(metric: str, split: str, subset: str, npz_a: Path, run_id: str,
                    ts_setting: str, resamples: int, seed: int, temp_dir: Path,
                    human_acc: float, report_id: str) -> tuple[int, dict | None, str]:
    """方法 vs 随机弃权基线。

    配对成立的关键：A、B 两侧用**同一份数组**（同标签、同预测），只把
    `uncertainty` 换成随机分数。于是 paired_bootstrap 的重采样索引天然同时作用于两侧，
    差值 = 真实排序相对随机排序的增益。
    """
    spec = {"split": split, "subset": subset, "metric": metric}
    try:
        orientation, metric_fn, metric_desc = _build_metric(metric, human_acc)
        sa = _side_arrays(npz_a, {"npz": str(npz_a), "run_id": run_id,
                                  "ts_setting": ts_setting}, spec, temp_dir)
    except Exception as exc:                                     # noqa: BLE001
        return 2, None, f"{type(exc).__name__}: {exc}"

    rng = np.random.default_rng(abs(hash((run_id, ts_setting, split, metric))) % (2 ** 31))
    sb_arrays = dict(sa["arrays"])
    sb_arrays["uncertainty"] = rng.random(sa["n"])

    need = _needed_keys(metric)
    keys = [k for k in sorted(set(sa["arrays"]) | set(sb_arrays)) if k in need]
    pa = float(metric_fn(**{k: sa["arrays"][k] for k in keys}))
    pb = float(metric_fn(**{k: sb_arrays[k] for k in keys}))
    delta = (pb - pa) if orientation == "higher_better" else (pa - pb)
    min_effect = 0.25 * abs(delta) if np.isfinite(delta) and delta != 0 else 0.0
    res = paired_bootstrap(metric_fn, {k: sa["arrays"][k] for k in keys},
                           {k: sb_arrays[k] for k in keys},
                           n_resamples=resamples, seed=seed, orientation=orientation,
                           min_effect=min_effect)
    lo, hi = res["bootstrap"]["ci_low"], res["bootstrap"]["ci_high"]
    verdict, rule = res["verdict"], res["verdict_rule"]
    if not (np.isfinite(delta) and np.isfinite(lo) and np.isfinite(hi)):
        verdict, rule = "inconclusive", "点估计或 CI 非有限，不做方向性结论"
    payload = {
        "schema_version": "1.0.0", "report_id": report_id,
        "command": "python -m tools.run_stats --random-baseline",
        "comparison": {"a": {"run_id": sa["run_id"], "method": sa["method"],
                             "ts_setting": sa["ts_setting"]},
                       "b": {"run_id": "random", "method": "random",
                             "ts_setting": ts_setting}},
        "split": split, "subset": subset, "metric": metric,
        "metric_description": metric_desc, "n": sa["n"],
        "point": {"a": pa, "b": pb, "delta": delta},
        "bootstrap": {"resamples": resamples, "seed": seed, "paired": True,
                      "ci_low": float(lo), "ci_high": float(hi),
                      "ci_method": res["bootstrap"]["ci_method"]},
        "orientation": orientation, "verdict": verdict, "verdict_rule": rule,
        "min_effect": float(min_effect),
        "temperature": {"a": sa["temperature_file"], "b": None},
        "random_baseline": {"rng": "default_rng(abs(hash(report_id)) % 2**31)",
                            "note": "同批样本、只替换 uncertainty 为均匀随机分数"},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return 0, payload, f"{metric}: delta={delta:+.4f} CI=[{lo:.4f},{hi:.4f}] → {verdict}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="配对 bootstrap 比较矩阵（T4）")
    ap.add_argument("--methods", default="msp,mcd,ens", help="参与两两比较的方法")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--splits", default="tgt_test,src_test")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--ts", default="none")
    ap.add_argument("--subset", default="in6")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=12345)
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--temp-dir", default="artifacts/temperatures")
    ap.add_argument("--out", default="artifacts/stats")
    ap.add_argument("--tables-dir", default="artifacts/tables")
    ap.add_argument("--random-baseline", action="store_true",
                    help="额外比较 每个方法 vs 随机弃权基线")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS] + [s for s in splits if s not in SPLIT_CHOICES]
    if bad:
        log(f"ERROR: 非法取值 {bad}")
        return 2

    runs_dir = Path(args.runs_dir)
    temp_dir = Path(args.temp_dir)
    out_dir = Path(args.out)
    tables_dir = Path(args.tables_dir)
    # 导入 pipeline 的索引工具（保证与编排器同一套 run_id 解析规则）
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.run_pipeline import read_index

    index = read_index(runs_dir / "index.csv")

    pairs = list(combinations(methods, 2))
    log("=" * 78)
    log("配对 bootstrap 比较矩阵")
    log("=" * 78)
    log(f"  方法对 : {[' vs '.join(p) for p in pairs]}")
    log(f"  种子   : {seeds}")
    log(f"  split  : {splits}")
    log(f"  指标   : {metrics}")
    log(f"  ts     : {args.ts}    subset: {args.subset}")
    log(f"  重采样 : {args.resamples}  种子: {args.bootstrap_seed}")
    log(f"  随机基线: {'开' if args.random_baseline else '关'}")
    log("")

    # 预解析 run_id：优先用 index.csv 精确反查；找不到就在 runs_dir 里按
    # (method, split_id, seed) 扫 sidecar 兜底——run_id 依赖 config_hash，
    # 而 config_hash 会随配置变化；产物文件本身才是唯一真相。
    resolved: dict[tuple, str | None] = {}
    for m in methods:
        for sp in splits:
            for s in seeds:
                resolved[(m, sp, s)] = _find_run(index, m, sp, s) or _scan_runs_dir(runs_dir, m, sp, s)
    missing = [f"{k[0]}/{k[1]}/s{k[2]}" for k, v in resolved.items() if v is None]
    if missing:
        log(f"⚠️ 缺 {len(missing)} 个产物：{missing[:8]}{' …' if len(missing) > 8 else ''}")
    log("")

    if args.dry_run:
        n = 0
        for sp in splits:
            for s in seeds:
                for a, b in pairs:
                    if resolved[(a, sp, s)] and resolved[(b, sp, s)]:
                        n += len(metrics)
                if args.random_baseline:
                    n += len([m for m in methods if resolved[(m, sp, s)]]) * len(metrics)
        log(f"DRY-RUN：将执行 {n} 个配对比较，输出到 {out_dir}/ 与 {tables_dir}/T4_pairwise.csv")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    failures: list[str] = []

    for sp in splits:
        for s in seeds:
            for a, b in pairs:
                ra, rb = resolved[(a, sp, s)], resolved[(b, sp, s)]
                if not ra or not rb:
                    continue
                for metric in metrics:
                    rid = f"pair_{metric}_{a}_vs_{b}_{sp}_s{s}"
                    side_a = {"npz": str(runs_dir / f"{ra}.npz"), "run_id": ra,
                              "ts_setting": args.ts}
                    side_b = {"npz": str(runs_dir / f"{rb}.npz"), "run_id": rb,
                              "ts_setting": args.ts}
                    code, payload, msg = run_pair(
                        metric, sp, args.subset, side_a, side_b, args.resamples,
                        args.bootstrap_seed, runs_dir, temp_dir, 1.0, rid)
                    label = f"{a} vs {b} / {sp} / s{s} / {metric}"
                    if code != 0 or payload is None:
                        log(f"  ✗ {label}: {msg}")
                        failures.append(f"{rid}: {msg}")
                        continue
                    (out_dir / f"{rid}.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
                    lo, hi = payload["bootstrap"]["ci_low"], payload["bootstrap"]["ci_high"]
                    rows.append({
                        "metric": metric, "split": sp, "seed": s, "subset": args.subset,
                        "ts_setting": args.ts,
                        "a_method": a, "b_method": b,
                        "a_run_id": ra, "b_run_id": rb,
                        "a_value": payload["point"]["a"], "b_value": payload["point"]["b"],
                        "delta": payload["point"]["delta"],
                        "ci_low": lo, "ci_high": hi, "ci_crosses_zero": _ci_crosses_zero(lo, hi),
                        "orientation": payload["orientation"],
                        "verdict": payload["verdict"], "rule": payload["verdict_rule"],
                        "n": payload["n"], "resamples": args.resamples,
                        "bootstrap_seed": args.bootstrap_seed,
                        "report_id": rid,
                    })
                    log(f"  ✓ {label}: {msg}")

            if args.random_baseline:
                for m in methods:
                    rm = resolved[(m, sp, s)]
                    if not rm:
                        continue
                    for metric in metrics:
                        rid = f"pair_{metric}_{m}_vs_random_{sp}_s{s}"
                        code, payload, msg = run_random_pair(
                            metric, sp, args.subset, runs_dir / f"{rm}.npz", rm, args.ts,
                            args.resamples, args.bootstrap_seed, temp_dir, 1.0, rid)
                        label = f"{m} vs random / {sp} / s{s} / {metric}"
                        if code != 0 or payload is None:
                            log(f"  ✗ {label}: {msg}")
                            failures.append(f"{rid}: {msg}")
                            continue
                        (out_dir / f"{rid}.json").write_text(
                            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
                        lo, hi = payload["bootstrap"]["ci_low"], payload["bootstrap"]["ci_high"]
                        rows.append({
                            "metric": metric, "split": sp, "seed": s, "subset": args.subset,
                            "ts_setting": args.ts,
                            "a_method": m, "b_method": "random",
                            "a_run_id": rm, "b_run_id": "random",
                            "a_value": payload["point"]["a"], "b_value": payload["point"]["b"],
                            "delta": payload["point"]["delta"],
                            "ci_low": lo, "ci_high": hi,
                            "ci_crosses_zero": _ci_crosses_zero(lo, hi),
                            "orientation": payload["orientation"],
                            "verdict": payload["verdict"], "rule": payload["verdict_rule"],
                            "n": payload["n"], "resamples": args.resamples,
                            "bootstrap_seed": args.bootstrap_seed,
                            "report_id": rid,
                        })
                        log(f"  ✓ {label}: {msg}")

    # ---------- T4 汇总表 ----------
    if rows:
        hdr = ["metric", "split", "seed", "subset", "ts_setting", "a_method", "b_method",
               "a_value", "b_value", "delta", "ci_low", "ci_high", "ci_crosses_zero",
               "orientation", "verdict", "n", "resamples", "bootstrap_seed",
               "a_run_id", "b_run_id", "report_id"]
        tables_dir.mkdir(parents=True, exist_ok=True)
        lines = ["# command: python -m tools.run_stats",
                 f"# generated_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
                 f"# rows: {len(rows)}",
                 f"# 判据: paired bootstrap, verdict=significant ⇔ 差值 95% CI 不跨 0 (docs\\07 §12.1)",
                 ",".join(hdr)]
        for r in rows:
            lines.append(",".join(
                "" if r.get(h) is None else (f"{r[h]:.6f}" if isinstance(r.get(h), float)
                                             else str(r.get(h))) for h in hdr))
        (tables_dir / "T4_pairwise.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("")
        log(f"✓ {tables_dir / 'T4_pairwise.csv'}（{len(rows)} 行）")

    log("")
    if failures:
        log(f"完成，但有 {len(failures)} 个配对失败：")
        for f in failures[:10]:
            log(f"  ✗ {f}")
        return 1
    log(f"全部成功：{len(rows)} 个配对比较写入 {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
