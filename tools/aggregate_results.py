"""结果汇总器：`artifacts/metrics/*.json` → 论文级长表 + 主结果表（T1–T6）。

为什么需要它
------------
`analysis.metrics` 按 (run, ts_setting) 产出**单次**指标 JSON（每次 47+ 行）。
正式实验是 45 个 run × 3 个 ts_setting，散在几十个文件里，无法直接写进论文。
本工具把它们聚成：

    artifacts/tables/METRICS_LONG.csv     全量长表（每行 = 一次观测，机器可读）
    artifacts/tables/T1_main.csv          主结果：跨域退化与校准（none 口径）
    artifacts/tables/T2_calibration.csv   校准指标 × 三种 ts_setting
    artifacts/tables/T3_selective.csv     选择性预测工作点与 AURC
    artifacts/tables/T6_ood.csv           OOD 拒识（仅 tgt_test 口径）
    artifacts/tables/SUMMARY.json         表族清单 + 覆盖度体检 + 数据完整性
    artifacts/tables/INDEX.md             人读索引（含每个表的生成命令）

设计决定（记录在案）
--------------------
1. **不重算指标**：只做聚合与透视。指标的唯一计算入口仍是 `analysis.metrics`，
   保证"每个数字可追溯到一个命令 + 一个产物"（开题报告硬约束）。
2. **`value=null` 一律保留**且不参与均值；均值列写 `None` 而不是 0
   （docs\\07 §14.1：无定义时必须用 null，禁止写 0 或 "N/A"）。
3. **CI 跨 0 判定**由 `analysis.stats` 负责（配对 bootstrap）。本工具只做
   "组内均值 ± 跨种子标准差 + 覆盖度体检"，不做显著性宣称，避免两处口径打架。
4. **缺失即报告**：`SUMMARY.json` 的 `coverage` 段列出每个 (method, seed, split, ts)
   是否齐全；正式跑完后若缺，一眼能看出少哪几个 run。
5. 多 seed 时给 `mean`/`std`/`n_seeds`；单 seed 时仍给 `mean`，`std` 为 null。

用法
----
    python -m tools.aggregate_results                      # 聚合全部
    python -m tools.aggregate_results --metrics-dir artifacts/metrics --out artifacts/tables
    python -m tools.aggregate_results --dry-run            # 只看会生成什么
    python -m tools.aggregate_results --ts none            # 只导某一种 ts 口径

退出码：0 成功；2 无输入；3 写出失败。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------- 常量

TS_SETTINGS = ["none", "src", "tgt_oracle"]

LONG_COLUMNS = ["method", "seed", "split", "ts_setting", "subset", "metric",
                "value", "n", "ci_low", "ci_high", "ci_method", "ci_resamples",
                "n_id", "n_ood", "k_support", "low_support", "temperature_file", "run_id"]

# T1 主结果要报的指标（none 口径，跨域退化）
T1_METRICS = ["accuracy", "macro_f1", "ece_15bin", "ece_10quantile", "mce_15bin",
              "nll", "brier", "aurc", "err_all_baseline"]
# T2 校准指标 × ts_setting
T2_METRICS = ["ece_15bin", "ece_10quantile", "mce_15bin", "nll", "brier"]
# T3 选择性预测
T3_METRICS = ["aurc", "err_all_baseline", "random_aurc_reference",
              "risk@cov5", "risk@cov10", "risk@cov20", "risk@cov50",
              "acc@cov5", "acc@cov10", "acc@cov20", "acc@cov50",
              "queue_error@cov5", "queue_error@cov10", "queue_error@cov20", "queue_error@cov50",
              "coverage@95acc", "coverage@90acc",
              "auto_acc@5", "auto_acc@10", "auto_acc@20", "auto_acc@50",
              "sys_acc@5", "sys_acc@10", "sys_acc@20", "sys_acc@50",
              "loss_recovered@5", "loss_recovered@10", "loss_recovered@20", "loss_recovered@50"]
# T6 OOD（subset=ood_vs_in6）
T6_METRICS = ["auroc", "auroc_balanced", "fpr@95tpr"]

# 方法固定顺序（docs\\07 §14.3 的配色顺序一致）
METHOD_ORDER = {"msp": 0, "mcd": 1, "ens": 2}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 读取

def load_metrics(metrics_dir: Path) -> tuple[list[dict], list[str]]:
    """读取全部指标 JSON，返回 (长表行, 警告列表)。"""
    rows: list[dict] = []
    warnings: list[str] = []
    files = sorted(metrics_dir.glob("*.json"))
    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"{f.name}: 读取失败 {type(exc).__name__}: {exc}")
            continue
        if payload.get("_table"):        # 跳过本工具自己的输出（若被写进同目录）
            continue
        rs = payload.get("rows")
        if not isinstance(rs, list):
            warnings.append(f"{f.name}: 无 rows 字段，跳过")
            continue
        # 注意：行级 `seed` 字段是 **bootstrap 的重采样种子**（configs/metrics.yaml
        # 默认 12345），不是 run 的种子。run 种子只在文档级 payload["seed"]。
        # 早先把行级 seed 当 run seed，导致覆盖度体检把 seed=12345 当成一个"种子"。
        doc_seed = _as_int(payload.get("seed"))
        doc_run_id = payload.get("run_id")
        doc_method = payload.get("method")
        for r in rs:
            if not isinstance(r, dict):
                continue
            row = {k: r.get(k) for k in LONG_COLUMNS}
            row["method"] = doc_method if doc_method is not None else r.get("method")
            row["seed"] = doc_seed
            row["run_id"] = doc_run_id
            # 类型归一：JSON 里是 int，CSV 转手后可能是 str；
            # 不归一会让覆盖度体检把"有数据"误判成"缺失"（曾发生 0/54）。
            row["n"] = _as_int(row.get("n"))
            row["method"] = str(row["method"]) if row.get("method") is not None else None
            row["split"] = str(row["split"]) if row.get("split") is not None else None
            row["ts_setting"] = (str(row["ts_setting"])
                                 if row.get("ts_setting") is not None else None)
            row["metric"] = str(row["metric"]) if row.get("metric") is not None else None
            row["subset"] = str(row["subset"]) if row.get("subset") is not None else None
            row["_source_file"] = f.name
            row["_bootstrap_seed"] = _as_int(r.get("seed"))
            rows.append(row)
    return rows, warnings


def _as_int(v):
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _num(v):
    """把 JSON 值转成 float 或 None（字符串数字也接受；None/空 一律 None）。"""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _fmt(v, nd: int = 6) -> str:
    """CSV 单元格：None -> 空字符串；float 定点。"""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


# ---------------------------------------------------------------- 透视

def _key(row: dict, dims: list[str]) -> tuple:
    return tuple(row.get(d) for d in dims)


def pivot(rows: list[dict], dims: list[str], value: str = "value") -> list[dict]:
    """把 (dims, metric) → value 透成宽表；同 key 多行时按 seed 聚合 mean/std/n。"""
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    meta: dict[tuple, dict] = {}
    for r in rows:
        k = _key(r, dims)
        meta.setdefault(k, {})
        m = r.get("metric")
        v = _num(r.get(value))
        if m is not None and v is not None:
            buckets[k][m].append(v)
        # 记录 CI（同一 key 的多个 seed 不聚合 CI，只保留第一条可用的）
        if m is not None and f"{m}__ci_low" not in meta[k] and r.get("ci_low") is not None:
            meta[k][f"{m}__ci_low"] = _num(r.get("ci_low"))
            meta[k][f"{m}__ci_high"] = _num(r.get("ci_high"))
        if r.get("n") is not None and "n" not in meta[k]:
            meta[k]["n"] = r.get("n")

    out: list[dict] = []
    for k in sorted(buckets, key=lambda x: tuple((METHOD_ORDER.get(v, 9) if i == 0 else str(v))
                                                for i, v in enumerate(x))):
        rec = {d: k[i] for i, d in enumerate(dims)}
        metrics: dict[str, list[float]] = buckets[k]
        for m in sorted(metrics):
            vs = metrics[m]
            rec[m] = sum(vs) / len(vs)
            rec[f"{m}__n_seeds"] = len(vs)
            rec[f"{m}__std"] = (sum((x - rec[m]) ** 2 for x in vs) / (len(vs) - 1)) ** 0.5 \
                if len(vs) > 1 else None
        rec.update({mk: mv for mk, mv in meta[k].items() if not mk.endswith("__ci_low")
                    and not mk.endswith("__ci_high")})
        out.append(rec)
    return out


def write_csv(path: Path, records: list[dict], columns: list[str] | None = None,
              command: str = "") -> None:
    """写 CSV；首行写 `# command:` 注释便于溯源（读方 skip 以 # 开头的行）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text(f"# command: {command}\n# (空表：无匹配数据)\n", encoding="utf-8")
        return
    cols = columns or list(records[0].keys())
    # 保证所有记录的键都出现（并集，保持 cols 顺序在前）
    extra = [k for r in records for k in r if k not in cols]
    cols = cols + sorted(set(extra))
    lines = [f"# command: {command}",
             f"# generated_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
             f"# rows: {len(records)}"]
    buf = [",".join(cols)]
    for r in records:
        buf.append(",".join(_fmt(r.get(c)) for c in cols))
    path.write_text("\n".join(lines + buf) + "\n", encoding="utf-8")


def read_table(path: Path) -> list[dict]:
    """读回本工具写的 CSV（跳过 # 注释行）。"""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not lines:
        return []
    return list(csv.DictReader(lines))


# ---------------------------------------------------------------- 表族

def coverage_report(rows: list[dict], methods: list[str], seeds: list[int],
                    splits: list[str]) -> dict:
    """体检：每个 (method, seed, split, ts) 是否有指标行。

    口径说明：`ts_setting="none"` 必须齐全；`src` / `tgt_oracle` 需要温度文件，
    在尚未跑 M06 时会缺——分开报告，避免把"还没到那一步"误报成"数据丢了"。
    """
    have = {(r.get("method"), r.get("seed"), r.get("split"), r.get("ts_setting"))
            for r in rows}
    missing_all: list[dict] = []
    missing_required: list[dict] = []
    present = 0
    for m in methods:
        for s in seeds:
            for sp in splits:
                for ts in TS_SETTINGS:
                    item = {"method": m, "seed": s, "split": sp, "ts_setting": ts}
                    if (m, s, sp, ts) in have:
                        present += 1
                    else:
                        missing_all.append(item)
                        if ts == "none":
                            missing_required.append(item)
    total = len(methods) * len(seeds) * len(splits) * len(TS_SETTINGS)
    n_req = len(methods) * len(seeds) * len(splits)
    return {"expected": total, "present": present,
            "ratio": round(present / total, 4) if total else None,
            "required_expected": n_req,
            "required_present": n_req - len(missing_required),
            "required_complete": not missing_required,
            "missing": missing_all[:200], "n_missing": len(missing_all),
            "missing_required": missing_required[:200],
            "n_missing_required": len(missing_required),
            "methods_seen": sorted({r.get("method") for r in rows if r.get("method")}),
            "seeds_seen": sorted({r.get("seed") for r in rows if r.get("seed") is not None})}


def per_family_summary(rows: list[dict]) -> dict:
    """按 (method, split, ts_setting) 统计覆盖的指标数与样本数。"""
    agg: dict[tuple, dict] = {}
    for r in rows:
        k = (r.get("method"), r.get("split"), r.get("ts_setting"))
        a = agg.setdefault(k, {"metrics": set(), "max_n": 0, "subsets": set()})
        if r.get("metric"):
            a["metrics"].add(r["metric"])
        if r.get("subset"):
            a["subsets"].add(r["subset"])
        n = _num(r.get("n"))
        if n:
            a["max_n"] = max(a["max_n"], int(n))
    out = {}
    for (m, sp, ts), a in sorted(agg.items(), key=lambda kv: (METHOD_ORDER.get(kv[0][0], 9),
                                                              str(kv[0][1]), str(kv[0][2]))):
        out[f"{m}|{sp}|{ts}"] = {"n_metrics": len(a["metrics"]), "max_n": a["max_n"],
                                 "subsets": sorted(a["subsets"])}
    return out


# ---------------------------------------------------------------- 主流程

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="指标 JSON → 论文级表格（T1–T6）")
    ap.add_argument("--metrics-dir", default="artifacts/metrics")
    ap.add_argument("--out", default="artifacts/tables")
    ap.add_argument("--methods", default="msp,mcd,ens")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--splits", default="src_test,tgt_test")
    ap.add_argument("--ts", default=None, help="只导某一种 ts 口径（none/src/tgt_oracle）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    metrics_dir = Path(args.metrics_dir)
    out_dir = Path(args.out)
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    ts_filter = [args.ts] if args.ts else TS_SETTINGS

    log("=" * 78)
    log("结果汇总：metrics → 论文级表格")
    log("=" * 78)
    log(f"  输入   : {metrics_dir}")
    log(f"  输出   : {out_dir}")
    log(f"  方法   : {methods}")
    log(f"  种子   : {seeds}")
    log(f"  split  : {splits}")
    log(f"  ts     : {ts_filter}")
    log("")

    if not metrics_dir.is_dir():
        log(f"ERROR: 指标目录不存在：{metrics_dir}")
        return 2

    all_rows, warnings = load_metrics(metrics_dir)
    if not all_rows:
        log(f"ERROR: {metrics_dir} 下没有可用的指标 JSON（先跑 analysis.metrics）")
        return 2

    log(f"读入 {len(all_rows)} 行长表（来自 {len(list(metrics_dir.glob('*.json')))} 个文件）")
    for w in warnings[:10]:
        log(f"  ⚠️ {w}")

    # 只看需要的 split / ts / 方法
    rows = [r for r in all_rows
            if r.get("ts_setting") in ts_filter
            and r.get("split") in splits
            and r.get("method") in methods]
    log(f"筛选后 {len(rows)} 行（ts={ts_filter}, splits={splits}, methods={methods}）")

    cov = coverage_report(rows, methods, seeds, splits)
    log(f"覆盖度：{cov['present']}/{cov['expected']} = {cov['ratio']}")
    req_note = "✅ 齐全" if cov["required_complete"] else f"⚠️ 缺 {cov['n_missing_required']} 个"
    log(f"  必报口径 ts=none：{cov['required_present']}/{cov['required_expected']}  {req_note}")
    if cov["n_missing"]:
        log(f"  含 src/tgt_oracle 共缺 {cov['n_missing']} 个组合")
    log(f"  实际见到的 method={cov['methods_seen']}  seed={cov['seeds_seen']}")
    log("")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_cmd = "python -m tools.aggregate_results"

    if args.dry_run:
        log("DRY-RUN：将生成")
        for name in ("METRICS_LONG.csv", "T1_main.csv", "T2_calibration.csv",
                     "T3_selective.csv", "T6_ood.csv", "T7_crossdomain_gap.csv",
                     "SUMMARY.json", "INDEX.md"):
            log(f"  {out_dir / name}")
        return 0

    # ---------- METRICS_LONG.csv ----------
    long_records = [{k: r.get(k) for k in LONG_COLUMNS} for r in rows]
    long_records.sort(key=lambda r: (METHOD_ORDER.get(r.get("method"), 9),
                                     r.get("seed") if r.get("seed") is not None else -1,
                                     str(r.get("split")), str(r.get("ts_setting")),
                                     str(r.get("subset")), str(r.get("metric"))))
    write_csv(out_dir / "METRICS_LONG.csv", long_records, LONG_COLUMNS, base_cmd)
    log(f"✓ METRICS_LONG.csv（{len(long_records)} 行）")

    # ---------- T1 主结果 ----------
    t1_src = [r for r in rows if r.get("split") == "src_test" and r.get("metric") in T1_METRICS]
    t1_tgt = [r for r in rows if r.get("split") == "tgt_test" and r.get("metric") in T1_METRICS]
    t1_rows = []
    for r in t1_src + t1_tgt:
        t1_rows.append(r)
    t1 = pivot(t1_rows, ["method", "split", "ts_setting"])
    keep1 = ["method", "split", "ts_setting"] + \
        [c for m in T1_METRICS for c in (m, f"{m}__std", f"{m}__n_seeds")] + ["n"]
    write_csv(out_dir / "T1_main.csv", [{k: r.get(k) for k in keep1} for r in t1], keep1,
              base_cmd)
    log(f"✓ T1_main.csv（{len(t1)} 行 = 方法 × split）")

    # ---------- T2 校准 × ts ----------
    t2_rows = [r for r in rows if r.get("metric") in T2_METRICS]
    t2 = pivot(t2_rows, ["method", "split", "ts_setting"])
    keep2 = ["method", "split", "ts_setting"] + \
        [c for m in T2_METRICS for c in (m, f"{m}__std", f"{m}__n_seeds")] + ["n"]
    write_csv(out_dir / "T2_calibration.csv", [{k: r.get(k) for k in keep2} for r in t2],
              keep2, base_cmd)
    log(f"✓ T2_calibration.csv（{len(t2)} 行）")

    # ---------- T3 选择性预测 ----------
    t3_rows = [r for r in rows if r.get("metric") in T3_METRICS]
    t3 = pivot(t3_rows, ["method", "split", "ts_setting"])
    keep3 = ["method", "split", "ts_setting"] + \
        [c for m in T3_METRICS for c in (m, f"{m}__std")] + ["n"]
    write_csv(out_dir / "T3_selective.csv", [{k: r.get(k) for k in keep3} for r in t3],
              keep3, base_cmd)
    log(f"✓ T3_selective.csv（{len(t3)} 行）")

    # ---------- T6 OOD ----------
    t6_rows = [r for r in rows if r.get("subset") == "ood_vs_in6"
               and r.get("metric") in T6_METRICS]
    t6 = pivot(t6_rows, ["method", "split", "ts_setting"])
    keep6 = ["method", "split", "ts_setting"] + \
        [c for m in T6_METRICS for c in (m, f"{m}__std", f"{m}__n_seeds")] + ["n"]
    write_csv(out_dir / "T6_ood.csv", [{k: r.get(k) for k in keep6} for r in t6], keep6,
              base_cmd)
    log(f"✓ T6_ood.csv（{len(t6)} 行；按 docs\\07 §8.1 仅 tgt_test 口径有意义）")

    # ---------- T7 跨域对照（E1） ----------
    # ⚠️ E1 **不能**做配对检验：src_test 与 tgt_test 是**不同样本集**，
    # 配对 bootstrap 的前提（同一样本索引同时作用于 A、B）不成立。
    # `analysis.stats` 会以"两侧标签序列不同"正确拒绝这类 spec。
    # 因此 E1 只能做**非配对描述**：两域各自的均值 ± 跨种子标准差 + 差值。
    e1_rows: list[dict] = []
    for method in methods:
        for ts in ts_filter:
            by_split: dict[str, dict[str, float]] = {}
            for sp in ("src_test", "tgt_test"):
                vals: dict[str, list[float]] = {}
                for r in rows:
                    if (r.get("method") == method and r.get("split") == sp
                            and r.get("ts_setting") == ts and r.get("subset") == "in6"):
                        v = _num(r.get("value"))
                        m = r.get("metric")
                        if m is not None and v is not None:
                            vals.setdefault(m, []).append(v)
                by_split[sp] = {m: sum(vs) / len(vs) for m, vs in vals.items() if vs}
            if not by_split["src_test"] or not by_split["tgt_test"]:
                continue
            for metric in sorted(set(by_split["src_test"]) & set(by_split["tgt_test"])):
                a = by_split["src_test"][metric]
                b = by_split["tgt_test"][metric]
                e1_rows.append({
                    "method": method, "ts_setting": ts, "metric": metric,
                    "src_test_value": a, "tgt_test_value": b,
                    "gap_tgt_minus_src": b - a,
                    "abs_gap": abs(b - a),
                    "rel_gap_pct": (100.0 * (b - a) / a) if a else None,
                    "test": "非配对描述（两域样本集不同，禁止配对 bootstrap）",
                })
    keep7 = ["method", "ts_setting", "metric", "src_test_value", "tgt_test_value",
             "gap_tgt_minus_src", "abs_gap", "rel_gap_pct", "test"]
    write_csv(out_dir / "T7_crossdomain_gap.csv",
              [{k: r.get(k) for k in keep7} for r in e1_rows], keep7, base_cmd)
    log(f"✓ T7_crossdomain_gap.csv（{len(e1_rows)} 行；E1 非配对描述）")

    # ---------- SUMMARY.json ----------
    summary = {
        "schema_version": "1.0.0",
        "generated_at": stamp,
        "command": base_cmd,
        "inputs": {"metrics_dir": str(metrics_dir),
                   "n_files": len(list(metrics_dir.glob("*.json"))),
                   "n_rows_raw": len(all_rows), "n_rows_used": len(rows)},
        "filter": {"methods": methods, "seeds": seeds, "splits": splits, "ts": ts_filter},
        "coverage": cov,
        "families": per_family_summary(rows),
        "warnings": warnings,
        "notes": [
            "本工具只聚合不重算；指标唯一计算入口是 analysis.metrics。",
            "value=null 不参与均值；均值列无定义时留空（docs\\07 §14.1 禁止写 0）。",
            "显著性判定（配对 bootstrap、CI 是否跨 0）由 analysis.stats 负责，见 configs/stats/*.yaml。",
            "OOD 拒识的 ID 侧固定 tgt_test（docs\\07 §8.1）；src_test 口径无 OOD 指标。",
        ],
        "_table": True,
    }
    (out_dir / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("✓ SUMMARY.json")

    # ---------- INDEX.md ----------
    md = [f"# 结果表索引（自动生成 {stamp}）", "",
          f"- 生成命令：`{base_cmd}`",
          f"- 输入：`{metrics_dir}`（{summary['inputs']['n_files']} 个文件，"
          f"读入 {len(all_rows)} 行，使用 {len(rows)} 行）",
          f"- 覆盖度（全部 ts）：**{cov['present']}/{cov['expected']}**（{cov['ratio']}）",
          f"- 必报口径 `ts=none`：**{cov['required_present']}/{cov['required_expected']}**"
          + ("　✅ 齐全" if cov["required_complete"]
             else f"　⚠️ 缺 {cov['n_missing_required']} 个"),          f"- 实际见到：method={cov['methods_seen']}，seed={cov['seeds_seen']}", "",
          "| 表 | 行数 | 内容 |", "| --- | --- | --- |",
          f"| `METRICS_LONG.csv` | {len(long_records)} | 全量长表，机器可读，"
          "每行 = (method, seed, split, ts, subset, metric) |",
          f"| `T1_main.csv` | {len(t1)} | 主结果：精度与校准（跨域退化） |",
          f"| `T2_calibration.csv` | {len(t2)} | 校准指标 × 三种 ts_setting |",
          f"| `T3_selective.csv` | {len(t3)} | 选择性预测：AURC 与工作点 |",
          f"| `T6_ood.csv` | {len(t6)} | OOD 拒识（仅 tgt_test 口径） |",
          f"| `T7_crossdomain_gap.csv` | {len(e1_rows)} | E1 跨域对照（**非配对**：两域样本集不同） |",
          "", "## 覆盖度体检", ""]
    if cov["n_missing_required"]:
        md.append(f"⚠️ `ts=none` 缺 {cov['n_missing_required']} 个组合，前 20 个：")
        md.append("")
        md.append("| method | seed | split | ts |")
        md.append("| --- | --- | --- | --- |")
        for m in cov["missing_required"][:20]:
            md.append(f"| {m['method']} | {m['seed']} | {m['split']} | {m['ts_setting']} |")
    else:
        md.append("✅ 必报口径 `ts=none` 全部齐全。")
    if cov["n_missing"]:
        md += ["", f"（另有 {cov['n_missing']} 个含 `src`/`tgt_oracle` 的组合缺失——"
                   "跑过 M06 温度拟合后才会出现，属预期。）"]
    md += ["", "## 表族覆盖", "",
           "| 方法 \\| split \\| ts | 指标数 | 最大 n | subset |",
           "| --- | --- | --- | --- |"]
    for k, v in summary["families"].items():
        md.append(f"| `{k}` | {v['n_metrics']} | {v['max_n']} | {', '.join(v['subsets'])} |")
    if warnings:
        md += ["", "## 警告", ""] + [f"- {w}" for w in warnings]
    (out_dir / "INDEX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("✓ INDEX.md")
    log("")
    log(f"完成。表格在 {out_dir}/")
    if cov["n_missing"]:
        log(f"提示：仍有 {cov['n_missing']} 个 (method, seed, split, ts) 组合缺数据"
            f"——正式实验跑满 3 seeds × 3 方法后应为 0。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
