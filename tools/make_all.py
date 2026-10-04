"""一条命令跑完"结果产出"后三步：表格 → 统计 → 图表。

对应 `docs\\22` 的 ⑤⑥⑦，是**实验跑完后唯一的入口**：

    ⑤ tools/aggregate_results.py   metrics/*.json      → artifacts/tables/T1–T6 + 覆盖度体检
    ⑥ tools/make_stats_specs.py    （生成 E2/E3 spec）
       tools/run_stats_specs.py    configs/stats/*.yaml → artifacts/stats/*.json + T4
    ⑦ tools/make_figures.py        runs + metrics       → artifacts/figures/F1–F7 + manifest.csv

为什么要有它
------------
论文写作前需要反复重跑这三步（改了产物就要重出表和图）。分开跑容易漏掉某一步、
或忘记先重建索引，导致"表是新的、图是旧的"这种最难查的不一致。

设计决定
--------
- **每步失败不中断后续步骤**，但最终退出码非 0（并列出失败步骤）——
  因为"图出不来"不应该阻止"表先出来"，反之亦然。
- 默认先跑 `--rebuild-index`（产物索引是所有后续步骤的共同前提）。
- 每步都打印**耗时**，便于判断瓶颈。

用法
----
    python tools/make_all.py                       # 重建索引 + 表格 + 统计 + 图表
    python tools/make_all.py --skip stats          # 跳过某一步
    python tools/make_all.py --only tables,figures
    python tools/make_all.py --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["index", "tables", "specs", "stats", "figures"]


def log(msg: str) -> None:
    print(msg, flush=True)


def _stale_metrics(runs_dir: Path, metrics_dir: Path) -> list[tuple[str, float]]:
    """返回 [(run_id, 落后秒数), ...]，即指标文件 mtime 早于对应 .npz 的那些 run。

    与 `tools/verify_artifacts.py` 的 E9 检查同一判据；放在这里是为了**动手前**就拦住，
    而不是等出完表再发现数字是旧的。
    """
    import json as _json
    out: list[tuple[str, float]] = []
    if not metrics_dir.is_dir():
        return out
    for f in sorted(metrics_dir.glob("*.json")):
        try:
            d = _json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rid = d.get("run_id")
        if not rid:
            continue
        npz = Path(runs_dir) / f"{rid}.npz"
        if not npz.is_file():
            continue
        lag = npz.stat().st_mtime - f.stat().st_mtime
        if lag > 1.0:
            out.append((f"{rid}__{d.get('ts_setting', 'none')}", lag))
    return out


def run(cmd: list[str], label: str, dry: bool) -> tuple[bool, float, str]:
    log(f"  $ {' '.join(cmd)}")
    if dry:
        return True, 0.0, ""
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        return False, dt, "\n".join(tail)
    return True, dt, ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="一条命令跑完 表格→统计→图表")
    ap.add_argument("--only", default=None, help=f"只跑这些步骤（逗号分隔，取值 {STEPS}）")
    ap.add_argument("--skip", default=None, help="跳过这些步骤")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--methods", default="msp,mcd,ens")
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--metrics-dir", default="artifacts/metrics")
    ap.add_argument("--tables-dir", default="artifacts/tables")
    ap.add_argument("--figures-dir", default="artifacts/figures")
    ap.add_argument("--stats-dir", default="artifacts/stats")
    ap.add_argument("--spec-dir", default="configs/stats")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    only = {s.strip() for s in args.only.split(",")} if args.only else set(STEPS)
    skip = {s.strip() for s in args.skip.split(",")} if args.skip else set()
    todo = [s for s in STEPS if s in only and s not in skip]
    bad = (only | skip) - set(STEPS)
    if bad:
        log(f"ERROR: 非法步骤 {sorted(bad)}（可选 {STEPS}）")
        return 2

    py = sys.executable
    log("=" * 78)
    log("结果产出总入口：表格 → 统计 → 图表")
    log("=" * 78)
    log(f"  步骤   : {todo}")
    log(f"  种子   : {args.seeds}   方法: {args.methods}")
    log(f"  产物源 : {args.runs_dir} / {args.metrics_dir}")
    log(f"  输出   : {args.tables_dir} / {args.stats_dir} / {args.figures_dir}")
    log("")

    plans: dict[str, list[str]] = {
        "index": [py, "-m", "tools.run_pipeline", "--rebuild-index", "--runs-dir",
                  args.runs_dir],
        "tables": [py, "-m", "tools.aggregate_results", "--metrics-dir", args.metrics_dir,
                   "--out", args.tables_dir, "--methods", args.methods, "--seeds", args.seeds],
        "specs": [py, "-m", "tools.make_stats_specs", "--seeds", args.seeds, "--out",
                  args.spec_dir],
        "stats": [py, "-m", "tools.run_stats_specs", "--spec-dir", args.spec_dir,
                  "--out", args.stats_dir, "--tables-dir", args.tables_dir],
        "figures": [py, "-m", "tools.make_figures", "--seeds", args.seeds,
                    "--methods", args.methods, "--runs-dir", args.runs_dir,
                    "--metrics-dir", args.metrics_dir, "--figures-dir", args.figures_dir,
                    "--manifest", f"{args.figures_dir}/manifest.csv"],
    }

    failed: list[str] = []

    # ---------------- 预检：陈旧指标 ----------------
    # 为什么必须先查：`run_id` 只由 config_hash+seed 决定，**重训会覆盖同名 .npz**，
    # 而旧指标文件仍在原地 —— 于是聚合表会混入"旧指标 + 新产物"的数字。
    # 实测踩到过：mcd 的 tgt_test 显示 0.131，重算后实际是 0.422。
    stale = _stale_metrics(Path(args.runs_dir), Path(args.metrics_dir))
    if stale:
        log("[预检] ⚠️ 发现陈旧指标（指标文件早于对应产物），tables/figures 会混入旧数字：")
        for s in stale[:6]:
            log(f"    - {s[0]}（落后 {s[1]:.0f}s）")
        if len(stale) > 6:
            log(f"    …（其余 {len(stale) - 6} 个）")
        log("  重算示例命令：")
        for rid, _ in stale[:4]:
            log(f"    {py} -m analysis.metrics --run-id {rid} "
                f"--index {args.runs_dir}/index.csv --out {args.metrics_dir}")
        log("  完整清单：python -m tools.verify_artifacts（检查 E9）")
        log("")

    for step in todo:
        log(f"[{step}]")
        ok, dt, err = run(plans[step], step, args.dry_run)
        if ok:
            log(f"  ✓ {step}（{dt:.1f}s）")
        else:
            log(f"  ✗ {step} 失败（{dt:.1f}s）")
            for line in err.splitlines():
                log(f"    | {line}")
            failed.append(step)
        log("")

    log("=" * 78)
    if args.dry_run:
        log("DRY-RUN 结束。")
        return 0
    if failed:
        log(f"完成，但 {len(failed)} 个步骤失败：{failed}")
        log("提示：先看失败步骤的报错；「缺产物」类失败在正式跑满 45 个 .npz 后会消失。")
        return 1
    log("全部成功。论文素材位置：")
    log(f"  表格  {args.tables_dir}/（T1–T6 + METRICS_LONG + SUMMARY + INDEX.md）")
    log(f"  统计  {args.stats_dir}/（逐条 verdict）+ {args.tables_dir}/T4_stats_specs.csv")
    log(f"  图表  {args.figures_dir}/（F1–F7 的 .png/.pdf + manifest.csv）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
