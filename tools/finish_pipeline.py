# 收尾：校验 -> 清玩具标记 -> 重出全部论文素材
#
# 幂等：可重复执行。每一步失败都会明确报告，但不会中断后续（便于一次看到全部问题）。
#
# 用法：
#   python -m tools.finish_pipeline            # 完整收尾
#   python -m tools.finish_pipeline --dry-run  # 只看要做什么
#   python -m tools.finish_pipeline --allow-partial  # 矩阵没跑满也继续（开发期）
#
# 为什么单独做一个脚本而不是让用户手动敲 5 条命令：
#   这 5 步有**顺序依赖**且容易漏：
#     - 必须先校验，否则拿陈旧/缺失的产物出表出图
#     - 玩具尺度标记必须在校验之后、出素材之前清掉（E8 会拦）
#     - 素材（表格/统计/图）必须在产物稳定后一次重出，否则图与表来自不同批次
#   漏掉任何一步的后果都是"看起来成功了，但素材不可引用"。

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

STEPS = ["verify", "clear-toy-flag", "make-all", "verify-final"]


def log(msg: str = "") -> None:
    print(msg, flush=True)


def _stale_metric_runs(root: Path, allow_partial: bool) -> list[str]:
    """找出"指标文件早于对应 .npz"的 run_id（与 verify_artifacts 的 E9 同判据）。

    只返回指标**已存在**但陈旧的 run；从未算过指标的 run 由 M07 阶段负责，
    不在这里补（避免把"没跑过指标"误当成"指标陈旧"）。
    """
    runs_dir = root / "artifacts" / "runs"
    metrics_dir = root / "artifacts" / "metrics"
    out: list[str] = []
    if not metrics_dir.is_dir():
        return out
    for f in sorted(metrics_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rid = d.get("run_id")
        if not rid:
            continue
        npz = runs_dir / f"{rid}.npz"
        if npz.is_file() and f.stat().st_mtime < npz.stat().st_mtime - 1.0:
            out.append(rid)
    return out


def run(cmd: list[str], label: str, dry: bool) -> int:
    log(f"  $ {' '.join(cmd)}")
    if dry:
        log(f"  [{label}] dry-run 跳过")
        return 0
    r = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]))
    log(f"  [{label}] 退出码 {r.returncode}")
    return r.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="收尾：校验→清标记→重出素材")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="矩阵未跑满也继续（开发期）；正式收尾不要加")
    ap.add_argument("--skip-stats", action="store_true",
                    help="跳过统计 spec 批量执行（216 个 E3 spec 较慢）")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    flag = root / "artifacts" / "RESULTS_STATUS.json"

    log("=" * 78)
    log("收尾流程：校验 → 清玩具标记 → 重出全部论文素材")
    log("=" * 78)

    fails: list[str] = []

    # ---- 0. 自动重算陈旧指标 ----
    # 为什么放在最前：导出阶段会**覆盖同名 .npz**，而旧指标文件留在原地 —— 聚合表于是
    # 混入"旧指标 + 新产物"。实测踩到：msp/tgt_test 显示 0.131 而实际是 0.422；
    # 本次收尾又出现 `25d7e8fa2e30-s0` 的指标落后产物 1574s。
    # 与其让人照着提示手敲，不如在这里直接重算（幂等：只重算确实陈旧的）。
    log("[0/4] 陈旧指标自动重算")
    stale = _stale_metric_runs(root, args.allow_partial)
    if not stale:
        log("  无陈旧指标")
    else:
        log(f"  发现 {len(stale)} 个：{stale}")
        for rid in stale:
            run([py, "-X", "utf8", "-m", "analysis.metrics", "--run-id", rid,
                 "--index", "artifacts/runs/index.csv", "--out", "artifacts/metrics"],
                f"recompute {rid}", args.dry_run)
    log("")

    # ---- 1. 校验产物 ----
    # ⚠️ 这里**必须**加 `--allow-partial`：本步骤跑在"清玩具标记"之前，而 E8 会因为
    # 标记还在而必然失败。若不加，就会出现**循环依赖**——校验不过 → 提前退出 →
    # 永远走不到第 2 步清标记 → 下次还是不过。实测踩到过（2026-10-05）。
    # `--allow-partial` 只放行 E1（矩阵不全）与 E8（玩具标记），
    # **E4/E5/E9 等真正的数据完整性问题仍会导致失败并中止**，这正是我们要的。
    log("[1/4] 产物完整性校验（放行 E1/E8，其余必须通过）")
    vargs = [py, "-X", "utf8", "-m", "tools.verify_artifacts", "--allow-partial"]
    rc = run(vargs, "verify", args.dry_run)
    if rc != 0:
        fails.append("verify")
        log("")
        log("  ⚠️ 校验未通过（且不是 E1/E8 这类可放行项）。")
        log("  已中止，避免用不完整或不可引用的产物出论文素材。")
        log("  诊断：python -m tools.verify_artifacts  （看具体哪几项 ❌）")
        return 1

    # ---- 2. 清玩具尺度标记 ----
    log("")
    log("[2/4] 清除玩具尺度标记")
    if not flag.is_file():
        log(f"  {flag.name} 不存在（已是干净状态）")
    elif args.dry_run:
        log(f"  [dry-run] 会删除 {flag}")
    else:
        try:
            d = json.loads(flag.read_text(encoding="utf-8"))
            log(f"  当前 status={d.get('status')!r} → 删除")
        except (OSError, ValueError):
            log("  无法解析，仍按玩具标记处理并删除")
        flag.unlink()
        log(f"  已删除 {flag}")

    # ---- 3. 重出素材 ----
    log("")
    log("[3/4] 重出全部论文素材（索引→表格→统计→图表）")
    margs = [py, "-X", "utf8", "-m", "tools.make_all"]
    if args.skip_stats:
        margs += ["--skip", "stats"]
    rc = run(margs, "make-all", args.dry_run)
    if rc != 0:
        fails.append("make-all")

    # ---- 4. 复校 ----
    log("")
    log("[4/4] 复校（此时玩具标记已清，E8 应通过）")
    vargs2 = [py, "-X", "utf8", "-m", "tools.verify_artifacts", "--json",
              "artifacts/tables/verify_report.json"]
    if args.allow_partial:
        vargs2.append("--allow-partial")
    rc = run(vargs2, "verify-final", args.dry_run)
    if rc != 0:
        fails.append("verify-final")

    log("")
    log("=" * 78)
    if fails:
        log(f"收尾结束，但有步骤失败：{fails}")
        return 1
    log("收尾完成：产物齐备、标记已清、素材已重出。")
    log("下一步（人）：检查 artifacts/tables/INDEX.md 与 figures/manifest.csv，")
    log("             然后按 docs/23 的结果章骨架填数、按 docs/10 核对图表清单。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
