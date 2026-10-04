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

    # ---- 1. 校验产物 ----
    log("[1/4] 产物完整性校验")
    vargs = [py, "-X", "utf8", "-m", "tools.verify_artifacts"]
    if args.allow_partial:
        vargs.append("--allow-partial")
    rc = run(vargs, "verify", args.dry_run)
    if rc != 0 and not args.allow_partial:
        fails.append("verify")
        log("")
        log("  ⚠️ 校验未通过。若矩阵尚未跑满，请先跑完 45 个产物；")
        log("     开发期可用 --allow-partial 强行继续。")
        log("  已中止，避免用不完整的产物出论文素材。")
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
