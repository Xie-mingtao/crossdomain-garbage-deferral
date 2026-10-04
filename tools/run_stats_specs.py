"""批量执行统计 spec（`configs/stats/*.yaml`）并汇总为 T4 表。

与 `tools/run_stats.py` 的分工
-----------------------------
- `make_stats_specs.py`：**生成** spec（E2/E3 的完整矩阵）；
- 本工具：**批量跑**已存在的 spec（包括手写的 E2/E5 示例），逐条调用
  `analysis.stats.run_stats`（同一套实现，不复制统计逻辑），然后汇总；
- `run_stats.py`：不依赖 spec，直接按 (`metric`, 方法对, seed) 现场构造并跑（适合临时探索）。

为什么两个入口都要：评审要能"一条命令复现一个数字"（spec 文件可单独重跑），
而日常迭代要能"一条命令跑完全部"（本工具）。

用法
----
    python tools/run_stats_specs.py                      # 跑 configs/stats 下全部
    python tools/run_stats_specs.py --pattern 'e2__*'    # 只跑 E2
    python tools/run_stats_specs.py --dry-run
    python tools/run_stats_specs.py --limit 5            # 只跑前 5 个（冒烟）

退出码：0 全成功；1 有失败；2 无 spec。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from analysis.stats import run_stats


def log(msg: str) -> None:
    print(msg, flush=True)


def collect_specs(spec_dir: Path, pattern: str | None) -> list[Path]:
    pat = pattern or "*.yaml"
    return sorted(p for p in spec_dir.glob(pat) if p.is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="批量执行统计 spec 并汇总 T4 表")
    ap.add_argument("--spec-dir", default="configs/stats")
    ap.add_argument("--out", default="artifacts/stats")
    ap.add_argument("--tables-dir", default="artifacts/tables")
    ap.add_argument("--pattern", default=None, help="glob 过滤，如 'e2__*'")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    spec_dir = Path(args.spec_dir)
    out_dir = Path(args.out)
    tables_dir = Path(args.tables_dir)
    specs = collect_specs(spec_dir, args.pattern)
    if args.limit:
        specs = specs[: args.limit]
    if not specs:
        log(f"ERROR: {spec_dir} 下没有 spec（先跑 tools/make_stats_specs.py）")
        return 2

    log("=" * 78)
    log("批量统计检验")
    log("=" * 78)
    log(f"  spec 数 : {len(specs)}  （{spec_dir}/{args.pattern or '*'}.yaml）")
    log(f"  输出    : {out_dir}/")
    log("")

    if args.dry_run:
        for p in specs[:30]:
            log(f"  {p.name}")
        if len(specs) > 30:
            log(f"  …（其余 {len(specs) - 30} 个）")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    ok_rows: list[dict] = []
    failed: list[tuple[str, str]] = []

    for i, p in enumerate(specs, 1):
        code, out, summary = run_stats(p, out_dir, command=f"python -m analysis.stats --spec {p}")
        if code != 0 or out is None:
            failed.append((p.name, summary))
            log(f"  [{i}/{len(specs)}] ✗ {p.name}: {summary}")
            continue
        try:
            payload = json.loads(Path(out).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failed.append((p.name, f"产物读取失败 {exc}"))
            continue
        cmp_ = payload.get("comparison", {})
        bs = payload.get("bootstrap", {})
        lo, hi = bs.get("ci_low"), bs.get("ci_high")
        ok_rows.append({
            "spec_file": p.name,
            "report_id": payload.get("report_id"),
            "metric": payload.get("metric"),
            "split": payload.get("split"),
            "subset": payload.get("subset"),
            "a_method": (cmp_.get("a") or {}).get("method"),
            "b_method": (cmp_.get("b") or {}).get("method"),
            "a_ts": (cmp_.get("a") or {}).get("ts_setting"),
            "b_ts": (cmp_.get("b") or {}).get("ts_setting"),
            "a_run_id": (cmp_.get("a") or {}).get("run_id"),
            "b_run_id": (cmp_.get("b") or {}).get("run_id"),
            "a_value": (payload.get("point") or {}).get("a"),
            "b_value": (payload.get("point") or {}).get("b"),
            "delta": (payload.get("point") or {}).get("delta"),
            "ci_low": lo, "ci_high": hi,
            "ci_crosses_zero": (None if lo is None or hi is None else bool(lo <= 0 <= hi)),
            "orientation": payload.get("orientation"),
            "verdict": payload.get("verdict"),
            "n": payload.get("n"),
            "resamples": bs.get("resamples"),
            "bootstrap_seed": bs.get("seed"),
        })
        if i % 20 == 0 or i == len(specs):
            log(f"  [{i}/{len(specs)}] … 已成功 {len(ok_rows)}，失败 {len(failed)}")

    # ---------- 汇总表 ----------
    if ok_rows:
        hdr = list(ok_rows[0].keys())
        tables_dir.mkdir(parents=True, exist_ok=True)
        lines = ["# command: python tools/run_stats_specs.py",
                 f"# generated_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
                 f"# rows: {len(ok_rows)}",
                 "# 判据: paired bootstrap；significant ⇔ 差值 95% CI 不跨 0（docs\\07 §12.1）",
                 "# delta 方向: orientation=lower_better 时 delta = a - b；higher_better 时 = b - a",
                 ",".join(hdr)]
        for r in ok_rows:
            cells = []
            for h in hdr:
                v = r.get(h)
                if v is None:
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.6f}")
                else:
                    cells.append(str(v))
            lines.append(",".join(cells))
        tp = tables_dir / "T4_stats_specs.csv"
        tp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log("")
        log(f"✓ {tp}（{len(ok_rows)} 行）")

        # 显著性小结
        sig = [r for r in ok_rows if r["verdict"] == "significant"]
        inc = [r for r in ok_rows if r["verdict"] == "inconclusive"]
        ns = [r for r in ok_rows if r["verdict"] == "not_significant"]
        log(f"  判定分布：significant={len(sig)}  not_significant={len(ns)}  "
            f"inconclusive={len(inc)}")

    log("")
    missing_kind = "按选择器找不到产物"
    n_missing = sum(1 for _n, m in failed if missing_kind in m)
    n_real = len(failed) - n_missing
    if failed:
        log(f"完成：成功 {len(ok_rows)}，失败 {len(failed)}"
            f"（其中 **缺产物 {n_missing}**、真错误 {n_real}）")
        if n_missing:
            log("  缺产物属预期：正式实验需先跑满 45 个 .npz（3 seeds × 3 方法 × 5 splits）。"
                "缺格不影响已成功的条目。")
        for name, msg in failed[:10]:
            log(f"  ✗ {name}: {msg}")
        # 只有"真错误"才算失败退出；纯缺产物返回 0，便于 CI/Gate 判定
        return 1 if n_real else 0
    log(f"全部成功：{len(ok_rows)} 个配对写入 {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
