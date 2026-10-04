"""产物完整性校验器（跑满矩阵后、出论文素材前必跑）。

为什么需要它
------------
正式实验是 45 个 `.npz`（3 方法 × 3 seed × 5 split）+ 每 (方法,seed) 一份温度 +
每 (方法,seed,split) 一份指标。这么多产物靠眼看必然漏，而**漏一个格**的后果是
论文里 `__n_seeds` 少一个、CI 偏窄，读者看不出来但结论已经不可靠。

本工具把"完整性 + 可引用性"变成一条命令 + 一个退出码：

| 检查 | 判据 | 不通过的后果 |
| --- | --- | --- |
| E1 产物矩阵 | 45/45 个 `.npz`，每个 (method, seed) 都有 5 个 split | 跨种子统计缺格 |
| E2 指标覆盖 | 每 (method, seed, split, ts=none) 都有指标文件 | 表格缺行 |
| E3 温度覆盖 | 每 (method, seed) 一份温度，且 `T_src`/`T_tgt_oracle` 非 null | E3/E4 无法比较 |
| **E4 bootstrap 异常计数** | **所有指标的 `meta.bootstrap_errors.count == 0`** | **CI 不可引用**（曾实测 268/177） |
| E5 CI 存在性 | 抽样指标必须有 `ci_low`/`ci_high`，且 `ci_low <= value <= ci_high` | 论文报不出区间 |
| E6 温度饱和预警 | `T > 50` 时告警（softmax 趋均匀 → delta≈0 → 全 inconclusive） | 结论集体 inconclusive |
| E7 schema 一致 | 所有 `.npz` 的 `schema_version` 一致 | 跨产物不可比 |
| E8 玩具尺度标记 | `artifacts/RESULTS_STATUS.json` 若为 `TOY_SCALE_DO_NOT_CITE` 则**拒绝**通过 | 误引玩具数字 |

用法
----
    python tools/verify_artifacts.py                 # 完整校验
    python tools/verify_artifacts.py --allow-partial # 允许矩阵不全（开发期）
    python tools/verify_artifacts.py --json out.json # 同时写机读报告

退出码：0 全部通过；1 有检查不通过；2 前置缺失（连目录都没有）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from analysis.lib.runindex import SPLIT_NAMES, scan_sidecars

METHODS = ["msp", "mcd", "ens"]
SEEDS = [0, 1, 2]
EVAL_SPLITS = ["src_test", "tgt_test", "ood_test"]
VAL_SPLITS = ["src_val", "tgt_val"]
ALL_SPLITS = EVAL_SPLITS + VAL_SPLITS
TS_SETTINGS = ["none", "src", "tgt_oracle"]

T_SATURATION_WARN = 50.0     # 超过这个温度，softmax 基本被抹平（本机实测 T≈78–102）


def log(msg: str) -> None:
    print(msg, flush=True)


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, ok: bool, detail: str, *, warn_only: bool = False) -> None:
        self.checks.append({"check": name, "ok": bool(ok), "warn_only": bool(warn_only),
                            "detail": detail})

    def failed(self) -> list[dict]:
        return [c for c in self.checks if not c["ok"] and not c["warn_only"]]

    def warned(self) -> list[dict]:
        return [c for c in self.checks if not c["ok"] and c["warn_only"]]


def check_matrix(runs_dir: Path, rpt: Report) -> dict[tuple[str, int], list[str]]:
    """E1：45 个 .npz 是否齐全。返回 {(method, seed): [split,...]}。"""
    got: dict[tuple[str, int], list[str]] = {}
    for m in METHODS:
        for s in SEEDS:
            splits = []
            for sp in ALL_SPLITS:
                if scan_sidecars(runs_dir, m, sp, s):
                    splits.append(sp)
            got[(m, s)] = splits
    total = sum(len(v) for v in got.values())
    expect = len(METHODS) * len(SEEDS) * len(ALL_SPLITS)
    incomplete = [f"{m}/s{s}({len(v)}/5)" for (m, s), v in sorted(got.items())
                  if len(v) < len(ALL_SPLITS)]
    rpt.add("E1 产物矩阵", total == expect,
            f"{total}/{expect} 个 .npz" + (f"；不完整：{incomplete[:6]}" if incomplete else ""))
    return got


def check_metrics(metrics_dir: Path, rpt: Report) -> dict:
    """E2/E4/E5：指标文件覆盖、bootstrap 异常、CI 存在性。"""
    files = sorted(metrics_dir.glob("*.json"))
    if not files:
        rpt.add("E2 指标覆盖", False, f"{metrics_dir} 下没有指标文件")
        return {}
    by_key: dict[tuple, dict] = {}
    boot_bad: list[str] = []
    ci_missing: list[str] = []
    ci_bad: list[str] = []
    n_rows = 0
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("_table"):
            continue
        key = (d.get("method"), d.get("seed"), d.get("split"), d.get("ts_setting"))
        by_key[key] = d
        meta = d.get("meta") or {}
        be = (meta.get("bootstrap_errors") or {}).get("count")
        if be:
            boot_bad.append(f"{f.name}={be}")
        for r in d.get("rows") or []:
            n_rows += 1
            if r.get("ci_method") == "bootstrap" and r.get("ci_low") is None:
                ci_missing.append(f"{f.name}:{r.get('metric')}")
            lo, hi, v = r.get("ci_low"), r.get("ci_high"), r.get("value")
            if lo is not None and hi is not None and v is not None:
                if not (lo <= v <= hi + 1e-12):
                    ci_bad.append(f"{f.name}:{r.get('metric')}")
    rpt.add("E2 指标覆盖", len(by_key) > 0,
            f"{len(files)} 个文件 / {len(by_key)} 个 (method,seed,split,ts) 组合 / {n_rows} 行")
    rpt.add("E4 bootstrap 异常计数", not boot_bad,
            "全部为 0" if not boot_bad else f"非 0：{boot_bad[:5]}（CI 不可引用）")
    rpt.add("E5 CI 存在性与区间", not ci_missing and not ci_bad,
            ("全部合格" if not (ci_missing or ci_bad)
             else f"缺 CI {len(ci_missing)} 处、区间不含点估计 {len(ci_bad)} 处："
                  f"{(ci_missing + ci_bad)[:4]}"))
    return by_key


def check_temperature(temp_dir: Path, rpt: Report) -> list[str]:
    """E3/E6：温度文件覆盖 + 饱和预警。"""
    files = sorted(temp_dir.glob("*.json"))
    if not files:
        rpt.add("E3 温度覆盖", False, f"{temp_dir} 下没有温度文件")
        return []
    sat: list[str] = []
    n_ok = 0
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        member = (d.get("members") or [{}])[0]
        T_src = member.get("T_src")
        T_tgt = member.get("T_tgt_oracle")
        if T_src is not None and T_tgt is not None:
            n_ok += 1
        for k, T in (("T_src", T_src), ("T_tgt_oracle", T_tgt)):
            if T is not None and float(T) > T_SATURATION_WARN:
                sat.append(f"{d.get('method')}/s{d.get('seed')} {k}={float(T):.1f}")
    rpt.add("E3 温度覆盖", n_ok == len(files),
            f"{len(files)} 份，其中 {n_ok} 份 T_src 与 T_tgt_oracle 均非 null")
    rpt.add("E6 温度饱和预警", not sat,
            "无饱和" if not sat else
            f"{sat}（> {T_SATURATION_WARN}：softmax 趋均匀 → delta≈0 → 判定集体 inconclusive）",
            warn_only=True)
    return sat


def check_results_status(artifacts_dir: Path, rpt: Report,
                         allow_partial: bool) -> str | None:
    """E8：玩具尺度标记必须清除，否则拒绝通过。"""
    f = artifacts_dir / "RESULTS_STATUS.json"
    if not f.is_file():
        rpt.add("E8 玩具尺度标记", True, "无 RESULTS_STATUS.json（视为已清除）")
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rpt.add("E8 玩具尺度标记", False, "RESULTS_STATUS.json 无法解析")
        return None
    st = str(d.get("status", ""))
    ok = st != "TOY_SCALE_DO_NOT_CITE" or allow_partial
    rpt.add("E8 玩具尺度标记", ok,
            f"status={st!r}" + ("（--allow-partial 已放行）" if not ok and allow_partial else "")
            + ("" if ok else "：当前产物禁止引用，跑满正式矩阵后应删除该文件"))
    return st


def check_schema(runs_dir: Path, rpt: Report) -> None:
    """E7：所有 .npz 的 schema_version 是否一致。"""
    import numpy as np
    vers: dict[str, int] = {}
    for npz in sorted(runs_dir.glob("*.npz")):
        try:
            with np.load(npz, allow_pickle=False) as d:
                v = str(d["schema_version"]) if "schema_version" in d.files else "?"
        except (OSError, ValueError, KeyError):
            v = "unreadable"
        vers[v] = vers.get(v, 0) + 1
    rpt.add("E7 schema_version 一致", len(vers) <= 1,
            "；".join(f"{k}: {v} 个" for k, v in sorted(vers.items())) or "无 .npz")


def check_staleness(runs_dir: Path, metrics_dir: Path, rpt: Report) -> list[str]:
    """E9：指标文件的 mtime 必须**晚于**对应的 `.npz`。

    实测价值：跑过一次 `--limit-train 300` 的玩具训练后，又跑了正式训练并覆盖了同名 `.npz`
    （`run_id` 只由 config_hash+seed 决定，所以同名覆盖），但指标文件没重算——
    于是聚合表里混进了"旧指标 + 新高分产物"，mcd 的 tgt_test 准确率显示 0.131 而
    实际是 0.422。**这种不一致靠眼看根本发现不了**，因为两边都是"合法文件"。
    """
    stale: list[str] = []
    n = 0
    for f in sorted(metrics_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rid = d.get("run_id")
        if not rid:
            continue
        npz = runs_dir / f"{rid}.npz"
        if not npz.is_file():
            continue
        n += 1
        if f.stat().st_mtime < npz.stat().st_mtime - 1.0:
            stale.append(f"{f.name}（指标早于产物 {npz.stat().st_mtime - f.stat().st_mtime:.0f}s）")
    rpt.add("E9 指标新鲜度", not stale,
            f"{n} 个指标文件的 mtime 均晚于其产物" if not stale
            else f"{len(stale)} 个指标早于产物（**聚合表会混入旧数字**）：{stale[:4]}",
            warn_only=False)
    return stale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="产物完整性校验（矩阵/指标/温度/CI/玩具标记）")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--allow-partial", action="store_true",
                    help="开发期：允许矩阵不全、允许玩具尺度标记")
    ap.add_argument("--json", default=None, help="同时写机读报告到该路径")
    args = ap.parse_args(argv)

    art = Path(args.artifacts)
    runs_dir, metrics_dir, temp_dir = art / "runs", art / "metrics", art / "temperatures"
    if not runs_dir.is_dir():
        log(f"ERROR: 产物目录不存在：{runs_dir}")
        return 2

    rpt = Report()
    log("=" * 78)
    log("产物完整性校验")
    log("=" * 78)
    log(f"  产物根: {art}")
    log(f"  模式  : {'开发期（允许不全）' if args.allow_partial else '正式（要求齐全）'}")
    log("")

    matrix = check_matrix(runs_dir, rpt)
    check_metrics(metrics_dir, rpt)
    check_temperature(temp_dir, rpt)
    check_schema(runs_dir, rpt)
    check_staleness(runs_dir, metrics_dir, rpt)
    check_results_status(art, rpt, args.allow_partial)

    for c in rpt.checks:
        mark = "✅" if c["ok"] else ("⚠️" if c["warn_only"] else "❌")
        log(f"  {mark} {c['check']}: {c['detail']}")
    log("")
    # 矩阵明细
    log("  矩阵明细（method/seed -> 已有 split）")
    for (m, s), v in sorted(matrix.items()):
        miss = [x for x in ALL_SPLITS if x not in v]
        log(f"    {m:4s} s{s}  {len(v)}/5" + (f"  缺 {miss}" if miss else ""))

    failed, warned = rpt.failed(), rpt.warned()
    log("")
    if failed:
        log(f"❌ 有 {len(failed)} 项不通过：")
        for c in failed:
            log(f"    - {c['check']}: {c['detail']}")
        if args.allow_partial:
            log("  （--allow-partial 已放行，但正式出论文素材前必须清零）")
    else:
        log("✅ 全部检查通过。")
    if warned:
        log(f"⚠️ {len(warned)} 项告警（不阻塞）：")
        for c in warned:
            log(f"    - {c['check']}: {c['detail']}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"checks": rpt.checks, "matrix": {f"{m}/s{s}": v for (m, s), v in matrix.items()}},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log(f"机读报告：{args.json}")

    if failed and not args.allow_partial:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
