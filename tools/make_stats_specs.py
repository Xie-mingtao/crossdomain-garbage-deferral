"""生成 E1–E7 的统计检验 spec（`configs/stats/*.yaml`）。

为什么要生成而不是手写
----------------------
`analysis.stats` 一次只跑**一个**配对（a vs b）。E2 要 3 种方法两两比 × 2 个 split ×
3 个 seed × 4 个指标 = 上百个 spec；E3 要把 none/src/tgt_oracle 三口径互相比。
手写上百个 YAML 不现实，且容易漏格。

本工具从**矩阵定义**生成 spec，保证覆盖完整、命名一致、可重跑（幂等）：
文件名格式 `<family>__<a>vs<b>__<split>__<metric>__s<seed>__<ts>.yaml`，
`report_id` 与之一致（便于从产物反查 spec）。

用法
----
    python tools/make_stats_specs.py                  # 生成 E2+E3（默认矩阵）
    python tools/make_stats_specs.py --family e2 --seeds 0
    python tools/make_stats_specs.py --list           # 只看会生成什么
    python tools/make_stats_specs.py --clean          # 删除本工具生成的旧 spec

约定（继承 docs\\07 §12 与 docs\\06）
------------------------------------
- `metric`：in6 口径可比指标（aurc / ece_15bin / nll / accuracy）；
  `auroc`/`fpr@95tpr` 属 `ood_vs_in6`，**不做配对**（analysis.stats 会拒绝）；
- `orientation`：不写，交给 `analysis.stats._build_metric` 的权威定义（避免两处口径）；
- E3 比的**不是两个产物**而是两个 ts 口径，故 a/b 用同一 run_id、不同 ts_setting。
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

METHODS = ["msp", "mcd", "ens"]
TS_SETTINGS = ["none", "src", "tgt_oracle"]
# in6 口径下可做配对 bootstrap 的指标（全部由 analysis.stats._build_metric 支持）
IN6_METRICS = ["aurc", "ece_15bin", "nll", "accuracy"]

HEADER = """# 本文件由 tools/make_stats_specs.py 生成，请勿手工编辑
# 用途：{purpose}
# 重生成：python tools/make_stats_specs.py
"""


def _spec(purpose: str, report_id: str, split: str, metric: str,
          a: dict, b: dict, resamples: int, seed: int) -> str:
    lines = [HEADER.format(purpose=purpose).rstrip(), ""]
    lines.append(f"report_id: {report_id}")
    lines.append(f"split: {split}")
    lines.append("subset: in6")
    lines.append(f"metric: {metric}")
    lines.append("a: {" + ", ".join(f"{k}: {v}" for k, v in a.items()) + "}")
    lines.append("b: {" + ", ".join(f"{k}: {v}" for k, v in b.items()) + "}")
    lines.append(f"resamples: {resamples}")
    lines.append(f"seed: {seed}")
    lines.append("")
    return "\n".join(lines)


def build_plan(seeds: list[int], splits: list[str], resamples: int) -> dict[str, str]:
    """返回 {文件名: 文件内容}。"""
    out: dict[str, str] = {}

    # ---------------- E2：三种评分方法两两对比 ----------------
    for split in splits:
        for seed in seeds:
            for a_m, b_m in combinations(METHODS, 2):
                for metric in IN6_METRICS:
                    rid = f"e2__{a_m}vs{b_m}__{split}__{metric}__s{seed}__none"
                    out[f"{rid}.yaml"] = _spec(
                        f"E2 方法对比：{a_m} vs {b_m}（{split}, ts=none）",
                        rid, split, metric,
                        {"method": a_m, "seed": seed, "ts_setting": "none"},
                        {"method": b_m, "seed": seed, "ts_setting": "none"},
                        resamples, 12345)

    # ---------------- E3：三种 ts 口径两两对比（同方法同 seed） ----------------
    for split in splits:
        for seed in seeds:
            for method in METHODS:
                for ts_a, ts_b in combinations(TS_SETTINGS, 2):
                    for metric in IN6_METRICS:
                        rid = (f"e3__{method}__{split}__{metric}__s{seed}"
                               f"__{ts_a}vs{ts_b}")
                        out[f"{rid}.yaml"] = _spec(
                            f"E3 校准增益：{method} 的 {ts_a} vs {ts_b}（{split}）",
                            rid, split, metric,
                            {"method": method, "seed": seed, "ts_setting": ts_a},
                            {"method": method, "seed": seed, "ts_setting": ts_b},
                            resamples, 12345)

    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 E2/E3 的统计检验 spec")
    ap.add_argument("--out", default="configs/stats")
    ap.add_argument("--family", default="e2,e3", help="要生成的族（e2/e3）")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--splits", default="tgt_test,src_test")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--list", action="store_true", help="只列出将生成的文件")
    ap.add_argument("--clean", action="store_true",
                    help="删除本工具生成的 spec（按头三行识别，不碰手写的）")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = "本文件由 tools/make_stats_specs.py 生成"

    if args.clean:
        removed = 0
        for p in sorted(out_dir.glob("*.yaml")):
            head = p.read_text(encoding="utf-8")[:200]
            if marker in head:
                p.unlink()
                removed += 1
        print(f"已删除 {removed} 个由本工具生成的 spec")
        return 0

    plan = build_plan(seeds, splits, args.resamples)
    # 过滤：只在显式指定了族时收窄（默认 "e2,e3" 即全部）
    wanted = {f.strip() for f in args.family.split(",") if f.strip()}
    if wanted != {"e2", "e3"}:
        plan = {k: v for k, v in plan.items() if k.split("__")[0] in wanted}

    if args.list:
        print(f"将生成 {len(plan)} 个 spec 到 {out_dir}/：")
        for name in sorted(plan)[:30]:
            print(f"  {name}")
        if len(plan) > 30:
            print(f"  …（其余 {len(plan) - 30} 个）")
        return 0

    written = skipped = 0
    for name, text in sorted(plan.items()):
        p = out_dir / name
        if p.exists() and p.read_text(encoding="utf-8") == text:
            skipped += 1
            continue
        p.write_text(text, encoding="utf-8", newline="\n")
        written += 1
    print(f"完成：写入 {written} 个，未变 {skipped} 个，共 {len(plan)} 个 -> {out_dir}/")
    print("下一步：python tools/run_stats_specs.py   （或逐个 python -m analysis.stats --spec ...）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
