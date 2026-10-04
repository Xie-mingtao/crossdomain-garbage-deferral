"""一键生成 E1–E7 的全部图表（F1–F7），由 spec 驱动。

为什么需要它
------------
契约 docs\\07 §14.2 要求 7 个图族（F1 数据 / F2 跨域退化 / F3 方法对比 / F4 校准增益 /
F5 预算弃权 / F6 OOD / F7 效率），每张图"由脚本生成 + 登记 manifest.csv + 标 n 与 CI"。
`analysis.report` 一次只处理一个 spec；本工具把**族的组合**定义成代码，
产出完整的 `configs/reports/*.yaml`（可单独重跑）并可选直接执行。

两种用法
--------
    # ① 生成 spec（人工审阅/单独重跑用）
    python tools/make_figures.py --specs-only

    # ② 直接出图（不写 spec）
    python tools/make_figures.py --all

    # ③ 只出某一族
    python tools/make_figures.py --families f1,f6

    # ④ 先探测产物齐全度，再决定跑什么
    python tools/make_figures.py --plan

设计决定
--------
- **缺产物不报错，只跳过并在末尾汇总**：正式实验分多次跑，图上不应因缺一个 seed 就全废。
  这与其他工具的"缺产物 exit 0"一致（`tools/run_stats_specs.py`）。
- F1 只依赖 `data/splits/samples.csv`，**任何环境都能出**，因此永远排在最前。
- F7 依赖 `artifacts/tables/e7_efficiency.json`（由 `tools/bench_onnx.py` 产出），
  缺失时跳过并提示命令。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis.figures.specs import (build_from_spec, emit_provenance_and_manifest,
                                    load_run)
from analysis.figures.style import apply_style, available_cjk_font

METHODS = ["msp", "mcd", "ens"]
TS_SETTINGS = ["none", "src", "tgt_oracle"]


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- spec 构造

def build_specs(seeds: list[int], methods: list[str], samples_csv: str,
                raw_root: str) -> dict[str, dict]:
    """返回 {族名: report-spec dict}。"""
    def e(method: str, seed: int, ts: str = "none") -> dict:
        return {"method": method, "seed": seed, "ts_setting": ts}

    all_runs = [e(m, s) for m in methods for s in seeds]

    specs: dict[str, dict] = {}

    # ---- F1 数据/类别对齐（不依赖产物）----
    specs["f1"] = {
        "report_id": "f1_data",
        "title": "F1 数据与类别对齐",
        "figures": [
            {"id": "F1_1_class_dist", "type": "class_dist", "samples_csv": samples_csv},
            {"id": "F1_2_sample_grid_src", "type": "sample_grid", "samples_csv": samples_csv,
             "raw_root": raw_root, "split": "src_train", "per_class": 4},
            {"id": "F1_3_sample_grid_tgt", "type": "sample_grid", "samples_csv": samples_csv,
             "raw_root": raw_root, "split": "tgt_test", "per_class": 4},
        ],
    }

    # ---- F2 跨域退化（同域 vs 跨域并列）----
    fig2: list[dict] = []
    for m in methods:
        fig2.append({"id": f"F2_1_reliability_{m}_src", "type": "reliability",
                     "split": "src_test", "runs": [e(m, seeds[0])]})
        fig2.append({"id": f"F2_2_reliability_{m}_tgt", "type": "reliability",
                     "split": "tgt_test", "runs": [e(m, seeds[0])]})
        fig2.append({"id": f"F2_3_confusion_{m}_tgt", "type": "confusion",
                     "split": "tgt_test", "runs": [e(m, seeds[0])]})
    specs["f2"] = {"report_id": "f2_shift", "title": "F2 跨域退化", "figures": fig2}

    # ---- F3 方法对比 ----
    specs["f3"] = {
        "report_id": "f3_methods",
        "title": "F3 方法对比",
        "figures": [
            {"id": "F3_1_risk_coverage_tgt", "type": "risk_coverage",
             "split": "tgt_test", "runs": all_runs},
            {"id": "F3_2_risk_coverage_src", "type": "risk_coverage",
             "split": "src_test", "runs": all_runs},
            {"id": "F3_3_ece_bars_tgt", "type": "ece_bars", "split": "tgt_test",
             "runs": all_runs},
            {"id": "F3_4_queue_error_tgt", "type": "queue_error", "split": "tgt_test",
             "runs": all_runs},
        ],
    }

    # ---- F4 校准增益（三种 ts 口径并置）----
    fig4: list[dict] = []
    for m in methods:
        fig4.append({"id": f"F4_1_reliability_ts_{m}", "type": "reliability",
                     "split": "tgt_test",
                     "runs": [e(m, seeds[0], ts) for ts in TS_SETTINGS]})
    fig4.append({"id": "F4_2_ece_bars_ts", "type": "ece_bars", "split": "tgt_test",
                 "runs": [e(m, seeds[0], ts) for m in methods for ts in TS_SETTINGS]})
    specs["f4"] = {"report_id": "f4_calibration", "title": "F4 校准增益", "figures": fig4}

    # ---- F5 预算弃权 ----
    specs["f5"] = {
        "report_id": "f5_budget",
        "title": "F5 预算约束弃权",
        "figures": [
            # 契约 docs\07 §7.4 明列 F5.1 = 预算—精度曲线（本构造器同时给 auto_acc 与 rec）
            {"id": "F5_1_budget_accuracy_tgt", "type": "budget_accuracy",
             "split": "tgt_test", "runs": all_runs},
            {"id": "F5_2_queue_error_tgt", "type": "queue_error", "split": "tgt_test",
             "runs": all_runs},
            {"id": "F5_3_risk_coverage_tgt", "type": "risk_coverage", "split": "tgt_test",
             "runs": all_runs},
        ],
    }

    # ---- F6 OOD 拒识 ----
    fig6: list[dict] = []
    for m in methods:
        fig6.append({"id": f"F6_1_ood_hist_{m}", "type": "ood_hist", "split": "tgt_test",
                     "runs": [e(m, seeds[0])], "ood_runs": [e(m, seeds[0])],
                     "ood_split": "ood_test"})
    fig6.append({"id": "F6_2_ood_roc", "type": "ood_roc", "split": "tgt_test",
                 "runs": [e(m, seeds[0]) for m in methods],
                 "ood_runs": [e(m, seeds[0]) for m in methods],
                 "ood_split": "ood_test"})
    # 契约 docs\07 §8.3 明确要求给 1–2 张失败示例图（"最自信地把 OOD 判成 ID"）
    for m in methods:
        fig6.append({"id": f"F6_3_ood_failure_cases_{m}", "type": "ood_failure_cases",
                     "split": "tgt_test", "runs": [e(m, seeds[0])],
                     "ood_runs": [e(m, seeds[0])], "ood_split": "ood_test", "top_k": 5})
    specs["f6"] = {"report_id": "f6_ood", "title": "F6 OOD 拒识", "figures": fig6}

    # ---- F7 效率（需先跑 tools/bench_onnx.py）----
    specs["f7"] = {
        "report_id": "f7_efficiency",
        "title": "F7 效率基准",
        "figures": [
            {"id": "F7_1_efficiency", "type": "efficiency",
             "eff_path": "artifacts/tables/e7_efficiency.json"},
        ],
    }

    return specs


# ---------------------------------------------------------------- 执行

def _load_entries(entries: list[dict], split: str, runs_dir: Path, temp_dir: Path,
                  metrics_dir: Path) -> tuple[list[dict], list[str]]:
    """逐条加载 run，**缺的剔除、有的保留**，返回 (已加载, 缺失说明)。

    为什么不能整张图一起失败：正式实验是多批次跑完的（先 1 seed 打通，再补 2/3 seed）。
    若"缺任何一个 run 就跳过整张图"，那么在图最需要被检查的早期阶段反而一张都出不来。
    因此这里做降级：能画几条曲线就画几条，并把缺失项记进 provenance（不静默）。
    """
    loaded: list[dict] = []
    missing: list[str] = []
    for e in entries:
        try:
            loaded.append(load_run(e, split, runs_dir, temp_dir, metrics_dir))
        except Exception as exc:                              # noqa: BLE001
            missing.append(f"{e.get('method')}/s{e.get('seed')}"
                           f"({e.get('ts_setting', 'none')}): {type(exc).__name__}")
    return loaded, missing


def run_spec(spec: dict, *, runs_dir: Path, temp_dir: Path, metrics_dir: Path,
             figures_dir: Path, manifest_path: Path, script: str,
             dry: bool = False, command: str = "") -> tuple[int, int, list[str]]:
    """执行一个 spec，返回 (出图数, 跳过数, 消息列表)。"""
    ok = skipped = 0
    msgs: list[str] = []
    for fig_spec in spec.get("figures", []):
        fid = fig_spec.get("id", "?")
        ftype = fig_spec.get("type")
        miss: list[str] = []
        miss_ood: list[str] = []
        ood_runs: list[dict] | None = None
        # 无产物依赖的图族：F1（读 samples.csv）、F7（读 e7_efficiency.json）
        if ftype in ("class_dist", "sample_grid", "efficiency"):
            runs = []
        else:
            runs, miss = _load_entries(fig_spec.get("runs", []), fig_spec["split"],
                                       runs_dir, temp_dir, metrics_dir)
            ood_entries = fig_spec.get("ood_runs", [])
            if ood_entries:
                ood_runs, miss_ood = _load_entries(ood_entries,
                                                   fig_spec.get("ood_split", "ood_test"),
                                                   runs_dir, temp_dir, metrics_dir)
                # 两侧必须成对（OOD 图的 ID/OOD 要同方法），否则画出来会误导
                pairs = min(len(runs), len(ood_runs))
                if pairs == 0:
                    skipped += 1
                    msgs.append(f"  − {fid}：跳过（ID/OOD 两侧都缺产物）")
                    continue
                runs, ood_runs = runs[:pairs], ood_runs[:pairs]
            elif ftype in ("ood_hist", "ood_roc"):
                skipped += 1
                msgs.append(f"  − {fid}：跳过（spec 未给 ood_runs）")
                continue
            else:
                ood_runs = None

        if ftype not in ("class_dist", "sample_grid", "efficiency") and not runs:
            skipped += 1
            detail = "；".join(miss[:3]) if miss else "无 runs"
            msgs.append(f"  − {fid}：跳过（无可加载产物：{detail}）")
            continue
        if dry:
            ok += 1
            note = f"，缺 {len(miss)} 项" if miss else ""
            msgs.append(f"  · {fid}：将生成（{ftype}，{len(runs)} 条曲线{note}）")
            continue
        try:
            res = build_from_spec(fig_spec, runs, ood_runs, command, figures_dir)
            if miss:
                res.extra["missing_entries"] = miss
                res.extra["n_missing"] = len(miss)
            if miss_ood:
                res.extra["missing_ood_entries"] = miss_ood
            emit_provenance_and_manifest(res, script, command, manifest_path)
            ok += 1
            outs = ", ".join(p.name for p in res.outputs)
            note = f"（缺 {len(miss)} 项，已在 provenance 记录）" if miss else ""
            msgs.append(f"  ✓ {fid}：{outs}{note}")
        except Exception as exc:                              # noqa: BLE001
            skipped += 1
            msgs.append(f"  − {fid}：跳过（{type(exc).__name__}: {exc}）")
    return ok, skipped, msgs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="一键生成 F1–F7 图表")
    ap.add_argument("--families", default="f1,f2,f3,f4,f5,f6,f7",
                    help="要出的族，逗号分隔（f1..f7）")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--methods", default="msp,mcd,ens")
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--temp-dir", default="artifacts/temperatures")
    ap.add_argument("--metrics-dir", default="artifacts/metrics")
    ap.add_argument("--figures-dir", default="artifacts/figures")
    ap.add_argument("--spec-dir", default="configs/reports")
    ap.add_argument("--manifest", default="artifacts/figures/manifest.csv")
    ap.add_argument("--samples-csv", default="data/splits/samples.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--specs-only", action="store_true", help="只写 spec，不出图")
    ap.add_argument("--plan", action="store_true", help="只探测齐全度")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    font = apply_style()
    families = [f.strip().lower() for f in args.families.split(",") if f.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    runs_dir = Path(args.runs_dir)
    temp_dir = Path(args.temp_dir)
    metrics_dir = Path(args.metrics_dir)
    figures_dir = Path(args.figures_dir)
    manifest = Path(args.manifest)
    spec_dir = Path(args.spec_dir)

    log("=" * 78)
    log("F1–F7 图表生成")
    log("=" * 78)
    log(f"  中文字体: {font}" + ("（⚠️ 未找到中文字体，图内中文会缺字）"
                                if font == "DejaVu Sans" else ""))
    log(f"  族      : {families}")
    log(f"  种子    : {seeds}   方法: {methods}")
    log(f"  产物源  : {runs_dir} / {temp_dir} / {metrics_dir}")
    log(f"  输出    : {figures_dir}/（+ manifest.csv）")
    log("")

    specs = build_specs(seeds, methods, args.samples_csv, args.raw_root)

    if args.plan:
        for fam in families:
            if fam not in specs:
                log(f"  {fam}: 未定义（F7 需先跑 tools/bench_onnx.py）")
                continue
            n_fig = len(specs[fam]["figures"])
            log(f"  {fam}: {n_fig} 张图")
        return 0

    if args.specs_only:
        import yaml
        spec_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for fam in families:
            if fam not in specs:
                continue
            p = spec_dir / f"{specs[fam]['report_id']}.yaml"
            header = ("# 本文件由 tools/make_figures.py 生成，请勿手工编辑\n"
                      "# 重生成：python tools/make_figures.py --specs-only\n")
            p.write_text(header + yaml.safe_dump(specs[fam], allow_unicode=True,
                                                 sort_keys=False),
                         encoding="utf-8", newline="\n")
            written += 1
        log(f"已写入 {written} 个 spec 到 {spec_dir}/")
        return 0

    total_ok = total_skip = 0
    for fam in families:
        if fam not in specs:
            log(f"[{fam}] 未定义（F7 效率图需先跑 tools/bench_onnx.py 生成 "
                f"artifacts/tables/e7_efficiency.json）")
            continue
        spec = specs[fam]
        command = (f"python tools/make_figures.py --families {fam} "
                   f"--seeds {','.join(str(s) for s in seeds)}")
        log(f"[{fam}] {spec['title']}")
        ok, skip, msgs = run_spec(spec, runs_dir=runs_dir, temp_dir=temp_dir,
                                  metrics_dir=metrics_dir, figures_dir=figures_dir,
                                  manifest_path=manifest, script="tools/make_figures.py",
                                  dry=args.dry_run, command=command)
        for m in msgs:
            log(m)
        total_ok += ok
        total_skip += skip
        log("")

    log("=" * 78)
    if args.dry_run:
        log(f"DRY-RUN：可生成 {total_ok} 张，跳过 {total_skip} 张")
        return 0
    log(f"完成：出图 {total_ok} 张，跳过 {total_skip} 张")
    if total_skip:
        log("  跳过原因多为缺产物（正式实验未跑满）。F1 只依赖 samples.csv，应当全部成功。")
    log(f"  索引：{manifest}")
    return 0 if total_ok else 1


if __name__ == "__main__":
    sys.exit(main())
