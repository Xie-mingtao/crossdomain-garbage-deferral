"""M13：端到端最小闭环冒烟（契约 §6.5 C11；Gate 1 判据）。

一条命令完成：
    合成夹具 → M05 校验 → M06 温度 → M07 指标（none/src） → M08 统计 → M09 图+表+报告

产物全部落在 `--workdir`（默认 `artifacts/_smoke`，可安全删除）：
    runs/（.npz + index.csv + samples.csv）、temperatures/、metrics/、stats/、figures/、tables/、reports/

退出码：0 = 闭环成立；非 0 = 对应环节失败（2 输入 / 3 拟合 / 4 配置 / 1 其他）。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis import metrics as M                    # noqa: E402
from analysis import report as R                     # noqa: E402
from analysis import stats as S                      # noqa: E402
from analysis import temperature as TP               # noqa: E402
from analysis.fixtures import make_fixture           # noqa: E402
from analysis.lib.config import code_commit, utc_now  # noqa: E402
from analysis.validate_artifact import SPLIT_NAMES, content_digest, validate_artifact  # noqa: E402

N_MAIN = 300
N_OOD = 120
SEED = 0


def _fixture(runs_dir: Path, run_id: str, method: str, split_id: int, n: int,
             n_ood: int = 0, perfect: bool = False) -> Path:
    npz, _ = make_fixture(runs_dir, run_id=run_id, method=method, n=n, split_id=split_id,
                          seed=SEED, n_ood=n_ood, perfect_ranking=perfect)
    return npz


def _collect_samples(runs_dir: Path, out_csv: Path) -> None:
    rows: dict[str, tuple] = {}
    for npz in sorted(runs_dir.glob("*.npz")):
        with np.load(npz, allow_pickle=False) as d:
            if "sample_ids" not in d.files:
                continue
            ids = [str(x) for x in np.asarray(d["sample_ids"]).reshape(-1)]
            labels = np.asarray(d["labels"]).reshape(-1)
            sid = np.asarray(d["split_id"]).reshape(-1)
            for i, sid_i in enumerate(ids):
                if sid_i in rows:
                    continue
                sname = SPLIT_NAMES[int(sid[i])]
                tag = "realwaste" if sname in ("tgt_val", "tgt_test", "ood_test") else "trashnet"
                rows[sid_i] = (sid_i, tag, f"{sid_i}.jpg", int(labels[i]), "orig",
                               sname, "0" * 16, 512, 384)
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "dataset_tag", "rel_path", "class_id", "orig_class",
                    "split_name", "file_sha1", "width", "height"])
        w.writerows(rows.values())


def _write_index(runs_dir: Path, entries: list[tuple[str, str, int]]) -> Path:
    index = runs_dir / "index.csv"
    with open(index, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "method", "split_id", "dataset_tag", "seed", "config_hash",
                    "content_digest", "created_at"])
        for run_id, method, split_id in entries:
            npz = runs_dir / f"{run_id}.npz"
            tag = "realwaste" if split_id >= 3 else "trashnet"
            w.writerow([run_id, method, split_id, tag, SEED, "fixturehash0",
                        content_digest(npz), utc_now()])
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13 端到端冒烟（Gate 1）")
    ap.add_argument("--workdir", default="artifacts/_smoke")
    ap.add_argument("--keep", action="store_true", help="保留已有 workdir（默认清空重建）")
    args = ap.parse_args(argv)

    workdir = (PROJECT_ROOT / args.workdir).resolve()
    if workdir != (PROJECT_ROOT / args.workdir).resolve() or "_smoke" not in workdir.name:
        print(f"拒绝操作非 _smoke 目录：{workdir}", file=sys.stderr)
        return 4
    if workdir.exists() and not args.keep:
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    runs_dir = workdir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("== [1/6] 合成夹具 ==")
    fixtures = [
        ("smk000000001-s0", "msp", 1, N_MAIN, 0),     # src_val
        ("smk000000002-s0", "msp", 3, N_MAIN, 0),     # tgt_val
        ("smk000000003-s0", "msp", 4, N_MAIN, 0),     # tgt_test
        ("smk000000004-s0", "msp", 2, N_MAIN, 0),     # src_test
        ("smk000000005-s0", "msp", 4, N_OOD, N_OOD),  # ood_test（全 OOD）
        ("smk000000006-s0", "mcd", 4, N_MAIN, 0),     # tgt_test mcd
        ("smk000000007-s0", "ens", 4, N_MAIN, 0),     # tgt_test ens
    ]
    made: dict[str, Path] = {}
    for run_id, method, split_id, n, n_ood in fixtures:
        made[run_id] = _fixture(runs_dir, run_id, method, split_id, n, n_ood,
                                perfect=(split_id == 4 and method == "msp"))
    _collect_samples(runs_dir, runs_dir / "samples.csv")
    index = _write_index(runs_dir, [(r, m, s) for r, m, s, _, _ in fixtures])

    print("== [2/6] M05 校验（V1–V11）==")
    for run_id in made:
        rep = validate_artifact(made[run_id], runs_dir / "samples.csv")
        if not rep.ok:
            print(rep.summary(), file=sys.stderr)
            return 2
    print(f"   {len(made)} 个夹具全部通过（V10 全量比对）")

    print("== [3/6] M06 温度 ==")
    tgt_test = made["smk000000003-s0"]
    code = TP.run_temperature(run_id="smk000000003-s0", npz_path=tgt_test,
                              src_val_npz=made["smk000000001-s0"],
                              tgt_val_npz=made["smk000000002-s0"],
                              out_dir=workdir / "temperatures", index_path=index)
    if code != 0:
        return code
    tfile = workdir / "temperatures" / "smk000000003-s0.json"

    print("== [4/6] M07 指标（none / src）==")
    mcfg = workdir / "metrics.yaml"
    mcfg.write_text(yaml.safe_dump({
        "bootstrap": {"resamples": 1000, "seed": 12345},
        "coverage_points": [0.05, 0.10, 0.20, 0.50],
        "budgets": [0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
        "accuracy_targets": [0.95, 0.90],
        "human_acc": 1.0,
    }, allow_unicode=True), encoding="utf-8")
    smoke_warnings: list[str] = []
    for ts in ("none", "src"):
        code, _, msg = M.compute_metrics("smk000000003-s0", ts, mcfg, workdir / "metrics",
                                         temperature_file=None if ts == "none" else tfile,
                                         ood_npz=made["smk000000005-s0"],
                                         run_npz=tgt_test, index_path=index,
                                         command=f"python tools/run_smoke.py [M07 ts={ts}]")
        if code != 0:
            print(msg, file=sys.stderr)
            return code
        print("  ", msg)
        for w in M.last_warnings():
            smoke_warnings.append(f"[ts={ts}] {w}")
            print(f"   WARN: {w}", file=sys.stderr)

    print("== [5/6] M08 统计（msp vs mcd，AURC 配对 bootstrap）==")
    sspec = workdir / "e2_like.yaml"
    sspec.write_text(yaml.safe_dump({
        "report_id": "smoke_e2_msp_vs_mcd_aurc",
        "split": "tgt_test", "subset": "in6", "metric": "aurc",
        "a": {"npz": str(made["smk000000003-s0"]), "ts_setting": "none"},
        "b": {"npz": str(made["smk000000006-s0"]), "ts_setting": "none"},
        "resamples": 1000, "seed": 12345,
    }, allow_unicode=True), encoding="utf-8")
    code, _, msg = S.run_stats(sspec, workdir / "stats", command="python tools/run_smoke.py [M08]")
    if code != 0:
        print(msg, file=sys.stderr)
        return code
    print("  ", msg)

    print("== [6/6] M09 图 + 表 + 报告 ==")
    rspec = workdir / "report.yaml"
    rspec.write_text(yaml.safe_dump({
        "report_id": "smoke_report",
        "title": "M13 冒烟报告（合成夹具）",
        "figures": [
            {"id": "F2_smoke_risk_coverage", "type": "risk_coverage", "split": "tgt_test",
             "runs": [{"npz": str(made["smk000000003-s0"]), "ts_setting": "none", "label": "msp"},
                      {"npz": str(made["smk000000006-s0"]), "ts_setting": "none", "label": "mcd"},
                      {"npz": str(made["smk000000007-s0"]), "ts_setting": "none", "label": "ens"}]},
            {"id": "F1_smoke_reliability", "type": "reliability", "split": "tgt_test",
             "runs": [{"npz": str(made["smk000000003-s0"]), "ts_setting": "src",
                       "temperature_file": str(tfile), "label": "msp+src"}]},
        ],
        "tables": [
            {"id": "T5_smoke_budget", "type": "budget_accuracy", "split": "tgt_test",
             "budgets": [0.05, 0.10, 0.20, 0.30, 0.50],
             "runs": [{"npz": str(made["smk000000003-s0"]), "ts_setting": "none"},
                      {"npz": str(made["smk000000006-s0"]), "ts_setting": "none"}]},
            {"id": "T1_smoke_metrics", "type": "metrics", "split": "tgt_test",
             "metrics_dir": str(workdir / "metrics"),
             "metrics": ["accuracy", "ece_15bin", "aurc", "coverage@95acc"],
             "runs": [{"npz": str(made["smk000000003-s0"]), "ts_setting": "none"}]},
        ],
    }, allow_unicode=True), encoding="utf-8")
    code, report, msg = R.build_report(rspec, workdir / "figures", workdir / "tables",
                                       workdir / "reports",
                                       command="python tools/run_smoke.py [M09]")
    if code != 0:
        print(msg, file=sys.stderr)
        return code

    summary = {
        "workdir": str(workdir), "report": str(report),
        "figures": [str(p) for p in sorted((workdir / "figures").glob("*.png"))],
        "tables": [str(p) for p in sorted((workdir / "tables").glob("*.csv"))],
        "code_commit": code_commit(),
        "warnings": smoke_warnings,
    }
    print("\nSMOKE PASS")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
