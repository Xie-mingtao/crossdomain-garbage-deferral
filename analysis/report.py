"""M09：图表与报告生成（契约 §6.5 C9；docs\\07 §14.2/§14.3）。

产物
----
- `artifacts/figures/<fig_id>.png`（+ `<fig_id>.provenance.json`）
- `artifacts/tables/<table_id>.csv`（+ `<table_id>.provenance.json`）
- `artifacts/reports/<report_id>.md`

溯源（R2 / C9 硬规则）：每张图、每张表都写入旁挂 JSON，包含 `command`、`code_commit`、
`created_at`、参与产物列表与内容摘要；PNG 同时内嵌 tEXt 元数据 `Command`。
本模块**只读** runs/metrics，**只新建** figures/tables/reports。

CLI
---
    python -m analysis.report --spec configs/reports/<name>.yaml
退出码：0 成功；2 输入失败；4 配置非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

from analysis.lib.config import code_commit, project_path, utc_now
from analysis.lib.probs import aggregate_members
from analysis.lib.runlog import RunLogger
from analysis.lib.selective import (
    aurc,
    auto_accuracy,
    queue_error_at_coverage,
    risk_coverage_curve,
    system_accuracy,
)
from analysis.metrics import _rank_score_for, resolve_temperature  # noqa: E402
from analysis.temperature import _find_val_run
from analysis.validate_artifact import SPLIT_NAMES, content_digest
from analysis.temperature import _read_run_scalars

SCHEMA_VERSION = "1.0.0"
FIGURES_DIR = Path("artifacts/figures")
TABLES_DIR = Path("artifacts/tables")
REPORTS_DIR = Path("artifacts/reports")
ALLOWED_SPEC = {"report_id", "title", "runs_dir", "temperature_dir", "src_acc",
                "figures", "tables", "notes", "pdf"}


class ReportInputError(RuntimeError):
    pass


def _resolve_run(entry: dict, split: str, runs_dir: Path) -> Path:
    if "npz" in entry:
        p = Path(entry["npz"])
    elif "run_id" in entry:
        p = runs_dir / f"{entry['run_id']}.npz"
    elif "method" in entry and "seed" in entry:
        index_path = Path(entry["index"]) if "index" in entry else (runs_dir / "index.csv")
        p = _find_val_run(entry["method"], int(entry["seed"]), split,
                          index_path, runs_dir)
    else:
        raise ReportInputError(f"run 无法解析：{entry}")
    if p is None or not Path(p).exists():
        raise ReportInputError(f"产物不存在：{p}（entry={entry}, split={split}）")
    return Path(p)


def _load_run(entry: dict, split: str, runs_dir: Path, temp_dir: Path) -> dict:
    npz = _resolve_run(entry, split, runs_dir)
    scal = _read_run_scalars(npz)
    ts = entry.get("ts_setting", "none")
    T, tf = resolve_temperature(npz.stem, scal["method"], scal["seed"], ts,
                                explicit_file=entry.get("temperature_file"), temp_dir=temp_dir)
    with np.load(npz, allow_pickle=False) as d:
        labels = np.asarray(d["labels"]).astype(np.int64)
        logits = np.asarray(d["logits"]).astype(np.float64)
    keep = labels >= 0
    p = aggregate_members(logits, T=T)
    pred = np.argmax(p, axis=1)
    out = {
        "npz": npz, "run_id": npz.stem, "method": scal["method"], "seed": scal["seed"],
        "ts_setting": ts, "T": T, "temperature_file": None if tf is None else str(tf),
        "labels": labels, "confidence": p.max(axis=1), "probs": p,
        "correct": (pred == labels).astype(np.float64),
        "uncertainty": _rank_score_for(scal["method"], logits, T),
        "content_digest": content_digest(npz),
    }
    out["keep"] = keep
    return out


def _label(entry: dict, run: dict) -> str:
    if entry.get("label"):
        return str(entry["label"])
    name = run["method"]
    if run["ts_setting"] != "none":
        name += f"+{run['ts_setting']}"
    return name


def _provenance(path: Path, kind: str, artifact_id: str, command: str, runs: list[dict],
                extra: dict | None = None) -> Path:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "id": artifact_id,
        "command": command,
        "code_commit": code_commit(),
        "created_at": utc_now(),
        "sources": [{"run_id": r["run_id"], "path": str(r["npz"]), "content_digest": r["content_digest"]}
                    for r in runs],
    }
    if extra:
        payload.update(extra)
    side = path.with_suffix(path.suffix + ".provenance.json")
    side.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return side


def _save_fig(fig, path: Path, command: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                metadata={"Description": command, "Software": "wood analysis.report"})
    plt.close(fig)


def _fig_risk_coverage(spec_fig: dict, runs: list[dict], out_dir: Path, command: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for entry, run in zip(spec_fig["runs"], runs):
        correct = run["correct"][run["keep"]]
        u = run["uncertainty"][run["keep"]]
        cov, risk = risk_coverage_curve(u, correct)
        ax.plot(cov, risk, label=f"{_label(entry, run)} (AURC={aurc(u, correct):.3f})")
        ax.axhline(1 - correct.mean(), color="gray", lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Coverage (kept set)")
    ax.set_ylabel("Selective risk")
    ax.set_title(f"Risk–coverage ({spec_fig.get('split', '')})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    path = out_dir / f"{spec_fig['id']}.png"
    _save_fig(fig, path, command)
    _provenance(path, "figure", spec_fig["id"], command, runs, {"type": "risk_coverage"})
    return path


def _fig_budget_accuracy(spec_fig: dict, runs: list[dict], out_dir: Path, command: str) -> Path:
    budgets = [float(x) for x in spec_fig.get("budgets", [0.05, 0.10, 0.20, 0.30, 0.50])]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for entry, run in zip(spec_fig["runs"], runs):
        correct = run["correct"][run["keep"]]
        u = run["uncertainty"][run["keep"]]
        bs = [0.0] + budgets
        sys_vals = [float(correct.mean())] + [system_accuracy(auto_accuracy(u, correct, b), b)
                                              for b in budgets]
        ax.plot(bs, sys_vals, marker="o", ms=3, label=f"{_label(entry, run)}")
    ax.set_xlabel("Review budget B")
    ax.set_ylabel("System accuracy (optimistic bound)")
    ax.set_title(f"Budget–accuracy ({spec_fig.get('split', '')})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    path = out_dir / f"{spec_fig['id']}.png"
    _save_fig(fig, path, command)
    _provenance(path, "figure", spec_fig["id"], command, runs, {"type": "budget_accuracy"})
    return path


def _fig_reliability(spec_fig: dict, runs: list[dict], out_dir: Path, command: str) -> Path:
    from analysis.lib.calibration import ece, reliability_curve
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls="--")
    for entry, run in zip(spec_fig["runs"], runs):
        conf = run["confidence"][run["keep"]]
        correct = run["correct"][run["keep"]]
        info = reliability_curve(conf, correct, n_bins=15)
        mask = info.counts > 0
        ax.plot(info.conf[mask], info.acc[mask], marker="o", ms=3,
                label=f"{_label(entry, run)} (ECE={ece(conf, correct):.3f}, n={conf.size})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (15 equal-width bins)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    path = out_dir / f"{spec_fig['id']}.png"
    _save_fig(fig, path, command)
    _provenance(path, "figure", spec_fig["id"], command, runs, {"type": "reliability"})
    return path


def _fig_ood_roc(spec_fig: dict, runs: list[dict], out_dir: Path, command: str) -> Path:
    """需要 runs[0]=tgt_test（ID），runs[1]=ood_test（OOD）。"""
    if len(runs) < 2:
        raise ReportInputError("ood_roc 需要两个 run：tgt_test 与 ood_test")
    id_run = runs[0]
    ood_run = runs[1]
    id_scores = id_run["uncertainty"][id_run["labels"] >= 0]
    ood_scores = ood_run["uncertainty"][ood_run["labels"] == -1]
    order = np.argsort(-np.concatenate([id_scores, ood_scores]), kind="stable")
    scores = np.concatenate([id_scores, ood_scores])[order]
    is_ood = np.concatenate([np.zeros(id_scores.size), np.ones(ood_scores.size)])[order]
    tp = np.cumsum(is_ood)
    fp = np.cumsum(1 - is_ood)
    tpr = tp / max(is_ood.sum(), 1)
    fpr = fp / max((1 - is_ood).sum(), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(fpr, tpr, label=f"{id_run['method']} ({id_run['ts_setting']})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls="--")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("OOD detection ROC")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    path = out_dir / f"{spec_fig['id']}.png"
    _save_fig(fig, path, command)
    _provenance(path, "figure", spec_fig["id"], command, runs, {"type": "ood_roc"})
    return path


_FIG_TYPES = {
    "risk_coverage": _fig_risk_coverage,
    "budget_accuracy": _fig_budget_accuracy,
    "reliability": _fig_reliability,
    "ood_roc": _fig_ood_roc,
}


def _make_table(spec_tab: dict, runs: list[dict], out_dir: Path, command: str,
                src_acc: float | None = None) -> Path:
    kind = spec_tab.get("type")
    path = out_dir / f"{spec_tab['id']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "budget_accuracy":
        budgets = [float(x) for x in spec_tab.get("budgets", [0.05, 0.10, 0.20, 0.30, 0.50])]
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["strategy", "budget", "sys_acc", "auto_acc", "rec", "queue_error"])
            for entry, run in zip(spec_tab["runs"], runs):
                correct = run["correct"][run["keep"]]
                u = run["uncertainty"][run["keep"]]
                base = float(correct.mean())
                for b in budgets:
                    auto = auto_accuracy(u, correct, b)
                    rec = None
                    if src_acc is not None and (src_acc - base) > 0:
                        rec = (auto - base) / (src_acc - base)
                    w.writerow([_label(entry, run), b, f"{system_accuracy(auto, b):.6f}",
                                f"{auto:.6f}", "" if rec is None else f"{rec:.6f}",
                                f"{queue_error_at_coverage(u, correct, b):.6f}"])
    elif kind == "metrics":
        metrics_dir = Path(spec_tab.get("metrics_dir", "artifacts/metrics"))
        wanted = list(spec_tab.get("metrics", ["accuracy", "ece_15bin", "aurc"]))
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            # 低支撑工作点（k_support < 30）必须随行带出并加 †，否则 coverage@Xacc 会被误读
            # （评审 08 §4；docs\\07 §6.3）。
            w.writerow(["run_id", "metric", "value", "ci_low", "ci_high", "n",
                        "k_support", "low_support", "flag"])
            any_low_support = False
            for entry, run in zip(spec_tab["runs"], runs):
                ts = entry.get("ts_setting", "none")
                mpath = metrics_dir / f"{run['run_id']}__{ts}.json"
                if not mpath.exists():
                    raise ReportInputError(f"metrics 文件不存在：{mpath}")
                payload = json.loads(mpath.read_text(encoding="utf-8"))
                for r in payload["rows"]:
                    if r["metric"] in wanted and r["subset"] == "in6":
                        k_support = r.get("k_support")
                        low_support = r.get("low_support")
                        flag = "†" if low_support else ""
                        any_low_support = any_low_support or bool(low_support)
                        w.writerow([run["run_id"], r["metric"], r["value"], r["ci_low"],
                                    r["ci_high"], r["n"],
                                    "" if k_support is None else k_support,
                                    "" if low_support is None else ("true" if low_support else "false"),
                                    flag])
            if any_low_support:
                w.writerow([])
                w.writerow(["# 表注：† k_support < 30，仅作参考，不作结论性表述"])
    else:
        raise ReportInputError(f"未知表格类型：{kind}")
    _provenance(path, "table", spec_tab["id"], command, runs,
                {"type": kind, "content_digest": _file_digest(path)})
    return path


def _file_digest(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(spec_path: str | Path, out_fig: str | Path = FIGURES_DIR,
                 out_tab: str | Path = TABLES_DIR, out_rep: str | Path = REPORTS_DIR,
                 command: str = "") -> tuple[int, Path | None, str]:
    spec_p = Path(spec_path)
    if not spec_p.exists():
        return 4, None, f"spec 不存在：{spec_p}"
    try:
        spec = yaml.safe_load(spec_p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return 4, None, f"spec 解析失败：{exc}"
    if not isinstance(spec, dict) or "report_id" not in spec:
        return 4, None, "spec 必须是含 report_id 的映射"
    unknown = set(spec) - ALLOWED_SPEC
    if unknown:
        return 4, None, f"spec 含未知键：{sorted(unknown)}"

    runs_dir = Path(spec.get("runs_dir", "artifacts/runs"))
    temp_dir = Path(spec.get("temperature_dir", "artifacts/temperatures"))
    fig_dir, tab_dir, rep_dir = Path(out_fig), Path(out_tab), Path(out_rep)
    src_acc = spec.get("src_acc")

    produced: list[Path] = []
    try:
        for fig_spec in spec.get("figures", []) or []:
            ftype = fig_spec.get("type")
            fn = _FIG_TYPES.get(ftype)
            if fn is None:
                return 4, None, f"未知图类型：{ftype}"
            runs = [_load_run(e, fig_spec["split"], runs_dir, temp_dir) for e in fig_spec["runs"]]
            produced.append(fn(fig_spec, runs, fig_dir, command))
        for tab_spec in spec.get("tables", []) or []:
            runs = [_load_run(e, tab_spec["split"], runs_dir, temp_dir) for e in tab_spec["runs"]]
            produced.append(_make_table(tab_spec, runs, tab_dir, command, src_acc))
    except ReportInputError as exc:
        return 2, None, str(exc)

    rep_dir.mkdir(parents=True, exist_ok=True)
    report_path = rep_dir / f"{spec['report_id']}.md"
    lines = [f"# {spec.get('title', spec['report_id'])}", "",
             f"- 生成时间：{utc_now()}", f"- 命令：`{command}`", f"- code_commit：`{code_commit()}`",
             f"- schema_version：{SCHEMA_VERSION}", ""]
    if spec.get("notes"):
        lines += ["## 说明", str(spec["notes"]), ""]
    lines += ["## 图", ""]
    for p in produced:
        if p.suffix == ".png":
            lines.append(f"- `{p}`")
    lines += ["", "## 表", ""]
    for p in produced:
        if p.suffix == ".csv":
            lines.append(f"- `{p}`")
    lines += ["", "> 所有图/表均带旁挂 `.provenance.json`（command / sources / content_digest）。"]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0, report_path, f"{len([p for p in produced if p.suffix == '.png'])} 图 + " \
                           f"{len([p for p in produced if p.suffix == '.csv'])} 表 → {report_path}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M09 图表与报告（契约 §6.5 C9）")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--figures-dir", default=str(FIGURES_DIR))
    ap.add_argument("--tables-dir", default=str(TABLES_DIR))
    ap.add_argument("--reports-dir", default=str(REPORTS_DIR))
    args = ap.parse_args(argv)

    with RunLogger("report_" + Path(args.spec).stem) as log:
        cmd = "python -m analysis.report " + " ".join(argv if argv is not None else sys.argv[1:])
        code, out, summary = build_report(args.spec, args.figures_dir, args.tables_dir,
                                          args.reports_dir, command=cmd)
        if code == 0:
            log.log("artifact_written", path=str(out), msg=summary)
            print(summary)
        else:
            log.log("validate_failed" if code == 2 else "config_error", level="error", msg=summary)
            print(f"ERROR({code}): {summary}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
