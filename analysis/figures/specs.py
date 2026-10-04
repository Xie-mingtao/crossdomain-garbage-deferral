"""把 report spec 变成图（供 `analysis.report` 与 `tools/make_figures` 共用）。

与 `analysis.report` 的关系
---------------------------
`analysis.report` 已有 4 种图（risk_coverage / budget_accuracy / reliability / ood_roc），
但缺 F1（数据）、F6 直方图与失败案例、F7（效率）以及契约要求的 `manifest.csv`。
本模块补齐这些，并提供一个**统一的构造器分发表** `BUILDERS`。

设计决定
--------
- 不重写已有实现：`analysis.report` 的图继续用它自己的函数；本模块只补缺口，
  两者都登记到同一份 `artifacts/figures/manifest.csv`。
- `load_run` 统一走 `analysis.report._resolve_run` + `analysis.lib` 的温度/分数逻辑，
  避免"图里一套口径、表里另一套"。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.figures import builders as B
from analysis.figures.style import append_manifest, write_provenance
from analysis.lib.config import code_commit, utc_now
from analysis.lib.probs import aggregate_members
from analysis.metrics import _rank_score_for, resolve_temperature
from analysis.report import _resolve_run
from analysis.temperature import _read_run_scalars
from analysis.validate_artifact import content_digest


def load_run(entry: dict, split: str, runs_dir: Path = Path("artifacts/runs"),
             temp_dir: Path = Path("artifacts/temperatures"),
             metrics_dir: Path | None = None) -> dict:
    """加载一个 run 为绘图可用的 dict（含 probs / uncertainty / class_names）。

    比 `analysis.report._load_run` 多两样：
      - `class_names`：混淆矩阵/F1 图需要（从 npz 读取，不硬编码）；
      - `metrics`（可选）：若给了 `metrics_dir`，把该 run 对应的指标行附上，
        供带 CI 的柱状图使用。
    """
    npz = _resolve_run(entry, split, runs_dir)
    scal = _read_run_scalars(npz)
    ts = entry.get("ts_setting", "none")
    T, tf = resolve_temperature(npz.stem, scal["method"], scal["seed"], ts,
                                explicit_file=entry.get("temperature_file"),
                                temp_dir=temp_dir)
    with np.load(npz, allow_pickle=False) as d:
        labels = np.asarray(d["labels"]).astype(np.int64)
        logits = np.asarray(d["logits"]).astype(np.float64)
        class_names = ([str(x) for x in d["class_names"]]
                       if "class_names" in d.files else None)
        # sample_ids 必须带出来：OOD 失败案例图要按 sample_id 反查原始图片路径
        # （npz 里只有 id，rel_path 在 data/splits/samples.csv）
        sample_ids = ([str(x) for x in d["sample_ids"]]
                      if "sample_ids" in d.files else [])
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
        "keep": keep,
        "class_names": class_names,
        "sample_ids": sample_ids,
    }
    if metrics_dir is not None:
        out["metrics"] = load_metrics_rows(Path(metrics_dir), npz.stem, ts)
    return out


def load_metrics_rows(metrics_dir: Path, run_id: str, ts_setting: str = "none") -> dict:
    """从 `artifacts/metrics/<run_id>__<ts>.json` 取 {metric: row}；缺失返回 {}。"""
    import json
    f = Path(metrics_dir) / f"{run_id}__{ts_setting}.json"
    if not f.is_file():
        return {}
    try:
        payload = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for r in payload.get("rows") or []:
        if isinstance(r, dict) and r.get("metric"):
            out.setdefault(str(r["metric"]), r)
    return out


# ------------------------------------------------------- spec → 图的分发

def build_from_spec(fig_spec: dict, runs: list[dict], ood_runs: list[dict] | None,
                    command: str, figures_dir: Path = Path("artifacts/figures")) -> B.FigureResult:
    """按 `fig_spec["type"]` 分发到 builders；返回 FigureResult。"""
    ftype = fig_spec.get("type")
    fid = fig_spec.get("id") or f"fig_{ftype}"
    split = fig_spec.get("split", "")
    title = fig_spec.get("title")
    kw = {"command": command, "fig_id": fid, "split": split, "title": title}

    if ftype == "reliability":
        res = B.build_reliability(runs, n_bins=int(fig_spec.get("n_bins", 15)), **kw)
    elif ftype == "risk_coverage":
        res = B.build_risk_coverage(runs, **kw)
    elif ftype == "queue_error":
        res = B.build_queue_error(runs, **kw)
    elif ftype == "ece_bars":
        res = B.build_ece_bars(runs, n_bins=int(fig_spec.get("n_bins", 15)), **kw)
    elif ftype == "confusion":
        if len(runs) != 1:
            raise ValueError("confusion 图一次只能画一个 run（runs 长度必须为 1）")
        res = B.build_confusion(runs[0], **kw)
    elif ftype == "ood_hist":
        res = B.build_ood_hist(runs, ood_runs, bins=int(fig_spec.get("bins", 30)), **kw)
    elif ftype == "ood_roc":
        res = B.build_ood_roc(runs, ood_runs or [], **kw)
    elif ftype == "class_dist":
        res = B.build_class_dist(Path(fig_spec.get("samples_csv",
                                                   "data/splits/samples.csv")),
                                 command=command, fig_id=fid, title=title)
    elif ftype == "efficiency":
        res = B.build_efficiency(Path(fig_spec.get("eff_path",
                                                  "artifacts/tables/e7_efficiency.json")),
                                 command=command, fig_id=fid, title=title)
    elif ftype == "budget_accuracy":
        budgets = fig_spec.get("budgets")
        res = B.build_budget_accuracy(
            runs, split=split, command=command, fig_id=fid, title=title,
            **({"budgets": tuple(float(x) for x in budgets)} if budgets else {}))
    elif ftype == "ood_failure_cases":
        if not ood_runs:
            raise ValueError("ood_failure_cases 需要 ood_runs（ood_test 产物）")
        res = B.build_ood_failure_cases(
            runs, ood_runs,
            Path(fig_spec.get("raw_root", "data/raw")),
            Path(fig_spec.get("samples_csv", "data/splits/samples.csv")),
            split=split, command=command, fig_id=fid, title=title,
            top_k=int(fig_spec.get("top_k", 5)))
    elif ftype == "sample_grid":
        res = B.build_sample_grid(Path(fig_spec.get("samples_csv",
                                                    "data/splits/samples.csv")),
                                  Path(fig_spec.get("raw_root", "data/raw")),
                                  split=fig_spec.get("split", "src_train"),
                                  per_class=int(fig_spec.get("per_class", 4)),
                                  command=command, fig_id=fid, title=title)
    else:
        raise ValueError(f"未知图类型：{ftype}（支持：reliability/risk_coverage/queue_error/"
                         f"ece_bars/confusion/ood_hist/ood_roc/class_dist/sample_grid/"
                         f"efficiency/budget_accuracy/ood_failure_cases）")

    # 把图移入指定目录（builders 固定写 artifacts/figures）
    moved: list[Path] = []
    for p in res.outputs:
        target = Path(figures_dir) / p.name
        if p.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
            try:
                p.unlink()
            except OSError:
                pass
        moved.append(target)
    res.outputs = moved
    return res


def emit_provenance_and_manifest(res: B.FigureResult, script: str, command: str,
                                 manifest_path: Path = Path("artifacts/figures/manifest.csv"),
                                 extra: dict | None = None) -> None:
    """写旁挂 provenance 并登记 manifest（同 fig_id 覆盖，保证幂等）。"""
    payload = {
        "schema_version": "1.0.0",
        "kind": "figure",
        "id": res.fig_id,
        "script": script,
        "command": command,
        "code_commit": code_commit(),
        "created_at": utc_now(),
        "outputs": [str(p) for p in res.outputs],
        "sources": res.sources,
        "extra": {**res.extra, **(extra or {})},
    }
    write_provenance(res.png, payload)
    append_manifest(manifest_path, [{
        "fig_id": res.fig_id,
        "script": script,
        "command": command,
        "output": str(res.png),
        "source_run_ids": ";".join(sorted({str(s.get("run_id")) for s in res.sources
                                           if s.get("run_id")})),
        "generated_at": payload["created_at"],
        "type": res.extra.get("type", ""),
        "n": res.extra.get("n", ""),
        "n_id": res.extra.get("n_id", ""),
        "n_ood": res.extra.get("n_ood", ""),
        "code_commit": payload["code_commit"],
    }])
