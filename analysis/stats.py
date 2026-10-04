"""M08：配对 bootstrap 统计检验（契约 §5 S1–S5；docs\\07 §12）。

产物：`artifacts/stats/<report_id>.json`，字段与契约 §5 一致。

规则（不得擅改）
----------------
- 配对重采样（同一样本索引同时作用于 A、B），`paired=true` 恒定（S1）。
- `resamples` 默认 1000；`seed` 默认 12345；两者都写入产物（S2）。
- `verdict` ∈ {significant, not_significant, inconclusive}；判据 = 差值 95% CI 不跨 0；
  另按 docs\\07 §12.1 实现"CI 宽度 > 0.5×|点估计| → inconclusive"。
- `orientation` 必须写入产物（docs\\07 §12.2）：越大越好 → delta=B-A；越小越好 → delta=A-B。
- 不做多重比较校正（S4）。

支持指标：accuracy / macro_f1 / aurc / risk@covK / acc@covK / queue_error@covK /
coverage@{95,90}acc / ece_15bin / ece_10quantile / mce_15bin / nll / brier /
sys_acc@B / auto_acc@B。OOD 类（auroc/fpr@95tpr）请用 `analysis.metrics` 行内 CI。

CLI
---
    python -m analysis.stats --spec configs/stats/<name>.yaml
退出码：0 成功；2 输入/校验失败；4 配置非法。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from analysis.lib.calibration import brier, ece, mce, nll
from analysis.lib.ood import auroc, fpr_at_tpr
from analysis.lib.runlog import RunLogger, write_json_atomic
from analysis.lib.selective import (
    aurc,
    auto_accuracy,
    coverage_for_accuracy,
    queue_error_at_coverage,
    risk_at_coverage,
    system_accuracy,
)
from analysis.lib.stats import paired_bootstrap
from analysis.metrics import MetricsInputError, _macro_f1, _rank_score_for, _read_npz, resolve_temperature
from analysis.lib.probs import aggregate_members

SCHEMA_VERSION = "1.0.0"
RUNS_DIR = Path("artifacts/runs")
STATS_DIR = Path("artifacts/stats")
ALLOWED_SPEC_KEYS = {
    "report_id", "split", "subset", "metric", "a", "b", "resamples", "seed",
    "orientation", "human_acc", "temperature_dir", "runs_dir", "notes",
}
SIDE_KEYS = {"run_id", "npz", "method", "seed", "ts_setting", "temperature_file"}


def _build_metric(name: str, human_acc: float):
    """返回 (orientation, fn, 说明)。fn 接受按需的关键字数组。"""
    if name == "accuracy":
        return "higher_better", lambda correct: float(np.mean(correct)), "accuracy"
    if name == "macro_f1":
        return "higher_better", lambda labels, pred: _macro_f1(labels, pred), "macro_f1"
    if name == "aurc":
        return "lower_better", lambda uncertainty, correct: aurc(uncertainty, correct), "AURC(kept-set)"
    if name == "ece_15bin":
        return "lower_better", lambda conf, correct: ece(conf, correct, n_bins=15), "ECE 15 等宽"
    if name == "ece_10quantile":
        return "lower_better", lambda conf, correct: ece(conf, correct, n_bins=10, scheme="quantile",
                                                        merge_small=False), "ECE 10 等频"
    if name == "mce_15bin":
        return "lower_better", lambda conf, correct: mce(conf, correct, n_bins=15), "MCE 15 等宽"
    if name == "nll":
        return "lower_better", lambda probs, labels: nll(probs, labels), "NLL"
    if name == "brier":
        return "lower_better", lambda probs, labels: brier(probs, labels), "Brier"
    m = re.fullmatch(r"risk@cov(\d+)", name)
    if m:
        k = int(m.group(1)) / 100.0
        return "lower_better", lambda uncertainty, correct, k=k: risk_at_coverage(uncertainty, correct, k), name
    m = re.fullmatch(r"acc@cov(\d+)", name)
    if m:
        k = int(m.group(1)) / 100.0
        return "higher_better", lambda uncertainty, correct, k=k: 1.0 - risk_at_coverage(uncertainty, correct, k), name
    m = re.fullmatch(r"queue_error@cov(\d+)", name)
    if m:
        k = int(m.group(1)) / 100.0
        return "lower_better", lambda uncertainty, correct, k=k: queue_error_at_coverage(uncertainty, correct, k), name
    m = re.fullmatch(r"coverage@(\d+)acc", name)
    if m:
        t = int(m.group(1)) / 100.0
        return "higher_better", lambda uncertainty, correct, t=t: (
            (coverage_for_accuracy(uncertainty, correct, t) or {}).get("coverage", np.nan)), name
    m = re.fullmatch(r"sys_acc@(\d+)", name)
    if m:
        b = int(m.group(1)) / 100.0
        return "higher_better", lambda uncertainty, correct, b=b: system_accuracy(
            auto_accuracy(uncertainty, correct, b), b, human_acc), name
    m = re.fullmatch(r"auto_acc@(\d+)", name)
    if m:
        b = int(m.group(1)) / 100.0
        return "higher_better", lambda uncertainty, correct, b=b: auto_accuracy(uncertainty, correct, b), name
    if name in ("auroc", "fpr@95tpr"):
        raise MetricsInputError(f"{name} 属于 ood_vs_in6 口径，M08 不做配对比较（请用 metrics 行内 CI）")
    raise MetricsInputError(f"不支持的 metric={name!r}")


def _resolve_side(side: dict, spec: dict, runs_dir: Path) -> Path:
    """把 spec 的一侧解析成 .npz 路径。

    支持三种写法（与 `analysis.report._resolve_run` 保持一致，避免同一仓库两套语义）：
      1. `{npz: <路径>}`           —— 直接给路径
      2. `{run_id: <id>}`          —— 直接给产物 id
      3. `{method: m, seed: s}`    —— **选择器**：按 (method, split, seed) 在 index.csv
         或 runs_dir 里找。E3（同方法不同 ts 口径对比）必须用这种写法，因为两侧是
         同一个 run_id、只是 ts_setting 不同；只支持 run_id 会让全部 E3 spec 失败。
    """
    if "npz" in side:
        p = Path(side["npz"])
    elif "run_id" in side:
        p = runs_dir / f"{side['run_id']}.npz"
    elif "method" in side and "seed" in side:
        from analysis.lib.runindex import resolve_run
        rid = resolve_run(runs_dir, side["method"], spec.get("split", ""), int(side["seed"]))
        if rid is None:
            raise MetricsInputError(
                f"按选择器找不到产物：method={side['method']} seed={side['seed']} "
                f"split={spec.get('split')}（检查 artifacts/runs/index.csv）")
        p = runs_dir / f"{rid}.npz"
    else:
        raise MetricsInputError(f"对比侧必须给出 run_id / npz / (method+seed)：{side}")
    if not p.exists():
        raise MetricsInputError(f"产物不存在：{p}")
    return p


def _temperature_for_side(side: dict, spec: dict, run: dict, npz: Path, temp_dir: Path):
    ts = side.get("ts_setting", "none")
    T, tf = resolve_temperature(npz.stem, run["method"], run["seed"], ts,
                                explicit_file=side.get("temperature_file"), temp_dir=temp_dir)
    return ts, T, tf


def _side_arrays(npz: Path, side: dict, spec: dict, temp_dir: Path) -> dict:
    run = _read_npz(npz)
    if split_name(run["split_id"]) != spec["split"]:
        raise MetricsInputError(f"{npz} 的 split={split_name(run['split_id'])} != spec {spec['split']}")
    ts, T, tf = _temperature_for_side(side, spec, run, npz, temp_dir)
    labels = run["labels"]
    if np.any(labels < 0):
        raise MetricsInputError(f"{npz} 含 OOD 样本，不能进入 in6 配对检验")
    p = aggregate_members(run["logits"], T=T)
    pred = np.argmax(p, axis=1)
    conf = p.max(axis=1)
    u = _rank_score_for(run["method"], run["logits"], T)
    return {
        "run_id": npz.stem, "method": run["method"], "seed": run["seed"], "ts_setting": ts,
        "temperature_file": None if tf is None else str(tf), "T": T, "n": int(labels.size),
        "arrays": {"correct": (pred == labels).astype(np.float64), "labels": labels,
                   "pred": pred, "conf": conf, "probs": p, "uncertainty": u},
    }


def split_name(sid: int) -> str:
    from analysis.validate_artifact import SPLIT_NAMES
    return SPLIT_NAMES[sid]


def run_stats(spec_path: str | Path, out_dir: str | Path = STATS_DIR,
              command: str = "") -> tuple[int, Path | None, str]:
    spec_p = Path(spec_path)
    if not spec_p.exists():
        return 4, None, f"spec 不存在：{spec_p}"
    try:
        spec = yaml.safe_load(spec_p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return 4, None, f"spec 解析失败：{exc}"
    if not isinstance(spec, dict):
        return 4, None, "spec 必须是映射"
    unknown = set(spec) - ALLOWED_SPEC_KEYS
    if unknown:
        return 4, None, f"spec 含未知键：{sorted(unknown)}"
    for key in ("report_id", "split", "subset", "metric", "a", "b"):
        if key not in spec:
            return 4, None, f"spec 缺少必填键：{key}"
    for side_key in ("a", "b"):
        side = spec[side_key]
        if not isinstance(side, dict):
            return 4, None, f"spec.{side_key} 必须是映射"
        bad = set(side) - SIDE_KEYS
        if bad:
            return 4, None, f"spec.{side_key} 含未知键：{sorted(bad)}"

    resamples = int(spec.get("resamples", 1000))
    seed = int(spec.get("seed", 12345))
    human_acc = float(spec.get("human_acc", 1.0))
    runs_dir = Path(spec.get("runs_dir", RUNS_DIR))
    temp_dir = Path(spec.get("temperature_dir", "artifacts/temperatures"))
    try:
        orientation, metric_fn, metric_desc = _build_metric(spec["metric"], human_acc)
    except MetricsInputError as exc:
        return 4, None, str(exc)
    if spec.get("orientation"):
        if spec["orientation"] not in ("higher_better", "lower_better"):
            return 4, None, f"orientation 非法：{spec['orientation']}"
        orientation = spec["orientation"]

    try:
        npz_a = _resolve_side(spec["a"], spec, runs_dir)
        npz_b = _resolve_side(spec["b"], spec, runs_dir)
        side_a = _side_arrays(npz_a, spec["a"], spec, temp_dir)
        side_b = _side_arrays(npz_b, spec["b"], spec, temp_dir)
    except MetricsInputError as exc:
        return 2, None, str(exc)
    if side_a["n"] != side_b["n"]:
        return 2, None, f"两侧样本数不同（{side_a['n']} vs {side_b['n']}），无法配对"
    if not np.array_equal(side_a["arrays"]["labels"], side_b["arrays"]["labels"]):
        return 2, None, "两侧标签序列不同（非同一样本集），配对 bootstrap 不成立（S1）"

    a_arrays, b_arrays = side_a["arrays"], side_b["arrays"]
    keys = sorted(set(a_arrays) | set(b_arrays))
    need = _needed_keys(spec["metric"])
    keys = [k for k in keys if k in need]
    point_a = float(metric_fn(**{k: a_arrays[k] for k in keys}))
    point_b = float(metric_fn(**{k: b_arrays[k] for k in keys}))
    delta_point = (point_b - point_a) if orientation == "higher_better" else (point_a - point_b)
    min_effect = 0.25 * abs(delta_point) if np.isfinite(delta_point) and delta_point != 0 else 0.0

    result = paired_bootstrap(metric_fn, {k: a_arrays[k] for k in keys},
                              {k: b_arrays[k] for k in keys},
                              n_resamples=resamples, seed=seed, orientation=orientation,
                              min_effect=min_effect)
    lo = result["bootstrap"]["ci_low"]
    hi = result["bootstrap"]["ci_high"]
    verdict = result["verdict"]
    rule = result["verdict_rule"]
    if not (np.isfinite(delta_point) and np.isfinite(lo) and np.isfinite(hi)):
        verdict = "inconclusive"
        rule = "点估计或 CI 非有限（含 null），不做方向性结论"

    payload = {
        "schema_version": SCHEMA_VERSION,
        "report_id": str(spec["report_id"]),
        "command": command,
        "comparison": {
            "a": {"run_id": side_a["run_id"], "method": side_a["method"], "ts_setting": side_a["ts_setting"]},
            "b": {"run_id": side_b["run_id"], "method": side_b["method"], "ts_setting": side_b["ts_setting"]},
        },
        "split": spec["split"], "subset": spec["subset"], "metric": spec["metric"],
        "metric_description": metric_desc,
        "n": side_a["n"],
        "point": {"a": point_a, "b": point_b, "delta": delta_point},
        "bootstrap": {"resamples": resamples, "seed": seed, "paired": True,
                      "ci_low": float(lo), "ci_high": float(hi),
                      "ci_method": result["bootstrap"]["ci_method"]},
        "orientation": orientation,
        "verdict": verdict,
        "verdict_rule": rule,
        "temperature": {"a": side_a["temperature_file"], "b": side_b["temperature_file"]},
    }
    out = Path(out_dir) / f"{spec['report_id']}.json"
    write_json_atomic(out, payload)
    return 0, out, f"{spec['report_id']}: delta={delta_point:+.4f} CI=[{lo:.4f},{hi:.4f}] → {verdict}"


def _needed_keys(metric: str) -> set:
    if metric in ("accuracy",):
        return {"correct"}
    if metric in ("macro_f1",):
        return {"labels", "pred"}
    if metric in ("nll", "brier"):
        return {"probs", "labels"}
    if metric.startswith("ece") or metric.startswith("mce"):
        return {"conf", "correct"}
    return {"uncertainty", "correct"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M08 配对 bootstrap 统计检验（契约 §5）")
    ap.add_argument("--spec", required=True, help="YAML spec（configs/stats/*.yaml）")
    ap.add_argument("--out", default=str(STATS_DIR))
    args = ap.parse_args(argv)

    spec_p = Path(args.spec)
    with RunLogger("stats_" + spec_p.stem) as log:
        cmd = "python -m analysis.stats " + " ".join(argv if argv is not None else sys.argv[1:])
        code, out, summary = run_stats(args.spec, args.out, command=cmd)
        if code == 0:
            log.log("artifact_written", path=str(out), msg=summary)
            print(summary)
        else:
            log.log("validate_failed" if code == 2 else "config_error", level="error", msg=summary)
            print(f"ERROR({code}): {summary}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
