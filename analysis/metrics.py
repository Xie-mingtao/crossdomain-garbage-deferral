"""M07：全指标长表（契约 §4；docs\\07 §3–§12）。

产出：`artifacts/metrics/<run_id>__<ts>.json`，一行 = (method, ts_setting, split, metric)。

关键口径（不得擅改）
--------------------
- 概率：`p = mean_M softmax(z_m / T)`（契约 P1–P3），T 由同方法温度文件提供（T7）。
- rank score：`msp`=1-max p；`mcd`=预测熵 H(p)；`ens`=成员互信息 I（docs\\07 §3.2）。
- AURC / risk@cov / acc@cov 一律 **kept-set** 口径（E-001）；`queue_error` 不参与 AURC。
- `coverage@95acc` / `coverage@90acc` 必须带 `k_support` 与 `low_support`（<30）。
- 精度/校准/弃权类指标一律先过滤 `labels == -1`（docs\\07 §11.2 硬断言）。
- 跨方法对比公平性由调用方保证同 `ts_setting`（契约 §4）；本模块把 ts 写进产物便于核对。

CLI
---
    python -m analysis.metrics --run-id <id> --ts {none,src,tgt_oracle} [--config configs/metrics.yaml]
退出码：0 成功；2 输入/校验失败；4 配置非法。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from analysis.lib.calibration import brier, ece, mce, nll
from analysis.lib.config import code_commit, project_path, utc_now
from analysis.lib.ood import auroc, fpr_at_tpr
from analysis.lib.probs import aggregate_members, mutual_information, rank_score, to_probs
from analysis.lib.runlog import RunLogger, write_json_atomic
from analysis.lib.stats import bootstrap_ci_stratified
from analysis.lib.selective import (
    aurc,
    auto_accuracy,
    coverage_for_accuracy,
    queue_error_at_coverage,
    random_aurc,
    risk_at_coverage,
    system_accuracy,
)
from analysis.temperature import _find_val_run as _find_index_run
from analysis.validate_artifact import RUNS_DIR, SPLIT_NAMES, _scalar_str

SCHEMA_VERSION = "1.0.0"
METRICS_DIR = Path("artifacts/metrics")

# 关键指标：这些指标"声称算了 CI 却拿到 null"时必须 WARN（docs\\09 §10；不得静默通过）。
KEY_METRICS = frozenset({
    "accuracy", "macro_f1", "aurc", "ece_15bin", "ece_10quantile", "mce_15bin",
    "nll", "brier", "auroc", "fpr@95tpr",
})
KEY_METRIC_PREFIXES = ("risk@cov", "acc@cov", "coverage@", "auto_acc@", "sys_acc@",
                       "queue_error@", "loss_recovered@")

_BOOTSTRAP_STATE: dict = {"count": 0, "first_error": None, "warnings": []}


def _is_key_metric(name: str) -> bool:
    return name in KEY_METRICS or name.startswith(KEY_METRIC_PREFIXES)


def _reset_bootstrap_state() -> None:
    _BOOTSTRAP_STATE.update(count=0, first_error=None, warnings=[])


def _note_bootstrap_error(exc: BaseException) -> None:
    """记录一次被吞掉的 bootstrap 重采样异常（评审 08 §3.5）。"""
    _BOOTSTRAP_STATE["count"] += 1
    if _BOOTSTRAP_STATE["first_error"] is None:
        _BOOTSTRAP_STATE["first_error"] = f"{type(exc).__name__}: {exc}"


def _warn(msg: str) -> None:
    if msg not in _BOOTSTRAP_STATE["warnings"]:
        _BOOTSTRAP_STATE["warnings"].append(msg)


def _check_ci(metric: str, ci) -> None:
    """关键指标声称有 CI 却拿到 null -> WARN（docs\\09 §10）。"""
    if ci is None or not _is_key_metric(metric):
        return
    if ci[0] is None or ci[1] is None:
        _warn(f"关键指标 {metric} 的 95% CI 为 null（仅有点估计，不得据此下结论）")


def last_warnings() -> list[str]:
    """最近一次 compute_metrics 产生的 WARN 列表（CLI 与冒烟脚本据此打印）。"""
    return list(_BOOTSTRAP_STATE["warnings"])


class MetricsInputError(RuntimeError):
    """输入/产物校验失败（退出码 2）。"""


def _read_npz(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as data:
        method = _scalar_str(data["method"])
        seed = int(np.asarray(data["seed"]).reshape(-1)[0])
        split_ids = sorted({int(x) for x in np.asarray(data["split_id"]).reshape(-1)})
        if len(split_ids) != 1:
            raise MetricsInputError(f"{npz_path} 不是单一 split 产物：{split_ids}")
        out = {
            "method": method,
            "seed": seed,
            "split_id": split_ids[0],
            "labels": np.asarray(data["labels"]).astype(np.int64),
            "logits": np.asarray(data["logits"]).astype(np.float64),
        }
    return out


def resolve_temperature(run_id: str, method: str, seed: int, ts_setting: str,
                        explicit_file: str | Path | None = None,
                        temp_dir: str | Path = "artifacts/temperatures") -> tuple[float | None, Path | None]:
    """按 T7 找同方法温度文件并取 T；none 返回 (None, None)。

    查找顺序：`<run_id>.json` → 同 (method, seed) 的唯一温度文件（见 DECISIONS 的解释）。
    多个候选时必须显式 `--temperature-file`，不允许猜测。
    """
    if ts_setting == "none":
        return None, None
    if ts_setting not in ("src", "tgt_oracle"):
        raise MetricsInputError(f"未知 ts_setting={ts_setting!r}")
    key = "T_src" if ts_setting == "src" else "T_tgt_oracle"
    if explicit_file:
        path = Path(explicit_file)
        if not path.exists():
            raise MetricsInputError(f"温度文件不存在：{path}")
        candidates = [path]
    else:
        exact = project_path(temp_dir) / f"{run_id}.json"
        candidates = [exact] if exact.exists() else []
        if not candidates:
            for p in sorted(project_path(temp_dir).glob("*.json")):
                try:
                    meta = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if meta.get("method") == method and int(meta.get("seed", -1)) == seed:
                    candidates.append(p)
            candidates = list(dict.fromkeys(candidates))
    if not candidates:
        raise MetricsInputError(f"找不到 {method}/seed={seed} 的温度文件（ts={ts_setting}）")
    if len(candidates) > 1:
        raise MetricsInputError(f"温度文件不唯一：{[str(p) for p in candidates]}；请用 --temperature-file 指定")
    meta = json.loads(candidates[0].read_text(encoding="utf-8"))
    member = (meta.get("members") or [{}])[0]
    T = member.get(key)
    if T is None:
        raise MetricsInputError(f"温度文件中 {key} 为 null（{candidates[0]}）")
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise MetricsInputError(f"温度非法：{T}")
    return T, candidates[0]


def _rank_score_for(method: str, logits: np.ndarray, T: float | None) -> np.ndarray:
    """E5（选择性预测）用的**方法专属**不确定性分数，越大越不确定。

    口径见 docs\\07 §3.2：msp 用最大软概率的补、mcd 用预测熵、ens 用成员互信息。
    三者量纲不同是**有意为之**（各方法的最优弃权信号不同），但因此
    **不能跨方法混用来做 OOD 判别**——那需要同一量纲，见 `_ood_score`。
    """
    if method == "msp":
        return rank_score(aggregate_members(logits, T=T), "msp")
    if method == "mcd":
        return rank_score(aggregate_members(logits, T=T), "pe")
    if method == "ens":
        return mutual_information(to_probs(logits, T=T))
    raise MetricsInputError(f"未知 method={method!r}")


def _ood_score(logits: np.ndarray, T: float | None = None) -> np.ndarray:
    """E6（OOD 拒识）用的**统一**分数：`1 - max_c p`，越大越可能是 OOD。

    为什么必须独立于 `_rank_score_for`：docs\\07 §8.1 规定拒识分数就是 `1 - max_c p`，
    **对所有方法同一口径**。而 §3.2 的方法专属分数（mcd 的预测熵 ∈ [0, log 6]、
    ens 的互信息）与 ID 侧的 `1 - max_c p` ∈ [0, 1] **量纲和方向都不同**：

      - 直接把两者放进 AUROC 会得到虚高甚至接近 1.0 的假结果
        （实测：mcd 在 T≈78 时 OOD 侧均值 1.79 vs ID 侧 0.83，AUROC 被抬到 1.000）；
      - 这不是"模型更强"，而是**比较了两种不同的量**。

    本函数只做 `1 - max_c p`，T 仅决定是否对 logits 做温度缩放。
    """
    p = aggregate_members(logits, T=T)
    return (1.0 - p.max(axis=1)).astype(np.float64)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """固定 6 类的 macro-F1（零除保护，与 sklearn 同式）。"""
    f1s = []
    for c in range(6):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return float(np.mean(f1s))


def _bootstrap_ci(fn, resamples: int, seed: int, *arrays) -> tuple[float | None, float | None]:
    """单样本/配对 bootstrap CI。

    硬前提：所有数组**长度相同**（同一批样本的不同列）。两样本指标（AUROC、FPR@95TPR）
    必须改用 `_bootstrap_ci_stratified`——对长度不同的数组套用同一套索引会越界，
    曾导致 OOD 指标 CI 恒为 null（评审 08 §3.2）。
    """
    n = len(np.asarray(arrays[0]))
    if any(len(np.asarray(a)) != n for a in arrays):
        _note_bootstrap_error(ValueError(
            f"数组长度不一致 {[len(np.asarray(a)) for a in arrays]}；"
            "两样本指标请用 _bootstrap_ci_stratified"))
        return None, None
    if resamples <= 0 or n == 0:
        return None, None
    rng = np.random.default_rng(seed)
    vals = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        idx = rng.integers(0, n, size=n)
        try:
            vals[i] = float(fn(*[np.asarray(a)[idx] for a in arrays]))
        except Exception as exc:                              # noqa: BLE001
            _note_bootstrap_error(exc)
            vals[i] = np.nan
    vals = vals[np.isfinite(vals)]
    if vals.size < max(10, resamples // 10):
        return None, None
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _bootstrap_ci_stratified(fn, arrays, resamples: int,
                             seed: int) -> tuple[float | None, float | None]:
    """两样本指标（AUROC / FPR@95TPR）的分层 bootstrap CI（docs\\07 §12.1）。

    arrays = [(id_scores, n_id), (ood_scores, n_ood)]：每层各自独立重采样后拼接。
    """
    return bootstrap_ci_stratified(fn, arrays, n_resamples=resamples, seed=seed,
                                   on_error=_note_bootstrap_error)


def _row(method: str, ts: str, split: str, subset: str, metric: str, value,
         n: int, seed: int, resamples: int, ci=None, **extra) -> dict:
    _check_ci(metric, ci)
    out = {
        "method": method, "ts_setting": ts, "split": split, "subset": subset,
        "metric": metric,
        "value": None if value is None else float(value),
        "n": int(n),
        "ci_low": None, "ci_high": None,
        "ci_method": "none" if (value is None or ci is None) else "bootstrap",
        "ci_resamples": int(resamples) if (value is not None and ci is not None) else 0,
        "seed": int(seed),
    }
    if ci is not None:
        out["ci_low"] = None if ci[0] is None else float(ci[0])
        out["ci_high"] = None if ci[1] is None else float(ci[1])
    out.update(extra)
    return out


def _resolve_src_acc(method: str, seed: int, ts_setting: str,
                     index_path: str | Path = "artifacts/runs/index.csv",
                     runs_dir: Path = RUNS_DIR) -> float | None:
    """为 loss_recovered 找同方法同 seed 的 src_test 精度（同 ts 口径）。"""
    src_run = _find_index_run(method, seed, "src_test", Path(index_path), runs_dir)
    if src_run is None:
        return None
    mpath = METRICS_DIR / f"{src_run.stem}__{ts_setting}.json"
    if not mpath.exists():
        return None
    try:
        payload = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for r in payload.get("rows", []):
        if r.get("metric") == "accuracy" and r.get("subset") == "in6":
            v = r.get("value")
            return None if v is None else float(v)
    return None


def compute_metrics(run_id: str, ts_setting: str = "none",
                    config_path: str | Path = "configs/metrics.yaml",
                    out_dir: str | Path = "artifacts/metrics",
                    temperature_file: str | Path | None = None,
                    ood_run_id: str | None = None,
                    ood_npz: str | Path | None = None,
                    run_npz: str | Path | None = None,
                    index_path: str | Path = "artifacts/runs/index.csv",
                    temp_dir: str | Path = "artifacts/temperatures",
                    command: str = "") -> tuple[int, Path | None, str]:
    """执行一次指标计算；返回 (exit_code, 输出路径或 None, 摘要文本)。"""
    import yaml

    _reset_bootstrap_state()

    cfg_path = Path(config_path)
    cfg: dict = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return 4, None, f"配置必须是映射：{cfg_path}"
        cfg = raw
    allowed = {"data_root", "artifacts_root", "bootstrap", "coverage_points", "budgets",
               "accuracy_targets", "calibration", "human_acc", "src_acc", "efficiency_file"}
    unknown = set(cfg) - allowed
    if unknown:
        return 4, None, f"配置含未知键：{sorted(unknown)}"

    bs = cfg.get("bootstrap") or {}
    resamples = int(bs.get("resamples", 1000))
    bs_seed = int(bs.get("seed", 12345))
    covs = [float(x) for x in cfg.get("coverage_points", [0.05, 0.10, 0.20, 0.50])]
    budgets = [float(x) for x in cfg.get("budgets", [0.05, 0.10, 0.15, 0.20, 0.30, 0.50])]
    acc_targets = [float(x) for x in cfg.get("accuracy_targets", [0.95, 0.90])]
    cal = cfg.get("calibration") or {}
    primary_bins = int(cal.get("primary_bins", 15))
    secondary_bins = int(cal.get("secondary_bins", 10))
    human_acc = float(cfg.get("human_acc", 1.0))

    npz = Path(run_npz) if run_npz else RUNS_DIR / f"{run_id}.npz"
    effective_id = run_id if run_npz is None else npz.stem
    runs_dir = Path(run_npz).parent if run_npz is not None else RUNS_DIR
    if not npz.exists():
        return 2, None, f"产物不存在：{npz}"
    try:
        run = _read_npz(npz)
        T, tfile = resolve_temperature(effective_id, run["method"], run["seed"],
                                       ts_setting, temperature_file, temp_dir=temp_dir)
    except MetricsInputError as exc:
        return 2, None, str(exc)

    method, seed, sid = run["method"], run["seed"], run["split_id"]
    split_name = SPLIT_NAMES[sid]
    labels = run["labels"]
    logits = run["logits"]
    p = aggregate_members(logits, T=T)
    pred = np.argmax(p, axis=1)
    conf = p.max(axis=1)
    keep = labels >= 0
    n = int(keep.sum())
    if n == 0:
        # 站在 ood_test 产物上调用时，委托到配对的 tgt_test 产物（ID 侧固定为 tgt_test，docs\\07 §8.1）
        if sid == SPLIT_NAMES.index("ood_test"):
            companion = _find_index_run(method, seed, "tgt_test", Path(index_path), runs_dir)
            if companion is not None and Path(companion).exists():
                return compute_metrics(run_id=Path(companion).stem, ts_setting=ts_setting,
                                       config_path=config_path, out_dir=out_dir,
                                       temperature_file=temperature_file, ood_run_id=None,
                                       ood_npz=npz, run_npz=companion, index_path=index_path,
                                       temp_dir=temp_dir, command=command)
        return 2, None, f"{split_name} 没有 in6 样本（该产物仅含 OOD）；OOD 指标请用 tgt_test 产物计算"
    y = labels[keep]
    y_hat = pred[keep]
    conf_k = conf[keep]
    correct = (y_hat == y).astype(np.float64)
    u_all = _rank_score_for(method, logits, T)
    u = u_all[keep]
    err_all = float(1.0 - correct.mean())

    rows: list[dict] = []
    meta: dict = {}
    tf = str(tfile) if tfile else None

    def add(metric: str, value, ci, **extra):
        rows.append(_row(method, ts_setting, split_name, "in6", metric, value, n,
                         bs_seed, resamples, ci=ci, temperature_file=tf, **extra))

    # ---------- 精度 ----------
    acc = float(correct.mean())
    add("accuracy", acc, _bootstrap_ci(lambda c: float(np.mean(c)), resamples, bs_seed, correct))
    add("macro_f1", _macro_f1(y, y_hat),
        _bootstrap_ci(lambda a, b: _macro_f1(a, b), resamples, bs_seed, y, y_hat))

    # ---------- 校准（ECE 必须落 bin 信息，docs\\07 §4.1） ----------
    ece_val, bin_info = ece(conf_k, correct, n_bins=primary_bins, scheme="equal_width",
                            merge_small=True, return_info=True)
    meta["ece_15bin"] = bin_info.to_meta() if bin_info else None
    add("ece_15bin", ece_val,
        _bootstrap_ci(lambda c, ok: ece(c, ok, n_bins=primary_bins), resamples, bs_seed, conf_k, correct))
    ece_q = ece(conf_k, correct, n_bins=secondary_bins, scheme="quantile", merge_small=False)
    meta["ece_10quantile"] = {"n_bins_used": secondary_bins, "bin_edges": None, "bin_counts": None}
    add("ece_10quantile", ece_q,
        _bootstrap_ci(lambda c, ok: ece(c, ok, n_bins=secondary_bins, scheme="quantile", merge_small=False),
                      resamples, bs_seed, conf_k, correct))
    add("mce_15bin", mce(conf_k, correct, n_bins=primary_bins),
        _bootstrap_ci(lambda c, ok: mce(c, ok, n_bins=primary_bins), resamples, bs_seed, conf_k, correct))
    pk = p[keep]
    add("nll", nll(pk, y), _bootstrap_ci(lambda q, z: nll(q, z), resamples, bs_seed, pk, y))
    add("brier", brier(pk, y), _bootstrap_ci(lambda q, z: brier(q, z), resamples, bs_seed, pk, y))

    # ---------- 选择性预测（kept-set）+ 预算弃权 ----------
    aurc_val = aurc(u, correct)
    add("aurc", aurc_val,
        _bootstrap_ci(lambda uu, cc: aurc(uu, cc), resamples, bs_seed, u, correct))
    add("err_all_baseline", err_all, None)
    add("random_aurc_reference", random_aurc(correct), None)
    for cov in covs:
        tag = int(round(cov * 100))
        add(f"risk@cov{tag}", risk_at_coverage(u, correct, cov),
            _bootstrap_ci(lambda uu, cc, k=cov: risk_at_coverage(uu, cc, k), resamples, bs_seed, u, correct))
        add(f"acc@cov{tag}", 1.0 - risk_at_coverage(u, correct, cov),
            _bootstrap_ci(lambda uu, cc, k=cov: 1.0 - risk_at_coverage(uu, cc, k),
                          resamples, bs_seed, u, correct))
        add(f"queue_error@cov{tag}", queue_error_at_coverage(u, correct, cov),
            _bootstrap_ci(lambda uu, cc, k=cov: queue_error_at_coverage(uu, cc, k),
                          resamples, bs_seed, u, correct))
    for target in acc_targets:
        name = f"coverage@{int(round(target * 100))}acc"
        hit = coverage_for_accuracy(u, correct, target)
        if hit is None:
            rows.append(_row(method, ts_setting, split_name, "in6", name, None, n, bs_seed,
                             resamples, ci=None, k_support=None, low_support=None, temperature_file=tf))
        else:
            # ⚠️ 重采样后 `coverage_for_accuracy` 可能返回 None（该次重采样里任何覆盖率都到不了
            # 目标精度）。这是**契约允许的正常结果**（docs\07 §6.3 的 coverage@95acc=null），
            # 但早期写法 `(fn(...) or {}).get("coverage")` 会把它变成 None 再当浮点转换，
            # 于是每次都被 bootstrap 的 except 吞掉并计入 `bootstrap_errors.count`
            # （实测单文件累计 268 次，让整个 CI 的"异常计数"失去信号意义）。
            # 修法：显式判 None 并返回 nan，让 bootstrap 走"该次重采样无定义"的既有路径。
            def _cov_ci(uu, cc, t=target):
                hit_b = coverage_for_accuracy(uu, cc, t)
                if not hit_b or hit_b.get("coverage") is None:
                    return float("nan")
                return float(hit_b["coverage"])

            ci = _bootstrap_ci(_cov_ci, resamples, bs_seed, u, correct)
            rows.append(_row(method, ts_setting, split_name, "in6", name, hit["coverage"], n,
                             bs_seed, resamples, ci=ci, k_support=hit["k_support"],
                             low_support=hit["low_support"], temperature_file=tf))

    for B in budgets:
        tag = int(round(B * 100))
        add(f"auto_acc@{tag}", auto_accuracy(u, correct, B),
            _bootstrap_ci(lambda uu, cc, b=B: auto_accuracy(uu, cc, b), resamples, bs_seed, u, correct))
        add(f"sys_acc@{tag}", system_accuracy(auto_accuracy(u, correct, B), B, human_acc),
            _bootstrap_ci(lambda uu, cc, b=B: system_accuracy(auto_accuracy(uu, cc, b), b, human_acc),
                          resamples, bs_seed, u, correct))

    src_acc = cfg.get("src_acc")
    if src_acc is None:
        src_acc = _resolve_src_acc(method, seed, ts_setting, index_path, runs_dir)
    base = auto_accuracy(u, correct, 0.0)
    for B in budgets:
        tag = int(round(B * 100))
        auto = auto_accuracy(u, correct, B)
        if src_acc is None:
            rec, ci = None, None
        else:
            denom = float(src_acc) - base
            if denom <= 0:
                rec, ci = None, None
            else:
                rec = float((auto - base) / denom)
                ci = _bootstrap_ci(
                    lambda uu, cc: (auto_accuracy(uu, cc, B) - auto_accuracy(uu, cc, 0.0)) / denom,
                    resamples, bs_seed, u, correct)
        add(f"loss_recovered@{tag}", rec, ci)
    if src_acc is None:
        meta["loss_recovered_note"] = "src_acc 不可得，值写 null（docs\\07 §7.2）"

    # ---------- 保序性（E4） ----------
    if ts_setting == "none":
        add("spearman_rho", 1.0, None)
        add("delta_aurc", 0.0, None)
    else:
        u_raw = _rank_score_for(method, logits, None)[keep]
        add("spearman_rho", _spearman(u_raw, u),
            _bootstrap_ci(lambda a, b: _spearman(a, b), resamples, bs_seed, u_raw, u))
        add("delta_aurc", aurc(u, correct) - aurc(u_raw, correct),
            _bootstrap_ci(lambda a, b, cc: aurc(b, cc) - aurc(a, cc),
                          resamples, bs_seed, u_raw, u, correct))

    # ---------- OOD 拒识（E6；ID 侧固定为 tgt_test，docs\\07 §8.1） ----------
    #
    # ⚠️ 口径守卫（裁定 D-2，2026-10-05）：**只有在算 `tgt_test` 的指标时才输出
    # `ood_vs_in6` 行**。原因是 `docs\07 §8.1` 把 ID 侧定义为"tgt_test 中 labels>=0 的
    # 样本"、§8.3 定义为"tgt_test 的 ID 部分 + ood_test"，**源域口径没有定义**。
    #
    # 早期实现在任何 split 上都去反查 tgt_test/ood_test 并照算不误，于是
    # `--run-id <src_val 的 run>` 会产出 3 行 `split=src_val / subset=ood_vs_in6`
    # 的越界产物（实测 n=1883，即 tgt_test 的 ID 部分 + ood_test，
    # 却挂在 src_val 名下）。聚合层虽会过滤，但**产物层留着就是错的**。
    ood_rows: list[dict] = []
    if sid == SPLIT_NAMES.index("tgt_test"):
        try:
            id_scores = id_lab = ood_scores = None
            tgt_test_npz = npz          # 已保证是 tgt_test，ID 侧就是当前 npz
            ood_npz_path: Path | None = None
            if ood_npz is not None:
                ood_npz_path = Path(ood_npz)
            elif ood_run_id:
                ood_npz_path = runs_dir / f"{ood_run_id}.npz"
            else:
                ood_npz_path = _find_index_run(method, seed, "ood_test",
                                               Path(index_path), runs_dir)
            if ood_npz_path is not None and Path(ood_npz_path).exists():
                d_id = _read_npz(Path(tgt_test_npz))
                d_ood = _read_npz(Path(ood_npz_path))
                # E6 用**统一**的 `1 - max_c p`，不是 §3.2 的方法专属 rank score
                # （量纲不同会让 AUROC 虚高，见 _ood_score 的说明）
                id_scores_all = _ood_score(d_id["logits"], T)
                id_lab = d_id["labels"]
                id_scores = id_scores_all[id_lab >= 0]
                id_lab = id_lab[id_lab >= 0]
                ood_scores = _ood_score(d_ood["logits"], T)[d_ood["labels"] == -1]
            if (id_scores is not None and ood_scores is not None
                    and id_scores.size and ood_scores.size):
                n_id, n_ood = int(id_scores.size), int(ood_scores.size)
                ood_rows.append(_row(method, ts_setting, split_name, "ood_vs_in6", "auroc",
                                     auroc(id_scores, ood_scores), n_id + n_ood, bs_seed, resamples,
                                     ci=_bootstrap_ci_stratified(
                                         lambda i, o: auroc(i, o),
                                         [(id_scores, n_id), (ood_scores, n_ood)],
                                         resamples, bs_seed),
                                     n_id=n_id, n_ood=n_ood, temperature_file=tf))
                ood_rows.append(_row(method, ts_setting, split_name, "ood_vs_in6", "auroc_balanced",
                                     _auroc_balanced(id_scores, id_lab, ood_scores),
                                     n_id + n_ood, bs_seed, 0, ci=None,
                                     n_id=n_id, n_ood=n_ood, temperature_file=tf))
                ood_rows.append(_row(method, ts_setting, split_name, "ood_vs_in6", "fpr@95tpr",
                                     fpr_at_tpr(id_scores, ood_scores, 0.95),
                                     n_id + n_ood, bs_seed, resamples,
                                     ci=_bootstrap_ci_stratified(
                                         lambda i, o: fpr_at_tpr(i, o, 0.95),
                                         [(id_scores, n_id), (ood_scores, n_ood)],
                                         resamples, bs_seed),
                                     n_id=n_id, n_ood=n_ood, temperature_file=tf))
                # 记录口径，避免读者以为用的是 §3.2 的方法专属 rank score
                meta["ood_score"] = "1 - max_c p（统一口径，docs\\07 §8.1）"
        except Exception as exc:                              # noqa: BLE001
            meta["ood_error"] = f"{type(exc).__name__}: {exc}"
    else:
        # 非 tgt_test 口径：按 §8.1/§8.3 与裁定 D-2 **不输出** ood_vs_in6 行。
        # 留一条 meta 便于事后核对"是没算还是漏算"。
        meta["ood_rows_skipped"] = (f"split={split_name} 非 tgt_test："
                                    f"docs\\07 §8.1/§8.3 未定义源域口径（裁定 D-2）")

    # ---------- 效率（可选，来自 E7 基准文件） ----------
    eff_file = cfg.get("efficiency_file")
    if eff_file:
        eff_path = project_path(eff_file)
        if eff_path.exists():
            eff = json.loads(eff_path.read_text(encoding="utf-8"))
            entry = (eff.get("methods") or {}).get(method) or (eff.get("runs") or {}).get(effective_id)
            if entry:
                for mk in ("latency_p50_ms", "latency_p95_ms", "params_m", "model_size_mb"):
                    if mk in entry:
                        rows.append(_row(method, ts_setting, split_name, "in6", mk, entry[mk],
                                         n, bs_seed, 0, ci=None))

    if _BOOTSTRAP_STATE["count"]:
        _warn(f"bootstrap 重采样累计吞掉 {_BOOTSTRAP_STATE['count']} 次异常"
              f"（首个：{_BOOTSTRAP_STATE['first_error']}）")
    warnings = last_warnings()
    meta["bootstrap_errors"] = {"count": int(_BOOTSTRAP_STATE["count"]),
                                "first_error": _BOOTSTRAP_STATE["first_error"]}
    meta["warnings"] = warnings

    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": effective_id,
        "command": command,
        "code_commit": code_commit(),
        "created_at": utc_now(),
        "method": method,
        "seed": seed,
        "split": split_name,
        "split_id": sid,
        "ts_setting": ts_setting,
        "temperature_file": tf,
        "T": None if T is None else float(T),
        "subset_counts": {"in6": n},
        "rows": rows + ood_rows,
        "meta": meta,
    }
    out = project_path(out_dir) / f"{effective_id}__{ts_setting}.json"
    write_json_atomic(out, payload)
    summary = (f"{split_name}/{ts_setting}: {len(rows)} in6 行 + {len(ood_rows)} OOD 行；"
               f"n={n}，acc={acc:.4f}，aurc={aurc_val:.4f} → {out}")
    if warnings:
        summary += "；WARN: " + " / ".join(warnings)
    return 0, out, summary


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman 秩相关（平均秩，与 scipy.stats.spearmanr 默认行为一致）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return float("nan")
    ra = _rankdata_average(a)
    rb = _rankdata_average(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra ** 2) * np.sum(rb ** 2)))
    return float(np.sum(ra * rb) / denom) if denom > 0 else float("nan")


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=np.float64)
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _auroc_balanced(id_scores: np.ndarray, id_labels: np.ndarray, ood_scores: np.ndarray) -> float:
    """docs\\07 §8.2：按 ID 各类等权求 AUROC。"""
    vals = []
    for c in range(6):
        m = id_labels == c
        if np.any(m) and ood_scores.size:
            vals.append(auroc(id_scores[m], ood_scores))
    return float(np.mean(vals)) if vals else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M07 指标长表（契约 §4）")
    ap.add_argument("--run-id", required=True, help="产物 run_id")
    ap.add_argument("--ts", default="none", choices=["none", "src", "tgt_oracle"])
    ap.add_argument("--config", default="configs/metrics.yaml")
    ap.add_argument("--out", default="artifacts/metrics")
    ap.add_argument("--temperature-file", default=None)
    ap.add_argument("--ood-run-id", default=None)
    ap.add_argument("--ood-npz", default=None, help="OOD 产物路径（优先于 --ood-run-id）")
    ap.add_argument("--npz", default=None, help="直接指定产物路径（覆盖 --run-id 查找）")
    ap.add_argument("--index", default="artifacts/runs/index.csv")
    args = ap.parse_args(argv)

    log = RunLogger(args.run_id, run_id=args.run_id)
    cmd = "python -m analysis.metrics " + " ".join(argv if argv is not None else sys.argv[1:])
    try:
        code, out, summary = compute_metrics(args.run_id, args.ts, args.config, args.out,
                                             temperature_file=args.temperature_file,
                                             ood_run_id=args.ood_run_id, ood_npz=args.ood_npz,
                                             run_npz=args.npz,
                                             index_path=args.index, command=cmd)
    except MetricsInputError as exc:
        code, out, summary = 2, None, str(exc)
    except Exception as exc:                                  # noqa: BLE001
        code, out, summary = 1, None, f"{type(exc).__name__}: {exc}"
    if code == 0:
        log.log("artifact_written", path=str(out), msg=summary)
        print(summary)
        for w in last_warnings():
            print(f"WARN: {w}", file=sys.stderr)
    else:
        log.log("validate_failed" if code == 2 else "error", level="error", msg=summary)
        print(f"ERROR({code}): {summary}", file=sys.stderr)
    log.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
