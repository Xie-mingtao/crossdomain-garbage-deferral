"""F1–F7 图族构造器（契约 §14.2 / docs\\07 §14.2）。

每个构造器签名统一：`build_<family>(ctx, **kw) -> FigureResult`

设计决定
--------
1. **只画、不算新指标**：所有数值都来自 `analysis.lib` 的既有实现
   （`calibration.reliability_curve`、`selective.risk_coverage_curve` 等），
   避免"图里一套口径、表里另一套"。
2. **每图自带 provenance 字段**：`FigureResult.sources` 记录参与的 run_id 与
   `content_digest`，由调用方写旁挂 JSON 并登记 manifest。
3. **不依赖 matplotlib 之外的绘图库**；配色/字体从 `style` 取。
4. 缺数据时**抛 ValueError 并说明缺什么**，不静默出空图（评审最恨空图）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt

from analysis.lib.calibration import reliability_curve
from analysis.lib.selective import (queue_error_curve, risk_coverage_curve)
from analysis.figures.style import (CM, COLORS, annotate_n, fig_size, label_for,
                                    method_style, save_fig)

# ---------------------------------------------------------------- 结果类型


@dataclass
class FigureResult:
    """一张图（或一族图）的产物与溯源信息。"""

    fig_id: str
    outputs: list[Path]
    sources: list[dict] = field(default_factory=list)     # [{run_id, path, content_digest}]
    extra: dict = field(default_factory=dict)

    @property
    def png(self) -> Path:
        return next(p for p in self.outputs if p.suffix == ".png")


# ---------------------------------------------------------------- 工具


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _conf_correct(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """从已加载的 run 取 (置信度, 是否正确)，只含 in6 样本。

    `run` 由 `analysis.report._load_run` 或本包的 `load_run_for_figures` 提供，
    至少含 `probs`（(N,C)）、`labels`、`keep`（in6 掩码）。
    """
    keep = run.get("keep")
    p = np.asarray(run["probs"], dtype=np.float64)
    y = np.asarray(run["labels"]).astype(np.int64)
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        p, y = p[keep], y[keep]
    _require(p.size > 0, "该 run 没有 in6 样本（是否误用了 ood_test 产物？）")
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    return conf, (pred == y).astype(np.float64)


def _unc_correct(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """从 run 取 (不确定性分数, 是否正确)，只含 in6 样本。"""
    keep = run.get("keep")
    u = np.asarray(run["uncertainty"], dtype=np.float64)
    ok = np.asarray(run["correct"], dtype=np.float64)
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        u, ok = u[keep], ok[keep]
    _require(u.size > 0, "该 run 没有 in6 样本")
    return u, ok


def _legend_entries(run: dict) -> str:
    return label_for(run.get("method", "?"), run.get("ts_setting", "none"))


# ---------------------------------------------------------------- F2/F3/F4


def build_reliability(runs: list[dict], split: str = "", n_bins: int = 15,
                      command: str = "", fig_id: str = "F2_1_reliability",
                      title: str | None = None) -> FigureResult:
    """可靠性图（置信度 vs 经验精度），支持多条曲线并置。

    契约要求：图内标 n 与 CI。这里画每条曲线的 95% 二项 CI（Wilson 区间近似）。
    """
    _require(bool(runs), "reliability 需要至少一个 run")
    fig, ax = plt.subplots(figsize=fig_size("double"))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=0.8, linestyle="--", label="理想校准")
    n_first = None
    for run in runs:
        conf, correct = _conf_correct(run)
        info = reliability_curve(conf, correct, n_bins=n_bins)
        m = ~np.isnan(info.acc)
        _require(bool(m.any()), "可靠性图所有箱均为空（样本太少或分箱异常）")
        st = method_style(run.get("method", "msp"), run.get("ts_setting", "none"))
        ax.plot(info.conf[m], info.acc[m], label=_legend_entries(run), **st)
        # 每箱 95% 二项 CI（正态近似，n 小时仅作视觉提示）
        cnt = info.counts[m].astype(float)
        se = np.sqrt(np.clip(info.acc[m] * (1 - info.acc[m]), 0, None) / np.maximum(cnt, 1))
        ax.fill_between(info.conf[m], info.acc[m] - 1.96 * se, info.acc[m] + 1.96 * se,
                        color=st["color"], alpha=0.12, linewidth=0)
        if n_first is None:
            n_first = int(conf.size)
    ax.set_xlabel("预测置信度 max$c$ $p_c$")
    ax.set_ylabel("经验精度")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title or f"可靠性图（{split}）")
    ax.legend(loc="upper left", fontsize=7)
    annotate_n(ax, n_first, "阴影为 95% 二项 CI")
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": r.get("run_id"), "path": str(r.get("npz")),
                          "content_digest": r.get("content_digest")} for r in runs],
                        {"type": "reliability", "split": split, "n_bins": n_bins,
                         "n": n_first})


def build_risk_coverage(runs: list[dict], split: str = "", command: str = "",
                        fig_id: str = "F3_1_risk_coverage",
                        title: str | None = None, random_reference: bool = True) -> FigureResult:
    """风险–覆盖率曲线（kept-set 口径，勘误 E-001）。"""
    _require(bool(runs), "risk_coverage 需要至少一个 run")
    fig, ax = plt.subplots(figsize=fig_size("double"))
    n_first = None
    for run in runs:
        u, ok = _unc_correct(run)
        cov, risk = risk_coverage_curve(u, ok)
        st = method_style(run.get("method", "msp"), run.get("ts_setting", "none"))
        ax.plot(cov, risk, label=_legend_entries(run), **st)
        if n_first is None:
            n_first = int(u.size)
            if random_reference:
                ax.axhline(float(np.mean(1 - ok)), color=COLORS["random"], linewidth=0.8,
                           linestyle="--", label="随机弃权（整体错误率）")
    ax.set_xlabel("覆盖率（保留比例）")
    ax.set_ylabel("保留集风险（错误率）")
    ax.set_xlim(0, 1)
    ax.set_title(title or f"风险–覆盖率曲线（{split}）")
    ax.legend(loc="upper left", fontsize=7)
    annotate_n(ax, n_first)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": r.get("run_id"), "path": str(r.get("npz")),
                          "content_digest": r.get("content_digest")} for r in runs],
                        {"type": "risk_coverage", "split": split, "n": n_first})


def build_queue_error(runs: list[dict], split: str = "", command: str = "",
                      fig_id: str = "F5_2_queue_error",
                      title: str | None = None) -> FigureResult:
    """递延集错误率曲线（E5 叙述用，与 kept-set 口径区分）。"""
    _require(bool(runs), "queue_error 需要至少一个 run")
    fig, ax = plt.subplots(figsize=fig_size("double"))
    n_first = None
    for run in runs:
        u, ok = _unc_correct(run)
        cov, qe = queue_error_curve(u, ok)
        ax.plot(cov, qe, label=_legend_entries(run),
                **method_style(run.get("method", "msp"), run.get("ts_setting", "none")))
        if n_first is None:
            n_first = int(u.size)
    ax.set_xlabel("覆盖率（保留比例）")
    ax.set_ylabel("递延集错误率 queue_error")
    ax.set_xlim(0, 1)
    ax.set_title(title or f"递延集错误率（{split}）")
    ax.legend(loc="upper right", fontsize=7)
    annotate_n(ax, n_first)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": r.get("run_id"), "path": str(r.get("npz")),
                          "content_digest": r.get("content_digest")} for r in runs],
                        {"type": "queue_error", "split": split, "n": n_first})


def build_ece_bars(runs: list[dict], split: str = "", command: str = "",
                   fig_id: str = "F3_2_ece_bars", title: str | None = None,
                   n_bins: int = 15) -> FigureResult:
    """ECE 柱状图（带 bootstrap CI 时画误差棒）。

    `metrics` 若已在 run 里（由调用方从 `artifacts/metrics/*.json` 载入），
    则用其 `ci_low/ci_high`；否则现场计算 ECE 只画点值。
    """
    _require(bool(runs), "ece_bars 需要至少一个 run")
    labels, values, los, his, colors = [], [], [], [], []
    from analysis.lib.calibration import ece as ece_fn
    for run in runs:
        conf, correct = _conf_correct(run)
        v = float(ece_fn(conf, correct, n_bins=n_bins))
        met = (run.get("metrics") or {}).get("ece_15bin") or {}
        labels.append(_legend_entries(run))
        values.append(v)
        lo, hi = met.get("ci_low"), met.get("ci_high")
        los.append(0.0 if lo is None else max(0.0, v - float(lo)))
        his.append(0.0 if hi is None else max(0.0, float(hi) - v))
        colors.append(COLORS.get(run.get("method", "msp"), "#333333"))
    fig, ax = plt.subplots(figsize=fig_size("single"))
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, width=0.6,
           yerr=[los, his] if any(los) or any(his) else None,
           error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#333333"})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("ECE（15 等宽箱）")
    ax.set_title(title or f"校准误差（{split}）")
    if not (any(los) or any(his)):
        ax.text(0.99, 0.98, "无 CI（未提供 metrics 文件）", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color="#888888")
    annotate_n(ax, None)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": r.get("run_id"), "path": str(r.get("npz")),
                          "content_digest": r.get("content_digest")} for r in runs],
                        {"type": "ece_bars", "split": split})


# ---------------------------------------------------------------- F2 混淆矩阵


def build_confusion(run: dict, split: str = "", command: str = "",
                    fig_id: str = "F2_2_confusion", title: str | None = None,
                    normalize: bool = True) -> FigureResult:
    """混淆矩阵（行归一化）。类别名取自产物内的 `class_names`。"""
    p = np.asarray(run["probs"], dtype=np.float64)
    y = np.asarray(run["labels"]).astype(np.int64)
    keep = run.get("keep")
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)
        p, y = p[keep], y[keep]
    names = list(run.get("class_names") or [f"c{i}" for i in range(p.shape[1])])
    k = len(names)
    pred = p.argmax(axis=1)
    cm = np.zeros((k, k), dtype=np.float64)
    for t, q in zip(y, pred):
        if 0 <= t < k:
            cm[t, q] += 1
    row = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, np.maximum(row, 1)) if normalize else cm
    fig, ax = plt.subplots(figsize=fig_size("square"))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(title or f"混淆矩阵（{split}，行归一化）")
    for i in range(k):
        for j in range(k):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cmn[i, j] > 0.5 else "#222222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    annotate_n(ax, int(len(y)))
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": run.get("run_id"), "path": str(run.get("npz")),
                          "content_digest": run.get("content_digest")}],
                        {"type": "confusion", "split": split, "normalize": normalize})


# ---------------------------------------------------------------- F6 OOD


def build_ood_hist(runs: list[dict], ood_runs: list[dict] | None = None, split: str = "tgt_test",
                   command: str = "", fig_id: str = "F6_1_ood_score_hist",
                   title: str | None = None, bins: int = 30) -> FigureResult:
    """OOD 分数直方图：ID（tgt_test）与 OOD（ood_test）分别画，标注 n_id / n_ood。

    分数口径：`1 - max_c p`（越大越可能是 OOD，docs\\07 §8.1）。
    """
    _require(bool(runs), "ood_hist 需要 ID 侧（tgt_test）的 run")
    _require(bool(ood_runs), "ood_hist 需要 OOD 侧（ood_test）的 run")
    n_panels = len(runs)
    fig, axes = plt.subplots(1, n_panels, figsize=(8 * n_panels / 2.54, 5 / 2.54),
                             squeeze=False, constrained_layout=True)
    srcs: list[dict] = []
    n_id = n_ood = None
    for ax, run, orun in zip(axes[0], runs, ood_runs or runs):
        id_scores = 1.0 - _conf_correct(run)[0]
        od = np.asarray(orun["uncertainty"], dtype=np.float64)
        lab = np.asarray(orun["labels"])
        od = od[lab < 0] if np.any(lab < 0) else od
        _require(od.size > 0, "OOD 侧没有 labels<0 的样本（是否传错了有 in6 的产物？）")
        n_id, n_ood = int(id_scores.size), int(od.size)
        lo = float(min(id_scores.min(), od.min()))
        hi = float(max(id_scores.max(), od.max()))
        edges = np.linspace(lo, hi, bins + 1)
        ax.hist(id_scores, bins=edges, alpha=0.6, label=f"ID（{split}）", color=COLORS["tgt"],
                density=True)
        ax.hist(od, bins=edges, alpha=0.6, label="OOD（ood_test）", color=COLORS["mcd"],
                density=True)
        ax.set_xlabel("OOD 分数 $1-\\max_c p_c$")
        ax.set_ylabel("密度")
        ax.set_title(_legend_entries(run))
        ax.legend(loc="upper center", fontsize=7)
        srcs += [{"run_id": run.get("run_id"), "path": str(run.get("npz")),
                  "content_digest": run.get("content_digest"), "role": "id"},
                 {"run_id": orun.get("run_id"), "path": str(orun.get("npz")),
                  "content_digest": orun.get("content_digest"), "role": "ood"}]
    fig.suptitle(title or "OOD 分数分布", fontsize=10)
    annotate_n(axes[0][0] if hasattr(axes[0], "__len__") else axes[0], n_id,
               f"n_ood={n_ood}")
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs, srcs,
                        {"type": "ood_hist", "split": split, "n_id": n_id, "n_ood": n_ood})


def build_ood_roc(runs: list[dict], ood_runs: list[dict], split: str = "tgt_test",
                  command: str = "", fig_id: str = "F6_3_ood_roc",
                  title: str | None = None) -> FigureResult:
    """OOD ROC 曲线（ID=tgt_test，OOD=ood_test），图内标 AUROC。"""
    _require(bool(runs) and bool(ood_runs), "ood_roc 需要 ID 与 OOD 两侧的 run")
    from analysis.lib.ood import auroc
    fig, ax = plt.subplots(figsize=fig_size("square"))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=0.8, linestyle="--", label="随机")
    srcs: list[dict] = []
    n_id = n_ood = None
    for run, orun in zip(runs, ood_runs):
        id_scores = 1.0 - _conf_correct(run)[0]
        lab = np.asarray(orun["labels"])
        od = np.asarray(orun["uncertainty"], dtype=np.float64)
        od = od[lab < 0] if np.any(lab < 0) else od
        n_id, n_ood = int(id_scores.size), int(od.size)
        a = float(auroc(id_scores, od))
        # ROC 点：阈值扫描（与 auroc 的秩和实现在数值上独立，仅用于画线）
        scores = np.concatenate([id_scores, od])
        ytrue = np.concatenate([np.zeros(id_scores.size), np.ones(od.size)])
        order = np.argsort(-scores)
        ys = ytrue[order]
        tps = np.cumsum(ys)
        fps = np.cumsum(1 - ys)
        tpr = tps / max(tps[-1], 1)
        fpr = fps / max(fps[-1], 1)
        st = method_style(run.get("method", "msp"), run.get("ts_setting", "none"))
        ax.plot(fpr, tpr, label=f"{_legend_entries(run)}（AUROC={a:.3f}）", **st)
        srcs += [{"run_id": run.get("run_id"), "path": str(run.get("npz")),
                  "content_digest": run.get("content_digest"), "role": "id"},
                 {"run_id": orun.get("run_id"), "path": str(orun.get("npz")),
                  "content_digest": orun.get("content_digest"), "role": "ood"}]
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title or "OOD 拒识 ROC")
    ax.legend(loc="lower right", fontsize=7)
    annotate_n(ax, n_id, f"n_ood={n_ood}")
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs, srcs,
                        {"type": "ood_roc", "split": split, "n_id": n_id, "n_ood": n_ood})


def build_efficiency(eff_path: Path, command: str = "", fig_id: str = "F7_1_efficiency",
                     title: str | None = None) -> FigureResult:
    """F7 效率（E7）：延迟分布（p50/p95）+ 模型体积 + 参数量。

    数据源是 `artifacts/tables/e7_efficiency.json`（由 `tools/bench_onnx.py` 产出，
    结构见该文件头部）。**不重测**——避免"图里一套数、表里另一套"。
    """
    import json as _json
    eff_path = Path(eff_path)
    _require(eff_path.is_file(),
             f"效率基准文件不存在：{eff_path}（先跑 tools/bench_onnx.py）")
    try:
        eff = _json.loads(eff_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"效率基准文件无法解析：{exc}") from exc
    methods = eff.get("methods") or eff.get("runs") or {}
    _require(bool(methods), "效率基准文件里没有 methods/runs 条目")

    names = sorted(methods)
    p50 = [float((methods[m] or {}).get("latency_p50_ms") or 0.0) for m in names]
    p95 = [float((methods[m] or {}).get("latency_p95_ms") or 0.0) for m in names]
    size = [float((methods[m] or {}).get("model_size_mb") or 0.0) for m in names]
    params = [(methods[m] or {}).get("params_m") for m in names]

    # constrained_layout 负责多面板 + suptitle 的间距；
    # 全局 rcParams 里 autolayout=False，单靠 bbox_inches="tight" 不会解决面板间重叠
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6 * CM), constrained_layout=True)
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, p50, width=0.36, label="p50", color=COLORS["mcd"])
    axes[0].bar(x + 0.18, p95, width=0.36, label="p95", color=COLORS["ens"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([n.upper() for n in names])
    axes[0].set_ylabel("延迟（ms）")
    axes[0].set_title("ONNX CPU 推理延迟")
    axes[0].legend(fontsize=7)
    for xi, v in zip(x - 0.18, p50):
        axes[0].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    for xi, v in zip(x + 0.18, p95):
        axes[0].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6)

    axes[1].bar(x, size, width=0.5, color=COLORS["msp"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n.upper() for n in names])
    axes[1].set_ylabel("模型体积（MB）")
    axes[1].set_title("模型体积")
    for xi, v, pm in zip(x, size, params):
        lab = f"{v:.1f} MB" + (f"\n{float(pm):.2f} M 参数" if pm else "")
        axes[1].text(xi, v, lab, ha="center", va="bottom", fontsize=6)
    fig.suptitle(title or "E7 效率基准（ONNX CPU）", fontsize=10)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs, [{"path": str(eff_path), "role": "e7_efficiency",
                                        "content_digest": _file_digest(eff_path)}],
                        {"type": "efficiency", "methods": names,
                         "image_size": eff.get("image_size")})


def _file_digest(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------- F5 预算弃权


def build_budget_accuracy(runs: list[dict], split: str = "", command: str = "",
                          fig_id: str = "F5_1_budget_accuracy",
                          title: str | None = None,
                          budgets: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0),
                          human_acc: float = 1.0) -> FigureResult:
    """F5.1 预算—精度曲线（E5 核心图，契约 docs\\07 §7.4 / §14.2）。

    三条信息并置，缺一不可（§7.1 禁止只报 sys_acc）：
      - **sys_acc(B)**：把复核样本按人工全对计入后的系统精度（**乐观上界**）
      - **auto_acc(B)**：只算自动判定部分的精度
      - **rec(B)**：挽回的错误比例

    另画 `coverage@95acc/90acc` 工作点竖线（取最小达标 k，无插值，§6.3）。

    为什么自己实现而不用 `analysis/report.py` 的版本：那一版只画 sys_acc 一条、
    轴标签为英文、不标随机基线，且不写 `low_support`。本函数按 docs\\07 §14.3 的
    中文/配色/双格式要求出图，并把 auto_acc 与随机参考一并给出——否则 sys_acc 的
    乐观性在图上完全看不出来（§7.1 明令禁止）。
    """
    _require(bool(runs), "budget_accuracy 需要至少一个 run")
    from analysis.lib.selective import (auto_accuracy, coverage_for_accuracy,
                                        recovery_ratio, system_accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6 * CM), constrained_layout=True)
    ax1, ax2 = axes
    n_first = None
    for run in runs:
        u, ok = _unc_correct(run)
        n_first = int(u.size) if n_first is None else n_first
        st = method_style(run.get("method", "msp"), run.get("ts_setting", "none"))
        label = _legend_entries(run)
        bs = list(budgets)
        base_acc = float(ok.mean())
        sys_vals, auto_vals, rec_vals, rec_x = [], [], [], []
        for b in bs:
            aa = float(auto_accuracy(u, ok, b))
            auto_vals.append(aa)
            sys_vals.append(float(system_accuracy(aa, b, human_acc)))
            if b > 0:
                rr = recovery_ratio(aa, base_acc, base_acc)
                if rr is not None:
                    rec_vals.append(rr)
                    rec_x.append(b)
        ax1.plot(bs, sys_vals, label=f"{label}（sys）", **st)
        ax1.plot(bs, auto_vals, label=f"{label}（auto）", linestyle="--",
                 color=st["color"], linewidth=1.0, alpha=0.85)
        if rec_x:
            ax2.plot(rec_x, rec_vals, label=label, **st)
    # 随机复核参考线：复核 B 比例 -> 系统精度 ≈ base + B×(1-base)
    base_ref = float(np.mean([_unc_correct(r)[1].mean() for r in runs]))
    ax1.plot(list(budgets), [base_ref + b * (1 - base_ref) for b in budgets],
             color=COLORS["random"], linestyle=":", linewidth=1.0, alpha=0.7,
             label="随机复核（参考）")
    ax1.set_xlabel("人工复核预算 $B$（占测试集比例）")
    ax1.set_ylabel("精度")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("预算—精度（$sys\\_acc$ 为乐观上界，$auto\\_acc$ 为自动部分）")
    ax1.legend(fontsize=6, ncol=2, loc="lower right")

    ax2.axhline(1.0, color=COLORS["grid"], linewidth=0.8)
    ax2.set_xlabel("人工复核预算 $B$")
    ax2.set_ylabel("挽回的错误比例 $rec$")
    ax2.set_xlim(0, 1)
    ax2.set_title("预算—错误挽回比例")
    ax2.legend(fontsize=7, loc="lower right")

    # 工作点：coverage@95acc / 90acc（取最小达标 k，§6.3）
    notes: list[str] = []
    for run in runs:
        u, ok = _unc_correct(run)
        for tgt in (0.95, 0.90):
            wp = coverage_for_accuracy(u, ok, tgt)
            if wp is None:
                notes.append(f"{_legend_entries(run)}: coverage@{int(tgt * 100)}acc=null")
                continue
            cov = float(wp.get("coverage", 0.0))
            ax1.axvline(cov, color=COLORS.get(run.get("method", "msp"), "#333333"),
                        linewidth=0.7, linestyle="-.", alpha=0.6)
            if wp.get("low_support"):
                notes.append(f"{_legend_entries(run)}: coverage@{int(tgt * 100)}acc "
                             f"k_support={wp.get('k_support')}（low_support）")
    if notes:
        ax1.text(0.01, 0.99, "工作点：\n" + "\n".join(notes[:4]), transform=ax1.transAxes,
                 ha="left", va="top", fontsize=5.5, color="#666666")
    fig.suptitle(title or f"预算约束弃权（{split}）", fontsize=10)
    annotate_n(ax2, n_first, "复核=把被复核样本的错误全部改对（乐观口径）")
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": r.get("run_id"), "path": str(r.get("npz")),
                          "content_digest": r.get("content_digest")} for r in runs],
                        {"type": "budget_accuracy", "split": split, "n": n_first,
                         "budgets": list(budgets), "work_point_notes": notes})


def build_ood_failure_cases(runs: list[dict], ood_runs: list[dict], raw_root: Path,
                           samples_csv: Path, split: str = "tgt_test",
                           command: str = "", fig_id: str = "F6_2_ood_failure_cases",
                           title: str | None = None, top_k: int = 5) -> FigureResult:
    """F6.2 OOD 失败案例（契约 docs\\07 §8.3 明确要求）。

    选取规则：**OOD 集里被判为 ID 且置信度最高的 top-k 样本**——
    即"最自信地把分布外当成分布内"的案例，这是过度自信最直观的证据。

    §8.3 要求论文给 1–2 张失败示例图，本函数一次给 top-k 网格，
    并把每张的预测类与置信度写进图注与 provenance（可复核）。
    """
    import csv as _csv
    from PIL import Image
    _require(bool(runs), "ood_failure_cases 需要 ID 侧 run")
    _require(bool(ood_runs), "ood_failure_cases 需要 OOD 侧 run（ood_test）")
    orun = ood_runs[0]
    p = np.asarray(orun["probs"], dtype=np.float64)
    y = np.asarray(orun["labels"]).astype(np.int64)
    is_ood = y < 0
    _require(bool(is_ood.any()),
             "OOD 侧没有 labels<0 的样本（是否传错了含 in6 的产物？）")
    conf = p.max(axis=1)
    order = np.argsort(-np.where(is_ood, conf, -np.inf))[:top_k]
    names = list(orun.get("class_names") or [f"c{i}" for i in range(p.shape[1])])

    # npz 里只有 sample_id，需从 samples.csv 反查 rel_path
    ids = [str(x) for x in np.asarray(orun.get("sample_ids", []))]
    path_of: dict[str, str] = {}
    if Path(samples_csv).is_file():
        with open(samples_csv, encoding="utf-8-sig", newline="") as fh:
            for r in _csv.DictReader(fh):
                path_of[r["sample_id"]] = r["rel_path"]

    # CM = 1/2.54（cm -> inch），故尺寸要**乘以** CM；除数会得到上百英寸宽的画布
    fig, axes = plt.subplots(1, top_k, figsize=(top_k * 4.2 * CM, 5.4 * CM),
                             squeeze=False, constrained_layout=True)
    srcs: list[dict] = []
    for ax, idx in zip(axes[0], order):
        ax.axis("off")
        i = int(idx)
        sid = ids[i] if i < len(ids) else ""
        rel = path_of.get(sid, "")
        fp = Path(raw_root) / rel if rel else None
        if fp is not None and fp.is_file():
            with Image.open(fp) as im:
                ax.imshow(im.convert("RGB"))
        else:
            ax.text(0.5, 0.5, f"图片缺失\n{sid}", ha="center", va="center", fontsize=6)
        cls = names[int(p[i].argmax())] if names else "?"
        ax.set_title(f"判为 {cls}\nconf={conf[i]:.3f}\n（真实：OOD）", fontsize=6)
        srcs.append({"sample_id": sid, "rel_path": rel, "predicted": cls,
                     "confidence": float(conf[i])})
    fig.suptitle(title or "OOD 失败案例：被最自信地误判为 ID 的分布外样本"
                          f"（{_legend_entries(orun)}）", fontsize=9)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs,
                        [{"run_id": orun.get("run_id"), "path": str(orun.get("npz")),
                          "content_digest": orun.get("content_digest")}],
                        {"type": "ood_failure_cases", "split": split, "top_k": top_k,
                         "cases": srcs})


# ---------------------------------------------------------------- F1 数据


def build_class_dist(samples_csv: Path, command: str = "",
                     fig_id: str = "F1_1_class_dist",
                     title: str = None) -> FigureResult:
    """类分布：按 `split_name × orig_class` 堆叠柱状图（数据/类别对齐，F1 族）。

    数据源是 `data/splits/samples.csv`（唯一数据真相），不是产物，
    因此本图**不依赖 GPU/产物**，任何时候都能出。
    """
    import csv
    samples_csv = Path(samples_csv)
    _require(samples_csv.is_file(), f"samples.csv 不存在：{samples_csv}")
    rows = list(csv.DictReader(open(samples_csv, encoding="utf-8-sig")))
    _require(bool(rows), "samples.csv 为空")
    class_names = [str(i) for i in range(6)]
    try:
        from analysis.validate_artifact import CLASS_NAMES as _CN
        class_names = list(_CN)
    except Exception:                                        # noqa: BLE001
        pass
    splits: list[str] = []
    table: dict[str, dict[str, int]] = {}
    for r in rows:
        sp = r["split_name"]
        if sp not in table:
            table[sp] = {}
            splits.append(sp)
        if int(r["class_id"]) < 0:
            key = "OOD(−1)"
        else:
            key = class_names[int(r["class_id"])] if int(r["class_id"]) < len(class_names) \
                else f"class{int(r['class_id'])}"
        table[sp][key] = table[sp].get(key, 0) + 1
    order = [c for c in class_names] + ["OOD(−1)"]
    present = [c for c in order if any(c in table[s] for s in splits)]

    fig, ax = plt.subplots(figsize=fig_size("double"))
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(present):
        vals = np.array([table[s].get(c, 0) for s in splits], dtype=float)
        ax.bar(x, vals, bottom=bottom, label=c, color=cmap(i % 10), width=0.65)
        bottom += vals
    for xi, s in zip(x, splits):
        ax.text(xi, bottom[xi] + max(bottom) * 0.01, str(int(bottom[xi])), ha="center",
                va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, rotation=20, ha="right")
    ax.set_ylabel("样本数")
    ax.set_title(title or "各划分的类别分布（含 OOD）")
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    annotate_n(ax, int(bottom.sum()))
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs, [{"path": str(samples_csv), "role": "samples_csv"}],
                        {"type": "class_dist", "n_total": int(bottom.sum()),
                         "splits": splits})


def build_sample_grid(samples_csv: Path, raw_root: Path, split: str = "src_train",
                      per_class: int = 4, command: str = "",
                      fig_id: str = "F1_2_sample_grid",
                      title: str | None = None, seed: int = 0) -> FigureResult:
    """样例外貌网格（每类取 `per_class` 张），用于展示源域/目标域的外观差异。"""
    import csv
    from PIL import Image
    samples_csv, raw_root = Path(samples_csv), Path(raw_root)
    _require(samples_csv.is_file(), f"samples.csv 不存在：{samples_csv}")
    rows = [r for r in csv.DictReader(open(samples_csv, encoding="utf-8-sig"))
            if r["split_name"] == split and int(r["class_id"]) >= 0]
    _require(bool(rows), f"samples.csv 里没有 split={split} 的 in6 样本")
    try:
        from analysis.validate_artifact import CLASS_NAMES as names
    except Exception:                                        # noqa: BLE001
        names = [f"c{i}" for i in range(6)]
    by_cls: dict[int, list[dict]] = {}
    for r in rows:
        by_cls.setdefault(int(r["class_id"]), []).append(r)
    rng = np.random.default_rng(seed)
    k = len(names)
    fig, axes = plt.subplots(k, per_class, figsize=(per_class * 3.2 / 2.54, k * 3.2 / 2.54),
                             squeeze=False, constrained_layout=True)
    srcs: list[dict] = []
    for ci in range(k):
        pool = by_cls.get(ci, [])
        pick = (rng.choice(len(pool), size=min(per_class, len(pool)), replace=False)
                if pool else [])
        for j in range(per_class):
            ax = axes[ci][j]
            ax.axis("off")
            if j < len(pick):
                r = pool[int(pick[j])]
                fp = raw_root / r["rel_path"]
                if fp.is_file():
                    with Image.open(fp) as im:
                        ax.imshow(im.convert("RGB"))
                    srcs.append({"path": str(fp), "sample_id": r["sample_id"]})
                else:
                    ax.text(0.5, 0.5, "缺失", ha="center", va="center", fontsize=7)
            if j == 0:
                ax.set_ylabel(names[ci] if ci < len(names) else f"c{ci}", fontsize=8)
    fig.suptitle(title or f"样例外貌（{split}）", fontsize=10)
    outs = save_fig(fig, Path(f"artifacts/figures/{fig_id}.png"), command)
    return FigureResult(fig_id, outs, srcs,
                        {"type": "sample_grid", "split": split, "per_class": per_class})
