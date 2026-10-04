"""统一出图风格（docs\\07 §14.3）。

为什么单独成模块
----------------
1. **避免风格漂移**：所有图（F1–F7、论文插图、答辩用图）都从这里取字体、尺寸、
   配色与保存参数，改一处即全局生效。
2. **中文字体**：Windows 上是 `SimHei`/`Microsoft YaHei`，Linux（Colab/Kaggle）上没有，
   必须给出**带回退的候选列表**，否则出图时满屏方框（评审看到就是"乱码"）。
3. **双格式导出**：契约要求同时产出 `.png` 与 `.pdf`（论文插图要矢量）。
4. `dpi=300`、单栏 8×5 cm、双栏 16×6 cm 是本项目的硬约定。

用法
----
    from analysis.figures.style import apply_style, save_fig, COLORS, fig_size

    apply_style()
    fig, ax = plt.subplots(figsize=fig_size("single"))
    ...
    save_fig(fig, Path("artifacts/figures/F1_1_class_dist.png"), command="...")
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # 必须无头：本机/服务器都不弹窗
import matplotlib.pyplot as plt            # noqa: E402

# ---------------------------------------------------------------- 常量

CM = 1 / 2.54                              # cm -> inch

#: 方法固定配色（docs\\07 §14.3：msp=灰、mcd=蓝、ens=橙、随机=虚线黑）
COLORS = {
    "msp": "#595959",
    "mcd": "#1f77b4",
    "ens": "#ff7f0e",
    "random": "#000000",
    "src": "#2ca02c",                      # 源域/同域
    "tgt": "#d62728",                      # 目标域/跨域
    "grid": "#d9d9d9",
    "accent": "#9467bd",
}

#: 线型：同一方法在不同 ts 口径下靠线型区分，不靠颜色（色盲友好）
LINESTYLES = {"none": "-", "src": "--", "tgt_oracle": ":"}

MARKERS = {"msp": "o", "mcd": "s", "ens": "^", "random": ""}

#: 中文字体候选，**按可用性回退**（Windows -> Linux）
_CJK_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                   "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans"]


def available_cjk_font() -> str:
    """返回第一个可用的中文字体名；都没有时回退 DejaVu Sans（会缺字，但至少不报错）。"""
    try:
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:                                        # noqa: BLE001
        return "DejaVu Sans"
    for name in _CJK_CANDIDATES:
        if name in have:
            return name
    return "DejaVu Sans"


def apply_style(dpi: int = 300) -> str:
    """应用全局风格；返回实际使用的中文字体名（便于写进产物/日志）。"""
    font = available_cjk_font()
    plt.rcParams.update({
        "figure.dpi": 100,               # 交互/预览
        "savefig.dpi": dpi,              # 落盘
        "font.family": "sans-serif",
        "font.sans-serif": [font, "DejaVu Sans"],
        "axes.unicode_minus": False,     # 负号用 ASCII，避免中文字体缺 U+2212
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.autolayout": False,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    return font


def fig_size(kind: str = "single") -> tuple[float, float]:
    """契约尺寸：单栏 8×5 cm、双栏 16×6 cm、方形 8×8 cm、宽屏 16×9 cm。"""
    return {
        "single": (8 * CM, 5 * CM),
        "double": (16 * CM, 6 * CM),
        "square": (8 * CM, 8 * CM),
        "wide": (16 * CM, 9 * CM),
    }.get(kind, (8 * CM, 5 * CM))


def method_style(method: str, ts_setting: str = "none") -> dict:
    """给 plot() 用的 kwargs：颜色按方法、线型按 ts 口径。"""
    return {
        "color": COLORS.get(method, "#333333"),
        "linestyle": LINESTYLES.get(ts_setting, "-"),
        "marker": MARKERS.get(method, "o"),
        "markersize": 3,
        "linewidth": 1.2,
    }


def label_for(method: str, ts_setting: str = "none") -> str:
    """图例文字：方法固定大写，ts 口径只在非 none 时标注。"""
    name = {"msp": "MSP", "mcd": "MCD", "ens": "ENS", "random": "随机"}.get(method, method)
    if ts_setting == "none":
        return name
    ts_txt = {"src": "源域T", "tgt_oracle": "目标域T(oracle)"}.get(ts_setting, ts_setting)
    return f"{name}+{ts_txt}"


def annotate_n(ax, n: int | None, extra: str = "") -> None:
    """在图内标注样本量（契约：每张图必须标 n 与 CI）。"""
    if n is None:
        return
    txt = f"n={n}" + (f"；{extra}" if extra else "")
    ax.text(0.99, 0.02, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="#555555")


def save_fig(fig, path: Path, command: str, also_pdf: bool = True) -> list[Path]:
    """保存 `.png`（内嵌 Command 元数据）并按需同存 `.pdf`；返回写出的路径列表。

    `bbox_inches="tight"` 是契约允许的唯一自动裁剪方式（docs\\07 §14.3 禁止其他裁剪）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = [path]
    fig.savefig(path, dpi=plt.rcParams["savefig.dpi"], bbox_inches="tight",
                metadata={"Description": command, "Software": "wood analysis.figures"})
    if also_pdf:
        pdf = path.with_suffix(".pdf")
        fig.savefig(pdf, bbox_inches="tight", metadata={"Creator": command})
        out.append(pdf)
    plt.close(fig)
    return out


def write_provenance(path: Path, payload: dict) -> Path:
    """写旁挂 `<name>.provenance.json`（契约 R2 / C9：每图必须可溯源）。"""
    side = Path(path).with_suffix(Path(path).suffix + ".provenance.json")
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return side


def append_manifest(manifest_path: Path, rows: list[dict]) -> None:
    """把图/表登记进 `artifacts/figures/manifest.csv`（契约 §14.2 要求）。

    表头：fig_id, script, command, output, source_run_ids, generated_at（可扩展列）。
    同 `fig_id` 重复时**覆盖**（重跑不产生重复行），保持幂等。
    """
    import csv
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    base_cols = ["fig_id", "script", "command", "output", "source_run_ids", "generated_at"]
    extra_cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in base_cols and k not in extra_cols:
                extra_cols.append(k)
    cols = base_cols + extra_cols

    existing: dict[str, dict] = {}
    if manifest_path.is_file():
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                existing[r.get("fig_id", "")] = r
    for r in rows:
        existing[str(r.get("fig_id"))] = {c: r.get(c, "") for c in cols}

    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for fid in sorted(existing):
            if fid:
                w.writerow(existing[fid])
