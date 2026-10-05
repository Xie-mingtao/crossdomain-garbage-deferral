"""回归测试：OOD 指标只在 `tgt_test` 口径下输出（裁定 D-2）。

修过的真实缺陷（2026-10-05）
--------------------------
`analysis/metrics.py` 的 OOD 段**不区分当前 split**：只要能在 index 里反查到
`tgt_test` 与 `ood_test` 两个产物，就照算并输出 3 行 `subset=ood_vs_in6`。

后果：对 **源域** 的 run 算指标时（例如 `--run-id <src_val 的 run>`），产物里会多出

    split = src_val
    subset = ood_vs_in6
    n = 1883（= tgt_test 的 ID 部分 + ood_test）

这 3 行的**口径完全错位**——它们描述的是目标域的 OOD 检测，却挂在源域名下。
`docs\\07 §8.1` 把 ID 侧定义为"`tgt_test` 中 labels>=0 的样本"、§8.3 定义为
"tgt_test 的 ID 部分 + ood_test"，**源域口径根本没定义**；裁定 D-2 明确"不报"。

聚合层（`tools/aggregate_results.py` / `run_pipeline.strip_ood_rows`）会过滤，
所以表面上看不出来——**但产物层留着就是错的**，而且会随机污染下游脚本。

修法：OOD 段整体放进 `if sid == SPLIT_NAMES.index("tgt_test"):` 守卫，
非 tgt_test 时写 `meta["ood_rows_skipped"]` 说明原因（便于事后分辨"没算"与"漏算"）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "artifacts" / "runs"
METRICS = REPO / "artifacts" / "metrics"

pytestmark = pytest.mark.skipif(
    not (RUNS / "index.csv").is_file(),
    reason="没有 artifacts/runs/index.csv（产物未产出）")


def _load_index() -> list[dict]:
    """读 index.csv 并补上 `split` 名字。

    ⚠️ index.csv 存的是 **`split_id`（数字索引）**，没有 `split` 文本列；
    直接按 `r["split"]` 过滤会静默拿到空列表（初版就因此让两个用例被 skip）。
    """
    import csv
    from analysis.lib.runindex import SPLIT_NAMES
    with open(RUNS / "index.csv", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        try:
            r["split"] = SPLIT_NAMES[int(r["split_id"])]
        except (KeyError, ValueError, IndexError):
            r["split"] = ""
    return rows


def _pick(split: str) -> str | None:
    """从 index 里挑一个指定 split 的 run_id（优先 msp/seed0）。"""
    rows = [r for r in _load_index() if r.get("split") == split]
    for r in rows:
        if r.get("method") == "msp" and str(r.get("seed")) == "0":
            return r.get("run_id")
    return rows[0].get("run_id") if rows else None


def test_src_split_has_no_ood_rows(tmp_path):
    """**核心回归**：源域口径的指标产物不得含 ood_vs_in6 行。"""
    rid = _pick("src_val") or _pick("src_test")
    if rid is None:
        pytest.skip("index 里没有 src_* 的 run")
    from analysis.metrics import compute_metrics
    code, out, msg = compute_metrics(rid, ts_setting="none",
                                     index_path=str(RUNS / "index.csv"),
                                     out_dir=str(tmp_path), temp_dir=str(REPO / "artifacts/temperatures"))
    assert code == 0, msg
    assert out is not None and Path(out).is_file()
    d = json.loads(Path(out).read_text(encoding="utf-8"))
    ood = [r for r in (d.get("rows") or []) if r.get("subset") == "ood_vs_in6"]
    assert ood == [], f"{d.get('split')} 口径下不应有 ood_vs_in6 行，实得 {len(ood)} 行"
    # 必须留下"为什么没算"的痕迹，便于分辨"没算"与"漏算"
    assert "ood_rows_skipped" in (d.get("meta") or {})


def test_tgt_test_still_emits_ood_rows(tmp_path):
    """反向保证：`tgt_test` 口径必须照旧输出 3 行 OOD 指标（不能一刀切砍掉）。"""
    rid = _pick("tgt_test")
    if rid is None:
        pytest.skip("index 里没有 tgt_test 的 run")
    ood_rid = _pick("ood_test")
    from analysis.metrics import compute_metrics
    code, out, msg = compute_metrics(
        rid, ts_setting="none", index_path=str(RUNS / "index.csv"),
        out_dir=str(tmp_path), temp_dir=str(REPO / "artifacts/temperatures"),
        ood_run_id=ood_rid)
    assert code == 0, msg
    d = json.loads(Path(out).read_text(encoding="utf-8"))
    ood = [r for r in (d.get("rows") or []) if r.get("subset") == "ood_vs_in6"]
    assert len(ood) == 3, f"tgt_test 应输出 3 行 OOD 指标，实得 {len(ood)}"
    names = {r["metric"] for r in ood}
    assert names == {"auroc", "auroc_balanced", "fpr@95tpr"}
    # n 必须等于 tgt_test 的 ID 部分 + ood_test，且两侧计数都记下来
    for r in ood:
        assert r.get("n_id") and r.get("n_ood")
        assert r["n"] == r["n_id"] + r["n_ood"]
    # 口径必须写明是统一口径（不是 §3.2 的方法专属 rank score）
    assert "ood_score" in (d.get("meta") or {})


def test_ood_rows_only_under_tgt_test_across_all_artifacts():
    """全量巡检：任何 `src_*` 口径的指标产物都不得含 ood_vs_in6。"""
    if not METRICS.is_dir():
        pytest.skip("没有 artifacts/metrics")
    bad: list[str] = []
    for f in sorted(METRICS.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("_table"):
            continue
        split = str(d.get("split") or "")
        if not split.startswith("src"):
            continue
        if any(r.get("subset") == "ood_vs_in6" for r in (d.get("rows") or [])):
            bad.append(f.name)
    assert bad == [], f"这些 src_* 产物仍含 ood_vs_in6 行：{bad}"
