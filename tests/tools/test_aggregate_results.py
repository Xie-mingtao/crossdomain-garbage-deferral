"""`tools.aggregate_results` 的单元测试。

覆盖三个真实缺陷：
1. **行级 `seed` 是 bootstrap 种子**（configs/metrics.yaml 的 12345），不是 run 种子；
   曾经误把它当 run 种子，导致覆盖度体检把 seed=12345 当一个"种子"、结果 0/54。
2. **类型归一**：JSON 里 seed/n 是 int，CSV 转手后是 str；不归一会让覆盖度误报缺失。
3. **`ts=none` 与 `src`/`tgt_oracle` 分开报告**：后者需温度文件，未跑 M06 时缺失属预期，
   不能和"数据丢了"混为一谈。
"""

from __future__ import annotations

import csv
import json

import pytest

from tools.aggregate_results import (LONG_COLUMNS, TS_SETTINGS, coverage_report,
                                     load_metrics, per_family_summary, pivot, read_table,
                                     write_csv)


def _metrics_payload(run_id="aaaa00000000-s0", method="msp", seed=0, split="tgt_test",
                     ts="none", n=100, rows=None):
    if rows is None:
        rows = [
            {"method": method, "ts_setting": ts, "split": split, "subset": "in6",
             "metric": "accuracy", "value": 0.8, "n": n, "seed": 12345,
             "ci_method": "bootstrap", "ci_resamples": 100, "ci_low": 0.7, "ci_high": 0.9},
            {"method": method, "ts_setting": ts, "split": split, "subset": "in6",
             "metric": "ece_15bin", "value": 0.2, "n": n, "seed": 12345,
             "ci_method": "bootstrap", "ci_resamples": 100, "ci_low": 0.1, "ci_high": 0.3},
        ]
    return {"schema_version": "1.0.0", "run_id": run_id, "method": method, "seed": seed,
            "split": split, "ts_setting": ts, "rows": rows}


def _write(tmp_path, name, payload):
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


# ------------------------------------------------------------ load_metrics
def test_run_seed_comes_from_payload_not_row(tmp_path):
    """回归：行级 seed=12345 是 bootstrap 种子，不能当 run 种子。"""
    _write(tmp_path, "a.json", _metrics_payload(seed=7))
    rows, warns = load_metrics(tmp_path)
    assert not warns
    assert {r["seed"] for r in rows} == {7}
    assert {r["_bootstrap_seed"] for r in rows} == {12345}


def test_load_normalises_types_and_defaults(tmp_path):
    """缺 ci/n 的行走 null 路径；带 '' 的数值转 None。"""
    payload = _metrics_payload(rows=[
        {"metric": "accuracy", "subset": "in6", "value": "0.5", "n": "50", "ts_setting": "none",
         "split": "src_test", "method": "msp", "ci_low": "", "ci_high": None},
    ])
    _write(tmp_path, "b.json", payload)
    rows, _ = load_metrics(tmp_path)
    assert rows[0]["n"] == 50
    assert rows[0]["ci_low"] in (None, "")
    assert rows[0]["method"] == "msp" and rows[0]["split"] == "src_test"


def test_load_skips_own_output_and_bad_json(tmp_path):
    """本工具自己写的表（带 _table 标记）不能被当成输入；坏 JSON 要进 warnings。"""
    _write(tmp_path, "self.json", {"_table": True, "rows": [{"metric": "x"}]})
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    _write(tmp_path, "good.json", _metrics_payload())
    rows, warns = load_metrics(tmp_path)
    assert {r["metric"] for r in rows} == {"accuracy", "ece_15bin"}
    assert len(warns) == 1 and "bad.json" in warns[0]


# ------------------------------------------------------------- coverage
def test_coverage_separates_required_from_optional_ts():
    rows = [{"method": "msp", "seed": 0, "split": "tgt_test", "ts_setting": "none"}]
    cov = coverage_report(rows, ["msp", "ens"], [0], ["tgt_test"])
    assert cov["expected"] == 2 * 1 * 1 * len(TS_SETTINGS)      # 2 方法 × 3 个 ts
    assert cov["present"] == 1
    assert cov["required_expected"] == 2                        # ts=none 的两个方法
    assert cov["required_present"] == 1
    assert not cov["required_complete"]
    # ts=none 缺 1 个（ens）；含可选 ts 共缺 1(none) + 4(src/tgt_oracle × 2 方法)
    assert cov["n_missing_required"] == 1
    assert cov["n_missing"] == 1 + 2 * (len(TS_SETTINGS) - 1)


def test_coverage_complete_when_all_present():
    rows = [{"method": m, "seed": s, "split": "tgt_test", "ts_setting": ts}
            for m in ("msp",) for s in (0, 1) for ts in TS_SETTINGS]
    # 每个组合补一个 tt 之外的 split 也要算
    cov = coverage_report(rows, ["msp"], [0, 1], ["tgt_test"])
    assert cov["required_complete"]
    assert cov["present"] == cov["expected"] == 2 * len(TS_SETTINGS)


# --------------------------------------------------------------- pivot
def test_pivot_means_over_seeds_and_reports_std():
    rows = [
        {"method": "msp", "split": "tgt_test", "ts_setting": "none", "metric": "accuracy",
         "value": 0.8, "n": 100, "seed": 0},
        {"method": "msp", "split": "tgt_test", "ts_setting": "none", "metric": "accuracy",
         "value": 0.9, "n": 100, "seed": 1},
    ]
    out = pivot(rows, ["method", "split", "ts_setting"])
    assert len(out) == 1
    assert out[0]["accuracy"] == pytest.approx(0.85)
    assert out[0]["accuracy__n_seeds"] == 2
    assert out[0]["accuracy__std"] == pytest.approx(0.0707106781, rel=1e-6)


def test_pivot_ignores_null_values_but_keeps_key():
    """null 不参与均值；若某 key 所有值都是 null，则该指标不出现（而不是写 0）。"""
    rows = [
        {"method": "msp", "split": "tgt_test", "ts_setting": "none",
         "metric": "coverage@95acc", "value": None, "n": 10, "seed": 0},
        {"method": "msp", "split": "tgt_test", "ts_setting": "none",
         "metric": "accuracy", "value": 0.5, "n": 10, "seed": 0},
    ]
    out = pivot(rows, ["method", "split", "ts_setting"])
    assert out[0]["accuracy"] == 0.5
    assert "coverage@95acc" not in out[0]


def test_pivot_orders_methods_msp_mcd_ens():
    rows = [{"method": m, "split": "tgt_test", "ts_setting": "none", "metric": "accuracy",
             "value": 0.5, "n": 1, "seed": 0} for m in ("ens", "msp", "mcd")]
    out = pivot(rows, ["method", "split", "ts_setting"])
    assert [r["method"] for r in out] == ["msp", "mcd", "ens"]


# --------------------------------------------------------------- write/read
def test_write_csv_has_command_header_and_roundtrips(tmp_path):
    recs = [{"method": "msp", "accuracy": 0.8, "note": None}]
    p = tmp_path / "T.csv"
    write_csv(p, recs, ["method", "accuracy", "note"], command="python -m x")
    text = p.read_text(encoding="utf-8")
    assert text.startswith("# command: python -m x")
    assert "# rows: 1" in text
    back = read_table(p)
    assert back[0]["method"] == "msp" and back[0]["accuracy"] == "0.800000"


def test_write_csv_empty_is_explicit(tmp_path):
    p = tmp_path / "empty.csv"
    write_csv(p, [], None, command="cmd")
    text = p.read_text(encoding="utf-8")
    assert "空表" in text
    assert read_table(p) == []


# ------------------------------------------------------------ family summary
def test_per_family_summary_counts_metrics_and_max_n():
    rows = [
        {"method": "msp", "split": "tgt_test", "ts_setting": "none", "metric": "accuracy",
         "n": 100, "subset": "in6"},
        {"method": "msp", "split": "tgt_test", "ts_setting": "none", "metric": "auroc",
         "n": 200, "subset": "ood_vs_in6"},
    ]
    fam = per_family_summary(rows)
    assert fam["msp|tgt_test|none"]["n_metrics"] == 2
    assert fam["msp|tgt_test|none"]["max_n"] == 200
    assert set(fam["msp|tgt_test|none"]["subsets"]) == {"in6", "ood_vs_in6"}


def test_long_columns_include_contract_fields():
    for f in ("method", "seed", "split", "ts_setting", "subset", "metric", "value", "n"):
        assert f in LONG_COLUMNS
