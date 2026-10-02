"""M09 单测：图/表/报告产物、溯源字段与复跑一致性（契约 C9；docs\\07 §14）。"""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
import yaml
from PIL import Image

from analysis import report as R
from analysis.fixtures import make_fixture


@pytest.fixture()
def runs(tmp_path):
    a, _ = make_fixture(tmp_path / "runs", run_id="msp000000001-s0", method="msp",
                        n=200, split_id=4, seed=0, perfect_ranking=True)
    b, _ = make_fixture(tmp_path / "runs", run_id="ens000000001-s0", method="ens",
                        n=200, split_id=4, seed=0)
    return a, b


def _spec(tmp_path, a, b, name="rep_test", fig_type="risk_coverage"):
    spec = {
        "report_id": name,
        "title": "单测报告",
        "figures": [
            {"id": "F_test_rc", "type": fig_type, "split": "tgt_test",
             "runs": [{"npz": str(a), "ts_setting": "none", "label": "msp"},
                      {"npz": str(b), "ts_setting": "none", "label": "ens"}]},
        ],
        "tables": [
            {"id": "T_test_budget", "type": "budget_accuracy", "split": "tgt_test",
             "budgets": [0.10, 0.20],
             "runs": [{"npz": str(a), "ts_setting": "none"}, {"npz": str(b), "ts_setting": "none"}]},
        ],
    }
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    return p


class TestArtifacts:
    def test_builds_figure_table_report_with_provenance(self, runs, tmp_path):
        a, b = runs
        fig_dir, tab_dir, rep_dir = tmp_path / "f", tmp_path / "t", tmp_path / "r"
        code, report, summary = R.build_report(_spec(tmp_path, a, b), fig_dir, tab_dir, rep_dir,
                                               command="python -m analysis.report --spec x")
        assert code == 0, summary
        png = fig_dir / "F_test_rc.png"
        assert png.exists() and png.stat().st_size > 5000
        prov = json.loads((fig_dir / "F_test_rc.png.provenance.json").read_text(encoding="utf-8"))
        assert prov["command"].startswith("python -m analysis.report")
        assert len(prov["sources"]) == 2 and all(s["content_digest"] for s in prov["sources"])
        with Image.open(png) as im:
            assert "analysis.report" in (im.text or {}).get("Description", "")
        csv_path = tab_dir / "T_test_budget.csv"
        lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1 + 2 * 2                     # 表头 + 2 策略 × 2 预算
        md = report.read_text(encoding="utf-8")
        assert "F_test_rc.png" in md and "T_test_budget.csv" in md

    def test_png_reproducible_byte_identical(self, runs, tmp_path):
        a, b = runs
        R.build_report(_spec(tmp_path, a, b), tmp_path / "f1", tmp_path / "t1", tmp_path / "r1",
                       command="cmd")
        R.build_report(_spec(tmp_path, a, b), tmp_path / "f2", tmp_path / "t2", tmp_path / "r2",
                       command="cmd")
        h1 = hashlib.sha256((tmp_path / "f1" / "F_test_rc.png").read_bytes()).hexdigest()
        h2 = hashlib.sha256((tmp_path / "f2" / "F_test_rc.png").read_bytes()).hexdigest()
        assert h1 == h2

    def test_index_resolution_by_method_seed(self, runs, tmp_path):
        a, _ = runs
        runs_dir = tmp_path / "runs"
        (runs_dir / "index.csv").write_text(
            "run_id,method,split_id,seed\nmsp000000001-s0,msp,4,0\n", encoding="utf-8")
        spec = {
            "report_id": "rep_idx", "runs_dir": str(runs_dir),
            "figures": [{"id": "F_idx", "type": "risk_coverage", "split": "tgt_test",
                         "runs": [{"method": "msp", "seed": 0, "ts_setting": "none"}]}],
        }
        p = tmp_path / "idx.yaml"
        p.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
        code, _, summary = R.build_report(p, tmp_path / "f", tmp_path / "t", tmp_path / "r")
        assert code == 0, summary
        assert (tmp_path / "f" / "F_idx.png").exists()

    def test_reliability_and_ood_figures(self, runs, tmp_path):
        a, b = runs
        ood, _ = make_fixture(tmp_path / "runs", run_id="ood000000001-s0", method="msp",
                              n=60, split_id=4, seed=0, n_ood=60)
        spec = {
            "report_id": "rep_more",
            "figures": [
                {"id": "F_rel", "type": "reliability", "split": "tgt_test",
                 "runs": [{"npz": str(a), "ts_setting": "none"}]},
                {"id": "F_roc", "type": "ood_roc", "split": "tgt_test",
                 "runs": [{"npz": str(a), "ts_setting": "none"}, {"npz": str(ood), "ts_setting": "none"}]},
            ],
        }
        p = tmp_path / "more.yaml"
        p.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
        code, _, summary = R.build_report(p, tmp_path / "f", tmp_path / "t", tmp_path / "r")
        assert code == 0, summary
        assert (tmp_path / "f" / "F_rel.png").exists()
        assert (tmp_path / "f" / "F_roc.png").exists()


class TestMetricsTable:
    """评审 08 §4：T1 主表必须带出 k_support / low_support，低支撑行加 † 并附表注。"""

    @pytest.fixture()
    def metrics_dir(self, tmp_path):
        mdir = tmp_path / "metrics"
        mdir.mkdir()
        payload = {
            "run_id": "msp000000001-s0", "ts_setting": "none",
            "rows": [
                {"metric": "accuracy", "subset": "in6", "value": 0.5, "ci_low": 0.4,
                 "ci_high": 0.6, "n": 200},
                {"metric": "coverage@95acc", "subset": "in6", "value": 0.0033,
                 "ci_low": None, "ci_high": None, "n": 200,
                 "k_support": 1, "low_support": True},
                {"metric": "coverage@90acc", "subset": "in6", "value": 0.9, "ci_low": 0.8,
                 "ci_high": 0.95, "n": 200, "k_support": 180, "low_support": False},
            ],
        }
        (mdir / "msp000000001-s0__none.json").write_text(json.dumps(payload), encoding="utf-8")
        return mdir

    def _build(self, tmp_path, npz, metrics_dir):
        spec = {
            "report_id": "rep_t1",
            "tables": [{"id": "T1", "type": "metrics", "split": "tgt_test",
                        "metrics_dir": str(metrics_dir),
                        "metrics": ["accuracy", "coverage@95acc", "coverage@90acc"],
                        "runs": [{"npz": str(npz), "ts_setting": "none"}]}],
        }
        p = tmp_path / "t1.yaml"
        p.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
        return R.build_report(p, tmp_path / "f", tmp_path / "t", tmp_path / "r")

    def test_columns_flag_and_note(self, runs, tmp_path, metrics_dir):
        a, _ = runs
        code, _, summary = self._build(tmp_path, a, metrics_dir)
        assert code == 0, summary
        rows = [r for r in csv.reader((tmp_path / "t" / "T1.csv").open(encoding="utf-8"))]
        assert rows[0][6:9] == ["k_support", "low_support", "flag"]
        data = {r[1]: r for r in rows[1:] if len(r) == 9}
        assert data["coverage@95acc"][6] == "1"
        assert data["coverage@95acc"][7] == "true"
        assert data["coverage@95acc"][8] == "†"
        assert data["accuracy"][8] == "" and data["accuracy"][6] == ""
        assert data["coverage@90acc"][7] == "false" and data["coverage@90acc"][8] == ""
        assert any("k_support < 30，仅作参考，不作结论性表述" in cell
                   for row in rows for cell in row)

    def test_no_note_when_all_support_ok(self, runs, tmp_path, metrics_dir):
        a, _ = runs
        path = metrics_dir / "msp000000001-s0__none.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["rows"] = [r for r in payload["rows"] if r["metric"] != "coverage@95acc"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        code, _, summary = self._build(tmp_path, a, metrics_dir)
        assert code == 0, summary
        text = (tmp_path / "t" / "T1.csv").read_text(encoding="utf-8")
        assert "†" not in text and "表注" not in text


class TestRejections:
    def test_unknown_figure_type_exit4(self, runs, tmp_path):
        a, b = runs
        code, _, msg = R.build_report(_spec(tmp_path, a, b, fig_type="unknown_kind"),
                                      tmp_path / "f", tmp_path / "t", tmp_path / "r")
        assert code == 4 and "未知图类型" in msg

    def test_missing_run_exit2(self, runs, tmp_path):
        a, b = runs
        p = _spec(tmp_path, a, b)
        p.write_text(p.read_text(encoding="utf-8").replace(str(a), str(tmp_path / "nope.npz")),
                     encoding="utf-8")
        code, _, msg = R.build_report(p, tmp_path / "f", tmp_path / "t", tmp_path / "r")
        assert code == 2 and "不存在" in msg

    def test_bad_spec_exit4(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("figures: []\n", encoding="utf-8")     # 缺 report_id
        code, _, msg = R.build_report(p, tmp_path / "f", tmp_path / "t", tmp_path / "r")
        assert code == 4
