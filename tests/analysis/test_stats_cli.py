"""M08 单测：配对 bootstrap 的显著/不显著/可复现与拒绝路径（契约 §5；docs\\07 §12.4）。"""

from __future__ import annotations

import json

import pytest
import yaml

from analysis import stats as S
from analysis.fixtures import make_fixture


def _spec(tmp_path, a_npz, b_npz, metric="aurc", name="t_spec", **over):
    spec = {
        "report_id": name,
        "split": "tgt_test",
        "subset": "in6",
        "metric": metric,
        "a": {"npz": str(a_npz), "ts_setting": "none"},
        "b": {"npz": str(b_npz), "ts_setting": "none"},
        "resamples": 200,
        "seed": 12345,
    }
    spec.update(over)
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    return p


@pytest.fixture()
def pair(tmp_path):
    a, _ = make_fixture(tmp_path / "runs", run_id="msp000000001-s0", method="msp",
                        n=400, split_id=4, seed=0)
    b, _ = make_fixture(tmp_path / "runs", run_id="msp000000002-s0", method="msp",
                        n=400, split_id=4, seed=0, perfect_ranking=True)
    return a, b


class TestVerdicts:
    def test_significant(self, pair, tmp_path):
        a, b = pair
        code, out, summary = S.run_stats(_spec(tmp_path, a, b), tmp_path / "out", command="t")
        assert code == 0, summary
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["orientation"] == "lower_better"
        assert payload["point"]["delta"] > 0          # AURC 越小越好：A 差于 B → delta>0
        assert payload["verdict"] == "significant", payload
        assert payload["bootstrap"]["ci_low"] > 0
        assert payload["bootstrap"]["paired"] is True

    def test_not_significant_when_identical(self, pair, tmp_path):
        a, b = pair
        code, out, _ = S.run_stats(_spec(tmp_path, a, a), tmp_path / "out", command="t")
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["point"]["delta"] == 0.0
        assert payload["verdict"] == "not_significant"

    def test_reproducible_bytes(self, pair, tmp_path):
        a, b = pair
        spec = _spec(tmp_path, a, b)
        _, out1, _ = S.run_stats(spec, tmp_path / "o1", command="python -m analysis.stats --spec x")
        _, out2, _ = S.run_stats(spec, tmp_path / "o2", command="python -m analysis.stats --spec x")
        assert out1.read_bytes() == out2.read_bytes()

    def test_orientation_higher_better(self, pair, tmp_path):
        a, b = pair
        code, out, _ = S.run_stats(_spec(tmp_path, a, b, metric="accuracy"), tmp_path / "out", command="t")
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["orientation"] == "higher_better"
        assert payload["point"]["delta"] == payload["point"]["b"] - payload["point"]["a"]


class TestRejections:
    def test_unpaired_labels_rejected(self, tmp_path):
        a, _ = make_fixture(tmp_path / "runs", run_id="msp000000001-s0", method="msp",
                            n=200, split_id=4, seed=0)
        b, _ = make_fixture(tmp_path / "runs", run_id="msp000000003-s0", method="msp",
                            n=200, split_id=4, seed=7)      # 不同 seed -> 标签序列不同
        code, _, msg = S.run_stats(_spec(tmp_path, a, b), tmp_path / "out")
        assert code == 2 and "配对" in msg

    def test_missing_run_rejected(self, tmp_path):
        a, b = make_fixture(tmp_path / "runs", run_id="msp000000001-s0", method="msp",
                            n=100, split_id=4, seed=0)
        spec = _spec(tmp_path, a, b)
        spec.write_text(spec.read_text(encoding="utf-8").replace(str(b), str(tmp_path / "nope.npz")),
                        encoding="utf-8")
        code, _, msg = S.run_stats(spec, tmp_path / "out")
        assert code == 2 and "不存在" in msg

    def test_unknown_metric_exit4(self, pair, tmp_path):
        a, b = pair
        code, _, msg = S.run_stats(_spec(tmp_path, a, b, metric="not_a_metric"), tmp_path / "out")
        assert code == 4

    def test_unknown_key_exit4(self, pair, tmp_path):
        a, b = pair
        code, _, msg = S.run_stats(_spec(tmp_path, a, b, bogus=1), tmp_path / "out")
        assert code == 4 and "未知键" in msg

    def test_missing_required_key_exit4(self, pair, tmp_path):
        a, b = pair
        p = _spec(tmp_path, a, b)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        data.pop("split")
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        code, _, msg = S.run_stats(p, tmp_path / "out")
        assert code == 4 and "缺少必填键" in msg


class TestCLI:
    def test_main_writes_report(self, pair, tmp_path):
        a, b = pair
        spec = _spec(tmp_path, a, b)
        assert S.main(["--spec", str(spec), "--out", str(tmp_path / "cli_out")]) == 0
        assert (tmp_path / "cli_out" / "t_spec.json").exists()
