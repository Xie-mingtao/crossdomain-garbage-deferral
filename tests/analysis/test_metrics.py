"""M07 单测：指标长表的结构、口径与 OOD/温度分支（契约 §4；docs\\07 §11.2 硬断言）。"""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from analysis import metrics as M
from analysis.fixtures import make_fixture
from analysis.lib.ood import auroc
from analysis.lib.probs import to_probs


def _cfg(tmp_path, **over):
    cfg = {
        "bootstrap": {"resamples": 100, "seed": 12345},
        "coverage_points": [0.10, 0.20],
        "budgets": [0.10, 0.20],
        "accuracy_targets": [0.95],
        "calibration": {"primary_bins": 15, "secondary_bins": 10},
        "human_acc": 1.0,
    }
    cfg.update(over)
    p = tmp_path / "metrics.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return p


def _iso_index(tmp_path):
    """隔离用空 index.csv。

    为什么必须显式传：`compute_metrics` 的 `index_path` 默认指向**真实的**
    `artifacts/runs/index.csv`，用于给 --run-id 找 OOD / 温度伙伴。测试若不覆盖，
    一旦本机跑过正式导出（index 里出现同 (method, seed) 的条目），测试就会去
    解析真实产物——曾因此在流水线首次跑通后立刻失败 3 例。
    """
    p = tmp_path / "runs" / "index.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("run_id,method,split_id,dataset_tag,seed,config_hash,"
                 "content_digest,created_at\n", encoding="utf-8")
    return p


def _find(payload, metric, subset="in6"):
    hits = [r for r in payload["rows"] if r["metric"] == metric and r["subset"] == subset]
    assert hits, f"缺少指标 {metric}"
    return hits[0]


@pytest.fixture()
def tgt_run(tmp_path):
    npz, _ = make_fixture(tmp_path / "runs", run_id="msp000000001-s0", method="msp",
                          n=200, split_id=4, seed=0, perfect_ranking=True)
    return npz


class TestCore:
    def test_accuracy_matches_manual_and_n(self, tgt_run, tmp_path):
        code, out, _ = M.compute_metrics("msp000000001-s0", "none", _cfg(tmp_path),
                                         tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path), command="t")
        assert code == 0 and out.exists()
        payload = json.loads(out.read_text(encoding="utf-8"))
        with np.load(tgt_run, allow_pickle=False) as d:
            logits = d["logits"].astype(np.float64)
            labels = d["labels"].astype(np.int64)
        p = to_probs(logits).mean(axis=0)
        manual = float((p.argmax(axis=1) == labels).mean())
        assert _find(payload, "accuracy")["value"] == pytest.approx(manual, abs=1e-9)
        assert _find(payload, "accuracy")["n"] == 200
        # 每条记录都必须有 subset 与 n（docs\\07 §11.2 第 3 条）
        for r in payload["rows"]:
            assert "subset" in r and "n" in r
            assert r["subset"] in ("in6", "ood_vs_in6", "all")

    def test_kept_set_metrics_and_coverage_support(self, tgt_run, tmp_path):
        code, out, _ = M.compute_metrics("msp000000001-s0", "none", _cfg(tmp_path),
                                         tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path))
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        aurc_row = _find(payload, "aurc")
        err_row = _find(payload, "err_all_baseline")
        assert aurc_row["value"] is not None
        assert err_row["value"] is not None
        cov = _find(payload, "coverage@95acc")
        assert cov["value"] is None or (0.0 < cov["value"] <= 1.0)
        if cov["value"] is not None:
            assert cov["k_support"] is not None
            assert cov["low_support"] == (cov["k_support"] < 30)
        # 契约要求 ECE 落 bin 信息
        assert payload["meta"]["ece_15bin"]["n_bins_used"] >= 1
        assert len(payload["meta"]["ece_15bin"]["bin_edges"]) >= 2

    def test_ci_fields(self, tgt_run, tmp_path):
        _, out, _ = M.compute_metrics("msp000000001-s0", "none", _cfg(tmp_path),
                                      tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path))
        payload = json.loads(out.read_text(encoding="utf-8"))
        acc = _find(payload, "accuracy")
        assert acc["ci_method"] == "bootstrap" and acc["ci_resamples"] == 100
        assert acc["ci_low"] <= acc["value"] <= acc["ci_high"]
        # 效率类指标缺失时不得凭空产生
        assert all(not r["metric"].startswith("latency") for r in payload["rows"])

    def test_loss_recovered_null_without_src_acc(self, tgt_run, tmp_path):
        _, out, _ = M.compute_metrics("msp000000001-s0", "none", _cfg(tmp_path),
                                      tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path))
        payload = json.loads(out.read_text(encoding="utf-8"))
        rec = _find(payload, "loss_recovered@10")
        assert rec["value"] is None and rec["ci_method"] == "none"
        assert "loss_recovered_note" in payload["meta"]


class TestTemperature:
    def test_ts_src_requires_temperature(self, tgt_run, tmp_path):
        # `--ts src` 必须能找到温度文件；这里给一个空 temp_dir，
        # 否则会命中本机真实的 artifacts/temperatures/（曾因此误判为"找到温度"）
        code, _, msg = M.compute_metrics("msp000000001-s0", "src", _cfg(tmp_path),
                                         tmp_path / "out", run_npz=tgt_run,
                                         index_path=_iso_index(tmp_path),
                                         temp_dir=tmp_path / "no_temps")
        assert code == 2 and "温度" in msg

    def test_ts_src_uses_T_and_adds_isotonic_rows(self, tgt_run, tmp_path):
        tfile = tmp_path / "temp.json"
        tfile.write_text(json.dumps({
            "schema_version": "1.0.0", "run_id": "msp000000001-s0", "method": "msp", "seed": 0,
            "members": [{"member_id": 0, "T_src": 2.0, "T_tgt_oracle": None}],
        }), encoding="utf-8")
        code, out, _ = M.compute_metrics("msp000000001-s0", "src", _cfg(tmp_path),
                                         tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path),
                                         temperature_file=tfile)
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["T"] == pytest.approx(2.0)
        assert payload["temperature_file"] == str(tfile)
        rho = _find(payload, "spearman_rho")
        assert rho["value"] is not None and -1.0 <= rho["value"] <= 1.0
        assert _find(payload, "delta_aurc")["value"] is not None


class TestOOD:
    def test_ood_rows_with_explicit_npz(self, tgt_run, tmp_path):
        ood_npz, _ = make_fixture(tmp_path / "runs", run_id="ood000000001-s0", method="msp",
                                  n=40, split_id=4, seed=0, n_ood=40)
        code, out, _ = M.compute_metrics("msp000000001-s0", "none", _cfg(tmp_path),
                                         tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path), ood_npz=ood_npz)
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        a_roc = _find(payload, "auroc", subset="ood_vs_in6")
        assert 0.0 <= a_roc["value"] <= 1.0
        assert a_roc["n"] == 240 and a_roc["n_id"] == 200 and a_roc["n_ood"] == 40
        fpr = _find(payload, "fpr@95tpr", subset="ood_vs_in6")
        assert 0.0 <= fpr["value"] <= 1.0
        # in6 指标不得被 OOD 污染
        assert _find(payload, "accuracy")["n"] == 200

    def test_ood_from_ood_side_via_index(self, tgt_run, tmp_path):
        ood_npz, _ = make_fixture(tmp_path / "runs", run_id="ood000000002-s0", method="msp",
                                  n=30, split_id=4, seed=0, n_ood=30)
        index = tmp_path / "runs" / "index.csv"
        index.write_text("run_id,method,split_id,dataset_tag,seed,config_hash,content_digest,created_at\n"
                         f"{tgt_run.stem},msp,4,realwaste,0,abcdef012345,,2026-10-02T00:00:00Z\n",
                         encoding="utf-8")
        code, out, _ = M.compute_metrics(tgt_run.stem, "none", _cfg(tmp_path), tmp_path / "out",
                                         run_npz=ood_npz, index_path=index)
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert _find(payload, "auroc", subset="ood_vs_in6")["n_ood"] == 30


class TestOODBootstrapCI:
    """评审 08 §3：OOD 指标的 CI 曾因两样本长度不同而恒为 null，修后必须给出真区间。"""

    def _fixture_pair(self, tmp_path, n_main=300, n_ood=120, perfect=None):
        if perfect is None:
            perfect = n_main == 300   # tools/run_smoke.py：split=4 且 method=msp 时 perfect_ranking=True
        runs = tmp_path / "runs"
        tgt, _ = make_fixture(runs, run_id="smk000000003-s0", method="msp",
                              n=n_main, split_id=4, seed=0, perfect_ranking=perfect)
        ood, _ = make_fixture(runs, run_id="smk000000005-s0", method="msp",
                              n=n_ood, split_id=4, seed=0, n_ood=n_ood, perfect_ranking=perfect)
        return tgt, ood

    def test_stratified_ci_matches_reviewed_snapshot(self, tmp_path):
        """复现评审 08 §3.4 独立算出的 OOD CI（与 tools/run_smoke.py 同数据同形状）。

        评审在旧冒烟夹具（300 ID / 120 OOD、seed=0、msp、perfect_ranking=True）上
        独立得到 AUROC CI95 ≈ [0.446516, 0.565855]；此处按 1e-12 冻结，防止 CI 再次退化。
        """
        tgt, ood = self._fixture_pair(tmp_path)
        d_tgt, d_ood = M._read_npz(tgt), M._read_npz(ood)
        id_scores = M._rank_score_for("msp", d_tgt["logits"], None)[d_tgt["labels"] >= 0]
        ood_scores = M._rank_score_for("msp", d_ood["logits"], None)[d_ood["labels"] == -1]
        M._reset_bootstrap_state()
        ci = M._bootstrap_ci_stratified(auroc, [(id_scores, id_scores.size),
                                                (ood_scores, ood_scores.size)], 1000, 12345)
        assert ci[0] is not None and ci[1] is not None
        assert ci == pytest.approx((0.4465159722222222, 0.5658552083333332), abs=1e-12)
        assert M._BOOTSTRAP_STATE["count"] == 0

    def test_ood_rows_have_real_ci_via_compute_metrics(self, tmp_path):
        tgt, ood = self._fixture_pair(tmp_path, n_main=200, n_ood=60)
        code, out, _ = M.compute_metrics(tgt.stem, "none", _cfg(tmp_path), tmp_path / "out",
                                         run_npz=tgt, ood_npz=ood)
        assert code == 0
        payload = json.loads(out.read_text(encoding="utf-8"))
        for metric in ("auroc", "fpr@95tpr"):
            row = _find(payload, metric, subset="ood_vs_in6")
            assert row["ci_low"] is not None and row["ci_high"] is not None, metric
            assert row["ci_method"] == "bootstrap" and row["ci_resamples"] == 100
            assert row["ci_low"] <= row["value"] <= row["ci_high"]

    def test_bootstrap_errors_and_warnings_recorded(self, tmp_path):
        tgt, ood = self._fixture_pair(tmp_path, n_main=200, n_ood=60)
        code, out, _ = M.compute_metrics(tgt.stem, "none", _cfg(tmp_path), tmp_path / "out",
                                         run_npz=tgt, ood_npz=ood)
        assert code == 0
        meta = json.loads(out.read_text(encoding="utf-8"))["meta"]
        assert set(meta["bootstrap_errors"]) == {"count", "first_error"}
        assert isinstance(meta["bootstrap_errors"]["count"], int)
        assert isinstance(meta["warnings"], list)

    def test_unequal_length_call_is_counted_not_silent(self):
        """旧调用方式（两样本长度不同走单索引 bootstrap）不得静默：必须计数并返回 None。"""
        M._reset_bootstrap_state()
        ci = M._bootstrap_ci(lambda a, b: float(np.mean(a) + np.mean(b)), 100, 12345,
                             np.zeros(50), np.zeros(11))
        assert ci == (None, None)
        assert M._BOOTSTRAP_STATE["count"] == 1
        assert "长度不一致" in (M._BOOTSTRAP_STATE["first_error"] or "")

    def test_key_metric_null_ci_emits_warn(self, tmp_path, monkeypatch):
        tgt, ood = self._fixture_pair(tmp_path, n_main=200, n_ood=60)
        monkeypatch.setattr(M, "_bootstrap_ci", lambda *a, **k: (None, None))
        code, out, msg = M.compute_metrics(tgt.stem, "none", _cfg(tmp_path), tmp_path / "out",
                                           run_npz=tgt, ood_npz=ood)
        assert code == 0
        warnings = json.loads(out.read_text(encoding="utf-8"))["meta"]["warnings"]
        assert warnings and any("CI 为 null" in w for w in warnings)
        assert "WARN" in msg
        assert M.last_warnings()

    def test_last_warnings_reset_between_calls(self, tmp_path, monkeypatch):
        tgt, _ = self._fixture_pair(tmp_path, n_main=120, n_ood=0)
        with monkeypatch.context() as m:
            m.setattr(M, "_bootstrap_ci", lambda *a, **k: (None, None))
            M.compute_metrics(tgt.stem, "none", _cfg(tmp_path), tmp_path / "out1", run_npz=tgt)
            assert M.last_warnings()
        M.compute_metrics(tgt.stem, "none", _cfg(tmp_path), tmp_path / "out2", run_npz=tgt)
        assert M.last_warnings() == []


class TestConfigAndCLI:
    def test_unknown_config_key_exit4(self, tgt_run, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("bogus: 1\n", encoding="utf-8")
        code, _, msg = M.compute_metrics("x", "none", p, tmp_path / "out", run_npz=tgt_run, index_path=_iso_index(tmp_path))
        assert code == 4 and "未知键" in msg

    def test_cli_writes_expected_path(self, tgt_run, tmp_path):
        cfg = _cfg(tmp_path)
        outdir = tmp_path / "cli_out"
        assert M.main(["--run-id", tgt_run.stem, "--npz", str(tgt_run), "--ts", "none",
                       "--config", str(cfg), "--out", str(outdir)]) == 0
        assert (outdir / f"{tgt_run.stem}__none.json").exists()
