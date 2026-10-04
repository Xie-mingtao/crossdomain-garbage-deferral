"""M06 单测：温度拟合的正确性、T5/T6/T7/T8 与退出码（契约 §3）。"""

from __future__ import annotations

import json
import types

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from analysis import temperature
from analysis.fixtures import make_fixture
from analysis.lib.probs import to_probs


def _synthetic_with_known_T(n: int, T0: float, seed: int = 0):
    """生成"真模型 = softmax(z)"、但产物 logits 被放大 T0 倍的合成数据。

    用最大似然恢复时，最优 T 应 ≈ T0（大 N 下）。
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 2.0, size=(n, 6))
    p = to_probs(z)
    y = np.array([rng.choice(6, p=p[i]) for i in range(n)], dtype=np.int64)
    logits = (z * T0)[None, :, :]          # (1, N, 6)
    return logits, y


class TestFit:
    def test_recovers_known_temperature(self):
        logits, y = _synthetic_with_known_T(40000, T0=1.5, seed=1)
        fit = temperature.fit_temperature(logits, y)
        # 统计一致性：有限样本下 MLE 有 O(1/sqrt(n)) 波动，容差 0.02
        assert abs(fit["T"] - 1.5) < 0.02
        # 优化器正确性：与 Brent 参考最优一致（<1e-3，满足 docs\00 的验收表述）
        ref = minimize_scalar(lambda t: temperature._nll_at_T(logits, y, t),
                              bounds=(0.5, 3.0), method="bounded",
                              options={"xatol": 1e-10})
        assert abs(fit["T"] - float(ref.x)) < 1e-3
        assert fit["nll_after"] < fit["nll_before"]
        assert fit["converged"] is True

    def test_already_calibrated_stays_near_one(self):
        logits, y = _synthetic_with_known_T(8000, T0=1.0, seed=2)
        fit = temperature.fit_temperature(logits, y)
        assert abs(fit["T"] - 1.0) < 0.05

    def test_empty_val_raises(self):
        with pytest.raises(temperature.TemperatureFitError):
            temperature.fit_temperature(np.zeros((1, 0, 6), dtype=np.float32), np.zeros(0, dtype=np.int64))

    def test_ood_labels_raise(self):
        logits, y = _synthetic_with_known_T(50, T0=1.2, seed=3)
        y2 = y.copy()
        y2[0] = -1
        with pytest.raises(temperature.TemperatureFitError):
            temperature.fit_temperature(logits, y2)

    def test_bad_optimizer_result_exit3_path(self, monkeypatch):
        """T<=0 / 非有限（契约 T2）：注入坏优化结果必须抛 TemperatureFitError。"""
        logits, y = _synthetic_with_known_T(50, T0=1.2, seed=4)

        def fake_optimize(fn, x0, max_iter, tol):
            return types.SimpleNamespace(x=np.array([-0.5]), success=False, nit=3)

        monkeypatch.setattr(temperature, "_optimize", fake_optimize)
        with pytest.raises(temperature.TemperatureFitError):
            temperature.fit_temperature(logits, y)


class TestCLI:
    @pytest.fixture()
    def trio(self, tmp_path):
        src_val, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000001-s0", method="msp",
                                  n=80, split_id=1, seed=0)
        tgt_val, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000002-s0", method="msp",
                                  n=60, split_id=3, seed=0)
        anchor, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000003-s0", method="msp",
                                 n=70, split_id=4, seed=0)
        return src_val, tgt_val, anchor

    def _args(self, anchor, tmp_path, src=None, tgt=None, index=None):
        # 必须显式给 --index：默认值指向真实的 artifacts/runs/index.csv，
        # 一旦本机跑过正式导出，测试就会去解析真实产物而失败（曾发生）。
        if index is None:
            index = tmp_path / "runs" / "index.csv"
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text("run_id,method,split_id,dataset_tag,seed,config_hash,"
                             "content_digest,created_at\n", encoding="utf-8")
        a = ["--npz", str(anchor), "--out-dir", str(tmp_path / "out"), "--index", str(index)]
        if src is not None:
            a += ["--src-val-npz", str(src)]
        if tgt is not None:
            a += ["--tgt-val-npz", str(tgt)]
        return a

    def test_cli_writes_temperature_json(self, trio, tmp_path):
        src_val, tgt_val, anchor = trio
        assert temperature.main(self._args(anchor, tmp_path, src_val, tgt_val)) == 0
        out = json.loads((tmp_path / "out" / f"{anchor.stem}.json").read_text(encoding="utf-8"))
        assert out["method"] == "msp" and out["seed"] == 0
        m = out["members"][0]
        assert m["T_src"] > 0 and m["T_tgt_oracle"] > 0
        assert m["fit"]["src"]["split"] == "src_val" and m["fit"]["src"]["n"] == 80
        assert "scope=method" in out["notes"]

    def test_missing_tgt_writes_null(self, trio, tmp_path):
        src_val, tgt_val, anchor = trio
        assert temperature.main(self._args(anchor, tmp_path, src_val, None)) == 0
        out = json.loads((tmp_path / "out" / f"{anchor.stem}.json").read_text(encoding="utf-8"))
        m = out["members"][0]
        assert m["T_tgt_oracle"] is None
        assert m["fit"]["tgt_oracle"]["n"] == 0
        assert "T5" in out["notes"]

    def test_t8_rejects_test_split_as_fit_input(self, trio, tmp_path):
        src_val, tgt_val, anchor = trio
        src_test, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000004-s0", method="msp",
                                   n=60, split_id=2, seed=0)
        # 用 src_test 拟合 -> T8
        assert temperature.main(self._args(anchor, tmp_path, src_test, tgt_val)) == 2

    def test_t7_rejects_cross_seed(self, trio, tmp_path):
        src_val, tgt_val, anchor = trio
        other_seed, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000005-s0", method="msp",
                                     n=60, split_id=1, seed=1)
        assert temperature.main(self._args(anchor, tmp_path, other_seed, tgt_val)) == 2

    def test_t6_small_n_note(self, tmp_path):
        small, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000006-s0", method="msp",
                                n=20, split_id=1, seed=0)
        tgt_val, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000007-s0", method="msp",
                                  n=40, split_id=3, seed=0)
        anchor, _ = make_fixture(tmp_path / "runs", run_id="aaaa00000008-s0", method="msp",
                                 n=40, split_id=4, seed=0)
        assert temperature.main(["--npz", str(anchor), "--src-val-npz", str(small),
                                 "--tgt-val-npz", str(tgt_val),
                                 "--out-dir", str(tmp_path / "out")]) == 0
        out = json.loads((tmp_path / "out" / f"{anchor.stem}.json").read_text(encoding="utf-8"))
        assert "T6" in out["notes"]

    def test_bad_optimizer_exit_code_3(self, trio, tmp_path, monkeypatch):
        src_val, tgt_val, anchor = trio
        monkeypatch.setattr(temperature, "_optimize",
                            lambda fn, x0, max_iter, tol: types.SimpleNamespace(
                                x=np.array([-1.0]), success=False, nit=1))
        assert temperature.main(self._args(anchor, tmp_path, src_val, tgt_val)) == 3
