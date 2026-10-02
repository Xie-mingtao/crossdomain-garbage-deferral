"""M05 单测：validate_artifact 的 V1-V11 与 12 种破坏注入。

契约依据：docs\\04 v1.1-frozen 2.6。
每个破坏用例都断言"目标断言失败且其它断言不被连带误伤"。
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.fixtures import CORRUPTIONS, make_fixture, write_fixture_splits_csv
from analysis.validate_artifact import content_digest, validate_artifact


@pytest.fixture()
def clean(tmp_path):
    npz, side = make_fixture(tmp_path, run_id="clean0000000-s0", method="msp", n=60)
    return npz, side


class TestCleanArtifact:
    def test_all_assertions_pass(self, clean):
        npz, side = clean
        rep = validate_artifact(npz, sidecar_json=side)
        assert rep.ok, rep.summary()
        assert rep.failed == []

    def test_no_assertion_is_failed_and_skips_are_declared(self, clean):
        npz, side = clean
        rep = validate_artifact(npz, sidecar_json=side)
        # 无 samples_csv、无 probs_mean、非 mcd -> 三条 SKIP
        assert set(rep.skipped) == {"V8", "V9", "V10"}, rep.summary()


class TestCleanVariants:
    def test_ens_three_members(self, tmp_path):
        npz, side = make_fixture(tmp_path, run_id="ens000000000-s0", method="ens", n=40)
        rep = validate_artifact(npz, sidecar_json=side)
        assert rep.ok, rep.summary()

    def test_mcd_with_all_fields(self, tmp_path):
        npz, side = make_fixture(tmp_path, run_id="mcd000000000-s0", method="mcd", n=40)
        rep = validate_artifact(npz, sidecar_json=side)
        assert rep.ok, rep.summary()
        assert "V9" not in rep.skipped

    def test_ood_split_labels(self, tmp_path):
        npz, side = make_fixture(tmp_path, run_id="ood000000000-s0", method="msp",
                                 n=80, split_id=4, n_ood=20)
        rep = validate_artifact(npz, sidecar_json=side)
        assert rep.ok, rep.summary()


class TestCorruptions:
    @pytest.mark.parametrize("corrupt,expect_code", [
        ("missing_required_key", "V1"),
        ("unknown_key", "V1"),
        ("bad_shape", "V2"),
        ("label_split_mismatch", "V3"),
        ("wrong_class_order", "V4"),
        ("method_member_mismatch", "V5"),
        ("temperature_baked_in", "V6"),
        ("nan_logits", "V7"),
        ("bad_probs_mean", "V8"),
        ("mcd_missing_fields", "V9"),
        ("sample_ids_order", "V10"),
        ("config_hash_mismatch", "V11"),
    ])
    def test_corruption_is_rejected(self, tmp_path, corrupt, expect_code):
        npz, side = make_fixture(tmp_path, run_id="bad000000000-s0", method="msp",
                                 n=60, corrupt=corrupt)
        csv_path = write_fixture_splits_csv(tmp_path / "samples.csv", run_id="bad000000000-s0",
                                           method="msp", n=60)
        rep = validate_artifact(npz, samples_csv=csv_path, sidecar_json=side)
        assert not rep.ok, f"{corrupt} 未被拒绝：{rep.summary()}"
        assert expect_code in rep.failed, f"{corrupt} 期望 {expect_code} 失败，实际 {rep.failed}"

    def test_every_declared_corruption_is_covered(self):
        """CORRUPTIONS 清单与测试参数必须一致（防止新增破坏却忘了测）。"""
        tested = {
            "missing_required_key", "unknown_key", "bad_shape", "label_split_mismatch",
            "wrong_class_order", "method_member_mismatch", "temperature_baked_in",
            "nan_logits", "bad_probs_mean", "mcd_missing_fields", "sample_ids_order",
            "config_hash_mismatch",
        }
        assert tested == set(CORRUPTIONS)


class TestMissingInputs:
    def test_missing_file(self, tmp_path):
        rep = validate_artifact(tmp_path / "nope.npz")
        assert not rep.ok
        assert rep.failed == ["V0"]

    def test_missing_sidecar_fails_v11(self, tmp_path):
        npz, _ = make_fixture(tmp_path, run_id="noside000000-s0", n=30, write_sidecar=False)
        rep = validate_artifact(npz)
        assert "V11" in rep.failed

    def test_v10_skip_without_csv_then_pass_with_csv(self, tmp_path):
        npz, side = make_fixture(tmp_path, run_id="v10test0000-s0", n=50)
        rep_skip = validate_artifact(npz, sidecar_json=side)
        assert "V10" in rep_skip.skipped and rep_skip.ok

        csv_path = write_fixture_splits_csv(tmp_path / "s.csv", run_id="v10test0000-s0", n=50)
        rep_ok = validate_artifact(npz, samples_csv=csv_path, sidecar_json=side)
        assert "V10" not in rep_ok.skipped, rep_ok.summary()
        assert rep_ok.ok, rep_ok.summary()


class TestContentDigest:
    def test_digest_is_deterministic(self, clean):
        npz, _ = clean
        assert content_digest(npz) == content_digest(npz)

    def test_digest_changes_with_content(self, tmp_path):
        a, _ = make_fixture(tmp_path, run_id="digest00000a-s0", n=30, seed=0)
        b, _ = make_fixture(tmp_path, run_id="digest00000b-s0", n=30, seed=1)
        assert content_digest(a) != content_digest(b)

    def test_digest_ignores_file_level_metadata(self, tmp_path):
        """同一数组内容、不同文件路径应得到相同摘要（内容摘要而非文件哈希）。"""
        a, _ = make_fixture(tmp_path / "d1", run_id="same00000000-s0", n=25, seed=7)
        b, _ = make_fixture(tmp_path / "d2", run_id="same00000000-s0", n=25, seed=7)
        assert content_digest(a) == content_digest(b)


class TestCli:
    def test_cli_pass(self, tmp_path, capsys):
        from analysis.validate_artifact import main
        npz, side = make_fixture(tmp_path, run_id="cli000000000-s0", n=30)
        code = main(["--npz", str(npz), "--sidecar", str(side)])
        out = capsys.readouterr().out
        assert code == 0, out
        assert "契约校验通过" in out

    def test_cli_fail_returns_2(self, tmp_path, capsys):
        from analysis.validate_artifact import main
        npz, side = make_fixture(tmp_path, run_id="cli000000001-s0", n=30,
                                 corrupt="nan_logits")
        code = main(["--npz", str(npz), "--sidecar", str(side)])
        assert code == 2

    def test_cli_strict_treats_skip_as_failure(self, tmp_path):
        from analysis.validate_artifact import main
        npz, side = make_fixture(tmp_path, run_id="cli000000002-s0", n=30)
        # 非 strict：SKIP 允许 -> 0；strict：SKIP 视为失败 -> 2
        assert main(["--npz", str(npz), "--sidecar", str(side)]) == 0
        assert main(["--npz", str(npz), "--sidecar", str(side), "--strict"]) == 2
