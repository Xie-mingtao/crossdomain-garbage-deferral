"""tests/tools：samples4v3（D-24 扩样池）在图像库与评测层的接线。

覆盖三件事：
1. ``build_knn_bank.eval_sha1s`` 必须把 samples4v3 的 val/test 一并排除（否则 kNN 变查表）；
2. ``build_knn_bank.collect_samples_csv`` 只取指定划分、且字段映射正确；
3. ``eval_open_set.DATASETS`` 必须登记 household30 / trashbox 两个新域。
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
V3 = REPO / "data4" / "splits" / "samples4v3.csv"
SHA1_LEN = 16

pytestmark = pytest.mark.skipif(not V3.is_file(), reason="需要 data4/splits/samples4v3.csv（D-24）")


def _rows() -> list[dict]:
    with V3.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_eval_sha1s_excludes_v3_val_and_test():
    from tools.build_knn_bank import eval_sha1s

    ev = eval_sha1s()
    rows = [r for r in _rows() if r["split"] in ("val", "test") and r.get("file_sha1")]
    assert rows, "samples4v3 应含 val/test 行"
    missing = [r["file_sha1"][:SHA1_LEN] for r in rows if r["file_sha1"][:SHA1_LEN] not in ev]
    assert not missing, f"{len(missing)} 个 val/test 样本未进入排除集"


def test_eval_sha1s_covers_all_datasets_in_v3():
    """扩样数据集（household30/trashbox）的 val/test 也必须被排除。"""
    from tools.build_knn_bank import eval_sha1s

    ev = eval_sha1s()
    for tag in ("household30", "trashbox"):
        rows = [r for r in _rows()
                if r["dataset"] == tag and r["split"] in ("val", "test") and r.get("file_sha1")]
        for r in rows:
            assert r["file_sha1"][:SHA1_LEN] in ev, f"{tag} {r['rel_path']} 未排除"


def test_collect_samples_csv_only_takes_requested_split():
    from tools.build_knn_bank import collect_samples_csv

    got = collect_samples_csv(V3, "train")
    assert got, "train 池不应为空"
    train_sha = {r["sha1"] for r in got if r["sha1"]}
    val_sha = {r["file_sha1"][:SHA1_LEN] for r in _rows()
               if r["split"] == "val" and r.get("file_sha1")}
    assert not (train_sha & val_sha), "train 与 val 出现内容相同样本"


def test_collect_samples_csv_maps_fields():
    from tools.build_knn_bank import collect_samples_csv

    for r in collect_samples_csv(V3, "test")[:200]:
        assert 0 <= r["coarse"] <= 3
        assert -1 <= r["fine"] <= 11
        assert Path(r["path"]).is_file()


def test_eval_open_set_registers_new_domains():
    from tools.eval_open_set import DATASETS

    assert "household30" in DATASETS and "trashbox" in DATASETS
    rows = DATASETS["household30"]("test")
    assert rows, "household30 test 不应为空"
    assert {r["coarse"] for r in rows} <= {0, 1, 2, 3}