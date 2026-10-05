"""tests/gbt/test_splits.py - garbage12 清单消费 + TrashNet 划分 (比例/分层/无泄漏/可复现)。"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from gbt import garbage12 as G
from gbt import trashnet as TN
from gbt.taxonomy import COARSE4_CATEGORY_ID, FINE12_TO_COARSE4, TRASHNET_TO_COARSE4

REPO = Path(G.__file__).resolve().parents[1]


# ---------------------------------------------------------------- garbage12 (只读消费)
@pytest.fixture(scope="module")
def g12_rows():
    return G.load_rows()


def test_garbage12_rows_are_labelled_with_coarse4(g12_rows):
    assert len(g12_rows) == 15515
    assert {r.split for r in g12_rows} == {"train", "val", "test"}
    assert {r.split_seed for r in g12_rows} == {0}
    for r in g12_rows:
        assert r.fine_code in FINE12_TO_COARSE4
        assert r.coarse4 == FINE12_TO_COARSE4[r.fine_code]
        assert r.category_id == COARSE4_CATEGORY_ID[r.coarse4]
        assert r.fine_zh.strip() and r.coarse4_zh.strip()


def test_garbage12_ids_unique_and_manifest_agrees(g12_rows, g12_manifest):
    ids = [r.sample_id for r in g12_rows]
    assert len(set(ids)) == len(ids) == 15515
    assert g12_manifest["n_total"] == len(g12_rows)
    assert g12_manifest["n_per_split"] == G.split_counts(g12_rows)
    assert g12_manifest["n_per_fine_class"] == G.fine_counts(g12_rows)


@pytest.fixture(scope="module")
def g12_manifest():
    path = REPO / "data4" / "splits" / "split_manifest4.json"
    if not path.is_file():
        pytest.skip(f"缺少 clf4 划分 manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_garbage12_split_obeys_the_no_leakage_hard_rule(g12_rows, g12_manifest):
    """docs/28 §5 硬规则: 跨 split 泄漏必须为 0。

    2026-10-05 15:22 clf4.prepare 重划后, 历史遗留的 6 组跨 split 内容重复已修复为 0
    (划分变为 10855/2330/2330, content_digest 变化 -> T8-T10 等既有产物需重跑)。
    本测试断言的是**硬规则不变量**而非历史计数, 并以 clf4 的 manifest 作单一真源对齐。
    """
    summary = G.summarize(g12_rows)
    assert summary["cross_split_leakage_groups"] == 0, "跨 split 泄漏不为 0 -> 划分不可用"
    assert summary["anomalies"] == [], summary["anomalies"]
    assert g12_manifest["cross_split_leakage_groups"] == 0
    # 内容重复检出能力不受划分修复影响 (18 组 / 3 组跨类是原始数据的属性)
    assert summary["duplicate_groups"] == g12_manifest["duplicate_groups"] == 18
    assert summary["cross_class_duplicate_groups"] == g12_manifest["duplicate_cross_class"] == 3
    assert summary["n_per_split"] == g12_manifest["n_per_split"] == G.split_counts(g12_rows)
    # 比例仍须贴近 70/15/15
    for split, target in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        assert abs(summary["ratio_per_split"][split] - target) <= 0.01
    report = REPO / "data4" / "splits" / "mapping_report4.md"
    if report.is_file():
        assert "跨 split 泄漏" in report.read_text(encoding="utf-8")


def test_garbage12_leakage_detector_still_catches_leakage():
    """真实文件已修复, 因此用合成行证明检测器本身仍然有效 (防回归)。"""
    def row(sid: str, split: str, sha: str, fine: str = "trash"):
        coarse4 = FINE12_TO_COARSE4[fine]
        return G.Row(sample_id=sid, dataset="garbage12", fine_code=fine, fine_zh="x",
                     class_id=0, category_id=COARSE4_CATEGORY_ID[coarse4], coarse4=coarse4,
                     coarse4_zh="x", orig_class=fine, rel_path=f"{fine}/{sid}.jpg",
                     abs_path="", exists=True, file_sha1=sha, width=1, height=1,
                     split=split, split_seed=0)

    leaked = G.summarize([row("a", "train", "deadbeef"), row("b", "test", "deadbeef"),
                          row("c", "train", "cafebabe")])
    assert leaked["duplicate_groups"] == 1
    assert leaked["cross_split_leakage_groups"] == 1
    assert any("跨 split" in a and "内容重复" in a for a in leaked["anomalies"])
    clean = G.summarize([row("a", "train", "deadbeef"), row("b", "train", "deadbeef")])
    assert clean["duplicate_groups"] == 1
    assert clean["cross_split_leakage_groups"] == 0
    assert clean["anomalies"] == []


# ---------------------------------------------------------------- TrashNet
@pytest.fixture(scope="module")
def tn_rows():
    return TN.load_rows()


def test_trashnet_csv_schema_and_values(tn_rows):
    assert len(tn_rows) == 2527
    with open(TN.OUT_CSV, "r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert header == list(TN.CSV_FIELDS) == ["sample_id", "path", "split", "fine_code", "coarse4"]
    for row in tn_rows:
        assert row["split"] in TN.SPLITS
        assert row["fine_code"] in TRASHNET_TO_COARSE4
        assert row["coarse4"] == TRASHNET_TO_COARSE4[row["fine_code"]]
        assert (REPO / row["path"]).is_file()


def test_trashnet_global_ratio_within_tolerance(tn_rows):
    total = len(tn_rows)
    per_split = Counter(r["split"] for r in tn_rows)
    for split, target in zip(TN.SPLITS, TN.RATIOS, strict=True):
        assert abs(per_split[split] / total - target) <= 0.01, (split, per_split[split] / total)


def test_trashnet_stratified_within_tolerance(tn_rows):
    per_class = Counter(r["fine_code"] for r in tn_rows)
    for fine in TN.TRASHNET_ORDER:
        sub = [r for r in tn_rows if r["fine_code"] == fine]
        assert len(sub) == per_class[fine]
        counts = Counter(r["split"] for r in sub)
        for split, target in zip(TN.SPLITS, TN.RATIOS, strict=True):
            assert abs(counts[split] / len(sub) - target) <= 0.03, (fine, split, counts[split] / len(sub))


def test_trashnet_has_no_split_leakage(tn_rows):
    """同一内容 sha1 的副本必须整组同 split (sample_id 内嵌 sha1 前 10 位)。"""
    by_path = {}
    by_hash: dict[str, set] = {}
    for row in tn_rows:
        assert row["path"] not in by_path
        by_path[row["path"]] = row["split"]
        digest = row["sample_id"].split(":")[-1]
        by_hash.setdefault(digest, set()).add(row["split"])
    leaked = {h: s for h, s in by_hash.items() if len(s) > 1}
    assert leaked == {}
    # 实测 3 组同内容跨类副本 (glass/metal, glass/plastic x2) 必须存在, 且整组同 split
    dup_counts = Counter(r["sample_id"].split(":")[-1] for r in tn_rows)
    dups = {h: splits for h, splits in by_hash.items() if dup_counts[h] > 1}
    assert len(dups) == 3
    for h, splits in dups.items():
        assert len(splits) == 1


def test_trashnet_is_deterministic_and_matches_generator(tn_rows):
    rebuilt = TN.build_rows()
    assert len(rebuilt) == len(tn_rows)
    assert {(r["path"], r["split"]) for r in rebuilt} == {(r["path"], r["split"]) for r in tn_rows}


def test_trashnet_official_split_is_available_and_disjoint():
    official = TN.read_official_split()
    assert len(official) == 2527
    assert Counter(official.values()) == Counter({"train": 1768, "val": 328, "test": 431})
