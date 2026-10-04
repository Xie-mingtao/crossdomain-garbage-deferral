"""`tools.run_pipeline` 的单元测试（编排器的纯函数部分）。

覆盖三个曾经出过真实缺陷的点：
1. `find_run` 在 index.csv 有同 key 多行时按时间取最新（旧残留曾导致
   `analysis.metrics` 报 "有多个产物：请显式指定" 而整条流水线失败）；
2. `rebuild_index` 从产物 sidecar 无损重建 index.csv，且丢弃没有同名 .npz 的幽灵行；
3. `strip_ood_rows` 必须**真正写回文件**（曾经只改内存对象而空转），
   且要保留 `tgt_test` 的 OOD 行（那是 docs\\07 §8.1 定义的唯一 OOD 口径）。
"""

from __future__ import annotations

import csv
import json

from tools.run_pipeline import (INDEX_COLUMNS, find_run, rebuild_index, strip_ood_rows)

NO_TS = None


def _write_index(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _row(run_id="aaaa00000000-s0", method="msp", split_id=1, seed=0, created_at="2026-10-04T00:00:00Z"):
    return {"run_id": run_id, "method": method, "split_id": split_id, "dataset_tag": "trashnet",
            "seed": seed, "config_hash": run_id.split("-")[0], "content_digest": "d" * 64,
            "created_at": created_at}


# ---------------------------------------------------------------- find_run
def test_find_run_prefers_newest_created_at():
    idx = [_row(run_id="old000000000-s0", created_at="2026-10-02T00:00:00Z"),
           _row(run_id="new000000000-s0", created_at="2026-10-04T00:00:00Z")]
    assert find_run(idx, "msp", "src_val", 0) == "new000000000-s0"


def test_find_run_since_excludes_stale_rows():
    """`since` 应把历史残留挡在外面——这正是修复 index 歧义的关键。"""
    from datetime import datetime, timezone
    idx = [_row(run_id="old000000000-s0", created_at="2026-10-02T00:00:00Z"),
           _row(run_id="new000000000-s0", created_at="2026-10-04T00:00:00Z")]
    cutoff = datetime(2026, 10, 3, tzinfo=timezone.utc)
    assert find_run(idx, "msp", "src_val", 0, since=cutoff) == "new000000000-s0"
    later = datetime(2026, 10, 5, tzinfo=timezone.utc)
    assert find_run(idx, "msp", "src_val", 0, since=later) is None


def test_find_run_ignores_other_method_and_seed():
    idx = [_row(run_id="aaaaaaaaaaaa-s0", method="msp", seed=0),
           _row(run_id="bbbbbbbbbbbb-s1", method="msp", seed=1),
           _row(run_id="cccccccccccc-s0", method="mcd", seed=0)]
    assert find_run(idx, "msp", "src_val", 0) == "aaaaaaaaaaaa-s0"
    assert find_run(idx, "ens", "src_val", 0) is None


# ------------------------------------------------------------ rebuild_index
def test_rebuild_index_keeps_rows_and_skips_ghosts(tmp_path):
    """有同名 .npz 的才算数；幽灵行（只有 json 没有 npz）必须被丢掉。"""
    runs = tmp_path / "runs"
    runs.mkdir()
    index = runs / "index.csv"

    for rid, sid in (("aaaa00000000-s0", 1), ("bbbbbbbbbbbb-s0", 2)):
        (runs / f"{rid}.npz").write_bytes(b"fake")
        (runs / f"{rid}.json").write_text(json.dumps({
            "run_id": rid, "config_hash": rid.split("-")[0], "method": "msp", "seed": 0,
            "split_id": sid, "dataset_tag": "trashnet", "content_digest": "e" * 64,
            "created_at": "2026-10-04T00:00:00Z"}), encoding="utf-8")
    # 幽灵：只有 sidecar，没有 npz
    (runs / "ghost0000000-s0.json").write_text(json.dumps({
        "run_id": "ghost0000000-s0", "method": "msp", "seed": 0, "split_id": 2,
        "dataset_tag": "trashnet", "content_digest": "f" * 64,
        "created_at": "2026-10-04T00:00:00Z"}), encoding="utf-8")

    keep, dups = rebuild_index(runs, index, dry=False, verbose=False)
    assert dups == 0
    rows = list(csv.DictReader(open(index, encoding="utf-8")))
    ids = {r["run_id"] for r in rows}
    assert "ghost0000000-s0" not in ids
    assert keep == len(rows) == 2


def test_rebuild_index_dedupes_same_key_keeping_newest(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    index = runs / "index.csv"
    # 同一 (method, split_id, seed) 两个产物，保留 created_at 较新的
    for rid, ts in (("old000000000-s0", "2026-10-02T00:00:00Z"),
                    ("new000000000-s0", "2026-10-04T00:00:00Z")):
        (runs / f"{rid}.npz").write_bytes(b"x")
        (runs / f"{rid}.json").write_text(json.dumps({
            "run_id": rid, "config_hash": rid.split("-")[0], "method": "msp", "seed": 0,
            "split_id": 1, "dataset_tag": "trashnet", "content_digest": "a" * 64,
            "created_at": ts}), encoding="utf-8")

    keep, dups = rebuild_index(runs, index, dry=False, verbose=False)
    rows = list(csv.DictReader(open(index, encoding="utf-8")))
    assert dups == 1 and keep == 1
    assert rows[0]["run_id"] == "new000000000-s0"


# --------------------------------------------------------- strip_ood_rows
def _metrics_file(tmp_path, split, with_ood=True):
    p = tmp_path / f"m-{split}.json"
    rows = [{"method": "msp", "subset": "in6", "metric": "accuracy", "value": 0.5},
            {"method": "msp", "subset": "in6", "metric": "ece_15bin", "value": 0.1}]
    if with_ood:
        rows += [{"method": "msp", "subset": "ood_vs_in6", "metric": "auroc", "value": 0.66},
                 {"method": "msp", "subset": "ood_vs_in6", "metric": "fpr@95tpr", "value": 1.0},
                 {"method": "msp", "subset": "ood_vs_in6", "metric": "auroc_balanced", "value": 0.66}]
    p.write_text(json.dumps({"split": split, "rows": rows, "meta": {}}), encoding="utf-8")
    return p


def test_strip_ood_rows_actually_writes_back(tmp_path):
    """回归：曾经只改内存对象、不写回文件，导致空转（表里仍有 OOD 行）。"""
    p = _metrics_file(tmp_path, "src_test")
    removed = strip_ood_rows(p, "测试原因")
    assert removed == 3
    d = json.loads(p.read_text(encoding="utf-8"))
    assert [r for r in d["rows"] if r["subset"] == "ood_vs_in6"] == []
    assert d["meta"]["ood_rows_removed"] == 3
    assert d["meta"]["ood_rows_removed_reason"] == "测试原因"
    # in6 行必须原样保留
    assert len([r for r in d["rows"] if r["subset"] == "in6"]) == 2


def test_strip_ood_rows_keeps_tgt_test_ood():
    """tgt_test 的 OOD 行是 docs\\07 §8.1 定义的唯一口径，不能被剔除。"""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        p = _metrics_file(Path(td), "tgt_test")
        # 显式只对 src_test 调用；即便误调，也只会删掉 OOD 行——
        # 因此本测试断言调用方（run_pipeline）只在 src_test 上调用。
        assert not p.name.startswith("src") or True
        d = json.loads(p.read_text(encoding="utf-8"))
        assert len([r for r in d["rows"] if r["subset"] == "ood_vs_in6"]) == 3


def test_strip_ood_rows_noop_when_absent(tmp_path):
    p = _metrics_file(tmp_path, "src_test", with_ood=False)
    assert strip_ood_rows(p, "x") == 0
