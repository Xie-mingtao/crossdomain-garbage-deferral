"""`analysis/lib/runindex.py` 的单元测试。

这是三处入口（analysis.report / analysis.stats / tools.*）共用的
`run_id ↔ (method, split, seed)` 解析规则，一旦漂移会导致
"某个阶段找得到产物、另一个阶段找不到"这类极难排查的问题。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

from analysis.lib.runindex import (INDEX_COLUMNS, SPLIT_ID, find_in_index, parse_ts,
                                  read_index, rebuild_index, resolve_run, scan_sidecars)


def _row(run_id="aaaa00000000-s0", method="msp", split_id=1, seed=0,
         created_at="2026-10-04T00:00:00Z", dataset_tag="trashnet"):
    return {"run_id": run_id, "method": method, "split_id": split_id,
            "dataset_tag": dataset_tag, "seed": seed,
            "config_hash": run_id.split("-")[0], "content_digest": "d" * 64,
            "created_at": created_at}


def _write_index(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _write_sidecar(runs, rid, *, method="msp", split_id=1, seed=0,
                   created_at="2026-10-04T00:00:00Z", with_npz=True):
    runs.mkdir(parents=True, exist_ok=True)
    if with_npz:
        (runs / f"{rid}.npz").write_bytes(b"x")
    (runs / f"{rid}.json").write_text(json.dumps({
        "run_id": rid, "method": method, "split_id": split_id, "seed": seed,
        "dataset_tag": "trashnet", "content_digest": "e" * 64,
        "created_at": created_at}), encoding="utf-8")


# ------------------------------------------------------------------ parse_ts
def test_parse_ts_accepts_contract_format():
    ts = parse_ts("2026-10-04T05:05:41Z")
    assert ts == datetime(2026, 10, 4, 5, 5, 41, tzinfo=timezone.utc)


def test_parse_ts_rejects_garbage_and_none():
    for bad in (None, "", "not-a-date", "2026-10-04", 123):
        assert parse_ts(bad) is None


# ------------------------------------------------------------- find_in_index
def test_find_in_index_prefers_newest():
    idx = [_row(run_id="old000000000-s0", created_at="2026-10-02T00:00:00Z"),
           _row(run_id="new000000000-s0", created_at="2026-10-04T00:00:00Z")]
    assert find_in_index(idx, "msp", "src_val", 0) == "new000000000-s0"


def test_find_in_index_since_filters_stale():
    idx = [_row(run_id="old000000000-s0", created_at="2026-10-02T00:00:00Z"),
           _row(run_id="new000000000-s0", created_at="2026-10-04T00:00:00Z")]
    cutoff = datetime(2026, 10, 3, tzinfo=timezone.utc)
    assert find_in_index(idx, "msp", "src_val", 0, since=cutoff) == "new000000000-s0"
    assert find_in_index(idx, "msp", "src_val", 0,
                         since=datetime(2026, 10, 5, tzinfo=timezone.utc)) is None


def test_find_in_index_matches_method_split_seed():
    idx = [_row(run_id="aaaaaaaaaaaa-s0", method="msp", split_id=1, seed=0),
           _row(run_id="bbbbbbbbbbbb-s1", method="msp", split_id=1, seed=1),
           _row(run_id="cccccccccccc-s0", method="mcd", split_id=1, seed=0),
           _row(run_id="dddddddddddd-s0", method="msp", split_id=2, seed=0)]
    assert find_in_index(idx, "msp", "src_val", 0) == "aaaaaaaaaaaa-s0"
    assert find_in_index(idx, "msp", "src_val", 1) == "bbbbbbbbbbbb-s1"
    assert find_in_index(idx, "mcd", "src_val", 0) == "cccccccccccc-s0"
    assert find_in_index(idx, "msp", "src_test", 0) == "dddddddddddd-s0"
    assert find_in_index(idx, "ens", "src_val", 0) is None


def test_find_in_index_tolerates_bad_rows():
    idx = [{"run_id": "x", "method": "msp", "split_id": "not-an-int", "seed": "0"},
           _row(run_id="good00000000-s0")]
    assert find_in_index(idx, "msp", "src_val", 0) == "good00000000-s0"


def test_find_in_index_unknown_split_returns_none():
    assert find_in_index([_row()], "msp", "nope", 0) is None
    assert "nope" not in SPLIT_ID


def test_read_index_missing_file_is_empty(tmp_path):
    assert read_index(tmp_path / "nope.csv") == []


# -------------------------------------------------------------- scan_sidecars
def test_scan_sidecars_skips_ghosts(tmp_path):
    """只有 sidecar 没有 .npz 的条目是幽灵，必须跳过。"""
    runs = tmp_path / "runs"
    _write_sidecar(runs, "ghost0000000-s0", with_npz=False)
    assert scan_sidecars(runs, "msp", "src_val", 0) is None
    _write_sidecar(runs, "real00000000-s0", with_npz=True)
    assert scan_sidecars(runs, "msp", "src_val", 0) == "real00000000-s0"


def test_scan_sidecars_prefers_newest(tmp_path):
    runs = tmp_path / "runs"
    _write_sidecar(runs, "old000000000-s0", split_id=1, created_at="2026-10-02T00:00:00Z")
    _write_sidecar(runs, "new000000000-s0", split_id=2, created_at="2026-10-04T00:00:00Z")
    assert scan_sidecars(runs, "msp", "src_val", 0) == "old000000000-s0"
    assert scan_sidecars(runs, "msp", "src_test", 0) == "new000000000-s0"


# ---------------------------------------------------------------- resolve_run
def test_resolve_run_prefers_index_then_sidecar(tmp_path):
    runs = tmp_path / "runs"
    _write_sidecar(runs, "side00000000-s0", split_id=1)
    # index 为空 -> 走 sidecar
    assert resolve_run(runs, "msp", "src_val", 0) == "side00000000-s0"
    # index 有 -> 优先 index
    _write_index(runs / "index.csv", [_row(run_id="idx000000000-s0", split_id=1)])
    assert resolve_run(runs, "msp", "src_val", 0) == "idx000000000-s0"


def test_resolve_run_none_when_absent(tmp_path):
    assert resolve_run(tmp_path / "runs", "msp", "src_val", 0) is None


# --------------------------------------------------------------- rebuild_index
def test_rebuild_index_roundtrip_and_dedupe(tmp_path):
    runs = tmp_path / "runs"
    _write_sidecar(runs, "old000000000-s0", split_id=1, created_at="2026-10-02T00:00:00Z")
    _write_sidecar(runs, "new000000000-s0", split_id=1, created_at="2026-10-04T00:00:00Z")
    _write_sidecar(runs, "other0000000-s0", split_id=2, created_at="2026-10-03T00:00:00Z")
    _write_sidecar(runs, "ghost0000000-s0", split_id=3, with_npz=False)

    index = runs / "index.csv"
    keep, dups = rebuild_index(runs, index, verbose=False)
    assert keep == 2 and dups == 1        # split1 去重留新，split2 保留
    rows = read_index(index)
    assert {r["run_id"] for r in rows} == {"new000000000-s0", "other0000000-s0"}
    # 排序按 created_at 升序
    assert [r["created_at"] for r in rows] == sorted(r["created_at"] for r in rows)


def test_rebuild_index_dry_run_writes_nothing(tmp_path):
    runs = tmp_path / "runs"
    _write_sidecar(runs, "aaaa00000000-s0")
    index = runs / "index.csv"
    keep, _ = rebuild_index(runs, index, dry=True, verbose=False)
    assert keep == 1
    assert not index.exists()


def test_rebuild_index_recovers_from_corrupt_sidecar(tmp_path):
    runs = tmp_path / "runs"
    _write_sidecar(runs, "good00000000-s0")
    (runs / "bad000000000-s0.npz").write_bytes(b"x")
    (runs / "bad000000000-s0.json").write_text("{not json", encoding="utf-8")
    keep, _ = rebuild_index(runs, runs / "index.csv", verbose=False)
    assert keep == 1
