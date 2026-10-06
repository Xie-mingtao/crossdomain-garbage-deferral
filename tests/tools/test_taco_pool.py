"""tests/tools：TACO 框 -> 真实场景分类样本（D-21 第二批）。

约束来源：用户反馈"数据集外的图分不出来"。TACO 是户外真实垃圾的框级标注，
补进训练池后必须满足三条硬约束，否则会把噪声引进主指标：
  1. 每个非 unknown 的 TACO 类别都必须在冻结映射表里**显式**出现，
     不允许"没写就默默变成 -1"（细类头会被未定义标签污染）；
  2. 划分必须按**源图**分组——同一张照片的不同目标绝不能跨 train/val；
  3. 产物 samples_taco.csv 不得与四分类诚实评测集（realwaste_split val/test）
     有任何内容 sha1 交集。
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TACO_OBJECTS = REPO / "data4" / "splits" / "taco_objects.csv"
TACO_CSV = REPO / "data4" / "splits" / "samples_taco.csv"
RW_SPLIT = REPO / "data4" / "splits" / "samples_realwaste_split.csv"
SHA1_LEN = 16

pytestmark = pytest.mark.skipif(not TACO_OBJECTS.is_file(), reason="需要 TACO 清单")


def _rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_every_non_unknown_taco_category_is_explicitly_mapped():
    from tools.build_taco_clf_pool import (SKIP_COARSE, SKIP_FINE_ONLY, TACO_FINE,
                                           TACO_FINE_RESIDUAL)

    explicit = set(TACO_FINE) | set(TACO_FINE_RESIDUAL) | set(SKIP_FINE_ONLY)
    missing = sorted({r["cat_name"] for r in _rows(TACO_OBJECTS)
                      if r["coarse4"] not in SKIP_COARSE and r["cat_name"] not in explicit})
    assert missing == [], f"以下 non-unknown 类别没有显式映射，会静默变成 class_id=-1：{missing}"


def test_unknown_coarse_categories_are_the_only_ones_dropped():
    """只有 unknown 粗类的类别允许被整体丢弃（其余必须进池）。"""
    from tools.build_taco_clf_pool import SKIP_COARSE

    rows = _rows(TACO_OBJECTS)
    dropped = {r["cat_name"] for r in rows if r["coarse4"] in SKIP_COARSE}
    assert dropped == {"Unlabeled litter", "Other plastic"}, dropped


def test_split_grouping_is_per_source_image_and_deterministic():
    from tools.build_taco_clf_pool import group_of

    rows = _rows(TACO_OBJECTS)
    by_file: dict[str, set] = {}
    for r in rows:
        by_file.setdefault(r["file_name"], set()).add(group_of(r["file_name"]))
    # 同一张源图的全部目标必须落在同一侧
    assert all(len(v) == 1 for v in by_file.values())
    # 确定性：重复调用结果一致
    assert all(group_of(f) == group_of(f) for f in list(by_file)[:50])
    frac = sum(1 for v in by_file.values() if v == {"val"}) / max(1, len(by_file))
    assert 0.05 < frac < 0.30, f"val 源图占比异常：{frac:.3f}"


@pytest.mark.skipif(not TACO_CSV.is_file(), reason="需要先跑 tools.build_taco_clf_pool")
def test_samples_taco_schema_and_category_domain():
    rows = _rows(TACO_CSV)
    assert rows, "samples_taco.csv 为空"
    assert set(rows[0]) >= {"sample_id", "dataset", "fine_class", "class_id", "category_id",
                            "rel_path", "file_sha1", "split"}
    assert {r["dataset"] for r in rows} == {"taco"}
    assert {r["split"] for r in rows} <= {"train", "val"}
    assert all(0 <= int(r["category_id"]) <= 3 for r in rows), "category_id 越界"
    assert all(-1 <= int(r["class_id"]) <= 11 for r in rows), "class_id 越界"
    assert all(len(r["file_sha1"]) == SHA1_LEN for r in rows), "sha1 必须是 16 位前缀"
    # 内容去重：同一张裁图不得出现两次（否则 kNN 会被副本垄断）
    dup = [h for h, n in Counter(r["file_sha1"] for r in rows).items() if n > 1]
    assert not dup, f"存在重复内容 {len(dup)} 组"


@pytest.mark.skipif(not (TACO_CSV.is_file() and RW_SPLIT.is_file()),
                    reason="需要 samples_taco.csv 与 realwaste 独立划分")
def test_no_content_overlap_with_honest_eval_split():
    ev = {r["file_sha1"][:SHA1_LEN] for r in _rows(RW_SPLIT) if r["split"] in ("val", "test")}
    got = {r["file_sha1"][:SHA1_LEN] for r in _rows(TACO_CSV)}
    assert not (got & ev), f"TACO 池与评测集重叠 {len(got & ev)} 张"
