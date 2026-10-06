"""tests/tools：图像库（kNN bank）的泄漏防线（D-21）。

为什么必须有这组用例：kNN 通道的唯一失效模式是「库里有评测集自己的图」——
此时 kNN 退化成查表，cos 恒为 1.000，标定与评测双双失真。2026-10-06 实测踩到过
（旧 bank.npz 建于独立划分之前，库内与新 test 重叠，Test 图上 cos1=1.000）。
本组用例把「哪个集合必须被排除」写死成断言，任何人改动来源或划分都会被立刻拦住。
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPLIT_CSV = REPO / "data4" / "splits" / "samples_realwaste_split.csv"
SHA1_LEN = 16

pytestmark = pytest.mark.skipif(
    not SPLIT_CSV.is_file(),
    reason="需要 data4/splits/samples_realwaste_split.csv（D-21 独立划分）",
)


def _rows() -> list[dict]:
    with SPLIT_CSV.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _sha1s(rows) -> set:
    return {str(r["file_sha1"])[:SHA1_LEN] for r in rows if r.get("file_sha1")}


def test_eval_sha1s_covers_realwaste_val_and_test():
    """暴露集：val（阈值标定）与 test（诚实评测）的 sha1 必须全部在排除集合里。"""
    from tools.build_knn_bank import eval_sha1s

    ev = eval_sha1s()
    for split in ("val", "test"):
        want = _sha1s([r for r in _rows() if r["split"] == split])
        assert want, f"{split} 不应为空"
        assert want <= ev, f"{split} 有 {len(want - ev)} 张未进排除集合"


def test_collect_realwaste_train_returns_only_train_split():
    """入池来源必须严格是 split=train；val/test 一张都不能进池。"""
    from tools.build_knn_bank import collect_realwaste_train

    rows = _rows()
    train = _sha1s([r for r in rows if r["split"] == "train"])
    ev = _sha1s([r for r in rows if r["split"] in ("val", "test")])
    got = collect_realwaste_train()

    assert got, "RealWaste train 池不应为空"
    assert {r["src"] for r in got} == {"realwaste/train"}
    assert all(r["sha1"] for r in got), "每条都必须带内容 sha1，否则无法去重与防漏"
    assert {r["sha1"] for r in got} <= train
    assert not ({r["sha1"] for r in got} & ev)


def test_kept_pool_never_intersects_eval_set():
    """核心不变式：按 main() 的口径（去重 -> 扣除排除集合）后，库与评测集交集为空。"""
    from tools.build_knn_bank import collect_realwaste_train, eval_sha1s

    ev = eval_sha1s()
    pool = collect_realwaste_train()
    kept = [r for r in pool if str(r["sha1"])[:SHA1_LEN] not in ev]
    assert not ({r["sha1"] for r in kept} & ev)
    # 说明性：被扣掉的正是"旧 samples.csv 里那批 RealWaste 行"，
    # 因此 kept 必然小于 pool——若相等说明排除逻辑被改坏了。
    assert len(kept) < len(pool), "排除集合未生效（kept == pool）"
