"""分层截断的回归测试（`train/finetune.limit_rows_stratified`）。

修过的真实缺陷（2026-10-04，由代码审计子代理实测发现）
------------------------------------------------------
`data/splits/samples.csv` 是**按类别分块排序**的：`src_train` 的前 64 行
**全部是 cardboard**。早期实现：

```python
if limit_train: train_rows = train_rows[:limit_train]   # 取前缀
```

于是 `--limit-train 64 --limit-val 32` 把训练集和验证集都砍成**单类**：

- 模型学到"恒输出 cardboard"；
- `val_acc = 0.969` 是**单类验证集的假象**，完全看不出问题；
- 该权重导出的 `.npz` 在 src_test 上 `accuracy ≈ 0.145`，而 6 类随机基线是
  `0.1667` —— **比随机还差**（macro-F1 仅 0.042）。

这个坑每次本机冒烟都会踩，所以在数据读取层根治，并用本测试锁死。

修复后实测（同样 limit=300/100 的短训）：
  src_test acc **0.145 → 0.818**、tgt_test acc **0.132 → 0.416**、
  tgt_test ECE **0.606 → 0.167**。
"""

from __future__ import annotations

import pytest

from train.finetune import limit_row_class_counts, limit_rows_stratified


def _rows(n_per_class: int, n_classes: int = 6) -> list[dict]:
    """构造**按类别分块排序**的行（复现 samples.csv 的真实排布）。"""
    out = []
    for c in range(n_classes):
        for i in range(n_per_class):
            out.append({"path": f"c{c}_{i}.jpg", "label": c, "split": "src_train"})
    return out


# ------------------------------------------------------------- 核心：分层有效
def test_stratified_limit_covers_all_classes():
    """回归：limit 小于单类样本数时，旧实现只会拿到第 0 类。"""
    rows = _rows(100)                      # 600 行，前 100 行全是 label=0
    old = limit_row_class_counts(rows[:64])
    assert old == {0: 64}                  # 旧行为的证据

    new = limit_row_class_counts(limit_rows_stratified(rows, 64))
    assert len(new) == 6                   # 新行为：6 类都有
    assert max(new.values()) - min(new.values()) <= 1     # 均衡（差 ≤ 1）


def test_stratified_limit_respects_the_limit():
    rows = _rows(50)
    for n in (1, 6, 7, 59, 299, 300):
        assert len(limit_rows_stratified(rows, n)) == n


@pytest.mark.parametrize("n", [12, 60, 120, 600])
def test_counts_are_balanced_for_various_limits(n):
    got = limit_row_class_counts(limit_rows_stratified(_rows(100), n))
    assert len(got) == 6
    assert max(got.values()) - min(got.values()) <= 1


# ------------------------------------------------------------------ 边界行为
def test_limit_none_or_too_large_returns_input_unchanged():
    rows = _rows(10)
    assert limit_rows_stratified(rows, None) is rows
    assert limit_rows_stratified(rows, 0) is rows
    assert limit_rows_stratified(rows, len(rows)) is rows
    assert limit_rows_stratified(rows, 10_000) is rows


def test_empty_input_is_safe():
    assert limit_rows_stratified([], 10) == []


def test_degenerate_single_class_input_still_works():
    """即使输入只有一类（例如未来数据只有一种垃圾），也不能崩。"""
    rows = [{"path": f"x{i}.jpg", "label": 0, "split": "src_train"} for i in range(20)]
    got = limit_rows_stratified(rows, 5)
    assert len(got) == 5
    assert limit_row_class_counts(got) == {0: 5}


def test_skewed_classes_do_not_loop_forever():
    """类别极不均衡时，小类取尽后应停止轮转（不能死循环）。"""
    rows = ([{"path": f"a{i}.jpg", "label": 0, "split": "s"} for i in range(100)]
            + [{"path": "b0.jpg", "label": 1, "split": "s"}])
    got = limit_rows_stratified(rows, 50)
    assert len(got) == 50
    counts = limit_row_class_counts(got)
    assert counts[1] == 1 and counts[0] == 49      # 小类只有 1 张，全取


# ---------------------------------------------------------------- 可复现性
def test_same_seed_and_label_is_reproducible():
    rows = _rows(100)
    a = [r["path"] for r in limit_rows_stratified(rows, 40, seed=7, label="train")]
    b = [r["path"] for r in limit_rows_stratified(rows, 40, seed=7, label="train")]
    assert a == b


def test_different_seed_gives_different_selection():
    rows = _rows(100)
    a = {r["path"] for r in limit_rows_stratified(rows, 30, seed=1, label="train")}
    b = {r["path"] for r in limit_rows_stratified(rows, 30, seed=2, label="train")}
    assert a != b


def test_train_and_val_labels_produce_independent_shuffles():
    """同一 seed 下 train/val 应各自独立打乱（label 参与扰动）。"""
    rows = _rows(100)
    a = [r["path"] for r in limit_rows_stratified(rows, 30, seed=0, label="train")]
    b = [r["path"] for r in limit_rows_stratified(rows, 30, seed=0, label="val")]
    assert a != b


def test_limits_do_not_mutate_input_order():
    """不得就地打乱调用方的列表（否则两次调用会互相影响）。"""
    rows = _rows(20)
    before = [r["path"] for r in rows]
    limit_rows_stratified(rows, 12)
    assert [r["path"] for r in rows] == before


def test_no_duplicates_in_selection():
    rows = _rows(50)
    got = limit_rows_stratified(rows, 120)
    paths = [r["path"] for r in got]
    assert len(paths) == len(set(paths))


# ----------------------------------------------------------------- 计数工具
def test_limit_row_class_counts():
    assert limit_row_class_counts([]) == {}
    assert limit_row_class_counts([{"label": 0}, {"label": 0}, {"label": 2}]) == {0: 2, 2: 1}
