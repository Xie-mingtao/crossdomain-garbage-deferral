"""tests/tools：T29 检测引导分类消融工具的最小契约（D-29）。"""

from __future__ import annotations

import pytest

import tools.eval_cascade as ec


def test_label_of_accepts_both_key_spellings():
    assert ec._label_of({"coarse": 2}) == 2
    assert ec._label_of({"category_id": 3}) == 3
    assert ec._label_of({"coarse": None, "category_id": 1}) == 1


def test_label_of_fails_loudly_on_unknown_row_shape():
    """缺类别字段必须报错，绝不能默认成 0（否则准确率会被静默算高）。"""
    with pytest.raises(KeyError):
        ec._label_of({"path": "a.jpg"})


def test_label_of_prefers_coarse_over_category_id():
    assert ec._label_of({"coarse": 1, "category_id": 3}) == 1