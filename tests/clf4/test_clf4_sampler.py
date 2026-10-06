"""D-33 均衡采样（class_balanced_sampler）单测。

动机：v3 训练池类别比 10.6:1（可回收物 14,611 vs 有害垃圾 1,380），域外新照片上表现为
少数类召回塌陷。损失加权（``inverse_frequency_weights``）已经在用但不够，均衡采样是
改**采样分布**的独立手段，必须有单测固定其行为（每类近似等概率、缺失类不采、同 seed 可复现）。
"""
import pytest


def _rows(n_per_class):
    rows = []
    for c, n in enumerate(n_per_class):
        for i in range(n):
            rows.append({"category_id": c, "fine_class": "x", "rel_path": f"{c}/{i}.jpg"})
    return rows


def test_balanced_sampler_draws_each_present_class_about_equally():
    from clf4.data import class_balanced_sampler

    rows = _rows([1000, 40, 60, 300])                 # 25:1，极端不均衡
    sampler = class_balanced_sampler(rows, seed=0)
    assert sampler.num_samples == len(rows)

    counts = {c: 0 for c in range(4)}
    for idx in sampler:
        counts[rows[idx]["category_id"]] += 1

    expected = len(rows) / 4
    for c, n in counts.items():
        assert abs(n - expected) <= len(rows) * 0.05, (c, n, counts)


def test_balanced_sampler_never_draws_absent_classes():
    from clf4.data import class_balanced_sampler

    rows = _rows([100, 0, 50, 0])
    seen = {rows[i]["category_id"] for i in class_balanced_sampler(rows, seed=1)}
    assert seen == {0, 2}


def test_balanced_sampler_is_reproducible_for_a_seed():
    from clf4.data import class_balanced_sampler

    rows = _rows([200, 20, 30, 60])
    a = list(iter(class_balanced_sampler(rows, seed=7)))
    b = list(iter(class_balanced_sampler(rows, seed=7)))
    assert a == b
    c = list(iter(class_balanced_sampler(rows, seed=8)))
    assert a != c


def test_make_loader_accepts_a_sampler_without_shuffle_conflict(tmp_path):
    """sampler 与 shuffle 互斥：传 sampler 时必须把 shuffle 关掉，否则 DataLoader 直接报错。"""
    from clf4.data import class_balanced_sampler, make_loader

    rows = _rows([20, 4, 6, 10])
    for r in rows:                                    # 造出真实存在的空文件（dataset 惰性读图）
        p = tmp_path / r["rel_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\xff\xd8\xff\xd9")
        r["rel_path"] = str(p)

    sampler = class_balanced_sampler(rows, seed=3)
    loader, _ = make_loader(rows, raw_root=str(tmp_path), image_size=32, train=True,
                            batch_size=4, num_workers=0, seed=3, sampler=sampler)
    assert loader.sampler is sampler