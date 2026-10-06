"""Regression tests for the class_id < 0 leak that killed the fine-head run.

Background (2026-10-06): `clf4.train --fine` filtered class_id < 0 out of the
train/val splits but NOT out of the test split.  `evaluate_split` then fed
y = -1 into `nn.CrossEntropyLoss`, the CUDA kernel asserted
`t >= 0 && t < n_classes`, and the whole process died *after* the 56-minute
training had already finished (weights were saved, the test export was not).
These tests pin the fix: one shared `drop_unlabeled` helper for every split,
plus a fail-fast python guard instead of a device-side assert.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from clf4.train import Train4Error, _train_epoch, drop_unlabeled, evaluate_split

REPO = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------- helper
def test_drop_unlabeled_removes_negatives_and_counts_them():
    rows = [{"class_id": 0}, {"class_id": 11}, {"class_id": -1},
            {"class_id": 3}, {"class_id": -1}]
    kept, dropped = drop_unlabeled(rows, "class_id")
    assert dropped == 2
    assert [r["class_id"] for r in kept] == [0, 11, 3]


def test_drop_unlabeled_accepts_string_labels_from_csv():
    rows = [{"class_id": "7"}, {"class_id": "-1"}, {"class_id": "0"}]
    kept, dropped = drop_unlabeled(rows, "class_id")
    assert dropped == 1 and [r["class_id"] for r in kept] == ["7", "0"]


def test_drop_unlabeled_drops_rows_missing_or_unparsable_label():
    rows = [{"class_id": 5}, {"other": 1}, {"class_id": None}, {"class_id": "abc"}]
    kept, dropped = drop_unlabeled(rows, "class_id")
    assert dropped == 3 and len(kept) == 1


def test_drop_unlabeled_is_a_noop_when_every_row_is_labelled():
    rows = [{"class_id": c} for c in range(12)]
    kept, dropped = drop_unlabeled(rows, "class_id")
    assert dropped == 0 and len(kept) == 12


# ------------------------------------------------- fail-fast guard (no CUDA)
class _ToyHead:
    """Minimal stand-in exposing the two methods train.py relies on."""

    def __init__(self, n_classes: int = 12):
        self.n_classes = n_classes

    def __call__(self, x):
        import torch
        return torch.zeros((x.shape[0], self.n_classes), dtype=torch.float32)

    def embed(self, x):
        return x

    def eval(self):
        return self

    def train(self):
        return self


def _fake_loader(labels):
    import torch
    xs = [torch.zeros(1, 3) for _ in labels]
    ys = [torch.tensor([int(v)]) for v in labels]
    return list(zip(xs, ys, list(range(len(labels)))))


def test_evaluate_split_raises_on_negative_label_instead_of_cuda_assert():
    with pytest.raises(Train4Error, match="label < 0"):
        evaluate_split(_ToyHead(), _fake_loader([0, 4, -1, 7]), "cpu")


def test_train_epoch_raises_on_negative_label():
    with pytest.raises(Train4Error, match="label < 0"):
        _train_epoch(_ToyHead(), _fake_loader([-1, 2]), None, None, None, "cpu", None)


def test_evaluate_split_still_works_on_clean_labels():
    loss_sum, n, logits, labels = evaluate_split(_ToyHead(), _fake_loader([0, 4, 7]), "cpu")
    assert n == 3 and logits.shape == (3, 12) and list(labels) == [0, 4, 7]


# ------------------------------------------------------------- wiring
def test_train_one_filters_every_split_for_the_fine_head():
    src = (REPO / "clf4" / "train.py").read_text(encoding="utf-8")
    assert "test_rows, _n_te_drop = drop_unlabeled(test_rows" in src
    assert "val_rows, _ = drop_unlabeled(val_rows" in src or \
           'val_rows = [r for r in val_rows if int(r["class_id"]) >= 0]' in src


def test_resume_requires_checkpoint(tmp_path):
    """--resume must fail loudly when runs/<run_id>/best.pt is absent."""
    from clf4 import train as T
    samples = REPO / "data4" / "splits" / "samples4v3.csv"
    if not samples.is_file():
        pytest.skip("samples4v3.csv not present in this checkout")
    args = T.build_argparser().parse_args([
        "--fine", "--resume", "--no-pretrained", "--num-workers", "0",
        "--device", "cpu", "--out", str(tmp_path), "--samples", str(samples)])
    assert args.resume is True
    with pytest.raises(Train4Error, match="--resume needs an existing checkpoint"):
        T.train_one(args)
