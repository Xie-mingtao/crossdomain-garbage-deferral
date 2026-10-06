"""tests/clf4：--init-weights 的层选择逻辑（D-21；用于省 GPU 时长的续训/上采样）。"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from clf4.train import load_init_weights


class _Net(nn.Module):
    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.backbone = nn.Linear(6, 6)
        self.head = nn.Linear(6, n_classes)

    def forward(self, x):
        return self.head(torch.relu(self.backbone(x)))


def _save(path, n_classes: int, seed: int):
    torch.manual_seed(seed)
    net = _Net(n_classes)
    torch.save({"state_dict": net.state_dict(), "meta": {"run_id": "tiny"}}, path)
    return net


def test_init_weights_loads_backbone_and_skips_mismatched_head(tmp_path):
    src = _save(tmp_path / "src4.pt", 4, seed=1)
    torch.manual_seed(99)
    dst = _Net(12)
    before_head = dst.head.weight.detach().clone()
    rep = load_init_weights(dst, tmp_path / "src4.pt")
    assert rep["n_loaded"] == 2 and rep["n_skipped"] == 2      # backbone + bias 载入，head 的两个跳过
    assert "head.weight" in rep["skipped"] and "head.bias" in rep["skipped"]
    assert torch.allclose(dst.backbone.weight, src.backbone.weight)
    assert torch.allclose(dst.head.weight, before_head)        # 头未被污染
    assert rep["note"]


def test_init_weights_same_shape_is_full_load(tmp_path):
    src = _save(tmp_path / "src12.pt", 12, seed=2)
    torch.manual_seed(7)
    dst = _Net(12)
    rep = load_init_weights(dst, tmp_path / "src12.pt")
    assert rep["n_loaded"] == 4 and rep["n_skipped"] == 0
    assert torch.allclose(dst.head.bias, src.head.bias)


def test_init_weights_accepts_raw_state_dict(tmp_path):
    torch.manual_seed(3)
    net = _Net(4)
    p = tmp_path / "raw.pt"
    torch.save(net.state_dict(), p)             # 不带 meta 的裸 state_dict
    dst = _Net(4)
    assert load_init_weights(dst, p)["n_loaded"] == 4


def test_init_weights_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_init_weights(_Net(4), tmp_path / "nope.pt")
