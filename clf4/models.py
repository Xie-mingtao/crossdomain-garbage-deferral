"""clf4.models - GCNet-EB3 主模型与 4 条基线（全部 ImageNet 迁移学习）。

模型清单（docs\\29 §2）
----------------------
- ``gcnet_eb3``        GCNet 全局上下文块 + EfficientNet-B3 骨干（主模型）
- ``efficientnet_b3``  纯 B3 基线
- ``efficientnet_b0``  纯 B0 基线（= 论文主线 D5 的骨干）
- ``resnet50``         ResNet-50 基线
- ``mobilenet_v3_large`` MobileNetV3-Large 基线

GCNet-EB3 规格（decision-complete）
-----------------------------------
- 骨干 ``torchvision.models.efficientnet_b3(weights=IMAGENET1K_V1)``，输入 224×224。
- GC 块插在 ``features`` 的 **2/3/4/5/6/7 号子模块之后**（输出通道 32/48/96/136/232/384）；
  0/1 号（浅层、通道 40/24）与末端 1536 维块不插，控制开销。
- ``GlobalContextBlock(c, r=16)``：``conv1x1(c→max(1,c//16)) → ChannelLayerNorm →
  ReLU → conv1x1(→c) → Sigmoid`` 得注意力，另配 ``conv1x1(c→c)`` 变换，
  输出 ``x + transform(x) * attn``。
- 分类头：``AdaptiveAvgPool → Dropout(0.3) → Linear(1536, 4)``。

实现说明：``ChannelLayerNorm`` 等价于对 (C,H,W) 维做 LayerNorm，但用 (1,C,1,1) 的
可学习仿射参数显式实现，因此对任意 H×W（含 ONNX dynamic batch/尺寸）都成立。

文献：GCNet = Cao et al., ICCV 2019；EfficientNet = Tan & Le, ICML 2019。
二者**组合**未检索到单一原始文献，论文按"自实现的 GCNet+EB3"表述（docs\\29 §7）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ("gcnet_eb3", "efficientnet_b3", "efficientnet_b0", "resnet50", "mobilenet_v3_large")
GC_INSERT_AFTER = (2, 3, 4, 5, 6, 7)      # features 子模块下标
# EfficientNet-B3 features 各子模块输出通道（224 输入实测；GC 块插入通道取自本表）
GC_CHANNELS = {2: 32, 3: 48, 4: 96, 5: 136, 6: 232, 7: 384}
GC_RATIO = 16
HEAD_DROPOUT = 0.3
B3_FEATURE_DIM = 1536
B0_FEATURE_DIM = 1280
RESNET50_FEATURE_DIM = 2048
MOBILENETV3_FEATURE_DIM = 1280


class ChannelLayerNorm(nn.Module):
    """对 (C,H,W) 做 LayerNorm 的可动态尺寸实现（等价 nn.LayerNorm([C,H,W])）。"""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class GlobalContextBlock(nn.Module):
    """GCNet 风格全局上下文块：``x + transform(x) * attn``（残差 + 空间注意力）。"""

    def __init__(self, channels: int, ratio: int = GC_RATIO) -> None:
        super().__init__()
        hidden = max(1, channels // ratio)
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            ChannelLayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.transform = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.transform(x) * self.attn(x)


def _torchvision():
    import torchvision
    return torchvision


def _pretrained_weights(name: str, pretrained: bool):
    """返回 torchvision weights 枚举或 None。"""
    tv = _torchvision()
    if not pretrained:
        return None
    table = {
        "efficientnet_b3": tv.models.EfficientNet_B3_Weights.IMAGENET1K_V1,
        "efficientnet_b0": tv.models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "resnet50": tv.models.ResNet50_Weights.IMAGENET1K_V1,
        "mobilenet_v3_large": tv.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
    }
    return table[name]


class _Wrap(nn.Module):
    """统一接口：``features(x) -> (N,D)`` 池化特征；``forward(x) -> logits``。"""

    def __init__(self, net: nn.Module, head: nn.Module, feature_dim: int, name: str) -> None:
        super().__init__()
        self.net = net
        self.head = head
        self.feature_dim = int(feature_dim)
        self.model_name = name

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """分类头**之前**的池化特征 (N,D)；原型记忆的画像来源。"""
        f = self.features(x)
        if f.dim() == 4:
            f = F.adaptive_avg_pool2d(f, 1)
        return torch.flatten(f, 1)

    def forward_embed(self, x: torch.Tensor):
        """返回 (logits, embedding)：ONNX 双输出导出用，保证单次前向。"""
        f = self.features(x)
        return self.head(f), self.embed(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class GCNetEB3(_Wrap):
    """GCNet 全局上下文块 + EfficientNet-B3 骨干。"""

    def __init__(self, n_classes: int = 4, pretrained: bool = True,
                 insert_after=GC_INSERT_AFTER, ratio: int = GC_RATIO) -> None:
        tv = _torchvision()
        base = tv.models.efficientnet_b3(weights=_pretrained_weights("efficientnet_b3", pretrained))
        features = list(base.features.children())
        blocks: list = []
        gc_after: list = []
        for i, mod in enumerate(features):
            blocks.append(mod)
            if i in insert_after:
                blocks.append(GlobalContextBlock(GC_CHANNELS[i], ratio=ratio))
                gc_after.append(i)
        net = nn.Sequential(*blocks)
        gc_blocks = nn.ModuleList([m for m in net if isinstance(m, GlobalContextBlock)])
        head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(HEAD_DROPOUT), nn.Linear(B3_FEATURE_DIM, n_classes),
        )
        super().__init__(net, head, B3_FEATURE_DIM, "gcnet_eb3")
        self.gc_blocks = gc_blocks
        self.gc_after = list(gc_after)


def build_model(name: str, n_classes: int = 4, pretrained: bool = True) -> _Wrap:
    """按名字构造模型；未知名字抛 ValueError。"""
    if name not in MODEL_NAMES:
        raise ValueError(f"未知模型：{name!r}；可选 {MODEL_NAMES}")
    tv = _torchvision()
    if name == "gcnet_eb3":
        return GCNetEB3(n_classes=n_classes, pretrained=pretrained)
    if name.startswith("efficientnet"):
        cls = tv.models.efficientnet_b3 if name.endswith("b3") else tv.models.efficientnet_b0
        base = cls(weights=_pretrained_weights(name, pretrained))
        dim = B3_FEATURE_DIM if name.endswith("b3") else B0_FEATURE_DIM
        in_features = base.classifier[1].in_features
        base.classifier[1] = nn.Identity()
        head = nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(in_features, n_classes))
        return _Wrap(base, head, dim, name)
    if name == "resnet50":
        base = tv.models.resnet50(weights=_pretrained_weights(name, pretrained))
        in_features = base.fc.in_features
        base.fc = nn.Identity()
        head = nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(in_features, n_classes))
        return _Wrap(base, head, RESNET50_FEATURE_DIM, name)
    base = tv.models.mobilenet_v3_large(weights=_pretrained_weights(name, pretrained))
    in_features = base.classifier[3].in_features
    base.classifier[3] = nn.Identity()
    head = nn.Sequential(nn.Dropout(HEAD_DROPOUT), nn.Linear(in_features, n_classes))
    return _Wrap(base, head, MOBILENETV3_FEATURE_DIM, name)


def phase1_trainable(model: _Wrap) -> list:
    """阶段一可训练模块：GC 块（仅 GCNet-EB3）+ 分类头。"""
    mods = []
    if isinstance(model, GCNetEB3):
        mods.append(model.gc_blocks)
    mods.append(model.head)
    return mods


def set_frozen(model: _Wrap, frozen: bool) -> None:
    """冻结/解冻**骨干**；GC 块与分类头始终可训练（阶段一 -> 阶段二切换）。"""
    keep = {id(p) for p in model.head.parameters()}
    if isinstance(model, GCNetEB3):
        keep |= {id(p) for p in model.gc_blocks.parameters()}
    for p in model.parameters():
        p.requires_grad = (not frozen) or (id(p) in keep)


def parameter_groups(model: _Wrap, backbone_lr: float, head_lr: float) -> list:
    """阶段二差分学习率：骨干 backbone_lr，GC 块与头 head_lr。"""
    head_ids = {id(p) for p in model.head.parameters()}
    if isinstance(model, GCNetEB3):
        head_ids |= {id(p) for p in model.gc_blocks.parameters()}
    groups = [{"params": [], "lr": backbone_lr, "name": "backbone"},
              {"params": [], "lr": head_lr, "name": "head"}]
    for p in model.parameters():
        if not p.requires_grad:
            continue
        groups[1 if id(p) in head_ids else 0]["params"].append(p)
    return [g for g in groups if g["params"]]


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ExportWrapper(nn.Module):
    """ONNX 导出包装：输出 (logits, embedding) 两个张量。"""

    def __init__(self, model: _Wrap) -> None:
        super().__init__()
        self.model = model
        self.model_name = model.model_name
        self.feature_dim = model.feature_dim

    def forward(self, x: torch.Tensor):
        logits, emb = self.model.forward_embed(x)
        return logits, emb
