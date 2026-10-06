"""clf4.data - 四分类数据集加载与 train/eval 变换。

设计口径
--------
- 标签 = ``category_id``（0..3，GB/T 四大类）；``class_id``（0..11 细类）作为附录实验备用。
- 变换与 ``train/finetune.py`` 的 eval 路径**逐字对齐**（短边 resize 至 int(S*1.14) →
  中心裁剪 → ImageNet 归一化），保证 ONNX 部署端与训练端一致。
- 训练增强固定为：RandomResizedCrop(224, scale=(0.7,1.0)) + 水平翻转 + Rotation(15)
  + ColorJitter(0.2,0.2,0.2,0.05)（docs\\29 §2.2）。
- 类不均衡：训练用**逆频率类权重**（可 ``--no-class-weights`` 关闭），主指标 macro-F1。
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 224
DEFAULT_RAW_ROOT = "data4/raw/garbage12"


class Data4Error(RuntimeError):
    """samples4.csv 缺失或字段非法。"""


def load_samples(path: str | Path) -> list:
    """读取 ``samples4.csv``，返回 dict 列表（字段名与表头一致）。"""
    p = Path(path)
    if not p.is_file():
        raise Data4Error(f"samples4.csv 不存在：{p}（先跑 python -m clf4.prepare）")
    rows = []
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"sample_id", "fine_class", "class_id", "category_id", "rel_path", "split"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise Data4Error(f"samples4.csv 缺列：{sorted(missing)}")
        for r in reader:
            r["class_id"] = int(r["class_id"])
            r["category_id"] = int(r["category_id"])
            rows.append(r)
    if not rows:
        raise Data4Error(f"samples4.csv 为空：{p}")
    return rows


def filter_split(rows, split: str) -> list:
    out = [r for r in rows if r["split"] == split]
    if not out:
        raise Data4Error(f"split={split!r} 无样本（可选：train/val/test）")
    return out


def inverse_frequency_weights(rows, n_classes: int = 4, normalize: bool = True,
                              key: str = "category_id") -> list:
    """逆频率类权重（``n / (k * count_c)``）；缺失类给 0（不参与损失）。

    ``key='class_id'`` 时用于 12 细类附录实验。
    """
    counts = Counter(int(r[key]) for r in rows)
    n = len(rows)
    k = len(counts) or 1
    w = []
    for c in range(n_classes):
        cnt = counts.get(c, 0)
        w.append(0.0 if cnt == 0 else n / (k * cnt))
    if normalize and sum(w) > 0:
        mean = sum(w) / max(1, len(w))
        w = [x / mean for x in w]
    return w


def class_balanced_sampler(rows, key: str = "category_id", n_classes: int = 4, seed: int = 0):
    """每类等概率采样的 ``WeightedRandomSampler``（D-33 均衡采样消融）。

    与 ``inverse_frequency_weights`` 的**损失加权**改的是目标函数不同，这里改的是
    **采样分布**：每个 epoch 抽到的类分布近似均匀，少数类（有害/厨余）每轮见到的次数
    与多数类相当。两者可以同时开启，用于区分"损失加权"和"采样加权"各自的贡献。

    权重取 ``1 / count_c``，缺失类权重 0（不采）。
    """
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = Counter(int(r[key]) for r in rows)
    w = [0.0 if counts.get(int(r[key]), 0) == 0 else 1.0 / counts[int(r[key])] for r in rows]
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(rows),
                                 replacement=True, generator=g)


def fine_class_counts(rows) -> dict:
    c = Counter(r["fine_class"] for r in rows)
    return {f: c.get(f, 0) for f in FINE_CLASSES}


def category_counts(rows) -> dict:
    c = Counter(r["category_id"] for r in rows)
    return {k: c.get(i, 0) for i, k in enumerate(CATEGORY_KEYS)}


AUG_PROFILES = ("base", "strong")


def build_transforms(image_size: int = DEFAULT_IMAGE_SIZE, train: bool = False,
                     profile: str = "base"):
    """返回 torchvision transform；import 延迟到调用时。

    ``profile="base"`` 为冻结的原协议（docs\\29 §2.2），任何既有实验与产物口径不变。
    ``profile="strong"`` 用于**混合真实照片**训练池（D-21）：影棚照与生活照混训时，
    原协议的增强太弱，模型会过拟合"干净背景"；强档加入 RandAugment 与 RandomErasing
    并放开裁剪尺度，同时**评测/验证路径逐字不变**（只影响训练期）。
    """
    from torchvision import transforms

    if not train:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    if profile == "strong":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.35, 1.0),
                                         ratio=(0.75, 1.3333)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.2),
            transforms.RandomRotation(25),
            transforms.ColorJitter(0.35, 0.35, 0.35, 0.08),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    if profile != "base":
        raise ValueError(f"未知增强档：{profile!r}（可选 {AUG_PROFILES}）")
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class Garbage4Dataset:
    """``data4/raw/garbage12`` + samples4.csv 的行 -> (tensor, target)。

    ``target`` 默认取 ``category_id``（4 类）；``fine=True`` 时取 ``class_id``（12 类，
    仅附录实验用）。``index`` 用于把预测回连到样本（评估与人工审核模拟）。
    """

    def __init__(self, rows, raw_root: str | Path = DEFAULT_RAW_ROOT,
                 image_size: int = DEFAULT_IMAGE_SIZE, train: bool = False,
                 fine: bool = False, transform=None):
        self.rows = list(rows)
        self.raw_root = Path(raw_root)
        self.fine = fine
        self.transform = transform if transform is not None else build_transforms(image_size, train)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        from PIL import Image

        r = self.rows[i]
        path = self.raw_root / r["rel_path"]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        y = int(r["class_id"]) if self.fine else int(r["category_id"])
        return x, y, i

    def labels(self, fine: bool | None = None) -> list:
        key = "class_id" if (self.fine if fine is None else fine) else "category_id"
        return [int(r[key]) for r in self.rows]


def make_loader(rows, raw_root=DEFAULT_RAW_ROOT, image_size=DEFAULT_IMAGE_SIZE, train=False,
                batch_size: int = 32, num_workers: int = 4, shuffle: bool | None = None,
                fine: bool = False, seed: int = 0, transform=None, sampler=None):
    """构造 DataLoader（shuffle 默认 = train）。返回 (loader, dataset)。

    ``transform`` 显式给出时直接使用（用于 strong 增强档），否则按 ``train`` 取 base 档。
    """
    from torch.utils.data import DataLoader

    ds = Garbage4Dataset(rows, raw_root=raw_root, image_size=image_size, train=train, fine=fine,
                         transform=transform)
    if shuffle is None:
        shuffle = train
    if sampler is not None:
        shuffle = False          # sampler 与 shuffle 互斥（PyTorch 会直接报错）
    gen = None
    if shuffle:
        import torch
        gen = torch.Generator()
        gen.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                        pin_memory=True, drop_last=False, generator=gen, sampler=sampler)
    return loader, ds
