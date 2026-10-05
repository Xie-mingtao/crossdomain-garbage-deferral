"""clf4.synth - 合成图片树（单测 / 冒烟专用，**不参与真实训练**）。

每个细类用固定的基色 + 噪声生成可分的图案，使冒烟训练能观察到 loss 下降；
真实实验一律使用 ``data4/raw/garbage12`` 的 Kaggle 数据。

CLI::

    python -m clf4.synth --root .pytest_tmp_clf4/raw --per-class 12 --size 48
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from clf4.mapping import FINE_CLASSES, FINE_TO_CATEGORY

CATEGORY_BASE_RGB = {
    0: (60, 110, 220),    # 可回收物 蓝
    1: (220, 60, 60),     # 有害垃圾 红
    2: (60, 180, 90),     # 厨余垃圾 绿
    3: (110, 122, 147),   # 其他垃圾 灰蓝
}


def make_synthetic_tree(root: str | Path, per_class: int = 8, size: int = 48,
                        seed: int = 0, classes=None) -> dict:
    """生成 ``root/<细类>/img_xxx.jpg``，返回 {细类: 张数}。"""
    from PIL import Image

    root = Path(root)
    classes = list(classes or FINE_CLASSES)
    rng = np.random.default_rng(seed)
    counts = {}
    for ci, fine in enumerate(classes):
        cdir = root / fine
        cdir.mkdir(parents=True, exist_ok=True)
        base = np.array(CATEGORY_BASE_RGB[FINE_TO_CATEGORY[fine]], dtype=np.float32)
        for k in range(per_class):
            noise = rng.normal(0, 18.0, size=(size, size, 3))
            shift = (ci * 7 + k) % 30
            arr = np.clip(base[None, None, :] + noise + shift, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(cdir / f"img_{k:04d}.jpg", quality=88)
        counts[fine] = per_class
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 clf4 合成图片树（冒烟用）")
    ap.add_argument("--root", default=".pytest_tmp_clf4/raw")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    counts = make_synthetic_tree(args.root, args.per_class, args.size, args.seed)
    print(f"[clf4.synth] {args.root}: {len(counts)} 类 × {args.per_class} 张（{args.size}px）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
