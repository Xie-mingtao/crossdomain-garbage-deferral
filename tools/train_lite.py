"""tools/train_lite - 多任务轻量模型训练 CLI（4 大类 + 12 细类）。

用法::

    python -m tools.train_lite --model mobilenet_v3_large --seed 0
    python -m tools.train_lite --model efficientnet_b0 --seed 0 --smoke --no-pretrained

输出：artifacts/clf4/runs/<model>-s<seed>[-<tag>]-mt/{best.pt,log.json,curves.json,val_logits.npz,test_logits.npz,test_embed.npz}
"""

from __future__ import annotations

import os
import sys

# 数据加载是 CPU 密集的 PIL/torchvision 变换；实测 32 线程默认值会让小张量计算严重过载。
# 必须在 import torch 之前固定 OMP/MKL 线程数（worker 进程会继承环境变量）。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from pathlib import Path

from clf4.mt import DEFAULT_OUT, DEFAULT_RAW, DEFAULT_SAMPLES, N_COARSE, N_FINE, train_mt
from clf4.models import MODEL_NAMES

LITE_MODELS = ("mobilenet_v3_large", "efficientnet_b0", "efficientnet_b3", "resnet50", "gcnet_eb3")


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="clf4 多任务（4 类 + 12 细类）两阶段训练")
    ap.add_argument("--model", default="mobilenet_v3_large", choices=list(MODEL_NAMES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--epochs1", type=int, default=5)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-phase1", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lambda-fine", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-class-weights", dest="class_weights", action="store_false", default=True)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aug-profile", default="strong", choices=["base", "strong"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--kd", default="", help="教师软标签 npz（可逗号分隔多个，取平均）")
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=4.0)
    ap.add_argument("--resume", action="store_true",
                    help="从 runs/<run_id>/ckpt.pt 继续（每 epoch 落盘，进程被杀可续跑）")
    ap.add_argument("--cache-dir", default="data4/cache256",
                    help="256x256 uint8 memmap 缓存目录（tools/build_cache 产物）；留空则直接读原图")
    return ap


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    if args.model not in LITE_MODELS:
        print("ERROR: 不支持的模型 " + args.model, file=sys.stderr)
        return 2
    import torch
    torch.set_num_threads(1)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir is not None and (cache_dir / "images.npy").is_file():
        args.cache_npy = str(cache_dir / "images.npy")
        args.cache_index = str(cache_dir / "index.json")
    else:
        args.cache_npy = None
        args.cache_index = None
    log = train_mt(args)
    print("[train_lite] " + log["run_id"] + " ok, best_val_macro_f1=" +
          str(log["best"]["val_macro_f1"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
