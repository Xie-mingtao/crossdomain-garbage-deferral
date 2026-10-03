"""构建上传到 Colab 的数据包（阶段 A / 阶段 B），并输出 sha256 供核对。

背景（2026-10-03 实测）：训练与导出的数据依赖不同——
  - `train.finetune`（M03）只读 `src_train` / `src_val`，**即只有 TrashNet**（约 86 MB）；
  - `train.export_logits`（M04）按 `--split` 读，导 `tgt_*` / `ood_test` 时才需要 RealWaste。

因此阶段 A 不必上传 688 MB 的 RealWaste。

包内结构（解压到仓库根即形成 `data/raw/<dataset>/...`）：
    <zip>
    ├─ data/raw/trashnet/<类名>/...
    └─ data/splits/{samples.csv,split_manifest.json,mapping_report.md,data_sources.json}

CLI
---
    python tools/make_colab_bundle.py --stage A       # 仅源域（~86 MB）
    python tools/make_colab_bundle.py --stage B       # 源域 + 目标域（~775 MB）
    python tools/make_colab_bundle.py --stage A --out dist
退出码：0 成功；2 前置缺失。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

SPLIT_FILES = ("samples.csv", "split_manifest.json", "mapping_report.md", "data_sources.json")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def count_files(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file())


def add_tree(zf: zipfile.ZipFile, root: Path, arc_prefix: str) -> int:
    n = 0
    for p in sorted(root.rglob("*")):
        if p.is_file():
            zf.write(p, f"{arc_prefix}/{p.relative_to(root).as_posix()}")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 Colab 上传数据包")
    ap.add_argument("--stage", choices=["A", "B"], required=True,
                    help="A=仅源域（M03 训练）；B=源域+目标域（M04 全量导出）")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="dist", help="输出目录（默认 dist/，已 gitignore）")
    args = ap.parse_args(argv)

    raw, splits, out = Path(args.raw), Path(args.splits), Path(args.out)
    datasets = ["trashnet"] if args.stage == "A" else ["trashnet", "realwaste"]

    problems = []
    for d in datasets:
        if not (raw / d).is_dir():
            problems.append(f"缺少数据集目录：{raw / d}")
    for f in SPLIT_FILES:
        if not (splits / f).is_file():
            problems.append(f"缺少划分文件：{splits / f}")
    if problems:
        print("ERROR: 前置缺失", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / f"colab_stage{args.stage}.zip"

    print("=" * 72)
    print(f"构建阶段 {args.stage} 数据包 -> {zip_path}")
    print("=" * 72)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for d in datasets:
            n = add_tree(zf, raw / d, f"data/raw/{d}")
            mb = sum(p.stat().st_size for p in (raw / d).rglob("*") if p.is_file()) / 1e6
            print(f"  data/raw/{d:12s} {n:6d} 文件  {mb:8.1f} MB（未压缩）")
        for f in SPLIT_FILES:
            zf.write(splits / f, f"data/splits/{f}")
        print(f"  data/splits/     {len(SPLIT_FILES)} 文件")

    size_mb = zip_path.stat().st_size / 1e6
    digest = sha256_of(zip_path)
    print()
    print(f"完成：{zip_path}")
    print(f"  压缩后体积：{size_mb:.1f} MB")
    print(f"  sha256    ：{digest}")
    print()
    print("上传到 Colab 后请核对 sha256（校验收到的包与本地一致）：")
    print(f"  !sha256sum {zip_path.name}    # 应等于 {digest[:32]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
