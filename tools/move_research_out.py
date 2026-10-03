"""把误放进 data/raw/ 的调研资料搬回仓库根的 raw/（默认 dry-run）。

背景：`data/raw/` 按契约 §1.1 只放数据集，且被 .gitignore 排除（契约 R4 数据不入库）。
调研资料（网页快照、简章 PDF、API 探针输出）应留在仓库根的 `raw/`（已入库、可追溯）。

判定规则：`data/raw/` **顶层**的文件中，扩展名属于 {.html, .pdf, .out, .txt, .json} 的
视为调研资料；`.zip` 是数据集压缩包，保留。子目录（trashnet/、realwaste/）不动。

CLI
---
    python tools/move_research_out.py               # dry-run
    python tools/move_research_out.py --apply
退出码：0 正常；2 有冲突需人工确认。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

RESEARCH_EXT = {".html", ".htm", ".pdf", ".out", ".txt", ".json"}
KEEP_EXT = {".zip"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="把 data/raw 里的调研资料搬回 raw/（默认 dry-run）")
    ap.add_argument("--src", default="data/raw", help="来源目录（默认 data/raw）")
    ap.add_argument("--dst", default="raw", help="目标目录（默认 raw）")
    ap.add_argument("--apply", action="store_true", help="真正执行")
    args = ap.parse_args(argv)

    src, dst = Path(args.src).resolve(), Path(args.dst).resolve()
    print("=" * 78)
    print(f"调研资料搬迁：{src}  ->  {dst}")
    print(f"模式：{'APPLY' if args.apply else 'DRY-RUN（只打印）'}")
    print("=" * 78)

    if not src.is_dir():
        print(f"ERROR: 来源不存在 {src}", file=sys.stderr)
        return 2

    loose = sorted(p for p in src.iterdir() if p.is_file())
    research = [p for p in loose if p.suffix.lower() in RESEARCH_EXT]
    keep = [p for p in loose if p.suffix.lower() in KEEP_EXT]
    other = [p for p in loose if p not in research and p not in keep]

    print(f"\n顶层文件 {len(loose)} 个：调研资料 {len(research)}，数据集压缩包 {len(keep)}，其他 {len(other)}")
    if keep:
        print("  保留（数据集压缩包）：" + ", ".join(p.name for p in keep))
    for p in other:
        print(f"  [注意] 既非调研资料也非压缩包，将不动：{p.name}")

    if not research:
        print("\n无需搬迁。")
        return 0

    print(f"\n将搬迁 {len(research)} 个文件：")
    total_mb = sum(p.stat().st_size for p in research) / 1e6
    print(f"  合计 {total_mb:.1f} MB")
    for p in research[:8]:
        print(f"    {p.name}")
    if len(research) > 8:
        print(f"    ...（其余 {len(research) - 8} 个）")

    conflicts = [p for p in research if (dst / p.name).exists()]
    if conflicts:
        print(f"\n[WARN] 目标已存在 {len(conflicts)} 个同名文件，将跳过：")
        for p in conflicts:
            print(f"    {dst / p.name}")

    if not args.apply:
        print("\n这是 DRY-RUN。确认后执行：")
        print(f"  python tools\\move_research_out.py --apply")
        return 0

    dst.mkdir(parents=True, exist_ok=True)
    moved = skipped = 0
    for p in research:
        target = dst / p.name
        if target.exists():
            skipped += 1
            continue
        shutil.move(str(p), str(target))
        moved += 1
    print(f"\n完成：搬迁 {moved} 个，跳过 {skipped} 个")
    return 2 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
