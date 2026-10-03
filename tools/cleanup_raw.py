"""data/raw 清理工具（默认 dry-run，`--apply` 才真执行）。

用途：把下载解压后的数据集整理成契约 docs\\04 §1.1 要求的布局：
    data/raw/<dataset>/<类名>/<图片>

处理四类问题（依据 docs\\18_数据就位审计报告.md）：
  1. 删除 macOS 垃圾文件（`.DS_Store`、`._*` 资源分叉）——它们会被误当成图片；
  2. RealWaste 多套一层（`realwaste/realwaste-main/`）-> 上移一层；
  3. 删除已解压的 `dataset-resized.zip`（42.8 MB）；
  4. 删除空目录与非类别文件（如 `RealWaste/`（空）、`README.md`）。

安全设计：
  - **默认 dry-run**：只打印将执行的动作，不做任何修改；
  - 每一步都打印"动作 + 绝对路径"，便于逐条核对；
  - 冲突保护：目标已存在时**不覆盖**，改为 `<name>.dup<N>` 并告警；
  - 结束时打印前后计数对照（对照 docs\\16 官方基准）。

CLI
---
    python tools/cleanup_raw.py                 # dry-run
    python tools/cleanup_raw.py --apply         # 执行
    python tools/cleanup_raw.py --raw data/raw  # 指定根目录
退出码：0 正常；2 出现告警（如需人工确认的冲突）。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TRASHNET_EXPECT = {"cardboard": 403, "glass": 501, "metal": 410,
                   "paper": 594, "plastic": 482, "trash": 137}
REALWASTE_6 = {"Cardboard": 461, "Glass": 420, "Metal": 790,
               "Paper": 500, "Plastic": 921, "Miscellaneous Trash": 495}
REALWASTE_OOD = {"Food Organics": 411, "Vegetation": 436, "Textile Trash": 318}

warnings: list[str] = []


def count_images(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def count_by_class(root: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            out[d.name] = count_images(d)
    return out


def act(msg: str, path: Path, apply: bool, do) -> None:
    print(f"  [{'执行' if apply else 'DRY '}] {msg}: {path}")
    if apply:
        do()


def simulate_junk(root: Path, extra_exts: set[str] | None = None) -> int:
    """dry-run 用：估算"若执行清理，图片数会变成多少"。"""
    n = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name_ok = not (p.name == ".DS_Store" or p.name.startswith("._"))
        ext_ok = p.suffix.lower() in IMG_EXT
        if extra_exts and p.suffix.lower() in extra_exts:
            continue
        if name_ok and ext_ok:
            n += 1
    return n


def _move_readme(f: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(f), str(dest_dir / "realwaste_README.md"))


def find_junk(root: Path) -> list[Path]:
    """macOS 垃圾：.DS_Store、._* 资源分叉、AppleDouble。"""
    junk = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.name == ".DS_Store" or p.name.startswith("._"):
            junk.append(p)
    return sorted(junk)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="data/raw 清理（默认 dry-run）")
    ap.add_argument("--raw", default="data/raw", help="原始数据根目录（默认 data/raw）")
    ap.add_argument("--apply", action="store_true", help="真正执行（默认只打印）")
    ap.add_argument("--delete-zips", action="store_true",
                    help="同时删除原始压缩包（默认**保留**：重下成本高，保留可回滚）")
    args = ap.parse_args(argv)

    raw = Path(args.raw).resolve()
    apply = args.apply
    print("=" * 78)
    print(f"data/raw 清理  |  根目录 {raw}")
    print(f"模式：{'APPLY（真执行）' if apply else 'DRY-RUN（只打印，不改动）'}")
    print("=" * 78)
    if not raw.is_dir():
        print(f"ERROR: 目录不存在 {raw}", file=sys.stderr)
        return 2

    before = {d.name: count_images(d) for d in raw.iterdir() if d.is_dir()}
    print(f"\n清理前计数：{before}\n")

    # ---------- 1) macOS 垃圾 ----------
    print("[1] 删除 macOS 垃圾文件（.DS_Store / ._* 资源分叉）")
    junk = find_junk(raw)
    if not junk:
        print("  无需处理")
    for p in junk:
        act("删除", p, apply, lambda p=p: p.unlink())

    # ---------- 2) RealWaste 上移一层 ----------
    print("\n[2] RealWaste 目录上移一层（去 realwaste-main 包裹）")
    rw = raw / "realwaste"
    inner = rw / "realwaste-main"
    if inner.is_dir():
        children = sorted(inner.iterdir())
        print(f"  {inner} 下有 {len(children)} 项，将上移到 {rw}")
        for c in children:
            target = rw / c.name
            if target.exists():
                warnings.append(f"目标已存在，跳过：{target}")
                print(f"  [WARN] 目标已存在，跳过：{target}")
                continue
            act(f"移动 {c.name}", c, apply, lambda c=c, target=target: shutil.move(str(c), str(target)))
        act("删除空目录", inner, apply, lambda: inner.rmdir())
    else:
        print(f"  未发现 {inner}，跳过")
        # 兼容：若类目录已在 realwaste/ 下则无需处理
        if (rw / "Cardboard").is_dir():
            print("  realwaste/ 下已是类目录，结构正确")

    # ---------- 3) 压缩包 ----------
    print("\n[3] 压缩包处理")
    zips = sorted(raw.rglob("*.zip"))
    if not zips:
        print("  未发现压缩包")
    elif args.delete_zips:
        for z in zips:
            size_mb = z.stat().st_size / 1e6
            act(f"删除压缩包（{size_mb:.1f} MB）", z, apply, lambda z=z: z.unlink())
    else:
        for z in zips:
            size_mb = z.stat().st_size / 1e6
            print(f"  [保留] {z}（{size_mb:.1f} MB）—— 如需删除请加 --delete-zips")
        print("  说明：保留压缩包便于回滚；它们不会被 data.prepare 收进 samples.csv（扩展名不在图片白名单）")

    # ---------- 4) 空目录与明显非类别文件 ----------
    print("\n[4] 清理空目录与非类别文件")
    for d in sorted(raw.rglob("*"), key=lambda p: -len(p.parts)):
        if not d.is_dir() or d.name.startswith("."):
            continue
        try:
            empty = not any(d.iterdir())
        except OSError:
            continue
        if not empty:
            continue
        act("删除空目录", d, apply, lambda d=d: d.rmdir())

    if rw.is_dir():
        for f in sorted(rw.rglob("README.md")):
            act("移动 README.md 到 raw/_meta/", f, apply,
                lambda f=f: _move_readme(f, raw / "_meta"))

    # ---------- 5) 结果核对 ----------
    print("\n" + "=" * 78)
    print("计数核对")
    print("=" * 78)
    if apply:
        after = {d.name: count_images(d) for d in raw.iterdir() if d.is_dir()}
        print(f"清理后计数：{after}")
    else:
        print("（dry-run 不改变文件，故不显示清理后计数）")

    tn = raw / "trashnet"
    if tn.is_dir():
        if apply:
            got = count_by_class(tn)
            total = sum(got.values())
            ok = total == sum(TRASHNET_EXPECT.values())
            print(f"\nTrashNet：实测 {total}，期望 {sum(TRASHNET_EXPECT.values())}  ->  "
                  f"{'OK' if ok else '不一致'}")
            for cls, exp in TRASHNET_EXPECT.items():
                g = got.get(cls, 0)
                if g != exp:
                    print(f"    {cls}: {g}（期望 {exp}）")
        else:
            # dry-run：模拟清理后的计数（剔除 macOS 垃圾）
            got = {}
            for d in sorted(tn.iterdir()):
                if d.is_dir() and not d.name.startswith("."):
                    got[d.name] = simulate_junk(d)
            total = sum(got.values())
            exp_total = sum(TRASHNET_EXPECT.values())
            print(f"\nTrashNet：清理后预计 {total}，期望 {exp_total}  ->  "
                  f"{'OK' if total == exp_total else '不一致'}")
            for cls, exp in TRASHNET_EXPECT.items():
                g = got.get(cls, 0)
                if g != exp:
                    print(f"    {cls}: {g}（期望 {exp}）")
            print("    （dry-run 预测值，执行后以实际为准）")

    print("\n结果汇总：")
    if warnings:
        print(f"  {len(warnings)} 条告警需人工确认：")
        for w in warnings:
            print(f"    - {w}")
        return 2
    print("  无告警")
    if not apply:
        print("\n这是 DRY-RUN。确认上面的动作无误后，加 --apply 真正执行：")
        print(f"  python tools\\cleanup_raw.py --raw {args.raw} --apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
