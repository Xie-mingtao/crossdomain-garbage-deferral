"""tools.extract_datasets - 解压 clf4 扩样数据集到 data4/raw/（幂等）。

用法
----
    python -m tools.extract_datasets --which household30
    python -m tools.extract_datasets --which trashbox
    python -m tools.extract_datasets --which all

设计
----
- 目标目录已存在且非空时**默认跳过**（除非 --force）；解压用临时目录 + 原子改名，
  避免半解压状态被下游当成完整数据。
- 记数并写入 data4/splits/dataset_extract_log.json（构建溯源，入 git）。
退出码：0 成功；2 输入缺失/解压失败。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RAW = REPO / "data4" / "raw"
ZIPS = RAW / "_zips"
LOG = REPO / "data4" / "splits" / "dataset_extract_log.json"
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

JOBS = {
    "household30": {"zip": ZIPS / "householdwaste.zip", "dest": RAW / "household30"},
    "trashbox": {"zip": ZIPS / "trashbox.zip", "dest": RAW / "trashbox"},
}


def count_images(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)


def extract(name: str, force: bool = False) -> dict:
    job = JOBS[name]
    z, dest = job["zip"], job["dest"]
    if not z.is_file():
        raise SystemExit(f"zip 不存在：{z}")
    if dest.is_dir() and any(dest.iterdir()) and not force:
        n = count_images(dest)
        print(f"[{name}] 目标已存在（{n} 张图），跳过解压（--force 可强制重解）")
        return {"name": name, "skipped": True, "dest": str(dest), "images": n}
    tmp = dest.with_name(dest.name + ".__tmp__")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{name}] 解压 {z.name} ({z.stat().st_size/1e6:.1f} MB) -> {tmp}")
    with zipfile.ZipFile(z) as zf:
        members = zf.namelist()
        for i, m in enumerate(members, 1):
            zf.extract(m, tmp)
            if i % 2000 == 0:
                print(f"   {i}/{len(members)} entries  {time.time()-t0:.0f}s")
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    n = count_images(dest)
    print(f"[{name}] 完成：{n} 张图，{time.time()-t0:.0f}s -> {dest}")
    return {"name": name, "skipped": False, "dest": str(dest), "images": n,
            "zip_bytes": z.stat().st_size, "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=("all",) + tuple(JOBS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    names = list(JOBS) if args.which == "all" else [args.which]
    rec = json.loads(LOG.read_text(encoding="utf-8")) if LOG.is_file() else {}
    for n in names:
        rec[n] = extract(n, args.force)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written {LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())