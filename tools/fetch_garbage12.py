"""Kaggle 12 类垃圾数据集获取与就位工具（四分类分支 clf4）。

数据集：Kaggle `mostafaabla/garbage-classification`（Garbage Classification，12 细类）。
目标布局（docs\28 §5 硬规则，不得放进 data/raw/）：

    data4/raw/garbage12/<细类>/*.jpg        共 12 个细类目录

三种用法，任选其一：

  1) --api          用 Kaggle API 凭据直接下载（需 kaggle.json 或环境变量），
                    不依赖 kaggle 包，只用标准库 urllib。
  2) --zip <路径>    用浏览器手动下载的 zip（无需任何凭据或第三方依赖）。
  3) --check        仅校验已就位的数据（不下载、不修改）。

CLI
----
    python tools/fetch_garbage12.py --check
    python tools/fetch_garbage12.py --zip "$env:USERPROFILE\Downloads\garbage-classification.zip"
    python tools/fetch_garbage12.py --api
    python tools/fetch_garbage12.py --api --rm-zip

退出码：0 成功；2 校验不通过（缺类/空类/非法文件/多余目录）。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clf4.mapping import FINE_CLASSES, FINE_CLASS_ZH, resolve_fine  # noqa: E402

DATASET = "mostafaabla/garbage-classification"
API_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"
DEFAULT_DEST = REPO / "data4" / "raw" / "garbage12"
STAGE_DIR = REPO / "data4" / "raw" / "_download"
ZIP_NAME = "garbage-classification.zip"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
JUNK_PARTS = {"__MACOSX", ".DS_Store", "Thumbs.db", "desktop.ini"}


def log(msg: str) -> None:
    print(msg, flush=True)


def is_junk(name: str) -> bool:
    parts = Path(name).parts
    if any(p in JUNK_PARTS for p in parts):
        return True
    return Path(name).name.startswith("._")


def load_credentials():
    """返回 (username, key)；找不到返回 None。"""
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    for cand in (home / ".kaggle" / "kaggle.json", Path.home() / ".kaggle" / "kaggle.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except Exception as exc:
                log(f"[warn] 读取 {cand} 失败：{type(exc).__name__}: {exc}")
                continue
            u, k = data.get("username"), data.get("key")
            if u and k:
                log(f"[info] 凭据来源：{cand}")
                return u, k
    return None


def download_api(dest_zip: Path) -> Path:
    creds = load_credentials()
    if creds is None:
        raise SystemExit(
            "找不到 Kaggle 凭据。请任选一种：\n"
            "  a) 登录 kaggle.com -> 右上头像 -> Settings -> API -> Create New Token\n"
            "     下载 kaggle.json 后放到  %USERPROFILE%\\.kaggle\\kaggle.json\n"
            "  b) 设置环境变量 KAGGLE_USERNAME / KAGGLE_KEY\n"
            "  c) 不用凭据：浏览器手动下载 zip，改用  --zip <路径>"
        )
    user, key = creds
    token = base64.b64encode(f"{user}:{key}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(API_URL, headers={
        "Authorization": f"Basic {token}",
        "User-Agent": "wood-fetch-garbage12/1.0 (research use)",
    })
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_zip.with_suffix(dest_zip.suffix + ".part")
    log(f"[api] GET {API_URL}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            got, mark = 0, 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
                if got - mark >= 20 * (1 << 20):
                    mark = got
                    pct = f"{100 * got / total:5.1f}%" if total else "  ?  "
                    log(f"      已下载 {got / 1048576:8.1f} MB  {pct}")
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"[error] Kaggle 返回 HTTP {exc.code}：{exc.reason}\n"
                         "        401/403 通常是凭据无效或未接受数据集条款；404 通常是 slug 变更。") from exc
    except urllib.error.URLError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"[error] 网络不可达：{exc.reason}") from exc
    tmp.replace(dest_zip)
    log(f"[ok] 下载完成：{dest_zip}  ({dest_zip.stat().st_size / 1048576:.1f} MB)")
    return dest_zip


def _common_prefix(names):
    """若所有条目都在同一个顶层目录下，返回该目录前缀（含 /）。"""
    tops = {n.split("/", 1)[0] for n in names if "/" in n}
    if len(tops) == 1:
        return tops.pop() + "/"
    return ""


def extract_zip(zip_path: Path, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    stats = {"written": 0, "skipped": 0, "unknown": 0, "junk": 0, "non_image": 0}
    unknown_dirs = set()
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        junk = [n for n in names if is_junk(n)]
        stats["junk"] = len(junk)
        names = [n for n in names if not is_junk(n)]
        prefix = _common_prefix(names)
        if prefix:
            log(f"[info] 检测到顶层目录 '{prefix}'，解压时自动去掉")
        for name in names:
            if Path(name).suffix.lower() not in IMG_EXT:
                stats["non_image"] += 1
                continue
            rel = name[len(prefix):] if name.startswith(prefix) else name
            parts = rel.split("/")
            if len(parts) < 2:
                stats["non_image"] += 1
                continue
            orig, sub = parts[0], "/".join(parts[1:])
            fine = resolve_fine(orig)
            if fine is None:
                unknown_dirs.add(orig)
                stats["unknown"] += 1
                continue
            target = dest / fine / sub
            if target.exists() and target.stat().st_size == zf.getinfo(name).file_size:
                stats["skipped"] += 1
                continue
            if target.exists():
                n = 1
                while True:
                    alt = target.with_name(f"{target.stem}__dup{n}{target.suffix}")
                    if not alt.exists():
                        target = alt
                        break
                    n += 1
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            stats["written"] += 1
    if unknown_dirs:
        log(f"[warn] 未识别的类目录（已跳过）：{sorted(unknown_dirs)}")
    log(f"[ok] 解压完成：写入 {stats['written']}，跳过已存在 {stats['skipped']}，"
        f"忽略非图片 {stats['non_image']}，macOS 垃圾 {stats['junk']}")
    return stats


def verify(dest: Path):
    counts = {}
    problems = []
    if not dest.is_dir():
        return {}, [f"目录不存在：{dest}"]
    for fine in FINE_CLASSES:
        cdir = dest / fine
        if not cdir.is_dir():
            counts[fine] = 0
            problems.append(f"缺少类目录：{cdir}")
            continue
        n = sum(1 for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
        counts[fine] = n
        if n == 0:
            problems.append(f"类目录为空：{cdir}")
    extras = sorted(d.name for d in dest.iterdir()
                    if d.is_dir() and d.name not in FINE_CLASSES)
    if extras:
        problems.append(f"存在多余的目录（不属于 12 细类）：{extras}")
    total = sum(counts.values())
    log("")
    log(f"{'细类':<14}{'中文':<26}{'数量':>8}")
    log("-" * 50)
    for fine in FINE_CLASSES:
        log(f"{fine:<14}{FINE_CLASS_ZH[fine]:<26}{counts[fine]:>8}")
    log("-" * 50)
    log(f"{'合计':<14}{'':<26}{total:>8}")
    if problems:
        log("")
        for p in problems:
            log(f"[FAIL] {p}")
    return counts, problems


def print_backfill(counts, dest: Path) -> None:
    payload = {
        "url": f"https://www.kaggle.com/datasets/{DATASET}",
        "download_date": "<下载当天 YYYY-MM-DD>",
        "counts_official": {k: counts[k] for k in FINE_CLASSES},
        "counts_total": sum(counts.values()),
        "raw_root": dest.as_posix(),
    }
    log("")
    log("== 待回填片段（data4/splits/data_sources4.json；人工核对后粘贴，禁止臆造）==")
    log(json.dumps(payload, ensure_ascii=False, indent=2))
    log("== 许可与引用请照抄数据集页原文 ==")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle 12 类垃圾数据集获取/就位/校验")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--api", action="store_true", help="用 Kaggle API 凭据下载")
    src.add_argument("--zip", type=Path, help="用已下载的 zip 解压")
    src.add_argument("--check", action="store_true", help="仅校验（不下载）")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                    help=f"目标目录（默认 {DEFAULT_DEST.as_posix()}）")
    ap.add_argument("--rm-zip", action="store_true", help="成功解压后删除 zip")
    args = ap.parse_args(argv)

    if args.api:
        zip_path = STAGE_DIR / ZIP_NAME
        if zip_path.exists():
            log(f"[info] 复用已存在的 zip：{zip_path}")
        else:
            zip_path = download_api(zip_path)
        extract_zip(zip_path, args.dest)
        if args.rm_zip:
            zip_path.unlink(missing_ok=True)
            log(f"[info] 已删除 zip：{zip_path}")
    elif args.zip:
        if not args.zip.is_file():
            raise SystemExit(f"[error] 找不到 zip：{args.zip}")
        extract_zip(args.zip, args.dest)
        if args.rm_zip:
            args.zip.unlink(missing_ok=True)
            log(f"[info] 已删除 zip：{args.zip}")

    counts, problems = verify(args.dest)
    if not problems:
        print_backfill(counts, args.dest)
        log("")
        log("[ok] 校验通过：12 个细类齐全且非空。下一步：")
        log("     & C:\\Users\\13399\\anaconda3\\Scripts\\conda.exe run -n wood python -m "
            "clf4.prepare --raw data4/raw/garbage12 --out data4/splits")
        return 0
    log("")
    log("[FAIL] 校验未通过，先修数据再跑 clf4.prepare。")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
