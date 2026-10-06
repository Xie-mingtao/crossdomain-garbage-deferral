"""tools.build_taco_clf_pool - 把 TACO 的检测框变成四分类/细类**真实场景分类样本**。

为什么需要它（D-21 第二批，2026-10-06）
- 用户反馈：数据集外的真实照片分不出来（不锈钢盆、外卖盒、烟头）。RealWaste 补了 4752 张
  真实照，但它的 9 个类里缺少"残余小件"的高频样本；TACO 恰好是**户外真实垃圾**的框级
  标注（1500 图 / 4784 框），其 coarse4 由 gbt.taxonomy 冻结给出，可直接复用。
- 做法：每个标注框按 15% 外扩裁成单目标图片 -> data4/derived/taco_clf/<coarse>/，
  再写出与 samples4r.csv 同构的 samples_taco.csv，便于直接拼进训练池。
- 边界：**只读** data4/raw/；不覆盖 samples4r.csv；crop 属派生物，不进版本控制。
- 防漏：划分按**源图**（file_name）分组做 85/15，避免同一张照片的不同目标跨 train/val。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clf4.mapping import CATEGORY_KEYS, FINE_CLASSES  # noqa: E402

REPO_ROOT = REPO
RAW_ROOT = REPO / "data4" / "raw" / "taco"
OBJECTS_CSV = REPO / "data4" / "splits" / "taco_objects.csv"
OUT_DIR = REPO / "data4" / "derived" / "taco_clf"
OUT_CSV = REPO / "data4" / "splits" / "samples_taco.csv"
OUT_REPORT = REPO / "data4" / "splits" / "samples_taco_manifest.json"

CATEGORY_ID = {k: i for i, k in enumerate(CATEGORY_KEYS)}
PAD = 0.15           # 框外扩比例（留上下文，避免只剩纹理）
MIN_PX = 24          # 裁完任一边小于它则丢弃（太小无法识别材质）
MAX_SIDE = 256       # 落盘前长边上限（控制体积与读盘开销）
MAX_SRC_SIDE = 6000  # 读入后长边上限（TACO 实测最大 6000px；单张常驻，不降采样才能保住小目标）
VAL_FRAC = 0.15      # 按源图分组划分，15% 进 val
SHA1_LEN = 16

# TACO 60 类 -> 12 细类（冻结表；没有对应细类的给 -1，粗类头不受影响）
# 玻璃三细类按"杯/碎 -> 无色，瓶/罐 -> 绿色"启发式归位（只影响细类头，粗类恒为 可回收物）
TACO_FINE = {
    "Clear plastic bottle": "plastic", "Plastic bottle cap": "plastic",
    "Plastic lid": "plastic", "Other plastic bottle": "plastic",
    "Other plastic container": "plastic", "Spread tub": "plastic",
    "Tupperware": "plastic",
    "Drink can": "metal", "Pop tab": "metal", "Metal bottle cap": "metal",
    "Food Can": "metal", "Scrap metal": "metal", "Metal lid": "metal",
    "Aluminium foil": "metal",
    "Broken glass": "white-glass", "Glass cup": "white-glass",
    "Glass bottle": "green-glass", "Glass jar": "green-glass",
    "Other carton": "cardboard", "Corrugated carton": "cardboard",
    "Drink carton": "cardboard", "Egg carton": "cardboard",
    "Toilet tube": "cardboard",
    "Normal paper": "paper", "Paper bag": "paper", "Magazine paper": "paper",
    "Wrapping paper": "paper",
    "Battery": "battery",
    "Food waste": "biological",
    "Shoe": "shoes",
}
# 其余 residual 类统一归到"其他杂物"（trash）；以下几种显式列出以便审计
TACO_FINE_RESIDUAL = {
    "Cigarette", "Plastic film", "Other plastic wrapper", "Plastic straw",
    "Styrofoam piece", "Disposable plastic cup", "Paper cup",
    "Single-use carrier bag", "Tissues", "Crisp packet",
    "Disposable food container", "Plastic utensils", "Garbage bag",
    "Meal carton", "Rope & strings", "Foam food container", "Foam cup",
    "Squeezable tube", "Aluminium blister pack", "Six pack rings",
    "Paper straw", "Plastic glooves", "Polypropylene bag", "Pizza box",
    "Other plastic cup", "Carded blister pack",
}
# 明确跳过：unknown（无法定性）与 hazardous 里无细类对应者
SKIP_COARSE = {"unknown"}
SKIP_FINE_ONLY = {"Aerosol"}      # 粗类仍是 有害垃圾，只是没有 12 细类归属


def sha1_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def group_of(file_name: str, seed: int = 0) -> str:
    """按**源图**确定性分组：同一张图的多个目标必进同一侧，杜绝跨侧泄漏。"""
    h = hashlib.sha1(f"{seed}:{file_name}".encode("utf-8")).hexdigest()
    return "val" if (int(h[:8], 16) % 10000) < int(VAL_FRAC * 10000) else "train"


def fine_of(cat_name: str) -> int:
    if cat_name in SKIP_FINE_ONLY:
        return -1
    name = TACO_FINE.get(cat_name)
    if name is not None:
        return FINE_CLASSES.index(name)
    if cat_name in TACO_FINE_RESIDUAL:
        return FINE_CLASSES.index("trash")
    return -1


def build(limit: int = 0) -> dict:
    from PIL import Image

    rows = list(csv.DictReader(OBJECTS_CSV.open("r", encoding="utf-8", newline="")))
    for r in rows:
        r["bbox_x"], r["bbox_y"] = float(r["bbox_x"]), float(r["bbox_y"])
        r["bbox_w"], r["bbox_h"] = float(r["bbox_w"]), float(r["bbox_h"])

    out_rows: list[dict] = []
    stats = {"objects_total": len(rows), "skipped_coarse": 0, "skipped_small": 0,
             "skipped_missing_file": 0, "crops": 0, "fine_unlabeled": 0}
    # 按源图排序后**单张常驻**处理：TACO 原图可达 4000px 级，缓存整批会 MemoryError
    # （2026-10-06 实测踩到），因此同一时刻只持有一张 RGB。
    rows.sort(key=lambda x: x["file_name"])
    cur_name = None
    cur_im = None
    cur_scale = (1.0, 1.0)
    t0 = time.time()
    for r in rows:
        coarse = r["coarse4"]
        if coarse in SKIP_COARSE:
            stats["skipped_coarse"] += 1
            continue
        src = RAW_ROOT / r["file_name"]
        if not src.is_file():
            stats["skipped_missing_file"] += 1
            continue
        if r["file_name"] != cur_name:
            cur_im = None
            with Image.open(src) as im:
                og_w, og_h = im.size
                cur_im = im.convert("RGB")
            # 降采样后**标注框必须同比例缩放**，否则大图上的框会整体错位
            # （2026-10-06 自检发现）。比例按原始尺寸精确计算，不用 draft。
            cur_scale = (cur_im.width / og_w, cur_im.height / og_h)
            if max(cur_im.size) > MAX_SRC_SIDE:
                s = MAX_SRC_SIDE / max(cur_im.size)
                cur_im = cur_im.resize((max(1, int(cur_im.width * s)),
                                        max(1, int(cur_im.height * s))), Image.LANCZOS)
                cur_scale = (cur_im.width / og_w, cur_im.height / og_h)
            cur_name = r["file_name"]
        im = cur_im
        W, H = im.size
        bx, by = r["bbox_x"] * cur_scale[0], r["bbox_y"] * cur_scale[1]
        bw, bh = r["bbox_w"] * cur_scale[0], r["bbox_h"] * cur_scale[1]
        pad_w, pad_h = bw * PAD, bh * PAD
        x0 = max(0, int(round(bx - pad_w)))
        y0 = max(0, int(round(by - pad_h)))
        x1 = min(W, int(round(bx + bw + pad_w)))
        y1 = min(H, int(round(by + bh + pad_h)))
        if x1 - x0 < MIN_PX or y1 - y0 < MIN_PX:
            stats["skipped_small"] += 1
            continue
        crop = im.crop((x0, y0, x1, y1))
        if max(crop.size) > MAX_SIDE:
            s = MAX_SIDE / max(crop.size)
            crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))),
                               Image.LANCZOS)
        dst_dir = OUT_DIR / coarse
        dst_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(r["file_name"]).with_suffix("").as_posix().replace("/", "_")
        dst = dst_dir / f"{stem}_b{len(out_rows):05d}.jpg"
        crop.save(dst, "JPEG", quality=90)
        fine = fine_of(r["cat_name"])
        if fine < 0:
            stats["fine_unlabeled"] += 1
        out_rows.append({
            "sample_id": f"taco:{r['file_name']}:{int(r['bbox_x'])}x{int(r['bbox_y'])}",
            "dataset": "taco", "fine_class": (FINE_CLASSES[fine] if fine >= 0 else "unknown"),
            "class_id": fine, "category_id": CATEGORY_ID[coarse],
            "orig_class": r["cat_name"],
            "rel_path": dst.relative_to(REPO_ROOT).as_posix(),
            "file_sha1": sha1_file(dst)[:SHA1_LEN],
            "width": crop.width, "height": crop.height,
            "split": group_of(r["file_name"]), "split_seed": 0,
        })
        stats["crops"] += 1
        if limit and stats["crops"] >= limit:
            break

    cur_im = None
    fields = ["sample_id", "dataset", "fine_class", "class_id", "category_id", "orig_class",
              "rel_path", "file_sha1", "width", "height", "split", "split_seed"]
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    per_split: dict[str, int] = {}
    per_cat: dict[str, int] = {}
    for r in out_rows:
        per_split[r["split"]] = per_split.get(r["split"], 0) + 1
        k = CATEGORY_KEYS[r["category_id"]]
        per_cat[k] = per_cat.get(k, 0) + 1
    stats.update({"per_split": per_split, "per_category": per_cat,
                  "elapsed_s": round(time.time() - t0, 1), "out_csv": OUT_CSV.as_posix()})
    OUT_REPORT.write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TACO 框 -> 四分类/细类真实场景样本")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    st = build(limit=args.limit)
    print("[i] 裁剪完成", json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
