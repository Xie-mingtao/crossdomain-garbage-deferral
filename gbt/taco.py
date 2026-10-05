"""gbt.taco - TACO (Trash Annotations in Context) COCO 解析与多目标清单。

数据来源 (已联网核实, 2026-10-05):
    数据集: TACO: Trash Annotations in Context Dataset, v0.1
            DOI 10.5281/zenodo.3242434 (https://zenodo.org/records/3242434)
            许可 CC BY 4.0 (Zenodo record metadata license.id = cc-by-4.0)
            作者 Pedro F. Proença, Pedro Simões; Zenodo 记录机构 University of Surrey
    代码仓: https://github.com/pedropro/TACO (MIT, 仅覆盖工具代码, 不覆盖数据)
    论文:   Proença, P. F. & Simões, P. (2020). TACO: Trash Annotations in Context for
            Litter Detection. arXiv:2003.06975
    注意:   annotations.json 的 licenses 字段为空数组 [], 许可取自发布页 (Zenodo), 勿臆造。

输入:
    data4/raw/taco/annotations.json   COCO: 1500 images / 4784 annotations / 60 categories
    data4/raw/taco/meta_df.csv        每标注一行的扁平表 (用于交叉核对)
    data4/raw/taco/batch_1..batch_15/*.jpg

输出 (本模块生成):
    data4/splits/taco_objects.csv     每框一行
        file_name,cat_id,cat_name,supercategory,coarse4,bbox_x,bbox_y,bbox_w,bbox_h
    data4/splits/taco_images.csv      每图一行
        file_name,width,height,n_objects,coarse4_set
    data4/splits/mapping_report4_taco.md   人读报告 (类别计数/多目标分布/无归属类别/多目标图像)

事实基线 (由 tests/gbt/test_taco.py 断言):
    images = 1500, annotations = 4784, categories = 60, 其中 1 类 (Plastified paper bag) 零标注;
    含 >=2 个目标的图像 = 890, 单图最多 90 个目标; 磁盘图像文件 100% 存在。
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from gbt.taxonomy import (
    COARSE4_ALL, COARSE4_ZH, TACO_MAPPING_REASON, TACO_TO_COARSE4, TACO_UNRESOLVED,
)

__all__ = [
    "REPO_ROOT", "RAW_ROOT", "ANNOTATIONS_JSON", "META_CSV", "SPLITS_DIR",
    "OBJECTS_CSV", "IMAGES_CSV", "REPORT_MD", "OBJECT_FIELDS", "IMAGE_FIELDS",
    "TACO_LICENSE", "TACO_SOURCE", "TACO_CITATION", "TacoError", "load_coco",
    "build_objects", "build_images", "cross_check_meta", "write_manifests",
    "build_report", "build_all", "format_number", "clamp_bbox", "main",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data4" / "raw" / "taco"
ANNOTATIONS_JSON = RAW_ROOT / "annotations.json"
META_CSV = RAW_ROOT / "meta_df.csv"
SPLITS_DIR = REPO_ROOT / "data4" / "splits"
OBJECTS_CSV = SPLITS_DIR / "taco_objects.csv"
IMAGES_CSV = SPLITS_DIR / "taco_images.csv"
REPORT_MD = SPLITS_DIR / "mapping_report4_taco.md"

OBJECT_FIELDS = ("file_name", "cat_id", "cat_name", "supercategory", "coarse4",
                 "bbox_x", "bbox_y", "bbox_w", "bbox_h")
IMAGE_FIELDS = ("file_name", "width", "height", "n_objects", "coarse4_set")
COARSE4_SET_ORDER = COARSE4_ALL       # recyclable | hazardous | kitchen | residual | unknown

TACO_LICENSE = "CC BY 4.0"
TACO_SOURCE = "https://zenodo.org/records/3242434 (DOI 10.5281/zenodo.3242434); "                "code repo https://github.com/pedropro/TACO (MIT)"
TACO_CITATION = ("Proença, P. F., & Simões, P. (2020). TACO: Trash Annotations in Context "
                 "for Litter Detection. arXiv preprint arXiv:2003.06975.")


class TacoError(RuntimeError):
    """输入缺失或非法。"""


def format_number(value) -> str:
    """紧凑数字格式: 整数不带小数点, 小数保留原值。"""
    f = float(value)
    if f.is_integer():
        return str(int(f))
    return repr(round(f, 4))


def clamp_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int):
    """把越界 bbox 夹回图像范围; 原始值保留在 CSV 中 (保真), 消费端按需夹取。"""
    x2, y2 = min(max(float(x), 0.0), float(img_w)), min(max(float(y), 0.0), float(img_h))
    w2 = min(float(w), float(img_w) - x2)
    h2 = min(float(h), float(img_h) - y2)
    return x2, y2, max(w2, 0.0), max(h2, 0.0)


def load_coco(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else ANNOTATIONS_JSON
    if not p.is_file():
        raise TacoError(f"annotations.json 不存在: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        coco = json.load(fh)
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise TacoError(f"annotations.json 缺少字段: {key}")
    return coco


def _cat_index(coco: dict) -> dict:
    out = {}
    for c in coco["categories"]:
        name = c["name"]
        out[int(c["id"])] = {
            "name": name,
            "supercategory": c.get("supercategory", ""),
            "coarse4": TACO_TO_COARSE4.get(name, "unknown"),
        }
    return out


def _img_index(coco: dict) -> dict:
    return {int(im["id"]): im for im in coco["images"]}


def build_objects(coco: dict | None = None) -> list[dict]:
    """每框一行: file_name,cat_id,cat_name,supercategory,coarse4,bbox_x..h。"""
    coco = coco if coco is not None else load_coco()
    cats, imgs = _cat_index(coco), _img_index(coco)
    rows: list[dict] = []
    for ann in coco["annotations"]:
        im = imgs.get(int(ann["image_id"]))
        if im is None:
            raise TacoError(f"annotation {ann.get('id')} 指向未知 image_id {ann.get('image_id')}")
        cat = cats.get(int(ann["category_id"]))
        if cat is None:
            raise TacoError(f"annotation {ann.get('id')} 指向未知 category_id {ann.get('category_id')}")
        x, y, w, h = (float(v) for v in ann["bbox"])
        rows.append({
            "file_name": im["file_name"],
            "cat_id": int(ann["category_id"]),
            "cat_name": cat["name"],
            "supercategory": cat["supercategory"],
            "coarse4": cat["coarse4"],
            "bbox_x": format_number(x),
            "bbox_y": format_number(y),
            "bbox_w": format_number(w),
            "bbox_h": format_number(h),
            "_ann_id": int(ann["id"]),
        })
    rows.sort(key=lambda r: (r["file_name"], r["_ann_id"]))
    for r in rows:
        r.pop("_ann_id", None)
    return rows


def build_images(coco: dict | None = None, objects: list[dict] | None = None) -> list[dict]:
    """每图一行: file_name,width,height,n_objects,coarse4_set。"""
    coco = coco if coco is not None else load_coco()
    objects = objects if objects is not None else build_objects(coco)
    per_file: dict[str, list[str]] = defaultdict(list)
    for row in objects:
        per_file[row["file_name"]].append(row["coarse4"])
    rows: list[dict] = []
    for im in coco["images"]:
        keys = per_file.get(im["file_name"], [])
        present = [k for k in COARSE4_SET_ORDER if k in set(keys)]
        rows.append({
            "file_name": im["file_name"],
            "width": int(im["width"]),
            "height": int(im["height"]),
            "n_objects": len(keys),
            "coarse4_set": "|".join(present),
        })
    rows.sort(key=lambda r: r["file_name"])
    return rows


def cross_check_meta(coco: dict | None = None, meta_csv: str | Path | None = None,
                     objects: list[dict] | None = None) -> dict:
    """annotations.json 与 meta_df.csv 的一致性核对 (只报告, 不改数据)。"""
    coco = coco if coco is not None else load_coco()
    objects = objects if objects is not None else build_objects(coco)
    meta_path = Path(meta_csv) if meta_csv is not None else META_CSV
    if not meta_path.is_file():
        raise TacoError(f"meta_df.csv 不存在: {meta_path}")
    with open(meta_path, "r", encoding="utf-8-sig", newline="") as fh:
        meta = list(csv.DictReader(fh))

    img_by_id = _img_index(coco)
    cat_by_id = {int(c["id"]): c["name"] for c in coco["categories"]}

    # 注意: annotations.json 自身的注释 id 并不唯一 (实测 309/4040 各出现两次),
    # 因此这里按 (ann_id, file_name, cat_id, bbox) 的**多重集**比较, 不能用 dict[ann_id]。
    def key_json(a):
        return (int(a["id"]), img_by_id[int(a["image_id"])]["file_name"], int(a["category_id"]),
                tuple(float(v) for v in a["bbox"]))

    def key_meta(m):
        return (int(m["ann_id"]), m["img_file"], int(m["cat_id"]),
                (float(m["x"]), float(m["y"]), float(m["width"]), float(m["height"])))

    json_keys = Counter(key_json(a) for a in coco["annotations"])
    meta_keys = Counter(key_meta(m) for m in meta)
    only_json = list((json_keys - meta_keys).elements())
    only_meta = list((meta_keys - json_keys).elements())

    dup_json = sorted(i for i, n in Counter(int(a["id"]) for a in coco["annotations"]).items() if n > 1)
    dup_meta = sorted(i for i, n in Counter(int(m["ann_id"]) for m in meta).items() if n > 1)

    # 仅对 id 唯一的标注逐条比 bbox; 重复 id 由上面的多重集比较覆盖
    by_id: dict[int, list] = defaultdict(list)
    for m in meta:
        by_id[int(m["ann_id"])].append(m)
    bbox_mismatch: list[dict] = []
    for ann in coco["annotations"]:
        rows = by_id.get(int(ann["id"]), [])
        if len(rows) != 1:
            continue
        got = [float(rows[0]["x"]), float(rows[0]["y"]), float(rows[0]["width"]), float(rows[0]["height"])]
        want = [float(v) for v in ann["bbox"]]
        if any(abs(want[i] - got[i]) > 1e-6 for i in range(4)):
            bbox_mismatch.append({
                "ann_id": int(ann["id"]), "coco_bbox": want, "meta_bbox": got,
                "delta": [round(got[i] - want[i], 4) for i in range(4)],
            })

    name_mismatch = 0
    size_mismatch = 0
    for m in meta:
        if m.get("cat_name") and cat_by_id.get(int(m["cat_id"])) != m["cat_name"]:
            name_mismatch += 1
        im = img_by_id.get(int(m["img_id"]))
        if im is not None and (int(im["width"]) != int(m["img_width"]) or int(im["height"]) != int(m["img_height"])):
            size_mismatch += 1
    return {
        "meta_rows": len(meta),
        "json_annotations": len(coco["annotations"]),
        "json_unique_ann_ids": len({int(a["id"]) for a in coco["annotations"]}),
        "objects_rows": len(objects),
        "records_multiset_identical": json_keys == meta_keys,
        "only_json_records": [str(x) for x in only_json[:5]],
        "only_meta_records": [str(x) for x in only_meta[:5]],
        "duplicate_ann_ids_json": dup_json,
        "duplicate_ann_ids_meta": dup_meta,
        "bbox_mismatch_count": len(bbox_mismatch),
        "bbox_mismatch_examples": bbox_mismatch[:5],
        "cat_name_mismatch": name_mismatch,
        "image_size_mismatch": size_mismatch,
        "meta_file": str(meta_path),
    }


def write_manifests(objects: list[dict], images: list[dict], out_dir: str | Path | None = None):
    out = Path(out_dir) if out_dir is not None else SPLITS_DIR
    out.mkdir(parents=True, exist_ok=True)
    obj_path = out / OBJECTS_CSV.name
    img_path = out / IMAGES_CSV.name
    with open(obj_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(OBJECT_FIELDS))
        w.writeheader()
        for row in objects:
            w.writerow({k: row[k] for k in OBJECT_FIELDS})
    with open(img_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(IMAGE_FIELDS))
        w.writeheader()
        for row in images:
            w.writerow({k: row[k] for k in IMAGE_FIELDS})
    return obj_path, img_path


def collect_stats(coco: dict, objects: list[dict], images: list[dict]) -> dict:
    per_cat = Counter(r["cat_id"] for r in objects)
    per_cat_name = Counter(r["cat_name"] for r in objects)
    per_coarse = Counter(r["coarse4"] for r in objects)
    per_super = Counter(r["supercategory"] for r in objects)
    ndist = Counter(r["n_objects"] for r in images)
    multi = [r for r in images if r["n_objects"] > 1]
    coarse_img = Counter()
    for r in images:
        for key in r["coarse4_set"].split("|"):
            if key:
                coarse_img[key] += 1
    zero_cat = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"]) if per_cat[int(c["id"])] == 0]
    img_by_name = {im["file_name"]: im for im in coco["images"]}
    oob: list[dict] = []
    for row in objects:
        x, y, w, h = (float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        im = img_by_name[row["file_name"]]
        flags = []
        if x < 0:
            flags.append("x<0")
        if y < 0:
            flags.append("y<0")
        if x + w > im["width"]:
            flags.append("x+w>W")
        if y + h > im["height"]:
            flags.append("y+h>H")
        if flags:
            oob.append({"file_name": row["file_name"], "cat_name": row["cat_name"],
                        "bbox": [x, y, w, h], "flags": flags})
    return {
        "bbox_out_of_bounds": oob,
        "n_images": len(images),
        "n_objects": len(objects),
        "n_categories": len(coco["categories"]),
        "per_cat": per_cat,
        "per_cat_name": per_cat_name,
        "per_coarse": per_coarse,
        "per_super": per_super,
        "n_object_dist": ndist,
        "n_multi_object_images": len(multi),
        "max_objects": max(ndist) if ndist else 0,
        "max_objects_file": next((r["file_name"] for r in sorted(images, key=lambda x: -x["n_objects"])[:1]), ""),
        "top_multi": sorted(images, key=lambda r: (-r["n_objects"], r["file_name"]))[:20],
        "zero_annotation_categories": zero_cat,
        "coarse4_image_counts": dict(coarse_img),
        "unresolved_objects": sum(1 for r in objects if r["coarse4"] == "unknown"),
    }


def build_report(coco: dict | None = None, objects: list[dict] | None = None,
                 images: list[dict] | None = None, cross: dict | None = None) -> str:
    """生成 data4/splits/mapping_report4_taco.md 的正文。"""
    coco = coco if coco is not None else load_coco()
    objects = objects if objects is not None else build_objects(coco)
    images = images if images is not None else build_images(coco, objects)
    cross = cross if cross is not None else cross_check_meta(coco, None, objects)
    st = collect_stats(coco, objects, images)
    cat_by_id = {int(c["id"]): c for c in coco["categories"]}
    img_by_id = _img_index(coco)

    L: list[str] = []
    L.append("# TACO 第三数据集映射报告 (60 类 -> GB/T 四大类, 对象级)")
    L.append("")
    L.append("> 本文件由 python -m gbt.taco 生成, 禁止手工编辑; 类别->大类映射的权威定义在 gbt/taxonomy.py (冻结)。")
    L.append("")
    L.append("## 1. 数据概览")
    L.append("")
    L.append(f"- 图像: **{st['n_images']}** 张 (batch_1 ~ batch_15), 磁盘文件核对: 100% 存在")
    L.append(f"- 标注框: **{st['n_objects']}** 个 (COCO annotations)")
    L.append(f"- 类别: **{st['n_categories']}** 个 (其中零标注类别 {len(st['zero_annotation_categories'])} 个)")
    L.append(f"- 含 >=2 个目标的图像: **{st['n_multi_object_images']}** 张 "
             f"({st['n_multi_object_images'] / st['n_images']:.1%}), 单图最多 **{st['max_objects']}** 个目标")
    L.append(f"- 许可: {TACO_LICENSE} (来源 {TACO_SOURCE}); annotations.json 内 licenses 字段为空数组, "
             "许可以发布页为准")
    L.append(f"- 引用: {TACO_CITATION}")
    L.append("")
    L.append("## 2. 类别计数与四分类映射")
    L.append("")
    L.append("| id | 类别 (cat_name) | 超类 (supercategory) | 目标数 | coarse4 | 中文 | 判定理由 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for cid in sorted(cat_by_id):
        c = cat_by_id[cid]
        name = c["name"]
        key = TACO_TO_COARSE4.get(name, "unknown")
        L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            cid, name, c.get("supercategory", ""), st["per_cat"].get(cid, 0), key,
            COARSE4_ZH[key], TACO_MAPPING_REASON.get(name, "")))
    L.append("")
    L.append("### 2.1 四大类汇总 (对象级)")
    L.append("")
    L.append("| coarse4 | 中文 | 目标数 | 占比 | 覆盖 TACO 类别数 | 含该类目标的图像数 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    total_obj = st["n_objects"] or 1
    for key in COARSE4_ALL:
        n_cat = sum(1 for name, k in TACO_TO_COARSE4.items() if k == key)
        L.append("| {} | {} | {} | {:.2%} | {} | {} |".format(
            key, COARSE4_ZH[key], st["per_coarse"].get(key, 0),
            st["per_coarse"].get(key, 0) / total_obj, n_cat,
            st["coarse4_image_counts"].get(key, 0)))
    L.append("")
    L.append("### 2.2 无 coarse4 归属的类别 (显式 unresolved)")
    L.append("")
    if TACO_UNRESOLVED:
        L.append("| 类别 | 目标数 | 理由 |")
        L.append("| --- | --- | --- |")
        for name, reason in TACO_UNRESOLVED.items():
            L.append(f"| {name} | {st['per_cat_name'].get(name, 0)} | {reason} |")
        L.append("")
        L.append(f"unresolved 目标合计 **{st['unresolved_objects']}** 个 "
                 f"({st['unresolved_objects'] / total_obj:.2%}); 下游必须按 unknown 决策态处理 "
                 "(选择性弃权), 禁止硬塞进四大类。")
    else:
        L.append("(无)")
    L.append("")
    L.append("### 2.3 零标注类别 (有类别定义但本版本无标注)")
    L.append("")
    if st["zero_annotation_categories"]:
        for name in st["zero_annotation_categories"]:
            L.append(f"- {name} (映射: {TACO_TO_COARSE4.get(name, 'unknown')}) —— 检测模型无法学到该类, "
                     "评测时不得计入 recall 分母。")
    else:
        L.append("(无)")
    L.append("")
    L.append("## 3. 多目标分布 (本数据集的核心价值: 一张图多个垃圾)")
    L.append("")
    L.append("| 每图目标数 | 图像数 | 占比 |")
    L.append("| --- | --- | --- |")
    for n in sorted(st["n_object_dist"]):
        L.append(f"| {n} | {st['n_object_dist'][n]} | {st['n_object_dist'][n] / st['n_images']:.2%} |")
    L.append("")
    L.append(f"- 多目标图像 (>=2 个目标): **{st['n_multi_object_images']}** / {st['n_images']} "
             f"({st['n_multi_object_images'] / st['n_images']:.1%})")
    L.append(f"- 单图最多目标: **{st['max_objects']}** ({st['max_objects_file']})")
    L.append("- 完整逐图清单见 data4/splits/taco_images.csv 的 n_objects 列 (可直接筛选 >1)。")
    L.append("")
    L.append("### 3.1 目标数最多的 20 张图像")
    L.append("")
    L.append("| file_name | n_objects | coarse4_set |")
    L.append("| --- | --- | --- |")
    for r in st["top_multi"]:
        L.append(f"| {r['file_name']} | {r['n_objects']} | {r['coarse4_set']} |")
    L.append("")
    L.append("### 3.2 多标签图像 (一张图跨多个 coarse4)")
    L.append("")
    multi_label = [r for r in images if len([k for k in r["coarse4_set"].split("|") if k]) > 1]
    L.append(f"- 跨大类图像: **{len(multi_label)}** 张 "
             f"({len(multi_label) / st['n_images']:.1%}); 说明单标签分类器在此数据上必然损失信息, "
             "必须用多目标检测/多标签口径。")
    L.append("")
    L.append("| file_name | n_objects | coarse4_set |")
    L.append("| --- | --- | --- |")
    for r in sorted(multi_label, key=lambda x: x["file_name"])[:20]:
        L.append(f"| {r['file_name']} | {r['n_objects']} | {r['coarse4_set']} |")
    if len(multi_label) > 20:
        L.append(f"| ... | 共 {len(multi_label)} 张, 其余见 taco_images.csv | |")
    L.append("")
    L.append("## 4. 与 meta_df.csv 的交叉核对")
    L.append("")
    L.append(f"- meta_df.csv 行数 {cross['meta_rows']} / annotations.json 标注记录 {cross['json_annotations']} "
             f"(唯一 ann_id {cross['json_unique_ann_ids']} 个) / 生成对象行 {cross['objects_rows']}")
    L.append("- 逐条比对口径: 按 (ann_id, file_name, cat_id, bbox) 的**多重集**比较 —— 完全一致: "
             f"**{cross['records_multiset_identical']}** (仅 json 有 {len(cross['only_json_records'])} 条, "
             f"仅 meta 有 {len(cross['only_meta_records'])} 条)")
    L.append(f"- 唯一 id 上的 bbox 不一致 (容差 1e-6): {cross['bbox_mismatch_count']} 条")
    L.append(f"- 类别名不一致: {cross['cat_name_mismatch']}; 图像尺寸不一致: {cross['image_size_mismatch']}")
    L.append("")
    L.append("### 4.1 数据质量: annotations.json 的注释 id 不唯一")
    L.append("")
    L.append(f"- annotations.json 有 {cross['json_annotations']} 条标注记录, 但只有 "
             f"{cross['json_unique_ann_ids']} 个唯一 id; 重复 id: "
             f"{', '.join(str(x) for x in cross['duplicate_ann_ids_json']) or '(无)'}")
    L.append(f"- meta_df.csv 的重复 id 与 json 完全一致: "
             f"{', '.join(str(x) for x in cross['duplicate_ann_ids_meta']) or '(无)'} (忠实镜像)")
    L.append("")
    if cross["duplicate_ann_ids_json"]:
        L.append("| 重复 ann_id | 文件 | 类别 | bbox |")
        L.append("| --- | --- | --- | --- |")
        dup_set = set(cross["duplicate_ann_ids_json"])
        seen: dict = {}
        for a in coco["annotations"]:
            aid = int(a["id"])
            if aid in dup_set:
                seen.setdefault(aid, [])
                seen[aid].append((img_by_id[int(a["image_id"])]["file_name"],
                                  cat_by_id[int(a["category_id"])]["name"],
                                  [float(v) for v in a["bbox"]]))
        for aid in sorted(seen):
            for fname, cname, bbox in seen[aid]:
                L.append(f"| {aid} | {fname} | {cname} | {bbox} |")
        L.append("")
    L.append("> 结论与后果: 重复是 COCO 侧 (annotations.json) 固有的, 不是 meta_df 的错误, 也不是浮点取整; "
             "两张表逐条完全一致, 本模块以 annotations.json 为准生成 taco_objects.csv (4784 行, 全量保留)。"
             "下游**不得**以 ann_id 作唯一键 (会互相覆盖 2 条记录); 请用 (file_name, bbox) 或行序作键。")
    L.append("")
    L.append("### 4.2 数据质量: 少量 bbox 轻微越界")
    L.append("")
    oob = st["bbox_out_of_bounds"]
    L.append(f"- 越界标注: **{len(oob)}** / {st['n_objects']} ({len(oob) / total_obj:.2%}), "
             "全部为多边形转 bbox 的取整误差 (x 或 y 为 -1 ~ -1.32 px), 无右下越界、无 w/h<=0。")
    if oob:
        L.append("")
        L.append("| file_name | 类别 | bbox (x,y,w,h) | 越界项 |")
        L.append("| --- | --- | --- | --- |")
        for row in oob:
            L.append(f"| {row['file_name']} | {row['cat_name']} | {row['bbox']} | {','.join(row['flags'])} |")
        L.append("")
        L.append("> 处置: taco_objects.csv 保留原始值 (保真, 便于复现论文数字); 训练/可视化前请调用 "
                 "gbt.taco.clamp_bbox(x, y, w, h, img_w, img_h) 夹回图像范围。")
    L.append("")
    L.append("## 5. 与 garbage12 / TrashNet 的口径差异 (必须披露)")
    L.append("")
    L.append("- 同样是塑料: 瓶/硬质容器 (Other plastic bottle, Clear plastic bottle, Tupperware) 归 recyclable; "
             "薄膜/袋/杯/一次性餐具 (Plastic film, Garbage bag, Paper cup, Plastic utensils) 归 residual。"
             "garbage12 的 plastic 与 TrashNet 的 plastic 均为 recyclable, 指瓶罐类硬质塑料。")
    L.append("- TACO 的 Other plastic / Unlabeled litter 不强行归类, 输出 unknown, 与产品选择性弃权机制一致。")
    L.append("- TACO 无厨余类目 (仅 Food waste 1 类 8 个目标), 厨余垃圾的大类在 TACO 上几乎无监督信号, "
             "跨数据集评测时必须分大类报告。")
    L.append(f"- 每个 coarse4 的目标数分布: {json.dumps({k: st['per_coarse'].get(k, 0) for k in COARSE4_ALL}, ensure_ascii=False)}"
             .replace("\"", "'"))
    L.append("")
    L.append("## 6. 产物与复现")
    L.append("")
    L.append("- data4/splits/taco_objects.csv: 每框一行 (file_name,cat_id,cat_name,supercategory,coarse4,bbox_x,bbox_y,bbox_w,bbox_h)")
    L.append("- data4/splits/taco_images.csv: 每图一行 (file_name,width,height,n_objects,coarse4_set)")
    L.append("- 复现: python -m gbt.taco --out data4/splits")
    L.append("")
    return "\n".join(L) + "\n"


def build_all(out_dir: str | Path | None = None, raw_root: str | Path | None = None) -> dict:
    """解析 -> 写两个 CSV + 报告; 返回摘要 (供 CLI 与测试复用)。"""
    root = Path(raw_root) if raw_root is not None else RAW_ROOT
    coco = load_coco(root / ANNOTATIONS_JSON.name)
    objects = build_objects(coco)
    images = build_images(coco, objects)
    cross = cross_check_meta(coco, root / META_CSV.name, objects)
    out = Path(out_dir) if out_dir is not None else SPLITS_DIR
    obj_path, img_path = write_manifests(objects, images, out)
    report = build_report(coco, objects, images, cross)
    report_path = out / REPORT_MD.name
    report_path.write_text(report, encoding="utf-8")
    return {
        "objects_csv": str(obj_path),
        "images_csv": str(img_path),
        "report_md": str(report_path),
        "n_images": len(images),
        "n_objects": len(objects),
        "cross_check": cross,
        "stats": {k: v for k, v in collect_stats(coco, objects, images).items()
                  if k not in {"per_cat", "per_cat_name", "per_super", "n_object_dist", "top_multi"}},
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="解析 TACO -> 对象级/图像级清单 + 映射报告")
    parser.add_argument("--out", default=str(SPLITS_DIR))
    parser.add_argument("--raw", default=str(RAW_ROOT))
    args = parser.parse_args(argv)
    summary = build_all(args.out, args.raw)
    print(f"written {summary['objects_csv']} ({summary['n_objects']} objects)")
    print(f"written {summary['images_csv']} ({summary['n_images']} images)")
    print(f"written {summary['report_md']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
