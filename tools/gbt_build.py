r"""tools/gbt_build.py - 一键（重）建 gbt 三数据集清单与映射报告。

用法
----
    & D:\wood\_venv\gpu\Scripts\python.exe -m tools.gbt_build
    & ... -m tools.gbt_build --check          # 只核对, 不写文件
    & ... -m tools.gbt_build --out data4/splits

产物 (全部在 data4/splits/, 属于 gbt 写域)
------------------------------------------
    samples4.csv            只读核对 (clf4.prepare 拥有, 本工具绝不改写)
    samples_trashnet.csv    TrashNet 70/15/15 分层清单 (seed 0, sha1 分组防泄漏)
    taco_objects.csv        TACO 每框一行
    taco_images.csv         TACO 每图一行
    mapping_report4_taco.md TACO 人读映射报告
    gbt_manifest4.json      三数据集汇总清单 (计数/来源/许可/映射覆盖/摘要)

退出码: 0 成功; 2 校验不通过; 1 未预期异常。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from gbt import garbage12, taco, trashnet
from gbt.taxonomy import COARSE4, coverage_report

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "data4" / "splits"
MANIFEST = SPLITS_DIR / "gbt_manifest4.json"
DATA_SOURCES = SPLITS_DIR / "data_sources4.json"


def _digest(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def build(out_dir: Path, check: bool = False) -> dict:
    """重建全部产物; check=True 时只核对不写。"""
    out_dir = Path(out_dir)

    g12_rows = garbage12.load_rows()
    g12_summary = garbage12.summarize(g12_rows)

    tn_rows = trashnet.build_rows()
    tn_summary = trashnet.summarize(tn_rows)

    coco = taco.load_coco()
    taco_objects = taco.build_objects(coco)
    taco_images = taco.build_images(coco, taco_objects)
    taco_cross = taco.cross_check_meta(coco, None, taco_objects)

    if not check:
        out_dir.mkdir(parents=True, exist_ok=True)
        trashnet.write_csv(tn_rows, out_dir / trashnet.OUT_CSV.name)
        taco.write_manifests(taco_objects, taco_images, out_dir)
        report = taco.build_report(coco, taco_objects, taco_images, taco_cross)
        (out_dir / taco.REPORT_MD.name).write_text(report, encoding="utf-8")

    stats = taco.collect_stats(coco, taco_objects, taco_images)
    manifest = {
        "_readme": "由 tools/gbt_build.py 生成; 三数据集清单汇总, 供后端/训练/论文表格消费。",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "generator": "tools/gbt_build.py",
        "taxonomy": coverage_report(),
        "datasets": {
            "garbage12": {
                "role": "四分类主训练/主评测 (12 细类)",
                "raw_root": "data4/raw/garbage12",
                "manifest": "data4/splits/samples4.csv",
                "owner": "clf4.prepare (只读)",
                "summary": g12_summary,
            },
            "trashnet": {
                "role": "跨域/分布外评测 (6 类材质口径)",
                "raw_root": "data4/raw/trashnet",
                "manifest": "data4/splits/samples_trashnet.csv",
                "split_seed": trashnet.SEED,
                "ratios": list(trashnet.RATIOS),
                "summary": tn_summary,
                "official_split": {
                    "source": "one-indexed-files-notrash_*.txt (随仓发布)",
                    "n_per_split": {"train": 1768, "val": 328, "test": 431},
                    "note": "官方口径 70/13/17; 本仓主清单为统一 70/15/15 (seed 0), 二者可用 file_name 对照。",
                },
            },
            "taco": {
                "role": "多目标/多标签检测评测 (60 类 COCO)",
                "raw_root": "data4/raw/taco",
                "manifest": "data4/splits/taco_objects.csv",
                "image_manifest": "data4/splits/taco_images.csv",
                "report": "data4/splits/mapping_report4_taco.md",
                "summary": {
                    "n_images": stats["n_images"],
                    "n_objects": stats["n_objects"],
                    "n_categories": stats["n_categories"],
                    "n_multi_object_images": stats["n_multi_object_images"],
                    "max_objects": stats["max_objects"],
                    "per_coarse4": {k: stats["per_coarse"].get(k, 0) for k in list(COARSE4) + ["unknown"]},
                    "unresolved_objects": stats["unresolved_objects"],
                    "zero_annotation_categories": stats["zero_annotation_categories"],
                },
                "cross_check_meta_df": taco_cross,
            },
        },
        "products": [
            "data4/splits/samples4.csv",
            "data4/splits/samples_trashnet.csv",
            "data4/splits/taco_objects.csv",
            "data4/splits/taco_images.csv",
            "data4/splits/mapping_report4_taco.md",
            "data4/splits/data_sources4.json",
        ],
    }
    manifest["content_digest"] = _digest(
        out_dir / name for name in (
            "samples4.csv", "samples_trashnet.csv", "taco_objects.csv",
            "taco_images.csv", "mapping_report4_taco.md",
        )
    )
    if not check:
        (out_dir / MANIFEST.name).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify(manifest: dict) -> tuple[list[str], list[str]]:
    """硬校验: 返回 (problems, notes)。

    problems = 必须修的问题 (退出码 2); notes = 已知且已披露的既有问题 (不阻塞)。
    """
    problems: list[str] = []
    notes: list[str] = []
    g12 = manifest["datasets"]["garbage12"]["summary"]
    if g12["n_total"] != 15515:
        problems.append(f"garbage12 样本数 {g12['n_total']} != 15515")
    if g12["cross_split_leakage_groups"]:
        notes.append(
            f"garbage12 既有跨 split 泄漏 {g12['cross_split_leakage_groups']} 组 (clf4.prepare 拥有该文件, "
            "gbt 只读不改; 已写入 mapping_report4.md/data_sources4.json, 评测必须按 sha1 去重或单独披露)")
    tn = manifest["datasets"]["trashnet"]["summary"]
    if tn["n_total"] != 2527:
        problems.append(f"trashnet 样本数 {tn['n_total']} != 2527")
    for split, ratio in tn["ratio_per_split"].items():
        if abs(ratio - {"train": 0.70, "val": 0.15, "test": 0.15}[split]) > 0.01:
            problems.append(f"trashnet {split} 占比 {ratio} 偏离 1%")
    tc = manifest["datasets"]["taco"]
    if tc["summary"]["n_images"] != 1500 or tc["summary"]["n_objects"] != 4784:
        problems.append("taco 计数与 annotations.json 基线不符")
    if not tc["cross_check_meta_df"]["records_multiset_identical"]:
        problems.append("taco: meta_df.csv 与 annotations.json 逐条不一致")
    tx = manifest["taxonomy"]
    for name in ("garbage12", "trashnet", "taco"):
        if any(v < 0 for v in tx[name]["per_coarse4"].values()):
            problems.append(f"taxonomy {name} 覆盖计数异常")
    if tx["taco"]["n_categories"] != 60:
        problems.append(f"taco 映射覆盖 {tx['taco']['n_categories']} 类 != 60")
    return problems, notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="重建 gbt 三数据集清单与映射报告")
    parser.add_argument("--out", default=str(SPLITS_DIR))
    parser.add_argument("--check", action="store_true", help="只核对, 不写文件")
    args = parser.parse_args(argv)

    manifest = build(Path(args.out), check=args.check)
    problems, notes = verify(manifest)
    print(json.dumps({
        "garbage12": manifest["datasets"]["garbage12"]["summary"]["n_total"],
        "trashnet": manifest["datasets"]["trashnet"]["summary"]["n_per_split"],
        "taco": {k: manifest["datasets"]["taco"]["summary"][k]
                 for k in ("n_images", "n_objects", "n_categories", "n_multi_object_images")},
        "products": manifest["products"],
        "manifest": None if args.check else str(Path(args.out) / MANIFEST.name),
        "problems": problems,
        "notes": notes,
    }, ensure_ascii=False, indent=2))
    if problems:
        print("VERIFY FAILED: " + "; ".join(problems))
        return 2
    print("OK")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
