"""clf4.prepare - Kaggle 12 类垃圾数据集 -> GB/T 四大类分层划分（M01 四分类分支）。

与 `data/prepare.py`（冻结主线）**完全独立**：
- 输入 `data4/raw/garbage12/<12 细类>/`，输出 `data4/splits/`；
- 细类 -> 大类映射见 `clf4.mapping`（冻结）；
- 划分：按**细类**分层，70/15/15，`split_seed` 固定 0，五个模型共用同一 test 集。

产物（入 git）
--------------
- ``data4/splits/samples4.csv``      每图一行（含 split）
- ``data4/splits/split_manifest4.json`` 计数/比例/摘要
- ``data4/splits/mapping_report4.md`` 人读报告（含覆盖缺口与异常）

退出码：0 成功；2 输入非法（缺目录/无图/映射不全）；1 未预期异常。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from clf4.mapping import (
    CATEGORY_KEYS, CATEGORY_ZH, FINE_CLASSES, FINE_CLASS_ZH, FINE_TO_CATEGORY,
    UNCOVERED_NOTES, assert_mapping_complete, normalize_fine,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_HEADER = ("sample_id", "dataset", "fine_class", "class_id", "category_id", "orig_class",
              "rel_path", "file_sha1", "width", "height", "split", "split_seed")
SPLIT_SEED_DEFAULT = 0
RATIOS = (0.70, 0.15, 0.15)
DATASET_TAG = "garbage12"


class Prepare4Error(RuntimeError):
    """输入非法（CLI 退出码 2）。"""


@dataclass
class Sample4:
    sample_id: str
    dataset: str
    fine_class: str
    class_id: int
    category_id: int
    orig_class: str
    rel_path: str
    file_sha1: str
    width: int
    height: int
    split: str = ""
    split_seed: int = SPLIT_SEED_DEFAULT


@dataclass
class Prepare4Result:
    raw_root: Path
    out_dir: Path
    samples: list
    per_fine: dict
    per_category: dict
    duplicates: list
    anomalies: list
    seed: int


def sha1_of_file(path: Path, chunk: int = 1 << 20) -> str:
    """与 `data/prepare.py` 同口径：sha1 前 16 位十六进制。"""
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def _image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:                                              # noqa: BLE001
        return -1, -1


def _list_class_dirs(root: Path) -> dict:
    out = {}
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            out[child.name] = child
    return out


def scan_dataset(raw_root: Path, anomalies: list) -> tuple[list, dict]:
    """扫描 ``raw_root`` 下的 12 个类目录；返回 (样本, 各类计数)。"""
    root = Path(raw_root)
    if not root.is_dir():
        raise Prepare4Error(f"数据集目录不存在：{root}")

    dirs = _list_class_dirs(root)
    if not dirs:
        raise Prepare4Error(f"数据集目录为空：{root}")

    known = {normalize_fine(k): k for k in FINE_CLASSES}
    samples: list = []
    per_fine: dict = defaultdict(int)
    for orig_class, cdir in dirs.items():
        key = normalize_fine(orig_class)
        if key not in known:
            anomalies.append(f"未知类别目录被跳过：{orig_class}/")
            continue
        fine = known[key]
        cid = FINE_CLASSES.index(fine)
        cat = FINE_TO_CATEGORY[fine]
        files = [p for p in sorted(cdir.rglob("*"))
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if not files:
            anomalies.append(f"类别目录无图片：{orig_class}/")
            continue
        for p in files:
            rel = p.relative_to(root).as_posix()
            sid = f"{DATASET_TAG}:{fine}:{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:10]}"
            w, h = _image_size(p)
            if w < 0:
                anomalies.append(f"无法解码（计入但需复核）：{rel}")
            samples.append(Sample4(
                sample_id=sid, dataset=DATASET_TAG, fine_class=fine, class_id=cid,
                category_id=cat, orig_class=orig_class, rel_path=rel,
                file_sha1=sha1_of_file(p), width=w, height=h,
                split_seed=SPLIT_SEED_DEFAULT))
        per_fine[fine] = len(files)
    if not samples:
        raise Prepare4Error(f"未扫描到任何图片：{root}")
    return samples, dict(per_fine)


def detect_duplicate_content(samples: Iterable) -> list:
    """按 file_sha1 找重复组（>=2），并标记是否跨类。"""
    groups: dict = defaultdict(list)
    for s in samples:
        groups[s.file_sha1].append(s)
    out = []
    for sha, items in groups.items():
        if len(items) < 2:
            continue
        out.append({
            "file_sha1": sha,
            "sample_ids": sorted(x.sample_id for x in items),
            "fine_classes": sorted({x.fine_class for x in items}),
            "cross_class": len({x.fine_class for x in items}) > 1,
        })
    return sorted(out, key=lambda d: d["file_sha1"])


def _deterministic_permutation(n: int, seed: int, tag: str) -> list:
    """sha1 排序的确定性置换（不依赖 numpy，与主线口径一致）。"""
    order = sorted(range(n), key=lambda i: hashlib.sha1(f"{seed}|{tag}|{i}".encode()).hexdigest())
    return order


def assign_splits(samples: list, seed: int = SPLIT_SEED_DEFAULT) -> dict:
    """按细类分层 70/15/15；就地写入 ``sample.split`` 并返回每类计数。

    2026-10-05 修复（D-16）：**同内容图片（file_sha1 相同）必须整体落进同一个 split**。
    原实现按"样本"独立分配，实测有 6 组同 sha1 的图片被拆到 train/test（跨 split 泄漏，
    使测试集污染）。现改为按 sha1 分组后再分配：组是不可分割的最小单元，组内所有样本
    取同一 split，因此 ``split_leakage()`` 恒为空。

    分层口径不变：仍按细类分层，组按最小 sample_id 的确定性置换排序，按累计样本数
    切 70/15/15；跨类的重复组（异常）归入其首个样本的细类参与分层。
    """
    groups: dict = {}
    order_keys: list = []
    for s in sorted(samples, key=lambda x: x.sample_id):
        g = groups.get(s.file_sha1)
        if g is None:
            groups[s.file_sha1] = {"fine": s.fine_class, "members": [s]}
            order_keys.append(s.file_sha1)
        else:
            g["members"].append(s)
    by_class: dict = defaultdict(list)
    for sha in order_keys:
        by_class[groups[sha]["fine"]].append(sha)
    per_split: dict = defaultdict(int)
    for fine in sorted(by_class):
        shas = by_class[fine]
        order = _deterministic_permutation(len(shas), seed, f"garbage12:{fine}")
        n = sum(len(groups[shas[i]]["members"]) for i in range(len(shas)))
        n_test = int(round(RATIOS[2] * n))
        n_val = int(round(RATIOS[1] * n))
        if n >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        if n_val + n_test > n:
            n_val, n_test = max(0, n - n_test), min(n_test, n)
        train_end = n - n_val - n_test
        val_end = n - n_test
        acc = 0
        for rank in order:
            members = groups[shas[rank]]["members"]
            if acc < train_end:
                split = "train"
            elif acc < val_end:
                split = "val"
            else:
                split = "test"
            for m in members:
                m.split = split
                per_split[split] += 1
            acc += len(members)
    return dict(per_split)


def split_leakage(samples: Iterable) -> dict:
    """按 file_sha1 检查跨 split 泄漏（同一图片出现在两个 split）。"""
    by_sha: dict = defaultdict(set)
    for s in samples:
        by_sha[s.file_sha1].add(s.split)
    leaks = {sha: sorted(v) for sha, v in by_sha.items() if len(v) > 1}
    return leaks


def write_samples_csv(path: Path, samples: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(CSV_HEADER)]
    for s in sorted(samples, key=lambda x: (x.split, x.fine_class, x.sample_id)):
        d = asdict(s)
        lines.append(",".join(str(d[c]) for c in CSV_HEADER))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_data_sources(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                                        # noqa: BLE001
        raise Prepare4Error(f"data_sources4.json 无法解析：{exc}") from exc


def build_manifest(res: Prepare4Result, per_split: dict, leaks: dict) -> dict:
    total = len(res.samples)
    manifest = {
        "dataset": DATASET_TAG,
        "raw_root": str(res.raw_root),
        "split_seed": res.seed,
        "ratios": {"train": RATIOS[0], "val": RATIOS[1], "test": RATIOS[2]},
        "n_total": total,
        "n_per_split": dict(per_split),
        "n_per_fine_class": {k: res.per_fine.get(k, 0) for k in FINE_CLASSES},
        "n_per_category": {k: res.per_category.get(k, 0) for k in CATEGORY_KEYS},
        "duplicate_groups": len(res.duplicates),
        "duplicate_cross_class": sum(1 for d in res.duplicates if d["cross_class"]),
        "cross_split_leakage_groups": len(leaks),
        "anomalies": list(res.anomalies),
    }
    h = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    manifest["content_digest"] = h.hexdigest()
    manifest["note"] = ("五个对比模型共用本 test 集；split_seed 固定 0，改动会使 T8-T10 失效。")
    return manifest


def _fmt_counts(d: dict, zh: dict | None = None) -> str:
    lines = []
    for k in sorted(d):
        label = f"{k} / {zh[k]}" if zh and k in zh else k
        lines.append(f"| {label} | {d[k]} |")
    return "\n".join(lines)


def write_mapping_report(path: Path, res: Prepare4Result, manifest: dict,
                         sources, leaks: dict) -> None:
    per_split = manifest["n_per_split"]
    total = manifest["n_total"]
    pct = {k: (100.0 * v / total if total else 0.0) for k, v in per_split.items()}
    src = sources or {}
    src_block = src.get("dataset_zh") or "**未填写 `data4/splits/data_sources4.json`——来源/许可/引用缺失，必须补齐后方可写进论文**"
    lines = [
        "# 四分类数据集映射与划分报告（`clf4` 分支）",
        "",
        f"> 本文件由 `python -m clf4.prepare` 生成，**禁止手工编辑**；来源与许可见 "
        f"`data4/splits/data_sources4.json`（人工维护，prepare 只读）。",
        "",
        "## 1. 数据集来源",
        "",
        f"- 数据集：{src_block}",
        f"- 原始根目录：`{res.raw_root}`",
        f"- 许可：{src.get('license_zh', '未填写')}",
        f"- 引用：{src.get('citation', '未填写')}",
        f"- 下载日期：{src.get('download_date', '未填写')}",
        "",
        "## 2. 大类依据：GB/T 19095-2019《生活垃圾分类标志》",
        "",
        "| 大类（key） | 中文 | 本数据集覆盖的子类 |",
        "| --- | --- | --- |",
    ]
    for key in CATEGORY_KEYS:
        covered = [f for f in FINE_CLASSES if FINE_TO_CATEGORY[f] == CATEGORY_KEYS.index(key)]
        lines.append(f"| {key} | {CATEGORY_ZH[key]} | {', '.join(covered)} |")
    lines += ["", "### 2.1 覆盖缺口（论文与界面必须如实声明）", ""]
    for key in CATEGORY_KEYS:
        lines.append(f"- **{CATEGORY_ZH[key]}**：{UNCOVERED_NOTES[key]}")
    lines += [
        "",
        "## 3. 计数（12 细类）",
        "",
        "| 细类（key） | 中文 | 样本数 |",
        "| --- | --- | --- |",
    ]
    for fine in FINE_CLASSES:
        lines.append(f"| {fine} | {FINE_CLASS_ZH[fine]} | {manifest['n_per_fine_class'][fine]} |")
    lines += ["", "## 4. 计数（4 大类）", "", "| 大类 | 中文 | 样本数 |", "| --- | --- | --- |"]
    for key in CATEGORY_KEYS:
        lines.append(f"| {key} | {CATEGORY_ZH[key]} | {manifest['n_per_category'][key]} |")
    lines += [
        "",
        "## 5. 划分",
        "",
        f"- seed={res.seed}（固定；五个模型共用同一 test 集）",
        f"- 比例目标：train {RATIOS[0]:.2f} / val {RATIOS[1]:.2f} / test {RATIOS[2]:.2f}",
        "",
        "| split | 样本数 | 占比 |",
        "| --- | --- | --- |",
    ]
    for split in ("train", "val", "test"):
        lines.append(f"| {split} | {per_split.get(split, 0)} | {pct.get(split, 0.0):.2f}% |")
    lines.append(f"| **合计** | **{total}** | 100.00% |")
    lines += [
        "",
        "## 6. 数据质量",
        "",
        f"- 内容重复组（sha1 相同）：**{len(res.duplicates)}** 组，其中跨类 "
        f"**{manifest['duplicate_cross_class']}** 组。",
        f"- 跨 split 泄漏组：**{len(leaks)}**（必须为 0；不为 0 应停下排查）。",
    ]
    if res.duplicates:
        lines += ["", "| file_sha1 | 涉及样本 | 细类 | 跨类 |", "| --- | --- | --- | --- |"]
        for d in res.duplicates[:50]:
            lines.append(f"| {d['file_sha1']} | {', '.join(d['sample_ids'])} | "
                         f"{', '.join(d['fine_classes'])} | {'Y' if d['cross_class'] else 'N'} |")
        if len(res.duplicates) > 50:
            lines.append(f"| … | 其余 {len(res.duplicates) - 50} 组见 manifest | | |")
        lines.append("")
        lines.append("> 处置决策见 `data_sources4.json` 的 `data_quality`；本报告只报告不修改。")
    lines += ["", "## 7. 异常", ""]
    if res.anomalies:
        lines += [f"- {a}" for a in res.anomalies]
    else:
        lines.append("- 无")
    lines += ["", "## 8. 摘要", "", "```json",
              json.dumps({k: manifest[k] for k in ("n_total", "n_per_split", "content_digest")},
                         ensure_ascii=False, indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def prepare(raw_root: str | Path = "data4/raw/garbage12",
            out_dir: str | Path = "data4/splits",
            seed: int = SPLIT_SEED_DEFAULT) -> Prepare4Result:
    assert_mapping_complete()
    raw_root, out_dir = Path(raw_root), Path(out_dir)
    anomalies: list = []
    samples, per_fine = scan_dataset(raw_root, anomalies)

    duplicates = detect_duplicate_content(samples)
    if any(d["cross_class"] for d in duplicates):
        anomalies.append(f"检出跨类内容重复 {sum(1 for d in duplicates if d['cross_class'])} 组"
                         "（极可能是数据集固有噪声，见报告 §6）")

    assign_splits(samples, seed=seed)
    leaks = split_leakage(samples)
    if leaks:
        anomalies.append(f"**跨 split 泄漏 {len(leaks)} 组——划分不可用，必须排查**")

    per_category: dict = defaultdict(int)
    for s in samples:
        per_category[CATEGORY_KEYS[s.category_id]] += 1

    res = Prepare4Result(raw_root=raw_root, out_dir=out_dir, samples=samples,
                         per_fine=per_fine, per_category=dict(per_category),
                         duplicates=duplicates, anomalies=anomalies, seed=seed)
    manifest = build_manifest(res, _count_splits(samples), leaks)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_samples_csv(out_dir / "samples4.csv", samples)
    (out_dir / "split_manifest4.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sources = _load_data_sources(out_dir / "data_sources4.json")
    if sources is None:
        anomalies.append("缺少 data4/splits/data_sources4.json：报告来源/许可/引用将显式标记缺失")
        res.anomalies = anomalies
        manifest["anomalies"] = list(anomalies)
        (out_dir / "split_manifest4.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_mapping_report(out_dir / "mapping_report4.md", res, manifest, sources, leaks)
    return res


def _count_splits(samples: Iterable) -> dict:
    out: dict = defaultdict(int)
    for s in samples:
        out[s.split] += 1
    return dict(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="clf4 数据划分（GB/T 四分类）")
    ap.add_argument("--raw", default="data4/raw/garbage12")
    ap.add_argument("--out", default="data4/splits")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED_DEFAULT)
    args = ap.parse_args(argv)
    try:
        res = prepare(args.raw, args.out, seed=args.seed)
    except Prepare4Error as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    counts = _count_splits(res.samples)
    print(f"[clf4.prepare] 样本 {len(res.samples)}：train={counts.get('train',0)} "
          f"val={counts.get('val',0)} test={counts.get('test',0)}；"
          f"重复组 {len(res.duplicates)}；异常 {len(res.anomalies)}")
    print(f"[clf4.prepare] 产物：{args.out}/samples4.csv, split_manifest4.json, mapping_report4.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
