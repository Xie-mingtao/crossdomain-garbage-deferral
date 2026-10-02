"""M01：数据准备（类别对齐 + 固定划分 + mapping_report）。

契约依据：docs\\04 v1.2-frozen §1.1（目录布局）、§1.2（samples.csv 列与校验规则）、
          §1.3（split_manifest.json 字段）。
数据依据：docs\\16 §1（两个数据集的目录与样本数基准）。

产出（全部写入 `--out` 指定目录，默认 `data/splits`）：
    samples.csv           全量样本清单（列顺序固定，UTF-8 无 BOM）
    split_manifest.json   划分定义、计数与哈希
    mapping_report.md     类别对齐报告（含来源、许可回填位、异常记录）

设计要点
--------
- **确定性**：同一输入 + 同一 `--split-seed` 必产出逐字节相同的 samples.csv（除时间戳字段）。
- **不预设数字**：一切计数由实际扫描得出；与 docs\\16 的基准值不一致时记入 mapping_report 的异常栏。
- **划分与训练种子无关**：本文件是全局唯一的数据真相（契约 §1.2 硬规则）。
- **只读输入**：绝不修改 `data/raw/`。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from analysis.lib.runlog import RunLogger

# ---- 契约 §0：统一类别顺序（不得重排）----
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
SPLIT_NAMES = ["src_train", "src_val", "src_test", "tgt_val", "tgt_test", "ood_test"]

# ---- docs\16 §1 的官方基准（用于异常检测，不作为预设输出）----
EXPECTED_TOTAL = {"trashnet": 2527, "realwaste": 4752}
TRASHNET_CLASS_COUNTS = {"glass": 501, "paper": 594, "cardboard": 403,
                         "plastic": 482, "metal": 410, "trash": 137}

# ---- 数据集类名 -> 统一类名（键为归一化后的形式）----
# RealWaste 的 "Miscellaneous Trash" 按开题报告 K1 与 TrashNet 的 trash 对齐（需语义论证）。
REALWASTE_ALIASES = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "miscellaneous trash": "trash",
    "misctrash": "trash",
}
EXCLUDED_CLASSES = ["food organics", "vegetation", "textile trash"]   # -> OOD

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# 源域：main=70% 训练，val=15%，其余 15% 测试。
# 目标域：main=60% **不使用**（目标域不训练），val=20%，其余 20% 测试。
# 见 docs\00 §5.2 / 开题报告 4.2："60/20/20" 指从 RealWaste 划出 60% 作验证、20% 作测试。
# OOD 三类不参与该划分，全部进 ood_test。
SPLIT_RATIOS = {
    "trashnet": {"main": 0.70, "val": 0.15},
    "realwaste": {"main": 0.60, "val": 0.20},
}


@dataclass
class Sample:
    sample_id: str
    dataset_tag: str
    rel_path: str
    class_id: int
    orig_class: str
    file_sha1: str
    width: int
    height: int
    split_name: str = ""


@dataclass
class PrepareResult:
    samples: list[Sample] = field(default_factory=list)
    excluded: dict[str, dict[str, int]] = field(default_factory=dict)   # dataset -> {orig_class: n}
    anomalies: list[str] = field(default_factory=list)
    counts_by_split: dict[str, int] = field(default_factory=dict)
    counts_by_split_class: dict[str, dict[str, int]] = field(default_factory=dict)
    counts_by_dataset: dict[str, int] = field(default_factory=dict)
    split_seed: int = 0
    unused_realwaste: int = 0      # 目标域按 0.60/0.20 划分后剩余、不参与任何实验的样本数


def normalize_class(name: str) -> str:
    """类名归一化：小写、去首尾空白、下划线/连字符转空格、压缩空格。"""
    s = name.strip().lower().replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def resolve_class(dataset_tag: str, orig_class: str) -> int | None:
    """原始类目录名 -> 统一 class_id；被排除的 OOD 类返回 None。"""
    n = normalize_class(orig_class)
    if dataset_tag == "realwaste":
        if n in EXCLUDED_CLASSES:
            return None
        target = REALWASTE_ALIASES.get(n)
        return CLASS_ID[target] if target else None
    return CLASS_ID.get(n)


def sha1_of_file(path: Path, chunk: int = 1 << 20) -> str:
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
    except Exception:                                      # noqa: BLE001
        return -1, -1


def _list_class_dirs(root: Path) -> dict[str, Path]:
    """返回 {原始目录名: 路径}，跳过隐藏目录与非目录项。"""
    out: dict[str, Path] = {}
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            out[child.name] = child
    return out


def scan_dataset(raw_root: Path, dataset_tag: str, anomalies: list[str]) -> tuple[list[Sample], dict[str, int]]:
    """扫描一个数据集目录，返回 (样本列表, 被排除类的计数)。"""
    root = raw_root / dataset_tag
    if not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {root}")

    samples: list[Sample] = []
    excluded: dict[str, int] = defaultdict(int)

    for orig_class, cdir in _list_class_dirs(root).items():
        cid = resolve_class(dataset_tag, orig_class)
        files = [p for p in sorted(cdir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        if cid is None:
            # 被排除的类（RealWaste 的 OOD 三类）：不入 6 类词表，转为 OOD 测试集
            # 契约 §1.2：class_id == -1 ⟺ split_name == "ood_test"
            excluded[orig_class] += len(files)
            for f in files:
                rel = f.relative_to(raw_root).as_posix()
                w, h = _image_size(f)
                samples.append(Sample(
                    sample_id=f"{dataset_tag}/{orig_class}/{f.stem}",
                    dataset_tag=dataset_tag,
                    rel_path=rel,
                    class_id=-1,
                    orig_class=orig_class,
                    file_sha1=sha1_of_file(f),
                    width=w, height=h,
                    split_name="ood_test",
                ))
            continue
        if not files:
            anomalies.append(f"{dataset_tag}/{orig_class}: 目录存在但无图片文件")
        for f in files:
            rel = f.relative_to(raw_root).as_posix()
            w, h = _image_size(f)
            samples.append(Sample(
                sample_id=f"{dataset_tag}/{orig_class}/{f.stem}",
                dataset_tag=dataset_tag,
                rel_path=rel,
                class_id=cid,
                orig_class=orig_class,
                file_sha1=sha1_of_file(f),
                width=w, height=h,
            ))

    # 同名类目录（大小写不同）会造成 sample_id 冲突 -> 提前报错
    seen: dict[str, str] = {}
    for s in samples:
        key = s.sample_id
        if key in seen:
            anomalies.append(f"sample_id 冲突: {key}（{seen[key]} vs {s.rel_path}）")
        seen[key] = s.rel_path
    return samples, dict(excluded)


def assign_splits(samples: list[Sample], seed: int, anomalies: list[str]) -> None:
    """就地写入 split_name：源域 70/15/15；目标域只划 val/test（比例 0.60/0.20，其余不使用）。

    `split_name == "ood_test"` 的样本（被排除类）已在扫描阶段确定，本函数不覆盖它们。
    """
    for tag in ("trashnet", "realwaste"):
        group = [s for s in samples if s.dataset_tag == tag and s.split_name != "ood_test"]
        if not group:
            continue
        main_r = SPLIT_RATIOS[tag]["main"]
        val_r = SPLIT_RATIOS[tag]["val"]
        # 确定性顺序：先按 (class_id, sample_id) 排序，再用 seed 打散
        group.sort(key=lambda s: (s.class_id, s.sample_id))
        idx = _deterministic_permutation(len(group), seed, tag)

        n = len(group)
        # 比例分配：小 n 下"round(val)+round(test) 取余"会把主段挤没
        # （24 个源域样本曾只得到 3 个训练样本），故先给主段留足。
        n_main = int(round(n * main_r))
        n_val = int(round(n * val_r))
        n_test = n - n_main - n_val

        if tag == "realwaste":
            # 目标域不训练：main 段 = 未使用；只保证 val/test 各 >= 1
            n_val = min(max(n_val, 1), max(n - 1, 1))
            n_test = min(max(n_test, 1), max(n - n_val, 1))
        else:
            # 源域三段各至少 1
            n_val = min(max(n_val, 1), max(n - 2, 1))
            n_test = min(max(n_test, 1), max(n - n_val - 1, 1))
            n_main = n - n_val - n_test

        for pos, gi in enumerate(idx):
            s = group[gi]
            if tag == "trashnet":
                if pos < n_main:
                    s.split_name = "src_train"
                elif pos < n_main + n_val:
                    s.split_name = "src_val"
                else:
                    s.split_name = "src_test"
            else:
                if pos < n_val:
                    s.split_name = "tgt_val"
                elif pos < n_val + n_test:
                    s.split_name = "tgt_test"
                # 其余保持为空 = 未使用

    unused = [s for s in samples if not s.split_name]
    for s in unused:
        if s.dataset_tag != "realwaste":
            anomalies.append(f"样本未获得划分: {s.sample_id}")

def _deterministic_permutation(n: int, seed: int, tag: str) -> list[int]:
    """与 numpy 无关的确定性置换（避免依赖 numpy 版本），用 sha1 做 Fisher-Yates。"""
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        h = hashlib.sha1(f"{tag}:{seed}:{i}".encode("ascii")).digest()
        j = int.from_bytes(h[:8], "big") % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def prepare(raw_root: str | Path = "data/raw", out_dir: str | Path = "data/splits",
            split_seed: int = 0, dry_run: bool = False,
            created_at: str | None = None) -> PrepareResult:
    """执行 M01：扫描 -> 对齐 -> 划分 -> 写产物（dry_run 只返回结果不写文件）。"""
    raw = Path(raw_root)
    out = Path(out_dir)
    anomalies: list[str] = []
    res = PrepareResult(split_seed=split_seed)

    for tag in ("trashnet", "realwaste"):
        samples, excluded = scan_dataset(raw, tag, anomalies)
        res.samples.extend(samples)
        if excluded:
            res.excluded[tag] = excluded

    if not res.samples:
        raise ValueError(f"未在 {raw} 下扫描到任何可用样本")

    assign_splits(res.samples, split_seed, anomalies)

    # 计数
    by_split: dict[str, int] = defaultdict(int)
    by_split_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_dataset: dict[str, int] = defaultdict(int)
    for s in res.samples:
        by_dataset[s.dataset_tag] += 1
        if not s.split_name:          # 目标域剩余未使用样本：不入任何 split
            continue
        by_split[s.split_name] += 1
        by_split_class[s.split_name][str(s.class_id)] += 1
    res.counts_by_split = {k: by_split[k] for k in SPLIT_NAMES if k in by_split}
    res.counts_by_split_class = {k: dict(v) for k, v in by_split_class.items()}
    res.counts_by_dataset = dict(by_dataset)
    res.unused_realwaste = sum(1 for s in res.samples
                               if s.dataset_tag == "realwaste" and not s.split_name)
    res.anomalies = anomalies

    # ---- 异常检测：与 docs\16 基准比对 ----
    for tag, expected in EXPECTED_TOTAL.items():
        got = by_dataset.get(tag, 0)
        if got and got != expected:
            anomalies.append(f"{tag} 样本数 {got} 与 docs\\16 基准 {expected} 不一致")

    # 退化情形：某数据集没有任何可映射到 6 类的样本
    for tag in ("trashnet", "realwaste"):
        n_mapped = sum(1 for s in res.samples if s.dataset_tag == tag and s.class_id >= 0)
        if n_mapped == 0:
            anomalies.append(f"{tag} 无可映射到 6 类的样本（类名映射或数据放置可能有误）")

    # OOD 与排除记录必须一致：有被排除类 -> ood_test 必须有样本
    if res.excluded.get("realwaste"):
        n_ood = sum(1 for s in res.samples if s.split_name == "ood_test")
        n_excluded = sum(res.excluded["realwaste"].values())
        if n_ood != n_excluded:
            anomalies.append(f"ood_test 样本数 {n_ood} 与排除类总数 {n_excluded} 不一致")

    if dry_run:
        return res

    out.mkdir(parents=True, exist_ok=True)
    samples_csv = out / "samples.csv"
    _write_samples_csv(samples_csv, res.samples)

    manifest = {
        "schema_version": "1.0.0",
        "created_at": created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "samples_csv_sha1": hashlib.sha1(samples_csv.read_bytes()).hexdigest(),
        "split_ratios": {
            "note": "目标域不参与训练（train=0）；val/test 各 20%，剩余 60% 不使用；"
                    "OOD 三类全部进 ood_test",
            "trashnet": {"train": 0.70, "val": 0.15, "test": 0.15},
            "realwaste": {"train": 0.00, "val": 0.20, "test": 0.20, "unused": 0.60},
        },
        "counts": {
            "by_split": res.counts_by_split,
            "by_split_class": res.counts_by_split_class,
            "by_dataset": res.counts_by_dataset,
            "excluded_classes": res.excluded,
            "unused_realwaste": res.unused_realwaste,
        },
        "split_seed": split_seed,
        "notes": "RealWaste 过滤后实际数量以本文件为准，不预设数字（开题报告 4.2）",
    }
    (out / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_mapping_report(out / "mapping_report.md", res, manifest)
    return res


def _write_samples_csv(path: Path, samples: list[Sample]) -> None:
    """写 samples.csv：只写获得划分的样本（目标域按比例剩余、不参与实验的样本不写入）。"""
    cols = ["sample_id", "dataset_tag", "rel_path", "class_id", "orig_class",
            "split_name", "file_sha1", "width", "height"]
    rows = sorted((s for s in samples if s.split_name),
                  key=lambda s: (SPLIT_NAMES.index(s.split_name), s.sample_id))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for s in rows:
            w.writerow([s.sample_id, s.dataset_tag, s.rel_path, s.class_id, s.orig_class,
                        s.split_name, s.file_sha1, s.width, s.height])


def _write_mapping_report(path: Path, res: PrepareResult, manifest: dict) -> None:
    lines: list[str] = []
    lines.append("# mapping_report —— 类别对齐与划分报告")
    lines.append("")
    lines.append(f"- 生成时间：{manifest['created_at']}")
    lines.append(f"- 划分种子：`split_seed={res.split_seed}`（与训练种子无关）")
    lines.append(f"- 本文件由 `python -m data.prepare` 生成，禁止手工编辑")
    lines.append("")
    lines.append("## 1. 统一类别映射")
    lines.append("")
    lines.append("| 统一标签 | class_id | TrashNet 目录 | RealWaste 目录 | 处理 |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.append("| cardboard | 0 | cardboard | Cardboard | 保留 |")
    lines.append("| glass | 1 | glass | Glass | 保留 |")
    lines.append("| metal | 2 | metal | Metal | 保留 |")
    lines.append("| paper | 3 | paper | Paper | 保留 |")
    lines.append("| plastic | 4 | plastic | Plastic | 保留 |")
    lines.append("| trash | 5 | trash | Miscellaneous Trash | 保留（K1：残余杂项语义对齐，需论文论证） |")
    for c in EXCLUDED_CLASSES:
        lines.append(f"| — | — | 无 | {c.title()} | 移入 OOD 测试集 |")
    lines.append("")
    lines.append("> **K1 声明**：`trash` ↔ `Miscellaneous Trash` 属**类别体系对齐**而非外观对齐，"
                 "作为局限性写入论文（开题报告 K1）。")
    lines.append("")
    lines.append("## 2. 样本计数")
    lines.append("")
    lines.append("| 数据集 | 可用样本数 | docs\\16 基准 | 一致? |")
    lines.append("| --- | --- | --- | --- |")
    for tag, exp in EXPECTED_TOTAL.items():
        got = res.counts_by_dataset.get(tag, 0)
        lines.append(f"| {tag} | {got} | {exp} | {'是' if got == exp else '**否（见异常）**'} |")
    lines.append("")
    lines.append("| 划分 | 样本数 |")
    lines.append("| --- | --- |")
    for name in SPLIT_NAMES:
        lines.append(f"| {name} | {res.counts_by_split.get(name, 0)} |")
    if res.unused_realwaste:
        lines.append(f"| （目标域未使用） | {res.unused_realwaste} |")
    lines.append("")
    lines.append("> **目标域划分说明**：RealWaste 按 0.20/0.20 划出 `tgt_val` / `tgt_test`，"
                 f"剩余 {res.unused_realwaste} 个样本**不参与任何实验**（目标域不训练）；"
                 "OOD 三类全部进入 `ood_test`。")
    lines.append("")
    lines.append("### 被排除的类（OOD 来源）")
    lines.append("")
    if res.excluded:
        lines.append("| 数据集 | 原始类 | 样本数 |")
        lines.append("| --- | --- | --- |")
        for tag, d in res.excluded.items():
            for cls, n in sorted(d.items()):
                lines.append(f"| {tag} | {cls} | {n} |")
    else:
        lines.append("（无）")
    lines.append("")
    lines.append("## 3. 各划分 × 统一类别的样本数")
    lines.append("")
    header = "| 划分 | " + " | ".join(f"{c}({CLASS_ID[c]})" for c in CLASS_NAMES) + " |"
    lines.append(header)
    lines.append("| --- |" + " --- |" * len(CLASS_NAMES))
    for name in SPLIT_NAMES:
        d = res.counts_by_split_class.get(name, {})
        cells = [str(d.get(str(i), 0)) for i in range(len(CLASS_NAMES))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 4. 数据来源与许可（W1 下载后回填，见 docs\\16）")
    lines.append("")
    lines.append("| 数据集 | 来源 URL | DOI | 许可 | 下载日期 |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.append("| RealWaste | https://archive.ics.uci.edu/dataset/908/realwaste | 10.24432/C5SS4G "
                 "| CC BY 4.0（须署名） | （待回填） |")
    lines.append("| TrashNet | https://huggingface.co/datasets/garythung/trashnet | — "
                 "| 仓库 MIT；数据集按 README 引用 | （待回填） |")
    lines.append("")
    lines.append("## 5. 异常与待处理")
    lines.append("")
    if res.anomalies:
        for a in res.anomalies:
            lines.append(f"- ⚠️ {a}")
    else:
        lines.append("- （无）")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_cli_config(args: argparse.Namespace) -> dict:
    """解析 CLI 配置（契约 §6.1：--config 为主，命令行高频项覆盖）。

    返回 {"raw_root", "out_dir", "split_seed"}；配置非法时抛 ValueError，
    调用方映射为退出码 4（配置非法）。
    """
    path = Path(args.config)
    cfg: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"配置文件必须是映射：{path}")
        cfg = raw
    elif str(args.config) not in ("configs/data.yaml", "configs\\data.yaml"):
        raise FileNotFoundError(f"配置文件不存在：{path}")

    section = cfg.get("data", cfg)
    if not isinstance(section, dict):
        raise ValueError(f"配置 data 段必须是映射：{path}")
    unknown = set(section) - {"raw_root", "out_dir", "split_seed"}
    if unknown:
        raise ValueError(f"配置含未知键：{sorted(unknown)}")
    return {
        "raw_root": args.raw_root if args.raw_root is not None else section.get("raw_root", "data/raw"),
        "out_dir": args.out if args.out is not None else section.get("out_dir", "data/splits"),
        "split_seed": args.split_seed if args.split_seed is not None else int(section.get("split_seed", 0)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M01 数据准备：类别对齐 + 固定划分 + mapping_report")
    ap.add_argument("--config", default="configs/data.yaml",
                    help="YAML 配置（契约 C1；默认 configs/data.yaml）")
    ap.add_argument("--raw-root", default=None, help="覆盖配置中的 raw_root")
    ap.add_argument("--out", default=None, help="覆盖配置中的 out_dir")
    ap.add_argument("--split-seed", type=int, default=None, help="覆盖配置中的 split_seed")
    ap.add_argument("--dry-run", action="store_true", help="只扫描与统计，不写任何文件")
    args = ap.parse_args(argv)

    try:
        opts = _resolve_cli_config(args)
    except Exception as exc:                               # noqa: BLE001
        print(f"CONFIG ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    log = RunLogger("data_prepare")
    log.log("stage_start", stage="prepare", dry_run=bool(args.dry_run), **opts)
    try:
        res = prepare(opts["raw_root"], opts["out_dir"], split_seed=opts["split_seed"],
                      dry_run=args.dry_run)
    except Exception as exc:                               # noqa: BLE001
        log.log("stage_failed", level="error", stage="prepare", msg=f"{type(exc).__name__}: {exc}")
        log.close()
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"{'[dry-run] ' if args.dry_run else ''}扫描到 {len(res.samples)} 个可用样本")
    for name in SPLIT_NAMES:
        print(f"  {name:10s} {res.counts_by_split.get(name, 0)}")
    if res.excluded:
        print("被排除（-> OOD 来源）:")
        for tag, d in res.excluded.items():
            for cls, n in sorted(d.items()):
                print(f"  {tag}/{cls}: {n}")
    for a in res.anomalies:
        print(f"  WARN: {a}")
    if not args.dry_run:
        for rel in ("samples.csv", "split_manifest.json", "mapping_report.md"):
            log.log("artifact_written", path=str(Path(opts["out_dir"]) / rel), n=len(res.samples))
        print(f"已写入: {Path(opts['out_dir']) / 'samples.csv'}, split_manifest.json, mapping_report.md")
    log.log("stage_end", stage="prepare", n=len(res.samples), dry_run=bool(args.dry_run))
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
