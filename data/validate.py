"""M02：splits 独立复验（契约 §1.2/§1.3、§6.1 C2；docs\\06 数据纪律）。

设计原则
--------
- **独立重算**：不信任 `split_manifest.json` 的自报计数，全部从 `samples.csv`
  与本机文件重新计算后逐条比对；任何人工破坏必须被拒绝（退出码 2）。
- **只读**：绝不修改 `data/splits/` 与 `data/raw/`。
- **全量报错**：一次运行列出全部失败检查项（code + 细节），而不是遇到第一个就退出，
  便于一次修完。

检查清单
--------
| code | 内容 |
| --- | --- |
| D1 | 产物文件存在且可读（samples.csv / split_manifest.json） |
| D2 | CSV 表头逐字一致、字段类型可解析、无空值 |
| D3 | `sample_id` 全局唯一；`(dataset_tag, rel_path)` 唯一 |
| D4 | `class_id == -1 ⟺ split_name == "ood_test"`；取值域合法；6 个 split 均非空 |
| D5 | 并集规则：源域三个 src split = 全部 trashnet 正类样本；目标域两个 tgt split = 全部 realwaste 正类样本 |
| D6 | 类别映射一致：`resolve_class(dataset_tag, orig_class)` 与 `class_id` 相符；OOD 行原类必须属于被排除三类 |
| D7 | 文件存在；`rel_path` 不越出 raw_root；`file_sha1`（前 16 位）与文件内容一致 |
| D8 | `width`/`height` 与图像实际尺寸一致（可跳过） |
| D9 | manifest 计数与重算完全一致（by_split / by_split_class / excluded_classes / unused_realwaste / by_dataset） |
| D10 | manifest 的 `samples_csv_sha1`、`schema_version`、`split_seed` 合法 |

CLI
---
    python -m data.validate --config configs/data.yaml [--skip-image-check]
退出码：0 = 通过；2 = 校验失败；4 = 配置非法（契约 §6.3）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

from analysis.lib.runlog import RunLogger
from data.prepare import (
    EXCLUDED_CLASSES,
    SPLIT_NAMES,
    normalize_class,
    resolve_class,
    sha1_of_file,
)

CSV_COLUMNS = ["sample_id", "dataset_tag", "rel_path", "class_id", "orig_class",
               "split_name", "file_sha1", "width", "height"]
SRC_SPLITS = ["src_train", "src_val", "src_test"]
TGT_SPLITS = ["tgt_val", "tgt_test"]
OOD_SPLIT = "ood_test"


@dataclass
class CheckResult:
    code: str
    passed: bool
    detail: str = ""


@dataclass
class ValidateReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        head = f"{'PASS' if self.ok else 'FAIL'}  splits 复验（{len(self.checks) - len(self.failed)}/{len(self.checks)} 通过）"
        lines = [head]
        for c in self.checks:
            mark = "OK  " if c.passed else "FAIL"
            lines.append(f"  {mark} {c.code}: {c.detail}")
        return "\n".join(lines)


def _add(rep: ValidateReport, code: str, ok: bool, detail: str = "") -> bool:
    rep.checks.append(CheckResult(code, bool(ok), detail))
    return bool(ok)


def _read_csv(path: Path) -> tuple[list[dict], str | None]:
    """读取 samples.csv；返回 (rows, error)。rows 的数值列已转 int。"""
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                return [], "文件为空"
            if header != CSV_COLUMNS:
                return [], f"表头不符：{header}"
            rows: list[dict] = []
            for lineno, raw in enumerate(reader, start=2):
                if not raw:
                    continue
                if len(raw) != len(CSV_COLUMNS):
                    return [], f"第 {lineno} 行列数={len(raw)}，期望 {len(CSV_COLUMNS)}"
                row = dict(zip(CSV_COLUMNS, (x.strip() for x in raw)))
                if any(row[c] == "" for c in CSV_COLUMNS):
                    return [], f"第 {lineno} 行存在空字段：{row}"
                try:
                    row["class_id"] = int(row["class_id"])
                    row["width"] = int(row["width"])
                    row["height"] = int(row["height"])
                except ValueError as exc:
                    return [], f"第 {lineno} 行数值字段非法：{exc}"
                rows.append(row)
        return rows, None
    except OSError as exc:
        return [], f"读取失败：{exc}"


def validate_splits(splits_dir: str | Path = "data/splits",
                    raw_root: str | Path = "data/raw",
                    check_files: bool = True,
                    check_images: bool = True) -> ValidateReport:
    """执行 D1–D10 全部检查，返回 ValidateReport（不抛异常）。"""
    rep = ValidateReport()
    splits = Path(splits_dir)
    raw = Path(raw_root)
    samples_csv = splits / "samples.csv"
    manifest_path = splits / "split_manifest.json"

    # ---------- D1 文件存在 ----------
    missing = [p.name for p in (samples_csv, manifest_path) if not p.exists()]
    if not _add(rep, "D1", not missing, f"缺少 {missing}" if missing else "samples.csv / split_manifest.json 就位"):
        return rep

    rows, err = _read_csv(samples_csv)
    if err is not None:
        _add(rep, "D2", False, err)
        return rep
    _add(rep, "D2", True, f"{len(rows)} 行，表头与类型合法")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _add(rep, "D1", False, f"split_manifest.json 无法解析：{exc}")
        return rep

    # ---------- D3 唯一性 ----------
    seen_id: dict[str, str] = {}
    seen_path: dict[tuple[str, str], str] = {}
    dup_ids, dup_paths = [], []
    for r in rows:
        if r["sample_id"] in seen_id:
            dup_ids.append(r["sample_id"])
        seen_id[r["sample_id"]] = r["rel_path"]
        key = (r["dataset_tag"], r["rel_path"])
        if key in seen_path:
            dup_paths.append(str(key))
        seen_path[key] = r["sample_id"]
    _add(rep, "D3", not dup_ids and not dup_paths,
         f"重复 sample_id={dup_ids[:5]}；重复 (dataset, rel_path)={dup_paths[:5]}")

    # ---------- D4 取值域与 OOD 等价 ----------
    bad_class = [r["sample_id"] for r in rows if not (-1 <= r["class_id"] <= 5)]
    bad_split = [r["sample_id"] for r in rows if r["split_name"] not in SPLIT_NAMES]
    bad_ood = [r["sample_id"] for r in rows
               if (r["class_id"] == -1) != (r["split_name"] == OOD_SPLIT)]
    present = {r["split_name"] for r in rows}
    empty = [s for s in SPLIT_NAMES if s not in present]
    _add(rep, "D4", not bad_class and not bad_split and not bad_ood and not empty,
         f"class_id 越界={bad_class[:3]}；split 非法={bad_split[:3]}；"
         f"OOD 等价破坏={bad_ood[:3]}；空 split={empty}")

    # ---------- D5 并集规则 ----------
    problems5: list[str] = []
    for r in rows:
        tag, split, cid = r["dataset_tag"], r["split_name"], r["class_id"]
        if tag not in ("trashnet", "realwaste"):
            problems5.append(f"{r['sample_id']}: 未知 dataset_tag={tag}")
            continue
        if cid >= 0:
            allowed = SRC_SPLITS if tag == "trashnet" else TGT_SPLITS
            if split not in allowed:
                problems5.append(f"{r['sample_id']}: {tag} 的正类样本落在 {split}")
        else:
            if tag != "realwaste":
                problems5.append(f"{r['sample_id']}: OOD 样本来自 {tag}")
    n_src = sum(1 for r in rows if r["dataset_tag"] == "trashnet" and r["class_id"] >= 0)
    n_tgt = sum(1 for r in rows if r["dataset_tag"] == "realwaste" and r["class_id"] >= 0)
    n_src_in = sum(1 for r in rows if r["split_name"] in SRC_SPLITS)
    n_tgt_in = sum(1 for r in rows if r["split_name"] in TGT_SPLITS)
    if n_src != n_src_in:
        problems5.append(f"trashnet 正类 {n_src} != 落在 src splits 的 {n_src_in}")
    if n_tgt != n_tgt_in:
        problems5.append(f"realwaste 正类 {n_tgt} != 落在 tgt splits 的 {n_tgt_in}")
    _add(rep, "D5", not problems5, "; ".join(problems5[:5]))

    # ---------- D6 类别映射一致 ----------
    problems6: list[str] = []
    for r in rows:
        expected = resolve_class(r["dataset_tag"], r["orig_class"])
        if r["class_id"] >= 0:
            if expected != r["class_id"]:
                problems6.append(f"{r['sample_id']}: {r['orig_class']} -> {expected} != {r['class_id']}")
        else:
            if expected is not None:
                problems6.append(f"{r['sample_id']}: OOD 行原类 {r['orig_class']} 可映射为 {expected}")
            elif normalize_class(r["orig_class"]) not in EXCLUDED_CLASSES:
                problems6.append(f"{r['sample_id']}: OOD 行原类 {r['orig_class']} 不在被排除清单")
    _add(rep, "D6", not problems6, "; ".join(problems6[:5]))

    # ---------- D7 文件与 hash ----------
    if check_files:
        problems7: list[str] = []
        for r in rows:
            f = raw / r["rel_path"]
            try:
                resolved = f.resolve()
                if raw.resolve() not in resolved.parents and resolved != raw.resolve():
                    problems7.append(f"{r['sample_id']}: rel_path 越出 raw_root")
                    continue
                if not f.is_file():
                    problems7.append(f"{r['sample_id']}: 文件不存在 {f}")
                    continue
                got = sha1_of_file(f)[:16]
                if got != r["file_sha1"]:
                    problems7.append(f"{r['sample_id']}: sha1={got} != 记录 {r['file_sha1']}")
            except OSError as exc:
                problems7.append(f"{r['sample_id']}: {exc}")
        _add(rep, "D7", not problems7, "; ".join(problems7[:5]))
    else:
        _add(rep, "D7", True, "已跳过（--skip-file-check）")

    # ---------- D8 图像尺寸 ----------
    if check_images:
        problems8: list[str] = []
        for r in rows:
            f = raw / r["rel_path"]
            if not f.is_file():
                continue                       # 已由 D7 报告
            try:
                with Image.open(f) as im:
                    w, h = im.size
                if (w, h) != (r["width"], r["height"]):
                    problems8.append(f"{r['sample_id']}: 实际 {(w, h)} != 记录 {(r['width'], r['height'])}")
            except OSError as exc:
                problems8.append(f"{r['sample_id']}: 无法读取图像：{exc}")
        _add(rep, "D8", not problems8, "; ".join(problems8[:5]))
    else:
        _add(rep, "D8", True, "已跳过（--skip-image-check）")

    # ---------- D9 manifest 计数一致 ----------
    problems9: list[str] = []
    counts = manifest.get("counts", {})
    by_split: dict[str, int] = {}
    by_split_class: dict[str, dict[str, int]] = {}
    by_dataset: dict[str, int] = {}
    excluded: dict[str, dict[str, int]] = {}
    for r in rows:
        by_split[r["split_name"]] = by_split.get(r["split_name"], 0) + 1
        by_split_class.setdefault(r["split_name"], {})
        key = str(r["class_id"])
        by_split_class[r["split_name"]][key] = by_split_class[r["split_name"]].get(key, 0) + 1
        by_dataset[r["dataset_tag"]] = by_dataset.get(r["dataset_tag"], 0) + 1
        if r["class_id"] == -1:
            excluded.setdefault(r["dataset_tag"], {})
            orig = r["orig_class"]
            excluded[r["dataset_tag"]][orig] = excluded[r["dataset_tag"]].get(orig, 0) + 1

    if counts.get("by_split") != by_split:
        problems9.append(f"by_split manifest={counts.get('by_split')} 实际={by_split}")
    if counts.get("by_split_class") != by_split_class:
        problems9.append("by_split_class 不一致")
    if counts.get("excluded_classes", {}) != excluded:
        problems9.append(f"excluded_classes manifest={counts.get('excluded_classes')} 实际={excluded}")

    unused = counts.get("unused_realwaste")
    if not isinstance(unused, int) or unused < 0:
        problems9.append(f"unused_realwaste 非法：{unused!r}")
    else:
        expect_real = by_dataset.get("realwaste", 0) + unused
        manifest_real = counts.get("by_dataset", {}).get("realwaste")
        if manifest_real != expect_real:
            problems9.append(f"by_dataset[realwaste]={manifest_real} != CSV {by_dataset.get('realwaste', 0)} + unused {unused}")
        expect_trash = by_dataset.get("trashnet", 0)
        manifest_trash = counts.get("by_dataset", {}).get("trashnet")
        if manifest_trash != expect_trash:
            problems9.append(f"by_dataset[trashnet]={manifest_trash} != CSV {expect_trash}")
    # 目标域未使用样本必须真的存在（否则 60/20/20 的语义被破坏）
    if isinstance(unused, int) and unused == 0 and by_dataset.get("realwaste", 0) > 0:
        problems9.append("unused_realwaste=0：目标域应保留 60% 未使用样本")
    _add(rep, "D9", not problems9, "; ".join(problems9[:5]))

    # ---------- D10 manifest 元信息 ----------
    problems10: list[str] = []
    recomputed = hashlib.sha1(samples_csv.read_bytes()).hexdigest()
    if manifest.get("samples_csv_sha1") != recomputed:
        problems10.append(f"samples_csv_sha1={manifest.get('samples_csv_sha1')} != {recomputed}")
    if manifest.get("schema_version") != "1.0.0":
        problems10.append(f"schema_version={manifest.get('schema_version')!r}")
    if not isinstance(manifest.get("split_seed"), int):
        problems10.append(f"split_seed={manifest.get('split_seed')!r}")
    _add(rep, "D10", not problems10, "; ".join(problems10[:3]))

    return rep


def _resolve_cli(args: argparse.Namespace) -> dict:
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
        raise ValueError("配置 data 段必须是映射")
    unknown = set(section) - {"raw_root", "out_dir", "split_seed"}
    if unknown:
        raise ValueError(f"配置含未知键：{sorted(unknown)}")
    return {
        "raw_root": args.raw_root if args.raw_root is not None else section.get("raw_root", "data/raw"),
        "splits_dir": args.splits_dir if args.splits_dir is not None else section.get("out_dir", "data/splits"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M02 splits 独立复验（契约 §1.2）")
    ap.add_argument("--config", default="configs/data.yaml", help="YAML 配置（默认 configs/data.yaml）")
    ap.add_argument("--raw-root", default=None, help="覆盖配置中的 raw_root")
    ap.add_argument("--splits-dir", default=None, help="覆盖配置中的 out_dir")
    ap.add_argument("--skip-file-check", action="store_true", help="跳过 D7（文件与 sha1）")
    ap.add_argument("--skip-image-check", action="store_true", help="跳过 D8（图像尺寸）")
    ap.add_argument("--dry-run", action="store_true", help="只校验，不写日志文件")
    args = ap.parse_args(argv)

    try:
        opts = _resolve_cli(args)
    except Exception as exc:                               # noqa: BLE001
        print(f"CONFIG ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    log = None if args.dry_run else RunLogger("data_validate")
    if log:
        log.log("stage_start", stage="data_validate", **opts)

    rep = validate_splits(opts["splits_dir"], opts["raw_root"],
                          check_files=not args.skip_file_check,
                          check_images=not args.skip_image_check)
    print(rep.summary())

    if log:
        if rep.ok:
            log.log("validate_passed", stage="data_validate", n_checks=len(rep.checks))
        else:
            log.log("validate_failed", level="error", stage="data_validate",
                    assertions=[c.code for c in rep.failed],
                    msg="; ".join(f"{c.code}: {c.detail}" for c in rep.failed))
        log.close()
    return 0 if rep.ok else 2


if __name__ == "__main__":
    sys.exit(main())
