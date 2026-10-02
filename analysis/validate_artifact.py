"""M05：产物契约校验器（library + CLI）。

契约依据：docs\\04 v1.1-frozen §2（.npz 主产物契约）与 §2.6（V1–V11 断言）。

设计要点
--------
- **只读**：绝不修改被校验的产物；失败产物由 CLI 移到隔离区。
- 返回结构化的 `ValidationReport`，逐条给出 `code / passed / skipped / detail`，
  便于 Codex 逐条验收，而不是只看一个布尔值。
- V10 需要 `samples.csv` 才能全量比对；未提供时记 **SKIP**（不得静默通过）。

CLI
---
    python -m analysis.validate_artifact --run-id <id> [--samples-csv ...] [--quarantine] [--strict]
退出码：0 = 通过；2 = 校验失败（契约 §6.3）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.lib.probs import mutual_information, predictive_entropy, to_probs

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SCHEMA_VERSION = "1.0.0"
SPLIT_NAMES = ["src_train", "src_val", "src_test", "tgt_val", "tgt_test", "ood_test"]
M_BY_METHOD = {"msp": 1, "mcd": 1, "ens": 3}
PROB_TOL = 1e-5

REQUIRED_ARRAYS = (
    "logits", "labels", "split_id", "member_id", "class_names",
    "dataset_tag", "seed", "schema_version", "config_hash", "method",
)
REQUIRED_META = (
    "meta_run_id", "meta_created_at", "meta_code_commit", "meta_backbone", "meta_weights",
    "meta_input_size", "meta_source_dataset", "meta_eval_n", "meta_data_manifest_sha256",
    "meta_mcd_samples", "meta_ens_members", "meta_ens_diversity", "meta_preprocess",
    "meta_temperature_fit_split", "meta_notes",
)
OPTIONAL_ARRAYS = ("sample_ids", "member_seeds", "val_temperature", "probs_mean")
MCD_ARRAYS = ("mcd_probs_all", "mcd_T", "predictive_entropy", "mutual_information")

RUNS_DIR = Path("artifacts/runs")
QUARANTINE_DIR = Path("artifacts/_quarantine")


@dataclass
class AssertionResult:
    code: str
    passed: bool
    detail: str = ""
    skipped: bool = False


@dataclass
class ValidationReport:
    path: str
    assertions: list[AssertionResult] = field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [a.code for a in self.assertions if not a.passed and not a.skipped]

    @property
    def skipped(self) -> list[str]:
        return [a.code for a in self.assertions if a.skipped]

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        total = len(self.assertions)
        n_fail = len(self.failed)
        head = f"{'PASS' if self.ok else 'FAIL'}  {self.path}  ({total - n_fail}/{total} 通过"
        if self.skipped:
            head += f"，跳过 {len(self.skipped)}: {','.join(self.skipped)}"
        head += ")"
        lines = [head]
        for a in self.assertions:
            if a.skipped:
                lines.append(f"  SKIP {a.code}: {a.detail}")
            elif not a.passed:
                lines.append(f"  FAIL {a.code}: {a.detail}")
        return "\n".join(lines)


def _scalar_str(arr) -> str:
    a = np.asarray(arr)
    if a.ndim == 0:
        return str(a.item())
    if a.size == 1:
        return str(a.reshape(-1)[0])
    return str(a)


def content_digest(npz_path: str | Path) -> str:
    """契约 §2.6 内容摘要：按键名排序，对 dtype.str+shape+sha256(bytes) 整体再取 sha256。"""
    h = hashlib.sha256()
    with np.load(npz_path, allow_pickle=False) as data:
        for key in sorted(data.files):
            arr = data[key]
            h.update(key.encode("utf-8"))
            h.update(arr.dtype.str.encode("ascii"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(hashlib.sha256(np.ascontiguousarray(arr).tobytes()).digest())
    return h.hexdigest()


def load_samples_csv(path: str | Path) -> dict[int, list[str]]:
    """返回 {split_id: [sample_id, ...]}，保持 CSV 中出现顺序。"""
    index = {name: i for i, name in enumerate(SPLIT_NAMES)}
    out: dict[int, list[str]] = {i: [] for i in range(len(SPLIT_NAMES))}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = index.get(str(row.get("split_name", "")).strip())
            if sid is None:
                continue
            out[sid].append(str(row["sample_id"]).strip())
    return out


def validate_artifact(npz_path: str | Path, samples_csv: str | Path | None = None,
                      sidecar_json: str | Path | None = None) -> ValidationReport:
    """按契约 V1–V11 校验一个 `.npz` 产物；返回 ValidationReport（不抛异常）。"""
    path = Path(npz_path)
    rep = ValidationReport(path=str(path))
    add = rep.assertions.append

    if not path.exists():
        add(AssertionResult("V0", False, f"文件不存在: {path}"))
        return rep
    side = Path(sidecar_json) if sidecar_json else path.with_suffix(".json")

    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:                                   # noqa: BLE001
        add(AssertionResult("V0", False, f"无法读取 npz: {type(exc).__name__}: {exc}"))
        return rep

    with data:
        keys = set(data.files)

        # ---------- V1 键齐全且无未知键 ----------
        allowed = set(REQUIRED_ARRAYS) | set(REQUIRED_META) | set(OPTIONAL_ARRAYS) | set(MCD_ARRAYS)
        missing = sorted((set(REQUIRED_ARRAYS) | set(REQUIRED_META)) - keys)
        unknown = sorted(keys - allowed)
        add(AssertionResult("V1", not missing and not unknown,
                            f"缺少键={missing} 未知键={unknown}"))
        if missing:
            return rep

        logits = np.asarray(data["logits"])
        labels = np.asarray(data["labels"])
        split_id = np.asarray(data["split_id"])
        member_id = np.asarray(data["member_id"])
        class_names = [str(x) for x in np.asarray(data["class_names"]).reshape(-1)]
        method = _scalar_str(data["method"])

        # ---------- V2 形状 ----------
        parts, ok2 = [], logits.ndim == 3
        if ok2:
            M, N, C = logits.shape
            parts.append(f"logits=({M},{N},{C})")
            ok2 = (C == 6 and labels.shape == (N,) and split_id.shape == (N,)
                   and member_id.shape == (M,) and M == member_id.size)
            meta_n = int(np.asarray(data["meta_eval_n"]).reshape(-1)[0])
            parts.append(f"meta_eval_n={meta_n}")
            ok2 = ok2 and N == meta_n
        else:
            parts.append(f"logits.ndim={logits.ndim}（期望 3）")
        add(AssertionResult("V2", bool(ok2), " ".join(parts)))

        # ---------- V3 标签与 split 一一对应 ----------
        lab = labels.astype(np.int64).reshape(-1)
        sid = split_id.astype(np.int64).reshape(-1)
        in_range = bool(np.all((lab >= -1) & (lab <= 5)))
        sid_range = bool(np.all((sid >= 0) & (sid <= 5)))
        ood_ok = bool(np.array_equal(lab == -1, sid == 5))
        nonneg_ok = bool(np.array_equal(lab >= 0, sid != 5))
        add(AssertionResult("V3", in_range and sid_range and ood_ok and nonneg_ok,
                            f"labels⊆[-1,5]={in_range} split⊆[0,5]={sid_range} "
                            f"(label==-1)⟺(split==5)={ood_ok} (label>=0)⟺(split!=5)={nonneg_ok}"))

        # ---------- V4 类别顺序逐字相同 ----------
        add(AssertionResult("V4", class_names == CLASS_NAMES, f"实际={class_names}"))

        # ---------- V5 method 与成员数匹配 ----------
        expect_M = M_BY_METHOD.get(method)
        ok5 = expect_M is not None and logits.shape[0] == expect_M
        add(AssertionResult("V5", bool(ok5),
                            f"method={method!r} 期望 M={expect_M} 实际 M={logits.shape[0]}"))

        # ---------- V6 温度必须在分析层施加（契约 P1 的机器可检形式）----------
        tfs = _scalar_str(data["meta_temperature_fit_split"])
        add(AssertionResult("V6", tfs == "none",
                            f"meta_temperature_fit_split={tfs!r}（契约要求 'none'）"))

        # ---------- V7 数值健全 + 概率归一 ----------
        finite = bool(np.all(np.isfinite(logits)))
        if finite and logits.ndim == 3:
            probs = to_probs(logits)
            dev = float(np.max(np.abs(probs.sum(axis=-1) - 1.0)))
        else:
            probs, dev = None, float("nan")
        add(AssertionResult("V7", finite and dev < PROB_TOL,
                            f"finite={finite} 概率行和最大偏差={dev:.3e}（tol {PROB_TOL:g}）"))

        # ---------- V8 probs_mean 缓存一致性 ----------
        if "probs_mean" in keys:
            pm = np.asarray(data["probs_mean"])
            ref = probs.mean(axis=0) if probs is not None else None
            d8 = float(np.max(np.abs(pm - ref))) if (ref is not None and pm.shape == ref.shape) else float("inf")
            add(AssertionResult("V8", d8 < PROB_TOL,
                                f"与 to_probs(logits).mean(0) 最大偏差={d8:.3e}"))
        else:
            add(AssertionResult("V8", True, "无 probs_mean，跳过", skipped=True))

        # ---------- V9 mcd 专属字段 ----------
        if method == "mcd":
            problems: list[str] = [f"缺少 {k}" for k in MCD_ARRAYS if k not in keys]
            detail9 = ""
            if not problems:
                allp = np.asarray(data["mcd_probs_all"])
                mcd_T = int(np.asarray(data["mcd_T"]).reshape(-1)[0])
                meta_T = int(np.asarray(data["meta_mcd_samples"]).reshape(-1)[0])
                if allp.ndim != 3 or allp.shape[1:] != (logits.shape[1], logits.shape[2]):
                    problems.append(f"mcd_probs_all.shape={allp.shape}")
                if mcd_T != meta_T:
                    problems.append(f"mcd_T={mcd_T} != meta_mcd_samples={meta_T}")
                if not problems:
                    pe_ref = predictive_entropy(allp.mean(axis=0))
                    mi_ref = mutual_information(allp)
                    d_pe = float(np.max(np.abs(np.asarray(data["predictive_entropy"]) - pe_ref)))
                    d_mi = float(np.max(np.abs(np.asarray(data["mutual_information"]) - mi_ref)))
                    if d_pe >= PROB_TOL:
                        problems.append(f"predictive_entropy 偏差={d_pe:.3e}")
                    if d_mi >= PROB_TOL:
                        problems.append(f"mutual_information 偏差={d_mi:.3e}")
                    detail9 = f"mcd_T={mcd_T} ΔPE={d_pe:.3e} ΔMI={d_mi:.3e}"
            add(AssertionResult("V9", not problems, detail9 or "; ".join(problems)))
        else:
            add(AssertionResult("V9", True, f"method={method} 非 mcd，跳过", skipped=True))

        # ---------- V10 sample_ids 与 samples.csv 完全一致 ----------
        if "sample_ids" not in keys:
            add(AssertionResult("V10", True, "无 sample_ids 字段，跳过", skipped=True))
        elif samples_csv is None:
            add(AssertionResult("V10", True, "未提供 samples_csv，跳过（不得视为通过）", skipped=True))
        else:
            try:
                table = load_samples_csv(samples_csv)
                got = [str(x) for x in np.asarray(data["sample_ids"]).reshape(-1)]
                uniq = sorted(set(sid.tolist()))
                if len(uniq) != 1:
                    add(AssertionResult("V10", False, f"单产物应只含一个 split，实际 {uniq}"))
                else:
                    expect = table.get(uniq[0], [])
                    same_set, same_order = set(got) == set(expect), got == expect
                    add(AssertionResult("V10", same_set and same_order,
                                        f"split_id={uniq[0]} 集合一致={same_set} 顺序一致={same_order} "
                                        f"(产物 {len(got)} vs CSV {len(expect)})"))
            except Exception as exc:                            # noqa: BLE001
                add(AssertionResult("V10", False, f"比对 samples.csv 失败: {type(exc).__name__}: {exc}"))

        # ---------- V11 config_hash 与旁挂 json 一致 ----------
        if not side.exists():
            add(AssertionResult("V11", False, f"旁挂文件不存在: {side}"))
        else:
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
                want, got = str(meta.get("config_hash", "")), _scalar_str(data["config_hash"])
                add(AssertionResult("V11", bool(want) and want == got,
                                    f"npz={got!r} sidecar={want!r}"))
            except Exception as exc:                            # noqa: BLE001
                add(AssertionResult("V11", False, f"读取旁挂文件失败: {type(exc).__name__}: {exc}"))

    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校验 .npz 产物是否符合 docs\\04 契约（M05）")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-id", help="产物 id，解析为 artifacts/runs/<run-id>.npz")
    src.add_argument("--npz", help="产物路径")
    ap.add_argument("--samples-csv", default=None,
                    help="samples.csv；给出则执行 V10 全量比对（集合 + 顺序）")
    ap.add_argument("--sidecar", default=None, help="旁挂 json，默认与 npz 同名")
    ap.add_argument("--quarantine", action="store_true", help="失败时移入 artifacts/_quarantine/")
    ap.add_argument("--strict", action="store_true", help="把 SKIP 也视为失败（Gate 冻结核对用）")
    args = ap.parse_args(argv)

    npz = Path(args.npz) if args.npz else RUNS_DIR / f"{args.run_id}.npz"
    sidecar = Path(args.sidecar) if args.sidecar else (npz.with_suffix(".json") if npz.exists() else None)

    report = validate_artifact(npz, samples_csv=args.samples_csv, sidecar_json=sidecar)
    print(report.summary())

    failed = list(report.failed) + (list(report.skipped) if args.strict else [])
    if failed:
        print(f"\n失败断言：{', '.join(failed)}")
        if args.quarantine and npz.exists():
            QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
            for p in (npz, npz.with_suffix(".json")):
                if p.exists():
                    shutil.move(str(p), str(QUARANTINE_DIR / p.name))
                    print(f"已移入隔离区：{QUARANTINE_DIR / p.name}")
        return 2

    print(f"\n契约校验通过：{npz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
