"""M06：温度缩放拟合（契约 §3 T1–T8；docs\\07 §5）。

口径（不得擅改）
----------------
- T 在 **logits** 上施加：`p = mean_M softmax(z_m / T)`（契约 P1–P3）；拟合用 float64（T3）。
- 目标函数 = 验证集 NLL；优化器 = L-BFGS，max_iter=50，tol=1e-6（T1）。
- **方法专属**（T7）：T 只能在本方法自己的 `src_val` / `tgt_val` 产物上拟合，禁止跨方法套用；
  `src_test`/`tgt_test` 参与拟合属方法学错误，直接拒绝（T8，退出码 2）。
- `ts_setting="none"` 不产生文件（T4）；`tgt_oracle` 的 n==0 必须写 null（T5）；
  验证集 n<30 时在 notes 声明（T6）；T<=0 或非有限 → 拟合失败（T2，退出码 3）。

与冻结文档的一处解释（已登记 DECISIONS.md）
---------------------------------------------
§3 的 file schema 有 `members` 数组；对 `ens`（M=3）**不**做成员级温度，而是按 T7 在
**方法级聚合概率**上拟合一个 T，`members` 数组保留单条目（member_id=0）以兼容 schema，
并在 `notes` 中写明 `scope=method`。

CLI
---
    python -m analysis.temperature --run-id <id> [--src-val-npz ...] [--tgt-val-npz ...]
退出码：0 成功；2 输入/校验失败；3 拟合失败（T<=0 / 非有限）；4 配置非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from analysis.lib.config import project_path, utc_now
from analysis.lib.probs import aggregate_members
from analysis.lib.runlog import RunLogger, write_json_atomic
from analysis.validate_artifact import RUNS_DIR, SPLIT_NAMES, _scalar_str

SCHEMA_VERSION = "1.0.0"
MAX_ITER = 50
TOL = 1e-6
T_BOUNDS = (1e-3, 1e3)


class TemperatureFitError(RuntimeError):
    """T<=0 / 非有限 / 无有效样本（契约 T2）。"""


def _nll_at_T(logits: np.ndarray, labels: np.ndarray, T: float) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    p = aggregate_members(z, T=T)              # (N, C)，概率空间平均（P3）
    picked = p[np.arange(y.size), y]
    return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))


def _optimize(fn, x0: np.ndarray, max_iter: int, tol: float):
    """L-BFGS 包装（独立函数以便单测注入失败路径）。"""
    return minimize(fn, x0, method="L-BFGS-B", bounds=[T_BOUNDS],
                    options={"maxiter": max_iter, "ftol": tol, "gtol": tol})


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    max_iter: int = MAX_ITER, tol: float = TOL) -> dict:
    """在给定验证集上拟合 T；返回 {"T", "nll_before", "nll_after", "iters", "converged"}。"""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 3:
        raise TemperatureFitError(f"logits 期望 (M,N,C)，实际 {z.shape}")
    if y.size == 0:
        raise TemperatureFitError("验证集为空，无法拟合 T")
    if np.any(y < 0):
        raise TemperatureFitError("验证集含 OOD 样本（labels==-1），拒绝拟合")

    x0 = np.array([1.0], dtype=np.float64)

    def obj(x):
        T = float(x[0])
        if not np.isfinite(T) or T <= 0.0:
            return 1e12
        return _nll_at_T(z, y, T)

    res = _optimize(obj, x0, max_iter=max_iter, tol=tol)
    T = float(np.asarray(res.x).reshape(-1)[0])
    if not np.isfinite(T) or T <= 0.0:
        raise TemperatureFitError(f"优化给出非法 T={T!r}（契约 T2）")
    return {
        "T": T,
        "nll_before": _nll_at_T(z, y, 1.0),
        "nll_after": _nll_at_T(z, y, T),
        "iters": int(getattr(res, "nit", 0) or 0),
        "converged": bool(getattr(res, "success", False)),
    }


def _read_run_scalars(npz_path: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in ("method", "seed", "split_id", "labels") if k not in data.files]
        if missing:
            raise ValueError(f"{npz_path} 缺少字段 {missing}")
        split_ids = sorted({int(x) for x in np.asarray(data["split_id"]).reshape(-1)})
        return {
            "method": _scalar_str(data["method"]),
            "seed": int(np.asarray(data["seed"]).reshape(-1)[0]),
            "split_ids": split_ids,
        }


def _load_split(npz_path: Path, expected_split_id: int) -> tuple[np.ndarray, np.ndarray, list]:
    """读取指定 split 的 (logits, labels, sample_ids)。"""
    with np.load(npz_path, allow_pickle=False) as data:
        sid = np.asarray(data["split_id"]).astype(np.int64).reshape(-1)
        if not np.all(sid == expected_split_id):
            raise ValueError(f"{npz_path} 不是单一 split={SPLIT_NAMES[expected_split_id]} 产物：{sorted(set(sid.tolist()))}")
        labels = np.asarray(data["labels"]).astype(np.int64).reshape(-1)
        logits = np.asarray(data["logits"]).astype(np.float64)
        ids = [str(x) for x in np.asarray(data["sample_ids"]).reshape(-1)] if "sample_ids" in data.files else []
    keep = labels >= 0
    return logits[:, keep, :], labels[keep], ids


def _find_val_run(method: str, seed: int, split_name: str, index_path: Path,
                  runs_dir: Path | None = None) -> Path | None:
    """从 artifacts/runs/index.csv 找同 method+seed 的验证集产物；找不到返回 None。"""
    if not index_path.exists():
        return None
    runs_dir = runs_dir or RUNS_DIR
    want_sid = SPLIT_NAMES.index(split_name)
    hits: list[str] = []
    with open(index_path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                if (row.get("method") == method and int(row.get("seed", -1)) == seed
                        and int(row.get("split_id", -1)) == want_sid):
                    hits.append(str(row["run_id"]))
            except (TypeError, ValueError):
                continue
    if not hits:
        return None
    if len(set(hits)) > 1:
        raise ValueError(f"index 中 {method}/seed={seed}/{split_name} 有多个产物：{sorted(set(hits))}；请显式指定")
    return runs_dir / f"{hits[0]}.npz"


def run_temperature(run_id: str | None = None, npz_path: str | Path | None = None,
                    src_val_npz: str | Path | None = None,
                    tgt_val_npz: str | Path | None = None,
                    out_dir: str | Path = "artifacts/temperatures",
                    index_path: str | Path = "artifacts/runs/index.csv") -> int:
    """执行一次温度拟合；返回退出码（0/2/3）。"""
    if npz_path is None and run_id is None:
        print("ERROR: 必须给出 --run-id 或 --npz", file=sys.stderr)
        return 2
    npz = Path(npz_path) if npz_path else RUNS_DIR / f"{run_id}.npz"
    if not npz.exists():
        print(f"ERROR: 产物不存在：{npz}", file=sys.stderr)
        return 2

    try:
        scal = _read_run_scalars(npz)
    except Exception as exc:                                    # noqa: BLE001
        print(f"ERROR: 读取产物失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    method, seed = scal["method"], scal["seed"]
    log = RunLogger(run_id or npz.stem, run_id=run_id or npz.stem)
    log.log("stage_start", stage="temperature", npz=str(npz), method=method, seed=seed)

    # 传入的产物本身要么是 val（可直接用），要么只是"锚点"（用 index 找 val 伙伴）
    anchor_is_src_val = scal["split_ids"] == [SPLIT_NAMES.index("src_val")]
    anchor_is_tgt_val = scal["split_ids"] == [SPLIT_NAMES.index("tgt_val")]

    try:
        src_path = Path(src_val_npz) if src_val_npz else (
            npz if anchor_is_src_val else _find_val_run(method, seed, "src_val", Path(index_path)))
        tgt_path = Path(tgt_val_npz) if tgt_val_npz else (
            npz if anchor_is_tgt_val else _find_val_run(method, seed, "tgt_val", Path(index_path)))
    except Exception as exc:                                    # noqa: BLE001
        log.log("validate_failed", level="error", msg=str(exc))
        log.close()
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    notes: list[str] = ["T 在 logit 上学习；仅用于分析层施加，不写回 npz（契约 P2/P4）",
                        "scope=method：T 在方法级聚合概率上拟合（契约 T7），members 为单条目 schema"]
    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or npz.stem,
        "method": method,
        "seed": seed,
        "created_at": utc_now(),
        "members": [{"member_id": 0, "T_src": None, "T_tgt_oracle": None,
                     "fit": {"src": None, "tgt_oracle": None}}],
        "optimizer": {"name": "lbfgs", "lr": 0.01, "max_iter": MAX_ITER, "tol": TOL},
        "notes": "",
    }
    member = payload["members"][0]

    status = 0
    for key, split_name, path in (("src", "src_val", src_path), ("tgt_oracle", "tgt_val", tgt_path)):
        expected_sid = SPLIT_NAMES.index(split_name)
        if path is None or not Path(path).exists():
            member["fit"][key] = {"split": split_name, "n": 0, "nll_before": None,
                                  "nll_after": None, "iters": 0, "converged": False}
            notes.append(f"{split_name} 产物缺失：{key} 记为 null（契约 T5）")
            continue
        # T8：拟合所用 split 必须是 val；src_test / tgt_test 一律拒绝
        try:
            scal_fit = _read_run_scalars(Path(path))
        except Exception as exc:                                # noqa: BLE001
            log.log("validate_failed", level="error", msg=f"{split_name}: {exc}")
            log.close()
            print(f"ERROR: {split_name} 产物不可读：{exc}", file=sys.stderr)
            return 2
        bad = [SPLIT_NAMES[s] for s in scal_fit["split_ids"] if SPLIT_NAMES[s] in ("src_test", "tgt_test")]
        if bad:
            log.log("validate_failed", level="error", assertions=["T8"],
                    msg=f"禁止用 test split 拟合温度：{bad}")
            log.close()
            print(f"ERROR: T8 违例——拟合输入含 test split {bad}", file=sys.stderr)
            return 2
        if scal_fit["method"] != method or scal_fit["seed"] != seed:
            log.log("validate_failed", level="error", assertions=["T7"],
                    msg=f"cross-method/seed：{scal_fit} vs ({method},{seed})")
            log.close()
            print("ERROR: T7 违例——温度必须用同方法同 seed 的产物拟合", file=sys.stderr)
            return 2
        try:
            logits, labels, _ = _load_split(Path(path), expected_sid)
        except Exception as exc:                                # noqa: BLE001
            log.log("validate_failed", level="error", msg=f"{split_name}: {exc}")
            log.close()
            print(f"ERROR: {split_name} 产物非法：{exc}", file=sys.stderr)
            return 2
        n = int(labels.size)
        if n == 0:
            member["fit"][key] = {"split": split_name, "n": 0, "nll_before": None,
                                  "nll_after": None, "iters": 0, "converged": False}
            notes.append(f"{split_name} 样本数为 0，{key} 记为 null（契约 T5）")
            continue
        try:
            fit = fit_temperature(logits, labels)
        except TemperatureFitError as exc:
            log.log("stage_failed", level="error", stage="temperature", msg=str(exc), key=key)
            log.close()
            print(f"ERROR: 温度拟合失败（{key}）：{exc}", file=sys.stderr)
            return 3
        T = fit.pop("T")
        member[f"T_{key}"] = T
        member["fit"][key] = {"split": split_name, "n": n, **fit}
        if n < 30:
            notes.append(f"{split_name} n={n} < 30：T 上界不可靠（契约 T6）")
        log.log("fit_done", key=key, T=T, n=n, converged=fit["converged"])

    payload["notes"] = "；".join(notes)
    out = project_path(out_dir) / f"{payload['run_id']}.json"
    write_json_atomic(out, payload)
    log.log("artifact_written", path=str(out))
    log.log("stage_end", stage="temperature")
    log.close()
    print(f"已写入温度文件：{out}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M06 温度拟合（契约 §3）")
    ap.add_argument("--run-id", default=None, help="锚点产物 run_id（按 method+seed 找 val 伙伴）")
    ap.add_argument("--npz", default=None, help="直接指定产物路径（覆盖 --run-id）")
    ap.add_argument("--src-val-npz", default=None, help="显式指定 src_val 产物")
    ap.add_argument("--tgt-val-npz", default=None, help="显式指定 tgt_val 产物")
    ap.add_argument("--out-dir", default="artifacts/temperatures", help="输出目录")
    ap.add_argument("--index", default="artifacts/runs/index.csv", help="run 索引路径")
    args = ap.parse_args(argv)
    return run_temperature(run_id=args.run_id, npz_path=args.npz,
                           src_val_npz=args.src_val_npz, tgt_val_npz=args.tgt_val_npz,
                           out_dir=args.out_dir, index_path=args.index)


if __name__ == "__main__":
    sys.exit(main())
