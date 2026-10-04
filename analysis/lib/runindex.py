"""产物索引解析（run_id ↔ (method, split, seed) 的唯一真相）。

为什么单独成模块
----------------
`run_id = f"{config_hash}-s{seed}"`，而 `config_hash` 是"方法配置 + split"的哈希，
**会随配置变化**。所以不能靠拼字符串猜 run_id，必须从产物本身反查：

  1. 首选 `artifacts/runs/index.csv`（由 `train/export_logits.py` 追加维护）；
  2. index 缺失、过时或含同名多行时，退回扫描 sidecar `<run_id>.json`。

三个入口都依赖这套规则，抽出来避免漂移：
  - `analysis.report`（画图/出表要定位产物）
  - `analysis.stats`（配对检验要定位两侧）
  - `tools/run_pipeline`、`tools/run_stats`（编排与批量执行）

放在 `analysis/lib/` 而不是 `tools/`：`analysis` 是论文的核心实现，不能反向依赖
开发者脚本；本模块只依赖标准库与 `analysis.lib.config`。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

# 与 `analysis.validate_artifact.SPLIT_NAMES` 同序（协议常量，不导入以避免重依赖）
SPLIT_NAMES = ["src_train", "src_val", "src_test", "tgt_val", "tgt_test", "ood_test"]
SPLIT_ID = {n: i for i, n in enumerate(SPLIT_NAMES)}

INDEX_COLUMNS = ["run_id", "method", "split_id", "dataset_tag", "seed", "config_hash",
                 "content_digest", "created_at"]


def parse_ts(s: str | None) -> datetime | None:
    """解析 index/sidecar 的 `created_at`（UTC，形如 2026-10-04T05:05:41Z）。"""
    if not s:
        return None
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc)
    except (ValueError, AttributeError, TypeError):
        return None


def read_index(index_path: Path) -> list[dict]:
    """读 index.csv；文件不存在返回空表（调用方走 sidecar 兜底）。"""
    if not Path(index_path).is_file():
        return []
    with open(index_path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def find_in_index(index: list[dict], method: str, split: str, seed: int,
                  since: datetime | None = None) -> str | None:
    """按 (method, split_id, seed) 在 index 里取**最新**一行。

    `since` 给出时只考虑该时刻之后产出的行（排除历史/测试残留）；
    同一 key 多行时优先 created_at 较新者，时间不可解析时取出现顺序靠后者。
    """
    want = SPLIT_ID.get(split)
    if want is None:
        return None
    best: tuple | None = None
    for pos, r in enumerate(index):
        try:
            if (r.get("method") != method
                    or int(r.get("split_id", -1)) != want
                    or int(r.get("seed", -1)) != seed):
                continue
        except (TypeError, ValueError):
            continue
        ts = parse_ts(r.get("created_at"))
        if since is not None and (ts is None or ts < since):
            continue
        key = (ts is not None, ts or 0, pos)
        if best is None or key > best[0]:
            best = (key, r.get("run_id"))
    return best[1] if best else None


def scan_sidecars(runs_dir: Path, method: str, split: str, seed: int) -> str | None:
    """在 runs_dir 里按 sidecar 的 (method, split_id, seed) 找产物（index 兜底）。

    只认同时存在 `<run_id>.npz` 的 sidecar（防"只有旁挂没有产物"的幽灵条目）。
    """
    want = SPLIT_ID.get(split)
    if want is None:
        return None
    runs_dir = Path(runs_dir)
    best: tuple | None = None
    for jf in sorted(runs_dir.glob("*.json")):
        if not (runs_dir / f"{jf.stem}.npz").is_file():
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            if (d.get("method") != method or int(d.get("split_id", -1)) != want
                    or int(d.get("seed", -1)) != seed):
                continue
        except (TypeError, ValueError):
            continue
        ts = parse_ts(d.get("created_at"))
        key = (ts is not None, ts or 0, jf.stem)
        if best is None or key > best[0]:
            best = (key, jf.stem)
    return best[1] if best else None


def resolve_run(runs_dir: Path, method: str, split: str, seed: int,
                since: datetime | None = None) -> str | None:
    """index 优先、sidecar 兜底，返回 run_id 或 None。"""
    runs_dir = Path(runs_dir)
    rid = find_in_index(read_index(runs_dir / "index.csv"), method, split, seed, since=since)
    return rid or scan_sidecars(runs_dir, method, split, seed)


def rebuild_index(runs_dir: Path, index_path: Path, dry: bool = False,
                  verbose: bool = False, log=print) -> tuple[int, int]:
    """从产物 sidecar **重建** index.csv，返回 (保留行数, 去重丢弃行数)。

    为什么需要重建：`analysis.metrics` / `analysis.stats` 会自行扫 index.csv 找
    OOD / 温度 / 对比伙伴，只要存在同 (method, split_id, seed) 的多条记录就会报
    "有多个产物：请显式指定" 而失败。index 是**可推导**的（sidecar 含全部列），
    所以重建是无损的——比"删除旧行"更安全。
    """
    runs_dir = Path(runs_dir)
    json_files = sorted(runs_dir.glob("*.json"))
    records: list[dict] = []
    skipped = 0
    for jf in json_files:
        if not (runs_dir / f"{jf.stem}.npz").is_file():
            skipped += 1
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "run_id" not in d:
            continue
        records.append({k: d.get(k, "") for k in INDEX_COLUMNS})

    best: dict[tuple, dict] = {}
    dups = 0
    for r in records:
        try:
            key = (r["method"], int(r["split_id"]), int(r["seed"]))
        except (ValueError, TypeError, KeyError):
            key = ("?" + str(r.get("run_id")), 0, 0)
        old = best.get(key)
        if old is None:
            best[key] = r
            continue
        dups += 1
        t_new, t_old = parse_ts(r.get("created_at")), parse_ts(old.get("created_at"))
        keep_new = t_new is not None and (t_old is None or t_new > t_old)
        if verbose:
            log(f"    重复 {key}：保留 {'新' if keep_new else '旧'} "
                f"{r['run_id'] if keep_new else old['run_id']}")
        if keep_new:
            best[key] = r

    rows = sorted(best.values(), key=lambda r: (r.get("created_at") or "", r.get("run_id") or ""))
    if verbose:
        log(f"  重建 index.csv：扫描 {len(json_files)} 个 sidecar（{skipped} 个缺 .npz）"
            f"→ 保留 {len(rows)} 行，去重丢弃 {dups} 行")
    if not dry:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        with open(index_path, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
            w.writeheader()
            w.writerows(rows)
    return len(rows), dups
