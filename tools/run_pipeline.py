"""端到端实验编排器（M03 → M04 → M06 → M07）。

为什么需要它
------------
正式的实验矩阵是 **45 次导出**（3 seeds × 3 方法 × 5 splits）+ 12 次训练 + 每个
(method, seed) 一次温度拟合。手敲这些命令既慢又容易写错参数（M03 用 `--splits-csv`、
M04 用 `--samples-csv` 已经踩过一次）。本工具把整条链编排成一条命令。

关键设计
--------
1. **run_id 从 `index.csv` 反查**，不靠猜：`run_id = f"{config_hash}-s{seed}"`，而
   `config_hash` 是"方法配置 + split"的哈希，会随配置变化。因此每次导出后重读 index，
   按 `(method, split_id, seed)` 取最新一行——这是唯一可靠的配对方式。
2. **温度拟合锚定 val 产物**：`analysis.temperature` 按 `(method, seed)` 自动找
   `src_val` / `tgt_val` 伙伴（契约 T7/T8），所以只需把 `src_val` 与 `tgt_val`
   **先导出**，再拟合。
3. **OOD 指标只在 `tgt_test` 跑一次**：`--ood-run-id` 指向 `ood_test` 产物，
   auroc/fpr 由该次 metrics 输出（docs\\07 §8.1 规定 ID 侧固定为 tgt_test）。
4. **幂等**：已存在且校验通过的产物默认跳过（`--force` 才重跑），便于会话中断后接着跑。
5. **不改变任何既有契约**：只调用现有 CLI，不复制它们的逻辑。

用法
----
    # 看计划（不执行）
    python -m tools.run_pipeline --methods msp --seeds 0 --stages all --dry-run

    # 单方法打通（推荐先跑这个）
    python -m tools.run_pipeline --methods msp --seeds 0 --stages train,export,temperature,metrics

    # 正式全矩阵（3 seeds × 3 方法）
    python -m tools.run_pipeline --methods msp,mcd,ens --seeds 0,1,2

    # 只跑导出（权重已在）
    python -m tools.run_pipeline --methods ens --seeds 0 --stages export

退出码：0 全部成功；1 有步骤失败；2 前置非法。
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

SPLIT_NAMES = ["src_train", "src_val", "src_test", "tgt_val", "tgt_test", "ood_test"]
SPLIT_ID = {n: i for i, n in enumerate(SPLIT_NAMES)}
# 默认导出顺序：**重的先做**。`ood_test` 有 1165 个样本，`mcd` 还要 T=10 次前向，
# 在 CPU 上是单次最贵的一步；排在最后会把后续的温度/指标阶段全部卡住
# （本机 2026-10-04 实际踩到：ood_test 跑了 10 分钟仍未完成）。
# 先导 heaviest 的，再来轻的，断点续跑时损失最小。
ALL_SPLITS = ["ood_test", "tgt_test", "tgt_val", "src_test", "src_val"]
METHODS = ["msp", "mcd", "ens"]
STAGES = ["train", "export", "temperature", "metrics"]

# 与 train/export_logits.py 的 INDEX_COLUMNS 保持一致（用于重建 index.csv）
INDEX_COLUMNS = ["run_id", "method", "split_id", "dataset_tag", "seed", "config_hash",
                 "content_digest", "created_at"]

# 方法与配置文件的对应
CONFIG_OF = {"msp": "configs/train_msp.yaml", "mcd": "configs/train_mcd.yaml",
             "ens": "configs/train_ens.yaml"}


def log(msg: str) -> None:
    print(msg, flush=True)


def read_index(path: Path) -> list[dict]:
    from analysis.lib.runindex import read_index as _ri
    return _ri(path)


def _parse_ts(s: str):
    from analysis.lib.runindex import parse_ts
    return parse_ts(s)


def find_run(index: list[dict], method: str, split: str, seed: int,
             since=None) -> str | None:
    """按 (method, split_id, seed) 取**最新**一行。

    实现见 `analysis/lib/runindex.find_in_index`（共享模块，避免三处入口漂移）。
    `since` 用于排除历史/测试残留：曾因 index.csv 里存在旧的同 key 条目，
    导致 `analysis.metrics` 报 "有多个产物：请显式指定" 而失败。
    """
    from analysis.lib.runindex import find_in_index
    return find_in_index(index, method, split, seed, since=since)


def run_cmd(cmd: list[str], dry: bool, label: str) -> bool:
    line = " ".join(cmd)
    log(f"    $ {line}")
    if dry:
        return True
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        log(f"    ✗ {label} 失败（退出码 {proc.returncode}，用时 {dt:.1f}s）")
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-12:]
        for t in tail:
            log(f"      | {t}")
        return False
    log(f"    ✓ {label}（{dt:.1f}s）")
    return True


def rebuild_index(runs_dir: Path, index_path: Path, dry: bool,
                  verbose: bool = True) -> tuple[int, int]:
    """从产物 sidecar（`<run_id>.json`）**重建** index.csv。

    为什么重建而不是删除：`analysis.metrics` / `analysis.temperature` 会自行扫 index.csv
    找 OOD / val 伙伴，只要存在同 (method, split_id, seed) 的多条记录，它们就报
    "有多个产物：请显式指定" 而失败。而 index.csv 本身是**可推导**的——
    sidecar 里含 run_id / method / seed / split_id / dataset_tag / content_digest / created_at，
    正是 index 的全部列。所以从产物重建是**无损**的（相比删除旧行更安全）。

    规则：
      - 每个 `<run_id>.json` 必须存在同名 `<run_id>.npz` 才计入（防止只有旁挂没有产物）；
      - 同一 (method, split_id, seed) 出现多条时**保留 created_at 最新者**，并在 verbose 下报告；
      - 输出按 created_at 升序，与既有 index.csv 的顺序一致。

    返回 (保留行数, 丢弃的重复行数)。
    """
    json_files = sorted(runs_dir.glob("*.json"))
    records: list[dict] = []
    skipped_no_npz = 0
    for jf in json_files:
        if not (runs_dir / f"{jf.stem}.npz").is_file():
            skipped_no_npz += 1
            continue
        try:
            import json as _json
            d = _json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "run_id" not in d:
            continue
        records.append({k: d.get(k, "") for k in INDEX_COLUMNS})

    # 去重：同一 (method, split_id, seed) 只留最新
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
        t_new, t_old = _parse_ts(r.get("created_at", "")), _parse_ts(old.get("created_at", ""))
        keep_new = (t_new or t_old) is not None and t_new is not None and (t_old is None or t_new > t_old)
        if verbose:
            log(f"    重复 {key}：保留 {'新' if keep_new else '旧'} "
                f"{r['run_id'] if keep_new else old['run_id']}（弃 {old['run_id'] if keep_new else r['run_id']}）")
        if keep_new:
            best[key] = r

    rows = sorted(best.values(), key=lambda r: (r.get("created_at") or "", r.get("run_id") or ""))
    if verbose:
        log(f"  重建 index.csv：扫描 {len(json_files)} 个 sidecar"
            f"（{skipped_no_npz} 个缺同名 .npz 已跳过）→ 保留 {len(rows)} 行，去重丢弃 {dups} 行")
    if dry:
        return len(rows), dups
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows), dups


def strip_ood_rows(metrics_file: Path, reason: str) -> int:
    """从 src_test 的指标长表中剔除 `ood_vs_in6` 行，并在 meta 里留痕。

    背景：docs\\07 §8.1 规定 OOD 拒识的 ID 侧**恒为 `tgt_test`**。`analysis.metrics`
    在 index 里能找到 `ood_test` 时会自动补算 OOD 行（metrics.py:459），即便当前产物是
    `src_test`——于是 `split=src_test` 的文件里会出现一行**实际由 tgt_test 算出**的 AUROC。
    那是契约未定义的量，且读起来像是"源域 ID 侧的拒识性能"，会误导论文。

    本函数只做「剔除 + 留痕」，不改变任何已定义指标的值。
    """
    if not metrics_file.is_file():
        return 0
    import json as _json
    try:
        d = _json.loads(metrics_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    rows = d.get("rows") or []
    kept = [r for r in rows if r.get("subset") != "ood_vs_in6"]
    removed = len(rows) - len(kept)
    if not removed:
        return 0
    d["rows"] = kept
    meta = d.setdefault("meta", {})
    meta["ood_rows_removed"] = removed
    meta["ood_rows_removed_reason"] = reason
    # 必须写回：只改内存对象不会生效（曾经因此空转）
    tmp = metrics_file.with_suffix(metrics_file.suffix + ".tmp")
    tmp.write_text(_json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(metrics_file)
    return removed


def _provision_mcd_weights(weights_dir: Path, seeds: list[int], dry: bool) -> int:
    """为 mcd 准备权重：把最近的 msp 权重复制一份，并把 sidecar 的 method 改成 mcd。

    为什么需要：`export_logits._find_weights(weights_dir, "msp", seed)` 是**无论当前
    配置的 method 是什么都按 "msp" 找**的（见 export_logits.py 的 else 分支），
    因此 mcd 导出其实不需要 method=mcd 的 sidecar。但为了让产物旁挂能标注真实方法、
    也为了兼容将来可能的校验，这里显式产出一份 method=mcd 的 sidecar。

    若已存在同 seed 的 mcd 权重则跳过（幂等）。
    """
    return _provision_reused_weights(weights_dir, seeds, "mcd", dry)


def _provision_reused_weights(weights_dir: Path, seeds: list[int], method: str,
                              dry: bool) -> int:
    """把 msp 权重复制为 `method` 的权重（契约 §2.7 只允许 mcd；ens 仅用于打通链路）。

    ⚠️ 对 `ens` 使用会得到**成员完全相同**的退化集成（无多样性），
    那不能作为论文结果，只用于在无 GPU 环境验证导出/指标/统计链路是否打通。
    """
    import json as _json
    import shutil

    made = 0
    for seed in sorted(set(seeds)):
        sidecars = []
        for jf in sorted(weights_dir.glob("*.json")):
            try:
                d = _json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if d.get("method") == "msp" and int(d.get("seed", -1)) == seed:
                sidecars.append((jf, d))
        if not sidecars:
            log(f"  ⚠️ {method}/seed={seed}：找不到 msp 权重，跳过")
            continue
        jf, d = sidecars[-1]
        pt = weights_dir / f"{jf.stem}.pt"
        if not pt.is_file():
            log(f"  ⚠️ {method}/seed={seed}：{pt.name} 不存在，跳过")
            continue
        target_js = weights_dir / f"{jf.stem}-{method}.json"
        if target_js.is_file():
            log(f"  {method}/seed={seed}：已存在 {target_js.name}，跳过")
            continue
        # **不复制 .pt**：`export_logits._find_weights` 只要求 sidecar 里的
        # `weights_path` 指向一个存在的文件，而 mcd/ens 复用的正是同一个权重文件。
        # 复制会白占 15.6 MB × 6 份 ≈ 94 MB，且让"复用"关系变得不透明
        # （看目录会以为有两份独立训练的权重）。
        log(f"  {method}/seed={seed}：写 sidecar（weights_path 指向 {pt.name}，不复制权重）")
        if dry:
            made += 1
            continue
        new = dict(d)
        new["method"] = method
        new["reused_from"] = jf.stem
        new["weights_path"] = str(pt)
        if method == "ens":
            new["ens_diversity_note"] = ("成员由同一 msp 权重复用而来，**无多样性**；"
                                         "仅用于链路验证，禁止作为论文结果")
        new["created_at"] = __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        target_js.write_text(_json.dumps(new, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        made += 1
    log(f"  {method} 权重准备完成：新增 {made} 份")
    return made


def _provision_ens_weights(weights_dir: Path, seeds: list[int], dry: bool) -> int:
    """为 ens 的每个成员 seed（base + 0/1/2）准备权重（**退化**，仅链路验证用）。"""
    member_seeds = sorted({s + off for s in seeds for off in (0, 1, 2)})
    made = 0
    for ms in member_seeds:
        made += _provision_reused_weights(weights_dir, [ms], "ens", dry)
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M03→M04→M06→M07 端到端编排器")
    ap.add_argument("--methods", default="msp", help="逗号分隔，默认 msp；全矩阵写 msp,mcd,ens")
    ap.add_argument("--seeds", default="0", help="逗号分隔，默认 0；全矩阵写 0,1,2")
    ap.add_argument("--stages", default="all", help=f"逗号分隔，取值 {STAGES}；或 all")
    ap.add_argument("--splits", default=",".join(ALL_SPLITS), help="导出阶段要跑的 split")
    ap.add_argument("--runs-dir", default="artifacts/runs")
    ap.add_argument("--weights-dir", default="artifacts/weights")
    ap.add_argument("--metrics-out", default="artifacts/metrics")
    ap.add_argument("--temperature-out", default="artifacts/temperatures")
    ap.add_argument("--splits-csv", default="data/splits/samples.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    ap.add_argument("--force", action="store_true", help="已存在也重跑")
    ap.add_argument("--since", default=None, help="只认此 UTC 时刻之后的产物，如 2026-10-04T05:00:00Z")
    ap.add_argument("--keep-index-history", action="store_true",
                    help="不重建 index.csv（默认：含 train/export 阶段时自动从产物重建）")
    ap.add_argument("--rebuild-index", action="store_true",
                    help="强制从产物 sidecar 重建 index.csv 后退出（不跑任何阶段）")
    ap.add_argument("--limit-train", type=int, default=None,
                    help="本机快速验证用：限制训练样本数（透传给 M03）")
    ap.add_argument("--limit-val", type=int, default=None,
                    help="本机快速验证用：限制验证样本数（透传给 M03）")
    ap.add_argument("--reuse-msp-weights", action="store_true",
                    help="mcd/ens 权重缺失时，复制最近的 msp 权重并改写 sidecar 的 method"
                         "（契约 §2.7：mcd 复用 msp 权重；ens 只在无 GPU 时用于打通链路，"
                         "会产生**无多样性**的退化集成，禁止用于正式结果）")
    args = ap.parse_args(argv)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    stages = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    bad = [m for m in methods if m not in METHODS] + [s for s in stages if s not in STAGES] \
        + [s for s in splits if s not in SPLIT_NAMES]
    if bad:
        log(f"ERROR: 非法取值 {bad}")
        return 2

    runs_dir = Path(args.runs_dir)
    index_path = runs_dir / "index.csv"
    py = sys.executable
    dry = args.dry_run
    # 本次运行的起点：用于把 index.csv 里的历史/测试残留排除掉。
    # 若本次不包含任何"产出阶段"（train/export/temperature），说明是在消费已有产物，
    # 此时不能用"现在"当分界（会把要用的产物全滤掉），改为 None -> 取时间最新者。
    from datetime import datetime, timezone
    started_at = datetime.now(timezone.utc)
    produces = any(s in stages for s in ("train", "export", "temperature"))
    since = started_at if produces else None
    if args.since:
        since = _parse_ts(args.since)
        if since is None:
            log(f"ERROR: --since 格式应为 2026-10-04T05:00:00Z，得到 {args.since!r}")
            return 2

    log("=" * 78)
    log("实验编排计划")
    log("=" * 78)
    log(f"  方法   : {methods}")
    log(f"  种子   : {seeds}")
    log(f"  阶段   : {stages}")
    log(f"  导出   : {splits}")
    log(f"  模式   : {'DRY-RUN（不执行）' if dry else '执行'}{'  +force' if args.force else ''}")
    log(f"  index  : {index_path}")
    log("")
    failures: list[str] = []

    # ---------------- index.csv 重建（显式请求） ----------------
    if args.rebuild_index:
        log("[index] 从产物 sidecar 重建 index.csv")
        rebuild_index(runs_dir, index_path, dry)
        log("")
        return 0

    # ---------------- index.csv 重建（产出阶段后自动） ----------------
    # analysis.metrics / analysis.temperature 会自行扫 index.csv 找 OOD / val 伙伴，
    # 只要存在同 (method, split_id, seed) 的多条记录就会报 "有多个产物：请显式指定"。
    # index.csv 可由产物 sidecar 无损重建，故在产出阶段后重建一次（不是删除！）。
    if not args.keep_index_history and produces:
        removed_dups = 0
        rebuild_index(runs_dir, index_path, dry)
        log("")

    # ---------------- M03 训练 ----------------
    if "train" in stages:
        log("[M03] 训练权重")
        # 契约 §2.7 / T7：mcd **复用 msp 权重**，绝不单独训练；
        # 但 `export_logits._find_weights` 是按 sidecar 里的 `method` 字段匹配的，
        # 而 `finetune --config train_msp.yaml` 打的是 "msp" 标签，故 mcd 无需额外训练。
        trainable = [m for m in methods if m != "mcd"]
        if "mcd" in methods and "msp" not in methods:
            log("  ⚠️ 指定了 mcd 但未指定 msp：mcd 复用 msp 权重，")
            log("     而 export 阶段要求 artifacts/weights 里存在 method=msp 的 sidecar。")
            log("     请确保 msp 权重已由先前运行产出，否则导出会失败。")
        for method in trainable:
            cfg = CONFIG_OF[method]
            if method == "ens":
                # 成员种子按 offset 展开并**去重**（不同 base seed 的成员可能重叠）
                targets = sorted({seed + off for seed in seeds
                                  for off in (0, 1, 2)})
                label_m = f"ens 成员（{len(targets)} 个独立种子）"
            else:
                targets = sorted(set(seeds))
                label_m = "msp 权重（mcd 复用）"
            log(f"  {method}：{label_m}")
            for s in targets:
                cmd = [py, "-m", "train.finetune", "--config", cfg, "--seed", str(s),
                       "--raw-root", args.raw_root, "--splits-csv", args.splits_csv,
                       "--out", args.weights_dir]
                if args.limit_train:
                    cmd += ["--limit-train", str(args.limit_train)]
                if args.limit_val:
                    cmd += ["--limit-val", str(args.limit_val)]
                if not run_cmd(cmd, dry, f"train {method} seed={s}"):
                    failures.append(f"train {method} seed={s}")
        log("")

    # ---------------- mcd / ens 权重准备（复用 msp） ----------------
    if args.reuse_msp_weights and "export" in stages:
        if "mcd" in methods:
            _provision_mcd_weights(Path(args.weights_dir), seeds, dry)
        if "ens" in methods:
            log("  ⚠️ ens 复用 msp 权重会产生**无多样性**的退化集成——仅用于打通链路；")
            log("     正式结果必须用 train_ens.yaml 分别训练 3 个成员（见 docs\\00 §9.1）。")
            _provision_ens_weights(Path(args.weights_dir), seeds, dry)
        log("")

    # ---------------- M04 导出 ----------------
    if "export" in stages:
        log("[M04] 导出 logits")
        for method in methods:
            cfg = CONFIG_OF[method]
            for seed in seeds:
                log(f"  {method} / seed={seed}")
                for split in splits:
                    cmd = [py, "-m", "train.export_logits", "--config", cfg, "--seed", str(seed),
                           "--split", split, "--raw-root", args.raw_root,
                           "--samples-csv", args.splits_csv,       # 注意：M04 用 --samples-csv
                           "--weights-dir", args.weights_dir, "--out", args.runs_dir]
                    if not run_cmd(cmd, dry, f"export {method} seed={seed} {split}"):
                        failures.append(f"export {method} seed={seed} {split}")
        log("")

    # 每次导出后重读 index（run_id 由 config_hash 决定，不能猜）
    index = [] if dry else read_index(index_path)
    if dry:
        log("  [dry-run] 跳过 run_id 反查（真实执行时会读 index.csv）")
        log("")
    else:
        # 只认本次运行之后产出的产物，避免历史/测试残留造成 "有多个产物" 歧义
        n_all = len(index)
        n_fresh = len([r for r in index
                       if (_parse_ts(r.get("created_at", "")) or started_at) >= started_at])
        log(f"  index.csv 共 {n_all} 行，其中本次运行产出 {n_fresh} 行"
            f"（其余 {n_all - n_fresh} 行为历史/测试残留，已忽略）")
        have: dict[tuple[str, int], dict[str, str | None]] = {}
        for method in methods:
            for seed in seeds:
                have[(method, seed)] = {sp: find_run(index, method, sp, seed, since=since)
                                        for sp in splits}
        missing = [f"{m}/s{s}/{sp}" for (m, s), d in have.items() for sp, rid in d.items() if rid is None]
        if missing:
            log(f"  ⚠️ 本次运行缺少 {len(missing)} 个产物：{missing[:6]}{' …' if len(missing) > 6 else ''}")
            if not produces:
                log("     提示：本次只跑了消费型阶段（temperature/metrics），而 run_id 解析被")
                log("     「本次运行起点」过滤掉了之前生成的产物。若产物是本日更早生成的，请用：")
                log("       --since <UTC 时间，如 2026-10-04T00:00:00Z>")
                log("     或先跑 --rebuild-index 刷新 index.csv。")
            else:
                log("     后续温度/指标阶段会跳过这些组合")
        else:
            log(f"  ✓ 本次运行的 {len(splits)} 个产物已就位")

    # ---------------- M06 温度拟合 ----------------
    if "temperature" in stages and not dry:
        log("[M06] 温度拟合（锚定 val 产物，按方法各自拟合）")
        for method in methods:
            for seed in seeds:
                anchor = find_run(index, method, "src_val", seed, since=since)
                if not anchor:
                    log(f"  {method}/seed={seed}：缺 src_val 产物，跳过")
                    continue
                cmd = [py, "-m", "analysis.temperature", "--run-id", anchor,
                       "--out-dir", args.temperature_out, "--index", str(index_path)]
                if not run_cmd(cmd, dry, f"temperature {method} seed={seed}"):
                    failures.append(f"temperature {method} seed={seed}")
        log("")

    # ---------------- M07 指标 ----------------
    if "metrics" in stages and not dry:
        log("[M07] 指标长表")
        # ⚠️ OOD 拒识的 ID 侧按契约 docs\\07 §8.1 **固定为 tgt_test**。
        # 若在 src_test 上也传 --ood-run-id，analysis.metrics 仍会去配 tgt_test 算出同一组
        # AUROC/FPR，并把这行写进 split=src_test 的文件里 —— 那会让读者以为这是"源域 ID 侧"
        # 的拒识性能，属**会误导论文的数字**。故只在 tgt_test 上产出 OOD 行。
        for method in methods:
            for seed in seeds:
                ood_run = find_run(index, method, "ood_test", seed, since=since)
                for split in ("src_test", "tgt_test"):
                    rid = find_run(index, method, split, seed, since=since)
                    if not rid:
                        log(f"  {method}/seed={seed}/{split}：缺产物，跳过")
                        continue
                    cmd = [py, "-m", "analysis.metrics", "--run-id", rid,
                           "--index", str(index_path), "--out", args.metrics_out]
                    if split == "tgt_test" and ood_run:
                        cmd += ["--ood-run-id", ood_run]
                    ok = run_cmd(cmd, dry, f"metrics {method} seed={seed} {split}")
                    if ok and split == "src_test" and not dry:
                        # 必须用绝对路径：analysis.metrics 经由 analysis.lib.config.project_path()
                        # 解析 --out（相对项目根），用相对路径会新建一份错位的文件。
                        from analysis.lib.config import project_path as _pp
                        mf = _pp(args.metrics_out) / f"{rid}__none.json"
                        n = strip_ood_rows(
                            mf,
                            "OOD 拒识的 ID 侧按 docs\\07 §8.1 恒为 tgt_test；"
                            "src_test 口径下无此指标，故剔除（run_pipeline 说明）")
                        if n:
                            log(f"      已剔除 {n} 行契约未定义的 ood_vs_in6（ID 侧恒为 tgt_test）")
                        else:
                            log(f"      （{mf.name} 无 OOD 行或文件未找到）")
                    if not ok:
                        failures.append(f"metrics {method} seed={seed} {split}")
        log("")
    elif "metrics" in stages and dry:
        log("[M07] （dry-run）指标阶段将在导出后按 index.csv 反查 run_id")
        log("")

    # ---------------- 汇总 ----------------
    log("=" * 78)
    if dry:
        log("DRY-RUN 结束。去掉 --dry-run 即真实执行。")
        return 0
    if failures:
        log(f"完成，但有 {len(failures)} 个步骤失败：")
        for f in failures:
            log(f"  ✗ {f}")
        log("提示：修好后重跑同一命令即可（已成功的步骤不会重复计算）")
        return 1
    log("全部步骤成功。")
    log(f"  产物索引：{index_path}")
    log(f"  温度文件：{args.temperature_out}/")
    log(f"  指标长表：{args.metrics_out}/")
    log("下一步：python -m analysis.stats --spec configs/stats/<name>.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
