"""tools/calibrate_evidence - 多证据融合口径下的阈值标定与配置回填（D-21 / D-23）。

两个标定目标
------------
1. ``--objective review``（历史口径）：按**目标复核率**在标定集置信度上取分位点。
   它隐含假设「分数分布跨域不变」——实测该假设**不成立**（docs\\37 §7）：同一套
   阈值在 RealWaste val 上复核率 9%，到 TACO 真实照片上复核率飙到 64%，
   四分类头更是 100% 弃权（该域最大置信度只有 0.9586，永远够不到 tau=0.9309）。

2. ``--objective acc-floor``（D-23，产品/演示口径）：在**多域标定池**上网格搜索
   ``tau_conf``，取「每个域覆盖率 >= --min-coverage 且每个域选择准确率 >=
   --min-selective-accuracy」条件下**池化覆盖率最大**（即 tau 最小）者。
   它不要求分数分布跨域同位置，只要求域内排序质量达标，因此可迁移。

口径一致性（D-22 的教训）
-------------------------
标定必须与部署**用同一条打分公式**。历史缺陷：本工具用 ``fuse``（等权几何平均）标定，
而服务端 app/classify4.py 与 tools/eval_open_set.py 用 ``fuse_weighted``
（coarse 0.35 / fine 0.35 / knn 1.0）—— 标出来的 tau 与线上评分不是同一个分布。
现已全部统一到 ``clf4.fuse.fuse_weighted``（唯一实现）。

用法
----
    python -m tools.calibrate_evidence                       # 历史口径，只报告
    python -m tools.calibrate_evidence --objective acc-floor \\
        --calib realwaste_split:val,garbage12:val,taco:val@0 \\
        --report realwaste_split:test,taco:val@1 \\
        --min-selective-accuracy 0.80 --write-config

``dataset:split@0`` / ``@1`` = 按路径排序后取偶数 / 奇数下标，用于「一半标定、一半报告」，
避免在报告集上选阈值。

退出码：0 成功；2 输入缺失。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clf4.fuse import fuse_weighted  # noqa: E402
from tools.eval_open_set import (  # noqa: E402
    DATASETS, entropy, fine_to_coarse, run_onnx, summarize_metrics,
)

DEFAULT_ONNX = "artifacts/clf4/models/gcnet_eb3r.onnx"
DEFAULT_FINE = "artifacts/clf4/models/gcnet_eb3r-fine.onnx"
DEFAULT_BANK = "artifacts/clf4/knn/bank_r.npz"
DEFAULT_OUT = "artifacts/clf4/tables/T22_evidence_calibration.json"
DEFAULT_CALIB = "realwaste_split:val"
DEFAULT_REPORT = "realwaste_split:test"
CONFIG = REPO / "configs" / "app.yaml"


def replace_in_section(text: str, section: str, key: str, value: str) -> tuple[str, bool]:
    """只在 ``<section>:`` 块内替换 ``  <key>: ...``，返回 (新文本, 是否命中)。

    为什么不能用裸正则：``app.yaml`` 里 ``model.onnx_path`` 与
    ``classifier4.onnx_path`` 同名，全局正则会改错对象（D-27 修的就是这类口径漂移）。
    """
    out, in_sec, done = [], False, False
    for ln in text.split("\n"):
        if not in_sec:
            out.append(ln)
            if ln.rstrip() == section + ":":
                in_sec = True
            continue
        if ln and not ln[0].isspace():          # 顶格行 -> 离开该块
            in_sec = False
            out.append(ln)
            continue
        m = re.match(r"^(\s+%s:)(.*)$" % re.escape(key), ln)
        if m and not done:
            out.append(f"{m.group(1)} {value}")
            done = True
        else:
            out.append(ln)
    return "\n".join(out), done

# 网格上限 0.999：融合分数常达 0.9999+，网格需覆盖到接近 1 的位置
GRID = np.concatenate([np.arange(0.30, 0.99, 0.01), np.array([0.995, 0.999])])


def parse_spec(spec: str):
    """``dataset:split`` 或 ``dataset:split@k``。"""
    ds, _, rest = spec.partition(":")
    if not rest:
        rest = "all"
    sp, _, tail = rest.partition("@")
    part = int(tail) if tail else None
    if ds not in DATASETS:
        raise ValueError(f"未知数据集 {ds!r}（可选 {sorted(DATASETS)}）")
    return ds, sp, part


def load_rows(spec: str):
    ds, sp, part = parse_spec(spec)
    rows = DATASETS[ds](sp)
    if part is not None:
        rows = sorted(rows, key=lambda r: r["path"])[part::2]
    name = f"{ds}:{sp}" + (f"@{part}" if part is not None else "")
    return rows, name


def channel_parts(rows, onnx, fine_onnx, bank_path, kk, mode, per_class, pool):
    """一次前向取出各证据通道的概率（不融合），供权重搜索复用。

    返回 (parts, detail)：``parts = [(通道名, 概率 (N,4)), ...]``；缺通道如实降级。
    """
    p4, emb = run_onnx(str(REPO / onnx), rows, progress=False)
    parts: list[tuple[str, np.ndarray]] = [("coarse", p4.astype(np.float64))]
    detail = {"channels": ["coarse"], "onnx": onnx}
    extras: dict = {"cos1": None}
    if fine_onnx and (REPO / fine_onnx).is_file():
        p12, _ = run_onnx(str(REPO / fine_onnx), rows, progress=False)
        parts.append(("fine", fine_to_coarse(p12).astype(np.float64)))
        detail["channels"].append("fine")
        detail["fine_onnx"] = fine_onnx
    if bank_path and (REPO / bank_path).is_file() and emb is not None:
        from clf4.knn import EmbeddingBank
        bank = EmbeddingBank.load(REPO / bank_path)
        q = bank.query(emb, k=kk, mode=mode, per_class=per_class, pool_k=pool)
        parts.append(("knn", np.array([x["probs"] for x in q], dtype=np.float64)))
        detail["channels"].append("knn")
        detail["bank"] = bank_path
        detail["bank_size"] = len(bank)
        # D-28：kNN 库 top-1 余弦是「这张图在库里有没有近亲」的直接度量。
        # 它即使权重为 0（不参与融合打分）也必须取出来，因为新颖度门要用它。
        cos1 = np.array([float(x["cos1"]) for x in q], dtype=np.float64)
        extras["cos1"] = cos1
        detail["knn_cos1_p05"] = round(float(np.quantile(cos1, 0.05)), 6)
        detail["knn_cos1_median"] = round(float(np.median(cos1)), 6)
    return parts, detail, extras


def weighted_from_parts(parts, weights: dict):
    """按权重融合；权重 <=0 的通道直接不参与（等价于关闭该通道）。"""
    lst = [(p, float(weights.get(n, 0.0))) for n, p in parts if float(weights.get(n, 0.0)) > 0]
    if not lst:
        raise ValueError("所有权重都为 0")
    if len(lst) == 1:
        return lst[0][0]
    return fuse_weighted(lst).astype(np.float64)


def fused_probs(rows, onnx, fine_onnx, bank_path, weights, kk, mode, per_class, pool):
    """返回 (融合概率, 四分类头概率, detail)。缺通道即如实降级，绝不静默换口径。"""
    parts, detail, extras = channel_parts(rows, onnx, fine_onnx, bank_path, kk, mode,
                                          per_class, pool)
    p4 = parts[0][1]
    if len(parts) < 2:
        detail["note"] = "可用通道 < 2，未融合，退化为四分类头"
        return p4.astype(np.float64), p4.astype(np.float64), detail, extras
    return weighted_from_parts(parts, weights), p4.astype(np.float64), detail, extras


def _ent_grid(preps):
    ent = np.concatenate([q["ent"] for q in preps])
    g = sorted({float(np.quantile(ent, q)) for q in (0.30, 0.50, 0.70, 0.85, 0.95, 0.98, 0.995, 1.0)})
    g.append(float(ent.max()) + 1e-9)          # 熵门不生效
    return sorted(set(g)), ent


def search_weights(parts_by_domain, grid_vals, floor, min_cov, verbose=True):
    """在**标定域**上搜索融合权重（绝不使用报告集）。返回 (weights, tau_conf, tau_ent, feasible, stats, info)。

    目标：池化自主准确率最大（按样本数加权），约束：每个域 selective_accuracy >= floor
    且 coverage >= min_cov。候选按「越均衡越先试」排序，因此平手时自然偏向均衡权重。
    """
    import itertools

    chans = [n for n, _ in parts_by_domain[0][1]]
    conf_grid = [float(t) for t in GRID]
    cands = []
    for combo in itertools.product(grid_vals, repeat=len(chans)):
        if sum(1 for v in combo if v > 0) < 2 or sum(combo) <= 0:
            continue
        w = dict(zip(chans, combo))
        cands.append(w)
    cands.sort(key=lambda w: (max(w.values()) - min(w.values()), tuple(w.values())))
    if verbose:
        print(f"[i] 权重搜索：{len(cands)} 个候选 x {len(conf_grid)} 个 tau_conf（标定域内）")

    best = None
    best_fallback = None
    for w in cands:
        preps, _ = [], None
        for name, parts, y in parts_by_domain:
            preps.append(prep(weighted_from_parts(parts, w), y))
        ent_grid, _ = _ent_grid(preps)
        tc, te, feas, stats = pick_operating_point(preps, conf_grid, ent_grid, floor, min_cov)
        if feas:
            n_tot = sum(s["n"] for s in stats)
            pooled = sum(s["autonomous_accuracy"] * s["n"] for s in stats) / n_tot
            key = (round(pooled, 9), round(min(s["coverage"] for s in stats), 9),
                   -round(max(w.values()) - min(w.values()), 9))
            if best is None or key > best[0]:
                best = (key, dict(w), float(tc), float(te), stats, round(pooled, 6))
        else:
            worst = min((s["selective_accuracy"] or 0.0) for s in stats)
            if best_fallback is None or worst > best_fallback[0]:
                best_fallback = (worst, dict(w), float(tc), float(te), stats, None)
    if best is not None:
        return best[1], best[2], best[3], True, best[4], {"pooled_autonomous_accuracy": best[5]}
    w, tc, te, stats, _ = best_fallback
    return w, tc, te, False, stats, {"pooled_autonomous_accuracy": None}


def prep(probs, y):
    """把每域的 (conf, ent, yhat, y) 预先算好，供二维网格搜索复用。"""
    return {"conf": probs.max(axis=1), "ent": entropy(probs),
            "yhat": probs.argmax(axis=1), "y": y, "n": int(len(y))}


def evaluate(prepped, tau_conf, tau_ent):
    conf, ent, yhat, y = prepped["conf"], prepped["ent"], prepped["yhat"], prepped["y"]
    keep = (conf >= tau_conf) & (ent <= tau_ent)
    m = summarize_metrics(y[keep], yhat[keep]) if keep.any() else {}
    sel = m.get("accuracy")
    cov = float(keep.mean())
    return {
        "n": int(len(y)),
        "coverage": cov,
        "selective_accuracy": sel,
        "selective_balanced_accuracy": m.get("balanced_accuracy"),
        "selective_macro_f1": m.get("macro_f1"),
        "all_coverage_accuracy": float((yhat == y).mean()),
        "autonomous_accuracy": float(cov * (sel or 0.0)),
        "deferred_n": int((~keep).sum()),
        "mean_confidence": float(conf.mean()),
    }


def pick_operating_point(preps, grid_conf, grid_ent, floor, min_cov):
    """二维网格搜索 (tau_conf, tau_ent)：

    目标 = **池化自主准确率**（各域 coverage x selective_accuracy 的均值）最大，
    即「在保证『答了就至少 floor 准』的前提下，尽量多答、且答对」。
    约束 = 每个标定域都要满足 selective_accuracy >= floor 且 coverage >= min_cov
    （后者防止小样本域靠 1-2 个样本虚高）。

    D-23 记录：把 tau_ent 也纳入搜索是必须的 —— 只搜 tau_conf 时，
    固定在「95% 分位」的熵阈值会变成真正的瓶颈，在 TACO 上把覆盖率压到 0.69，
    自主准确率反而低于「几乎全答」（实测 0.602 vs 0.772）。
    """
    best = None
    for tau_ent in grid_ent:
        for tau_conf in grid_conf:
            stats = [evaluate(p, tau_conf, tau_ent) for p in preps]
            if not all(s["selective_accuracy"] is not None
                       and s["selective_accuracy"] >= floor
                       and s["coverage"] >= min_cov for s in stats):
                continue
            obj = float(np.mean([s["autonomous_accuracy"] for s in stats]))
            # 同分时偏好熵阈值更松（弃权更少）者
            key = (obj, tau_ent)
            if best is None or key > best[0]:
                best = (key, float(tau_conf), float(tau_ent), stats)
    if best is None:
        # 无可行解：退化为「各域最差选择准确率最大」的点，并如实标记 feasible=False
        fallback = None
        for tau_ent in grid_ent:
            for tau_conf in grid_conf:
                stats = [evaluate(p, tau_conf, tau_ent) for p in preps]
                worst = min((s["selective_accuracy"] or 0.0) for s in stats)
                if fallback is None or worst > fallback[0]:
                    fallback = (worst, float(tau_conf), float(tau_ent), stats)
        return fallback[1], fallback[2], False, fallback[3]
    return best[1], best[2], True, best[3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="多证据融合阈值标定（review / acc-floor）")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--fine-onnx", default=DEFAULT_FINE)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--calib", default=DEFAULT_CALIB,
                    help="标定池，逗号分隔 dataset:split[@k]")
    ap.add_argument("--report", default=DEFAULT_REPORT,
                    help="报告集，逗号分隔 dataset:split[@k]")
    ap.add_argument("--objective", default="review", choices=["review", "acc-floor"])
    ap.add_argument("--target-review", type=float, default=0.10,
                    help="review 口径：目标复核率")
    ap.add_argument("--target-reject", type=float, default=0.05,
                    help="目标拒识率（熵阈值分位点）")
    ap.add_argument("--min-selective-accuracy", type=float, default=0.80,
                    help="acc-floor 口径：每个标定域的选择准确率下限")
    ap.add_argument("--min-coverage", type=float, default=0.20,
                    help="acc-floor 口径：每个标定域的覆盖率下限（防止小样本域虚高）")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-mode", default="balanced", choices=["vote", "balanced", "centroid"])
    ap.add_argument("--knn-per-class", type=int, default=3)
    ap.add_argument("--knn-pool", type=int, default=100)
    ap.add_argument("--w-coarse", type=float, default=0.35)
    ap.add_argument("--w-fine", type=float, default=0.35)
    ap.add_argument("--w-knn", type=float, default=1.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--run-id", default="", help="回填 classifier4.run_id（空则不改）")
    ap.add_argument("--fine-run-id", default="", help="回填 classifier4.fine_run_id（空则不改）")
    ap.add_argument("--search-weights", action="store_true",
                    help="acc-floor 口径下额外在标定域搜索融合权重（不看报告集）")
    ap.add_argument("--novelty-quantile", type=float, default=0.05,
                    help="新颖度门阈值取标定域 kNN top-1 余弦的该分位（越小越宽松）")
    ap.add_argument("--weight-grid", default="0,0.25,0.5,0.75,1.0",
                    help="权重候选值，逗号分隔")
    args = ap.parse_args(argv)

    if not (REPO / args.onnx).is_file():
        print(f"[X] ONNX 不存在：{args.onnx}", file=sys.stderr)
        return 2
    weights = {"coarse": args.w_coarse, "fine": args.w_fine, "knn": args.w_knn}
    kw = dict(kk=args.knn_k, mode=args.knn_mode, per_class=args.knn_per_class,
              pool=args.knn_pool)
    t0 = time.time()

    calib_specs = [s.strip() for s in args.calib.split(",") if s.strip()]
    report_specs = [s.strip() for s in args.report.split(",") if s.strip()]
    weight_search_info = None
    if args.search_weights and args.objective == "acc-floor":
        # 权重搜索路径：每域只前向一次，取各通道概率，再在权重网格上复用
        parts_by_domain, calib_detail, cos_arrays = [], None, []
        for spec in calib_specs:
            rows, name = load_rows(spec)
            parts, detail, extras = channel_parts(rows, args.onnx, args.fine_onnx,
                                                  args.bank, **kw)
            if extras.get("cos1") is not None:
                cos_arrays.append(extras["cos1"])
            y = np.array([r["coarse"] for r in rows], dtype=np.int64)
            parts_by_domain.append((name, parts, y))
            calib_detail = calib_detail or detail
            print(f"[i] 标定域 {name:<22} n={len(y)}  通道={detail['channels']}")
        grid_vals = [float(x) for x in args.weight_grid.split(",") if x.strip()]
        weights, tau_conf, tau_ent, feasible, calib_stats, weight_search_info = search_weights(
            parts_by_domain, grid_vals, args.min_selective_accuracy, args.min_coverage)
        calib_domains = [(n, weighted_from_parts(p, weights), y) for n, p, y in parts_by_domain]
        preps = [prep(p, y) for _, p, y in calib_domains]
        print(f"[i] 搜索到权重 {weights}  tau_conf={tau_conf:.6f}  tau_entropy={tau_ent:.6f}  "
              f"可行={feasible}")
    else:
        calib_domains, calib_detail, cos_arrays = [], None, []
        for spec in calib_specs:
            rows, name = load_rows(spec)
            probs, _, detail, extras = fused_probs(rows, args.onnx, args.fine_onnx,
                                                   args.bank, weights, **kw)
            if extras.get("cos1") is not None:
                cos_arrays.append(extras["cos1"])
            y = np.array([r["coarse"] for r in rows], dtype=np.int64)
            calib_domains.append((name, probs, y))
            calib_detail = calib_detail or detail
            print(f"[i] 标定域 {name:<22} n={len(y)}")

        preps = [prep(p, y) for _, p, y in calib_domains]
        ent_c = np.concatenate([q["ent"] for q in preps])
        conf_c = np.concatenate([q["conf"] for q in preps])

    if weight_search_info is None and args.objective == "review":
        tau_conf = float(np.quantile(conf_c, args.target_review))
        tau_ent = float(np.quantile(ent_c, 1.0 - args.target_reject))
        feasible = True
        calib_stats = [evaluate(q, tau_conf, tau_ent) for q in preps]
    elif weight_search_info is not None:
        pass                      # 搜索路径已定 tau 与统计量
    else:
        # 熵阈值候选：从「几乎全弃权」到「完全不设熵门」的单调网格
        ent_grid = sorted({float(np.quantile(ent_c, q))
                           for q in (0.30, 0.50, 0.70, 0.85, 0.95, 0.98, 0.995, 1.0)})
        ent_grid.append(float(ent_c.max()) + 1e-9)          # 熵门不生效
        conf_grid = [float(t) for t in GRID]
        tau_conf, tau_ent, feasible, calib_stats = pick_operating_point(
            preps, conf_grid, sorted(set(ent_grid)),
            args.min_selective_accuracy, args.min_coverage)

    report_domains = []
    for spec in report_specs:
        rows, name = load_rows(spec)
        probs, p4, detail, _extras = fused_probs(rows, args.onnx, args.fine_onnx,
                                                 args.bank, weights, **kw)
        y = np.array([r["coarse"] for r in rows], dtype=np.int64)
        rec = evaluate(prep(probs, y), tau_conf, tau_ent)
        rec["coarse_only_accuracy"] = float((p4.argmax(axis=1) == y).mean())
        print(f"[i] 报告域 {name:<22} n={len(y)}")
        report_domains.append((name, rec))

    # ---- D-28 新颖度门：只用**标定域**拟合，取 kNN top-1 余弦的低分位点 ----
    cos_pool = (np.concatenate(cos_arrays) if cos_arrays else None)
    novelty_cos = (float(np.quantile(cos_pool, args.novelty_quantile))
                   if cos_pool is not None and cos_pool.size else None)
    if novelty_cos is not None:
        print(f"[i] 新颖度门 novelty_cos={novelty_cos:.4f}"
              f"（标定域 kNN cos1 的 {args.novelty_quantile:.0%} 分位，n={cos_pool.size}）"
              f"  median={float(np.median(cos_pool)):.4f}")

    pooled_cov = float(np.mean([s["coverage"] for s in calib_stats]))
    out = {
        "novelty_cos": novelty_cos,
        "novelty_quantile": args.novelty_quantile,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schema": "evidence_calibration/1.1.0",
        "objective": args.objective,
        "feasible": bool(feasible),
        "onnx": args.onnx, "fine_onnx": args.fine_onnx, "bank": args.bank,
        "weights": weights,
        "weight_search": weight_search_info,
        "knn": {"k": args.knn_k, "mode": args.knn_mode,
                "per_class": args.knn_per_class, "pool": args.knn_pool},
        "target_review_rate": args.target_review,
        "target_reject_rate": args.target_reject,
        "min_selective_accuracy": args.min_selective_accuracy,
        "min_coverage": args.min_coverage,
        "tau_conf": tau_conf, "tau_entropy": tau_ent,
        "calibration_detail": calib_detail,
        "calib_domains": {n: s for (n, _, _), s in zip(calib_domains, calib_stats)},
        "pooled_calib_coverage": pooled_cov,
        "report_domains": {n: s for n, s in report_domains},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    tag = "" if feasible else "  [!] 无可行解，已退化为「各域最差选择准确率最大」的 tau"
    print(f"\n[i] 口径 {args.objective}{tag}")
    print(f"[i] 通道 {calib_detail['channels']}  画像库 {calib_detail.get('bank_size', '-')}")
    print(f"[i] tau_conf={tau_conf:.6f}  tau_entropy={tau_ent:.6f}")
    print(f"\n{'域':<24}{'n':>6}{'覆盖':>9}{'选择准确':>10}{'自主准确':>10}{'弃权':>7}")
    for name, s in out["calib_domains"].items():
        print(f"{name + ' [标定]':<24}{s['n']:>6}{s['coverage']:>9.4f}"
              f"{(s['selective_accuracy'] or 0):>10.4f}{s['autonomous_accuracy']:>10.4f}"
              f"{s['deferred_n']:>7}")
    for name, s in out["report_domains"].items():
        print(f"{name + ' [报告]':<24}{s['n']:>6}{s['coverage']:>9.4f}"
              f"{(s['selective_accuracy'] or 0):>10.4f}{s['autonomous_accuracy']:>10.4f}"
              f"{s['deferred_n']:>7}")
    print(f"\n[i] 已写 {out_path}  耗时 {out['elapsed_s']}s")

    if args.write_config:
        txt = CONFIG.read_text(encoding="utf-8")
        # D-27：凡是「标定产物与服务的连接点」都要一起回填，否则重训一次就悄悄回退到旧模型
        # （只写 tau 不写 onnx_path 时，服务会用新 tau 去卡旧模型的分数分布）。
        plan: list[tuple[str, str]] = [
            ("tau_conf", f"{tau_conf:.4f}"),
            ("tau_entropy", f"{tau_ent:.4f}"),
            ("calibrated", "true"),
            ("onnx_path", args.onnx),
        ]
        if args.fine_onnx:
            plan.append(("fine_onnx_path", args.fine_onnx))
        if args.bank:
            plan.append(("knn_bank", args.bank))
        if args.run_id:
            plan.append(("run_id", args.run_id))
        if args.fine_run_id:
            plan.append(("fine_run_id", args.fine_run_id))
        if novelty_cos is not None:
            plan.append(("memory_novelty_cos", f"{novelty_cos:.4f}"))
        if weight_search_info is not None:
            # D-25：权重搜索的结果必须一并回填，否则"标定用 A 权重、服务用 B 权重"
            # 就重现 D-22 那类口径漂移（标出来的 tau 属于另一条分数分布）。
            for key, wk in (("fuse_w_coarse", "coarse"), ("fuse_w_fine", "fine"),
                            ("fuse_w_knn", "knn")):
                plan.append((key, f"{float(weights.get(wk, 0.0)):.4f}"))
        txt2, hits = txt, []
        for key, val in plan:
            txt2, ok = replace_in_section(txt2, "classifier4", key, val)
            hits.append(f"{key}{'=ok' if ok else '=MISS'}")
            if not ok:
                print(f"[!] classifier4.{key} 未匹配到，未写入该键", file=sys.stderr)
        if txt2 == txt:
            print("[!] 配置未发生任何改动，未写入", file=sys.stderr)
            return 2
        CONFIG.write_text(txt2, encoding="utf-8", newline="\n")
        print(f"[i] 已回填 {CONFIG}  " + " ".join(hits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())