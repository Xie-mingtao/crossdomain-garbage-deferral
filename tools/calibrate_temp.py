"""tools/calibrate_temp - 温度标定（T-L10 B）。

问题
----
四分类头在库内 test 上 acc 很高，但 softmax 置信度**系统性偏高**（过度自信）：
把 0.60 的阈值当"可靠"用，用户拿到的是"错了也很自信"的结论。
温度标定（Guo et al., 2017）只引入一个标量 T：

    p_T(y|x) = softmax(logits / T)

T > 1 压低过度自信，T < 1 抬高不足自信；argmax 不变，所以**准确率一点不动**，
只改概率口径（ECE / NLL）。

口径
----
- 拟合集：data4/splits/samples4v3.csv 的 **val** 划分（默认 2000 张，确定性抽样），
  训练池（train）未参与，模型没见过；test 完全不碰。
- 目标：最小化 logits_coarse 的 NLL；T 在 log 网格上粗搜 + 局部黄金分割细化。
- 报告：ECE(15 bins) before/after、NLL before/after、acc before/after（必须相等）。

产物
----
- artifacts/clf4/tables/T-L10_temperature.json（论文表 T-L10 的 B 行）
- artifacts/clf4/novelty/temp.json（服务端回填用，单标量）

用法
----
    python -m tools.calibrate_temp
    python -m tools.calibrate_temp --limit 500 --no-cache   # 烟测

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_ONNX = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_CACHE = "artifacts/clf4/novelty/val_features.npz"
DEFAULT_TABLE = "artifacts/clf4/tables/T-L10_temperature.json"
DEFAULT_TEMP = "artifacts/clf4/novelty/temp.json"
DEFAULT_N = 2000
DEFAULT_SEED = 0
T_MIN, T_MAX = 0.05, 20.0


# ---------------------------------------------------------------- 数值
def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """平均负对数似然（自然对数）。温度只除 logits，不碰标签。"""
    t = float(temperature)
    if not np.isfinite(t) or t <= 0:
        raise ValueError(f"温度必须为正有限数，收到 {temperature!r}")
    p = softmax(np.asarray(logits, dtype=np.float64) / t)
    yy = np.asarray(y, dtype=np.int64)
    picked = np.clip(p[np.arange(yy.shape[0]), yy], 1e-12, None)
    return float(-np.mean(np.log(picked)))


def accuracy(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """T>0 时 argmax 与 T 无关；此处显式算出来供"accuracy unchanged"自检。"""
    p = softmax(np.asarray(logits, dtype=np.float64) / float(temperature))
    return float(np.mean(np.argmax(p, axis=1) == np.asarray(y, dtype=np.int64)))


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    """Expected Calibration Error（等宽分箱，置信度=top-1 概率）。"""
    p = np.asarray(probs, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == yy).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    total = float(yy.shape[0]) or 1.0
    ece_val = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": round(float(lo), 4), "hi": round(float(hi), 4),
                         "n": 0, "conf": None, "acc": None, "gap": None})
            continue
        c = float(conf[mask].mean())
        a = float(correct[mask].mean())
        gap = abs(c - a)
        ece_val += (n / total) * gap
        bins.append({"lo": round(float(lo), 4), "hi": round(float(hi), 4), "n": n,
                     "conf": round(c, 6), "acc": round(a, 6), "gap": round(gap, 6)})
    return {"ece": round(float(ece_val), 6), "n_bins": int(n_bins), "bins": bins}


# ---------------------------------------------------------------- 拟合
def fit_temperature(logits: np.ndarray, y: np.ndarray, t_min: float = T_MIN,
                    t_max: float = T_MAX, grid: int = 300) -> dict:
    """最小化 NLL 求 T。粗网格（log 空间）+ 局部黄金分割细化，避免非凸导致跑偏。"""
    grid_ts = np.geomspace(t_min, t_max, grid)
    vals = np.asarray([nll(logits, y, t) for t in grid_ts], dtype=np.float64)
    best = int(np.argmin(vals))
    lo = grid_ts[max(0, best - 1)]
    hi = grid_ts[min(grid - 1, best + 1)]
    # 黄金分割（NLL 在 T 上通常单峰；只做局部细化）
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = float(lo), float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll(logits, y, c), nll(logits, y, d)
    for _ in range(80):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(logits, y, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(logits, y, d)
        if (b - a) < 1e-6:
            break
    t_best = float((a + b) / 2.0)
    if nll(logits, y, t_best) > float(vals[best]):
        t_best = float(grid_ts[best])
    return {"T": round(t_best, 6), "nll": nll(logits, y, t_best),
            "grid_T": [float(grid_ts[best]), int(best)]}


# ---------------------------------------------------------------- 数据
def _domain_rows(samples: str, spec: str, seed: int = DEFAULT_SEED) -> list[dict]:
    """解析 dataset:split[:n]，返回该域行（rel_path 排序后确定性抽样 n 张）。"""
    from tools.novelty_bank import read_samples

    parts = str(spec).split(":")
    if len(parts) < 2:
        raise ValueError(f"域格式应为 dataset:split[:n]，收到 {spec!r}")
    ds, sp = parts[0], parts[1]
    n = int(parts[2]) if len(parts) > 2 and parts[2] else 0
    rows = [r for r in read_samples(samples)
            if r.get("dataset") == ds and r.get("split") == sp
            and (REPO / str(r.get("rel_path") or "")).is_file()]
    if not rows:
        raise ValueError(f"域 {ds}:{sp} 无可用样本")
    rows.sort(key=lambda r: str(r.get("rel_path") or ""))
    if n and len(rows) > n:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.permutation(len(rows))[:n])
        rows = [rows[int(i)] for i in idx]
    return rows


def load_val_features(onnx: str, samples: str, n: int = DEFAULT_N, seed: int = DEFAULT_SEED,
                      cache: str = DEFAULT_CACHE, image_size: int = 224,
                      batch_size: int = 64, use_cache: bool = True,
                      progress: bool = True) -> dict:
    """val 子集（n 张，确定性抽样）的 logits + embedding；带 npz 缓存（签名不合就重算）。"""
    from tools.novelty_bank import embed_images, sample_rows

    rows = sample_rows(samples, split="val", n=n, seed=seed)
    if not rows:
        raise ValueError(f"{samples} 的 val 划分为空")
    signature = f"{onnx}|{samples}|val|{n}|{seed}|{image_size}"
    cache_p = REPO / cache
    if use_cache and cache_p.is_file():
        try:
            data = np.load(cache_p, allow_pickle=False)
            if str(data["signature"]) == signature and int(data["logits"].shape[0]) == len(rows):
                return {"rows": rows, "logits": np.asarray(data["logits"], dtype=np.float32),
                        "emb": np.asarray(data["emb"], dtype=np.float32),
                        "cache_hit": True, "signature": signature}
        except Exception:                                        # noqa: BLE001
            pass
    feats = embed_images(onnx, [str(REPO / r["rel_path"]) for r in rows],
                         image_size=image_size, batch_size=batch_size, progress=progress)
    if use_cache:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_p, logits=feats["logits"].astype(np.float32),
                            emb=feats["emb"].astype(np.float16),
                            signature=np.asarray(signature))
    return {"rows": rows, "logits": feats["logits"], "emb": feats["emb"],
            "cache_hit": False, "signature": signature}


def calibrate(onnx: str = DEFAULT_ONNX, samples: str = DEFAULT_SAMPLES, n: int = DEFAULT_N,
              seed: int = DEFAULT_SEED, cache: str = DEFAULT_CACHE,
              table: str = DEFAULT_TABLE, temp: str = DEFAULT_TEMP,
              image_size: int = 224, batch_size: int = 64, use_cache: bool = True,
              split_holdout: bool = True, progress: bool = True,
              domains: tuple = ("household30:test:600",)) -> dict:
    t0 = time.time()
    feats = load_val_features(onnx, samples, n=n, seed=seed, cache=cache,
                              image_size=image_size, batch_size=batch_size,
                              use_cache=use_cache, progress=progress)
    logits = np.asarray(feats["logits"], dtype=np.float64)
    y = np.asarray([int(r["category_id"]) for r in feats["rows"]], dtype=np.int64)
    print(f"[i] val n={len(y)}（cache_hit={feats['cache_hit']}），拟合温度 ...", flush=True)
    fit = fit_temperature(logits, y)
    temp_t = float(fit["T"])

    probs_before = softmax(logits)
    probs_after = softmax(logits / temp_t)
    acc_before = accuracy(logits, y, 1.0)
    acc_after = accuracy(logits, y, temp_t)
    ece_before = ece(probs_before, y)
    ece_after = ece(probs_after, y)
    nll_before = nll(logits, y, 1.0)
    nll_after = nll(logits, y, temp_t)
    if abs(acc_before - acc_after) > 1e-12:
        raise RuntimeError(f"温度标定改变了准确率：{acc_before} vs {acc_after}（不应发生）")

    # 诊断：ECE 最优 T（与 NLL 最优可能不同；只报告，不改主口径）
    grid = np.geomspace(0.5, 3.0, 251)
    ece_grid = np.asarray([ece(softmax(logits / t), y)["ece"] for t in grid])
    i_ece = int(np.argmin(ece_grid))
    t_ece = float(grid[i_ece])
    diagnostics = {
        "T_ece_optimal": round(t_ece, 6),
        "ece_at_T_ece_optimal": float(ece_grid[i_ece]),
        "nll_at_T_ece_optimal": round(nll(logits, y, t_ece), 6),
        "note": ("校验：分布内 val 已基本校准（ECE 很低）；NLL 最优 T 会整体降置信度，"
                 "可能把高分箱压成欠自信、使 ECE 略升。主口径按规格取 NLL 最优 T；"
                 "ECE 最优值仅作诊断。"),
    }

    # 跨域新照片域：只用拟合好的 T 做前向评估（不参与拟合）
    domain_checks = {}
    for spec in domains or ():
        try:
            drows = _domain_rows(samples, spec, seed=seed)
            from tools.novelty_bank import embed_images

            dfeat = embed_images(onnx, [str(REPO / r["rel_path"]) for r in drows],
                                 image_size=image_size, batch_size=batch_size,
                                 progress=progress)
            dlog = np.asarray(dfeat["logits"], dtype=np.float64)
            dy = np.asarray([int(r["category_id"]) for r in drows], dtype=np.int64)
            pb = softmax(dlog)
            pa = softmax(dlog / temp_t)
            domain_checks[spec] = {
                "n": int(len(dy)),
                "accuracy": round(accuracy(dlog, dy, 1.0), 6),
                "ece_before": ece(pb, dy)["ece"], "ece_after": ece(pa, dy)["ece"],
                "nll_before": round(nll(dlog, dy, 1.0), 6),
                "nll_after": round(nll(dlog, dy, temp_t), 6),
                "confidence_mean_before": round(float(pb.max(axis=1).mean()), 6),
                "confidence_mean_after": round(float(pa.max(axis=1).mean()), 6),
            }
            print(f"[i] 跨域 {spec}: n={len(dy)} ECE {domain_checks[spec]['ece_before']} -> "
                  f"{domain_checks[spec]['ece_after']}", flush=True)
        except (ValueError, FileNotFoundError) as exc:
            domain_checks[spec] = {"error": str(exc)}

    holdout = None
    if split_holdout and len(y) >= 200:
        half = len(y) // 2
        idx = np.arange(len(y))
        if feats["cache_hit"]:
            # 缓存命中时 rows 已是同一确定性样本；仍按行序对半分（无放回、可复现）
            pass
        fit_idx, ev_idx = idx[:half], idx[half:]
        fit2 = fit_temperature(logits[fit_idx], y[fit_idx])
        pb2 = softmax(logits[ev_idx])
        pa2 = softmax(logits[ev_idx] / float(fit2["T"]))
        holdout = {"n_fit": int(len(fit_idx)), "n_eval": int(len(ev_idx)),
                   "T": round(float(fit2["T"]), 6),
                   "ece_before": ece(pb2, y[ev_idx])["ece"],
                   "ece_after": ece(pa2, y[ev_idx])["ece"],
                   "nll_before": round(nll(logits[ev_idx], y[ev_idx], 1.0), 6),
                   "nll_after": round(nll(logits[ev_idx], y[ev_idx], float(fit2["T"])), 6)}
        print(f"[i] 对半留出复核：T={holdout['T']} ECE {holdout['ece_before']} -> "
              f"{holdout['ece_after']}", flush=True)

    payload = {
        "tool": "tools/calibrate_temp", "method": "temperature_scaling",
        "onnx": onnx, "samples": samples, "split": "val", "n": int(len(y)),
        "seed": int(seed), "cache_hit": bool(feats["cache_hit"]),
        "T": round(temp_t, 6),
        "fit_target": "nll_logits_coarse", "fit_search": "log-grid 300 + golden-section",
        "nll_before": round(nll_before, 6), "nll_after": round(nll_after, 6),
        "nll_delta": round(nll_after - nll_before, 6),
        "ece_before": ece_before["ece"], "ece_after": ece_after["ece"],
        "ece_delta": round(ece_after["ece"] - ece_before["ece"], 6),
        "ece_bins": ece_before["n_bins"],
        "accuracy_before": round(acc_before, 6), "accuracy_after": round(acc_after, 6),
        "accuracy_unchanged": bool(abs(acc_before - acc_after) <= 1e-12),
        "confidence_mean_before": round(float(probs_before.max(axis=1).mean()), 6),
        "confidence_mean_after": round(float(probs_after.max(axis=1).mean()), 6),
        "reliability_before": ece_before["bins"], "reliability_after": ece_after["bins"],
        "holdout_check": holdout,
        "diagnostics": diagnostics,
        "domain_checks": domain_checks,
        "notes": ("主口径按任务规格：在 val 上最小化 logits_coarse 的 NLL 拟合 T，"
                  "准确率不变（argmax 不变）；ECE 的变化如实报告，不粉饰。"
                  "domain_checks 用同一个 T 在未见跨域新照片域上评估（不参与拟合）。"),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    table_p = REPO / table
    table_p.parent.mkdir(parents=True, exist_ok=True)
    table_p.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8")
    temp_p = REPO / temp
    temp_p.parent.mkdir(parents=True, exist_ok=True)
    temp_p.write_text(json.dumps({
        "T": payload["T"], "onnx": onnx, "samples": samples, "split": "val",
        "n": payload["n"], "nll_before": payload["nll_before"],
        "nll_after": payload["nll_after"], "ece_before": payload["ece_before"],
        "ece_after": payload["ece_after"], "accuracy": payload["accuracy_after"],
        "fit_target": payload["fit_target"],
        # 服务端可二选一：主 T（规格=最小化 NLL）；备选 T（最小化 ECE）。
        "T_alt_ece_optimal": payload["diagnostics"]["T_ece_optimal"],
        "ece_at_T_alt": payload["diagnostics"]["ece_at_T_ece_optimal"],
        "nll_at_T_alt": payload["diagnostics"]["nll_at_T_ece_optimal"],
        "calibrated_at": payload["calibrated_at"]}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(f"[i] T={payload['T']}  NLL {payload['nll_before']} -> {payload['nll_after']}  "
          f"ECE {payload['ece_before']} -> {payload['ece_after']}  "
          f"acc={payload['accuracy_after']}", flush=True)
    print(f"[i] 已写 {table_p}")
    print(f"[i] 已写 {temp_p}")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="温度标定（最小化 val NLL，报告 ECE）")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--limit", type=int, default=DEFAULT_N, help="val 抽样张数（0=全部）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--temp", default=DEFAULT_TEMP)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--domain", action="append", default=[],
                    help="跨域评估域 dataset:split[:n]，可重复；默认 household30:test:600")
    ap.add_argument("--no-domain", action="store_true", help="跳过跨域评估")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        domains = () if args.no_domain else tuple(
            args.domain or ["household30:test:600"])
        calibrate(args.onnx, args.samples, n=args.limit, seed=args.seed, cache=args.cache,
                  table=args.table, temp=args.temp, image_size=args.image_size,
                  batch_size=args.batch_size, use_cache=not args.no_cache,
                  progress=not args.quiet, domains=domains)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
