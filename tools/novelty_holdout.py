"""构建并评测判别性开放集 holdout（T-A2）。

目的
----
增量门禁里的 ``new_class`` 取自候选池 accepted 样本，这些样本仍有四类
``auto_label``。当四类准确率接近饱和时，它只能证明「没有明显退步」，不能证明
模型对新类会拒识。本工具补一份独立、可复现的开放集证据：

- 参考库：``samples4v3.csv`` 的 train 划分，按类分层固定抽样；
- 已知集：val 划分固定抽样，与训练参考不重叠；
- 真 OOD：TACO 中所有标注类别均无法映射到四类的真实场景图；
- 合成 OOD：固定种子生成的噪声/纯色/线条图，单独报告，不混入真 OOD 主指标。

每个模型独立拟合相同预算的未中心化 PCA-128 参考库，以 top-1 余弦作为新颖度分数。
阈值取已知集误拒不超过 ``--false-reject-max`` 的经验分位点，比较旧/新模型的
OOD 召回与 AUROC。这里没有提出新算法；它只是给系统门禁补一个不饱和、可审计的
评测口径，产物可复算，不读取或修改生产 ``current.json``。

用法
----
    python -m tools.novelty_holdout
    python -m tools.novelty_holdout --old-onnx <baseline.onnx> --new-onnx <auto.onnx> \
        --out artifacts/clf4/tables/T-A2_novelty_holdout.json

退出码：0 成功；2 输入非法/样本不足/模型不可读。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_OLD = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_NEW = "artifacts/clf4/models/auto/current.json"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_OUT = "artifacts/clf4/tables/T-A2_novelty_holdout.json"
DEFAULT_SYNTH = ".tmp/ood_synth"


def _abs(path):
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def _relative(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return str(p)


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _model_from_pointer(path):
    p = _abs(path)
    if p.suffix.lower() != ".json":
        return p
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("模型指针不可读：%s (%s)" % (p, exc)) from exc
    onnx = payload.get("onnx")
    if not onnx:
        raise ValueError("模型指针缺少 onnx：%s" % p)
    return _abs(onnx)


def auroc(positive_scores, negative_scores):
    """AUROC（正类分数越高越像正类；并列按 0.5 计）。"""
    pos = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return None
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    u = float(ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2.0)
    return u / float(pos.size * neg.size)


def select_threshold(known_cos, false_reject_max=0.03):
    """在已知集误拒预算内取最宽松阈值；分数低于阈值判为新颖。"""
    known = np.sort(np.asarray(known_cos, dtype=np.float64).reshape(-1))
    if known.size == 0:
        raise ValueError("已知集为空，无法选阈值")
    budget = float(false_reject_max)
    if not (0.0 <= budget < 1.0):
        raise ValueError("false_reject_max 必须在 [0, 1) 内")
    allowed = int(np.floor(budget * known.size + 1e-12))
    allowed = min(max(allowed, 0), known.size - 1)
    return float(known[allowed])


def bootstrap_ci(ood_scores, known_scores, tau, n_boot=500, seed=0):
    """OOD 召回与 AUROC 的 95% bootstrap 区间（余弦越低越新颖）。"""
    ood = np.asarray(ood_scores, dtype=np.float64).reshape(-1)
    known = np.asarray(known_scores, dtype=np.float64).reshape(-1)
    if ood.size == 0 or known.size == 0:
        return {"reject_rate": None, "auroc": None, "n_boot": 0}
    if int(n_boot) <= 0:
        return {"reject_rate": None, "auroc": None, "n_boot": 0}
    rng = np.random.default_rng(int(seed))
    recalls, aucs = [], []
    for _ in range(int(n_boot)):
        oi = rng.integers(0, ood.size, size=ood.size)
        ki = rng.integers(0, known.size, size=known.size)
        o = ood[oi]
        k = known[ki]
        recalls.append(float(np.mean(o < tau)))
        aucs.append(auroc(-o, -k))
    return {
        "reject_rate": [float(np.quantile(recalls, 0.025)),
                        float(np.quantile(recalls, 0.975))],
        "auroc": [float(np.quantile(aucs, 0.025)),
                  float(np.quantile(aucs, 0.975))],
        "n_boot": int(n_boot),
    }


def summarize_scores(known_cos, ood_groups, false_reject_max=0.03,
                     n_boot=500, seed=0):
    """给定已知/OOD 余弦，返回阈值、误拒、各 OOD 组召回与 AUROC。"""
    known = np.asarray(known_cos, dtype=np.float64).reshape(-1)
    tau = select_threshold(known, false_reject_max)
    false_reject = float(np.mean(known < tau)) if known.size else None
    groups = {}
    for name, values in ood_groups.items():
        vals = np.asarray(values, dtype=np.float64).reshape(-1)
        groups[name] = {
            "n": int(vals.size),
            "reject_rate": (float(np.mean(vals < tau)) if vals.size else None),
            "auroc": auroc(-vals, -known),
            "cos_mean": float(vals.mean()) if vals.size else None,
            "cos_p50": float(np.median(vals)) if vals.size else None,
            "cos_p05": float(np.quantile(vals, 0.05)) if vals.size else None,
            "cos_p95": float(np.quantile(vals, 0.95)) if vals.size else None,
            "ci95": bootstrap_ci(vals, known, tau, n_boot=n_boot, seed=seed),
        }
    return {
        "tau_cos": tau,
        "false_reject_max": float(false_reject_max),
        "known_false_reject": false_reject,
        "known_n": int(known.size),
        "groups": groups,
    }


def _sample_paths(paths, n, seed):
    paths = sorted(str(p) for p in paths)
    if not n or n >= len(paths):
        return paths
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.permutation(len(paths))[:int(n)])
    return [paths[int(i)] for i in idx]


def _cos1(ref_z, query_z):
    sims = np.asarray(query_z, dtype=np.float32) @ np.asarray(ref_z, dtype=np.float32).T
    return np.max(sims, axis=1).astype(np.float64)


def evaluate_model(onnx, ref_paths, known_paths, ood_groups, pca_dim=128,
                   image_size=224, batch_size=64, progress=True,
                   n_boot=500, seed=0):
    """单模型开放集评测：独立参考库 + top-1 余弦。"""
    from tools.novelty_bank import embed_images, fit_pca, project_emb

    all_paths = list(ref_paths) + list(known_paths)
    slices = {"ref": (0, len(ref_paths))}
    cursor = len(ref_paths) + len(known_paths)
    for name, paths in ood_groups.items():
        all_paths.extend(paths)
        slices[name] = (cursor, cursor + len(paths))
        cursor += len(paths)
    cursor = len(ref_paths)
    known_slice = (cursor, cursor + len(known_paths))

    feats = embed_images(onnx, all_paths, image_size=image_size,
                         batch_size=batch_size, progress=progress)
    emb = np.asarray(feats["emb"], dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(all_paths):
        raise RuntimeError("embedding 输出异常：%s（期望 %d 行）" % (emb.shape, len(all_paths)))
    ref_emb = emb[slices["ref"][0]:slices["ref"][1]]
    known_emb = emb[known_slice[0]:known_slice[1]]
    dim = max(1, min(int(pca_dim), len(ref_emb), emb.shape[1]))
    mean, comp, pca_stats = fit_pca(ref_emb, dim, centre=False)
    ref_z = project_emb(ref_emb, mean, comp)
    known_z = project_emb(known_emb, mean, comp)
    known_cos = _cos1(ref_z, known_z)
    ood_cos = {}
    for name, paths in ood_groups.items():
        lo, hi = slices[name]
        if hi > lo:
            ood_cos[name] = _cos1(ref_z, project_emb(emb[lo:hi], mean, comp))
        else:
            ood_cos[name] = np.zeros(0, dtype=np.float64)
    return {"known_cos": known_cos, "ood_cos": ood_cos,
            "pca": pca_stats, "embed_dim": int(emb.shape[1]),
            "bootstrap": {"n_boot": int(n_boot), "seed": int(seed)}}


def build_holdout(old_onnx=DEFAULT_OLD, new_onnx=DEFAULT_NEW, samples=DEFAULT_SAMPLES,
                  out=DEFAULT_OUT, ref_per_class=250, known_n=500, max_ood=0,
                  synth_n=200, synth_dir=DEFAULT_SYNTH, pca_dim=128, seed=0,
                  false_reject_max=0.03, image_size=224, batch_size=64,
                  progress=True, n_boot=500):
    """构建固定 holdout，评测旧/新模型并写 JSON。"""
    from tools.calibrate_novelty import make_synthetic, taco_unresolved_images
    from tools.novelty_bank import collect_split, sample_rows

    t0 = time.time()
    old_path = _model_from_pointer(old_onnx)
    new_path = _model_from_pointer(new_onnx)
    for label, path in (("old", old_path), ("new", new_path)):
        if not path.is_file():
            raise FileNotFoundError("%s ONNX 不存在：%s" % (label, path))

    ref_rows = collect_split(samples, split="train", per_class=int(ref_per_class), seed=int(seed))
    known_rows = sample_rows(samples, split="val", n=int(known_n), seed=int(seed) + 1)
    ref_sha = {str(r.get("sha1") or "") for r in ref_rows}
    known_rows = [r for r in known_rows if str(r.get("sha1") or "") not in ref_sha]
    if len(ref_rows) < 32 or not known_rows:
        raise ValueError("参考库或已知集为空，无法评测")
    ref_paths = [str(_abs(r["path"])) for r in ref_rows]
    known_paths = [str(_abs(r["rel_path"])) for r in known_rows]

    taco = taco_unresolved_images(samples)
    if taco.get("error"):
        raise ValueError("TACO unresolved 不可用：%s" % taco["error"])
    taco_paths = [str(_abs(r)) for r in taco.get("pure") or []]
    taco_paths = _sample_paths(taco_paths, int(max_ood), int(seed) + 2)
    if not taco_paths:
        raise ValueError("TACO unresolved 为空，无法构建真 OOD 集")
    synth_paths = [] if int(synth_n) <= 0 else make_synthetic(
        synth_dir, n=int(synth_n), seed=int(seed) + 3, size=int(image_size))
    ood_groups = {"taco_unresolved": taco_paths}
    if synth_paths:
        ood_groups["synthetic"] = list(synth_paths)

    models = {}
    for name, path in (("old", old_path), ("new", new_path)):
        if progress:
            print("[i] %s: %s" % (name, _relative(path)), flush=True)
        result = evaluate_model(path, ref_paths, known_paths, ood_groups,
                                pca_dim=pca_dim, image_size=image_size,
                                batch_size=batch_size, progress=progress,
                                n_boot=n_boot, seed=int(seed) + 10)
        result["summary"] = summarize_scores(result["known_cos"], result["ood_cos"],
                                             false_reject_max=false_reject_max,
                                             n_boot=n_boot, seed=int(seed) + 10)
        models[name] = result

    def metric(name, group, key):
        return (((models.get(name) or {}).get("summary") or {}).get("groups", {})
                .get(group) or {}).get(key)

    comparison = {}
    for group in ood_groups:
        old_recall = metric("old", group, "reject_rate")
        new_recall = metric("new", group, "reject_rate")
        old_auc = metric("old", group, "auroc")
        new_auc = metric("new", group, "auroc")
        comparison[group] = {
            "reject_rate_old": old_recall,
            "reject_rate_new": new_recall,
            "reject_rate_delta": (None if old_recall is None or new_recall is None
                                  else round(float(new_recall) - float(old_recall), 6)),
            "auroc_old": old_auc,
            "auroc_new": new_auc,
            "auroc_delta": (None if old_auc is None or new_auc is None
                            else round(float(new_auc) - float(old_auc), 6)),
        }

    public_models = {}
    for name, result in models.items():
        public_models[name] = {"summary": result["summary"], "pca": result["pca"],
                               "embed_dim": result["embed_dim"],
                               "bootstrap": result["bootstrap"]}

    payload = {
        "schema_version": 1,
        "tool": "tools/novelty_holdout",
        "purpose": "判别性开放集 holdout；补足饱和 new_class 分类指标，不改生产门禁",
        "status": "diagnostic_only",
        "old_onnx": _relative(old_path),
        "new_onnx": _relative(new_path),
        "old_sha256": _sha256(old_path),
        "new_sha256": _sha256(new_path),
        "old_bytes": int(old_path.stat().st_size),
        "new_bytes": int(new_path.stat().st_size),
        "samples_csv": _relative(_abs(samples)),
        "seed": int(seed),
        "selection": {
            "ref_split": "train",
            "ref_per_class": int(ref_per_class),
            "ref_n": len(ref_paths),
            "known_split": "val",
            "known_n": len(known_paths),
            "taco_rule": "全部标注类别均 unresolved 的 TACO 原图，排除已产出训练 crop 的来源",
            "taco_n_available": len(taco.get("pure") or []),
            "taco_n_used": len(taco_paths),
            "synthetic_n": len(synth_paths),
            "synthetic_seed": int(seed) + 3,
        },
        "method": {
            "reference": "每模型独立拟合未中心化 SVD/PCA；top-1 余弦",
            "threshold": "已知集误拒预算内的经验分位点；cos < tau 判为新类",
            "false_reject_max": float(false_reject_max),
            "pca_dim_requested": int(pca_dim),
            "primary_ood": "taco_unresolved（真实场景）",
            "secondary_ood": "synthetic（单列，不混入真实 OOD 结论）",
        },
        "models": public_models,
        "comparison": comparison,
        "limitations": [
            "TACO unresolved 仅反映该数据集中的库外类别，不代表全部新类分布",
            "阈值在已知 val 上选取并在同一已知集报告误拒，属于诊断口径，不是独立测试集",
            "本报告尚未接入自动 promote 门禁；接入前需冻结数据与阈值并扩大真 OOD 样本",
        ],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    target = _abs(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return payload, target


def main(argv=None):
    ap = argparse.ArgumentParser(description="构建判别性开放集 holdout（T-A2）")
    ap.add_argument("--old-onnx", default=DEFAULT_OLD)
    ap.add_argument("--new-onnx", default=DEFAULT_NEW,
                    help="ONNX 或 current.json；默认读自动模型指针")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--ref-per-class", type=int, default=250)
    ap.add_argument("--known-n", type=int, default=500)
    ap.add_argument("--max-ood", type=int, default=0, help="0=使用全部 TACO unresolved")
    ap.add_argument("--synth-n", type=int, default=200)
    ap.add_argument("--synth-dir", default=DEFAULT_SYNTH)
    ap.add_argument("--pca-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--false-reject-max", type=float, default=0.03)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="95%% CI 的 bootstrap 重采样次数；0 表示不计算")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        payload, target = build_holdout(
            old_onnx=args.old_onnx, new_onnx=args.new_onnx, samples=args.samples,
            out=args.out, ref_per_class=args.ref_per_class, known_n=args.known_n,
            max_ood=args.max_ood, synth_n=args.synth_n, synth_dir=args.synth_dir,
            pca_dim=args.pca_dim, seed=args.seed,
            false_reject_max=args.false_reject_max, image_size=args.image_size,
            batch_size=args.batch_size, progress=not args.quiet,
            n_boot=args.bootstrap)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for group, item in payload["comparison"].items():
            print("%-16s recall old=%s new=%s delta=%s | AUROC old=%s new=%s"
                  % (group, item["reject_rate_old"], item["reject_rate_new"],
                     item["reject_rate_delta"], item["auroc_old"], item["auroc_new"]))
        print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
