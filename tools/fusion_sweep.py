# -*- coding: utf-8 -*-
"""tools.fusion_sweep - 在**验证域**上选择部署用的多证据融合权重。

为什么
------
``configs/app.yaml`` 的 ``fuse_w_coarse/fine/knn/clip/clipknn`` 一旦定错，线上
``/classify`` 的融合口径就错了。历史上出现过两类真实缺陷：

1. 用评测域挑权重、再把该域数字当结论引用（D-48）；
2. 标定公式与部署公式不是同一条（D-22）。

本工具的两个硬约束：

- 权重**只在** ``--select-on`` 上选；``--report-on`` 的数字只输出、绝不回灌；
- 融合必须与 ``app/classify4.py::_evidence`` 同式，即 ``clf4.fuse.fuse_weighted``
  （加权几何平均，全项目唯一实现）。

通道（与 ``app/classify4.py::_evidence`` 逐式一致）
--------------------------------------------------
- ``coarse``  : 四分类 ONNX 头 softmax
- ``fine``    : 12 细类 ONNX 头 -> 按 GB/T 映射求和到四大类
- ``knn``     : 倒数第二层画像嵌入库 kNN（clf4.knn，mode 可配）
- ``clip``    : CLIP 零样本（含每类偏置，与 app.clip4.load_bias 同源）
- ``clipknn`` : CLIP 图像嵌入库 kNN（clf4.clip_bank，含偏置）

数值等价性
----------
``fuse_weighted`` 的前置归一化是正幂次，不改变 argmax，故
``argmax(加权几何平均) == argmax(sum_i w_i * log p_i)``。网格搜索因此只在预算是
的 log 概率上做加权求和，**与部署实现逐位同解**（tests 有断言）。

用法
----
    python -m tools.fusion_sweep --select-on household30:val \
        --report-on household30:test,trashbox:test \
        --out artifacts/clf4/tables/T23_fusion_sweep.json

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from clf4.clip_bank import ClipBank                    # noqa: E402
from clf4.knn import EmbeddingBank                     # noqa: E402
from tools.eval_open_set import (                      # noqa: E402
    DATASETS, fine_to_coarse, run_onnx, softmax,
)

CHANNELS = ("coarse", "fine", "knn", "clip", "clipknn")
VIEW_SETS = {"center": ("center",), "flip": ("center", "center_flip"),
             "full": ("center", "full", "full_flip"),
             "all": ("center", "center_flip", "full", "full_flip",
                     "wide", "wide_flip")}
WSECT = "classifier4"


# ------------------------------------------------------------------ 指标
def _macro_f1(y, yhat, n=4):
    f1s = []
    for c in range(n):
        tp = float(((y == c) & (yhat == c)).sum())
        fp = float(((y != c) & (yhat == c)).sum())
        fn = float(((y == c) & (yhat != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def _accuracy(y, yhat):
    return float((y == yhat).mean()) if len(y) else float("nan")


def _balanced(y, yhat, n=4):
    rs = [float((yhat[y == c] == c).mean()) for c in range(n) if (y == c).sum()]
    return float(np.mean(rs)) if rs else float("nan")


def _per_class(y, yhat, n=4):
    out = {}
    for c in range(n):
        tp = int(((y == c) & (yhat == c)).sum())
        fp = int(((y != c) & (yhat == c)).sum())
        fn = int(((y == c) & (yhat != c)).sum())
        out[str(c)] = {"n": int((y == c).sum()), "pred_n": int((yhat == c).sum()),
                       "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
                       "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0}
    return out


def score_of(objective, y, yhat):
    if objective == "acc":
        return _accuracy(y, yhat)
    if objective == "balanced":
        return _balanced(y, yhat)
    return _macro_f1(y, yhat)


def metrics_block(p, y):
    yhat = np.asarray(p).argmax(axis=1)
    return {"n": int(len(y)),
            "accuracy": round(_accuracy(y, yhat), 6),
            "macro_f1": round(_macro_f1(y, yhat), 6),
            "balanced_accuracy": round(_balanced(y, yhat), 6),
            "per_class": _per_class(y, yhat)}


# ------------------------------------------------------------------ 数据
def normalize_rows(rows):
    """把 eval_open_set 的行补齐成 clip_bank.encode_split 需要的键。

    eval_open_set 产出 {path, coarse, orig, assign}；
    clip_bank.encode_split 读 rel_path / category_id / sample_id。
    两套键同时存在（path 与 rel_path 同值），不改任何一方的对外契约。
    """
    out = []
    for i, r in enumerate(rows):
        rel = r.get("rel_path") or r.get("path")
        if not rel:
            raise KeyError("行既无 rel_path 也无 path：%r" % (sorted(r),))
        d = dict(r)
        d["rel_path"] = str(rel)
        d["path"] = str(rel)
        d["category_id"] = int(r.get("category_id", r.get("coarse")))
        if not d.get("sample_id"):
            base = os.path.basename(str(rel))
            d["sample_id"] = os.path.splitext(base)[0] + "#%d" % i
        out.append(d)
    return out


def load_rows(spec):
    ds, _, sp = spec.partition(":")
    if ds not in DATASETS:
        raise SystemExit("未知数据集 %r（可选 %s）" % (ds, sorted(DATASETS)))
    rows = DATASETS[ds](sp or "test")
    if not rows:
        raise SystemExit("空数据集：%s" % spec)
    tag = spec.replace(":", "_").replace(",", "+")
    return normalize_rows(rows), tag

def _clip_model(args):
    """只在确实需要 CLIP 通道时才加载 338 MB 权重。"""
    need = bool(args.clip_bias) or bool(args.clip_bank)
    if not need:
        return None
    from clf4.clip_zoo import ClipError, ClipZeroShot
    try:
        clf = ClipZeroShot(weights_path=args.clip_weights)
        clf._ensure_loaded()
        return clf
    except ClipError as exc:
        print("[warn] CLIP 不可用，clip/clipknn 通道跳过：%s" % exc)
        return None


def _encode(clf, rows, views, args, tag_suffix):
    from tools.clip_bank import encode_split
    cache = str(REPO / args.cache_dir)
    E, Z, _, _, _, _ = encode_split(clf, rows, views, cache, "tgt_" + args._tag + tag_suffix)
    return E, np.asarray(Z, dtype=np.float64)


def compute_channels(rows, args, clf):
    """按 app/classify4.py::_evidence 的公式算出各通道概率（缺通道如实缺席）。"""
    from app.clip4 import load_bias
    y = np.array([int(r["coarse"]) for r in rows], dtype=np.int64)
    out = {"y": y}

    p4, emb = run_onnx(str(REPO / args.onnx), rows, image_size=args.image_size,
                       tta=args.tta, progress=False)
    out["coarse"] = np.asarray(p4, dtype=np.float64)

    if args.fine_onnx and (REPO / args.fine_onnx).is_file():
        p12, _ = run_onnx(str(REPO / args.fine_onnx), rows, image_size=args.image_size,
                          tta=args.tta, progress=False)
        out["fine"] = fine_to_coarse(np.asarray(p12, dtype=np.float64))

    if args.knn_bank and (REPO / args.knn_bank).is_file() and emb is not None:
        bank = EmbeddingBank.load(REPO / args.knn_bank)
        q = bank.query(np.asarray(emb, dtype=np.float32), k=args.knn_k,
                       mode=args.knn_mode, per_class=args.knn_per_class,
                       pool_k=args.knn_pool)
        out["knn"] = np.array([x["probs"] for x in q], dtype=np.float64)

    if clf is None:
        return out

    zs_views, kn_views = VIEW_SETS[args.clip_views], VIEW_SETS[args.clip_knn_views]
    want_zs = bool(args.clip_bias)
    want_kn = bool(args.clip_bank) and (REPO / args.clip_bank).is_file()
    E_kn = Z_zs = None
    if kn_views == zs_views and (want_zs or want_kn):
        E_both, Z_both = _encode(clf, rows, zs_views, args, "_both")
        E_kn, Z_zs = (E_both if want_kn else None), (Z_both if want_zs else None)
    else:
        if want_zs:
            _, Z_zs = _encode(clf, rows, zs_views, args, "_zs")
        if want_kn:
            E_kn, _ = _encode(clf, rows, kn_views, args, "_knn")

    if Z_zs is not None:
        b = load_bias(args.clip_bias)
        out["clip"] = softmax(Z_zs + b) if b is not None else softmax(Z_zs)

    if E_kn is not None:
        cbank = ClipBank.load(REPO / args.clip_bank)
        kb = load_bias(args.clip_knn_bias) if args.clip_knn_bias else None
        out["clipknn"] = np.asarray(
            cbank.probs(E_kn, k=args.clip_knn_k, beta=args.clip_knn_beta, bias=kb),
            dtype=np.float64)
    return out


def domain_channels(spec, args, clf):
    """带磁盘缓存地算一个域的所有通道。"""
    rows, tag = load_rows(spec)
    args._tag = tag
    cpath = REPO / args.out_dir / ("ch_%s.npz" % tag)
    if cpath.is_file() and not args.force:
        with np.load(cpath, allow_pickle=True) as z:
            if int(z["_n"]) == len(rows):
                print("[cache] %s" % cpath.name)
                got = {k: z[k] for k in z.files if k in CHANNELS or k == "y"}
                return got, tag
    t0 = time.perf_counter()
    print("[run ] %s（n=%d）通道计算中 ..." % (spec, len(rows)))
    got = compute_channels(rows, args, clf)
    print("       %s 用时 %.1fs，通道 = %s"
          % (spec, time.perf_counter() - t0, [c for c in CHANNELS if c in got]))
    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cpath, _n=len(rows), **got)
    return got, tag


def pooled(domains, chans):
    return {c: np.concatenate([d[c] for d in domains], axis=0) for c in chans} | {
        "y": np.concatenate([d["y"] for d in domains], axis=0)}


def grid_search(sel, chans, args, min_active=2):
    """在 select 域上网格搜权重；离散网格 + 目标函数见 docstring。

    ``min_active`` = 允许入选的最少非零通道数：
    - ``1`` 允许"单通道"解（例如只用 CLIP-kNN）——用于**测量天花板**；
    - ``2`` 才是当前 ``app/classify4.py::_evidence`` 能部署的形态（``len(parts) < 2``
      时它不做融合、直接回落到 coarse），所以回填配置默认用 2。
    """
    import itertools
    logp = {c: np.log(np.clip(sel[c], 1e-12, 1.0)) for c in chans}
    y = sel["y"]
    grid = [float(v) for v in args.grid.split(",") if v.strip() != ""]
    best, n_eval = None, 0
    for combo in itertools.product(grid, repeat=len(chans)):
        nz = [v for v in combo if v > 0]
        if len(nz) < int(min_active):
            continue
        S = None
        for c, w in zip(chans, combo):
            if w <= 0:
                continue
            t = w * logp[c]
            S = t if S is None else S + t
        yhat = S.argmax(axis=1)
        n_eval += 1
        sc = score_of(args.objective, y, yhat)
        key = (round(sc, 9), -round(max(combo) - min(combo), 9))
        if best is None or key > best[0]:
            best = (key, dict(zip(chans, combo)), float(sc))
    if best is None:
        raise SystemExit("网格搜索没有产生任何合法候选（至少两条通道权重 > 0）")
    return best[1], best[2], n_eval


def fused_with(dom, chans, weights):
    """与 clf4.fuse.fuse_weighted 同解，但直接给出概率（用于报告）。"""
    from clf4.fuse import fuse_weighted
    pairs = [(dom[c], float(weights[c])) for c in chans if float(weights.get(c, 0.0)) > 0]
    if not pairs:
        raise SystemExit("权重全为 0")
    if len(pairs) == 1:
        return np.asarray(pairs[0][0], dtype=np.float64)
    return np.asarray(fuse_weighted(pairs), dtype=np.float64)


def set_yaml_key(text, section, key, value):
    """只替换 ``<section>:`` 块内 ``  <key>:`` 的值，返回 (新文本, 是否命中)。

    不用裸正则是历史教训：``app.yaml`` 里 ``model.onnx_path`` 与
    ``classifier4.onnx_path`` 同名，全局正则会改错对象（D-27）。
    """
    lines = text.split("\n")
    out, in_sec, done = [], False, False
    for ln in lines:
        if not in_sec:
            out.append(ln)
            if ln.rstrip() == section + ":":
                in_sec = True
            continue
        if ln and not ln[0].isspace():
            in_sec = False
            out.append(ln)
            continue
        s = ln.strip()
        if not done and s.split(":")[0].strip() == key and ":" in s:
            indent = ln[:len(ln) - len(ln.lstrip())]
            tail = ""
            if "#" in s:
                tail = "  " + s[s.index("#"):].strip()
            out.append("%s%s: %s%s" % (indent, key, value, tail))
            done = True
        else:
            out.append(ln)
    return "\n".join(out), done

def read_section_keys(path, section, prefix):
    """读取 ``<section>:`` 块内以 ``prefix`` 开头的键 -> {key: float|None}。"""
    out = {}
    in_sec = False
    p = REPO / path
    if not p.is_file():
        return out
    for ln in p.read_text(encoding="utf-8").split("\n"):
        if not in_sec:
            if ln.rstrip() == section + ":":
                in_sec = True
            continue
        if ln and not ln[0].isspace():
            break
        s = ln.split("#")[0].strip()
        if ":" not in s:
            continue
        k, _, v = s.partition(":")
        k, v = k.strip(), v.strip()
        if not k.startswith(prefix):
            continue
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="多证据融合权重选择（只在验证域上选）")
    ap.add_argument("--select-on", default="household30:val")
    ap.add_argument("--report-on", default="household30:test")
    ap.add_argument("--onnx", default="artifacts/clf4/models/gcnet_eb3v3.onnx")
    ap.add_argument("--fine-onnx", default="artifacts/clf4/models/gcnet_eb3v3-fine.onnx")
    ap.add_argument("--knn-bank", default="artifacts/clf4/knn/bank_v3.npz")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-mode", default="balanced",
                    choices=("vote", "balanced", "centroid"))
    ap.add_argument("--knn-per-class", type=int, default=3)
    ap.add_argument("--knn-pool", type=int, default=100)
    ap.add_argument("--clip-bank", default="artifacts/clip/bank_clip_live.npz")
    ap.add_argument("--clip-knn-k", type=int, default=20)
    ap.add_argument("--clip-knn-beta", type=float, default=20.0)
    ap.add_argument("--clip-knn-bias", default="artifacts/clip/bias_clipknn.json")
    ap.add_argument("--clip-knn-views", dest="clip_knn_views", default="flip")
    ap.add_argument("--clip-views", dest="clip_views", default="full")
    ap.add_argument("--clip-bias", default="artifacts/clip/bias_vitb32_macrof1.json")
    ap.add_argument("--clip-weights", default="artifacts/clip/ViT-B-32.pt")
    ap.add_argument("--cache-dir", default="artifacts/clip/cache")
    ap.add_argument("--out-dir", default="artifacts/clip/fusion")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--objective", default="macro_f1",
                    choices=("macro_f1", "acc", "balanced"))
    ap.add_argument("--grid", default="0,0.125,0.25,0.5,1")
    ap.add_argument("--min-active", type=int, default=2,
                    help="入选解的最少非零通道数；2 = 当前服务可部署形态（默认）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default="artifacts/clf4/tables/T23_fusion_sweep.json")
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--config", default="configs/app.yaml")
    args = ap.parse_args(argv)
    for vk in (args.clip_views, args.clip_knn_views):
        if vk not in VIEW_SETS:
            raise SystemExit("未知视图集 %r（可选 %s）" % (vk, sorted(VIEW_SETS)))

    clf = _clip_model(args)

    sel_specs = [s.strip() for s in args.select_on.split(",") if s.strip()]
    rep_specs = [s.strip() for s in args.report_on.split(",") if s.strip()]
    if not sel_specs:
        raise SystemExit("--select-on 不能为空")

    print("== 选择域 ==")
    sel_dom, sel_tag = [], []
    for sp in sel_specs:
        d, tg = domain_channels(sp, args, clf)
        sel_dom.append(d)
        sel_tag.append(tg)
    chans = [c for c in CHANNELS if all(c in d for d in sel_dom)]
    if len(chans) < 2:
        raise SystemExit("选择域可用通道 < 2：%s" % chans)
    if len(chans) != len(CHANNELS):
        print("[warn] 缺席通道：%s" % [c for c in CHANNELS if c not in chans])

    print("== 报告域（只输出，不参与选择）==")
    rep_dom, rep_tag = [], []
    for sp in rep_specs:
        d, tg = domain_channels(sp, args, clf)
        rep_dom.append(d)
        rep_tag.append(tg)

    def block_of(dom, tag, weights):
        out = {"per_channel": {c: metrics_block(dom[c], dom["y"])
                               for c in chans if c in dom}}
        if weights is not None:
            out["fused"] = metrics_block(fused_with(dom, chans, weights), dom["y"])
        return out

    sel_pool = pooled(sel_dom, chans)
    min_active = max(1, int(args.min_active))
    weights, best_score, n_eval = grid_search(sel_pool, chans, args, min_active=min_active)
    print("[i] 网格：%d 个合法候选（要求 >= %d 条非零通道）；%s 最优 = %.6f"
          % (n_eval, min_active, args.objective, best_score))
    print("[i] 选中权重（仅在 %s 上选）：%s"
          % (",".join(sel_specs), json.dumps(weights, ensure_ascii=False, sort_keys=True)))
    ceil_w = ceil_sc = None
    if min_active > 1:
        ceil_w, ceil_sc, _ = grid_search(sel_pool, chans, args, min_active=1)
        print("[i] 单通道允许时的上界（诊断，不回填）：%s -> %.6f"
              % (json.dumps(ceil_w, ensure_ascii=False, sort_keys=True), ceil_sc))

    cur = read_section_keys(args.config, WSECT, "fuse_w_")
    cur_w = {c: float(cur.get("fuse_w_" + c) or 0.0) for c in CHANNELS} if cur else None

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "select_on": sel_specs, "report_on": rep_specs,
        "channels": chans, "objective": args.objective, "grid": args.grid,
        "n_candidates_evaluated": n_eval,
        "selected_weights": weights, "selected_score": round(best_score, 6),
        "min_active": min_active,
        "ceiling_weights": ceil_w,
        "ceiling_score": (None if ceil_sc is None else round(ceil_sc, 6)),
        "current_config_weights": cur_w,
        "settings": {"onnx": args.onnx, "fine_onnx": args.fine_onnx,
                     "knn_bank": args.knn_bank, "knn_k": args.knn_k,
                     "knn_mode": args.knn_mode, "knn_per_class": args.knn_per_class,
                     "clip_bank": args.clip_bank, "clip_knn_k": args.clip_knn_k,
                     "clip_knn_beta": args.clip_knn_beta,
                     "clip_views": args.clip_views,
                     "clip_knn_views": args.clip_knn_views,
                     "image_size": args.image_size, "tta": bool(args.tta)},
        "select": {}, "report": {},
    }
    report["select"]["pooled_fused"] = metrics_block(
        fused_with(sel_pool, chans, weights), sel_pool["y"])
    if cur_w:
        report["select"]["pooled_fused_current_config"] = metrics_block(
            fused_with(sel_pool, chans, {c: cur_w[c] for c in chans}), sel_pool["y"])
    for tg, d in zip(sel_tag, sel_dom):
        report["select"][tg] = block_of(d, tg, weights)
    for tg, d in zip(rep_tag, rep_dom):
        report["report"][tg] = block_of(d, tg, weights)
        if cur_w:
            report["report"][tg]["fused_current_config"] = metrics_block(
                fused_with(d, chans, {c: cur_w[c] for c in chans}), d["y"])
        f = report["report"][tg]["fused"]
        print("  %-24s 选中 acc=%.4f macro_f1=%.4f" % (tg, f["accuracy"], f["macro_f1"]))

    outp = REPO / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok] %s" % outp)

    if args.write_config:
        cfg = REPO / args.config
        text = cfg.read_text(encoding="utf-8")
        changed = []
        for c in CHANNELS:
            text, hit = set_yaml_key(text, WSECT, "fuse_w_" + c, "%.4f" % weights[c])
            changed.append("fuse_w_%s=%s%s" % (c, "%.4f" % weights[c], "" if hit else "(MISS)"))
        cfg.write_text(text, encoding="utf-8")
        print("[ok] 回填 %s：%s" % (args.config, ", ".join(changed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())