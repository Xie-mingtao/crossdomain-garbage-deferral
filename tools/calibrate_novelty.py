"""tools/calibrate_novelty - 新颖度门阈值标定（T-L10 A，rev2）。

目标
----
给 app.novelty.NoveltyGate 挑 tau_cos，使得：

- **OOD 拒识率 >= 0.80**（rev2 目标；原始规格 0.85 见 targets.original_spec_ood_min）；
- **库内误拒率 <= 0.03**：val（训练池没见过的同分布样本，n=2000）不该被误拒。

rev2 变更
---------
rev1 用"减均值 + PCA"的 bank，实测 OOD 与库内最难 3% 几乎不可分（tau=0.64 时
OOD 拒识仅 0.196）。rev2 默认改为**未中心化截断 SVD**（tools.novelty_bank --no-centre，
pca_mean 存零向量），投影公式 (emb - mean) @ comp.T 不变，app.novelty 无需改动。

OOD 定义（rev2 明确拆成两层）
----------------------------
primary（真·OOD，用于可行性与选点）
  (a) TACO 中**标注类别的大类全部 unresolved** 的真实场景图（Other plastic /
      Unlabeled litter，语义上不属于四类垃圾）；排除已产出训练 crop 的原图。
  (b) 200 张合成图（噪声 / 纯色 / 边缘），写到 .tmp/ood_synth/。
extended（"库外未见真实照片"，不参与可行性判定，单独报告）
  (c) data4/raw/** 中 rel_path 不在 samples4v3.csv、内容 sha1 未与库内样本重复的
      真实照片：TACO 原图（未产出训练 crop 的整场景）+ TrashNet 原图。
      这些图**语义上仍是四类垃圾**（在域），门接受它们是对的；把它们当 OOD 是
      标签错误，故只报告、不用于挑阈值。
  对照：garbage12 未入池余量（同族在域图），验证门不会滥杀。

另外做**一个更廉价的替代指标对照**：k=5 近邻的平均余弦（cos5，替代 top-1），
只在标定时计算（不改 app.novelty），报告它是否分离得更好。

产物
----
- artifacts/clf4/tables/T-L10_novelty.json（扫描曲线 + 两个边界操作点 + 指标对照）
- artifacts/clf4/novelty/tau.json（服务端回填用）

用法
----
    python -m tools.calibrate_novelty
    python -m tools.calibrate_novelty --bank artifacts/clf4/novelty/bank_8000.nc.npz \
        --table .tmp/T-L10_novelty_8000.json --tau-out .tmp/tau_8000.json

退出码：0 成功；2 输入缺失/非法。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_ONNX = "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx"
DEFAULT_BANK = "artifacts/clf4/novelty/bank.npz"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_SYNTH = ".tmp/ood_synth"
DEFAULT_TABLE = "artifacts/clf4/tables/T-L10_novelty.json"
DEFAULT_TAU = "artifacts/clf4/novelty/tau.json"
DEFAULT_CACHE = "artifacts/clf4/novelty/ood_cache.npz"
DEFAULT_BANK_META = "artifacts/clf4/novelty/bank_meta.json"
DEFAULT_VAL_CACHE = "artifacts/clf4/novelty/val_features.npz"
DEFAULT_VAL_N = 2000
DEFAULT_SEED = 0
TARGET_OOD = 0.80
ORIGINAL_SPEC_OOD = 0.85
TARGET_FALSE = 0.03
TAU_GRID = np.round(np.arange(0.30, 0.9501, 0.01), 2)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MARGIN_DEFAULT = 0.02
ALT_K = 5
PRIMARY_OOD = ("taco_unresolved", "synthetic")
EXTENDED_OOD = PRIMARY_OOD + ("taco_raw_unused", "trashnet_leftover")


# ---------------------------------------------------------------- OOD 池
def make_synthetic(out_dir: str | Path = DEFAULT_SYNTH, n: int = 200,
                   seed: int = 0, size: int = 224) -> list[str]:
    """确定性生成 n 张合成负样本（噪声 / 纯色 / 边缘 三类轮流）。返回路径列表。"""
    from PIL import Image

    out = REPO / out_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(n):
        kind = i % 3
        if kind == 0:                                            # 均匀噪声
            arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        elif kind == 1:                                          # 纯色
            color = rng.integers(0, 256, size=3, dtype=np.uint8)
            arr = np.full((size, size, 3), color, dtype=np.uint8)
        else:                                                    # 边缘 / 线条
            arr = np.zeros((size, size, 3), dtype=np.uint8)
            x = int(rng.integers(10, size - 10))
            y = int(rng.integers(10, size - 10))
            arr[x:x + 6, :, :] = 255
            arr[:, y:y + 6, :] = 255
            noise = rng.integers(-25, 26, size=(size, size, 3), dtype=np.int16)
            arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        p = out / f"synth_{i:03d}.png"
        Image.fromarray(arr).save(p)
        paths.append(str(p))
    manifest = {"n": n, "seed": int(seed), "size": int(size),
                "kinds": ["noise", "flat", "edges"], "dir": str(out)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")
    return paths


def taco_unresolved_images(samples_csv: str | Path = DEFAULT_SAMPLES) -> dict:
    """TACO 中大类 unresolved 的图片：严格集（全部类别 unknown）+ 混杂集（仅信息）。"""
    from gbt.taxonomy import TACO_TO_COARSE4

    ann_p = REPO / "data4" / "raw" / "taco" / "annotations.json"
    if not ann_p.is_file():
        return {"pure": [], "mixed": [], "skipped_used": 0,
                "error": "annotations.json 不存在"}
    ann = json.loads(ann_p.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    by_img: dict[int, list[str]] = {}
    for a in ann.get("annotations", []):
        name = cats.get(a.get("category_id"))
        if name is None:
            continue
        by_img.setdefault(int(a["image_id"]), []).append(name)
    imgs = {int(im["id"]): im for im in ann.get("images", [])}
    used_src = used_taco_sources(samples_csv)
    pure, mixed, skipped = [], [], 0
    for iid, names in by_img.items():
        codes = [TACO_TO_COARSE4.get(nm, "unknown") for nm in names]
        rel = "data4/raw/taco/" + str(imgs[iid].get("file_name") or "")
        if not (REPO / rel).is_file():
            continue
        if rel in used_src:
            skipped += 1
            continue
        if all(c == "unknown" for c in codes):
            pure.append(rel)
        elif any(c == "unknown" for c in codes):
            mixed.append(rel)
    return {"pure": sorted(pure), "mixed": sorted(mixed), "skipped_used": int(skipped),
            "unresolved_categories": sorted({nm for nm, k in TACO_TO_COARSE4.items()
                                             if k == "unknown"})}


def used_taco_sources(samples_csv: str | Path = DEFAULT_SAMPLES) -> set[str]:
    """samples4v3.csv 里 TACO 派生 crop 对应的原始整图 rel_path 集合。"""
    rows = _read_csv(samples_csv)
    used: set[str] = set()
    for r in rows:
        if r.get("dataset") != "taco":
            continue
        rel = str(r.get("rel_path") or "")
        m = re.search(r"(batch_\d+)_(\d+)_b\d+", rel)
        if m:
            used.add("data4/raw/taco/" + m.group(1) + "/" + m.group(2) + ".jpg")
            used.add("data4/raw/taco/" + m.group(1) + "/" + m.group(2) + ".JPG")
    return used


def _read_csv(path: str | Path) -> list[dict]:
    q = Path(path)
    if not q.is_file():
        raise FileNotFoundError(f"CSV 不存在：{q}")
    with q.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _csv_index(samples_csv: str | Path) -> tuple[set[str], set[str]]:
    rows = _read_csv(samples_csv)
    rel = {str(r.get("rel_path") or "") for r in rows}
    sha = {str(r.get("file_sha1") or "")[:16] for r in rows if r.get("file_sha1")}
    return rel, sha


def leftover_images(samples_csv: str | Path = DEFAULT_SAMPLES,
                    datasets: tuple = ("taco", "trashnet"),
                    per_dataset: int = 150, total: int = 300, seed: int = 0,
                    exclude: set[str] | None = None) -> list[dict]:
    """data4/raw/** 里不在 samples4v3.csv 的图片（确定性抽样，内容 sha 撞库则跳过）。"""
    rel_csv, sha_csv = _csv_index(samples_csv)
    exclude = set(exclude or ())
    used_taco = used_taco_sources(samples_csv)
    picked: dict[str, list[dict]] = {}
    for ds in datasets:
        root = REPO / "data4" / "raw" / ds
        if not root.is_dir():
            picked[ds] = []
            continue
        files = sorted((p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES),
                       key=lambda p: str(p))
        rng = np.random.default_rng(zlib.crc32(ds.encode("utf-8")) + int(seed))
        idx = rng.permutation(len(files))
        out: list[dict] = []
        for i in idx:
            p = files[int(i)]
            rel = str(p.relative_to(REPO)).replace("\\", "/")
            if rel in rel_csv or rel in exclude:
                continue
            if ds == "taco" and rel in used_taco:        # 原图已产出训练 crop -> 内容在库
                continue
            key16 = _sha1(p)[:16]
            if key16 in sha_csv:                          # 内容与库里某张图相同 -> 不算库外
                continue
            out.append({"rel_path": rel, "path": str(p), "source": f"raw_leftover:{ds}",
                        "sha1": key16})
            if len(out) >= per_dataset:
                break
        picked[ds] = out
    merged: list[dict] = []
    pos = 0
    while len(merged) < total and any(pos < len(v) for v in picked.values()):
        for ds in datasets:
            if pos < len(picked[ds]) and len(merged) < total:
                merged.append(picked[ds][pos])
        pos += 1
    return merged


def garbage12_control(samples_csv: str | Path = DEFAULT_SAMPLES, n: int = 150,
                      seed: int = 0) -> list[dict]:
    """同族余量对照（garbage12 未入 v3 池的图）：在域图，不是 OOD，只验证"不滥杀"。"""
    return leftover_images(samples_csv, datasets=("garbage12",), per_dataset=n,
                           total=n, seed=seed)


# ---------------------------------------------------------------- 指标
def cos_metrics(gate, emb, k: int = ALT_K) -> dict:
    """对一批 embedding 计算 {cos1, cosk}。

    cos1 = 与库内最近邻的余弦（生产用指标）；
    cosk = 与 top-k 近邻余弦的**均值**（实验对照指标，k=5；不改 app.novelty 接口）。
    实验工具内部直接访问 gate 的库矩阵与投影，避免为一次性对照新增公共 API。
    """
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] == 0:
        return {"cos1": np.zeros(0, dtype=np.float64), "cosk": np.zeros(0, dtype=np.float64)}
    z = np.concatenate([gate.project(e) for e in arr], axis=0)
    vectors = gate._vectors                                    # noqa: SLF001（实验用）
    sims = z @ vectors.T
    cos1 = np.asarray(sims.max(axis=1), dtype=np.float64)
    kk = min(int(k), sims.shape[1])
    top = np.partition(sims, sims.shape[1] - kk, axis=1)[:, -kk:]
    cosk = np.asarray(top.mean(axis=1), dtype=np.float64)
    return {"cos1": cos1, "cosk": cosk}


def _percentiles(cos: np.ndarray) -> dict:
    if cos.size == 0:
        return {"n": 0}
    q = np.percentile(cos, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {"n": int(cos.size),
            "mean": round(float(cos.mean()), 4), "min": round(float(cos.min()), 4),
            "p01": round(float(q[0]), 4), "p05": round(float(q[1]), 4),
            "p10": round(float(q[2]), 4), "p25": round(float(q[3]), 4),
            "p50": round(float(q[4]), 4), "p75": round(float(q[5]), 4),
            "p90": round(float(q[6]), 4), "p95": round(float(q[7]), 4),
            "p99": round(float(q[8]), 4), "max": round(float(cos.max()), 4)}


# ---------------------------------------------------------------- 选点
def pick_tau(val_cos: np.ndarray, ood_cos: np.ndarray,
             target_ood: float = TARGET_OOD,
             target_false: float = TARGET_FALSE) -> dict:
    """扫描 tau：满足 (OOD>=target_ood 且 误拒<=target_false) 时取 OOD 最大的点；
    不可行则按"误拒预算是硬约束、OOD 尽力"取点，并如实标注缺口。"""
    sweep = []
    feasible = []
    for tau in TAU_GRID:
        ood = float(np.mean(ood_cos < tau))
        fr = float(np.mean(val_cos < tau))
        row = {"tau_cos": float(tau), "ood_reject": round(ood, 6),
               "false_reject": round(fr, 6),
               "youden_j": round(ood - fr, 6),
               "feasible": bool(ood >= target_ood and fr <= target_false)}
        sweep.append(row)
        if row["feasible"]:
            feasible.append(row)
    fr_ok = [r for r in sweep if r["false_reject"] <= target_false]
    op_fr_budget = (max(fr_ok, key=lambda r: r["ood_reject"]) if fr_ok
                    else min(sweep, key=lambda r: r["false_reject"]))
    over = [r for r in sweep if r["ood_reject"] >= target_ood]
    op_ood_target = (min(over, key=lambda r: (r["false_reject"], r["ood_reject"])) if over
                     else max(sweep, key=lambda r: r["ood_reject"]))
    ops = {"max_ood_under_false_budget": dict(op_fr_budget),
           "min_false_reject_at_ood_target": dict(op_ood_target)}
    if feasible:
        best = max(feasible, key=lambda r: (r["ood_reject"], -r["false_reject"], r["tau_cos"]))
        rule = "max_ood_under_false_budget"
        ok = True
        deficit = {"ood": 0.0, "false_reject": 0.0}
    else:
        best = op_fr_budget
        rule = "safety_first_max_ood_under_false_budget"
        ok = False
        deficit = {"ood": round(max(0.0, target_ood - best["ood_reject"]), 6),
                   "false_reject": round(max(0.0, best["false_reject"] - target_false), 6)}
    return {"chosen": dict(best), "rule": rule, "feasible": ok, "deficit": deficit,
            "operating_points": ops, "sweep": sweep, "n_feasible": len(feasible),
            "tau_range_feasible": ([feasible[0]["tau_cos"], feasible[-1]["tau_cos"]]
                                   if feasible else None)}


# ---------------------------------------------------------------- 主流程
def calibrate(onnx: str = DEFAULT_ONNX, bank: str = DEFAULT_BANK,
              samples: str = DEFAULT_SAMPLES, val_n: int = DEFAULT_VAL_N,
              seed: int = DEFAULT_SEED, synth_dir: str = DEFAULT_SYNTH,
              synth_n: int = 200, leftover_total: int = 300,
              leftover_per_dataset: int = 150, control_n: int = 150,
              table: str = DEFAULT_TABLE, tau_out: str = DEFAULT_TAU,
              cache: str = DEFAULT_CACHE, image_size: int = 224,
              batch_size: int = 64, use_cache: bool = True,
              progress: bool = True) -> dict:
    from app.novelty import NoveltyGate
    from tools.calibrate_temp import load_val_features
    from tools.novelty_bank import embed_images

    t0 = time.time()
    gate = NoveltyGate({"bank_path": bank, "tau_cos": 0.999, "margin": MARGIN_DEFAULT})
    if not gate.available:
        raise FileNotFoundError(f"novelty bank 不可用：{bank}（先跑 python -m tools.novelty_bank）")
    bank_mb = round(Path(bank).stat().st_size / 1e6, 3) if Path(bank).is_file() else None
    bank_meta = None
    meta_p = REPO / DEFAULT_BANK_META
    if meta_p.is_file() and Path(bank).resolve() == (REPO / DEFAULT_BANK).resolve():
        try:
            bank_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except ValueError:
            bank_meta = None
    print(f"[i] bank：n={gate.n_bank} dim={gate.dim} {bank_mb} MB "
          f"centre={None if not bank_meta else bank_meta.get('centre')}", flush=True)

    # ---- 库内 val
    feats = load_val_features(onnx, samples, n=val_n, seed=seed,
                              cache=DEFAULT_VAL_CACHE, image_size=image_size,
                              batch_size=batch_size, use_cache=use_cache, progress=progress)
    val_m = cos_metrics(gate, feats["emb"])
    print(f"[i] 库内 val n={len(val_m['cos1'])} cos1 中位数 "
          f"{np.median(val_m['cos1']):.3f}", flush=True)

    # ---- OOD 组
    synth_paths = make_synthetic(synth_dir, n=synth_n, seed=seed, size=image_size)
    taco = taco_unresolved_images(samples)
    taco_raw = leftover_images(samples, datasets=("taco",), per_dataset=leftover_per_dataset,
                               total=leftover_total, seed=seed, exclude=set(taco["pure"]))
    tn_left = leftover_images(samples, datasets=("trashnet",),
                              per_dataset=leftover_per_dataset, total=leftover_total,
                              seed=seed)
    control = garbage12_control(samples, n=control_n, seed=seed)
    groups = {
        "taco_unresolved": [str(REPO / r) for r in taco["pure"]],
        "synthetic": list(synth_paths),
        "taco_raw_unused": [str(REPO / r["rel_path"]) for r in taco_raw],
        "trashnet_leftover": [str(REPO / r["rel_path"]) for r in tn_left],
        "taco_mixed": [str(REPO / r) for r in taco["mixed"]],
        "same_family_control": [str(REPO / r["rel_path"]) for r in control],
    }
    primary = PRIMARY_OOD
    extended = EXTENDED_OOD
    if not any(groups[g] for g in primary):
        raise ValueError("primary OOD 为空（TACO unresolved / 合成图都没取到），无法标定")

    # ---- 特征（缓存签名含 bank 路径与修改时间）
    sig_raw = json.dumps({"onnx": onnx, "bank": str(bank),
                          "bank_mtime": Path(bank).stat().st_mtime,
                          "groups": groups}, sort_keys=True).encode("utf-8")
    signature = hashlib.sha1(sig_raw).hexdigest()
    cache_p = REPO / cache
    metrics_by_group: dict[str, dict] = {}
    if use_cache and cache_p.is_file():
        try:
            data = np.load(cache_p, allow_pickle=False)
            if str(data["signature"]) == signature:
                for g in groups:
                    if ("cos1_" + g) in data.files and ("cosk_" + g) in data.files:
                        metrics_by_group[g] = {
                            "cos1": np.asarray(data["cos1_" + g], dtype=np.float64),
                            "cosk": np.asarray(data["cosk_" + g], dtype=np.float64)}
                print(f"[i] OOD 特征缓存命中：{sorted(metrics_by_group)}", flush=True)
        except Exception:                                        # noqa: BLE001
            metrics_by_group = {}
    for k, paths in groups.items():
        if k in metrics_by_group and len(metrics_by_group[k]["cos1"]) == len(paths):
            continue
        print(f"[i] 前向 OOD 组 {k}: n={len(paths)} ...", flush=True)
        emb = embed_images(onnx, paths, image_size=image_size, batch_size=batch_size,
                           progress=progress)["emb"] if paths else np.zeros((0, gate.dim),
                                                                           dtype=np.float32)
        metrics_by_group[k] = cos_metrics(gate, emb)
    if use_cache:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"signature": np.asarray(signature)}
        for g, m in metrics_by_group.items():
            arrays["cos1_" + g] = m["cos1"].astype(np.float32)
            arrays["cosk_" + g] = m["cosk"].astype(np.float32)
        np.savez_compressed(cache_p, **arrays)

    def _concat(groups_, metric):
        arrs = [metrics_by_group[g][metric] for g in groups_ if metrics_by_group[g][metric].size]
        return np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.float64)

    ood1 = _concat(primary, "cos1")
    oodk = _concat(primary, "cosk")
    ext1 = _concat(extended, "cos1")
    extk = _concat(extended, "cosk")
    val1, valk = val_m["cos1"], val_m["cosk"]
    pick1 = pick_tau(val1, ood1)
    pick5 = pick_tau(valk, oodk)
    chosen = pick1["chosen"]
    tau = float(chosen["tau_cos"])

    def _group_stats(metric: str, tau_value: float) -> dict:
        out = {}
        for g in groups:
            c = metrics_by_group[g][metric]
            out[g] = {"n": int(c.size),
                      "is_ood": bool(g in primary),
                      "is_ood_extended": bool(g in extended),
                      "reject_rate_at_tau": round(float(np.mean(c < tau_value)), 6),
                      **_percentiles(c)}
        c = val_m[metric]
        out["in_domain_val"] = {"n": int(c.size), "is_ood": False,
                                "reject_rate_at_tau": round(float(np.mean(c < tau_value)), 6),
                                **_percentiles(c)}
        return out

    per_source = _group_stats("cos1", tau)
    tau5 = float(pick5["chosen"]["tau_cos"])
    per_source_cosk = _group_stats("cosk", tau5)
    extended_at_chosen = {
        "n": int(ext1.size),
        "ood_reject": round(float(np.mean(ext1 < tau)), 6),
        "group_reject": {g: per_source[g]["reject_rate_at_tau"] for g in extended
                         if g in per_source},
        "note": ("extended 含语义上仍是四类垃圾的真实照片（TACO 整场景 / TrashNet），"
                 "门接受它们是正确的；该数字不参与可行性判定。"),
    }
    comparison = {
        "cos1": {"target": TARGET_OOD, "false_budget": TARGET_FALSE,
                 "feasible": pick1["feasible"],
                 "best_ood_under_false_budget": pick1["operating_points"][
                     "max_ood_under_false_budget"],
                 "false_reject_at_ood_target": pick1["operating_points"][
                     "min_false_reject_at_ood_target"]},
        "cos5": {"target": TARGET_OOD, "false_budget": TARGET_FALSE,
                 "feasible": pick5["feasible"],
                 "best_ood_under_false_budget": pick5["operating_points"][
                     "max_ood_under_false_budget"],
                 "false_reject_at_ood_target": pick5["operating_points"][
                     "min_false_reject_at_ood_target"]},
    }
    comparison["winner"] = (
        "cos5" if comparison["cos5"]["best_ood_under_false_budget"]["ood_reject"]
        > comparison["cos1"]["best_ood_under_false_budget"]["ood_reject"] + 1e-9
        else "cos1")
    comparison["note"] = ("cos5（top-5 平均余弦）只是标定期对照，app.novelty 当前只输出 cos1；"
                          "若 cos5 明显更好，需另行改库/接口后才能上生产。")

    payload = {
        "tool": "tools/calibrate_novelty", "rev": 2,
        "method": "embedding_knn_cos1_threshold + knn5_alt",
        "bank": bank, "bank_mb": bank_mb,
        "bank_n_prototypes": (int(gate.n_bank) if not bank_meta
                              else int(bank_meta.get("n") or gate.n_bank)),
        "bank_centre": (None if not bank_meta else bank_meta.get("centre")),
        "bank_pca_mode": (None if not bank_meta else bank_meta.get("pca_mode")),
        "onnx": onnx, "samples": samples, "val_n": int(val1.size), "seed": int(seed),
        "margin": MARGIN_DEFAULT,
        "targets": {"ood_reject_min": TARGET_OOD, "false_reject_max": TARGET_FALSE,
                    "original_spec_ood_min": ORIGINAL_SPEC_OOD},
        "ood_definition": {
            "primary": list(primary),
            "extended": list(extended),
            "rationale": ("primary = 语义上不属于四类垃圾的真 OOD（TACO unresolved + 合成图），"
                          "用于可行性与选点；extended = data4/raw/** 中不在 samples4v3.csv 的真实"
                          "垃圾照片（TACO 整场景 / TrashNet），语义上仍在四类内，仅报告不参与选点。"),
        },
        "n_ood_primary": int(ood1.size), "n_ood_extended": int(ext1.size),
        "ood_source_counts": {g: int(metrics_by_group[g]["cos1"].size) for g in primary},
        "extended_source_counts": {g: int(metrics_by_group[g]["cos1"].size)
                                   for g in extended if g in metrics_by_group},
        "chosen": {"tau_cos": round(tau, 4), "metric": "cos1",
                   "ood_reject": chosen["ood_reject"],
                   "false_reject": chosen["false_reject"],
                   "youden_j": chosen["youden_j"],
                   "rule": pick1["rule"], "feasible": pick1["feasible"],
                   "deficit": pick1["deficit"],
                   "feasible_tau_range": pick1["tau_range_feasible"]},
        "recommended_operating_point": {
            "tau_cos": round(tau, 4), "metric": "cos1",
            "ood_reject": chosen["ood_reject"], "false_reject": chosen["false_reject"],
            "feasible": pick1["feasible"],
            "why": ("OOD>=0.80 且误拒<=0.03 可达 -> 取满足约束下 OOD 最大的点"
                    if pick1["feasible"] else
                    "目标不可达 -> 误拒预算优先（不误杀在域用户），OOD 取预算内最大"),
        },
        "operating_points": pick1["operating_points"],
        "per_source": per_source,
        "extended_at_chosen": extended_at_chosen,
        "sweep": pick1["sweep"],
        "alt_metric_knn5": {
            "k": ALT_K,
            "definition": "与 top-5 近邻余弦的均值（越大越像库内）",
            "chosen": {"tau_cos": round(tau5, 4), "metric": "cos5",
                       **{k2: pick5["chosen"][k2] for k2 in
                          ("ood_reject", "false_reject", "youden_j", "feasible")}},
            "operating_points": pick5["operating_points"],
            "per_source": per_source_cosk,
            "sweep": pick5["sweep"],
            "comparison": comparison,
        },
        "taco_unresolved_detail": {
            "unresolved_categories": taco["unresolved_categories"],
            "n_pure": len(taco["pure"]), "n_mixed_reported_only": len(taco["mixed"]),
            "n_skipped_because_used_as_crop": taco["skipped_used"]},
        "leftover_selection": {
            "datasets": ["taco", "trashnet"],
            "rule": ("data4/raw/** 中 rel_path 不在 samples4v3.csv、内容 sha1 未与库内样本重复；"
                     "TACO 原图须未产出训练 crop；同族 garbage12 余量单列为对照不算 OOD"),
            "n_taco_raw_unused": len(taco_raw), "n_trashnet_leftover": len(tn_left),
            "n_control": len(control)},
        "notes": ("rev2：bank 改为未中心化截断 SVD（pca_mean=0），投影公式与 app.novelty 不变。"
                  "cos1 仍是唯一生产指标；cos5 为标定期对照。可行性按 primary OOD 判定，"
                  "extended（语义在域的未见真实照片）单独报告以免把标签错误算成 OOD。"),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    table_p = REPO / table
    table_p.parent.mkdir(parents=True, exist_ok=True)
    table_p.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8")
    tau_p = REPO / tau_out
    tau_p.parent.mkdir(parents=True, exist_ok=True)
    tau_p.write_text(json.dumps({
        "tau_cos": payload["chosen"]["tau_cos"], "metric": "cos1",
        "margin": MARGIN_DEFAULT, "bank": bank, "bank_mb": bank_mb,
        "bank_n_prototypes": payload["bank_n_prototypes"],
        "bank_centre": payload["bank_centre"], "onnx": onnx,
        "ood_reject": payload["chosen"]["ood_reject"],
        "false_reject": payload["chosen"]["false_reject"],
        "feasible": payload["chosen"]["feasible"],
        "targets": payload["targets"], "n_ood_primary": payload["n_ood_primary"],
        "n_ood_extended": payload["n_ood_extended"],
        "extended_ood_reject_at_tau": extended_at_chosen["ood_reject"],
        "val_n": payload["val_n"],
        "recommended": payload["recommended_operating_point"],
        "calibrated_at": payload["calibrated_at"]}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(f"[i] cos1：tau={tau:.2f}  OOD={chosen['ood_reject']:.4f}  "
          f"误拒={chosen['false_reject']:.4f}  feasible={pick1['feasible']}  "
          f"rule={pick1['rule']}", flush=True)
    print(f"[i] cos5 对照：tau={tau5:.2f}  OOD={pick5['chosen']['ood_reject']:.4f}  "
          f"误拒={pick5['chosen']['false_reject']:.4f}  "
          f"feasible={pick5['feasible']}  winner={comparison['winner']}", flush=True)
    print(f"[i] 已写 {table_p}")
    print(f"[i] 已写 {tau_p}")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="新颖度门 tau_cos 标定（OOD 拒识 vs 库内误拒）")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--limit-val", type=int, default=DEFAULT_VAL_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--synth-dir", default=DEFAULT_SYNTH)
    ap.add_argument("--synth-n", type=int, default=200)
    ap.add_argument("--leftover-total", type=int, default=300)
    ap.add_argument("--leftover-per-dataset", type=int, default=150)
    ap.add_argument("--control-n", type=int, default=150)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--tau-out", default=DEFAULT_TAU)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    try:
        calibrate(args.onnx, args.bank, args.samples, val_n=args.limit_val,
                  seed=args.seed, synth_dir=args.synth_dir, synth_n=args.synth_n,
                  leftover_total=args.leftover_total,
                  leftover_per_dataset=args.leftover_per_dataset,
                  control_n=args.control_n, table=args.table, tau_out=args.tau_out,
                  cache=args.cache, image_size=args.image_size,
                  batch_size=args.batch_size, use_cache=not args.no_cache,
                  progress=not args.quiet)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
