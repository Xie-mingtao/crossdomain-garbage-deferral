"""标定服务端的弃权阈值（契约 §7 的 A1/A4），并把结果写成可直接粘贴的配置片段。

为什么需要它
------------
`configs/app.yaml` 里的两个阈值决定 `/predict` 的三种决策分支：

| 阈值 | 分支 | 契约 |
| --- | --- | --- |
| `deferral.threshold` | **校准后**置信度低于它 → `defer`（人工复核） | A1 |
| `deferral.entropy_threshold` | 校准后预测熵**高于**它 → `out_of_distribution` | A4 |

手工填这两个数极易出错。实测过的两个坑：

1. **阈值与温度必须配套标定**。温度 T 很大时 `softmax(z/T)` 近似均匀，
   输出熵恒为 ln 6 ≈ 1.7915；此时若 `entropy_threshold = 1.2`，**任何输入都被判 OOD**，
   `/predict` 永远返回 `class_name="unknown"`，A1 的 `accept` 分支不可达
   （答辩演示会一直显示"unknown"）。本机实测就踩到了这个组合。
2. **阈值要对着部署所面向的那个域标定**。本项目面向跨域（目标域），
   用源域标定出的阈值到目标域上会失准。

本工具的做法：**在验证集上扫阈值，按目标弃权率（默认 10%）取分位点**，
并同时报告该点下的精度/覆盖率，让"阈值——复核量——精度"的关系可见。

用法
----
    # 标定并打印配置片段（用 tgt_val 作校准集）
    python tools/calibrate_serving.py --onnx artifacts/models/<id>.onnx \
        --temperature artifacts/temperatures/<id>.json --ts src \
        --split tgt_val --target-defer-rate 0.10

    # 只算不清零：指定要评估的多个 split
    python tools/calibrate_serving.py ... --split tgt_val,tgt_test

退出码：0 成功；2 前置缺失；4 配置非法。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analysis.lib.config import project_path
from analysis.lib.probs import to_probs


def log(msg: str) -> None:
    print(msg, flush=True)


def _find_temperature_file(temp_dir: Path, run_id: str) -> Path | None:
    """按 run_id 在温度目录里找到那份温度文件（sidecar 里带 run_id）。"""
    for f in sorted(Path(temp_dir).glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("run_id") == run_id:
            return f
    return None


def _read_temperature(path: Path, ts_setting: str) -> float:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    member = (d.get("members") or [{}])[0]
    key = {"none": None, "src": "T_src", "tgt_oracle": "T_tgt_oracle"}.get(ts_setting)
    if key is None:
        return 1.0
    T = member.get(key)
    if T is None:
        raise ValueError(f"温度文件里 {key} 为 null（{path}）：该口径不可用于部署")
    T = float(T)
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"温度非法：{T}")
    return T


def _split_rows(samples_csv: Path, raw_root: Path, split: str) -> list[dict]:
    rows = []
    with open(samples_csv, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split_name"] != split:
                continue
            p = raw_root / r["rel_path"]
            if p.is_file():
                rows.append({"path": p, "label": int(r["class_id"])})
    return rows


def _infer_onnx(onnx: Path, rows: list[dict], image_size: int) -> np.ndarray:
    """返回 (N, C) logits。预处理与 `train/export_logits.py` 保持一致。"""
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def prep(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            im = im.convert("RGB")
            # center-crop 到正方形再 resize（与 torchvision CenterCrop 语义一致）
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            im = im.resize((image_size, image_size), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - mean) / std
        return np.transpose(a, (2, 0, 1))

    batch = np.stack([prep(r["path"]) for r in rows]).astype(np.float32)
    outs = sess.run(None, {in_name: batch})
    return np.asarray(outs[0], dtype=np.float64)


def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -(p * np.log(np.clip(p, eps, None))).sum(axis=1)


def _percentile_threshold(values: np.ndarray, rate: float, tail: str) -> float:
    """按目标比例取分位点；tail='upper' 取上分位（越大越异常），'lower' 取下分位。"""
    q = (1.0 - rate) if tail == "upper" else rate
    return float(np.quantile(values, q))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="标定服务端弃权阈值（A1/A4）")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--temperature", default=None, help="温度 json；不给则 T=1（ts=none）")
    ap.add_argument("--ts", default="src", choices=["none", "src", "tgt_oracle"])
    ap.add_argument("--samples-csv", default="data/splits/samples.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--split", default="tgt_val", help="逗号分隔；第一个用于定阈值")
    ap.add_argument("--target-defer-rate", type=float, default=0.10,
                    help="目标弃权率（默认 0.10 = 10%% 送人工）")
    ap.add_argument("--target-ood-rate", type=float, default=0.05,
                    help="目标 OOD 拒识率（默认 0.05，上分位）")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--out", default="artifacts/tables/serving_thresholds.json")
    ap.add_argument("--write-config", default=None,
                    help="把标定结果写成可用的 app.yaml（如 configs/app.yaml）；"
                         "同时回填 model.run_id / onnx_path / temperature 三处")
    ap.add_argument("--run-id", default=None,
                    help="部署用的 run_id（默认取 ONNX 文件名）")
    args = ap.parse_args(argv)

    onnx = project_path(args.onnx)
    if not onnx.is_file():
        log(f"ERROR: ONNX 不存在：{onnx}")
        return 2
    if args.temperature and not project_path(args.temperature).is_file():
        log(f"ERROR: 温度文件不存在：{project_path(args.temperature)}")
        return 2
    if not (0.0 < args.target_defer_rate < 1.0) or not (0.0 < args.target_ood_rate < 1.0):
        log("ERROR: 目标比例必须在 (0,1) 内")
        return 4

    # ---- ts≠none 时自动找温度文件；找不到就**拒绝**，绝不静默 T=1 ----
    # 为什么必须拒绝：`_read_temperature` 只在给了文件时被调用，早期写法在"没给文件"时
    # 直接 `T=1.0` —— 于是 `--ts src` 会**安静地按 T=1 标定**，产出一份自相矛盾的配置
    # （ts_setting=src 但 temperature.file=null），服务端读它又退回 T=1。
    # 实测踩到：`--ts tgt_oracle` 生成的配置 `file: null`，与"启用 oracle 温度"的意图相反。
    if args.ts != "none" and not args.temperature:
        guess = _find_temperature_file(project_path("artifacts/temperatures"),
                                      args.run_id or onnx.stem)
        if guess is not None:
            args.temperature = str(guess)
            log(f"  自动定位温度文件：{guess}")
        else:
            log(f"ERROR: --ts {args.ts} 需要温度文件，但 --temperature 未给，"
                f"且 artifacts/temperatures 下找不到 run_id={args.run_id or onnx.stem} 的文件。")
            log("       若确实要用 T=1，请显式写 --ts none（避免产出"
                "ts_setting 与 temperature.file 互相矛盾的配置）。")
            return 4

    T = _read_temperature(project_path(args.temperature), args.ts) if args.temperature else 1.0
    splits = [s.strip() for s in args.split.split(",") if s.strip()]
    samples_csv, raw_root = project_path(args.samples_csv), project_path(args.raw_root)

    log("=" * 78)
    log("服务端阈值标定")
    log("=" * 78)
    log(f"  ONNX      : {onnx}")
    log(f"  温度      : {args.temperature or '（未给，T=1）'}   ts={args.ts}   T={T:.6g}")
    log(f"  校准集    : {splits[0]}（用于定阈值）")
    log(f"  目标弃权率: {args.target_defer_rate:.1%}   目标 OOD 率: {args.target_ood_rate:.1%}")
    log("")

    per_split: dict[str, dict] = {}
    for sp in splits:
        rows = _split_rows(samples_csv, raw_root, sp)
        if not rows:
            log(f"  ⚠️ {sp}：samples.csv 里没有可用样本，跳过")
            continue
        logits = _infer_onnx(onnx, rows, args.image_size)
        y = np.array([r["label"] for r in rows], dtype=np.int64)
        p = to_probs(logits, T=T)
        conf = p.max(axis=1)
        ent = _entropy(p)
        pred = p.argmax(axis=1)
        acc = float((pred == y).mean())
        per_split[sp] = {"n": int(len(rows)), "accuracy": acc,
                         "conf": conf, "entropy": ent,
                         "T": T}
        log(f"  [{sp}] n={len(rows)}  精度={acc:.4f}  "
            f"置信度 均值={conf.mean():.4f} 区间=[{conf.min():.4f},{conf.max():.4f}]  "
            f"熵 均值={ent.mean():.4f} 区间=[{ent.min():.4f},{ent.max():.4f}]")

    if not per_split:
        log("ERROR: 没有任何 split 可用")
        return 2

    base = per_split[splits[0]] if splits[0] in per_split else next(iter(per_split.values()))
    thr_conf = _percentile_threshold(base["conf"], args.target_defer_rate, "lower")
    thr_ent = _percentile_threshold(base["entropy"], args.target_ood_rate, "upper")

    log("")
    log("标定结果（分位点法）")
    log(f"  deferral.threshold         = {thr_conf:.4f}"
        f"  （{args.target_defer_rate:.0%} 分位：约 {args.target_defer_rate:.0%} 的校准集样本低于它）")
    log(f"  deferral.entropy_threshold = {thr_ent:.4f}"
        f"  （{1 - args.target_ood_rate:.0%} 分位：约 {args.target_ood_rate:.0%} 高于它）")

    # 该阈值在各 split 上会产生的弃权率/OOD 率（让"复核量"可见）
    log("")
    log("各 split 上的实际触发率")
    log("  split        弃权率(conf<thr)   OOD率(ent>thr)   会被判 unknown")
    for sp, d in per_split.items():
        dr = float((d["conf"] < thr_conf).mean())
        orr = float((d["entropy"] > thr_ent).mean())
        d["defer_rate"] = dr          # 供 --write-config 回填 estimated_review_rate_pct
        d["ood_rate"] = orr
        log(f"  {sp:12s} {dr:16.1%} {orr:15.1%}   {orr:16.1%}")

    log("")
    log("一个自我检查（重要）")
    if thr_ent >= float(base["entropy"].max()) - 1e-9:
        log("  ⚠️ 算出的熵阈值 ≥ 校准集最大熵：说明校准集内没有样本会被判 OOD。")
        log("     若部署时要固定拒识一部分输入，请用更大的 --target-ood-rate。")
    if thr_ent <= float(base["entropy"].min()) + 1e-9:
        log("  ⚠️ 算出的熵阈值 ≤ 校准集最小熵：**任何输入都会被判 OOD**（A1 的 accept 分支不可达）。")
        log("     这正是 T 过大 + 手工设 1.2 时踩到的坑；请检查 T 与 --target-ood-rate。")
    if abs(thr_ent - 1.2) < 0.5:
        log("  · 提示：手工常用的 1.20 与本标定值接近，但**巧合不代表正确**——请用本工具的值。")

    payload = {
        "schema_version": "1.0.0",
        "command": "python tools/calibrate_serving.py " + " ".join(argv or sys.argv[1:]),
        "onnx": str(onnx), "ts_setting": args.ts, "T": T,
        "calibration_split": splits[0],
        "target_defer_rate": args.target_defer_rate,
        "target_ood_rate": args.target_ood_rate,
        "suggested": {"deferral.threshold": thr_conf,
                      "deferral.entropy_threshold": thr_ent},
        "per_split": {sp: {"n": d["n"], "accuracy": d["accuracy"],
                           "conf_mean": float(d["conf"].mean()),
                           "conf_min": float(d["conf"].min()),
                           "conf_max": float(d["conf"].max()),
                           "entropy_mean": float(d["entropy"].mean()),
                           "entropy_min": float(d["entropy"].min()),
                           "entropy_max": float(d["entropy"].max()),
                           "defer_rate_at_threshold": float((d["conf"] < thr_conf).mean()),
                           "ood_rate_at_threshold": float((d["entropy"] > thr_ent).mean())}
                      for sp, d in per_split.items()},
    }
    out = project_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("")
    log(f"已写入：{out}")
    log("")
    log("把下面两行粘进 configs/app.yaml 的 deferral 段（顺便回填 model/temperature 三处）：")
    log(f"  threshold: {thr_conf:.4f}")
    log(f"  entropy_threshold: {thr_ent:.4f}")

    if args.write_config:
        run_id = args.run_id or onnx.stem
        temp_rel = (str(Path(args.temperature)) if args.temperature else "")
        tpl = f"""# M10 原型服务配置（契约 §7）
# 本文件由 tools/calibrate_serving.py --write-config 生成，阈值来自实测分位点标定：
#   校准集      {splits[0]}（n={base['n']}）
#   目标弃权率  {args.target_defer_rate:.1%}  → threshold = {thr_conf:.4f}
#   目标 OOD 率 {args.target_ood_rate:.1%}  → entropy_threshold = {thr_ent:.4f}
# 重新标定：python -m tools.calibrate_serving --onnx {args.onnx} \\
#   {('--temperature ' + temp_rel + ' ') if temp_rel else ''}--ts {args.ts} --split tgt_val,tgt_test
model:
  method: msp
  run_id: "{run_id}"
  onnx_path: artifacts/models/{run_id}.onnx
  backbone: efficientnet_b0
  image_size: {args.image_size}
  preprocess: resize224_centercrop_imagenet_norm
temperature:
  file: {temp_rel or "null"}
  ts_setting: {args.ts}
deferral:
  threshold: {thr_conf:.4f}                 # 校准置信度低于它 → defer（契约 A1）
  entropy_threshold: {thr_ent:.4f}          # 校准预测熵高于它 → out_of_distribution（契约 A4）
  estimated_review_rate_pct: {round(100.0 * base.get('defer_rate', args.target_defer_rate), 2)}
  work_point_note: "阈值由 tools/calibrate_serving.py 在 {splits[0]} 上按分位点标定（T={T:.6g}）"
server:
  host: 127.0.0.1
  port: 5000
  max_content_mb: 10
"""
        cfg_path = project_path(args.write_config)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(tpl, encoding="utf-8", newline="\n")
        log("")
        log(f"已写入配置：{cfg_path}")
        log(f"  自检：python -m app.serve --config {args.write_config} --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
