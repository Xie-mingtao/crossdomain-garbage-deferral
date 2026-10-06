"""tools/calibrate_evidence - 多证据融合口径下的阈值标定与配置回填（D-21）。

做什么
------
1. 在**标定集**（默认 RealWaste 独立划分的 split=val）上算出三通道融合概率；
2. 按目标复核率（默认 10%）取 `tau_conf` 分位点；按目标拒识率（默认 5%）取
   `tau_entropy` 分位点；
3. 在**诚实测试集**（split=test，与训练池 sha1 零重叠）上如实报告：覆盖率、
   覆盖内准确率、平衡准确率、macro-F1、端到端准确率、转人工率；
4. 可选 `--write-config` 把阈值回填 `configs/app.yaml` 的 `classifier4` 段并置
   `calibrated: true`（**默认不写**，避免误改冻结配置）。

为什么不能沿用旧阈值
--------------------
旧 `tau_conf`/`tau_entropy` 是在**四分类头单独**的分数分布上标定的；融合后置信度整体
抬高，沿用旧阈值会让复核率掉到失真水平（实测旧阈值下复核率 7.7%，而标定目标为 10%）。
分数口径变了就必须重新标定——这是 docs\\07 §6 的口径纪律。

用法
----
    python -m tools.calibrate_evidence                       # 只报告
    python -m tools.calibrate_evidence --write-config        # 回填阈值
    python -m tools.calibrate_evidence --target-review 0.12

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

from tools.eval_open_set import (  # noqa: E402
    entropy, fine_to_coarse, fuse, rows_realwaste_split, run_onnx, summarize_metrics,
)

DEFAULT_ONNX = "artifacts/clf4/models_v2/gcnet_eb3r.onnx"
DEFAULT_FINE = "artifacts/clf4/models_v2/gcnet_eb3r-fine.onnx"
DEFAULT_BANK = "artifacts/clf4/knn/bank.npz"
DEFAULT_OUT = "artifacts/clf4/tables/T22_evidence_calibration.json"
CONFIG = REPO / "configs" / "app.yaml"


def channels_for(rows, onnx, fine_onnx, bank_path, weights, kk, mode, per_class, pool):
    """返回 (fused_probs, coarse_probs, detail)。缺任何一个通道都如实降级。"""
    p4, emb = run_onnx(str(REPO / onnx), rows, progress=False)
    parts = [(p4.astype(np.float64), weights["coarse"])]
    detail = {"channels": ["coarse"], "onnx": onnx}
    if fine_onnx and (REPO / fine_onnx).is_file():
        p12, _ = run_onnx(str(REPO / fine_onnx), rows, progress=False)
        parts.append((fine_to_coarse(p12).astype(np.float64), weights["fine"]))
        detail["channels"].append("fine")
        detail["fine_onnx"] = fine_onnx
    knn_out = None
    if bank_path and (REPO / bank_path).is_file() and emb is not None:
        from clf4.knn import EmbeddingBank
        bank = EmbeddingBank.load(REPO / bank_path)
        knn_out = bank.query(emb, k=kk, mode=mode, per_class=per_class, pool_k=pool)
        parts.append((np.array([q["probs"] for q in knn_out], dtype=np.float64), weights["knn"]))
        detail["channels"].append("knn")
        detail["bank"] = bank_path
        detail["bank_size"] = len(bank)
    if len(parts) < 2:
        detail["note"] = "可用通道 < 2，未融合，退化为四分类头"
        return p4.astype(np.float64), p4.astype(np.float64), detail, knn_out
    return fuse(*[p for p, _ in parts]).astype(np.float64), p4.astype(np.float64), detail, knn_out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="多证据融合阈值标定")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--fine-onnx", default=DEFAULT_FINE)
    ap.add_argument("--bank", default=DEFAULT_BANK)
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--target-review", type=float, default=0.10,
                    help="目标复核率（按标定集置信度分位点定 tau_conf）")
    ap.add_argument("--target-reject", type=float, default=0.05,
                    help="目标拒识率（按标定集熵分位点定 tau_entropy）")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-mode", default="balanced", choices=["vote", "balanced", "centroid"])
    ap.add_argument("--knn-per-class", type=int, default=3)
    ap.add_argument("--knn-pool", type=int, default=100)
    ap.add_argument("--w-coarse", type=float, default=0.35)
    ap.add_argument("--w-fine", type=float, default=0.35)
    ap.add_argument("--w-knn", type=float, default=1.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args(argv)

    if not (REPO / args.onnx).is_file():
        print(f"[X] ONNX 不存在：{args.onnx}", file=sys.stderr)
        return 2
    weights = {"coarse": args.w_coarse, "fine": args.w_fine, "knn": args.w_knn}
    t0 = time.time()

    calib_rows = rows_realwaste_split(args.calib_split)
    test_rows = rows_realwaste_split(args.test_split)
    yc = np.array([r["coarse"] for r in calib_rows], dtype=np.int64)
    yt = np.array([r["coarse"] for r in test_rows], dtype=np.int64)
    print(f"[i] 标定集 n={len(calib_rows)}  测试集 n={len(test_rows)}")

    kw = dict(kk=args.knn_k, mode=args.knn_mode, per_class=args.knn_per_class, pool=args.knn_pool)
    pc, p4c, dc, _ = channels_for(calib_rows, args.onnx, args.fine_onnx, args.bank, weights, **kw)
    pt, p4t, dt, _ = channels_for(test_rows, args.onnx, args.fine_onnx, args.bank, weights, **kw)

    conf_c, ent_c = pc.max(axis=1), entropy(pc)
    tau_conf = float(np.quantile(conf_c, args.target_review))
    tau_ent = float(np.quantile(ent_c, 1.0 - args.target_reject))

    def report(probs, y):
        conf, ent = probs.max(axis=1), entropy(probs)
        keep = (conf >= tau_conf) & (ent <= tau_ent)
        m = summarize_metrics(y[keep], probs.argmax(axis=1)[keep]) if keep.any() else {}
        full = summarize_metrics(y, probs.argmax(axis=1))
        return {
            "coverage": float(keep.mean()),
            "covered_accuracy": m.get("accuracy"),
            "covered_balanced_accuracy": m.get("balanced_accuracy"),
            "covered_macro_f1": m.get("macro_f1"),
            "end_to_end_accuracy": float((probs.argmax(axis=1) == y).mean()),
            "all_coverage_metrics": full,
            "deferred_n": int((~keep).sum()),
        }

    out = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "onnx": args.onnx, "fine_onnx": args.fine_onnx, "bank": args.bank,
        "weights": weights, "knn": {"k": args.knn_k, "mode": args.knn_mode,
                                    "per_class": args.knn_per_class, "pool": args.knn_pool},
        "target_review_rate": args.target_review, "target_reject_rate": args.target_reject,
        "tau_conf": tau_conf, "tau_entropy": tau_ent,
        "calibration_detail": dc, "test_detail": dt,
        "calib": report(pc, yc), "test": report(pt, yt),
        "coarse_only_test": {
            "accuracy": summarize_metrics(yt, p4t.argmax(axis=1))["accuracy"],
            "balanced_accuracy": summarize_metrics(yt, p4t.argmax(axis=1))["balanced_accuracy"],
            "macro_f1": summarize_metrics(yt, p4t.argmax(axis=1))["macro_f1"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n[i] 通道 {dt['channels']}  画像库 {dt.get('bank_size', '-')}")
    print(f"[i] 标定阈值 tau_conf={tau_conf:.4f}  tau_entropy={tau_ent:.4f} "
          f"(目标复核 {args.target_review:.0%} / 拒识 {args.target_reject:.0%})")
    print(f"\n=== 测试集（未见过的新图）===")
    for k in ("coverage", "covered_accuracy", "covered_balanced_accuracy",
              "covered_macro_f1", "end_to_end_accuracy", "deferred_n"):
        print(f"  {k:<26} {out['test'][k]}")
    print(f"  四分类头单独口径            acc={out['coarse_only_test']['accuracy']:.4f} "
          f"bal={out['coarse_only_test']['balanced_accuracy']:.4f} "
          f"macroF1={out['coarse_only_test']['macro_f1']:.4f}")
    print(f"\n[i] 已写 {out_path}  耗时 {out['elapsed_s']}s")

    if args.write_config:
        txt = CONFIG.read_text(encoding="utf-8")
        txt2 = re.sub(r"(?m)^(  tau_conf:).*$", lambda m: f"{m.group(1)} {tau_conf:.6f}", txt)
        txt2 = re.sub(r"(?m)^(  tau_entropy:).*$", lambda m: f"{m.group(1)} {tau_ent:.6f}", txt2)
        txt2 = re.sub(r"(?m)^(  calibrated:).*$", lambda m: f"{m.group(1)} true", txt2)
        if txt2 == txt:
            print("[!] 配置未匹配到 tau_conf/tau_entropy/calibrated，未写入", file=sys.stderr)
            return 2
        CONFIG.write_text(txt2, encoding="utf-8", newline="\n")
        print(f"[i] 已回填 {CONFIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
