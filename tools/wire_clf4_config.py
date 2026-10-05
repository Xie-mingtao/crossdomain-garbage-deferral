"""tools/wire_clf4_config - 标定四分类阈值并把结果回填 configs/app.yaml。

用法::

    python -m tools.wire_clf4_config --run artifacts/clf4/runs/gcnet_eb3-s0 --dry-run
    python -m tools.wire_clf4_config --run artifacts/clf4/runs/gcnet_eb3-s0

做四件事：

1. 在 val_logits.npz 上按目标复核率取 conf 分位点 -> tau_conf；
   按目标高熵率取 entropy 分位点 -> tau_entropy（entropy 用自然对数，ln4 约 1.386）；
2. 在 test_logits.npz 上报告 coverage / selective accuracy / 弃权后人工兜底准确率；
3. 把 run_id / onnx_path / backbone / tau_conf / tau_entropy / calibrated=true 写回
   configs/app.yaml 的 classifier4 段（只替换该段内的 key: value 行，保留注释）；
4. 落 artifacts/clf4/tables/T15_threshold_calibration.json（可重复运行，按 run 覆盖）。

退出码：0 成功；2 输入缺失；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = "configs/app.yaml"
DEFAULT_TABLES = "artifacts/clf4/tables"


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def calibrate(probs, target_rate):
    """按目标复核率取 conf 分位点（与 tools/eval_review_sim.calibrate_tau 同口径）。"""
    conf = probs.max(axis=1)
    k = max(1, int(round(target_rate * len(conf))))
    return float(np.sort(conf)[k - 1])


def calibrate_entropy(probs, target_rate):
    ent = _entropy(probs)
    k = int(round((1.0 - target_rate) * len(ent)))
    k = max(0, min(k, len(ent) - 1))
    return float(np.sort(ent)[k])


def selective_metrics(probs, labels, tau):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    keep = conf >= tau
    n = len(labels)
    n_keep = int(keep.sum())
    acc_keep = float((pred[keep] == labels[keep]).mean()) if n_keep else None
    acc_all = float((pred == labels).mean())

    def macro_f1(mask):
        if not mask.any():
            return None
        f1s = []
        for c in sorted(set(int(v) for v in labels[mask])):
            tp = int(((pred == c) & (labels == c) & mask).sum())
            fp = int(((pred == c) & (labels != c) & mask).sum())
            fn = int(((pred != c) & (labels == c) & mask).sum())
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        return float(np.mean(f1s)) if f1s else None

    m_all = macro_f1(np.ones(n, dtype=bool))
    m_keep = macro_f1(keep)
    return {
        "n": n,
        "n_kept": n_keep,
        "coverage": round(n_keep / n, 6) if n else None,
        "review_trigger_rate": round(1.0 - n_keep / n, 6) if n else None,
        "accuracy_all": round(acc_all, 6),
        "selective_accuracy": round(acc_keep, 6) if acc_keep is not None else None,
        "accuracy_with_oracle_human": 1.0,
        "macro_f1_all": None if m_all is None else round(m_all, 6),
        "macro_f1_kept": None if m_keep is None else round(m_keep, 6),
    }


def _fmt(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return ("%.6g" % value)
    if isinstance(value, str):
        return ('"%s"' % value) if value else '""'
    return str(value)


def patch_config(text, section, updates, comment=None):
    """在 YAML 文本里替换 section 段内的 key: value 行（保留其余内容与注释）。"""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.rstrip() == (section + ":"):
            start = i
            break
    if start is None:
        raise KeyError("配置里找不到段落 " + section)
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j] and not lines[j][0].isspace():
            end = j
            break
    seen = set()
    for j in range(start + 1, end):
        m = re.match(r"^(\s+)([A-Za-z_][A-Za-z0-9_]*):(.*)$", lines[j])
        if not m:
            continue
        key = m.group(2)
        if key in updates:
            pad = m.group(1)
            rest = m.group(3)
            inline = rest.split("#", 1)[1].strip() if "#" in rest else ""
            tail = ("   # " + inline) if inline else ""
            lines[j] = pad + key + ": " + _fmt(updates[key]) + tail
            seen.add(key)
    missing = sorted(set(updates) - seen)
    if missing:
        block = [("  " + k + ": " + _fmt(updates[k])) for k in missing]
        lines[end:end] = block
    out = "\n".join(lines) + "\n"
    if comment:
        banner = "\n".join(comment)
        # 幂等：重复运行（收口流水线会反复调用）不得把 banner 叠加成多份
        if comment[0] not in out:
            out = out.replace("# ---- M12", banner + "\n# ---- M12", 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="四分类阈值标定 + configs/app.yaml 回填")
    ap.add_argument("--run", required=True, help="如 artifacts/clf4/runs/gcnet_eb3-s0")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--out", default=DEFAULT_TABLES)
    ap.add_argument("--target-defer-rate", type=float, default=0.10)
    ap.add_argument("--target-entropy-rate", type=float, default=0.05)
    ap.add_argument("--onnx", default="")
    ap.add_argument("--backbone", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-config", action="store_true",
                    help="只追加/更新 T15 标定表，不回填 configs/app.yaml（多 seed 标定用）")
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    need = ["val_logits.npz", "test_logits.npz", "log.json"]
    missing = [f for f in need if not (run_dir / f).is_file()]
    if missing:
        print("ERROR: " + str(run_dir) + " 缺 " + str(missing) + "；先完成训练", file=sys.stderr)
        return 2

    log = json.loads((run_dir / "log.json").read_text(encoding="utf-8"))
    model = log["config"]["model"]
    with np.load(run_dir / "val_logits.npz") as z:
        val_p = _softmax(z["logits"])
        val_y = z["labels"]
    with np.load(run_dir / "test_logits.npz", allow_pickle=True) as z:
        test_p = _softmax(z["logits"])
        test_y = z["labels"]

    tau = calibrate(val_p, args.target_defer_rate)
    tau_ent = calibrate_entropy(val_p, args.target_entropy_rate)
    val_m = selective_metrics(val_p, val_y, tau)
    test_m = selective_metrics(test_p, test_y, tau)

    onnx = args.onnx or ("artifacts/clf4/models/" + model + ".onnx")
    payload = {
        "run_dir": run_dir.as_posix(),
        "run_id": run_dir.name,
        "model": model,
        "backbone": args.backbone or model,
        "image_size": int(log["config"].get("image_size", 224)),
        "best_val_macro_f1": log.get("best", {}).get("val_macro_f1"),
        "target_defer_rate": args.target_defer_rate,
        "target_entropy_rate": args.target_entropy_rate,
        "tau_conf": round(tau, 6),
        "tau_entropy": round(tau_ent, 6),
        "val": val_m,
        "test": test_m,
        "onnx_path": onnx,
        "calibrated": True,
    }

    tables = Path(args.out)
    tables.mkdir(parents=True, exist_ok=True)
    out_json = tables / "T15_threshold_calibration.json"
    store = {"runs": []}
    if out_json.is_file():
        try:
            store = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            store = {"runs": []}
    store.setdefault("runs", [])
    store["runs"] = [r for r in store["runs"] if r.get("run_id") != payload["run_id"]]
    store["runs"].append(payload)
    store["runs"].sort(key=lambda r: str(r.get("run_id")))

    cfg_path = Path(args.config)
    text = cfg_path.read_text(encoding="utf-8")
    updates = {
        "run_id": payload["run_id"],
        "onnx_path": onnx,
        "backbone": payload["backbone"],
        "tau_conf": payload["tau_conf"],
        "tau_entropy": payload["tau_entropy"],
        "calibrated": True,
    }
    comment = [
        "# 标定来源：" + run_dir.as_posix() + "（val n=" + str(val_m["n"]) + "，目标复核率 %.1f%%）" % (args.target_defer_rate * 100),
        "#   tau_conf=%.4f  tau_entropy=%.4f" % (payload["tau_conf"], payload["tau_entropy"]),
        "#   val: coverage=%s selective_acc=%s" % (val_m["coverage"], val_m["selective_accuracy"]),
        "#   test: accuracy=%s review_rate=%s" % (test_m["accuracy_all"], test_m["review_trigger_rate"]),
        "# 重跑：python -m tools.wire_clf4_config --run " + run_dir.as_posix(),
    ]
    new_text = patch_config(text, "classifier4", updates, comment)

    if args.dry_run:
        print("[dry-run] 不写盘。将回填：" + json.dumps(updates, ensure_ascii=False))
    else:
        out_json.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.no_config:
            print("[wire_clf4_config] 只更新 T15（--no-config，未动 configs）：" + str(out_json))
        else:
            cfg_path.write_text(new_text, encoding="utf-8")
            print("[wire_clf4_config] 已更新 " + str(cfg_path) + " 与 " + str(out_json))
    print("[wire_clf4_config] %s tau_conf=%.4f tau_entropy=%.4f | val sel_acc=%s coverage=%s | test acc=%s"
          % (payload["run_id"], payload["tau_conf"], payload["tau_entropy"],
             val_m["selective_accuracy"], val_m["coverage"], test_m["accuracy_all"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
