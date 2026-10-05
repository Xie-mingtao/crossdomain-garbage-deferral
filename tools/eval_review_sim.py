"""tools/eval_review_sim - 人工审核闭环的**系统级**评估（论文 §系统评估用）。

方法（docs\\30 §4，全部用测试集 oracle 标签）
------------------------------------------
1. **标定**：在 ``val_logits.npz`` 上按目标复核率 ``--target-defer-rate``（默认 0.10）
   取分位点得到 ``tau_conf``（不再沿用训练默认值）；
2. **原型库**：从训练集随机抽 ``--prototype-fraction``（默认 0.10）的样本，用模型画像
   （分类头前池化特征）建库，标签取 oracle —— 这是"上线前已人工确认过的样本"的代理；
3. **测试**：``conf4 < tau_conf`` 记为触发人工；查原型最近邻，``cos >= memory_accept_cos``
   记为记忆命中，类别取原型标签；
4. **报告**：复核触发率、记忆命中率、记忆建议准确率、未命中时的模型准确率、
   **系统最终准确率**（命中且记忆对 → 对；命中但错 → 由人工兜底 → 对；未命中 → 人工 → 对）。

**关键假设（论文必须写明）**：人工确认一律正确（oracle），故"人工兜底后"必然正确；
因此系统最终准确率上界为 1.0，真正的可比较指标是**复核触发率**与**记忆命中率**，
以及"记忆建议准确率"（记忆在多大程度上可以直接信）。

输出：``artifacts/clf4/tables/T11_review_simulation.json`` + 控制台摘要。
退出码：0 成功；2 输入缺失；1 未预期异常。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from clf4.data import filter_split, load_samples, make_loader
from clf4.models import build_model
from clf4.train import extract_features, resolve_device

DEFAULT_TABLES = "artifacts/clf4/tables"


def calibrate_tau(val_logits, val_labels, target_rate: float) -> float:
    """按目标复核率取 conf4 的经验分位点（conf4 = softmax 最大值）。"""
    from analysis.lib.probs import to_probs
    conf = to_probs(np.asarray(val_logits, dtype=np.float64)).max(axis=1)
    k = max(1, int(round(target_rate * len(conf))))
    return float(np.sort(conf)[k - 1])


def simulate(test_logits, test_labels, test_emb, protos_emb, protos_labels,
             tau_conf: float, accept_cos: float) -> dict:
    from analysis.lib.probs import to_probs
    probs = to_probs(np.asarray(test_logits, dtype=np.float64))
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    deferred = conf < tau_conf
    n = len(conf)
    hit = np.zeros(n, dtype=bool)
    mem_label = np.full(n, -1, dtype=int)
    pe = np.asarray(protos_emb, dtype=np.float32)
    pl = np.asarray(protos_labels, dtype=int)
    if pe.shape[0] and test_emb.shape[0]:
        pn = np.linalg.norm(pe, axis=1, keepdims=True)
        pnorm = np.divide(pe, pn, out=np.zeros_like(pe), where=pn > 0)
        te = np.asarray(test_emb, dtype=np.float32)
        tn = np.linalg.norm(te, axis=1, keepdims=True)
        tnorm = np.divide(te, tn, out=np.zeros_like(te), where=tn > 0)
        sims = tnorm @ pnorm.T                       # (n, P)
        best = sims.argmax(axis=1)
        best_cos = sims[np.arange(n), best]
        hit = deferred & (best_cos >= accept_cos)
        mem_label = np.where(hit, pl[best], -1)
    n_def = int(deferred.sum())
    n_hit = int(hit.sum())
    mem_ok = int((mem_label[hit] == test_labels[hit]).sum()) if n_hit else 0
    model_ok_deferred = int((pred[deferred] == test_labels[deferred]).sum()) if n_def else 0
    # 系统最终（假设人工 oracle）：命中且记忆对 -> 自动正确；其余由人工兜底 -> 正确
    auto_wrong = int(((mem_label[hit] != test_labels[hit])).sum()) if n_hit else 0
    return {
        "n_test": n,
        "tau_conf": round(float(tau_conf), 6),
        "n_deferred": n_def,
        "review_trigger_rate": round(n_def / n, 6) if n else None,
        "n_memory_hit": n_hit,
        "memory_hit_rate": round(n_hit / n_def, 6) if n_def else None,
        "memory_suggestion_accuracy": round(mem_ok / n_hit, 6) if n_hit else None,
        "model_accuracy_on_deferred": round(model_ok_deferred / n_def, 6) if n_def else None,
        "model_accuracy_on_test": round(float((pred == test_labels).mean()), 6),
        "auto_handled_rate": round(1.0 - (n_def - n_hit) / n, 6) if n else None,
        "memory_auto_errors": auto_wrong,
        "system_accuracy_oracle_human": 1.0,
        "note": "system_accuracy_oracle_human 恒为 1.0（人工=oracle 的建模假设）；"
                "可比较的是 review_trigger_rate / memory_hit_rate / memory_suggestion_accuracy。",
    }


def run(run_dir: str | Path, samples: str, raw: str, target_defer_rate: float = 0.10,
        prototype_fraction: float = 0.10, accept_cos: float = 0.90,
        device: str = "auto", seed: int = 0) -> dict:
    import torch

    run_dir = Path(run_dir)
    needed = ["best.pt", "val_logits.npz", "test_logits.npz", "test_embed.npz"]
    missing = [f for f in needed if not (run_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir} 缺少 {missing}；先跑 python -m clf4.train")
    log = json.loads((run_dir / "log.json").read_text(encoding="utf-8"))
    model_name = log["config"]["model"]
    image_size = int(log["config"]["image_size"])
    dev = resolve_device(device)

    model = build_model(model_name, n_classes=4, pretrained=False).to(dev)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu",
                                     weights_only=False)["state_dict"])
    model.eval()

    rows = load_samples(samples)
    train_rows = filter_split(rows, "train")
    rng = np.random.default_rng(seed)
    k = max(1, int(round(prototype_fraction * len(train_rows))))
    idx = np.sort(rng.choice(len(train_rows), size=min(k, len(train_rows)), replace=False))
    proto_rows = [train_rows[i] for i in idx]
    loader, _ = make_loader(proto_rows, raw_root=raw, image_size=image_size, train=False,
                            batch_size=32, num_workers=0, shuffle=False)
    pe, pl = extract_features(model, loader, dev)

    with np.load(run_dir / "val_logits.npz") as z:
        tau = calibrate_tau(z["logits"], z["labels"], target_defer_rate)
    with np.load(run_dir / "test_logits.npz", allow_pickle=True) as z:
        test_logits, test_labels = z["logits"], z["labels"]
    with np.load(run_dir / "test_embed.npz", allow_pickle=True) as z:
        test_emb = z["embedding"].astype(np.float32)

    res = simulate(test_logits, test_labels, test_emb, pe, pl, tau, accept_cos)
    res.update({"run_dir": str(run_dir), "model": model_name,
                "target_defer_rate": target_defer_rate,
                "prototype_fraction": prototype_fraction,
                "n_prototypes": int(pe.shape[0]), "accept_cos": accept_cos,
                "val_split": "val（仅用于标定 tau）", "test_split": "test（只评一次）"})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="人工审核闭环系统级模拟（oracle 标签）")
    ap.add_argument("--run", required=True, help="如 artifacts/clf4/runs/gcnet_eb3-s0")
    ap.add_argument("--samples", default="data4/splits/samples4.csv")
    ap.add_argument("--raw", default="data4/raw/garbage12")
    ap.add_argument("--target-defer-rate", type=float, default=0.10)
    ap.add_argument("--prototype-fraction", type=float, default=0.10)
    ap.add_argument("--accept-cos", type=float, default=0.90)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=DEFAULT_TABLES)
    args = ap.parse_args(argv)
    try:
        res = run(args.run, args.samples, args.raw, args.target_defer_rate,
                  args.prototype_fraction, args.accept_cos, args.device)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out) / "T11_review_simulation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"runs": []}
    if out.is_file():
        try:
            payload = json.loads(out.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            payload = {"runs": []}
    payload.setdefault("runs", [])
    payload["runs"] = [r for r in payload["runs"] if r.get("run_dir") != res["run_dir"]]
    payload["runs"].append(res)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eval_review_sim] {res['model']} 触发率={res['review_trigger_rate']} "
          f"命中率={res['memory_hit_rate']} 记忆准确率={res['memory_suggestion_accuracy']} "
          f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
