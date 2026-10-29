"""tools/retrain_incremental - D2 自动增量微调 CLI（docs/52 第 4 节）。

流程
----
1. 只读打开 artifacts/autolearn/autolearn.db，取 status='accepted' 的候选样本，
   按 state.json（<out>/state.json）过滤出「自上次运行以来的新增」；
2. 新增 < --min-new 时打印一行 "skip: ..." 并 exit 0（不训练、不动线上指针）；
3. 训练集 = 新样本 + 从 samples4v3 train 里按 --replay-ratio 抽样回放（3:1 默认）；
4. 从 --init-from 的 MT 检查点加载，冻结主干（--freeze-backbone，默认开），
   只训双分类头（head lr 1e-3），跑 --epochs 轮；
5. 用 clf4.mt.export_mt_onnx 导出，再用 tools/quantize_onnx 转 fp16（保持 8MB 量级）；
6. app.incremental.RegressionGate 评测旧/新模型，通过则 swap（写
   <out>/<tag>/{model.onnx,metrics.json,run.json} + current.json），不通过则写审计后
   保留旧模型；最后更新 state.json。

用法
----
    python tools/retrain_incremental.py
    python tools/retrain_incremental.py --min-new 300 --epochs 5 --freeze-backbone --tag auto_20261030_0005
    python tools/retrain_incremental.py --check-new        # 只打印 JSON 计数（调度器用）
    python tools/retrain_incremental.py --smoke ...        # 冒烟：1 epoch + 缩小门禁评测集

退出码：0 成功/skip/reject；2 输入非法或训练/导出/门禁异常。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# 与 tools/train_lite.py 同口径：数据加载/小张量计算在 32 线程默认值下会严重过载，
# 必须在 import torch 之前固定线程数（DataLoader worker 会继承）。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_INIT = "artifacts/clf4/runs/mobilenet_v3_large-s0-kd-mt/best.pt"
DEFAULT_DB = "artifacts/autolearn/autolearn.db"
DEFAULT_OUT = "artifacts/clf4/models/auto"
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_CONFIG = "configs/autolearn.yaml"
STATE_NAME = "state.json"
LABEL_TO_ID = {"recyclable": 0, "hazardous": 1, "kitchen": 2, "residual": 3}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _now_tag():
    return "auto_" + datetime.now().strftime("%Y%m%d_%H%M")


def _abs(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


# ------------------------------------------------------------------ 候选池
def read_candidates(db_path):
    """读 accepted 候选 -> (rows, note)。db/表缺失时返回 ([], note) 而不抛错。"""
    db = _abs(db_path)
    if not db.is_file():
        return [], "candidates db not found: %s" % db
    con = None
    try:
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(
            "SELECT sha1, image_path, auto_label, source, consensus, status, created_at "
            "FROM candidates WHERE status = 'accepted'")]
    except sqlite3.Error as exc:
        return [], "candidates db unreadable (%s): %s" % (db, exc)
    finally:
        if con is not None:
            con.close()
    return rows, None


def load_state(out_root):
    path = _abs(out_root) / STATE_NAME
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(out_root, state):
    root = _abs(out_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / STATE_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def select_new(rows, state):
    """按 created_at 水位 + sha1 已见集合选出「自上次运行以来新增」的 accepted 样本。"""
    seen = set(str(s) for s in (state.get("seen_sha1") or []))
    watermark = state.get("last_created_at")
    new = []
    for r in rows:
        sha1 = str(r.get("sha1") or "")
        created = str(r.get("created_at") or "")
        if watermark and created:
            if created > watermark and sha1 not in seen:
                new.append(r)
        elif sha1 not in seen:
            new.append(r)
    return new


def update_state(out_root, processed_rows, decision, version):
    state = load_state(out_root)
    seen = [str(s) for s in (state.get("seen_sha1") or [])]
    created = [str(r.get("created_at") or "") for r in processed_rows]
    created = [c for c in created if c]
    watermark = max(created) if created else state.get("last_created_at")
    for r in processed_rows:
        sha1 = str(r.get("sha1") or "")
        if sha1 and sha1 not in seen:
            seen.append(sha1)
    state.update({
        "last_run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "last_created_at": watermark,
        "seen_sha1": seen[-10000:],
        "last_version": version,
        "last_decision": decision,
        "last_processed": len(processed_rows),
    })
    save_state(out_root, state)


# ------------------------------------------------------------------ 训练数据
def _resolve_image(image_path):
    p = Path(str(image_path))
    candidates = [p] if p.is_absolute() else [REPO_ROOT / p, Path.cwd() / p]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _rel_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_new_train_rows(rows):
    """候选行 -> MTDataset 行；分类别统计跳过的坏标签/缺图。"""
    out = []
    stats = {"accepted": len(rows), "missing_image": 0, "bad_label": 0}
    for r in rows:
        label = LABEL_TO_ID.get(str(r.get("auto_label") or "").strip())
        if label is None:
            stats["bad_label"] += 1
            continue
        path = _resolve_image(r.get("image_path"))
        if path is None:
            stats["missing_image"] += 1
            continue
        out.append({"sample_id": "auto:" + str(r.get("sha1") or ""),
                    "rel_path": _rel_path(path),
                    "category_id": label,
                    "class_id": -1,
                    "auto_label": str(r.get("auto_label")).strip(),
                    "abs_path": str(path)})
    return out, stats


def load_replay_rows(samples_csv, n_replay, seed):
    """从 samples4v3 train 抽弱标注旧样本做回放（按 rel_path 存在性校验）。"""
    import csv

    samples = _abs(samples_csv)
    if not samples.is_file():
        return [], {"train_rows": 0, "replay": 0, "requested": int(n_replay)}
    rows = []
    with samples.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("split") != "train":
                continue
            rows.append({"sample_id": r["sample_id"], "rel_path": r["rel_path"],
                         "category_id": int(r["category_id"]),
                         "class_id": int(r["class_id"])})
    if n_replay <= 0 or not rows:
        return [], {"train_rows": len(rows), "replay": 0, "requested": int(n_replay)}
    rng = random.Random(int(seed))
    order = list(range(len(rows)))
    rng.shuffle(order)
    picked = []
    for idx in order:
        row = rows[idx]
        if len(picked) >= n_replay:
            break
        if (REPO_ROOT / row["rel_path"]).is_file():
            picked.append(row)
    return picked, {"train_rows": len(rows), "replay": len(picked), "requested": int(n_replay)}


# ------------------------------------------------------------------ 微调
def _infer_model_name(init_from):
    """检查点没写 meta.model 时，从 run 目录名（<model>-s<seed>...-mt）兜底解析。"""
    from clf4.models import MODEL_NAMES

    for part in reversed(Path(init_from).parts):
        for name in MODEL_NAMES:
            if part.startswith(name + "-") or part == name:
                return name
    raise ValueError("无法从 %s 推断模型名（meta.model 缺失）" % init_from)


def fine_tune(args, train_rows, run_dir):
    import torch
    from clf4.data import inverse_frequency_weights
    from clf4.mt import (MTDataset, build_mt_model, fine_weights, set_frozen_mt,
                         parameter_groups_mt)

    init_from = _abs(args.init_from)
    if not init_from.is_file():
        raise FileNotFoundError("--init-from 不存在：%s" % init_from)
    payload = torch.load(init_from, map_location="cpu", weights_only=False)
    meta = payload.get("meta") or {}
    model_name = meta.get("model") or _infer_model_name(args.init_from)
    n_coarse = int(meta.get("n_coarse") or 4)
    n_fine = int(meta.get("n_fine") or 12)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    model = build_mt_model(model_name, n_coarse=n_coarse, n_fine=n_fine, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device)

    if args.freeze_backbone:
        set_frozen_mt(model, True)
    else:
        set_frozen_mt(model, False)

    dataset = MTDataset(train_rows, raw_root=args.raw, image_size=args.image_size, train=True)
    generator = torch.Generator()
    generator.manual_seed(int(args.seed))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=int(args.batch), shuffle=True, num_workers=int(args.num_workers),
        pin_memory=False, drop_last=False, generator=generator)

    wc = None
    if not args.no_class_weights:
        wc = torch.tensor(inverse_frequency_weights(train_rows, n_classes=n_coarse),
                          dtype=torch.float32, device=device)
    wf = None
    wf_list = fine_weights(train_rows, n_fine)
    if any(w > 0 for w in wf_list):
        wf = torch.tensor(wf_list, dtype=torch.float32, device=device)
    crit_c = torch.nn.CrossEntropyLoss(weight=wc, label_smoothing=float(args.label_smoothing))
    crit_f = torch.nn.CrossEntropyLoss(weight=wf, label_smoothing=float(args.label_smoothing))

    if args.freeze_backbone:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=float(args.lr_head),
                                      weight_decay=float(args.weight_decay))
    else:
        optimizer = torch.optim.AdamW(
            parameter_groups_mt(model, float(args.lr_backbone), float(args.lr_head)),
            weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    amp = bool(args.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    started = datetime.now()
    epoch_logs = []
    for epoch in range(1, int(args.epochs) + 1):
        elapsed = (datetime.now() - started).total_seconds()
        if args.time_budget_s > 0 and elapsed > args.time_budget_s:
            print("WARN: time budget %ss exhausted, stop after %d epochs"
                  % (args.time_budget_s, epoch - 1))
            break
        model.train()
        total = 0.0
        n_seen = 0
        for x, yc, yf, _idx in loader:
            x = x.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            yf = yf.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                lc, lf = model(x)
                loss_c = crit_c(lc.float(), yc)
                mask = yf >= 0
                loss_f = (crit_f(lf.float()[mask], yf[mask]) if mask.any()
                          else torch.zeros((), device=device))
                loss = loss_c + float(args.lambda_fine) * loss_f
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            bs = int(yc.numel())
            total += float(loss.detach()) * bs
            n_seen += bs
        scheduler.step()
        mean_loss = total / max(1, n_seen)
        epoch_logs.append({"epoch": epoch, "loss": round(mean_loss, 6), "n": n_seen})
        print("[retrain] epoch %d/%d loss=%.4f n=%d" % (epoch, args.epochs, mean_loss, n_seen))

    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    seconds = round((datetime.now() - started).total_seconds(), 3)
    torch.save({"state_dict": state_dict,
                "meta": {"run_id": run_dir.name, "model": model_name, "seed": int(args.seed),
                         "multi_task": True, "n_coarse": n_coarse, "n_fine": n_fine,
                         "incremental": True, "init_from": str(init_from),
                         "freeze_backbone": bool(args.freeze_backbone),
                         "n_new": int(args.n_new), "n_replay": int(args.n_replay)}},
               run_dir / "best.pt")
    log = {"tag": run_dir.name, "model": model_name, "device": device,
           "init_from": str(init_from), "freeze_backbone": bool(args.freeze_backbone),
           "n_train": len(train_rows), "n_new": int(args.n_new), "n_replay": int(args.n_replay),
           "epochs": epoch_logs, "seconds": seconds,
           "hyper": {"lr_head": float(args.lr_head), "lr_backbone": float(args.lr_backbone),
                     "weight_decay": float(args.weight_decay),
                     "label_smoothing": float(args.label_smoothing),
                     "lambda_fine": float(args.lambda_fine),
                     "batch": int(args.batch), "image_size": int(args.image_size)},
           "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (run_dir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    return model_name, log


def export_fp16(run_dir, model_name, image_size):
    """clf4.mt.export_mt_onnx 导出三输出 ONNX，再复用 tools/quantize_onnx 转 fp16。"""
    from clf4.mt import export_mt_onnx

    fp32 = run_dir / "model_fp32.onnx"
    fp16 = run_dir / "model_fp16.onnx"
    rep = export_mt_onnx(model_name, str(run_dir / "best.pt"), str(fp32),
                         image_size=int(image_size), n_coarse=4, n_fine=12)
    try:
        from tools.quantize_onnx import quantize as quantize_onnx
        report_path = run_dir / "fp16_report.json"
        rc = quantize_onnx(str(fp32), str(fp16), "fp16", None, 200, str(report_path))
        if rc != 0 or not fp16.is_file():
            raise RuntimeError("fp16 转换退出码 %s" % rc)
        out = fp16
        export_mode = "fp16"
    except Exception as exc:                       # noqa: BLE001 - 回退 fp32，保证夜间任务可继续
        print("WARN: fp16 导出失败（%s），回退 fp32 ONNX" % exc)
        out = fp32
        export_mode = "fp32_fallback"
    try:
        fp32.unlink()
    except OSError:
        pass
    rep.update({"export_mode": export_mode, "onnx": str(out)})
    return out, rep


# ------------------------------------------------------------------ 门禁
def _old_onnx_path(args, gate, model_name, run_dir):
    from app.incremental import resolve_onnx

    if args.old_onnx:
        path = _abs(args.old_onnx)
        if not path.is_file():
            raise FileNotFoundError("--old-onnx 不存在：%s" % path)
        return path
    current = gate.read_current()
    if current and gate._pointer_ok(current):
        return resolve_onnx(current["onnx"])
    if current:
        print("WARN: current.json 指向的 onnx 缺失，改用基线模型做门禁对比")
    for pattern in ("%s-s0-mt-fp16.onnx", "%s-mt-fp16.onnx", "%s-s0-kd-fp16.onnx"):
        candidate = REPO_ROOT / "artifacts" / "clf4" / "models" / (pattern % model_name)
        if candidate.is_file():
            return candidate
    from clf4.mt import export_mt_onnx

    baseline = run_dir / "baseline_fp16.onnx"
    print("[retrain] 无可用旧 ONNX，导出 init-from 作为基线：%s" % baseline)
    export_mt_onnx(model_name, str(_abs(args.init_from)), str(baseline),
                   image_size=int(args.image_size), n_coarse=4, n_fine=12)
    return baseline


def run_gate(args, new_rows, run_dir, model_name):
    from app.incremental import RegressionGate, GateError, load_gate_config, resolve_onnx

    gate_cfg = load_gate_config(args.config)
    gate_cfg["out"] = str(_abs(args.out))
    gate_cfg["db"] = str(_abs(args.db))
    gate_cfg["image_size"] = int(args.image_size)
    gate_cfg["new_class_rows"] = [
        {"path": r["abs_path"], "label": r["auto_label"]} for r in new_rows]
    if args.smoke:
        gate_cfg["domain_n"] = min(int(gate_cfg.get("domain_n") or 2000), 24)
        gate_cfg["unseen_max"] = 30
        gate_cfg["new_class_max"] = 40
        gate_cfg["num_threads"] = 2
    gate = RegressionGate(gate_cfg)
    old_path = _old_onnx_path(args, gate, model_name, run_dir)
    new_path = run_dir / "model_fp16.onnx"
    if not new_path.is_file():
        new_path = run_dir / "model_fp32.onnx"
    if not new_path.is_file():
        raise GateError("导出产物缺失：%s" % new_path)
    old_metrics = gate.evaluate(str(old_path))
    new_metrics = gate.evaluate(str(new_path))
    decision = gate.decide(old_metrics, new_metrics)
    return gate, old_path, old_metrics, new_metrics, decision


# ---------------------------------------------------------------------- main
def build_argparser():
    ap = argparse.ArgumentParser(
        description="D2 增量微调：候选池 accepted 样本 + 3:1 回放，冻结主干训练并过回归门禁")
    ap.add_argument("--init-from", default=DEFAULT_INIT,
                    help="MT 检查点（best.pt），默认 %s" % DEFAULT_INIT)
    ap.add_argument("--db", default=DEFAULT_DB, help="autolearn.db 路径")
    ap.add_argument("--min-new", type=int, default=300, help="触发训练的最少新增 accepted 数")
    ap.add_argument("--replay-ratio", type=float, default=3.0, help="旧样本:新样本 = ratio:1")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=True,
                    help="冻结主干只训分类头（默认开）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="版本根目录，默认 %s" % DEFAULT_OUT)
    ap.add_argument("--tag", default="", help="版本名，默认 auto_YYYYmmdd_HHMM")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--raw", default=".", help="rel_path 的根（仓库根 = .）")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lambda-fine", type=float, default=0.5)
    ap.add_argument("--no-class-weights", dest="no_class_weights", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--old-onnx", default="", help="手动指定旧模型 ONNX（缺省读 current.json / 基线）")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="configs/autolearn.yaml（gate 阈值）")
    ap.add_argument("--time-budget-s", type=int, default=3600, help="单轮训练时间上限（秒）")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：1 epoch + 缩小门禁评测集（用于人工验收）")
    ap.add_argument("--check-new", action="store_true",
                    help="只打印 JSON 新增计数（调度器轻量模式用），不训练")
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.smoke:
        args.epochs = min(int(args.epochs), 1)
    if args.check_new:
        rows, note = read_candidates(args.db)
        state = load_state(args.out)
        new = select_new(rows, state)
        print(json.dumps({"new_accepted": len(new), "total_accepted": len(rows),
                          "db": str(_abs(args.db)), "note": note}, ensure_ascii=False))
        return 0

    rows, note = read_candidates(args.db)
    if note:
        print("skip: %s" % note)
        return 0
    state = load_state(args.out)
    new_raw = select_new(rows, state)
    if len(new_raw) < int(args.min_new):
        print("skip: new accepted %d < min-new %d (total accepted %d, db=%s)"
              % (len(new_raw), int(args.min_new), len(rows), _abs(args.db)))
        return 0

    new_rows, stats = build_new_train_rows(new_raw)
    print("[retrain] accepted=%d new=%d usable=%d (missing_image=%d bad_label=%d)"
          % (stats["accepted"], len(new_raw), len(new_rows),
             stats["missing_image"], stats["bad_label"]))
    if len(new_rows) < int(args.min_new):
        print("skip: usable new samples %d < min-new %d (missing_image=%d bad_label=%d)"
              % (len(new_rows), int(args.min_new), stats["missing_image"], stats["bad_label"]))
        return 0

    try:
        n_replay = int(round(float(args.replay_ratio) * len(new_rows)))
        replay_rows, replay_stats = load_replay_rows(args.samples, n_replay, args.seed)
        args.n_new = len(new_rows)
        args.n_replay = len(replay_rows)
        meta_rows = [{"sample_id": r["sample_id"], "rel_path": r["rel_path"],
                      "category_id": r["category_id"], "class_id": r["class_id"]}
                     for r in list(new_rows) + list(replay_rows)]
        random.Random(int(args.seed)).shuffle(meta_rows)

        tag = (args.tag or _now_tag()).strip()
        if any(ch in tag for ch in ("\\", "/", ":", " ")):
            raise ValueError("--tag 不能包含路径分隔符/空格：%r" % tag)
        out_root = _abs(args.out)
        out_root.mkdir(parents=True, exist_ok=True)
        run_dir = out_root / tag
        if run_dir.exists():
            tag = tag + "_" + datetime.now().strftime("%H%M%S")
            run_dir = out_root / tag
        run_dir.mkdir(parents=True, exist_ok=True)

        model_name, log = fine_tune(args, meta_rows, run_dir)
        onnx_path, export_rep = export_fp16(run_dir, model_name, args.image_size)
        gate, old_path, old_metrics, new_metrics, decision = run_gate(
            args, new_rows, run_dir, model_name)
        run_info = {
            "tool": "tools/retrain_incremental.py", "tag": run_dir.name,
            "init_from": str(_abs(args.init_from)), "model": model_name,
            "n_new": args.n_new, "n_replay": args.n_replay,
            "replay_ratio": float(args.replay_ratio), "epochs": int(args.epochs),
            "freeze_backbone": bool(args.freeze_backbone),
            "device": log["device"], "export": export_rep,
            "old_onnx": str(old_path), "onnx": str(onnx_path),
            "old_metrics": old_metrics, "new_metrics": new_metrics,
            "decision": decision,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

        if decision["pass"]:
            # 版本目录只留 model.onnx（gate.swap 会把 fp16 产物复制成该名），
            # 避免同一份 8MB 权重在磁盘上出现两次。
            run_info["onnx"] = str(run_dir / "model.onnx")
            run_info["onnx_staging"] = str(onnx_path)
            pointer = gate.swap(str(onnx_path), run_dir,
                                metrics={"old": old_metrics, "new": new_metrics,
                                         "decision": decision},
                                run=run_info)
            for stale in (Path(onnx_path), run_dir / "model_fp32.json"):
                try:
                    stale.unlink()
                except OSError:
                    pass
            update_state(args.out, new_raw, "pass", run_dir.name)
            print("[retrain] swap: version=%s onnx=%s current.json=%s"
                  % (pointer["version"], pointer["onnx"], gate.current_path))
            return 0

        (run_dir / "metrics.json").write_text(
            json.dumps({"old": old_metrics, "new": new_metrics, "decision": decision},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (run_dir / "run.json").write_text(
            json.dumps(run_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        update_state(args.out, new_raw, "reject", run_dir.name)
        gate.audit("reject", {"version": run_dir.name, "reasons": decision["reasons"]})
        print("reject: %s" % "; ".join(decision["reasons"]))
        return 0
    except FileNotFoundError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:                       # noqa: BLE001 - CLI 契约：异常 -> 2
        import traceback
        print("ERROR: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
