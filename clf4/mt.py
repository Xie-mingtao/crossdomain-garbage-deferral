"""clf4.mt - 多任务（GB/T 四大类 + 12 细类）轻量模型、数据与两阶段训练。

设计动机（docs\\51）
-------------------
现有部署链路是「四分类 ONNX 42 MB + 细类 ONNX 42 MB」两个模型串联，体积与延迟翻倍。
本模块把两个任务合并到**共享骨干 + 双分类头**：一次前向同时输出 coarse/fine，
并额外输出 pooling 特征 embedding（原型记忆用），导出为三输出 ONNX。

与既有 clf4.train 的关系
------------------------
完全独立、不修改 clf4.train / clf4.models，因此既有 800+ 测试与历史 run 不受影响。
复用 clf4.data 的变换与类权重、clf4.train 的 set_seed / resolve_device / _confmat。

样本约定（samples4v3.csv）
-------------------------
- category_id: 0..3（四大类）；class_id: 0..11（细类），**-1 表示无细类标签** → fine 头掩码。
- rel_path 为相对仓库根目录的路径；训练时 --raw . 即可。

run_id 命名：<model>-s<seed>[-<tag>]-mt（-mt 后缀用于与既有 run 区分）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clf4.data import build_transforms, inverse_frequency_weights
from clf4.models import GCNetEB3, MODEL_NAMES, build_model
from clf4.train import _confmat, macro_f1_from_confmat, resolve_device, set_seed

DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"
DEFAULT_RAW = "."
DEFAULT_OUT = "artifacts/clf4/runs"
N_COARSE = 4
N_FINE = 12
HEAD_DROPOUT = 0.3


# --------------------------------------------------------------------------- 模型
class MTModel(nn.Module):
    """共享骨干 + 双分类头；forward -> (logits_coarse, logits_fine)。"""

    def __init__(self, base, n_coarse: int = N_COARSE, n_fine: int = N_FINE,
                 dropout: float = HEAD_DROPOUT) -> None:
        super().__init__()
        base.head = nn.Identity()                      # 丢掉原单任务头，避免无用参数进入 ONNX
        self.base = base
        self.feature_dim = int(base.feature_dim)
        self.model_name = str(base.model_name) + "_mt"
        self.n_coarse = int(n_coarse)
        self.n_fine = int(n_fine)
        self.drop = nn.Dropout(dropout)
        self.head_coarse = nn.Linear(self.feature_dim, n_coarse)
        self.head_fine = nn.Linear(self.feature_dim, n_fine)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.base.features(x)
        if f.dim() == 4:
            f = F.adaptive_avg_pool2d(f, 1)
        return torch.flatten(f, 1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor):
        f = self.drop(self.features(x))
        return self.head_coarse(f), self.head_fine(f)


def build_mt_model(name: str, n_coarse: int = N_COARSE, n_fine: int = N_FINE,
                   pretrained: bool = True) -> MTModel:
    if name not in MODEL_NAMES:
        raise ValueError(f"未知模型：{name!r}；可选 {MODEL_NAMES}")
    return MTModel(build_model(name, n_classes=n_coarse, pretrained=pretrained),
                   n_coarse=n_coarse, n_fine=n_fine)


def _head_params(model: MTModel):
    ps = list(model.head_coarse.parameters()) + list(model.head_fine.parameters())
    if isinstance(model.base, GCNetEB3):
        ps += list(model.base.gc_blocks.parameters())
    return ps


def set_frozen_mt(model: MTModel, frozen: bool) -> None:
    keep = {id(p) for p in _head_params(model)}
    for p in model.parameters():
        p.requires_grad = (not frozen) or (id(p) in keep)


def parameter_groups_mt(model: MTModel, backbone_lr: float, head_lr: float) -> list:
    keep = {id(p) for p in _head_params(model)}
    groups = [{"params": [], "lr": backbone_lr, "name": "backbone"},
              {"params": [], "lr": head_lr, "name": "head"}]
    for p in model.parameters():
        if p.requires_grad:
            groups[1 if id(p) in keep else 0]["params"].append(p)
    return [g for g in groups if g["params"]]


def trainable_parameter_count_mt(model: MTModel) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- 数据
class MTDataset(torch.utils.data.Dataset):
    """返回 (x, y_coarse, y_fine, index)；y_fine = -1 表示无细类标签。"""

    def __init__(self, rows, raw_root=DEFAULT_RAW, image_size: int = 224,
                 train: bool = False, transform=None, cache_npy=None,
                 cache_index=None) -> None:
        # 只保留数据集真正用到的 4 个字段：30k 行完整 dict pickle 给 worker 时约 10-30 MB，
        # spawn 并发下会超过命名管道缓冲（实测 "pickle data was truncated"）。瘦身后 < 2 MB。
        self.rows = [{"sample_id": r["sample_id"], "rel_path": r["rel_path"],
                      "category_id": int(r["category_id"]), "class_id": int(r["class_id"])}
                     for r in rows]
        self.raw_root = Path(raw_root)
        self.image_size = int(image_size)
        self.transform = transform if transform is not None else build_transforms(image_size, train)
        # 注意：memmap **不能**作为实例属性存下来——DataLoader 用 spawn 时会把整个
        # 数组 pickle 给 worker（7.7 GB，实测直接 UnpicklingError: data truncated）。
        # 只存路径，在 worker 进程内按需打开一次（每个进程各自 mmap，零拷贝）。
        self._mm_path = None
        self._gidx = None
        if cache_npy and cache_index and Path(cache_npy).is_file() and Path(cache_index).is_file():
            self._mm_path = str(cache_npy)
            meta = json.loads(Path(cache_index).read_text(encoding="utf-8"))
            pos = {sid: i for i, sid in enumerate(meta["rows"])}
            self._gidx = [pos[r["sample_id"]] for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self):
        # 严禁把已打开的 memmap 传给 worker（见 __init__ 注释）
        st = self.__dict__.copy()
        st.pop("_mm", None)
        return st

    def __getitem__(self, i: int):
        from PIL import Image
        r = self.rows[i]
        if self._mm_path is not None:
            # 命中 256x256 uint8 memmap 缓存：一次 memcpy + fromarray，避免磁盘与解码开销
            if getattr(self, "_mm", None) is None:
                self._mm = np.load(self._mm_path, mmap_mode="r")
            img = Image.fromarray(np.asarray(self._mm[self._gidx[i]]), "RGB")
        else:
            path = self.raw_root / r["rel_path"]
            img = Image.open(path)
            # JPEG 快速降采样解码：大图解码是回退路径的瓶颈，draft() 让 libjpeg 按 1/2、1/4、1/8 输出
            try:
                img.draft("RGB", (self.image_size * 2, self.image_size * 2))
            except Exception:                                   # noqa: BLE001
                pass
            img = img.convert("RGB")
        x = self.transform(img)
        yc = int(r["category_id"])
        yf = int(r["class_id"])
        return x, yc, yf, i


def make_mt_loader(rows, raw_root=DEFAULT_RAW, image_size: int = 224, train: bool = False,
                   batch_size: int = 32, num_workers: int = 4, shuffle=None,
                   seed: int = 0, transform=None, sampler=None,
                   cache_npy=None, cache_index=None):
    from torch.utils.data import DataLoader
    ds = MTDataset(rows, raw_root=raw_root, image_size=image_size, train=train, transform=transform,
                   cache_npy=cache_npy, cache_index=cache_index)
    if shuffle is None:
        shuffle = train
    if sampler is not None:
        shuffle = False
    gen = None
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                        pin_memory=True, drop_last=False, generator=gen, sampler=sampler)
    return loader, ds


def fine_weights(rows, n_fine: int = N_FINE) -> list:
    """细类逆频率权重；class_id=-1 的样本不计入统计。"""
    return inverse_frequency_weights([r for r in rows if int(r["class_id"]) >= 0],
                                     n_classes=n_fine, key="class_id")


# --------------------------------------------------------------------------- 评估
@torch.no_grad()
def evaluate_mt(model: MTModel, loader, device: str):
    """返回 dict：coarse acc/macroF1/confmat、fine acc（掩码）、logits、labels。"""
    model.eval()
    lc_all, lf_all, yc_all, yf_all = [], [], [], []
    for x, yc, yf, _idx in loader:
        x = x.to(device, non_blocking=True)
        lc, lf = model(x)
        lc_all.append(lc.float().cpu().numpy())
        lf_all.append(lf.float().cpu().numpy())
        yc_all.append(yc.numpy())
        yf_all.append(yf.numpy())
    lc = np.concatenate(lc_all) if lc_all else np.zeros((0, N_COARSE))
    lf = np.concatenate(lf_all) if lf_all else np.zeros((0, N_FINE))
    yc = np.concatenate(yc_all) if yc_all else np.zeros((0,), dtype=np.int64)
    yf = np.concatenate(yf_all) if yf_all else np.zeros((0,), dtype=np.int64)
    pred_c = lc.argmax(1) if len(lc) else np.zeros((0,), dtype=int)
    cm = _confmat(yc, pred_c, N_COARSE) if len(yc) else np.zeros((N_COARSE, N_COARSE), dtype=np.int64)
    acc_c = float((pred_c == yc).mean()) if len(yc) else 0.0
    mask = yf >= 0
    acc_f = float((lf[mask].argmax(1) == yf[mask]).mean()) if mask.any() else None
    return {"acc_coarse": acc_c, "macro_f1_coarse": macro_f1_from_confmat(cm),
            "confmat": cm, "acc_fine": acc_f, "n_fine_eval": int(mask.sum()),
            "logits_coarse": lc, "logits_fine": lf, "labels": yc, "fine_labels": yf}


# --------------------------------------------------------------------------- 训练
def _downstream_cfg(args) -> dict:
    return {"model": args.model, "seed": args.seed, "epochs1": args.epochs1,
            "epochs2": args.epochs2, "batch": args.batch, "lr_phase1": args.lr_phase1,
            "lr_backbone": args.lr_backbone, "lr_head": args.lr_head,
            "weight_decay": args.weight_decay, "label_smoothing": args.label_smoothing,
            "patience": args.patience, "image_size": args.image_size,
            "lambda_fine": args.lambda_fine, "aug_profile": args.aug_profile,
            "multi_task": True, "n_coarse": N_COARSE, "n_fine": N_FINE,
            "kd": getattr(args, "kd", ""), "kd_alpha": getattr(args, "kd_alpha", 0.5),
            "kd_temp": getattr(args, "kd_temp", 4.0)}


def train_mt(args) -> dict:
    import csv as _csv
    from clf4.data import filter_split, load_samples

    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)
    rows = load_samples(args.samples)
    train_rows = list(filter_split(rows, "train"))
    val_rows = list(filter_split(rows, "val"))
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
        val_rows = val_rows[: max(1, args.limit_train // 4)]

    tag = f"-{args.tag}" if args.tag else ""
    kd_suffix = "-kd" if getattr(args, "kd", "") else ""
    run_id = f"{args.model}-s{args.seed}{tag}{kd_suffix}-mt"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_mt_model(args.model, pretrained=not args.no_pretrained).to(device)
    cache_npy = getattr(args, "cache_npy", None)
    cache_idx = getattr(args, "cache_index", None)
    tr_loader, _ = make_mt_loader(train_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=True, batch_size=args.batch,
                                  num_workers=args.num_workers, seed=args.seed,
                                  cache_npy=cache_npy, cache_index=cache_idx)
    va_loader, _ = make_mt_loader(val_rows, raw_root=args.raw, image_size=args.image_size,
                                  train=False, batch_size=args.batch,
                                  num_workers=args.num_workers, shuffle=False,
                                  cache_npy=cache_npy, cache_index=cache_idx)
    # ---- 集成蒸馏：加载教师软标签并对齐到 train_rows（缺失的样本 KD 项权重置 0）
    kd_probs = None
    kd_valid = None
    kd_paths = getattr(args, "kd", "") or ""
    if kd_paths:
        sums = np.zeros((len(train_rows), N_COARSE), dtype=np.float64)
        cnts = np.zeros(len(train_rows), dtype=np.int32)
        for p in [x.strip() for x in kd_paths.split(",") if x.strip()]:
            z = np.load(p, allow_pickle=True)
            pos = {sid: i for i, sid in enumerate(z["sample_ids"])}
            pr = z["probs"]
            for i, r in enumerate(train_rows):
                j = pos.get(r["sample_id"])
                if j is not None:
                    sums[i] += pr[j].astype(np.float64)
                    cnts[i] += 1
        kd_probs = np.divide(sums, cnts[:, None], out=np.zeros_like(sums),
                             where=cnts[:, None] > 0).astype(np.float32)
        kd_valid = (cnts > 0).astype(np.float32)
        print(f"[{run_id}] KD 软标签已加载：覆盖 {int(kd_valid.sum())}/{len(kd_valid)} 条", flush=True)
    kd_t = torch.from_numpy(kd_probs) if kd_probs is not None else None
    kdv_t = torch.from_numpy(kd_valid) if kd_valid is not None else None
    kd_T = float(getattr(args, "kd_temp", 4.0))
    kd_a = float(getattr(args, "kd_alpha", 0.5))

    te_loader, te_ds = make_mt_loader(filter_split(rows, "test"), raw_root=args.raw,
                                      image_size=args.image_size, train=False,
                                      batch_size=args.batch, num_workers=args.num_workers,
                                      shuffle=False, cache_npy=cache_npy, cache_index=cache_idx)

    wc = inverse_frequency_weights(train_rows, n_classes=N_COARSE) if args.class_weights else None
    wf = fine_weights(train_rows, N_FINE) if args.class_weights else None
    crit_c = nn.CrossEntropyLoss(weight=None if wc is None else torch.tensor(wc, dtype=torch.float32, device=device),
                                 label_smoothing=args.label_smoothing)
    crit_f = nn.CrossEntropyLoss(weight=None if wf is None else torch.tensor(wf, dtype=torch.float32, device=device),
                                 label_smoothing=args.label_smoothing)

    log = {"run_id": run_id, "config": _downstream_cfg(args), "device": device,
           "n_train": len(train_rows), "n_val": len(val_rows),
           "n_params": int(sum(p.numel() for p in model.parameters())), "epochs": []}
    history = {"train_loss": [], "train_loss_coarse": [], "train_loss_fine": [],
               "val_acc_coarse": [], "val_macro_f1_coarse": [], "val_acc_fine": [], "phase": []}
    best = {"macro_f1": -1.0, "epoch": 0, "state": None}

    def run_epoch(loader, opt=None, scaler=None, amp=False):
        train_mode = opt is not None
        model.train(train_mode)
        tot = tot_c = tot_f = 0.0
        n = 0
        for x, yc, yf, _i in loader:
            x = x.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            yf = yf.to(device, non_blocking=True)
            with torch.set_grad_enabled(train_mode):
                with torch.autocast("cuda", enabled=amp):
                    lc, lf = model(x)
                    loss_c = crit_c(lc.float(), yc)
                    mask = yf >= 0
                    loss_f = (crit_f(lf.float()[mask], yf[mask]) if mask.any()
                              else torch.zeros((), device=device))
                    loss = loss_c + args.lambda_fine * loss_f
                    if kd_t is not None:
                        tprob = kd_t[_i].to(device, non_blocking=True)
                        vmask = kdv_t[_i].to(device, non_blocking=True)
                        logp = F.log_softmax(lc.float() / kd_T, dim=1)
                        kl = F.kl_div(logp, tprob.clamp_min(1e-8), reduction="none").sum(dim=1)
                        loss = loss + kd_a * (kl * vmask).sum() / vmask.sum().clamp_min(1.0) * (kd_T * kd_T)
                if train_mode:
                    opt.zero_grad(set_to_none=True)
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        opt.step()
            bs = int(yc.numel())
            tot += float(loss.detach()) * bs
            tot_c += float(loss_c.detach()) * bs
            tot_f += float(loss_f.detach()) * bs
            n += bs
            if args.smoke and n >= args.batch:
                break
        return {"loss": tot / max(1, n), "loss_coarse": tot_c / max(1, n),
                "loss_fine": tot_f / max(1, n)}

    def record(epoch, phase, tr):
        va = evaluate_mt(model, va_loader, device)
        row = {"epoch": epoch, "phase": phase, "train_loss": round(tr["loss"], 6),
               "val_acc_coarse": round(va["acc_coarse"], 6),
               "val_macro_f1_coarse": round(va["macro_f1_coarse"], 6),
               "val_acc_fine": None if va["acc_fine"] is None else round(va["acc_fine"], 6)}
        log["epochs"].append(row)
        history["train_loss"].append(tr["loss"])
        history["train_loss_coarse"].append(tr["loss_coarse"])
        history["train_loss_fine"].append(tr["loss_fine"])
        history["val_acc_coarse"].append(va["acc_coarse"])
        history["val_macro_f1_coarse"].append(va["macro_f1_coarse"])
        history["val_acc_fine"].append(va["acc_fine"])
        history["phase"].append(phase)
        print(f"[{run_id}] ph{phase} ep{epoch} loss={tr['loss']:.4f} "
              f"val_acc={va['acc_coarse']:.4f} val_macroF1={va['macro_f1_coarse']:.4f} "
              f"fine={va['acc_fine']}", flush=True)
        return va

    # ---- 统一可恢复训练循环：阶段一冻结骨干只训双头 -> 阶段二全解冻差分 lr
    # 每完成一个 epoch 就落 ckpt.pt；进程被杀后带 --resume 可从下一个 epoch 继续，
    # 避免「跑 30 分钟被宿主清理、又从第 1 个 epoch 重来」的反复损失（实测一夜丢了 3 次）。
    set_frozen_mt(model, True)
    log["n_params_phase1"] = trainable_parameter_count_mt(model)
    opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=args.lr_phase1, weight_decay=args.weight_decay)
    set_frozen_mt(model, False)
    log["n_params_phase2"] = trainable_parameter_count_mt(model)
    opt2 = torch.optim.AdamW(parameter_groups_mt(model, args.lr_backbone, args.lr_head),
                             weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, args.epochs2))
    use_amp = bool(args.amp) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.smoke:
        schedule = [(1, 1), (2, 1)]
    else:
        schedule = [(1, ep) for ep in range(1, args.epochs1 + 1)] + \
                   [(2, ep) for ep in range(1, args.epochs2 + 1)]
    done = 0
    since = 0
    epochs_run = 0
    ckpt_path = out_dir / "ckpt.pt"

    def save_ckpt(idx_done):
        torch.save({"model": model.state_dict(), "opt1": opt1.state_dict(),
                    "opt2": opt2.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "done": idx_done, "since": since,
                    "best": {"macro_f1": best["macro_f1"], "epoch": best["epoch"],
                             "state": best["state"]},
                    "log_epochs": log["epochs"], "history": history,
                    "epochs1": args.epochs1}, ckpt_path)

    if getattr(args, "resume", False) and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt1.load_state_dict(ck["opt1"])
        opt2.load_state_dict(ck["opt2"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        done = int(ck.get("done", 0))
        since = int(ck.get("since", 0))
        if ck.get("best"):
            best = ck["best"]
        log["epochs"] = list(ck.get("log_epochs") or [])
        history.update(ck.get("history") or {})
        print(f"[{run_id}] resume: 已完成 {done}/{len(schedule)} 个 epoch，从第 {done + 1} 个继续", flush=True)

    for idx, (phase, ep) in enumerate(schedule):
        if idx < done:
            continue
        if phase == 1:
            set_frozen_mt(model, True)
            tr = run_epoch(tr_loader, opt1, amp=False)
            va = record(ep, 1, tr)
            epochs_run = ep
        else:
            set_frozen_mt(model, False)
            tr = run_epoch(tr_loader, opt2, scaler=scaler, amp=use_amp)
            sched.step()
            va = record(ep, 2, tr)
            epochs_run = args.epochs1 + ep
        if va["macro_f1_coarse"] > best["macro_f1"]:
            best = {"macro_f1": va["macro_f1_coarse"], "epoch": epochs_run,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            since = 0
        elif phase == 2:
            since += 1
            if since >= args.patience:
                print(f"[{run_id}] early stop @ ep{ep}（patience={args.patience}）", flush=True)
                save_ckpt(idx + 1)
                break
        save_ckpt(idx + 1)

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save({"state_dict": model.state_dict(),
                "meta": {"run_id": run_id, "model": args.model, "seed": args.seed,
                         "multi_task": True, "n_coarse": N_COARSE, "n_fine": N_FINE,
                         "best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"]}},
               out_dir / "best.pt")
    torch.save({"state_dict": model.state_dict(), "meta": {"run_id": run_id, "epoch": epochs_run}},
               out_dir / "last.pt")
    try:
        ckpt_path.unlink()
    except OSError:
        pass

    va = evaluate_mt(model, va_loader, device)
    te = evaluate_mt(model, te_loader, device)
    emb = []
    with torch.no_grad():
        for x, yc, yf, _i in te_loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=False):
                emb.append(model.embed(x).float().cpu().numpy())
    emb = np.concatenate(emb) if emb else np.zeros((0, model.feature_dim), dtype=np.float32)

    np.savez_compressed(out_dir / "val_logits.npz", logits_coarse=va["logits_coarse"].astype(np.float32),
                        logits_fine=va["logits_fine"].astype(np.float32),
                        labels=va["labels"].astype(np.int64), fine_labels=va["fine_labels"].astype(np.int64))
    np.savez_compressed(out_dir / "test_logits.npz",
                        logits_coarse=te["logits_coarse"].astype(np.float32),
                        logits_fine=te["logits_fine"].astype(np.float32),
                        labels=te["labels"].astype(np.int64),
                        fine_labels=te["fine_labels"].astype(np.int64),
                        sample_ids=np.array([r["sample_id"] for r in filter_split(rows, "test")], dtype=object))
    np.savez_compressed(out_dir / "test_embed.npz",
                        embedding=emb.astype(np.float16), labels=te["labels"].astype(np.int64))

    seconds = round(time.time() - t0, 3)
    log.update({"best": {"val_macro_f1": best["macro_f1"], "epoch": best["epoch"]},
                "epochs_run": epochs_run, "seconds": seconds, "status": "ok",
                "test": {"acc_coarse": round(te["acc_coarse"], 6),
                         "macro_f1_coarse": round(te["macro_f1_coarse"], 6),
                         "acc_fine": None if te["acc_fine"] is None else round(te["acc_fine"], 6),
                         "n_fine_eval": te["n_fine_eval"]}})
    (out_dir / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "curves.json").write_text(json.dumps(history, ensure_ascii=False) + "\n", encoding="utf-8")
    with (Path(args.out) / "index.csv").open("a", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow([run_id, args.model, args.seed, "mt", round(best["macro_f1"], 6),
                    best["epoch"], epochs_run, len(train_rows), len(val_rows), seconds, device])
    print(f"[clf4.mt] {run_id} 完成：best_val_macro_f1={best['macro_f1']:.4f} @ ep{best['epoch']}，"
          f"test_acc={te['acc_coarse']:.4f} test_fine={te['acc_fine']}，{seconds}s -> {out_dir}", flush=True)
    return log


# --------------------------------------------------------------------------- 导出
class ExportMTWrapper(nn.Module):
    """ONNX 三输出：logits_coarse / logits_fine / embedding。"""

    def __init__(self, model: MTModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x):
        emb = self.model.embed(x)
        f = self.model.drop(emb)
        return self.model.head_coarse(f), self.model.head_fine(f), emb


def export_mt_onnx(model_name: str, weights: str, out_path: str, image_size: int = 224,
                   n_coarse: int = N_COARSE, n_fine: int = N_FINE, opset: int = 17) -> dict:
    wpath = Path(weights)
    if not wpath.is_file():
        raise FileNotFoundError("权重不存在：" + str(wpath))
    model = build_mt_model(model_name, n_coarse=n_coarse, n_fine=n_fine, pretrained=False)
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=False)["state_dict"])
    model.eval()
    wrap = ExportMTWrapper(model).eval()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, image_size, image_size)
    _export_kwargs = dict(opset_version=opset, input_names=["input"],
                          output_names=["logits_coarse", "logits_fine", "embedding"],
                          dynamic_axes={"input": {0: "batch"},
                                        "logits_coarse": {0: "batch"},
                                        "logits_fine": {0: "batch"},
                                        "embedding": {0: "batch"}},
                          do_constant_folding=True)
    try:
        # torch 2.6+ 默认 dynamo=True，对 efficientnet 的 dynamic_axes 会失败（历史坑见 docs\\17）
        torch.onnx.export(wrap, dummy, str(out), dynamo=False, **_export_kwargs)
    except TypeError:
        torch.onnx.export(wrap, dummy, str(out), **_export_kwargs)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    got = sess.run(None, {"input": x})
    with torch.no_grad():
        ref = wrap(torch.from_numpy(x))
    delta = max(float(np.max(np.abs(got[i] - ref[i].numpy()))) for i in range(3))
    x5 = np.zeros((5, 3, image_size, image_size), dtype=np.float32)
    o5 = sess.run(None, {"input": x5})
    shapes_ok = [tuple(o.shape)[0] == 5 for o in o5]
    rep = {"onnx": str(out), "size_mb": round(out.stat().st_size / (1024 * 1024), 3),
           "delta_max": delta, "dynamic_batch": all(shapes_ok),
           "outputs": [o.name for o in sess.get_outputs()], "status": "ok"}
    out.with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rep
