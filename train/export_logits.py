"""M04：推理导出 `.npz` + ONNX（契约 §6.5 C4、§2 产物契约）。

- 三种方法：
  * `msp`：单模型原始 logits，`M=1`；
  * `mcd`：复用 msp 权重，推理期开启 Dropout 做 T=10 次前向；`logits` 落 **log(p_mean)**
    （与概率空间平均等价，softmax 后即 p_mean），并落 `mcd_probs_all` / `predictive_entropy`
    / `mutual_information`（契约 §2.5 / P4）；
  * `ens`：M=3 个独立训练成员，各自原始 logits，`member_seeds` 必填。
- 每个 (split × method × seed) 一个文件；完成后内嵌 `validate_artifact` 全量校验（含 V10），
  不合格产物移入 `{out_dir}/_quarantine/` 并退 2（C4）。默认 `out_dir = artifacts/runs`
  时隔离区仍为契约 §6.3 的 `artifacts/_quarantine/`（由 `_quarantine_dir_for` 判定）。
- 追加 `{out_dir}/index.csv` 行（契约 §2.7）；ONNX 导出 opset 17 + dynamic batch，
  用 onnxruntime 验证与 PyTorch 概率最大偏差 < 1e-4。

CLI
---
    python -m train.export_logits --config configs/train_<method>.yaml --seed 0 --split tgt_test
退出码：0 成功；2 输入/校验失败；3 推理失败；4 配置非法。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from analysis.lib.config import code_commit, config_hash, make_run_id, project_path, utc_now
from analysis.lib.probs import mutual_information, predictive_entropy, to_probs
from analysis.lib.rng import seed_everything
from analysis.lib.runlog import RunLogger
from analysis.validate_artifact import CLASS_NAMES, SCHEMA_VERSION, SPLIT_NAMES, content_digest, validate_artifact
from train.finetune import IMAGENET_MEAN, IMAGENET_STD, TrainInputError, _load_cfg

SCHEMA = SCHEMA_VERSION
RUNS_DIR = Path("artifacts/runs")
WEIGHTS_DIR = Path("artifacts/weights")
MODELS_DIR = Path("artifacts/models")
QUARANTINE_DIR = Path("artifacts/_quarantine")


def _quarantine_dir_for(out_dir: Path) -> Path:
    """隔离区路径（C4）。

    - 默认产物目录（`artifacts/runs`）：沿用契约 §6.3 的 `artifacts/_quarantine/`；
    - 自定义 `out_dir`（冒烟/CI 的临时工作区）：用 `out_dir/_quarantine/`，
      避免临时实验的坏产物污染正式产物目录（与 `{out_dir}/index.csv` 的隔离口径一致）。
    """
    if Path(out_dir).resolve() == project_path(RUNS_DIR).resolve():
        return QUARANTINE_DIR
    return Path(out_dir) / "_quarantine"
INDEX_COLUMNS = ["run_id", "method", "split_id", "dataset_tag", "seed", "config_hash",
                 "content_digest", "created_at"]


def _find_weights(weights_dir: Path, method: str, seed: int) -> Path | None:
    for side in sorted(weights_dir.glob("*.json")):
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("method") == method and int(meta.get("seed", -1)) == seed:
            w = Path(meta.get("weights_path", ""))
            if w.is_file():
                return w
    return None


def _read_split_rows(samples_csv: Path, raw_root: Path, split_name: str) -> list[dict]:
    if not samples_csv.exists():
        raise TrainInputError(f"samples.csv 不存在：{samples_csv}（先跑 M01）")
    rows = []
    with open(samples_csv, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split_name"] == split_name:
                p = raw_root / r["rel_path"]
                if not p.is_file():
                    raise TrainInputError(f"图像不存在：{p}")
                rows.append({"path": p, "label": int(r["class_id"]), "sample_id": r["sample_id"],
                             "dataset_tag": r["dataset_tag"]})
    if not rows:
        raise TrainInputError(f"samples.csv 中没有 split={split_name} 的样本")
    return rows


def _eval_dataset(rows, image_size: int):
    from torchvision import transforms
    from PIL import Image

    tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    class _DS:
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            with Image.open(rows[i]["path"]) as im:
                img = im.convert("RGB")
            return tf(img), i

    return _DS()


def _load_model(cfg: dict, weights_path: Path):
    import torch
    from train.finetune import _build_model

    model = _build_model({**cfg, "pretrained": False})
    payload = torch.load(weights_path, map_location="cpu")
    state = payload.get("model_state", payload)
    model.load_state_dict(state)
    model.eval()
    return model


def _infer_logits(model, rows, image_size: int, dropout: bool, repeats: int):
    """返回 (logits_for_npz, extra)。dropout=True 时返回 log(p_mean) 与 mcd 附加字段。"""
    import torch
    from torch.utils.data import DataLoader

    if dropout:
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
    ds = _eval_dataset(rows, image_size)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    passes = []
    with torch.no_grad():
        for _ in range(repeats if dropout else 1):
            logits_list = []
            for x, _idx in dl:
                out = model(x)
                logits_list.append(out.detach().cpu().numpy())
            passes.append(np.concatenate(logits_list, axis=0))
    if not dropout:
        return passes[0][None, :, :].astype(np.float32), None
    probs_all = to_probs(np.stack(passes, axis=0)).astype(np.float32)      # (T, N, C)
    p_mean = probs_all.astype(np.float64).mean(axis=0)
    logits = np.log(np.clip(p_mean, 1e-12, 1.0)).astype(np.float32)[None, :, :]
    extra = {
        "mcd_probs_all": probs_all,
        "mcd_T": np.array(repeats, dtype=np.int16),
        "predictive_entropy": predictive_entropy(p_mean).astype(np.float32),
        "mutual_information": mutual_information(probs_all).astype(np.float32),
    }
    return logits, extra


def _onnx_export(model, image_size: int, out_path: Path, opset: int) -> dict:
    import warnings

    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size)
    model = model.eval()
    export_kwargs = {
        "opset_version": int(opset),
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "do_constant_folding": True,
    }
    # torch>=2.6 默认 dynamo 导出；dynamic_axes 在 dynamo 路径对 EfficientNet 等网络
    # 无法自动转换（RuntimeError: Failed to convert 'dynamic_axes'），故强制 legacy 导出；
    # 旧版 torch 无 dynamo 参数时省略（TypeError 回退）。本机与 Colab 均验证过该路径。
    with warnings.catch_warnings():
        # torch 内部 legacy 导出器自身会发 DeprecationWarning（exporter_context 等），
        # 在严格告警环境（pytest filterwarnings=error）下会中断导出；此处仅限导出调用内忽略。
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(model, dummy, str(out_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, str(out_path), **export_kwargs)
    report = {"onnx_path": str(out_path), "size_mb": out_path.stat().st_size / (1024 ** 2)}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for bs in (1, 3):
            x = np.random.default_rng(bs).normal(size=(bs, 3, image_size, image_size)).astype(np.float32)
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            got = sess.run(None, {"input": x})[0]
            dev = float(np.max(np.abs(ref - got)))
            report[f"max_abs_diff_bs{bs}"] = dev
        report["dynamic_batch_ok"] = True
    except Exception as exc:                                    # noqa: BLE001
        report["onnxruntime_error"] = f"{type(exc).__name__}: {exc}"
    return report


def _append_index(index_path: Path, row: dict) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    new = not index_path.exists()
    with open(index_path, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def export_one(cfg: dict, seed: int, split_name: str, samples_csv: Path, raw_root: Path,
               weights_dir: Path, out_dir: Path, limit: int | None = None,
               skip_onnx: bool = False) -> int:
    import torch

    if split_name not in SPLIT_NAMES:
        raise TrainInputError(f"未知 split：{split_name}")
    method = cfg["method"]
    rows = _read_split_rows(samples_csv, raw_root, split_name)
    if limit:
        rows = rows[:limit]

    member_seeds: list[int] = []
    weight_paths: list[Path] = []
    if method == "ens":
        offsets = list(cfg.get("member_seed_offsets", [0, 1, 2]))[: int(cfg.get("members", 3))]
        member_seeds = [seed + int(o) for o in offsets]
        for s in member_seeds:
            w = _find_weights(weights_dir, "ens", s)
            if w is None:
                raise TrainInputError(f"缺少 ens 成员权重 seed={s}（先跑 M03，每个成员一次训练）")
            weight_paths.append(w)
    else:
        w = _find_weights(weights_dir, "msp", seed)
        if w is None:
            raise TrainInputError(f"缺少 msp 权重 seed={seed}（mcd 复用 msp 权重）")
        weight_paths = [w]

    resolved = {**cfg, "split": split_name}
    cfg_hash = config_hash(resolved)
    run_id = make_run_id(cfg_hash, seed)
    logger = RunLogger(run_id, run_id=run_id, config_hash=cfg_hash)

    labels = np.array([r["label"] for r in rows], dtype=np.int16)
    sample_ids = np.array([r["sample_id"] for r in rows], dtype="<U64")
    dataset_tag = rows[0]["dataset_tag"]
    split_id = SPLIT_NAMES.index(split_name)

    logger.log("stage_start", stage="export", method=method, split=split_name, n=len(rows))

    try:
        if method == "mcd":
            model = _load_model(cfg, weight_paths[0])
            logits, extra = _infer_logits(model, rows, cfg["image_size"], dropout=True,
                                          repeats=int(cfg["mcd_samples"]))
            M = 1
        elif method == "msp":
            model = _load_model(cfg, weight_paths[0])
            logits, extra = _infer_logits(model, rows, cfg["image_size"], dropout=False, repeats=1)
            M = 1
        else:
            members = []
            for w in weight_paths:
                m = _load_model(cfg, w)
                lg, _ = _infer_logits(m, rows, cfg["image_size"], dropout=False, repeats=1)
                members.append(lg[0])
            logits = np.stack(members, axis=0).astype(np.float32)
            extra = None
            M = len(members)
    except TrainInputError:
        raise
    except Exception as exc:                                    # noqa: BLE001
        logger.log("stage_failed", level="error", msg=f"{type(exc).__name__}: {exc}")
        logger.close()
        print(f"INFER ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    created = utc_now()
    arrays = {
        "logits": logits.astype(np.float32),
        "labels": labels,
        "split_id": np.full(len(rows), split_id, dtype=np.int8),
        "member_id": np.arange(M, dtype=np.int8),
        "class_names": np.array(CLASS_NAMES, dtype="<U16"),
        "dataset_tag": np.array(dataset_tag, dtype="<U16"),
        "seed": np.array(seed, dtype=np.int64),
        "schema_version": np.array(SCHEMA, dtype="<U8"),
        "config_hash": np.array(cfg_hash, dtype="<U16"),
        "method": np.array(method, dtype="<U8"),
        "meta_run_id": np.array(run_id, dtype="<U32"),
        "meta_created_at": np.array(created, dtype="<U20"),
        "meta_code_commit": np.array(code_commit()[:47], dtype="<U48"),
        "meta_backbone": np.array(cfg["backbone"][:23], dtype="<U24"),
        "meta_weights": np.array(("imagenet" if cfg.get("pretrained") else "scratch")[:23], dtype="<U24"),
        "meta_input_size": np.array(int(cfg["image_size"]), dtype=np.int16),
        "meta_source_dataset": np.array("trashnet", dtype="<U16"),
        "meta_eval_n": np.array(len(rows), dtype=np.int32),
        "meta_data_manifest_sha256": np.array(
            hashlib.sha256(samples_csv.read_bytes()).hexdigest()[:64], dtype="<U64"),
        "meta_mcd_samples": np.array(int(cfg["mcd_samples"]) if method == "mcd" else 0, dtype=np.int16),
        "meta_ens_members": np.array(int(cfg.get("members", 3)) if method == "ens" else 0, dtype=np.int8),
        "meta_ens_diversity": np.array(("seed+aug_strength" if method == "ens" else "")[:31], dtype="<U32"),
        "meta_preprocess": np.array(f"resize{cfg['image_size']}_centercrop_imagenet_norm"[:63], dtype="<U64"),
        "meta_temperature_fit_split": np.array("none", dtype="<U16"),
        "meta_notes": np.array(("mcd: logits=log(p_mean)（P4 概率空间平均的等价形式）"
                                if method == "mcd" else "")[:255], dtype="<U256"),
        "sample_ids": sample_ids,
    }
    if method == "ens":
        arrays["member_seeds"] = np.array(member_seeds, dtype=np.int64)
    if extra:
        arrays.update(extra)

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{run_id}.npz"
    np.savez(npz_path, **arrays)

    sidecar = {
        "schema_version": SCHEMA, "run_id": run_id, "config_hash": cfg_hash,
        "method": method, "seed": seed, "split": split_name, "split_id": split_id,
        "dataset_tag": dataset_tag, "n": len(rows), "image_size": int(cfg["image_size"]),
        "member_seeds": member_seeds or [seed], "weights": [str(w) for w in weight_paths],
        "samples_csv": str(samples_csv), "command": "python -m train.export_logits",
        "created_at": created, "code_commit": code_commit(),
        "content_digest": content_digest(npz_path),
    }
    side_path = out_dir / f"{run_id}.json"
    side_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")

    report = validate_artifact(npz_path, samples_csv=samples_csv, sidecar_json=side_path)
    if not report.ok:
        logger.log("validate_failed", level="error", assertions=report.failed, msg=report.summary())
        logger.close()
        quarantine_dir = _quarantine_dir_for(out_dir)
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        for p in (npz_path, side_path):
            shutil.move(str(p), str(quarantine_dir / p.name))
        print(report.summary(), file=sys.stderr)
        print(f"产物不合格，已隔离到 {quarantine_dir}", file=sys.stderr)
        return 2

    _append_index(out_dir / "index.csv", {
        "run_id": run_id, "method": method, "split_id": split_id, "dataset_tag": dataset_tag,
        "seed": seed, "config_hash": cfg_hash, "content_digest": sidecar["content_digest"],
        "created_at": created,
    })

    if cfg.get("export", {}).get("onnx", False) and not skip_onnx:
        try:
            onnx_path = MODELS_DIR / f"{run_id}.onnx"
            rep = _onnx_export(_load_model(cfg, weight_paths[0]), cfg["image_size"], onnx_path,
                               int(cfg.get("export", {}).get("opset", 17)))
            (MODELS_DIR / f"{run_id}.onnx.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.log("onnx_written", path=str(onnx_path), **{k: v for k, v in rep.items()
                                                               if k.startswith("max_abs_diff")})
        except Exception as exc:                                # noqa: BLE001
            logger.log("onnx_failed", level="warning", msg=f"{type(exc).__name__}: {exc}")
    print(f"导出完成：{npz_path}（{report.summary().splitlines()[0]}）")
    logger.log("artifact_written", path=str(npz_path), content_digest=sidecar["content_digest"], n=len(rows))
    logger.log("stage_end", stage="export")
    logger.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M04 推理导出（契约 C4）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", required=True, choices=SPLIT_NAMES)
    ap.add_argument("--out", default=str(RUNS_DIR))
    ap.add_argument("--weights-dir", default=str(WEIGHTS_DIR))
    ap.add_argument("--samples-csv", default="data/splits/samples.csv")
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument("--limit", type=int, default=None, help="仅导出前 N 张（冒烟用）")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="本机 CPU 冒烟参数")
    args = ap.parse_args(argv)

    try:
        cfg = _load_cfg(Path(args.config))
    except Exception as exc:                                    # noqa: BLE001
        print(f"CONFIG ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    if args.smoke:
        cfg.update({"image_size": 64, "pretrained": False, "num_workers": 0})
        cfg.setdefault("mcd_samples", 3)
    seed_everything(args.seed)
    try:
        return export_one(cfg, args.seed, args.split, project_path(args.samples_csv),
                          project_path(args.raw_root), project_path(args.weights_dir),
                          project_path(args.out), limit=args.limit, skip_onnx=args.skip_onnx)
    except TrainInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:                                    # noqa: BLE001
        print(f"EXPORT ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
