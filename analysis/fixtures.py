"""合成 logits 夹具（契约 §2.6 的测试用产物生成器）。

用途
----
本机无训练环境时，用它生成"结构完全合规"的 `.npz` 产物与"故意破坏"的坏产物，
从而把 M05（`validate_artifact`）与 M06/M07/M08 的分析逻辑做成可回归的纯本地测试。

设计原则
--------
- **只生成夹具**，不参与任何正式产物链路（产物必须来自 `train.export_logits`）。
- 所有违背契约的地方都通过 `corrupt=` 参数显式注入，便于逐条测试 V1–V11。
- 默认生成"结构合法但数值随机"的产物；可用 `perfect_ranking=True` 生成
  错误率与不确定性同向的合成数据（供 AURC 方向性测试）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.lib.probs import mutual_information, predictive_entropy, to_probs
from analysis.validate_artifact import CLASS_NAMES, SCHEMA_VERSION, SPLIT_NAMES

CORRUPTIONS = (
    "missing_required_key",     # V1：删掉 logits
    "unknown_key",              # V1：塞入未知键
    "bad_shape",                # V2：logits 的 C=5
    "label_split_mismatch",     # V3：OOD 标签配非 5 的 split
    "wrong_class_order",        # V4：类名顺序颠倒
    "method_member_mismatch",   # V5：method=msp 但 M=3
    "temperature_baked_in",     # V6：meta_temperature_fit_split="src_val"
    "nan_logits",               # V7：注入 NaN
    "bad_probs_mean",           # V8：probs_mean 与 logits 不一致
    "mcd_missing_fields",       # V9：method=mcd 但缺 mcd_probs_all
    "sample_ids_order",         # V10：sample_ids 顺序错乱
    "config_hash_mismatch",     # V11：npz 与旁挂 json 的 config_hash 不一致
)


def make_fixture(out_dir: str | Path = "artifacts/_fixtures",
                 run_id: str = "fixture0001-s0",
                 method: str = "msp",
                 n: int = 120,
                 split_id: int = 4,
                 seed: int = 0,
                 n_ood: int = 0,
                 perfect_ranking: bool = False,
                 corrupt: str | None = None,
                 with_sample_ids: bool = True,
                 write_sidecar: bool = True) -> tuple[Path, Path | None]:
    """生成一个夹具产物，返回 (npz 路径, 旁挂 json 路径或 None)。

    n_ood > 0 时，末尾 n_ood 个样本标记为 OOD（label=-1、split_id=5）。
    """
    if corrupt is not None and corrupt not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {corrupt!r}; allowed={CORRUPTIONS}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    M = 3 if method == "ens" else 1
    C = 6
    N = n
    logits = rng.normal(size=(M, N, C)).astype(np.float32)
    labels = rng.integers(0, C, size=N).astype(np.int16)

    if perfect_ranking:
        # 让"预测正确"与"logits 置信度高"相关：给正确类一个随样本递增的 boost，
        # 使低不确定性样本更可能正确（供 kept-set AURC 方向性测试）。
        strength = np.linspace(0.0, 4.0, N, dtype=np.float32)
        logits[np.arange(M)[:, None], np.arange(N)[None, :], labels[None, :]] += strength[None, :]

    sid = np.full(N, split_id, dtype=np.int8)
    if n_ood > 0:
        sid[-n_ood:] = 5
        labels[-n_ood:] = -1

    arrays: dict[str, np.ndarray] = {
        "logits": logits,
        "labels": labels,
        "split_id": sid,
        "member_id": np.arange(M, dtype=np.int8),
        "class_names": np.array(CLASS_NAMES, dtype="<U16"),
        "dataset_tag": np.array("realwaste" if split_id >= 3 else "trashnet", dtype="<U16"),
        "seed": np.array(seed, dtype=np.int64),
        "schema_version": np.array(SCHEMA_VERSION, dtype="<U8"),
        "config_hash": np.array("fixturehash0", dtype="<U16"),
        "method": np.array(method, dtype="<U8"),
        "meta_run_id": np.array(run_id, dtype="<U12"),
        "meta_created_at": np.array("2026-10-02T12:00:00Z", dtype="<U20"),
        "meta_code_commit": np.array("fixture+local", dtype="<U48"),
        "meta_backbone": np.array("efficientnet_b0", dtype="<U24"),
        "meta_weights": np.array("imagenet", dtype="<U24"),
        "meta_input_size": np.array(224, dtype=np.int16),
        "meta_source_dataset": np.array("trashnet", dtype="<U16"),
        "meta_eval_n": np.array(N, dtype=np.int32),
        "meta_data_manifest_sha256": np.array("0" * 64, dtype="<U64"),
        "meta_mcd_samples": np.array(10 if method == "mcd" else 0, dtype=np.int16),
        "meta_ens_members": np.array(3 if method == "ens" else 0, dtype=np.int8),
        "meta_ens_diversity": np.array("seed+aug_strength", dtype="<U32"),
        "meta_preprocess": np.array("resize224_centercrop_imagenet_norm", dtype="<U64"),
        "meta_temperature_fit_split": np.array("none", dtype="<U16"),
        "meta_notes": np.array("", dtype="<U256"),
    }

    if with_sample_ids:
        base = SPLIT_NAMES[split_id] if n_ood == 0 else SPLIT_NAMES[4]
        # 与标签解耦的确定性 id：同一 split/样本数下不同方法（M 不同导致 rng 消耗不同）
        # 也能得到完全一致的 sample_ids，避免 V10/配对比较被夹具自身破坏。
        ids = [f"{base}/item/{i:06d}" for i in range(N)]
        if n_ood > 0:
            for i in range(N - n_ood, N):
                ids[i] = f"ood_test/ood/{(i - (N - n_ood)):06d}"
        arrays["sample_ids"] = np.array(ids, dtype="<U64")
    if method == "ens":
        arrays["member_seeds"] = np.array([seed, seed + 1, seed + 2], dtype=np.int64)

    # mcd 专属字段
    if method == "mcd":
        T = 10
        probs_all = to_probs(rng.normal(size=(T, N, C))).astype(np.float32)
        arrays["mcd_probs_all"] = probs_all
        arrays["mcd_T"] = np.array(T, dtype=np.int16)
        arrays["predictive_entropy"] = predictive_entropy(probs_all.mean(axis=0)).astype(np.float32)
        arrays["mutual_information"] = mutual_information(probs_all).astype(np.float32)

    # ---------------- 注入破坏 ----------------
    if corrupt == "missing_required_key":
        arrays.pop("logits")
    elif corrupt == "unknown_key":
        arrays["mystery_field"] = np.array([1.0], dtype=np.float32)
    elif corrupt == "bad_shape":
        arrays["logits"] = arrays["logits"][:, :, :5]
    elif corrupt == "label_split_mismatch":
        labels2 = arrays["labels"].copy()
        labels2[0] = -1                     # OOD 标签但 split 不是 5
        arrays["labels"] = labels2
    elif corrupt == "wrong_class_order":
        arrays["class_names"] = np.array(list(reversed(CLASS_NAMES)), dtype="<U16")
    elif corrupt == "method_member_mismatch":
        arrays["method"] = np.array("msp", dtype="<U8")
        # M 仍为 3 -> 触发 V5
        arrays["logits"] = rng.normal(size=(3, N, C)).astype(np.float32)
    elif corrupt == "temperature_baked_in":
        arrays["meta_temperature_fit_split"] = np.array("src_val", dtype="<U16")
    elif corrupt == "nan_logits":
        lg = arrays["logits"].copy()
        lg[0, 0, 0] = np.nan
        arrays["logits"] = lg
    elif corrupt == "bad_probs_mean":
        arrays["probs_mean"] = np.full((N, C), 1.0 / C, dtype=np.float32)
    elif corrupt == "mcd_missing_fields":
        for k in ("mcd_probs_all", "mcd_T", "predictive_entropy", "mutual_information"):
            arrays.pop(k, None)
        arrays["method"] = np.array("mcd", dtype="<U8")
    elif corrupt == "sample_ids_order":
        ids = arrays["sample_ids"].copy()
        ids[0], ids[1] = ids[1], ids[0]
        arrays["sample_ids"] = ids
    elif corrupt == "config_hash_mismatch":
        pass                                # 由旁挂 json 注入不一致

    npz_path = out / f"{run_id}.npz"
    np.savez(npz_path, **arrays)

    side_path: Path | None = None
    if write_sidecar:
        side_path = out / f"{run_id}.json"
        side_hash = "differenthash" if corrupt == "config_hash_mismatch" else "fixturehash0"
        side_path.write_text(json.dumps({
            "run_id": run_id,
            "config_hash": side_hash,
            "content_digest": "",
            "created_at": "2026-10-02T12:00:00Z",
        }, indent=2), encoding="utf-8")

    return npz_path, side_path


def write_fixture_splits_csv(path: str | Path, run_id: str = "fixture0001-s0",
                             method: str = "msp", n: int = 120, split_id: int = 4,
                             seed: int = 0, n_ood: int = 0,
                             with_sample_ids: bool = True) -> Path:
    """写出与夹具产物完全对应的 `samples.csv`，供 V10 全量比对。

    实现方式：直接复用 make_fixture 的 sample_ids 生成逻辑（不出 npz，只出 CSV）。
    """
    import csv
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / "probe"
    npz_path, _ = make_fixture(tmp, run_id=run_id, method=method, n=n, split_id=split_id,
                               seed=seed, n_ood=n_ood, corrupt=None,
                               with_sample_ids=with_sample_ids, write_sidecar=False)
    with np.load(npz_path, allow_pickle=False) as data:
        ids = [str(x) for x in np.asarray(data["sample_ids"]).reshape(-1)] if "sample_ids" in data.files else []
        sid = np.asarray(data["split_id"]).reshape(-1)
        labels = np.asarray(data["labels"]).reshape(-1)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "dataset_tag", "rel_path", "class_id", "orig_class",
                    "split_name", "file_sha1", "width", "height"])
        for i, sid_i in enumerate(ids):
            w.writerow([sid_i, "realwaste", f"{sid_i}.jpg", int(labels[i]), "orig",
                        SPLIT_NAMES[int(sid[i])], "0" * 16, 512, 384])
    return out
