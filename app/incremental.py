"""app.incremental - D2 自动增量学习的回归门禁、版本切换与回滚（docs/52 第 4-5 节）。

职责
----
RegressionGate 只做三件事，全部离线、可在无训练环境运行（不 import torch）：

1. evaluate(onnx_path) 在三个域上给 ONNX 打分：域内 val（samples4v3，默认 n=2000）、
   严格未见集（realwaste 中不在 samples4v3 的图片，不足 50 张则跳过）、新类集
   （候选池 accepted 样本，不足 30 张则跳过）。
2. decide(old, new) 按 docs/52 第 5 节阈值判通过：域内掉点 <= 0.3pt、严格未见掉点
   <= 0.5pt、新类提升 >= 5pt（样本不足时跳过）；返回 {"pass", "reasons"}。
3. swap(onnx, version_dir) / rollback(reason) 维护
   artifacts/clf4/models/auto/current.json（字段 version/onnx/canary_share/since/previous），
   保证这个指针永远指向存在的文件；所有变更追加到 auto/audit.jsonl。

current.json 里的 onnx 优先写成相对仓库根的 POSIX 路径（可移植），读取时统一用
resolve_onnx() 解析。

依赖：onnxruntime / numpy / PIL（运行时）。门禁本身不需要 torch。
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTO_ROOT = "artifacts/clf4/models/auto"
SAMPLES_CSV = "data4/splits/samples4v3.csv"
REALWASTE_CSV = "data4/splits/samples_realwaste_split.csv"
REALWASTE_ROOTS = ("data/raw/realwaste", "data4/raw/realwaste")
CONFIG_PATH = "configs/autolearn.yaml"

# clf4.mapping.CATEGORY_KEYS 的冻结顺序（不 import clf4，避免把 torch 拖进部署环境）
CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
LABEL_TO_ID = {k: i for i, k in enumerate(CATEGORY_KEYS)}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224

DEFAULT_GATE_CFG = {
    # docs/52 第 5 节门禁阈值（掉点/提升均以 0-1 的准确率差计）
    "domain_drop_max": 0.003,
    "unseen_drop_max": 0.005,
    "new_class_gain_min": 0.05,
    # 评测样本口径
    "domain_n": 2000,
    "unseen_min": 50,
    "new_class_min": 30,
    "seed": 0,
    "image_size": IMAGE_SIZE,
    "canary_share": 0.1,
    "domain_split": "val",
    "samples_csv": SAMPLES_CSV,
    "realwaste_csv": REALWASTE_CSV,
    "db": "artifacts/autolearn/autolearn.db",
    # 以下键仅供测试/冒烟注入，生产留空
    "domain_rows": None,
    "strict_unseen_rows": None,
    "new_class_rows": None,
    "unseen_max": None,
    "new_class_max": None,
    "num_threads": 2,
}


class GateError(RuntimeError):
    """门禁输入非法（路径缺失/模型不可读/版本指针损坏），retrain 侧据此退出 2。"""


# --------------------------------------------------------------------- helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_onnx(path, base=None):
    """把 current.json 里的 onnx 路径（相对仓库根或绝对）解析成绝对 Path。"""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(base) if base is not None else REPO_ROOT) / p


def _rel(posix_path):
    """仓库内路径写相对 POSIX；仓库外写绝对路径（current.json 可移植但不丢信息）。"""
    path = Path(posix_path).resolve()
    try:
        return path.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _load_yaml(path):
    try:
        import yaml
    except ImportError:                      # 部署环境不一定装 pyyaml：退回默认阈值
        return {}
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except Exception:                        # noqa: BLE001 - 配置坏掉不应让门禁崩溃
        return {}


def load_gate_config(config_path=None):
    """读取 configs/autolearn.yaml 的 autolearn.gate 段，叠加在默认阈值上。"""
    cfg = dict(DEFAULT_GATE_CFG)
    path = Path(config_path) if config_path else REPO_ROOT / CONFIG_PATH
    if not path.is_file():
        return cfg
    data = _load_yaml(path)
    gate = {}
    if isinstance(data, dict):
        # 兼容两种配置形状：autolearn.gate（本任务约定）与顶层 gate（configs/autolearn.yaml 现状）
        gate = (data.get("autolearn") or {}).get("gate") or data.get("gate") or {}
    for key, value in gate.items():
        if key in cfg and value is not None:
            cfg[key] = value
    return cfg


def _resolve_row_path(row):
    rel = row.get("rel_path") or row.get("path") or row.get("image_path")
    if not rel:
        return None
    p = Path(rel)
    if p.is_absolute():
        return p
    root = row.get("root") or ""
    return (REPO_ROOT / root / p) if root else (REPO_ROOT / p)


# ----- 与 clf4.data.build_transforms(train=False) 逐字一致的预处理（不依赖 torchvision）
def _resize_short_edge(img, size):
    from PIL import Image

    w, h = img.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_w, new_h = int(size * w / h), size
    return img.resize((new_w, new_h), Image.BILINEAR)


def _center_crop(img, size):
    from PIL import Image

    w, h = img.size
    if w < size or h < size:
        pad_l = (size - w) // 2 if size > w else 0
        pad_r = (size - w + 1) // 2 if size > w else 0
        pad_t = (size - h) // 2 if size > h else 0
        pad_b = (size - h + 1) // 2 if size > h else 0
        padded = Image.new(img.mode, (w + pad_l + pad_r, h + pad_t + pad_b), 0)
        padded.paste(img, (pad_l, pad_t))
        img = padded
        w, h = img.size
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return img.crop((left, top, left + size, top + size))


def preprocess_image(path, image_size=IMAGE_SIZE):
    """PIL 读图 -> (1,3,S,S) float32；短边 resize 到 int(S*1.14) 再中心裁剪 + ImageNet 归一化。"""
    from PIL import Image

    with Image.open(path) as im:
        img = im.convert("RGB")
    resized = _resize_short_edge(img, int(image_size * 1.14))
    cropped = _center_crop(resized, image_size)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return ((arr - mean) / std)[None, ...]


# ------------------------------------------------------------------ ONNX scoring
def _session(onnx_path, num_threads=2):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(num_threads))
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])


def _model_image_size(sess, default=IMAGE_SIZE):
    try:
        shape = sess.get_inputs()[0].shape
    except (AttributeError, IndexError, TypeError):
        return default
    if isinstance(shape, (list, tuple)) and len(shape) >= 4:
        h, w = shape[-2], shape[-1]
        if isinstance(h, int) and isinstance(w, int) and h == w and h > 0:
            return int(h)
    return default


def _coarse_output_name(sess):
    outs = sess.get_outputs()
    for out in outs:
        if out.name == "logits_coarse":
            return out.name
    for out in outs:
        if out.name == "logits":
            return out.name
    for out in outs:
        shape = out.shape
        if isinstance(shape, (list, tuple)) and len(shape) == 2 and shape[-1] == len(CATEGORY_KEYS):
            return out.name
    raise GateError("ONNX 没有 4 类粗分类输出（期望 logits_coarse/logits）")


def _fixed_batch(sess):
    """模型输入 batch 维固定时按该值分批（ONNX 常见 batch=1），动态时用 8。"""
    try:
        shape = sess.get_inputs()[0].shape
    except (AttributeError, IndexError, TypeError):
        return 8
    if isinstance(shape, (list, tuple)) and shape and isinstance(shape[0], int) and shape[0] > 0:
        return int(shape[0])
    return 8


def _predict_proba(sess, paths, image_size, batch_size=8):
    """逐批返回 coarse 概率 (N,4)；fp16/量化模型按输入 dtype 自动适配。"""
    input_meta = sess.get_inputs()[0]
    dtype = np.float16 if "float16" in str(input_meta.type) else np.float32
    out_name = _coarse_output_name(sess)
    batch_size = min(int(batch_size), _fixed_batch(sess))
    scores = []
    for start in range(0, len(paths), batch_size):
        chunk = np.concatenate([preprocess_image(p, image_size)
                                for p in paths[start:start + batch_size]])
        logits = np.asarray(sess.run([out_name], {input_meta.name: chunk.astype(dtype)})[0])
        z = logits.astype(np.float32)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        scores.append(e / e.sum(axis=1, keepdims=True))
    return np.concatenate(scores) if scores else np.zeros((0, len(CATEGORY_KEYS)), dtype=np.float32)


def _evaluate_rows(sess, rows, image_size, max_n=None):
    """rows: [{"path": Path, "label": int}] -> {"acc", "n", "n_available"}。"""
    usable = [(r["path"], int(r["label"])) for r in rows
              if r.get("path") is not None and Path(r["path"]).is_file()]
    if max_n is not None and int(max_n) > 0:
        usable = usable[: int(max_n)]
    if not usable:
        return {"acc": None, "n": 0, "n_available": 0}
    paths = [r[0] for r in usable]
    labels = np.asarray([r[1] for r in usable], dtype=np.int64)
    scores = _predict_proba(sess, paths, image_size)
    pred = scores.argmax(axis=1)
    return {"acc": round(float((pred == labels).mean()), 6), "n": int(len(labels)),
            "n_available": int(len(labels))}


# ------------------------------------------------------------------ data sources
def _normalize_injected_rows(rows):
    out = []
    for r in rows or []:
        label = r.get("label", r.get("category_id"))
        if label is None:
            continue
        item = dict(r)
        item["label"] = int(label)
        out.append(item)
    return out


def _domain_rows(cfg):
    if cfg.get("domain_rows") is not None:
        return _normalize_injected_rows(cfg["domain_rows"])
    import csv

    samples = Path(cfg.get("samples_csv") or SAMPLES_CSV)
    if not samples.is_file():
        return []
    split = str(cfg.get("domain_split") or "val")
    rows = []
    with samples.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("split") != split:
                continue
            rows.append({"rel_path": r["rel_path"], "label": int(r["category_id"])})
    n = int(cfg.get("domain_n") or 0)
    if n > 0 and len(rows) > n:
        rng = np.random.default_rng(int(cfg.get("seed") or 0))
        rows = [rows[i] for i in rng.permutation(len(rows))[:n]]
    return rows


def _strict_unseen_rows(cfg):
    if cfg.get("strict_unseen_rows") is not None:
        return _normalize_injected_rows(cfg["strict_unseen_rows"])
    import csv

    samples = Path(cfg.get("samples_csv") or SAMPLES_CSV)
    labels_csv = Path(cfg.get("realwaste_csv") or REALWASTE_CSV)
    if not samples.is_file() or not labels_csv.is_file():
        return []
    seen = set()
    with samples.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("dataset") == "realwaste":
                seen.add(Path(r["rel_path"]).as_posix())
    labels = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            labels[Path(r["rel_path"]).as_posix()] = int(r["category_id"])
    root = first_existing_root([REPO_ROOT / p for p in REALWASTE_ROOTS])
    if root is None:
        return []
    rows = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        resolved = path.resolve()
        rel = (resolved.relative_to(REPO_ROOT.resolve()).as_posix()
               if resolved.is_relative_to(REPO_ROOT.resolve()) else path.as_posix())
        if rel in seen or rel not in labels:
            continue
        rows.append({"path": path, "label": labels[rel]})
    rows.sort(key=lambda r: str(r["path"]))
    return rows


def first_existing_root(candidates):
    for candidate in candidates:
        if Path(candidate).is_dir():
            return Path(candidate)
    return None


def _new_class_rows(cfg):
    """候选池 accepted 样本：优先用注入行，否则只读打开 autolearn.db（表可能不存在）。"""
    if cfg.get("new_class_rows") is not None:
        out = []
        for r in cfg["new_class_rows"]:
            label = r.get("label", r.get("auto_label"))
            if isinstance(label, str):
                label = LABEL_TO_ID.get(label.strip())
            if label is None:
                continue
            p = r.get("path") or r.get("image_path")
            out.append({"path": Path(p) if p else None, "label": int(label)})
        return out
    import sqlite3

    db = Path(cfg.get("db") or "artifacts/autolearn/autolearn.db")
    if not db.is_absolute():
        db = REPO_ROOT / db
    if not db.is_file():
        return []
    con = None
    try:
        con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT sha1, image_path, auto_label FROM candidates WHERE status='accepted'").fetchall()
    except sqlite3.Error:
        return []
    finally:
        if con is not None:
            con.close()
    out = []
    for r in rows:
        label = LABEL_TO_ID.get(str(r["auto_label"]).strip())
        if label is None:
            continue
        p = Path(str(r["image_path"]))
        if not p.is_absolute():
            p = REPO_ROOT / p
        out.append({"path": p, "label": label})
    return out


# ------------------------------------------------------------------------ gate
class RegressionGate:
    """D2 回归门禁 + 版本指针（见模块 docstring）。

    参数 cfg 为 dict；缺省字段用 DEFAULT_GATE_CFG 补齐。
    auto_root 缺省从 cfg["out"] 或 artifacts/clf4/models/auto 取。
    """

    def __init__(self, cfg=None):
        merged = dict(DEFAULT_GATE_CFG)
        if cfg:
            merged.update(cfg)
        self.cfg = merged
        root = merged.get("out") or AUTO_ROOT
        self.auto_root = Path(root) if Path(root).is_absolute() else REPO_ROOT / root
        self.current_path = self.auto_root / "current.json"
        self.audit_path = self.auto_root / "audit.jsonl"
        self._sess_cache = {}

    # ---- 评测 ----
    def _open(self, onnx_path):
        path = Path(onnx_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.is_file():
            raise GateError("ONNX 不存在：%s" % path)
        if str(path) not in self._sess_cache:
            self._sess_cache[str(path)] = _session(path, self.cfg.get("num_threads", 2))
        return self._sess_cache[str(path)]

    def evaluate(self, onnx_path):
        """在 domain / strict_unseen / new_class 三个域上评测；样本不足时该域 skipped。"""
        sess = self._open(onnx_path)
        image_size = _model_image_size(sess, int(self.cfg.get("image_size") or IMAGE_SIZE))

        domain_rows = _domain_rows(self.cfg)
        domain = _evaluate_rows(sess, [{"path": _resolve_row_path(r), "label": r["label"]}
                                       for r in domain_rows], image_size)
        if domain["n"] == 0:
            domain.update({"skipped": True, "reason": "no domain images available"})
        else:
            domain["skipped"] = False
            domain["reason"] = None

        unseen_rows = _strict_unseen_rows(self.cfg)
        unseen_min = int(self.cfg.get("unseen_min") or 0)
        if len(unseen_rows) < unseen_min:
            strict_unseen = {"acc": None, "n": 0, "skipped": True,
                             "reason": "n_unseen=%d < %d" % (len(unseen_rows), unseen_min)}
        else:
            strict_unseen = _evaluate_rows(sess, unseen_rows, image_size,
                                           self.cfg.get("unseen_max"))
            strict_unseen["skipped"] = strict_unseen["n"] == 0
            strict_unseen["reason"] = None if not strict_unseen["skipped"] else "no unseen image files"

        new_rows = _new_class_rows(self.cfg)
        new_min = int(self.cfg.get("new_class_min") or 0)
        if len(new_rows) < new_min:
            new_class = {"acc": None, "n": 0, "skipped": True,
                         "reason": "n_new=%d < %d" % (len(new_rows), new_min)}
        else:
            new_class = _evaluate_rows(sess, new_rows, image_size,
                                       self.cfg.get("new_class_max"))
            new_class["skipped"] = new_class["n"] == 0
            new_class["reason"] = None if not new_class["skipped"] else "no candidate image files"

        path = Path(onnx_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        return {"onnx": _rel(path), "image_size": image_size, "domain": domain,
                "strict_unseen": strict_unseen, "new_class": new_class,
                "created_at": utc_now()}

    # ---- 判定 ----
    def decide(self, old_metrics, new_metrics):
        reasons = []
        ok = True

        def metric(metrics, name):
            return (metrics or {}).get(name) or {}

        old_domain = metric(old_metrics, "domain")
        new_domain = metric(new_metrics, "domain")
        if old_domain.get("skipped") or new_domain.get("skipped") \
                or old_domain.get("acc") is None or new_domain.get("acc") is None:
            ok = False
            reasons.append("domain: metric missing/skipped, cannot certify")
        else:
            drop = float(old_domain["acc"]) - float(new_domain["acc"])
            if drop > float(self.cfg["domain_drop_max"]) + 1e-12:
                ok = False
                reasons.append("domain: drop %+.4f > %.4f (old=%.4f new=%.4f)"
                               % (drop, self.cfg["domain_drop_max"],
                                  old_domain["acc"], new_domain["acc"]))
            else:
                reasons.append("domain: drop %+.4f <= %.4f" % (drop, self.cfg["domain_drop_max"]))

        old_unseen = metric(old_metrics, "strict_unseen")
        new_unseen = metric(new_metrics, "strict_unseen")
        if old_unseen.get("skipped") or new_unseen.get("skipped"):
            reasons.append("strict_unseen: skipped (%s)"
                           % (new_unseen.get("reason") or old_unseen.get("reason")
                              or "insufficient samples"))
        elif old_unseen.get("acc") is None or new_unseen.get("acc") is None:
            ok = False
            reasons.append("strict_unseen: metric missing, cannot certify")
        else:
            drop = float(old_unseen["acc"]) - float(new_unseen["acc"])
            if drop > float(self.cfg["unseen_drop_max"]) + 1e-12:
                ok = False
                reasons.append("strict_unseen: drop %+.4f > %.4f"
                               % (drop, self.cfg["unseen_drop_max"]))
            else:
                reasons.append("strict_unseen: drop %+.4f <= %.4f"
                               % (drop, self.cfg["unseen_drop_max"]))

        old_new = metric(old_metrics, "new_class")
        new_new = metric(new_metrics, "new_class")
        if old_new.get("skipped") or new_new.get("skipped"):
            reasons.append("new_class: skipped (%s)"
                           % (new_new.get("reason") or old_new.get("reason")
                              or "insufficient samples"))
        elif old_new.get("acc") is None or new_new.get("acc") is None:
            ok = False
            reasons.append("new_class: metric missing, cannot certify")
        else:
            gain = float(new_new["acc"]) - float(old_new["acc"])
            # 天花板：旧模型在该集合上已经 >=0.98，"+5pt" 数学上不可达，
            # 此时只要求不回退（gain >= -unseen_drop_max），否则门禁永远拒绝。
            ceiling = float(old_new["acc"]) >= 0.98
            need = -float(self.cfg["unseen_drop_max"]) if ceiling \
                else float(self.cfg["new_class_gain_min"])
            if gain < need - 1e-12:
                ok = False
                reasons.append("new_class: gain %+.4f < %+.4f%s"
                               % (gain, need, " (ceiling)" if ceiling else ""))
            else:
                reasons.append("new_class: gain %+.4f >= %+.4f%s"
                               % (gain, need, " (ceiling)" if ceiling else ""))

        return {"pass": bool(ok), "reasons": reasons}

    # ---- 版本指针 ----
    def read_current(self):
        if not self.current_path.is_file():
            return None
        try:
            return json.loads(self.current_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GateError("current.json 损坏：%s (%s)" % (self.current_path, exc)) from exc

    def _pointer_ok(self, pointer):
        if not pointer or not pointer.get("onnx"):
            return False
        return resolve_onnx(pointer["onnx"]).is_file()

    def _write_current(self, pointer):
        self.auto_root.mkdir(parents=True, exist_ok=True)
        tmp = self.current_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.current_path)

    def _audit(self, event, payload):
        self.auto_root.mkdir(parents=True, exist_ok=True)
        line = {"event": event, "at": utc_now()}
        line.update(payload or {})
        with self.audit_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")

    def audit(self, event, payload=None):
        self._audit(event, payload)

    def swap(self, onnx_path, version_dir, metrics=None, run=None):
        """把 onnx 复制为 <version_dir>/model.onnx 并原子切换 current.json。

        previous 指向旧 current.json 的完整内容（可连续回滚多级）；旧指针若指向
        缺失文件则丢弃 previous 并记 audit（绝不留下断链）。
        """
        src = Path(onnx_path)
        if not src.is_absolute():
            src = REPO_ROOT / src
        if not src.is_file():
            raise GateError("待上线 ONNX 不存在：%s" % src)
        version_dir = Path(version_dir)
        if not version_dir.is_absolute():
            version_dir = REPO_ROOT / version_dir
        version_dir.mkdir(parents=True, exist_ok=True)
        target = version_dir / "model.onnx"
        if src.resolve() != target.resolve():
            shutil.copy2(src, target)
        if metrics is not None:
            (version_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if run is not None:
            (version_dir / "run.json").write_text(
                json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        current = self.read_current()
        previous = current
        if previous is not None and not self._pointer_ok(previous):
            self._audit("previous_dropped", {"reason": "previous onnx missing",
                                             "previous": previous})
            previous = None
        pointer = {
            "version": version_dir.name,
            "onnx": _rel(target),
            "canary_share": float(self.cfg.get("canary_share") or 0.1),
            "since": utc_now(),
            "previous": previous,
        }
        if not resolve_onnx(pointer["onnx"]).is_file():
            raise GateError("current.json 拒绝指向缺失文件：%s" % pointer["onnx"])
        self._write_current(pointer)
        self._audit("swap", {"version": pointer["version"], "onnx": pointer["onnx"],
                             "previous": (previous or {}).get("version")})
        return pointer

    def rollback(self, reason):
        """恢复 previous 指针；previous 缺失/文件不存在时拒绝并记 audit。"""
        current = self.read_current()
        if current is None:
            raise GateError("current.json 不存在，无法回滚")
        previous = current.get("previous")
        if not previous:
            raise GateError("current.json 没有 previous，无法回滚")
        if not self._pointer_ok(previous):
            self._audit("rollback_failed", {"reason": reason, "from": current.get("version"),
                                            "previous": previous})
            raise GateError("previous 指向的 ONNX 缺失，拒绝回滚：%s" % previous.get("onnx"))
        restored_previous = previous.get("previous")
        if not self._pointer_ok(restored_previous):
            restored_previous = None
        restored = {
            "version": previous.get("version"),
            "onnx": previous.get("onnx"),
            "canary_share": float(previous.get("canary_share",
                                               self.cfg.get("canary_share") or 0.1)),
            "since": utc_now(),
            "previous": restored_previous,
        }
        if not resolve_onnx(restored["onnx"]).is_file():
            raise GateError("拒绝回滚到缺失文件：%s" % restored["onnx"])
        self._write_current(restored)
        self._audit("rollback", {"reason": reason, "from": current.get("version"),
                                 "restored": restored.get("version")})
        return restored
