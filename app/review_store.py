"""app.review_store - 人工审核落库 + 原型记忆（SQLite，stdlib，零新依赖）。

存什么
------
- ``review.db``（WAL）：``schema_version`` / ``review_records`` / ``review_embeddings``
- ``images/<sha1>.jpg``：上传原图（**含用户数据，绝不入 git**）
- ``prototypes.npz``：人工已确认样本的画像（分类头前池化特征）最近邻索引，落库后重建

闭环（docs\\30）
---------------
1. ``/classify`` 计算 embedding 与决策，原始图与 embedding 落库（状态 ``pending``）；
2. 模型弃权 → 前端展示「无法识别 · 待人工补充」；
3. 人工在审核台确认四大类（可选 12 细类 + 备注）→ ``/review`` 落库（``reviewed``）；
4. 重建 prototypes.npz 并**热加载**（下一次 ``/classify`` 立即生效，无需重启）。

幂等：同一 ``sha1`` 重复提交是**更新**而非插入（``action=updated``）。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1.0.0"
DEFAULT_REVIEW_DIR = "artifacts/review"
EMBED_DTYPE = np.float16

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version TEXT NOT NULL,
    applied_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_records (
    sha1 TEXT PRIMARY KEY,
    image_ext TEXT NOT NULL DEFAULT 'jpg',
    predicted_category INTEGER,
    predicted_fine INTEGER,
    conf4 REAL,
    entropy4 REAL,
    decision TEXT NOT NULL,
    topk TEXT,
    memory_category INTEGER,
    memory_cos REAL,
    human_category INTEGER,
    human_fine TEXT,
    note TEXT,
    reviewer TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    model_run_id TEXT,
    schema_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_embeddings (
    sha1 TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL,
    emb BLOB NOT NULL,
    model_run_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_status ON review_records(status);
CREATE INDEX IF NOT EXISTS idx_review_human ON review_records(human_category);
"""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha1_16(data: bytes) -> str:
    """与 data/prepare.py 同口径：sha1 前 16 位十六进制。"""
    return hashlib.sha1(data).hexdigest()[:16]


class ReviewStoreError(RuntimeError):
    """落库或查询失败（HTTP 500 由上层转 internal_error）。"""


class ReviewStore:
    """线程安全（每次操作独立连接 + WAL）的人工审核存储。"""

    def __init__(self, root: str | Path = DEFAULT_REVIEW_DIR, embed_dim: int = 1536) -> None:
        self.root = Path(root)
        self.embed_dim = int(embed_dim)
        self.db_path = self.root / "review.db"
        self.images_dir = self.root / "images"
        self.proto_path = self.root / "prototypes.npz"
        self._lock = threading.Lock()
        self._proto: dict | None = None
        self._proto_mtime: float | None = None
        self.root.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ---------------- 连接 ----------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            row = conn.execute("SELECT version FROM schema_version ORDER BY applied_at DESC LIMIT 1"
                               ).fetchone()
            if row is None or row["version"] != SCHEMA_VERSION:
                conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                             (SCHEMA_VERSION, _now()))

    # ---------------- 图片 ----------------
    def save_image(self, sha1: str, data: bytes, ext: str = "jpg") -> Path:
        path = self.images_dir / f"{sha1}.{ext}"
        if not path.is_file():
            path.write_bytes(data)
        return path

    def image_path(self, sha1: str) -> Path | None:
        for cand in sorted(self.images_dir.glob(f"{sha1}.*")):
            if cand.is_file():
                return cand
        return None

    # ---------------- 记录 ----------------
    def record_classification(self, sha1: str, *, decision: str, embedding=None,
                              predicted_category=None, predicted_fine=None, conf4=None,
                              entropy4=None, topk=None, memory_category=None, memory_cos=None,
                              model_run_id: str | None = None, image_ext: str = "jpg") -> str:
        """写入/更新一条 ``pending`` 记录（不覆盖人工已确认的结论）。返回 action。"""
        topk_json = json.dumps(topk, ensure_ascii=False) if topk is not None else None
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT status FROM review_records WHERE sha1=?",
                                    (sha1,)).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO review_records (sha1, image_ext, predicted_category, predicted_fine,"
                    " conf4, entropy4, decision, topk, memory_category, memory_cos, status,"
                    " model_run_id, schema_version, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sha1, image_ext, predicted_category, predicted_fine, conf4, entropy4, decision,
                     topk_json, memory_category, memory_cos, "pending", model_run_id,
                     SCHEMA_VERSION, _now(), _now()))
                action = "inserted"
            else:
                conn.execute(
                    "UPDATE review_records SET predicted_category=?, predicted_fine=?, conf4=?,"
                    " entropy4=?, decision=?, topk=?, memory_category=?, memory_cos=?,"
                    " model_run_id=?, updated_at=? WHERE sha1=?",
                    (predicted_category, predicted_fine, conf4, entropy4, decision, topk_json,
                     memory_category, memory_cos, model_run_id, _now(), sha1))
                action = "updated"
            if embedding is not None:
                self._store_embedding(conn, sha1, embedding, model_run_id)
        return action

    def _store_embedding(self, conn: sqlite3.Connection, sha1: str, embedding, run_id) -> None:
        arr = np.asarray(embedding, dtype=EMBED_DTYPE).reshape(-1)
        conn.execute(
            "INSERT INTO review_embeddings (sha1, dim, dtype, emb, model_run_id, created_at)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT(sha1) DO UPDATE SET dim=excluded.dim,"
            " dtype=excluded.dtype, emb=excluded.emb, model_run_id=excluded.model_run_id",
            (sha1, int(arr.shape[0]), "float16", arr.tobytes(), run_id, _now()))

    def submit_review(self, sha1: str, human_category: int, human_fine: str | None = None,
                      note: str | None = None, reviewer: str | None = None) -> dict:
        """人工确认落库（幂等：同一 sha1 覆盖为最新结论）。返回 {action, record}。"""
        if not (0 <= int(human_category) <= 3):
            raise ReviewStoreError(f"human_category 必须是 0..3，得到 {human_category!r}")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT sha1, status FROM review_records WHERE sha1=?",
                               (sha1,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO review_records (sha1, decision, human_category, human_fine, note,"
                    " reviewer, status, schema_version, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (sha1, "unknown", int(human_category), human_fine, note, reviewer,
                     "reviewed", SCHEMA_VERSION, _now(), _now()))
                action = "inserted"
            else:
                conn.execute(
                    "UPDATE review_records SET human_category=?, human_fine=?, note=?, reviewer=?,"
                    " status='reviewed', updated_at=? WHERE sha1=?",
                    (int(human_category), human_fine, note, reviewer, _now(), sha1))
                action = "updated"
        self.rebuild_prototypes()
        return {"action": action, "sha1": sha1, "status": "reviewed"}

    def get(self, sha1: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM review_records WHERE sha1=?", (sha1,)).fetchone()
        return dict(row) if row else None

    def queue(self, status: str | None = None, limit: int = 50) -> list:
        sql = "SELECT * FROM review_records"
        args: list = []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    # ---------------- 原型记忆 ----------------
    def reviewed_embeddings(self) -> tuple:
        """返回 (emb float32 (N,D), labels int64 (N,), sha1 list, fine list)。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT e.sha1 AS sha1, e.emb AS emb, e.dim AS dim, r.human_category AS cat,"
                " r.human_fine AS fine FROM review_embeddings e"
                " JOIN review_records r ON r.sha1 = e.sha1"
                " WHERE r.status='reviewed' AND r.human_category IS NOT NULL"
                " ORDER BY e.sha1").fetchall()
        embs, labels, sha1s, fines = [], [], [], []
        for r in rows:
            arr = np.frombuffer(r["emb"], dtype=EMBED_DTYPE).astype(np.float32)
            if arr.shape[0] != self.embed_dim:
                continue
            embs.append(arr)
            labels.append(int(r["cat"]))
            sha1s.append(r["sha1"])
            fines.append(r["fine"])
        if not embs:
            return (np.zeros((0, self.embed_dim), dtype=np.float32), np.zeros(0, dtype=np.int64),
                    [], [])
        return (np.stack(embs), np.array(labels, dtype=np.int64), sha1s, fines)

    def rebuild_prototypes(self) -> dict:
        """重建 ``prototypes.npz``（L2 归一化后存储）并立即热加载。"""
        emb, labels, sha1s, fines = self.reviewed_embeddings()
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        normed = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0)
        tmp = self.proto_path.parent / "prototypes.tmp.npz"   # 必须以 .npz 结尾（numpy 约定）
        np.savez_compressed(tmp, emb=normed.astype(np.float32), labels=labels,
                            sha1=np.array(sha1s, dtype=object),
                            fine=np.array(fines, dtype=object), dim=self.embed_dim)
        tmp.replace(self.proto_path)
        with self._lock:
            self._proto = None
            self._proto_mtime = None
        self._load_prototypes()
        return {"n_prototypes": int(len(labels))}

    def _load_prototypes(self) -> dict:
        if not self.proto_path.is_file():
            self._proto = {"emb": np.zeros((0, self.embed_dim), dtype=np.float32),
                           "labels": np.zeros(0, dtype=np.int64), "sha1": [], "fine": []}
            self._proto_mtime = None
            return self._proto
        mtime = self.proto_path.stat().st_mtime
        if self._proto is not None and self._proto_mtime == mtime:
            return self._proto
        with np.load(self.proto_path, allow_pickle=True) as z:
            self._proto = {"emb": z["emb"].astype(np.float32),
                           "labels": z["labels"].astype(np.int64),
                           "sha1": [str(s) for s in z["sha1"]],
                           "fine": [None if f is None else str(f) for f in z["fine"]]}
        self._proto_mtime = mtime
        return self._proto

    def memory_query(self, embedding) -> dict | None:
        """画像最近邻：返回 {category, cos, sha1, fine} 或 None（无原型时）。"""
        proto = self._load_prototypes()
        if proto["emb"].shape[0] == 0:
            return None
        v = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if v.shape[0] != proto["emb"].shape[1]:
            return None
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n <= 0:
            return None
        sims = proto["emb"] @ (v / n)
        j = int(np.argmax(sims))
        return {"category": int(proto["labels"][j]), "cos": float(sims[j]),
                "sha1": proto["sha1"][j], "fine": proto["fine"][j],
                "n_prototypes": int(proto["emb"].shape[0])}

    # ---------------- 统计 ----------------
    def stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) c FROM review_records").fetchone()["c"]
            pending = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE status='pending'").fetchone()["c"]
            reviewed = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE status='reviewed'").fetchone()["c"]
            deferred = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE decision IN ('accept_memory','unknown')"
            ).fetchone()["c"]
            mem_hit = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE decision='accept_memory'").fetchone()["c"]
            unresolved = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE decision='unknown'").fetchone()["c"]
            wrong = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE status='reviewed'"
                " AND predicted_category IS NOT NULL AND human_category IS NOT NULL"
                " AND predicted_category != human_category").fetchone()["c"]
            correct_after = conn.execute(
                "SELECT COUNT(*) c FROM review_records WHERE status='reviewed'"
                " AND human_category IS NOT NULL AND (predicted_category IS NULL"
                " OR predicted_category = human_category)").fetchone()["c"]
            by_cat = conn.execute(
                "SELECT human_category c, COUNT(*) n FROM review_records"
                " WHERE human_category IS NOT NULL GROUP BY human_category").fetchall()
            by_pred = conn.execute(
                "SELECT predicted_category c, COUNT(*) n FROM review_records"
                " WHERE predicted_category IS NOT NULL GROUP BY predicted_category").fetchall()
            pairs = conn.execute(
                "SELECT predicted_category p, human_category h, COUNT(*) n FROM review_records"
                " WHERE status='reviewed' AND predicted_category IS NOT NULL"
                " AND human_category IS NOT NULL GROUP BY p, h").fetchall()
            mem = conn.execute(
                "SELECT COUNT(*) n, SUM(CASE WHEN memory_category = human_category THEN 1 ELSE 0 END)"
                " ok FROM review_records WHERE status='reviewed' AND memory_category IS NOT NULL"
                " AND human_category IS NOT NULL").fetchone()
        n_reviewed_with_pred = correct_after + wrong
        n_mem_checked = int(mem["n"] or 0)
        n_mem_ok = int(mem["ok"] or 0)
        conf = [[0] * 4 for _ in range(4)]
        for r in pairs:
            conf[int(r["p"])][int(r["h"])] += int(r["n"])
        return {
            "schema_version": SCHEMA_VERSION,
            "n_records": int(total), "n_pending": int(pending), "n_reviewed": int(reviewed),
            "n_deferred": int(deferred),
            "n_unresolved": int(unresolved),
            "review_trigger_rate": round(deferred / total, 6) if total else None,
            "memory_hit_rate": round(mem_hit / deferred, 6) if deferred else None,
            "n_model_wrong_reviewed": int(wrong),
            "n_corrected_by_human": int(wrong),
            # 人工结论与模型预测一致的比例（1 - 改判率）；弃权样本上该值越低说明模型越需要人
            "human_agreement_rate": (round(correct_after / n_reviewed_with_pred, 6)
                                     if n_reviewed_with_pred else None),
            "correction_rate": (round(wrong / n_reviewed_with_pred, 6)
                                if n_reviewed_with_pred else None),
            # 原型记忆给出的建议与人工结论一致的比例（记忆质量）
            "memory_suggestion_accuracy": (round(n_mem_ok / n_mem_checked, 6)
                                           if n_mem_checked else None),
            "n_memory_suggestions_checked": n_mem_checked,
            "human_label_distribution": {str(r["c"]): int(r["n"]) for r in by_cat},
            "model_prediction_distribution": {str(r["c"]): int(r["n"]) for r in by_pred},
            # 行 = 模型预测，列 = 人工确认（人工审核后的真实情况），仅统计已复核记录
            "confusion_predicted_by_human": conf,
            "n_prototypes": int(self._load_prototypes()["emb"].shape[0]),
            "note": "review_trigger_rate = 触发模型弃权的记录 / 全部记录；memory_hit_rate ="
                    " 记忆命中（accept_memory）/ 触发弃权；human_agreement_rate = 人工确认后"
                    "与模型预测一致的比例（越低说明越需要人）；correction_rate = 1 - 上者；"
                    "人工确认后系统答案以人工标签为准（人工即真值）。",
        }

    def reset(self) -> None:
        """仅测试用：清空记录与原型。"""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM review_records")
            conn.execute("DELETE FROM review_embeddings")
        if self.proto_path.is_file():
            self.proto_path.unlink()
        self._proto = None
        self._proto_mtime = None
