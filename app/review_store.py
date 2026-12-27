"""app.review_store - 人工审核落库 + 原型记忆（SQLite，stdlib，零新依赖）。

存什么
------
- ``review.db``（WAL）：``schema_version`` / ``review_records`` / ``review_embeddings`` /
  ``review_clip_embeddings``
- ``images/<sha1>.jpg``：上传原图（**含用户数据，绝不入 git**）
- ``prototypes.npz``：人工已确认样本的画像（分类头前池化特征）最近邻索引，落库后重建
- ``prototypes_clip.npz``：同一批样本的 **CLIP 图像向量**（512 维），供 ``/classify`` 的
  CLIP kNN 通道（D-45）热加载，使人工修正同时作用在两条检索通道上（D-49）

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

SCHEMA_VERSION = "1.2.0"          # 1.2.0：新增 review_clip_embeddings 表（D-49，幂等建表）
                                  # 1.1.0：新增 detections / human_decision 列（幂等迁移）
DEFAULT_REVIEW_DIR = "artifacts/review"
EMBED_DTYPE = np.float16
CLIP_EMBED_DIM = 512              # D-49：CLIP ViT-B/32 图像向量宽度

# 契约 v2 的导出/统计口径（写进 stats.definitions，避免口径漂移）
DEFINITIONS = {
    "defer_rate": "触发模型弃权的记录 / 全部记录（decision ∈ {accept_memory, unknown}）。",
    "memory_hit_rate": "记忆命中（accept_memory）/ 触发弃权。",
    "recovered_accuracy": "已确认弃权样本中，原型记忆命中且结论与人工一致的比例"
                          "（记忆自动恢复的准确率；无已确认弃权样本时为 null）。",
    "by_coarse4": "{recyclable,hazardous,kitchen,residual} 各自：model=模型预测数，human=人工确认数。",
    "by_fine": "12 细类各自：model=模型细类预测数，human=人工确认数（0 填充）。",
}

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
    human_decision TEXT,
    detections TEXT,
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
CREATE TABLE IF NOT EXISTS review_clip_embeddings (
    sha1 TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL,
    views TEXT,
    emb BLOB NOT NULL,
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


def _code_of(category_id) -> str | None:
    """内部索引 0..3 -> 契约 v2 的大类 code（不依赖 taxonomy4 也可用）。"""
    if category_id is None:
        return None
    try:
        from app.taxonomy4 import coarse4_code
        return coarse4_code(int(category_id))
    except Exception:                                               # noqa: BLE001
        keys = ("recyclable", "hazardous", "kitchen", "residual")
        i = int(category_id)
        return keys[i] if 0 <= i < 4 else None


def _fine_of(value) -> str | None:
    """历史 predicted_fine 兼容：数字索引 -> 细类 code；已是字符串则原样返回。"""
    if value is None:
        return None
    s = str(value)
    if s.isdigit():
        try:
            from app.taxonomy4 import fine_codes
            codes = fine_codes()
            i = int(s)
            return codes[i] if 0 <= i < len(codes) else s
        except Exception:                                           # noqa: BLE001
            return s
    return s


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
        self.clip_proto_path = self.root / "prototypes_clip.npz"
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

    _MIGRATIONS = (("human_decision", "TEXT"), ("detections", "TEXT"))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate(conn)
            row = conn.execute("SELECT version FROM schema_version ORDER BY applied_at DESC LIMIT 1"
                               ).fetchone()
            if row is None or row["version"] != SCHEMA_VERSION:
                conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                             (SCHEMA_VERSION, _now()))

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """旧库幂等升级：缺列则 ADD COLUMN（SQLite 不支持 IF NOT EXISTS，先查 pragma）。"""
        have = {r["name"] for r in conn.execute("PRAGMA table_info(review_records)")}
        for name, decl in self._MIGRATIONS:
            if name not in have:
                conn.execute("ALTER TABLE review_records ADD COLUMN " + name + " " + decl)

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
                              model_run_id: str | None = None, image_ext: str = "jpg",
                              clip_embedding=None, clip_views=None) -> str:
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
            if clip_embedding is not None:
                self._store_clip_embedding(conn, sha1, clip_embedding, clip_views)
        return action

    def _store_embedding(self, conn: sqlite3.Connection, sha1: str, embedding, run_id) -> None:
        arr = np.asarray(embedding, dtype=EMBED_DTYPE).reshape(-1)
        conn.execute(
            "INSERT INTO review_embeddings (sha1, dim, dtype, emb, model_run_id, created_at)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT(sha1) DO UPDATE SET dim=excluded.dim,"
            " dtype=excluded.dtype, emb=excluded.emb, model_run_id=excluded.model_run_id",
            (sha1, int(arr.shape[0]), "float16", arr.tobytes(), run_id, _now()))

    def _store_clip_embedding(self, conn: sqlite3.Connection, sha1: str, embedding,
                              views=None) -> None:
        """D-49：CLIP 图像向量（512 维）落库，供人工确认后并入 CLIP kNN 证据库。"""
        arr = np.asarray(embedding, dtype=EMBED_DTYPE).reshape(-1)
        conn.execute(
            "INSERT INTO review_clip_embeddings (sha1, dim, dtype, views, emb, created_at)"
            " VALUES (?,?,?,?,?,?) ON CONFLICT(sha1) DO UPDATE SET dim=excluded.dim,"
            " dtype=excluded.dtype, views=excluded.views, emb=excluded.emb",
            (sha1, int(arr.shape[0]), "float16", views or "",
             arr.tobytes(), _now()))

    def submit_review(self, sha1: str, human_category: int, human_fine: str | None = None,
                      note: str | None = None, reviewer: str | None = None,
                      detections=None, decision: str | None = None) -> dict:
        """人工确认落库（幂等：同一 sha1 覆盖为最新结论）。

        返回契约 v2 字段：{action, sha1, status, record_id, created, prototypes_rebuilt,
        n_prototypes}。created=False 表示同一 sha1 的**更新**（而非新建），record_id 即 sha1
        （review_records 的主键，稳定且可回查）。
        """
        if not (0 <= int(human_category) <= 3):
            raise ReviewStoreError(f"human_category 必须是 0..3，得到 {human_category!r}")
        det_json = None
        if detections is not None:
            try:
                det_json = json.dumps(detections, ensure_ascii=False)
            except Exception as exc:                                # noqa: BLE001
                raise ReviewStoreError(f"detections 无法序列化：{exc}") from exc
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT sha1, status FROM review_records WHERE sha1=?",
                               (sha1,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO review_records (sha1, decision, human_category, human_fine,"
                    " human_decision, detections, note, reviewer, status, schema_version,"
                    " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sha1, "unknown", int(human_category), human_fine, decision, det_json, note,
                     reviewer, "reviewed", SCHEMA_VERSION, _now(), _now()))
                action = "inserted"
            else:
                conn.execute(
                    "UPDATE review_records SET human_category=?, human_fine=?, human_decision=?,"
                    " detections=COALESCE(?, detections), note=?, reviewer=?,"
                    " status='reviewed', updated_at=? WHERE sha1=?",
                    (int(human_category), human_fine, decision, det_json, note, reviewer,
                     _now(), sha1))
                action = "updated"
        proto = self.rebuild_prototypes()
        return {"action": action, "sha1": sha1, "status": "reviewed", "record_id": sha1,
                "created": action == "inserted", "prototypes_rebuilt": True,
                "n_prototypes": int(proto.get("n_prototypes", 0)),
                "n_clip_prototypes": int(proto.get("n_clip_prototypes", 0))}

    def get(self, sha1: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM review_records WHERE sha1=?", (sha1,)).fetchone()
        return dict(row) if row else None

    @staticmethod
    def normalize_status(status: str | None) -> str | None:
        """契约 v2 用 confirmed，历史接口用 reviewed（同义）。"""
        if status in (None, ""):
            return None
        s = str(status).strip().lower()
        if s == "confirmed":
            return "reviewed"
        if s == "pending":
            return "pending"
        if s in ("reviewed", "all"):
            return None if s == "all" else "reviewed"
        raise ReviewStoreError(f"status 必须是 pending|confirmed|reviewed|all，得到 {status!r}")

    def queue(self, status: str | None = None, limit: int = 50) -> list:
        return self.queue_filtered(status=status, limit=limit, category=None)

    @staticmethod
    def normalize_category(category: str | None):
        """有效类别筛选：human 优先，否则 model；未识别 = 两者皆空。"""
        if category in (None, "", "all"):
            return None
        s = str(category).strip().lower()
        if s in ("unknown", "unrecognized", "none"):
            return "unknown"
        codes = {"recyclable": 0, "hazardous": 1, "kitchen": 2, "residual": 3}
        if s in codes:
            return codes[s]
        if s in ("可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"):
            return {"可回收物": 0, "有害垃圾": 1, "厨余垃圾": 2, "其他垃圾": 3}[s]
        if s.isdigit() and 0 <= int(s) <= 3:
            return int(s)
        raise ReviewStoreError(
            f"category 必须是 recyclable|hazardous|kitchen|residual|unknown|all，得到 {category!r}")

    def queue_filtered(self, status: str | None = None, limit: int = 50,
                       category: str | None = None) -> list:
        sql = "SELECT * FROM review_records"
        args: list = []
        st = self.normalize_status(status)
        if st:
            sql += " WHERE status=?"
            args.append(st)
        cat = self.normalize_category(category)
        if cat is not None:
            sql += (" AND " if st else " WHERE ")
            if cat == "unknown":
                sql += "COALESCE(human_category, predicted_category) IS NULL"
            else:
                sql += "COALESCE(human_category, predicted_category)=?"
                args.append(int(cat))
        sql += " ORDER BY updated_at DESC LIMIT ?"
        args.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def queue_total(self, status: str | None = None, category: str | None = None) -> int:
        st = self.normalize_status(status)
        sql = "SELECT COUNT(*) c FROM review_records"
        args: list = []
        where: list[str] = []
        if st:
            where.append("status=?")
            args.append(st)
        cat = self.normalize_category(category)
        if cat is not None:
            if cat == "unknown":
                where.append("COALESCE(human_category, predicted_category) IS NULL")
            else:
                where.append("COALESCE(human_category, predicted_category)=?")
                args.append(int(cat))
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._connect() as conn:
            return int(conn.execute(sql, args).fetchone()["c"])

    def queue_category_counts(self, status: str | None = None) -> dict:
        """当前 status 下，各有效类别的数量（供审核台筛选下拉展示）。"""
        st = self.normalize_status(status)
        sql = ("SELECT COALESCE(human_category, predicted_category) AS c, COUNT(*) AS n "
               "FROM review_records")
        args: list = []
        if st:
            sql += " WHERE status=?"
            args.append(st)
        sql += " GROUP BY COALESCE(human_category, predicted_category)"
        keys = {0: "recyclable", 1: "hazardous", 2: "kitchen", 3: "residual"}
        out = {"all": 0, "recyclable": 0, "hazardous": 0, "kitchen": 0, "residual": 0, "unknown": 0}
        with self._connect() as conn:
            for row in conn.execute(sql, args).fetchall():
                n = int(row["n"])
                c = row["c"]
                key = "unknown" if c is None else keys.get(int(c), "unknown")
                out[key] += n
                out["all"] += n
        return out

    # ---------------- 纠正回流导出（再训练输入） ----------------
    def export_records(self, status: str = "reviewed") -> list:
        """已确认纠正记录（契约 v2 的 /review/export 数据源）。"""
        out = []
        for r in self.queue(status=status, limit=10 ** 9):
            if r.get("human_category") is None:
                continue
            dets = None
            if r.get("detections"):
                try:
                    dets = json.loads(r["detections"])
                except Exception:                                   # noqa: BLE001
                    dets = None
            path = self.image_path(r["sha1"])
            model_code = (_code_of(r.get("predicted_category"))
                          if r.get("predicted_category") is not None else None)
            human_code = _code_of(r["human_category"])
            out.append({
                "sha1": r["sha1"],
                "image": (str(path) if path else None),
                "image_exists": bool(path and path.is_file()),
                "human_coarse4": human_code,
                "human_coarse4_id": int(r["human_category"]),
                "human_fine": r.get("human_fine"),
                "human_decision": r.get("human_decision"),
                "reviewer": r.get("reviewer"),
                "note": r.get("note"),
                "model": {"coarse4": model_code,
                          "coarse4_id": r.get("predicted_category"),
                          "fine": r.get("predicted_fine"),
                          "conf4": r.get("conf4"), "entropy4": r.get("entropy4"),
                          "decision": r.get("decision"),
                          "run_id": r.get("model_run_id")},
                "memory": {"hit": r.get("decision") == "accept_memory",
                           "category": r.get("memory_category"), "cos": r.get("memory_cos")},
                "detections": dets,
                "corrected": bool(r.get("predicted_category") is not None
                                  and r["predicted_category"] != r["human_category"]),
                "created_at": r.get("created_at"), "updated_at": r.get("updated_at"),
                "schema_version": r.get("schema_version"),
            })
        return out

    def export_jsonl(self, status: str = "reviewed") -> str:
        """JSONL（每行一条，UTF-8，末尾换行）；空集合返回 ""。"""
        lines = [json.dumps(rec, ensure_ascii=False) for rec in self.export_records(status)]
        return ("\n".join(lines) + "\n") if lines else ""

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

    def reviewed_clip_embeddings(self, dim: int | None = None) -> tuple:
        """D-49：返回 (emb float32 (N,d), labels int64 (N,), sha1 list)。

        只收 ``status='reviewed'`` 且有人工结论的记录。``dim=None`` 时取**众数宽度**：
        换过 CLIP 骨干后旧向量必须整体失效，绝不能把两个空间的向量混进同一个库；
        ``dim=d`` 时只取宽度恰为 d 的行。返回的向量**未归一化**（原样浮点）。
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT c.sha1 AS sha1, c.emb AS emb, c.dim AS dim, r.human_category AS cat"
                " FROM review_clip_embeddings c"
                " JOIN review_records r ON r.sha1 = c.sha1"
                " WHERE r.status='reviewed' AND r.human_category IS NOT NULL"
                " ORDER BY c.sha1").fetchall()
        if not rows:
            want = CLIP_EMBED_DIM if dim is None else int(dim)
            return (np.zeros((0, want), dtype=np.float32),
                    np.zeros(0, dtype=np.int64), [])
        if dim is None:
            from collections import Counter
            want = Counter(int(r["dim"]) for r in rows).most_common(1)[0][0]
        else:
            want = int(dim)
        embs, labels, sha1s = [], [], []
        for r in rows:
            if int(r["dim"]) != want:
                continue
            embs.append(np.frombuffer(r["emb"], dtype=EMBED_DTYPE).astype(np.float32))
            labels.append(int(r["cat"]))
            sha1s.append(r["sha1"])
        if not embs:
            return (np.zeros((0, want), dtype=np.float32),
                    np.zeros(0, dtype=np.int64), [])
        return np.stack(embs), np.array(labels, dtype=np.int64), sha1s

    def rebuild_prototypes(self) -> dict:
        """重建 ``prototypes.npz`` 与 ``prototypes_clip.npz``（L2 归一化后存储）并热加载。"""
        emb, labels, sha1s, fines = self.reviewed_embeddings()
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        normed = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0)
        tmp = self.proto_path.parent / "prototypes.tmp.npz"   # 必须以 .npz 结尾（numpy 约定）
        np.savez_compressed(tmp, emb=normed.astype(np.float32), labels=labels,
                            sha1=np.array(sha1s, dtype=object),
                            fine=np.array(fines, dtype=object), dim=self.embed_dim)
        tmp.replace(self.proto_path)
        n_clip = self._write_clip_prototypes()
        with self._lock:
            self._proto = None
            self._proto_mtime = None
        self._load_prototypes()
        return {"n_prototypes": int(len(labels)), "n_clip_prototypes": int(n_clip)}

    def _write_clip_prototypes(self) -> int:
        """D-49：重建 ``prototypes_clip.npz``（CLIP 512 维画像，L2 归一化）。

        与 ``prototypes.npz``（CNN 1536 维）并列，供 ``/classify`` 的 CLIP kNN 通道热加载。
        一条 CLIP 向量都没有时**删除**旧文件：宁可退回训练库，也不能用过期向量投票。
        返回写入的向量数。
        """
        emb, labels, _sha1s = self.reviewed_clip_embeddings()
        path = self.clip_proto_path
        if emb.shape[0] == 0:
            if path.is_file():
                path.unlink()
            return 0
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        normed = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0)
        tmp = path.parent / "prototypes_clip.tmp.npz"
        np.savez_compressed(tmp, emb=normed.astype(np.float32), labels=labels,
                            dim=int(emb.shape[1]))
        tmp.replace(path)
        return int(emb.shape[0])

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
        """画像最近邻：返回 cos1/cos2（次近邻）等，供 D-17 margin 守卫；无原型返回 None。

        - cos 与 cos1 同值（历史字段保持兼容）；
        - cos2 = 次近邻余弦（一律参与，不区分是否同类别），原型库只有 1 条时为 None；
        - margin = cos1 - cos2（只有 1 条原型时为 None，调用方按旧口径处理）。
        """
        proto = self._load_prototypes()
        n_proto = int(proto["emb"].shape[0])
        if n_proto == 0:
            return None
        v = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if v.shape[0] != proto["emb"].shape[1]:
            return None
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n <= 0:
            return None
        sims = proto["emb"] @ (v / n)
        order = np.argsort(sims)[::-1]
        j = int(order[0])
        k = int(order[1]) if order.shape[0] > 1 else None
        cos1 = float(sims[j])
        cos2 = float(sims[k]) if k is not None else None
        return {"category": int(proto["labels"][j]), "cos": cos1, "cos1": cos1,
                "cos2": cos2, "margin": (None if cos2 is None else cos1 - cos2),
                "sha1": proto["sha1"][j], "fine": proto["fine"][j],
                "second_sha1": (proto["sha1"][k] if k is not None else None),
                "second_category": (int(proto["labels"][k]) if k is not None else None),
                "second_fine": (proto["fine"][k] if k is not None else None),
                "n_prototypes": n_proto}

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
            def_ok = conn.execute(
                "SELECT COUNT(*) n FROM review_records WHERE status='reviewed'"
                " AND decision='accept_memory' AND memory_category IS NOT NULL"
                " AND human_category IS NOT NULL AND memory_category = human_category").fetchone()
            def_conf = conn.execute(
                "SELECT COUNT(*) n FROM review_records WHERE status='reviewed'"
                " AND decision IN ('accept_memory','unknown')").fetchone()
            fine_human = conn.execute(
                "SELECT human_fine f, COUNT(*) n FROM review_records"
                " WHERE human_fine IS NOT NULL AND human_fine != '' GROUP BY human_fine").fetchall()
            fine_model = conn.execute(
                "SELECT predicted_fine f, COUNT(*) n FROM review_records"
                " WHERE predicted_fine IS NOT NULL GROUP BY predicted_fine").fetchall()
        n_reviewed_with_pred = correct_after + wrong
        n_mem_checked = int(mem["n"] or 0)
        n_mem_ok = int(mem["ok"] or 0)
        conf = [[0] * 4 for _ in range(4)]
        for r in pairs:
            conf[int(r["p"])][int(r["h"])] += int(r["n"])
        try:
            from app.taxonomy4 import COARSE4_CODES, fine_codes
            coarse_codes = list(COARSE4_CODES)
            all_fine = list(fine_codes())
        except Exception:                                           # noqa: BLE001
            coarse_codes = ["recyclable", "hazardous", "kitchen", "other"]
            all_fine = []
        by_coarse4: dict = {}
        pred_counts = {int(r["c"]): int(r["n"]) for r in by_pred}
        human_counts = {int(r["c"]): int(r["n"]) for r in by_cat}
        for i, code in enumerate(coarse_codes):
            by_coarse4[code] = {"model": int(pred_counts.get(i, 0)),
                                "human": int(human_counts.get(i, 0))}
        human_fine_counts: dict = {}
        for r in fine_human:
            human_fine_counts[str(r["f"])] = int(r["n"])
        model_fine_counts: dict = {}
        for r in fine_model:
            key = _fine_of(r["f"])
            if key is not None:
                model_fine_counts[key] = model_fine_counts.get(key, 0) + int(r["n"])
        by_fine = {}
        for code in all_fine:
            by_fine[code] = {"model": int(model_fine_counts.get(code, 0)),
                             "human": int(human_fine_counts.get(code, 0))}
        for key, n in sorted(human_fine_counts.items()):
            by_fine.setdefault(key, {"model": int(model_fine_counts.get(key, 0)), "human": 0})
            by_fine[key]["human"] = int(n)
        n_def_conf = int(def_conf["n"] or 0)
        n_def_ok = int(def_ok["n"] or 0)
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
            # 契约 v2 别名（UI 面板 5 直接读 confusion；行=模型预测，列=人工确认）
            "confusion": conf,
            "confusion_labels": ["recyclable", "hazardous", "kitchen", "residual"],
            "n_prototypes": int(self._load_prototypes()["emb"].shape[0]),
            # ---- 契约 v2 命名（与上面的历史字段同源，只是换个名字，公式一致） ----
            "n_total": int(total),
            "n_confirmed": int(reviewed),
            "defer_rate": round(deferred / total, 6) if total else None,
            "recovered_accuracy": (round(n_def_ok / n_def_conf, 6) if n_def_conf else None),
            "n_deferred_confirmed": n_def_conf,
            "by_coarse4": by_coarse4,
            "by_fine": by_fine,
            "definitions": dict(DEFINITIONS),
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
