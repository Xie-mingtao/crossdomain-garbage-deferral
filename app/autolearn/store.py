"""app.autolearn.store - D1 候选池 / 新类登记 / 检索与下载资产审计（SQLite，WAL，stdlib）。

四张表（artifacts/autolearn/autolearn.db，WAL 模式）
--------------------------------------------------
- candidates：触发事件候选池。status in {pending, accepted, rejected}；
  triggers 为逗号分隔的触发信号（unknown/escalated/tta_inconsistent/slow/
  human_corrected/new_class），便于 LIKE 审计与统计。
- new_classes：新类登记（名称、累计接受数、首次出现、关键词、最近一次检索时间）。
- fetch_log：每一次「通道 x 关键词」检索的审计（失败也落一行，error 非空）。
- assets：D3 授权下载图片的逐条元数据（channel/source_url/license/author/query/
  created_at），产品负责人 2026-10-29 授权 Openverse / Wikimedia Commons 的 CC 图像
  入库后要求「元数据可查询」，故在最小三表之外额外提供本表。

护栏（产品要求「无人工确认」，但绝不等于「无校验」；docs/52 §2-§3）
------------------------------------------------------------------
1. 只有 app.autolearn.labeling 双模型共识通过的样本才允许 status='accepted'；
   任何未验证的预测绝不写成 ground truth（pending 行的 auto_label 为 NULL）。
2. human_corrected（审核台人工确认）是唯一可以直接采信为标签的来源，
   其 label_source = human，且可以覆盖先前的 pending/rejected 结论。
3. slow（耗时 > 3x 滚动 p50）只是采集触发，不是标签来源；见
   tools/autolearn_collect.py：slow 事件入库后仍是 pending、auto_label 为 NULL。
4. accepted 粘滞：后续 pending/rejected 写入不会把已接受的样本降级；只有新的
   accepted（人工修正或再次共识通过）才能改写标签字段。

所有时间戳统一 UTC ISO8601（YYYY-MM-DDTHH:MM:SSZ），与 app.review_store 同口径。
"""

from __future__ import annotations

import array
import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "DEFAULT_DB_PATH", "DEFAULT_RAW_DIR", "STATUSES", "TRIGGERS",
    "AutoLearnStore", "sha1_hex", "sha1_file", "utc_now",
    "pack_vector", "unpack_vector",
]

DEFAULT_DB_PATH = "artifacts/autolearn/autolearn.db"
DEFAULT_RAW_DIR = "artifacts/autolearn/raw"

STATUSES = ("pending", "accepted", "rejected")
# 触发信号：前 5 个来自 D1 事件流；new_class 来自 D3 每日新类检索。
TRIGGERS = ("unknown", "escalated", "tta_inconsistent", "slow", "human_corrected",
            "new_class")

_SHA1_HEX_LEN = 16          # 与 data/prepare.py、app/review_store.py 同口径（sha1 前 16 位）

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    sha1 TEXT PRIMARY KEY,
    image_path TEXT NOT NULL,
    triggers TEXT NOT NULL DEFAULT '',
    auto_label TEXT,
    label_source TEXT,
    source TEXT,
    consensus REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status);
CREATE INDEX IF NOT EXISTS idx_candidates_source ON candidates(source);
CREATE INDEX IF NOT EXISTS idx_candidates_created ON candidates(created_at);

CREATE TABLE IF NOT EXISTS new_classes (
    name TEXT PRIMARY KEY,
    n INTEGER NOT NULL DEFAULT 0,
    first_seen TEXT,
    keywords TEXT,
    last_fetch TEXT,
    coarse TEXT
);

CREATE TABLE IF NOT EXISTS fetch_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    query TEXT,
    n_new INTEGER NOT NULL DEFAULT 0,
    n_rejected INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_fetch_channel ON fetch_log(channel);
CREATE INDEX IF NOT EXISTS idx_fetch_created ON fetch_log(created_at);

CREATE TABLE IF NOT EXISTS assets (
    sha1 TEXT PRIMARY KEY,
    image_path TEXT NOT NULL,
    channel TEXT NOT NULL,
    source_url TEXT,
    license TEXT,
    author TEXT,
    query TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_channel ON assets(channel);
CREATE INDEX IF NOT EXISTS idx_assets_license ON assets(license);
CREATE INDEX IF NOT EXISTS idx_assets_created ON assets(created_at);

CREATE TABLE IF NOT EXISTS class_embeddings (
    sha1 TEXT PRIMARY KEY,
    class_name TEXT NOT NULL,
    dim INTEGER NOT NULL DEFAULT 0,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_class_embeddings_class
    ON class_embeddings(class_name);
"""


def utc_now() -> str:
    """UTC ISO8601（秒级），全库统一时间口径。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pack_vector(vector) -> tuple:
    """float 向量 -> (dim, BLOB)；Path B 的嵌入簇参考用（stdlib array，无 numpy 依赖）。"""
    values = [float(x) for x in (vector or ())]
    return len(values), array.array("f", values).tobytes()


def unpack_vector(blob) -> list:
    """BLOB -> list[float]（坏数据返回空列表，绝不抛）。"""
    try:
        arr = array.array("f")
        arr.frombytes(bytes(blob or b""))
        return arr.tolist()
    except Exception:                                           # noqa: BLE001
        return []


def sha1_hex(data: bytes, n: int = _SHA1_HEX_LEN) -> str:
    """与 data/prepare.py 同口径：sha1 十六进制前 n 位（默认 16，可直接与 splits 对齐）。"""
    return hashlib.sha1(data).hexdigest()[: int(n)]


def sha1_file(path: str | Path, n: int = _SHA1_HEX_LEN) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[: int(n)]


def _normalize_triggers(triggers) -> list:
    """去重 + 规范顺序（未知信号立即报错，避免脏数据污染 triggers 审计列）。"""
    if triggers is None:
        return []
    if isinstance(triggers, str):
        triggers = [t for t in triggers.replace(";", ",").split(",")]
    seen = []
    for raw in triggers:
        t = str(raw or "").strip()
        if not t:
            continue
        if t not in TRIGGERS:
            raise ValueError("未知触发信号 %r（合法值：%s）" % (t, ", ".join(TRIGGERS)))
        if t not in seen:
            seen.append(t)
    return sorted(seen, key=TRIGGERS.index)


class AutoLearnStore:
    """自动学习数据侧存储（每次操作独立连接 + WAL，线程安全）。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH, *,
                 raw_dir: str | Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_dir = Path(raw_dir) if raw_dir else self.db_path.parent / "raw"
        self._lock = threading.Lock()
        self._init_db()

    # ---------------------------------------------------------------- 基础
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA)
                # 向后兼容迁移：旧库的 new_classes 没有 coarse 列（Path B 共识映射）
                cols = {str(r[1]) for r in conn.execute(
                    "PRAGMA table_info(new_classes)").fetchall()}
                if "coarse" not in cols:
                    conn.execute("ALTER TABLE new_classes ADD COLUMN coarse TEXT")
                conn.commit()
            finally:
                conn.close()

    def _exec(self, sql: str, params=()) -> dict:
        """执行写语句；关闭连接前取回 lastrowid/rowcount（Cursor 关闭后属性不可依赖）。"""
        conn = self._connect()
        try:
            cur = conn.execute(sql, params)
            conn.commit()
            return {"lastrowid": cur.lastrowid, "rowcount": cur.rowcount}
        finally:
            conn.close()

    def _query(self, sql: str, params=()) -> list:
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    # ---------------------------------------------------------------- 候选池
    @staticmethod
    def _candidate_dict(row: dict) -> dict:
        d = dict(row)
        d["triggers"] = [t for t in str(d.get("triggers") or "").split(",") if t]
        return d

    def add_candidate(self, sha1: str, image_path: str | Path, *, triggers=(),
                      auto_label: str | None = None, label_source: str | None = None,
                      source: str | None = None, consensus: float | None = None,
                      status: str = "pending", created_at: str | None = None) -> dict:
        """插入或合并一个候选样本（sha1 主键幂等）。

        返回 {"sha1", "action", "status", "triggers", "inserted"}，其中 action 为
        inserted / updated（触发信号或标签被合并更新）/ duplicate。

        - 已存在时合并触发信号（union），不会丢审计信息；
        - 新写入 accepted 覆盖标签并把状态升级为 accepted（人工修正/共识通过）；
        - 已 accepted 的行不会被后续 pending/rejected 降级（accepted 粘滞）。
        """
        sha1 = str(sha1 or "").strip()
        if not sha1:
            raise ValueError("sha1 不能为空")
        if status not in STATUSES:
            raise ValueError("非法 status %r（合法值：%s）" % (status, ", ".join(STATUSES)))
        merged = _normalize_triggers(triggers)
        now = created_at or utc_now()
        path = str(image_path)
        conn = self._connect()
        try:
            cur = conn.execute("SELECT * FROM candidates WHERE sha1=?", (sha1,)).fetchone()
            if cur is None:
                conn.execute(
                    "INSERT INTO candidates (sha1, image_path, triggers, auto_label,"
                    " label_source, source, consensus, status, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (sha1, path, ",".join(merged), auto_label, label_source, source,
                     None if consensus is None else float(consensus), status, now))
                conn.commit()
                return {"sha1": sha1, "action": "inserted", "status": status,
                        "triggers": merged, "inserted": True}
            old = self._candidate_dict(dict(cur))
            old_triggers = list(old["triggers"])
            merged = _normalize_triggers(old_triggers + merged)
            old_status = str(old["status"])
            new_status = old_status
            fields = {"auto_label": old["auto_label"], "label_source": old["label_source"],
                      "source": old["source"], "consensus": old["consensus"]}
            if status == "accepted":
                new_status = "accepted"
                if auto_label is not None:
                    fields["auto_label"] = auto_label
                if label_source is not None:
                    fields["label_source"] = label_source
                if source is not None:
                    fields["source"] = source
                if consensus is not None:
                    fields["consensus"] = float(consensus)
            elif old_status == "accepted":
                # accepted 粘滞：只合并触发信号，不降级、不改标签
                pass
            else:
                new_status = status
                if auto_label is not None:
                    fields["auto_label"] = auto_label
                if label_source is not None:
                    fields["label_source"] = label_source
                if source is not None and old_status == "pending":
                    fields["source"] = source
                if consensus is not None:
                    fields["consensus"] = float(consensus)
            changed = (merged != old_triggers or new_status != old_status
                       or fields["auto_label"] != old["auto_label"]
                       or fields["label_source"] != old["label_source"]
                       or fields["consensus"] != old["consensus"])
            conn.execute(
                "UPDATE candidates SET triggers=?, auto_label=?, label_source=?, source=?,"
                " consensus=?, status=? WHERE sha1=?",
                (",".join(merged), fields["auto_label"], fields["label_source"],
                 fields["source"], fields["consensus"], new_status, sha1))
            conn.commit()
            return {"sha1": sha1, "action": "updated" if changed else "duplicate",
                    "status": new_status, "triggers": merged, "inserted": False}
        finally:
            conn.close()

    def get_candidate(self, sha1: str) -> dict | None:
        rows = self._query("SELECT * FROM candidates WHERE sha1=?", (str(sha1),))
        return self._candidate_dict(rows[0]) if rows else None

    def list_candidates(self, status: str | None = None, limit: int = 100,
                        offset: int = 0, source: str | None = None) -> list:
        """按状态/来源列出候选（status=None 或 all 表示不过滤）。"""
        sql = "SELECT * FROM candidates"
        where, params = [], []
        if status not in (None, "all"):
            if status not in STATUSES:
                raise ValueError("非法 status %r" % (status,))
            where.append("status=?")
            params.append(status)
        if source:
            where.append("source=?")
            params.append(str(source))
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC, sha1 ASC LIMIT ? OFFSET ?"
        params.extend([max(0, int(limit)), max(0, int(offset))])
        return [self._candidate_dict(r) for r in self._query(sql, params)]

    def count_candidates(self, status: str | None = None) -> int:
        if status in (None, "all"):
            rows = self._query("SELECT COUNT(*) AS n FROM candidates")
        else:
            if status not in STATUSES:
                raise ValueError("非法 status %r" % (status,))
            rows = self._query("SELECT COUNT(*) AS n FROM candidates WHERE status=?",
                               (status,))
        return int(rows[0]["n"])

    # ---------------------------------------------------------------- 新类登记
    def upsert_new_class(self, name: str, *, keywords=None, n_delta: int = 0,
                         first_seen: str | None = None,
                         last_fetch: str | None = None,
                         coarse: str | None = None) -> dict:
        """登记/更新新类。n 为累计「共识接受」样本数（n_delta 递增，不清零）。

        coarse：Path B（或 Path A 已接受图）给出的**共识大类映射**（如 灯管 -> hazardous）；
        新类行保留这份映射供审计/后续人工复核，不参与 taxonomy 判定。
        """
        name = str(name or "").strip()
        if not name:
            raise ValueError("新类名称不能为空")
        now = utc_now()
        kw = None
        if keywords is not None:
            if isinstance(keywords, str):
                kw = keywords
            else:
                kw = ",".join(str(k).strip() for k in keywords if str(k).strip())
        coarse = None if coarse is None else (str(coarse).strip() or None)
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM new_classes WHERE name=?", (name,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO new_classes (name, n, first_seen, keywords, last_fetch,"
                    " coarse) VALUES (?, ?, ?, ?, ?, ?)",
                    (name, max(0, int(n_delta)), first_seen or now, kw,
                     last_fetch or now, coarse))
            else:
                n = max(0, int(row["n"]) + int(n_delta))
                old_coarse = row["coarse"] if "coarse" in row.keys() else None
                conn.execute(
                    "UPDATE new_classes SET n=?, keywords=?, last_fetch=?, coarse=?"
                    " WHERE name=?",
                    (n, kw if kw is not None else row["keywords"],
                     last_fetch if last_fetch is not None else row["last_fetch"],
                     coarse if coarse is not None else old_coarse, name))
            conn.commit()
            out = conn.execute("SELECT * FROM new_classes WHERE name=?", (name,)).fetchone()
            return dict(out)
        finally:
            conn.close()

    def get_new_class(self, name: str) -> dict | None:
        rows = self._query("SELECT * FROM new_classes WHERE name=?", (str(name),))
        if not rows:
            return None
        d = rows[0]
        d["keywords"] = [k for k in str(d.get("keywords") or "").split(",") if k]
        return d

    def list_new_classes(self) -> list:
        out = []
        for r in self._query("SELECT * FROM new_classes ORDER BY last_fetch DESC, name ASC"):
            r["keywords"] = [k for k in str(r.get("keywords") or "").split(",") if k]
            out.append(r)
        return out

    # ---------------------------------------------------------------- 嵌入簇参考
    def add_class_embedding(self, sha1: str, class_name: str, vector, *,
                            created_at: str | None = None) -> dict:
        """记录一张已接受图片的 L2 归一化嵌入（Path B 纯度参考；sha1 幂等）。"""
        sha1 = str(sha1 or "").strip()
        class_name = str(class_name or "").strip()
        if not sha1:
            raise ValueError("sha1 不能为空")
        if not class_name:
            raise ValueError("class_name 不能为空")
        dim, blob = pack_vector(vector)
        if dim == 0:
            raise ValueError("嵌入向量为空")
        res = self._exec(
            "INSERT OR IGNORE INTO class_embeddings (sha1, class_name, dim, vector,"
            " created_at) VALUES (?, ?, ?, ?, ?)",
            (sha1, class_name, dim, blob, created_at or utc_now()))
        return {"sha1": sha1, "class_name": class_name, "dim": dim,
                "recorded": bool(res["rowcount"])}

    def list_class_embeddings(self, class_name: str, limit: int = 200) -> list:
        """某个新类已接受的嵌入列表（list[list[float]]，越新越靠前）。"""
        rows = self._query(
            "SELECT vector FROM class_embeddings WHERE class_name=?"
            " ORDER BY created_at DESC, sha1 ASC LIMIT ?",
            (str(class_name), max(1, int(limit))))
        out = []
        for row in rows:
            vec = unpack_vector(row["vector"])
            if vec:
                out.append(vec)
        return out

    def count_class_embeddings(self, class_name: str | None = None) -> int:
        if class_name:
            return int(self._query(
                "SELECT COUNT(*) AS n FROM class_embeddings WHERE class_name=?",
                (str(class_name),))[0]["n"])
        return int(self._query("SELECT COUNT(*) AS n FROM class_embeddings")[0]["n"])

    # ---------------------------------------------------------------- 检索审计
    def log_fetch(self, channel: str, query: str | None, n_new: int = 0,
                  n_rejected: int = 0, error: str | None = None,
                  created_at: str | None = None) -> int:
        """写一行检索审计（失败也写，error 记录原因；通道故障不向上抛）。"""
        res = self._exec(
            "INSERT INTO fetch_log (channel, query, n_new, n_rejected, created_at, error)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (str(channel or ""), None if query is None else str(query),
             max(0, int(n_new)), max(0, int(n_rejected)), created_at or utc_now(),
             None if not error else str(error)[:2000]))
        return int(res["lastrowid"])

    def list_fetch_log(self, limit: int = 100, channel: str | None = None) -> list:
        if channel:
            rows = self._query("SELECT * FROM fetch_log WHERE channel=? ORDER BY id DESC"
                               " LIMIT ?", (str(channel), max(0, int(limit))))
        else:
            rows = self._query("SELECT * FROM fetch_log ORDER BY id DESC LIMIT ?",
                               (max(0, int(limit)),))
        return rows

    def count_fetch_log(self, channel: str | None = None, errors_only: bool = False) -> int:
        sql = "SELECT COUNT(*) AS n FROM fetch_log"
        where, params = [], []
        if channel:
            where.append("channel=?")
            params.append(str(channel))
        if errors_only:
            where.append("error IS NOT NULL AND error != ''")
        if where:
            sql += " WHERE " + " AND ".join(where)
        return int(self._query(sql, params)[0]["n"])

    # ---------------------------------------------------------------- 下载资产
    def record_asset(self, sha1: str, image_path: str | Path, channel: str, *,
                     source_url: str | None = None, license: str | None = None,
                     author: str | None = None, query: str | None = None,
                     created_at: str | None = None) -> dict:
        """记录一张授权下载图片的逐条元数据（sha1 幂等；已存在保留首次审计）。"""
        sha1 = str(sha1 or "").strip()
        if not sha1:
            raise ValueError("sha1 不能为空")
        res = self._exec(
            "INSERT OR IGNORE INTO assets (sha1, image_path, channel, source_url,"
            " license, author, query, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sha1, str(image_path), str(channel or ""), source_url, license,
             author, query, created_at or utc_now()))
        return {"sha1": sha1, "recorded": bool(res["rowcount"])}

    def get_asset(self, sha1: str) -> dict | None:
        rows = self._query("SELECT * FROM assets WHERE sha1=?", (str(sha1),))
        return rows[0] if rows else None

    def list_assets(self, limit: int = 100, channel: str | None = None,
                    license: str | None = None) -> list:
        sql = "SELECT * FROM assets"
        where, params = [], []
        if channel:
            where.append("channel=?")
            params.append(str(channel))
        if license:
            where.append("license=?")
            params.append(str(license))
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC, sha1 ASC LIMIT ?"
        params.append(max(0, int(limit)))
        return self._query(sql, params)

    def count_assets(self, channel: str | None = None) -> int:
        if channel:
            return int(self._query("SELECT COUNT(*) AS n FROM assets WHERE channel=?",
                                   (str(channel),))[0]["n"])
        return int(self._query("SELECT COUNT(*) AS n FROM assets")[0]["n"])

    def downloads_today(self, day: str | None = None) -> int:
        """当日（UTC 自然日）已下载资产数，用于全局日配额（<=300）判定。"""
        day = day or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = self._query("SELECT COUNT(*) AS n FROM assets WHERE created_at LIKE ?",
                           (str(day) + "T%",))
        return int(rows[0]["n"])

    # ---------------------------------------------------------------- 统计
    def stats(self) -> dict:
        """候选池/新类/检索/资产的汇总统计（JSON 安全，供 CLI 与审计报告使用）。"""
        candidates = self._query("SELECT status, triggers, source, label_source,"
                                 " auto_label FROM candidates")
        by_status = {s: 0 for s in STATUSES}
        by_trigger = {t: 0 for t in TRIGGERS}
        by_source: dict = {}
        by_label = {"human": 0, "consensus": 0, "unlabeled": 0}
        # A/B 接受路径拆分（Path A = 共识+taxonomy 映射；Path B = 新类模型互相一致）
        by_accept_path = {"A": 0, "B": 0, "rejected": 0, "other": 0}
        for row in candidates:
            st = str(row.get("status") or "pending")
            by_status[st] = by_status.get(st, 0) + 1
            for t in str(row.get("triggers") or "").split(","):
                if t:
                    by_trigger[t] = by_trigger.get(t, 0) + 1
            src = str(row.get("source") or "unknown")
            by_source[src] = by_source.get(src, 0) + 1
            ls = str(row.get("label_source") or "")
            if ls == "human":
                by_label["human"] += 1
            elif ls.startswith("consensus"):
                by_label["consensus"] += 1
            elif row.get("auto_label") is None:
                by_label["unlabeled"] += 1
            if st == "accepted" and ls.startswith("consensus:path_b"):
                by_accept_path["B"] += 1
            elif st == "accepted" and ls.startswith("consensus"):
                by_accept_path["A"] += 1
            elif st == "accepted":
                by_accept_path["other"] += 1
            else:
                by_accept_path["rejected"] += 1
        total = len(candidates)
        accepted = by_status.get("accepted", 0)
        assets_by_channel = {r["channel"]: int(r["n"]) for r in self._query(
            "SELECT channel, COUNT(*) AS n FROM assets GROUP BY channel")}
        assets_by_license = {str(r["license"] or "unknown"): int(r["n"]) for r in self._query(
            "SELECT license, COUNT(*) AS n FROM assets GROUP BY license")}
        fetch_by_channel = {r["channel"]: int(r["n"]) for r in self._query(
            "SELECT channel, COUNT(*) AS n FROM fetch_log GROUP BY channel")}
        new_classes = self.list_new_classes()
        return {
            "db_path": str(self.db_path.resolve()),
            "total": total,
            "by_status": by_status,
            "accepted_rate": (accepted / total) if total else None,
            "by_trigger": by_trigger,
            "by_source": by_source,
            "by_label": by_label,
            "by_accept_path": by_accept_path,
            "class_embeddings": {"count": self.count_class_embeddings()},
            "new_classes": {"count": len(new_classes),
                            "items": [{"name": r["name"], "n": int(r["n"])}
                                      for r in new_classes]},
            "assets": {"count": int(sum(assets_by_channel.values())),
                       "by_channel": assets_by_channel,
                       "by_license": assets_by_license,
                       "today": self.downloads_today()},
            "fetch_log": {"count": self.count_fetch_log(),
                          "errors": self.count_fetch_log(errors_only=True),
                          "by_channel": fetch_by_channel,
                          "last": self.list_fetch_log(limit=5)},
        }
