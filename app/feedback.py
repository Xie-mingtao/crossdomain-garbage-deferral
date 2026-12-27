"""反馈建议存储：artifacts/feedback/feedback.jsonl（追加写、线程锁、字段校验）。"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "artifacts" / "feedback" / "feedback.jsonl"
ROLES = {"导师", "同学", "其他", ""}


class FeedbackError(ValueError):
    pass


class FeedbackStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, name: str | None = None, role: str | None = None,
            rating: int | None = None, message: str | None = None,
            contact: str | None = None) -> dict:
        name = (name or "").strip()[:40]
        role = (role or "").strip()
        if role not in ROLES:
            raise FeedbackError("身份必须是 导师 / 同学 / 其他 或不填")
        message = (message or "").strip()
        if len(message) < 2:
            raise FeedbackError("请填写至少 2 个字的建议或意见")
        if len(message) > 2000:
            raise FeedbackError("建议内容最多 2000 字")
        contact = (contact or "").strip()[:120]
        try:
            r = int(rating) if rating not in (None, "") else None
        except (TypeError, ValueError):
            raise FeedbackError("评分必须是 1–5 的整数")
        if r is not None and not (1 <= r <= 5):
            raise FeedbackError("评分必须是 1–5 的整数")
        rec = {"id": uuid.uuid4().hex[:12],
               "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "name": name, "role": role, "rating": r,
               "message": message, "contact": contact}
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def list(self, limit: int = 200) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        with self._lock:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        out.reverse()
        return out[:max(1, min(int(limit), 1000))]
