"""结构化 JSONL 日志（契约 §6.4）：`logs/<run_id>.jsonl` + stderr 人类可读。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from analysis.lib.config import project_path, utc_now


class RunLogger:
    """必填字段：ts / level / event；有 run 语境时带 run_id / config_hash。"""

    def __init__(self, name: str, *, run_id: str | None = None, config_hash: str | None = None,
                 log_dir: str = "logs", echo: bool = True) -> None:
        self.path = project_path(log_dir) / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.config_hash = config_hash
        self.echo = echo
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")

    def log(self, event: str, level: str = "info", msg: str = "", **fields) -> None:
        rec = {"ts": utc_now(), "level": level, "event": event}
        if self.run_id:
            rec["run_id"] = self.run_id
        if self.config_hash:
            rec["config_hash"] = self.config_hash
        if msg:
            rec["msg"] = msg
        rec.update(fields)
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()
        if self.echo:
            print(f"[{rec['level']}] {event}: {msg or fields}", file=sys.stderr)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_json_atomic(path: str | Path, payload) -> Path:
    """只新建、不原地改写（契约 R1 精神：写临时文件后一次 rename）。"""
    p = project_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p

