"""tools.autolearn_collect - D1：把 /classify 事件流(JSONL)收进候选池。

事件字段（每行一个 JSON）
------------------------
{sha1, image_path, decision_state, confidence, elapsed_ms, escalated,
 tta_agreement, human_label|null}

触发信号（可同时命中多个；docs/52 §2）
------------------------------------
- unknown          decision_state == 'unknown'（模型弃权）；
- escalated        escalated 为真（级联升级，T1 不确定）；
- tta_inconsistent tta_agreement 显式为假（三视图预测不一致）；
- slow             elapsed_ms > slow_factor * 滚动 p50（窗口默认 200 条，预热 10 条）；
- human_corrected  human_label 非空（审核台人工确认）。

护栏（产品负责人明确要求：全程无人工确认，但「慢」不等于「错」）
------------------------------------------------------------
1. slow 只作为**采集触发**，绝不当成标签来源：slow 事件入库后 status='pending'、
   auto_label 为 NULL；
2. 除 human_label 外，任何候选都不得写入标签（未验证预测绝不写成 ground truth）；
3. human_label 是唯一可以直接采信为标签的来源（status='accepted', label_source='human'）。

CLI
---
    python tools/autolearn_collect.py --events logs/classify_events.jsonl
    python tools/autolearn_collect.py --events - --json     # 从 stdin 读
退出码：0 成功；2 事件文件不存在 / 参数非法。
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.autolearn.config import load_config                    # noqa: E402
from app.autolearn.store import AutoLearnStore, TRIGGERS, sha1_file  # noqa: E402

DEFAULT_WINDOW = 200
DEFAULT_MIN_HISTORY = 10
DEFAULT_EVENTS = "logs/classify_events.jsonl"


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _elapsed(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    return v


class TriggerDetector:
    """滚动 p50 慢样本判定 + 其他触发信号识别（同一事件最多 5 个信号）。"""

    def __init__(self, window: int = DEFAULT_WINDOW, slow_factor: float = 3.0,
                 min_history: int = DEFAULT_MIN_HISTORY) -> None:
        self.window = max(1, int(window))
        self.slow_factor = float(slow_factor)
        self.min_history = max(0, int(min_history))
        self._history: collections.deque = collections.deque(maxlen=self.window)
        self.p50: float | None = None
        self.n_slow = 0

    def _is_slow(self, elapsed_ms) -> bool:
        if self.slow_factor <= 0 or elapsed_ms is None:
            return False
        if len(self._history) < self.min_history or self.p50 is None or self.p50 <= 0:
            return False
        return float(elapsed_ms) > self.slow_factor * float(self.p50)

    def _push(self, elapsed_ms) -> None:
        if elapsed_ms is None:
            return
        self._history.append(float(elapsed_ms))
        if self._history:
            self.p50 = float(statistics.median(self._history))

    def triggers(self, event: dict) -> list:
        """返回该事件的触发信号列表（同时更新滚动 p50；当前样本不参与自身比较）。"""
        out = []
        state = str(event.get("decision_state") or "").strip().lower()
        if state == "unknown":
            out.append("unknown")
        if _truthy(event.get("escalated")):
            out.append("escalated")
        tta = event.get("tta_agreement")
        if tta is not None and not _truthy(tta):
            out.append("tta_inconsistent")
        if self._is_slow(_elapsed(event.get("elapsed_ms"))):
            out.append("slow")
            self.n_slow += 1
        if _human_label(event) is not None:
            out.append("human_corrected")
        self._push(_elapsed(event.get("elapsed_ms")))
        return out


def _human_label(event: dict):
    value = event.get("human_label")
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return str(value).strip() or None


def _event_sha1(event: dict) -> str | None:
    sha1 = str(event.get("sha1") or "").strip()
    if sha1:
        return sha1
    image_path = event.get("image_path")
    if not image_path:
        return None
    path = Path(str(image_path))
    if not path.is_file():
        return None
    try:
        return sha1_file(path)
    except OSError:
        return None


def _iter_events(events):
    """events: 可迭代 dict（测试）或 JSONL 路径/'-'（CLI）。坏行产出 __error__ 标记。"""
    if not isinstance(events, (str, Path)):
        for item in events:
            yield item
        return
    path = str(events)
    if path == "-":
        stream, close = sys.stdin, False
    else:
        stream, close = open(path, "r", encoding="utf-8"), True
    try:
        for lineno, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                yield {"__error__": "line %d: %s" % (lineno, exc)}
    finally:
        if close:
            stream.close()


def collect_events(events, store: AutoLearnStore, *,
                   window: int = DEFAULT_WINDOW,
                   slow_factor: float = 3.0,
                   min_history: int = DEFAULT_MIN_HISTORY,
                   source: str = "classify_event") -> dict:
    """把事件流收集进候选池；返回汇总（含 by_trigger / slow_events / 落库动作计数）。"""
    detector = TriggerDetector(window=window, slow_factor=slow_factor,
                               min_history=min_history)
    summary = {"events": 0, "bad_lines": 0, "with_triggers": 0, "inserted": 0,
               "updated": 0, "duplicates": 0, "skipped": 0, "accepted": 0,
               "pending": 0, "missing_sha1": 0,
               "by_trigger": {t: 0 for t in TRIGGERS}, "slow_events": 0}
    for event in _iter_events(events):
        if not isinstance(event, dict) or "__error__" in event:
            summary["bad_lines"] += 1
            summary["skipped"] += 1
            continue
        summary["events"] += 1
        triggers = detector.triggers(event)
        for t in triggers:
            summary["by_trigger"][t] = summary["by_trigger"].get(t, 0) + 1
        if "slow" in triggers:
            summary["slow_events"] += 1
        if not triggers:
            summary["skipped"] += 1
            continue
        summary["with_triggers"] += 1
        sha1 = _event_sha1(event)
        if not sha1:
            summary["missing_sha1"] += 1
            summary["skipped"] += 1
            continue
        human = _human_label(event)
        info = store.add_candidate(
            sha1, image_path=str(event.get("image_path") or ""),
            triggers=triggers,
            auto_label=human,
            label_source="human" if human else None,
            source=source,
            status="accepted" if human else "pending")
        action = info.get("action")
        if action == "inserted":
            summary["inserted"] += 1
        elif action == "updated":
            summary["updated"] += 1
        else:
            summary["duplicates"] += 1
        if info.get("status") == "accepted":
            summary["accepted"] += 1
        else:
            summary["pending"] += 1
    return summary


def _utf8_console() -> None:
    """把重定向的 stdout/stderr 切到 UTF-8（Windows 控制台默认 cp936 会把中文打成乱码）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            enc = str(getattr(stream, "encoding", "") or "").lower()
            if enc in ("utf-8", "utf8"):
                continue
            if hasattr(stream, "isatty") and stream.isatty():
                continue
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                       # noqa: BLE001
            pass


def main(argv=None) -> int:
    _utf8_console()
    cfg = load_config()
    ap = argparse.ArgumentParser(description="把 classify 事件流(JSONL)收进 D1 候选池")
    ap.add_argument("--events", default=DEFAULT_EVENTS,
                    help="事件 JSONL 路径（'-' 表示 stdin），默认 " + DEFAULT_EVENTS)
    ap.add_argument("--db", default=cfg["store"]["db_path"], help="候选池 SQLite 路径")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="滚动 p50 窗口（事件条数）")
    ap.add_argument("--slow-factor", type=float,
                    default=float(cfg["thresholds"]["slow_factor"]),
                    help="慢样本倍数：elapsed_ms > factor * p50")
    ap.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY,
                    help="预热事件数（不足时不做慢样本判定）")
    ap.add_argument("--json", action="store_true", help="打印 JSON 汇总")
    args = ap.parse_args(argv)

    if str(args.events) != "-" and not Path(args.events).is_file():
        print("[autolearn_collect] 事件文件不存在: " + str(args.events), file=sys.stderr)
        return 2
    if int(args.window) < 1 or int(args.min_history) < 0 or float(args.slow_factor) < 0:
        print("[autolearn_collect] 参数非法：window/min-history 负数或 slow-factor 负数",
              file=sys.stderr)
        return 2
    store = AutoLearnStore(args.db)
    summary = collect_events(args.events, store, window=args.window,
                             slow_factor=args.slow_factor,
                             min_history=args.min_history)
    summary["db_path"] = str(store.db_path.resolve())
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print("[autolearn_collect] events=%d inserted=%d updated=%d dup=%d skipped=%d "
              "slow=%d accepted=%d pending=%d db=%s"
              % (summary["events"], summary["inserted"], summary["updated"],
                 summary["duplicates"], summary["skipped"], summary["slow_events"],
                 summary["accepted"], summary["pending"], summary["db_path"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
