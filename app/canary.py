"""在线 canary 监控：按模型来源统计不确定率与延迟，异常时给出回退判定。

设计口径（docs/54）
-------------------
- canary 分流在 ``app/serve.py`` 完成，本模块只接收**已完成的请求结果**；
- baseline 与 auto 两条臂各自保留一个滑动窗口，不依赖真值标签；
- 触发条件只覆盖可在线观测的风险：unknown/error 比例升高、P95 延迟显著变慢；
- 本模块不做 I/O，也不修改版本指针；回退动作由服务层执行并持久化。

这不是准确率证明，而是上线后的安全护栏。准确率仍由离线门禁与留出集负责。
"""

from __future__ import annotations

import math
import threading
from collections import deque
from datetime import datetime, timezone

__all__ = ["DEFAULT_MONITOR_CFG", "CanaryMonitor", "percentile"]


DEFAULT_MONITOR_CFG = {
    "enabled": True,
    "window": 200,
    "min_samples": 30,
    "bad_rate_delta_max": 0.05,
    "latency_p95_ratio_max": 1.5,
    "latency_p95_floor_ms": 5.0,
}


def percentile(values, q: float) -> float | None:
    """最近秩法百分位；空输入返回 None（不插值，便于论文复算）。"""
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return None
    q = min(1.0, max(0.0, float(q)))
    rank = max(0, min(len(vals) - 1, int(math.ceil(q * len(vals))) - 1))
    return vals[rank]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CanaryMonitor:
    """线程安全的双臂滑动窗口监控器。"""

    ARMS = ("baseline", "auto")

    def __init__(self, cfg=None) -> None:
        merged = dict(DEFAULT_MONITOR_CFG)
        if isinstance(cfg, dict):
            merged.update(cfg)
        self.cfg = merged
        self.enabled = bool(merged.get("enabled", True))
        self.window = max(1, int(merged.get("window") or 200))
        self.min_samples = max(1, int(merged.get("min_samples") or 30))
        self.bad_rate_delta_max = max(0.0, float(merged.get("bad_rate_delta_max") or 0.0))
        self.latency_p95_ratio_max = max(1.0, float(
            merged.get("latency_p95_ratio_max") or 1.0))
        self.latency_p95_floor_ms = max(0.0, float(
            merged.get("latency_p95_floor_ms") or 0.0))
        self._lock = threading.RLock()
        self._arms = {arm: deque(maxlen=self.window) for arm in self.ARMS}
        self._totals = {arm: 0 for arm in self.ARMS}
        self._rollback: dict | None = None

    @staticmethod
    def arm_for(model_source: str) -> str:
        return "auto" if str(model_source or "").startswith("auto:") else "baseline"

    def record(self, model_source: str, state: str, *, latency_ms=None,
               error: str | None = None) -> dict | None:
        """记录一次请求。首次触发回退时返回快照，否则返回 None。"""
        if not self.enabled:
            return None
        arm = self.arm_for(model_source)
        unknown = str(state or "unknown") == "unknown"
        failed = bool(error)
        lat = None
        try:
            value = float(latency_ms)
            if math.isfinite(value) and value >= 0:
                lat = value
        except (TypeError, ValueError):
            pass
        with self._lock:
            self._arms[arm].append({"unknown": unknown, "error": failed, "latency_ms": lat})
            self._totals[arm] += 1
            if self._rollback is not None:
                return None
            reasons = self._reasons_locked()
            if not reasons:
                return None
            snapshot = self._snapshot_locked()
            self._rollback = {"at": _utc_now(), "reasons": reasons,
                              "metrics_at_trigger": snapshot}
            return self._snapshot_locked()

    def _arm_stats_locked(self, arm: str) -> dict:
        rows = list(self._arms[arm])
        n = len(rows)
        unknown = sum(1 for r in rows if r["unknown"])
        errors = sum(1 for r in rows if r["error"])
        bad = sum(1 for r in rows if r["unknown"] or r["error"])
        latencies = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
        return {
            "n_window": n,
            "n_total": self._totals[arm],
            "unknown": unknown,
            "errors": errors,
            "bad": bad,
            "bad_rate": (bad / n) if n else None,
            "p50_ms": percentile(latencies, 0.50),
            "p95_ms": percentile(latencies, 0.95),
        }

    def _reasons_locked(self) -> list:
        base = self._arm_stats_locked("baseline")
        auto = self._arm_stats_locked("auto")
        if base["n_window"] < self.min_samples or auto["n_window"] < self.min_samples:
            return []
        reasons = []
        if auto["bad_rate"] > base["bad_rate"] + self.bad_rate_delta_max + 1e-12:
            reasons.append("bad_rate: auto %.4f > baseline %.4f + %.4f"
                           % (auto["bad_rate"], base["bad_rate"],
                              self.bad_rate_delta_max))
        base_p95, auto_p95 = base["p95_ms"], auto["p95_ms"]
        if (base_p95 is not None and auto_p95 is not None
                and base_p95 >= self.latency_p95_floor_ms
                and auto_p95 > base_p95 * self.latency_p95_ratio_max + 1e-12):
            reasons.append("latency_p95: auto %.2f ms > baseline %.2f ms x %.2f"
                           % (auto_p95, base_p95, self.latency_p95_ratio_max))
        return reasons

    def _snapshot_locked(self) -> dict:
        status = "disabled" if not self.enabled else (
            "triggered" if self._rollback is not None else "collecting")
        return {
            "enabled": self.enabled,
            "status": status,
            "window": self.window,
            "min_samples": self.min_samples,
            "bad_rate_delta_max": self.bad_rate_delta_max,
            "latency_p95_ratio_max": self.latency_p95_ratio_max,
            "latency_p95_floor_ms": self.latency_p95_floor_ms,
            "arms": {arm: self._arm_stats_locked(arm) for arm in self.ARMS},
            "rollback": self._rollback,
        }

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot_locked()

    @property
    def triggered(self) -> bool:
        with self._lock:
            return self._rollback is not None
