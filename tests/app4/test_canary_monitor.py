"""在线 canary 护栏（docs/54）：滑动窗口、阈值边界与一次性回退判定。"""

from __future__ import annotations

import pytest

from app.canary import CanaryMonitor, percentile


def _monitor(**over):
    cfg = {"enabled": True, "window": 50, "min_samples": 10,
           "bad_rate_delta_max": 0.05, "latency_p95_ratio_max": 1.5,
           "latency_p95_floor_ms": 5.0}
    cfg.update(over)
    return CanaryMonitor(cfg)


def _fill(mon: CanaryMonitor, source: str, n: int, *, state: str = "accept",
          latency_ms=10.0, error=None):
    out = None
    for _ in range(n):
        out = mon.record(source, state, latency_ms=latency_ms, error=error)
    return out


def test_percentile_uses_nearest_rank():
    assert percentile([], 0.95) is None
    assert percentile([1, 2, 3, 4, 5], 0.50) == 3
    assert percentile([1, 2, 3, 4, 5], 0.95) == 5
    assert percentile([1, 2, 3, 4, 5], 0.0) == 1


def test_arm_for_model_source():
    assert CanaryMonitor.arm_for("auto:auto_v1") == "auto"
    assert CanaryMonitor.arm_for("baseline") == "baseline"
    assert CanaryMonitor.arm_for("") == "baseline"


def test_disabled_monitor_never_triggers_and_reports_disabled():
    mon = _monitor(enabled=False)
    _fill(mon, "baseline", 20)
    assert _fill(mon, "auto:auto_v1", 20, state="unknown") is None
    snap = mon.snapshot()
    assert snap["status"] == "disabled"
    assert snap["arms"]["auto"]["n_window"] == 0


def test_min_samples_must_be_reached_on_both_arms():
    mon = _monitor(min_samples=10)
    _fill(mon, "baseline", 10)
    assert _fill(mon, "auto:auto_v1", 9, state="unknown") is None
    assert mon.triggered is False
    event = mon.record("auto:auto_v1", "unknown", latency_ms=10)
    assert event is not None
    assert event["status"] == "triggered"
    assert any(r.startswith("bad_rate:") for r in event["rollback"]["reasons"])


def test_bad_rate_at_threshold_does_not_trigger():
    mon = _monitor(min_samples=10, bad_rate_delta_max=0.10)
    _fill(mon, "baseline", 9, state="unknown")
    _fill(mon, "baseline", 1, state="accept")
    event = _fill(mon, "auto:auto_v1", 10, state="unknown")
    assert event is None
    assert mon.triggered is False


def test_error_counts_as_bad_rate():
    mon = _monitor(min_samples=10)
    _fill(mon, "baseline", 10)
    event = _fill(mon, "auto:auto_v1", 9, state="accept")
    assert event is None
    event = mon.record("auto:auto_v1", "accept", latency_ms=10,
                       error="inference_timeout")
    assert event is not None
    snap = event["arms"]["auto"]
    assert snap["errors"] == 1 and snap["bad"] == 1


def test_latency_p95_ratio_triggers_rollback():
    mon = _monitor(min_samples=10)
    _fill(mon, "baseline", 10, latency_ms=10.0)
    event = _fill(mon, "auto:auto_v1", 10, latency_ms=16.0)
    assert event is not None
    assert any(r.startswith("latency_p95:") for r in event["rollback"]["reasons"])


def test_latency_ratio_ignored_below_floor():
    mon = _monitor(min_samples=10, latency_p95_floor_ms=5.0)
    _fill(mon, "baseline", 10, latency_ms=1.0)
    assert _fill(mon, "auto:auto_v1", 10, latency_ms=100.0) is None


def test_trigger_is_one_shot_and_snapshot_is_json_safe():
    mon = _monitor(min_samples=10)
    _fill(mon, "baseline", 10)
    first = _fill(mon, "auto:auto_v1", 10, state="unknown")
    assert first is not None
    assert mon.record("auto:auto_v1", "unknown", latency_ms=10) is None
    snap = mon.snapshot()
    assert snap["status"] == "triggered"
    assert snap["rollback"]["at"]
    assert snap["arms"]["baseline"]["n_total"] == 10
    assert snap["arms"]["auto"]["n_total"] == 11


@pytest.mark.parametrize("bad", [None, "nan", "inf", -1])
def test_invalid_latency_is_ignored_in_p95(bad):
    mon = _monitor(min_samples=1)
    mon.record("baseline", "accept", latency_ms=bad)
    assert mon.snapshot()["arms"]["baseline"]["p95_ms"] is None
