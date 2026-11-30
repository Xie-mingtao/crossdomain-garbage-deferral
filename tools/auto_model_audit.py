"""审计自动增量模型的上线证据链（docs/52、docs/54）。

区分 gate_pass / manual_override / pointer_unverified，只读 current.json、
版本目录与 audit.jsonl，不加载 ONNX、不修改指针。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.incremental import AUTO_ROOT, REPO_ROOT, RegressionGate, load_gate_config, resolve_onnx

DEFAULT_CURRENT = f"{AUTO_ROOT}/current.json"
DEFAULT_AUDIT = f"{AUTO_ROOT}/audit.jsonl"
METRIC_DOMAINS = ("domain", "strict_unseen", "new_class")


def _abs(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _read_json(path):
    p = _abs(path)
    if not p.is_file():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_audit(path):
    p = _abs(path)
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _metric_delta(old, new, domain):
    old_item = ((old or {}).get(domain) or {})
    new_item = ((new or {}).get(domain) or {})
    old_acc, new_acc = old_item.get("acc"), new_item.get("acc")
    try:
        delta = float(new_acc) - float(old_acc)
    except (TypeError, ValueError):
        delta = None
    return {
        "old_acc": old_acc,
        "new_acc": new_acc,
        "delta": round(delta, 6) if delta is not None else None,
        "old_n": old_item.get("n"),
        "new_n": new_item.get("n"),
        "old_skipped": bool(old_item.get("skipped")),
        "new_skipped": bool(new_item.get("skipped")),
        "source": new_item.get("source") or old_item.get("source"),
    }


def _gate_from_evidence(run, metrics):
    for payload in (run, metrics):
        if not isinstance(payload, dict):
            continue
        decision = payload.get("decision")
        if isinstance(decision, dict) and "pass" in decision:
            return decision
    return None


def _failed_reasons(gate):
    """从门禁 reasons 中只挑失败项。

    历史决定把「通过」与「失败」都写进同一个 reasons 数组；直接展示会把
    ``domain: drop ... <= ...`` 这类通过项误读成拒绝原因。这里保留原文，
    但为审计报告额外给出 ``failed_checks``。缺失/跳过也是不可认证的失败。
    """
    if not isinstance(gate, dict):
        return []
    out = []
    for reason in gate.get("reasons") or []:
        text = str(reason)
        if "<=" in text or ">=" in text:
            continue
        out.append(text)
    return out


def _replay_gate(old_metrics, new_metrics):
    """用当前代码中的 RegressionGate 策略重放历史指标（只计算，不写文件）。"""
    if not old_metrics or not new_metrics:
        return None
    try:
        gate = RegressionGate(load_gate_config())
        decision = gate.decide(old_metrics, new_metrics)
    except (KeyError, TypeError, ValueError) as exc:
        return {"pass": None, "reasons": [], "error": "%s: %s" % (type(exc).__name__, exc)}
    return {"pass": bool(decision.get("pass")),
            "reasons": list(decision.get("reasons") or []),
            "failed_checks": _failed_reasons(decision)}


def build_report(current_path=DEFAULT_CURRENT, audit_path=DEFAULT_AUDIT):
    """构造只读审计报告；current.json 缺失或损坏时抛 ``FileNotFoundError``。"""
    current_file = _abs(current_path)
    pointer = _read_json(current_file)
    if pointer is None:
        raise FileNotFoundError("current.json 缺失或不是合法 JSON：%s" % current_file)
    version = str(pointer.get("version") or "")
    onnx_raw = pointer.get("onnx")
    onnx_path = resolve_onnx(onnx_raw) if onnx_raw else None
    version_dir = onnx_path.parent if onnx_path is not None else None
    run = _read_json(version_dir / "run.json") if version_dir is not None else None
    metrics = _read_json(version_dir / "metrics.json") if version_dir is not None else None
    gate = _gate_from_evidence(run, metrics)

    events = []
    for row in _read_audit(audit_path):
        row_version = row.get("version")
        event = str(row.get("event") or "")
        if row_version == version or (not row_version and event.startswith("rollback")):
            events.append(row)
    swap_idx = next((i for i, row in enumerate(events) if row.get("event") == "swap"), None)
    reject_before_swap = any(
        row.get("event") == "reject"
        for row in (events[:swap_idx] if swap_idx is not None else events)
    )

    gate_pass = bool(gate.get("pass")) if isinstance(gate, dict) else None
    if swap_idx is None:
        mode = "pointer_unverified"
    elif gate_pass is True and not reject_before_swap:
        mode = "gate_pass"
    elif gate_pass is False or reject_before_swap:
        mode = "manual_override"
    else:
        mode = "unknown"

    warnings = []
    if mode == "manual_override":
        warnings.append("版本被门禁拒绝后仍由人工切换上线，不能写成“门禁通过”")
    if mode == "pointer_unverified":
        warnings.append("audit.jsonl 中找不到该版本的 swap 事件")
    if gate is None:
        warnings.append("run.json / metrics.json 缺少门禁 decision")
    if metrics is None:
        warnings.append("版本目录缺少 metrics.json，无法复算三域指标")
    if pointer.get("rollback"):
        warnings.append("current.json 已记录 canary 自动回退")

    old_metrics = (metrics or {}).get("old") or (run or {}).get("old_metrics") or {}
    new_metrics = (metrics or {}).get("new") or (run or {}).get("new_metrics") or {}
    deltas = {name: _metric_delta(old_metrics, new_metrics, name)
              for name in METRIC_DOMAINS}
    failed_checks = _failed_reasons(gate)
    replay = _replay_gate(old_metrics, new_metrics)
    replay_pass = None if replay is None else replay.get("pass")
    policy_mismatch = (None if gate_pass is None or replay_pass is None
                       else bool(gate_pass) != bool(replay_pass))
    if policy_mismatch:
        warnings.append(
            "历史门禁结论与当前策略重放不一致；论文须分别标注记录值与重放值")
    return {
        "schema_version": 1,
        "status": "ok" if mode == "gate_pass" else mode,
        "version": version,
        "current_json": str(current_file),
        "audit_jsonl": str(_abs(audit_path)),
        "onnx": str(onnx_path) if onnx_path is not None else None,
        "onnx_exists": bool(onnx_path and onnx_path.is_file()),
        "canary_share": pointer.get("canary_share"),
        "since": pointer.get("since"),
        "previous_version": (pointer.get("previous") or {}).get("version"),
        "rollback": pointer.get("rollback"),
        "gate": gate,
        "gate_pass": gate_pass,
        "gate_review": {
            "failed_checks": failed_checks,
            "replay": replay,
            "policy_mismatch": policy_mismatch,
            "replay_policy": "app.incremental.load_gate_config (current working tree)",
        },
        "promotion": {"mode": mode, "counts_as_gate_pass": mode == "gate_pass"},
        "audit": {
            "n_events": len(events),
            "swap_found": swap_idx is not None,
            "reject_before_swap": reject_before_swap,
            "events": events,
        },
        "metrics": {
            "old": old_metrics,
            "new": new_metrics,
            "delta": deltas,
            "new_class_source": ((metrics or {}).get("new_class_source")
                                 or ((run or {}).get("holdout") or {}).get("new_class_source")),
            "holdout": (metrics or {}).get("holdout") or (run or {}).get("holdout"),
        },
        "warnings": warnings,
    }


def format_text(report):
    promotion = report["promotion"]
    gate = report.get("gate") or {}
    lines = [
        "version: %s" % (report.get("version") or "?"),
        "promotion: %s (gate_pass=%s)" % (
            promotion.get("mode"), promotion.get("counts_as_gate_pass")),
        "canary_share: %s" % report.get("canary_share"),
        "gate_pass: %s" % report.get("gate_pass"),
    ]
    reasons = gate.get("reasons") or []
    if reasons:
        lines.append("gate_reasons: %s" % "; ".join(str(r) for r in reasons))
    review = report.get("gate_review") or {}
    failed = review.get("failed_checks") or []
    if failed:
        lines.append("failed_checks: %s" % "; ".join(str(r) for r in failed))
    replay = review.get("replay")
    if isinstance(replay, dict):
        lines.append("policy_replay: pass=%s" % replay.get("pass"))
        if replay.get("error"):
            lines.append("policy_replay_error: %s" % replay["error"])
        elif replay.get("failed_checks"):
            lines.append("policy_replay_failed: %s" % "; ".join(replay["failed_checks"]))
    if review.get("policy_mismatch"):
        lines.append("policy_mismatch: true (recorded decision != current-policy replay)")
    for name in METRIC_DOMAINS:
        item = report["metrics"]["delta"][name]
        lines.append("%s: old=%s new=%s delta=%s n=%s/%s" % (
            name, item["old_acc"], item["new_acc"], item["delta"],
            item["old_n"], item["new_n"]))
    if report.get("warnings"):
        lines.append("warnings:")
        lines.extend("  - %s" % warning for warning in report["warnings"])
    return "\n".join(lines)


def _write_json(path, payload):
    target = _abs(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(target)
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description="审计自动模型 current.json 与门禁/回退证据链")
    ap.add_argument("--current", default=DEFAULT_CURRENT)
    ap.add_argument("--audit", default=DEFAULT_AUDIT)
    ap.add_argument("--out", default="", help="可选：写 JSON 报告（不传则只打印）")
    ap.add_argument("--json", action="store_true", help="stdout 输出完整 JSON")
    ap.add_argument("--require-gate-pass", action="store_true",
                    help="非 gate_pass 时退出 2（供发布流水线使用）")
    args = ap.parse_args(argv)
    try:
        report = build_report(args.current, args.audit)
    except (OSError, ValueError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    if args.out:
        target = _write_json(args.out, report)
        print("wrote %s" % target)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_text(report))
    if args.require_gate_pass and report["promotion"]["mode"] != "gate_pass":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
