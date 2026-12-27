"""tools/sus_score.py - SUS 评分与汇总。

用法::

    python tools/sus_score.py --input artifacts/sus/responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sus_score(answers) -> float:
    """标准 SUS：奇数题 (x-1)，偶数题 (5-x)，求和 ×2.5。"""
    if len(answers) != 10:
        raise ValueError("SUS 需要 10 个答案")
    vals = [int(v) for v in answers]
    if any(v < 1 or v > 5 for v in vals):
        raise ValueError("答案必须在 1-5 之间")
    odd = sum(v - 1 for i, v in enumerate(vals) if i % 2 == 0)
    even = sum(5 - v for i, v in enumerate(vals) if i % 2 == 1)
    return (odd + even) * 2.5


def ci95(xs):
    n = len(xs)
    if n < 2:
        return None
    sd = statistics.stdev(xs)
    return 1.96 * sd / math.sqrt(n)


def summarize(rows):
    scores = [float(r["sus"]) for r in rows]
    out = {"n": len(scores), "mean": round(statistics.mean(scores), 2) if scores else None,
           "sd": round(statistics.stdev(scores), 2) if len(scores) > 1 else None,
           "min": min(scores) if scores else None, "max": max(scores) if scores else None,
           "ci95": round(ci95(scores), 2) if ci95(scores) is not None else None,
           "by_role": {}, "per_item": []}
    roles = {}
    for r in rows:
        roles.setdefault(r.get("role") or "未填写", []).append(float(r["sus"]))
    for role, xs in roles.items():
        out["by_role"][role] = {"n": len(xs), "mean": round(statistics.mean(xs), 2)}
    for i in range(10):
        xs = [float(r["answers"][i]) for r in rows if len(r.get("answers") or []) == 10]
        out["per_item"].append({"item": i + 1, "mean": round(statistics.mean(xs), 2) if xs else None})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="artifacts/sus/responses.jsonl")
    ap.add_argument("--out-json", default="artifacts/sus/summary.json")
    ap.add_argument("--out-md", default="artifacts/sus/summary.md")
    args = ap.parse_args(argv)
    path = Path(args.input); path = path if path.is_absolute() else ROOT / path
    if not path.is_file():
        print("no responses:", path)
        return 2
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = summarize(rows)
    outj = Path(args.out_json); outj = outj if outj.is_absolute() else ROOT / outj
    outj.parent.mkdir(parents=True, exist_ok=True)
    outj.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# SUS 可用性评测汇总", "",
             f"- 有效问卷：{rep['n']}",
             f"- 平均 SUS：{rep['mean']}（SD {rep['sd']}，95% CI ±{rep['ci95']}）",
             f"- 范围：{rep['min']}–{rep['max']}", ""]
    lines += ["## 分身份", "", "| 身份 | n | 平均 SUS |", "| --- | --- | --- |"]
    for role, d in rep["by_role"].items():
        lines.append(f"| {role} | {d['n']} | {d['mean']} |")
    lines += ["", "## 分题均值", "", "| 题号 | 均值 |", "| --- | --- |"]
    for d in rep["per_item"]:
        lines.append(f"| {d['item']} | {d['mean']} |")
    outm = Path(args.out_md); outm = outm if outm.is_absolute() else ROOT / outm
    outm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
