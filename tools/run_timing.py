"""从 finetune 的 JSONL 日志提取单次训练耗时（首末 ts 之差 + 逐 epoch 明细）。

用法：
    python tools/run_timing.py train/logs/<run_id>.jsonl
    python tools/run_timing.py --latest
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime
from pathlib import Path


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="提取 finetune 训练耗时")
    ap.add_argument("log", nargs="?", help="train/logs/<run_id>.jsonl")
    ap.add_argument("--latest", action="store_true", help="自动选 train/logs 下最新的 jsonl")
    args = ap.parse_args(argv)

    path = args.log
    if args.latest or not path:
        cands = glob.glob("train/logs/*.jsonl")
        if not cands:
            print("ERROR: train/logs 下没有 jsonl", file=sys.stderr)
            return 2
        path = max(cands, key=os.path.getmtime)

    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        print(f"ERROR: {path} 为空", file=sys.stderr)
        return 2

    print(f"日志：{path}")
    print(f"记录数：{len(lines)}")
    run_ids = {r.get("run_id") for r in lines if r.get("run_id")}
    print(f"run_id：{run_ids}")
    print()

    print("事件明细：")
    for r in lines:
        extra = {k: v for k, v in r.items()
                 if k not in ("ts", "level", "event", "run_id", "config_hash")}
        print(f"  {r['ts']}  {r['event']:16s} {extra if extra else ''}")

    t0, t1 = parse_ts(lines[0]["ts"]), parse_ts(lines[-1]["ts"])
    total = (t1 - t0).total_seconds()

    epochs = [r for r in lines if r["event"] == "epoch_end"]
    print()
    print("=" * 62)
    print(f"训练总耗时（首末 ts）：{total:.1f} 秒  =  {total / 60:.2f} 分钟")
    if epochs:
        e0 = parse_ts(epochs[0]["ts"])
        e_last = parse_ts(epochs[-1]["ts"])
        span = (e_last - e0).total_seconds()
        print(f"epoch 数：{len(epochs)}")
        if len(epochs) > 1:
            print(f"逐 epoch 平均：{span / (len(epochs) - 1):.1f} 秒/epoch"
                  f"（用第 1 个到最后一个 epoch_end 的跨度估算）")
        print(f"首 epoch 结束于启动后 {(e0 - t0).total_seconds():.1f} 秒（含模型加载与数据准备）")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
