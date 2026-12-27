"""tools/sus_server.py - 独立的 SUS 问卷服务（不加载模型，不干扰长跑服务）。

用法::

    python tools/sus_server.py --port 5196
    # 参与者访问 http://<本机局域网IP>:5196/sus

响应追加写入 artifacts/sus/responses.jsonl；评分用 tools/sus_score.py。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "app" / "web2"
OUT = ROOT / "artifacts" / "sus" / "responses.jsonl"

app = Flask(__name__)


@app.get("/sus")
def sus_page():
    return send_from_directory(WEB, "sus.html")


@app.get("/sus/count")
def sus_count():
    n = 0
    if OUT.is_file():
        n = sum(1 for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip())
    return jsonify({"responses": n})


@app.post("/sus/submit")
def sus_submit():
    data = request.get_json(silent=True) or {}
    answers = data.get("answers")
    if not isinstance(answers, list) or len(answers) != 10:
        return jsonify({"ok": False, "message": "需要 10 道题的答案"}), 400
    try:
        vals = [int(v) for v in answers]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "答案必须是 1-5 的整数"}), 400
    if any(v < 1 or v > 5 for v in vals):
        return jsonify({"ok": False, "message": "答案必须在 1-5 之间"}), 400
    odd = sum(v - 1 for i, v in enumerate(vals) if i % 2 == 0)
    even = sum(5 - v for i, v in enumerate(vals) if i % 2 == 1)
    score = (odd + even) * 2.5
    row = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "role": str(data.get("role") or ""), "age": str(data.get("age") or ""),
           "answers": vals, "sus": round(score, 2),
           "comment": str(data.get("comment") or "")[:1000],
           "user_agent": request.headers.get("User-Agent", "")[:200]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonify({"ok": True, "sus": row["sus"], "n": 0})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5196)
    args = ap.parse_args(argv)
    print(f"[sus] http://{args.host}:{args.port}/sus -> {OUT}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
