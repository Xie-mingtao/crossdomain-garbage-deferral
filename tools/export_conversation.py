"""把 DSH 会话记录导出成人读的 Markdown，交给 Codex 接手上下文。

背景
----
DSH 把每个会话写成 `~/.dsh/sessions/<workspace>/<session-id>/session.v4.jsonl.zstd`
（zstd 压缩的 JSONL，每行一个事件）。本脚本解压、过滤、渲染成 Markdown。

**DSH 事件结构**（实测，2026-10-04）：每行是
`{"type": "...", "seq": N, "time": <毫秒时间戳>, "data": {...}}`，其中
- `user/message`      → `data.content[].text`（用户原话）
- `assistant/message` → `data.message.content[]`，元素类型有
                        `text` / `reasoning`（思维链，默认丢弃）/ `tool-call`
- `tool/call`         → `data.name` + `data.arguments`（JSON 字符串）
- `tool/result`       → `data.message.content[].text`（工具输出，通常极大）

用法
----
    # 默认：只导用户与助手的话（含工具调用摘要），适合给 Codex 交代需求演变
    python tools/export_conversation.py --out docs/26_对话记录导出.md

    # 连工具输出一起导（体积会大一个量级）
    python tools/export_conversation.py --only user,assistant,tool --out ... --max-chars 3000

    # 含子代理会话（UUID 目录名）
    python tools/export_conversation.py --include-subagents --out ...

设计取舍
--------
- **默认脱敏**：会话里出现过 GitHub PAT，导出物可能被提交，故对
  `ghp_*` / `github_pat_*` / `sk-*` / 40 位十六进制串一律替换为 `[REDACTED]`。
- **默认丢思维链**：`reasoning` 块不进导出（既占地方又不代表结论）。
- **默认截断**长消息到 `--max-chars`，并标注省略字符数；`--full` 关闭截断。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SESSIONS_ROOT = Path.home() / ".dsh" / "sessions"
DEFAULT_WORKSPACE = "--D-wood--"

_REDACTIONS = [
    # ---- 真正的密钥形态（先精确匹配） ----
    (re.compile(r"\bghp_[A-Za-z0-9]{36,}\b"), "[REDACTED_GITHUB_PAT]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}\b"), "[REDACTED_GITHUB_PAT]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{32,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\b[0-9a-f]{40}\b"), "[REDACTED_HEX40]"),
    # ---- 兜底：只要出现 token 前缀就整段打码，不看长度 ----
    # 为什么需要：用户当初粘贴的 token 在会话里可能已被**截断**（实测导出物里残留
    # `github_pat_1`，只有 24 字符），精确规则匹配不到；而"宁可多打码"在这里严格优于
    # "可能漏一个真 token"。
    #
    # ⚠️ 已知副作用：`sk-` 这种**前缀过短**的规则会误伤普通词——`risk-coverage` 里就含
    # `sk-`。因此 `sk-` 的兜底要求**后面紧跟非连字符**（`sk-[A-Za-z0-9]`），
    # 这样 `risk-coverage` 不会被误伤，而 `sk-abc123...` 仍会被打码。
    (re.compile(r"github_pat_\S*"), "[REDACTED_GITHUB_PAT]"),
    (re.compile(r"ghp_\S*"), "[REDACTED_GITHUB_PAT]"),
    (re.compile(r"\bsk-[A-Za-z0-9]\S*"), "[REDACTED_KEY]"),
]


def redact(text: str) -> str:
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    return text


# ---------------------------------------------------------------- 系统噪音过滤
# 会话记录里"role=user"的条目**并不都是人写的**：DSH 会把审批策略变更、时间采样、
# 目标回合推进、运行时上下文、子代理回报等都写成 user/message。若不过滤，
# 导出物里 230 条"用户消息"只有几十条是人话，交给 Codex 会被噪音淹没。
#
# 判据用**开头锚定**（`^`），避免误杀正文里恰好提到这些词的真实需求。
_SYSTEM_PATTERNS = [
    re.compile(r"^The approval policy changed"),
    re.compile(r"^Time sampled while preparing turn"),
    re.compile(r"^Current runtime context"),
    re.compile(r"^<goal_round>"),
    re.compile(r"^Agent [0-9a-f-]{36} sent a message"),
    re.compile(r"^Background subagent [0-9a-f-]{36} (finished|sent)"),
    # 后台任务通知有两种形态：`job pwsh-28 (...) finished` 与
    # `job pwsh-23 (pwsh: $py=...)`（后者是"启动"回执，常带多行命令体）
    re.compile(r"^Background job [\w-]+ \("),
    re.compile(r"^<compacted-summary>"),
    re.compile(r"^<system-reminder>"),
    re.compile(r"^<team-"),
    re.compile(r"^\[System\]"),
    re.compile(r"^Worktree "),
    re.compile(r"^Elapsed since the preceding"),
    re.compile(r"^\s*$"),
]

# 多行形态：把整段前 120 字符折叠成一行再匹配，能拦住换行后的关键字
_MULTILINE_HINTS = [
    ("background job", "job-report"),
    ("background subagent", "subagent-report"),
    ("sent a message:", "agent-msg"),
    ("time sampled while preparing", "timesample"),
    ("current runtime context", "runtime-ctx"),
    ("the approval policy changed", "approval"),
    ("<goal_round>", "goal-round"),
    ("<compacted-summary>", "compacted"),
    ("<system-reminder>", "sysreminder"),
]


def is_system_noise(text: str) -> bool:
    """True 表示这条"用户消息"其实是系统注入的，不是人写的。"""
    t = (text or "").strip()
    if not t:
        return True
    if any(p.search(t) for p in _SYSTEM_PATTERNS):
        return True
    flat = " ".join(t.lower().split())[:200]
    return any(hint in flat for hint, _ in _MULTILINE_HINTS)


def sysnoise_kind(text: str) -> str:
    """给系统噪音起个短标签（用于统计与抽样核对）。"""
    t = (text or "").strip()
    for p, tag in zip(_SYSTEM_PATTERNS,
                      ["approval", "timesample", "runtime-ctx", "goal-round",
                       "agent-msg", "subagent-report", "job-report", "compacted",
                       "sysreminder", "team", "system", "worktree", "elapsed", "empty"]):
        if p.search(t):
            return tag
    flat = " ".join(t.lower().split())[:200]
    for hint, tag in _MULTILINE_HINTS:
        if hint in flat:
            return tag
    return "?"


def _decompress(path: Path) -> str:
    import zstandard
    with open(path, "rb") as fh:
        return zstandard.ZstdDecompressor().stream_reader(fh).read().decode("utf-8", "replace")


def _fmt_time(ms) -> str:
    try:
        return datetime.fromtimestamp(float(ms) / 1000.0).astimezone().strftime("%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return ""


def _blocks(content) -> list[dict]:
    if isinstance(content, list):
        return [c for c in content if isinstance(c, dict)]
    if isinstance(content, dict):
        return [content]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _texts(content, keep_reasoning: bool) -> str:
    out: list[str] = []
    for b in _blocks(content):
        t = b.get("type")
        if t == "reasoning" and not keep_reasoning:
            continue
        if t in ("text", None, "output_text") or "text" in b:
            s = b.get("text")
            if isinstance(s, str) and s.strip():
                out.append(s.strip())
    return "\n\n".join(out)


def _tool_calls(content) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    for b in _blocks(content):
        if b.get("type") == "tool-call":
            calls.append((str(b.get("name") or "?"), str(b.get("arguments") or "")))
    return calls


def _clip(s: str, limit: int, full: bool) -> str:
    if full or limit <= 0 or len(s) <= limit:
        return s
    return s[:limit] + f"\n\n<!-- 省略 {len(s) - limit} 字符；`--full` 可看全文 -->"


def _load(path: Path) -> list[dict]:
    out = []
    for line in _decompress(path).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def render(path: Path, only: set[str], max_chars: int, full: bool,
           keep_reasoning: bool, with_tool_args: bool) -> tuple[str, dict]:
    events = _load(path)
    counts: dict[str, int] = {}
    lines: list[str] = []
    for ev in events:
        t = str(ev.get("type") or "")
        d = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        kind, who, text = "other", t or "?", ""

        if t == "user/message":
            kind = "user"
            who = "👤 用户"
            text = _texts(d.get("content"), keep_reasoning)
        elif t == "assistant/message":
            kind = "assistant"
            who = "🤖 DeepSeek"
            m = d.get("message") if isinstance(d.get("message"), dict) else d
            text = _texts(m.get("content"), keep_reasoning)
            calls = _tool_calls(m.get("content"))
            if calls and with_tool_args:
                for name, args in calls:
                    arg = args if full else args[:200]
                    text = (text + "\n\n" if text else "") + f"→ `{name}` {arg}"
            elif calls:
                names = ", ".join(n for n, _ in calls)
                text = (text + "\n\n" if text else "") + f"→ 调用：{names}"
        elif t == "tool/result":
            kind = "tool"
            m = d.get("message") if isinstance(d.get("message"), dict) else d
            who = "🔧 工具输出"
            text = _texts(m.get("content"), keep_reasoning)
        else:
            counts.setdefault("_skipped", 0)
            counts["_skipped"] += 1
            continue

        counts[kind] = counts.get(kind, 0) + 1
        if only and kind not in only:
            continue
        text = redact((text or "").strip())
        if kind == "user" and is_system_noise(text):
            tag = sysnoise_kind(text)
            counts[f"sysnoise:{tag}"] = counts.get(f"sysnoise:{tag}", 0) + 1
            continue
        if not text:
            continue
        ts = _fmt_time(ev.get("time"))
        lines.append(f"### {who}" + (f"  ·  {ts}" if ts else ""))
        lines.append("")
        lines.append(_clip(text, max_chars, full))
        lines.append("")
    return "\n".join(lines), counts


def find_sessions(workspace: str, want: str | None) -> list[Path]:
    d = SESSIONS_ROOT / workspace
    if not d.is_dir():
        return []
    got = sorted(d.glob("*/session.v4.jsonl.zstd"), key=lambda p: p.stat().st_mtime)
    if want:
        got = [p for p in got if want in p.parent.name]
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="导出 DSH 会话记录为 Markdown")
    ap.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    ap.add_argument("--session", default=None, help="只导某个 session-id")
    ap.add_argument("--include-subagents", action="store_true",
                    help="连子代理会话一起导（默认只导主会话：目录名以 session- 开头的那种）")
    ap.add_argument("--only", default="user,assistant",
                    help="逗号分隔：user,assistant,tool（默认 user,assistant）")
    ap.add_argument("--keep-reasoning", action="store_true", help="保留思维链块")
    ap.add_argument("--with-tool-args", action="store_true", help="助手消息里附上工具入参")
    ap.add_argument("--max-chars", type=int, default=2000)
    ap.add_argument("--full", action="store_true", help="等价于 --max-chars 0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    paths = find_sessions(args.workspace, args.session)
    if not paths:
        print(f"ERROR: 在 {SESSIONS_ROOT / args.workspace} 下没找到会话文件", file=sys.stderr)
        return 2
    if not args.include_subagents:
        main_only = [p for p in paths if p.parent.name.startswith("session-")]
        if main_only:
            paths = main_only

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    head = [
        "# DSH 对话记录导出（给 Codex 接手用）",
        "",
        f"- 导出时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}（UTC）",
        f"- 工作区标签：`{args.workspace}`",
        f"- 会话文件：{len(paths)} 个",
        f"- 过滤：`--only {args.only}`"
        + ("；保留思维链" if args.keep_reasoning else "；丢弃思维链")
        + ("" if args.full else f"；长消息截断到 {args.max_chars} 字符"),
        "- **敏感串已脱敏**（GitHub PAT / API key / 40 位十六进制串）",
        "",
        "> 本文件是**对话原文导出**，用于交代需求演变与决策过程；",
        "> 工程结论请以 `docs/24_变更交接记录.md` 与 `docs/13_风险登记与降级预案.md` 为准。",
        "",
        "---",
        "",
    ]
    chunks = list(head)
    total: dict[str, int] = {}
    for p in paths:
        body, counts = render(p, only, 0 if args.full else args.max_chars,
                              args.full, args.keep_reasoning, args.with_tool_args)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        chunks.append(f"## 会话 `{p.parent.name}`")
        chunks.append("")
        chunks.append(f"大小 {p.stat().st_size / 1024:.1f} KB；"
                      + "、".join(f"{k}={v}" for k, v in sorted(counts.items())))
        chunks.append("")
        chunks.append(body if body.strip() else "_（按过滤条件无可导出内容）_")
        chunks.append("")
        chunks.append("---")
        chunks.append("")

    out.write_text("\n".join(chunks) + "\n", encoding="utf-8", newline="\n")
    print(f"已写出：{out}")
    print("  事件统计 " + "、".join(f"{k}={v}" for k, v in sorted(total.items())))
    print(f"  体积 {out.stat().st_size / 1024:.0f} KB，{len(out.read_text(encoding='utf-8').splitlines())} 行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
