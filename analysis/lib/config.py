"""配置加载、解析与 `config_hash` / `run_id`（契约 §6.1/§6.2）。

规则（不得擅改）：
- 配置文件禁止出现绝对路径：`data_root` / `artifacts_root` 两个变量由本模块注入；
- `config_hash = sha256(canonical)[:12]`，`canonical` 剔除 out_dir/log_dir/时间戳等非影响项；
- `run_id = f"{config_hash}-s{seed}"`。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 这些键不影响产物内容，禁止进入 config_hash（契约 §6.2）
NON_INFLUENTIAL_KEYS = {"out_dir", "log_dir", "created_at", "command", "notes_path"}


def project_path(p: str | Path) -> Path:
    """相对路径一律相对项目根（D:\\wood），保证 Windows/Colab 一致。"""
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """读取 YAML 配置；注入 data_root/artifacts_root 默认值；应用命令行覆盖。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    cfg = dict(raw)
    cfg.setdefault("data_root", "data")
    cfg.setdefault("artifacts_root", "artifacts")
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def resolve_config(cfg: dict, overrides: dict | None = None) -> dict:
    """返回用于 hash 的"已解析配置"（剔除非影响项 + 应用覆盖）。"""
    resolved = dict(cfg)
    if overrides:
        resolved.update({k: v for k, v in overrides.items() if v is not None})
    for k in NON_INFLUENTIAL_KEYS:
        resolved.pop(k, None)
    return resolved


def config_hash(resolved: dict) -> str:
    canonical = json.dumps(resolved, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def make_run_id(cfg_hash: str, seed: int) -> str:
    return f"{cfg_hash}-s{seed}"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_commit() -> str:
    """`git rev-parse HEAD`（工作区脏则 `+dirty`）；无 git 时返回 `nogit`。"""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, timeout=5)
        if head.returncode != 0:
            return "nogit"
        commit = head.stdout.strip()[:7]
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=5)
        return commit + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:                                      # noqa: BLE001
        return "nogit"

