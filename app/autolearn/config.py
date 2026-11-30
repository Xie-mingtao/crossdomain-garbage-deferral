"""app.autolearn.config - 自动学习闭环配置加载（configs/autolearn.yaml；缺失时用内置默认值）。

只做两件事：读 YAML + 与内置默认值深合并。不定义任何阈值语义（阈值语义在
labeling / tools 中显式引用配置键），避免配置与代码各说一套。
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["DEFAULT_CONFIG_PATH", "DEFAULTS", "load_config", "class_keywords"]

DEFAULT_CONFIG_PATH = "configs/autolearn.yaml"

_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict = {
    "enabled": True,
    "schedule": {"daily": "00:05", "idle_interval_minutes": 30},
    "channels": {"local": True, "huggingface": True,
                 "huggingface_download": True, "modelscope": True,
                 "zenodo": True, "github": True, "openverse": True,
                 "wikimedia": True},
    "thresholds": {"conf": 0.80, "conf_b": 0.60, "fine_conf": 0.50, "slow_factor": 3.0,
                   "max_per_class": 60, "daily_download_cap": 300,
                   "purity_min": 0.30},
    "network": {"timeout_s": 20.0, "max_bytes": 8388608, "rate_limit_s": 1.0,
                "user_agent": "wood-thesis-research"},
    "store": {"db_path": "artifacts/autolearn/autolearn.db",
              "raw_dir": "artifacts/autolearn/raw"},
    "image": {
        "t1_onnx": "artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx",
        "t2_onnx": "artifacts/clf4/models/efficientnet_b0-s1-mt-fp16.onnx",
        "size": 224,
    },
    "splits_csv": "data4/splits/samples4v3.csv",
    "classes": {},
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve_path(path: str | Path | None) -> Path:
    p = Path(path or DEFAULT_CONFIG_PATH)
    if p.is_absolute() or p.is_file():
        return p
    q = _REPO_ROOT / p
    return q if q.is_file() else p


def load_config(path: str | Path | None = None) -> dict:
    """读取配置并与 DEFAULTS 深合并；文件不存在返回默认值（不抛错）。

    YAML 语法错误会抛 ValueError（配置写坏必须显式失败，不能静默用默认值）。
    """
    p = _resolve_path(path)
    cfg = _deep_merge(DEFAULTS, {})
    if not p.is_file():
        return cfg
    try:
        import yaml
    except Exception as exc:                                        # noqa: BLE001
        raise ValueError("缺少 PyYAML，无法读取 " + str(p) + "：" + str(exc))
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except Exception as exc:                                        # noqa: BLE001
        raise ValueError("配置文件解析失败 " + str(p) + "：" + str(exc))
    if data is None:
        return cfg
    if not isinstance(data, dict):
        raise ValueError("配置文件顶层必须是映射: " + str(p))
    return _deep_merge(cfg, data)


def class_keywords(cfg: dict, name: str) -> list:
    """某个类别的检索关键词；未配置时退回 [类别名]（空结果不代表失败）。"""
    classes = (cfg or {}).get("classes") or {}
    raw = classes.get(name)
    if raw is None:
        return [str(name)]
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for k in raw:
        k = str(k).strip()
        if k and k not in out:
            out.append(k)
    return out or [str(name)]
