"""D-22 回归：app/serve.py 的 classifier4 白名单不得再静默丢键。

背景（真实缺陷）：configs/app.yaml 写了 ``evidence_fusion: true`` 与
``knn_bank: artifacts/clf4/knn/bank_r.npz``，但 ``load_app_config`` 用显式白名单
重建 classifier4 段，没把 D-21 的 10 个键抄进去 —— 于是服务端 ``cfg.get(...)``
全部落回默认值，融合被静默关闭、kNN 退化成旧库。文档/配置说一套、运行时做另一套，
且没有任何报错。

本测试用「源码扫读 + 结构比对」把这类缺陷钉死：
``Classifier4Service`` 从 cfg 读的每一个键，``load_app_config`` 都必须给出来。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLASSIFY4 = REPO / "app" / "classify4.py"

# Classifier4Service 里对 cfg 的两种读法
RE_SELF = re.compile(r'self\.cfg\["([a-z0-9_]+)"\]')
RE_GET = re.compile(r'cfg\.get\(\s*"([a-z0-9_]+)')

YAML_ALL = """\
model:
  method: msp
  run_id: "t"
  onnx_path: artifacts/models/t.onnx
  backbone: efficientnet_b0
  image_size: 224
  preprocess: resize224_centercrop_imagenet_norm
temperature:
  file: null
  ts_setting: none
deferral:
  threshold: 0.5
  entropy_threshold: 1.6
server:
  host: 127.0.0.1
  port: 5000
  max_content_mb: 10
classifier4:
  enabled: true
  onnx_path: artifacts/clf4/models/gcnet_eb3r.onnx
  run_id: "gcnet_eb3-s0r"
  backbone: "gcnet_eb3"
  image_size: 224
  tau_conf: 0.9309
  tau_entropy: 0.5232
  memory_accept_cos: 0.90
  memory_hint_cos: 0.95
  memory_margin: 0.02
  memory_novelty_cos: 0.55
  calibrated: true
  review_dir: artifacts/review
  fine_enabled: true
  fine_run_id: "gcnet_eb3-s0-fine"
  fine_onnx_path: artifacts/clf4/models/gcnet_eb3r-fine.onnx
  fine_fallback_run: gcnet_eb3-s0-fine
  detect_enabled: true
  detect_weights: artifacts/clf4/models/detect4_taco.pt
  detect_image_size: 320
  detect_score_threshold: 0.35
  detect_max_items: 20
  evidence_fusion: true
  knn_enabled: true
  knn_bank: artifacts/clf4/knn/bank_r.npz
  knn_mode: balanced
  knn_k: 15
  knn_per_class: 3
  knn_pool: 100
  fuse_w_coarse: 0.35
  fuse_w_fine: 0.35
  fuse_w_knn: 1.0
"""


def _keys_read_from_cfg() -> set:
    src = CLASSIFY4.read_text(encoding="utf-8")
    start = src.index("class Classifier4Service")
    body = src[start:]
    return set(RE_SELF.findall(body)) | set(RE_GET.findall(body))


def _served_config(tmp_path):
    from app.serve import load_app_config
    f = tmp_path / "app.yaml"
    f.write_text(YAML_ALL, encoding="utf-8")
    return load_app_config(f)


def test_every_cfg_key_used_by_service_is_whitelisted(tmp_path):
    cfg = _served_config(tmp_path)["classifier4"]
    missing = sorted(k for k in _keys_read_from_cfg() if k not in cfg)
    assert not missing, (
        "app/serve.py 的 classifier4 白名单丢了这些键（服务端会静默落回默认值）："
        + ", ".join(missing))


def test_fusion_keys_survive_parsing(tmp_path):
    c4 = _served_config(tmp_path)["classifier4"]
    assert c4["evidence_fusion"] is True
    assert c4["knn_bank"] == "artifacts/clf4/knn/bank_r.npz"
    assert c4["knn_mode"] == "balanced"
    assert c4["knn_k"] == 15 and c4["knn_per_class"] == 3 and c4["knn_pool"] == 100
    assert c4["fuse_w_coarse"] == pytest.approx(0.35)
    assert c4["fuse_w_fine"] == pytest.approx(0.35)
    assert c4["fuse_w_knn"] == pytest.approx(1.0)
    assert c4["detector_enabled"] is True
    assert c4["detector_checkpoint_path"] == "artifacts/clf4/models/detect4_taco.pt"
    assert c4["detector_image_size"] == 320
    assert c4["detector_conf"] == pytest.approx(0.35)
    assert c4["detector_max_items"] == 20


def test_bad_knn_mode_rejected(tmp_path):
    from app.serve import ConfigError, load_app_config
    f = tmp_path / "bad.yaml"
    f.write_text(YAML_ALL.replace("knn_mode: balanced", "knn_mode: nearest"), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_app_config(f)


def test_zero_fuse_weights_rejected(tmp_path):
    from app.serve import ConfigError, load_app_config
    f = tmp_path / "z.yaml"
    f.write_text(YAML_ALL.replace("fuse_w_coarse: 0.35", "fuse_w_coarse: 0")
                          .replace("fuse_w_fine: 0.35", "fuse_w_fine: 0")
                          .replace("fuse_w_knn: 1.0", "fuse_w_knn: 0"), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_app_config(f)


def test_live_app_yaml_passes_the_guard():
    """仓库里真实的 configs/app.yaml 也必须过同一道关。"""
    repo_yaml = REPO / "configs" / "app.yaml"
    if not repo_yaml.is_file():
        pytest.skip("configs/app.yaml 不在")
    from app.serve import load_app_config
    cfg = load_app_config(repo_yaml)["classifier4"]
    missing = sorted(k for k in _keys_read_from_cfg() if k not in cfg)
    assert not missing, "configs/app.yaml -> 白名单丢键：" + ", ".join(missing)