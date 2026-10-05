"""`app.fine4.FineHead` 的权重候选解析单测（D-20：不把 4 类粗模型塞进 12 类头）。"""

from __future__ import annotations

from app.fine4 import FineHead


def _cfg(tmp_path, **over):
    cfg = {
        "backbone": "gcnet_eb3",
        "run_id": "gcnet_eb3-s0",          # 四类粗模型的 run
        "fine_run_id": "",
        "fine_enabled": False,             # 测试只关心候选解析，不真装载
        "fine_runs_dir": str(tmp_path),
        "fine_models_dir": str(tmp_path / "models"),
    }
    cfg.update(over)
    return cfg


def _mk(tmp_path, name):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "best.pt").write_bytes(b"x")
    return d


def test_coarse_run_is_never_a_fine_candidate(tmp_path):
    """fine_run_id 为空时 run_id 会退回粗模型 run —— 必须被过滤掉。"""
    _mk(tmp_path, "gcnet_eb3-s0")
    h = FineHead(_cfg(tmp_path))
    assert h._torch_candidates() == []


def test_glob_fallback_finds_fine_runs(tmp_path):
    _mk(tmp_path, "gcnet_eb3-s0")
    _mk(tmp_path, "gcnet_eb3-s0-fine")
    h = FineHead(_cfg(tmp_path))
    assert [p.parent.name for p in h._torch_candidates()] == ["gcnet_eb3-s0-fine"]


def test_explicit_fine_run_id_is_used_first(tmp_path):
    _mk(tmp_path, "gcnet_eb3-s0-fine")
    _mk(tmp_path, "gcnet_eb3-s1-fine")
    h = FineHead(_cfg(tmp_path, fine_run_id="gcnet_eb3-s1-fine"))
    cands = [p.parent.name for p in h._torch_candidates()]
    assert cands[0] == "gcnet_eb3-s1-fine"
    assert "gcnet_eb3-s0-fine" not in cands


def test_fallback_run_is_preferred_over_run_id(tmp_path):
    _mk(tmp_path, "gcnet_eb3-s2-fine")
    h = FineHead(_cfg(tmp_path, fine_fallback_run="gcnet_eb3-s2-fine",
                      fine_run_id="gcnet_eb3-s1-fine"))
    assert [p.parent.name for p in h._torch_candidates()][:2] == ["gcnet_eb3-s2-fine",
                                                                 "gcnet_eb3-s1-fine"]


def test_disabled_head_reports_reason_and_never_loads(tmp_path):
    h = FineHead(_cfg(tmp_path))
    assert h.loaded is False
    assert "disabled" in (h.load_error or "")
    assert h.payload(None) is None
