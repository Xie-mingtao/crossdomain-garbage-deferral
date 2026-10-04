"""`tools/make_all.py` 的冒烟测试（不真跑子进程）。

`make_all` 的价值在于"论文素材一条命令重出"，最容易坏的地方是：
① 步骤列表/参数拼错；② 某步失败导致后续步骤被跳过（应继续但最终退非 0）；
③ `--only` / `--skip` 过滤算错。
"""

from __future__ import annotations

import pytest

from tools import make_all


def test_steps_constant_order_is_dependency_order():
    """index 必须最先（后续步骤都依赖产物索引），figures 最后。"""
    assert make_all.STEPS[0] == "index"
    assert make_all.STEPS[-1] == "figures"
    assert make_all.STEPS == ["index", "tables", "specs", "stats", "figures"]


def test_dry_run_succeeds_and_touches_every_step(capsys):
    code = make_all.main(["--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    for step in make_all.STEPS:
        assert f"[{step}]" in out
    assert "DRY-RUN" in out


def test_only_filters_steps(capsys):
    code = make_all.main(["--only", "tables,figures", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[tables]" in out and "[figures]" in out
    assert "[index]" not in out
    assert "[stats]" not in out


def test_skip_filters_steps(capsys):
    code = make_all.main(["--skip", "stats,specs", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[stats]" not in out and "[specs]" not in out
    assert "[tables]" in out and "[figures]" in out


def test_unknown_step_is_rejected(capsys):
    assert make_all.main(["--only", "nope", "--dry-run"]) == 2
    assert "非法步骤" in capsys.readouterr().out


def test_only_wins_over_skip(capsys):
    """同时给出时：--only 先收窄，--skip 再剔除。"""
    code = make_all.main(["--only", "tables,figures", "--skip", "figures", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[tables]" in out and "[figures]" not in out


def test_dry_run_prints_real_commands(capsys):
    """dry-run 必须打印将要执行的完整命令（含模块名），便于人工核对。"""
    make_all.main(["--only", "tables", "--dry-run", "--metrics-dir", "M", "--tables-dir", "T"])
    out = capsys.readouterr().out
    assert "tools.aggregate_results" in out
    assert "--metrics-dir M" in out and "--out T" in out


@pytest.mark.parametrize("step,module", [
    ("index", "tools.run_pipeline"),
    ("tables", "tools.aggregate_results"),
    ("specs", "tools.make_stats_specs"),
    ("stats", "tools.run_stats_specs"),
    ("figures", "tools.make_figures"),
])
def test_each_step_calls_the_expected_module(step, module, capsys):
    make_all.main(["--only", step, "--dry-run"])
    assert module in capsys.readouterr().out
