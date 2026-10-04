"""`tools/calibrate_serving.py` 的缺陷回归测试：ts≠none 时不得静默按 T=1 标定。

修过的真实缺陷（2026-10-04）
--------------------------
`main()` 里原本是：

    T = _read_temperature(...) if args.temperature else 1.0

也就是"没给 `--temperature` 就当成 T=1"。后果：`--ts tgt_oracle`（或 `src`）
在忘记给温度文件时**安静地按 T=1 完成全部标定**，并 `--write-config` 产出
一份自相矛盾的配置：

    temperature:
      file: null          <- 没有温度文件
      ts_setting: tgt_oracle   <- 却声称用 oracle 温度

服务端读这份配置时会退回 T=1，于是"演示温度校准效果"的意图完全落空，
而**全程没有任何报错**。

实测踩到：为前端演示生成变体配置时拿到 `file: null`，
若没顺手核对配置内容就会带着它去演示。

修法（两条一起）：
1. `--ts` 非 none 且没给 `--temperature` 时，按 `--run-id`（缺省用 onnx 的 stem）
   在 `artifacts/temperatures/` 下**自动定位**那份温度文件；
2. 定位不到就**退 4 并明确报错**，提示"若确实要 T=1 请显式写 --ts none"。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOL = "tools.calibrate_serving"


def _run(args: list[str]) -> subprocess.CompletedProcess:
    import os
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-X", "utf8", "-m", TOOL, *args],
                          cwd=str(REPO), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, timeout=600)


def test_ts_without_temperature_exits_4(tmp_path):
    """`--ts tgt_oracle` 且找不到温度文件时必须退 4，而不是静默 T=1。"""
    # 用一个不存在的 run_id，保证自动定位必然失败
    r = _run(["--onnx", "artifacts/models/25d7e8fa2e30-s0.onnx",
              "--ts", "tgt_oracle", "--run-id", "deadbeef-nope",
              "--split", "tgt_val"])
    assert r.returncode == 4, r.stdout + r.stderr
    out = r.stdout + r.stderr
    assert "需要温度文件" in out
    assert "--ts none" in out          # 报错必须给出正确的替代做法


def test_ts_without_temperature_does_not_write_config(tmp_path):
    """退 4 时不得留下半成品配置。"""
    cfg = tmp_path / "should_not_exist.yaml"
    r = _run(["--onnx", "artifacts/models/25d7e8fa2e30-s0.onnx",
              "--ts", "src", "--run-id", "deadbeef-nope",
              "--split", "tgt_val", "--write-config", str(cfg)])
    assert r.returncode == 4
    assert not cfg.exists(), "退 4 却写出了配置文件"


def test_ts_none_still_works_without_temperature():
    """`--ts none` 是合法的 T=1 路径，不应被上一条校验误伤。"""
    r = _run(["--onnx", "artifacts/models/25d7e8fa2e30-s0.onnx",
              "--ts", "none", "--split", "tgt_val", "--out", "nul"])
    # 0 = 成功；若环境缺 ONNX 则 2 也可接受，但绝不能是 4（"需要温度文件"）
    assert r.returncode != 4, r.stdout + r.stderr


@pytest.mark.skipif(
    not (REPO / "artifacts/temperatures").is_dir(),
    reason="没有 artifacts/temperatures（温度文件未产出）")
def test_ts_autodiscovers_temperature_file():
    """给了正确的 run_id 时应自动定位温度文件，且配置里 file 非 null、ts 一致。"""
    temps = sorted((REPO / "artifacts/temperatures").glob("*.json"))
    if not temps:
        pytest.skip("温度目录为空")
    rid = json.loads(temps[0].read_text(encoding="utf-8")).get("run_id")
    if not rid:
        pytest.skip("温度文件里没有 run_id")
    onnx = REPO / f"artifacts/models/{rid}.onnx"
    if not onnx.is_file():
        pytest.skip(f"缺 {onnx.name}")
    out = REPO / "artifacts/tables/_pytest_serving_autodiscover.json"
    cfg = REPO / "artifacts/tables/_pytest_app_autodiscover.yaml"
    try:
        r = _run(["--onnx", str(onnx), "--ts", "tgt_oracle", "--run-id", rid,
                  "--split", "tgt_val", "--out", str(out), "--write-config", str(cfg)])
        assert r.returncode == 0, r.stdout + r.stderr
        text = cfg.read_text(encoding="utf-8")
        assert "file: null" not in text, "自动定位生效了却仍写 file: null"
        assert "ts_setting: tgt_oracle" in text
    finally:
        for p in (out, cfg):
            p.unlink(missing_ok=True)
