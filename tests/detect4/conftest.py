"""tests.detect4 专用夹具。

不用 pytest 的 tmp_path: 本仓库 pytest.ini 固定 --basetemp=.pytest_tmp, 而多个协作者会
并发跑 pytest, pytest 在会话开始时会 rm_rf 该 basetemp, 导致正在运行的会话里临时文件
被删除 (实际踩到 PIL FileNotFoundError / fixture ERROR)。因此这里把临时目录放到
仓库内 .tmp/det4_tests/<uuid> (已在 .gitignore 的 .tmp/ 下), 每个测试独立且互不干扰。
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

TEMP_ROOT = Path(__file__).resolve().parents[2] / ".tmp" / "det4_tests"


@pytest.fixture()
def tmp_dir():
    path = TEMP_ROOT / uuid.uuid4().hex[:12]
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
