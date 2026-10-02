#!/usr/bin/env bash
# M13 端到端冒烟（契约 §6.5 C11；Gate 1 判据）
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
exec "$PY" tools/run_smoke.py "$@"
