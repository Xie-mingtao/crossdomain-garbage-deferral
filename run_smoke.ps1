# M13 端到端冒烟（Windows 等价入口；契约 C11 的 bash 版为 run_smoke.sh）
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $py tools/run_smoke.py @args
exit $LASTEXITCODE
