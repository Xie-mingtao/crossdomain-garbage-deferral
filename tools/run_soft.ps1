# tools/run_soft.ps1 - 为蒸馏生成教师软标签（EB0 s0/s1）；由计划任务 wood_soft 调用
param([string]$Root = "D:\wood")
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "_venv\gpu313\Scripts\python.exe"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "soft.log"
$done = Join-Path $logDir "soft_done.flag"
Remove-Item $done -ErrorAction SilentlyContinue
Set-Location $Root
$env:PYTHONPATH = $Root
foreach ($run in @("efficientnet_b0-s1-mt", "efficientnet_b0-s0-mt")) {
  Add-Content -Path $log -Value ("[{0}] make_soft {1}" -f (Get-Date -Format "HH:mm:ss"), $run) -Encoding utf8
  & $py -m tools.make_soft --teacher ("artifacts/clf4/runs/" + $run) --out artifacts/clf4/soft --batch 64 --workers 0 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  Add-Content -Path $log -Value ("[{0}] rc={1}" -f (Get-Date -Format "HH:mm:ss"), $LASTEXITCODE) -Encoding utf8
}
Add-Content -Path $log -Value "soft done" -Encoding utf8
Set-Content -Path $done -Value (Get-Date -Format "o") -Encoding ASCII
