# tools/serve_demo.ps1 - keep the demo dashboard server alive (Task Scheduler, every 2 min). ASCII only.
param(
  [string]$Root = "D:\wood",
  [int]$Port = 5080,
  [string]$Config = "configs/app.yaml"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
$tmp = Join-Path $Root ".tmp"
New-Item -ItemType Directory -Force $tmp | Out-Null
$listen = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listen) { exit 0 }
Set-Location $Root
Start-Process -FilePath $py -ArgumentList @("-m","app.serve","--config",$Config,"--port","$Port") -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $tmp "serve_demo.log") -RedirectStandardError (Join-Path $tmp "serve_demo.err") | Out-Null
for ($i = 0; $i -lt 20; $i++) {
  Start-Sleep -Seconds 3
  if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { break }
}
while ($true) {
  Start-Sleep -Seconds 20
  if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { break }
}
exit 0
