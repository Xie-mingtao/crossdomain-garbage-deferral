# tools/serve_demo.ps1 - single-shot ensure the demo server is listening on $Port.
# Registered as scheduled task wood_serve (repeat every 2 min). ASCII only.
#
# History (D-43): the previous version used Get-NetTCPConnection, which throws in
# some (sandboxed / restricted-token) contexts. The throw made the port check
# always report "nothing listening", and the task then tried to spawn a second
# server that could not bind -> the demo went down and never came back.
# Fix: detect the listener with `netstat -ano` (works everywhere) and spawn
# detached with a cmd fallback if Start-Process fails.
param(
  [string]$Root = "D:\wood",
  [int]$Port = 5080,
  [string]$Config = "configs/app.yaml"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py  = Join-Path $Root "_venv\gpu\Scripts\python.exe"
$tmp = Join-Path $Root ".tmp"
New-Item -ItemType Directory -Force $tmp | Out-Null
if (-not (Test-Path $py)) { exit 3 }

$pat = ":" + $Port + " "
$listen = (& netstat.exe -ano | Select-String -SimpleMatch $pat | Select-String -SimpleMatch "LISTENING" | Select-Object -First 1)
if ($listen) { exit 0 }

Set-Location $Root
$log = Join-Path $tmp "serve_demo.log"
$err = Join-Path $tmp "serve_demo.err"
$argList = @("-m", "app.serve", "--config", $Config, "--port", "$Port")
$ok = $false
try {
  $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $Root `
        -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
  if ($p) { $ok = $true }
} catch { $ok = $false }
if (-not $ok) {
  $cmd = "`"$py`" -m app.serve --config `"$Config`" --port $Port >> `"$log`" 2>> `"$err`""
  & cmd.exe /c ("start `"`" /b " + $cmd) | Out-Null
}
exit 0
