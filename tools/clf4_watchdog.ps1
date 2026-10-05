# tools/clf4_watchdog.ps1 - single-instance keeper for the clf4 training queue (Task Scheduler, every 3 min)
# ASCII only: PowerShell 5.1 parses non-ASCII script bytes as ANSI.
param([string]$Root = "D:\wood")
$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$doneFlag = Join-Path $logDir "queue_done.flag"
$stopFlag = Join-Path $logDir "queue_stop.flag"
$wdLog = Join-Path $logDir "watchdog.log"
function WLog($m) { Add-Content -Path $wdLog -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }
if (Test-Path $stopFlag) { exit 0 }
if (Test-Path $doneFlag) { exit 0 }
$mtx = New-Object System.Threading.Mutex($false, "Global\wood_clf4_queue_lock")
$owned = $false
try { $owned = $mtx.WaitOne(0) } catch { $owned = $false }
if (-not $owned) { WLog "another watchdog holds the lock -> exit"; exit 0 }
try {
  $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*clf4_run_all*" }
  if ($running) { WLog "queue python already running -> exit"; exit 0 }
  WLog "queue not running -> starting"
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\clf4_queue.ps1") -FineMain
  WLog "queue process exited rc=$LASTEXITCODE"
} finally {
  try { $mtx.ReleaseMutex() } catch { }
  $mtx.Dispose()
}
