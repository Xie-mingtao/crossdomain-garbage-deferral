# tools/lite_watchdog.ps1 - single-instance keeper for lite_queue (Task Scheduler every 3 min)
param([string]$Root = "D:\wood")
$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
if (Test-Path (Join-Path $logDir "lite_done.flag")) { exit 0 }
if (Test-Path (Join-Path $logDir "lite_stop.flag")) { exit 0 }
$mtx = New-Object System.Threading.Mutex($false, "Global\wood_lite_queue_lock")
$owned = $false
try { $owned = $mtx.WaitOne(0) } catch { $owned = $false }
if (-not $owned) { exit 0 }
try {
  $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*tools.train_lite*" }
  if ($running) { exit 0 }
  $queueShell = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*tools\lite_queue.ps1*" }
  if ($queueShell) { exit 0 }
  Add-Content -Path (Join-Path $logDir "lite_watchdog.log") -Value ("[{0}] start" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -Encoding utf8
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "tools\lite_queue.ps1")
} finally { try { $mtx.ReleaseMutex() } catch { } ; $mtx.Dispose() }
