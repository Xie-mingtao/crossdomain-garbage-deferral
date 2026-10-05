# tools/clf4_finalize_watch.ps1 - run the clf4 finalize pipeline ONCE, after the training queue is done.
# Registered as scheduled task wood_clf4_finalize (every 5 min). Idempotent by flags:
#   - exit unless artifacts/clf4/logs/queue_done.flag exists   (all training finished)
#   - exit if     artifacts/clf4/logs/finalize_done.flag exists (already finished)
#   - writes finalize_done.flag only when the pipeline exits 0
# Disable:          schtasks /Change /TN wood_clf4_finalize /DISABLE
# Skip TACO detect: create artifacts/clf4/logs/finalize_skip_detect.flag  (then it runs finalize only)
param([string]$Root = "D:\wood")
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$queueDone = Join-Path $logDir "queue_done.flag"
$finDone = Join-Path $logDir "finalize_done.flag"
$skipDetect = Join-Path $logDir "finalize_skip_detect.flag"
$log = Join-Path $logDir "finalize.log"
function L($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }
if (-not (Test-Path $queueDone)) { exit 0 }
if (Test-Path $finDone) { exit 0 }
$mtx = New-Object System.Threading.Mutex($false, "Global\wood_clf4_finalize_lock")
$owned = $false
try { $owned = $mtx.WaitOne(0) } catch { $owned = $false }
if (-not $owned) { exit 0 }
try {
  $py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
  $cliArgs = @("-m", "tools.clf4_finalize")
  if (-not (Test-Path $skipDetect)) { $cliArgs += "--detect" }
  Set-Location $Root
  L ("finalize start: " + ($cliArgs -join " "))
  & $py @cliArgs 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  $rc = $LASTEXITCODE
  L "finalize rc=$rc"
  if ($rc -eq 0) { Set-Content -Path $finDone -Value (Get-Date -Format "o") -Encoding ASCII }
} finally {
  try { $mtx.ReleaseMutex() } catch { }
  $mtx.Dispose()
}
