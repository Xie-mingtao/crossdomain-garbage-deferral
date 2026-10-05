# tools/clf4_queue.ps1 - sequential training queue for 5 models x N seeds (unattended, resumable)
# ASCII only: PowerShell 5.1 parses non-ASCII script bytes as ANSI.
param(
  [string]$Models = "gcnet_eb3,efficientnet_b3,efficientnet_b0,resnet50,mobilenet_v3_large",
  [string]$Seeds = "0,1,2",
  [switch]$FineMain,
  [string]$Root = "D:\wood"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$doneFlag = Join-Path $logDir "queue_done.flag"
$stopFlag = Join-Path $logDir "queue_stop.flag"
if (Test-Path $stopFlag) { Write-Output "stop flag present; exiting"; exit 0 }
Remove-Item $doneFlag -ErrorAction SilentlyContinue
$stamp = Get-Date -Format "yyyyMMddTHHmmssZ"
$log = Join-Path $logDir "queue_$stamp.log"
Set-Content -Path (Join-Path $logDir "queue_current.txt") -Value $log -Encoding ASCII
Set-Content -Path (Join-Path $logDir "queue_pid.txt") -Value $PID -Encoding ASCII
function Say($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) -Encoding utf8 }
Set-Location $Root
$first = $Models.Split(",")[0].Trim()
Say "queue start models=$Models seeds=$Seeds fine=$FineMain pid=$PID"
$abort = $false
$stopped = $false
foreach ($m0 in $Models.Split(",")) {
  $m = $m0.Trim()
  if (-not $m) { continue }
  if (Test-Path $stopFlag) { Say "stop flag -> pause loop"; $stopped = $true; break }
  $extra = @()
  if ($FineMain -and $m -eq $first) { $extra += "--fine-main" }
  $attempt = 0
  while ($true) {
    $attempt++
    Say "=== model $m (attempt $attempt) ==="
    & $py -m tools.clf4_run_all --models $m --seeds $Seeds --skip-existing @extra 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
    $rc = $LASTEXITCODE
    Say "model $m rc=$rc"
    if ($rc -eq 0) { break }
    if ($attempt -ge 3) { Say "model $m failed 3 times -> ABORT queue (no model skipping)"; $abort = $true; break }
    Say "model $m failed -> retry in 60s"
    Start-Sleep -Seconds 60
  }
  if ($abort) { break }
  if (Test-Path $stopFlag) { Say "stop flag -> pause loop"; $stopped = $true; break }
  & $py -m clf4.evaluate 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  Say "evaluate rc=$LASTEXITCODE"
}
if ($abort) { Say "queue ABORTED (see log)" }
elseif ($stopped) { Say "queue PAUSED by stop flag (no done flag; watchdog will resume after the flag is removed)" }
else { Say "queue done"; Set-Content -Path $doneFlag -Value (Get-Date -Format "o") -Encoding ASCII }
