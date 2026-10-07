# tools/retrain_v3.ps1 - full chain (D-24 / D-27 / D-32):
#   extra datasets -> v3 pool -> retrain coarse+fine -> export ONNX -> rebuild kNN bank
#   -> recalibrate (with fusion-weight search) + write config -> restart serve
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\retrain_v3.ps1 [-Tag v3] [-SkipPool] [-SkipTrain] [-SkipBank]
#
# ASCII only: PowerShell 5.1 parses non-ASCII script bytes as ANSI.
#
# D-32 fix (this file):
#   clf4.train writes to <out>/runs/<run_id> and run_id = "<model>-s<seed>"[-fine].
#   The previous version passed --out artifacts/clf4r/runs/gcnet_eb3-s0v3, so the weights
#   landed at artifacts/clf4r/runs/gcnet_eb3-s0v3/runs/gcnet_eb3-s0/best.pt while steps 4-7
#   looked in artifacts/clf4r/runs/gcnet_eb3-s0v3/best.pt -> the chain broke at step 4 on
#   2026-10-06. We now pass the SHARED root --out artifacts/clf4r plus --tag <TAG>, so
#   run_id already carries the version suffix and the run dir lands where we expect.
#   Every downstream step asserts its input file exists before running.
param(
  [string]$Tag = 'v3',
  [switch]$SkipPool,
  [switch]$SkipTrain,
  [switch]$SkipBank,
  [int]$Port = 5080,
  [switch]$SkipRestart,
  # D-52: step 7 (calibrate_evidence --objective acc-floor --write-config) collapses
  # tau_conf to the grid floor and rewrites fuse_w_*. When the gate has been
  # calibrated separately (tools/calibrate_gate4.py) that step must not run.
  [switch]$SkipCalib
)
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$CPU = 'C:\Users\13399\anaconda3\envs\wood\python.exe'
$GPU = 'D:\wood\_venv\gpu\Scripts\python.exe'
$LOG = 'D:\wood\artifacts\clf4r\logs\retrain_v3.log'
$PORT = $Port
Set-Location 'D:\wood'

function W($m) {
  # Write-Host (NOT Write-Output): W() is called from inside Run(), and anything
  # written to the pipeline is appended to Run()'s return value. That made $rc an
  # array, so `if ($rc -ne 0)` evaluated to a non-empty array (truthy) and the chain
  # aborted with a bogus "FATAL: coarse ONNX export exit=0" at 2026-10-06 20:51.
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
  Add-Content -Path $LOG -Value $line -Encoding UTF8
  Write-Host $line
}
function Run($exe, $argline) {
  W ("run {0} {1}" -f $exe, $argline)
  $a = $argline -split ' '
  & $exe @a 2>&1 | ForEach-Object { W $_ }
  $rc = $LASTEXITCODE
  W ("  exit={0}" -f $rc)
  return $rc
}

$ROOT       = 'artifacts/clf4r'
$SAMPLES    = 'data4/splits/samples4v3.csv'
$COARSE_RUN = "$ROOT/runs/gcnet_eb3-s0$Tag"
$FINE_RUN   = "$ROOT/runs/gcnet_eb3-s0$Tag-fine"
$COARSE_PT  = "$COARSE_RUN/best.pt"
$FINE_PT    = "$FINE_RUN/best.pt"
$COARSE_ONNX = "artifacts/clf4/models/gcnet_eb3$Tag.onnx"
$FINE_ONNX   = "artifacts/clf4/models/gcnet_eb3$Tag-fine.onnx"
$BANK        = "artifacts/clf4/knn/bank_$Tag.npz"

W "=== chain start (tag=$Tag root=$ROOT) ==="

if (-not $SkipPool) {
  W '=== step 1/7 extract ==='
  Run $CPU '-m tools.extract_datasets --which all'
  W '=== step 2/7 build pool ==='
  Run $CPU '-m tools.build_pool_v3'
} else {
  W '=== step 1-2/7 skipped (SkipPool) ==='
}
if (-not (Test-Path -LiteralPath $SAMPLES)) { W "FATAL: samples missing: $SAMPLES"; exit 3 }

if (-not $SkipTrain) {
  W '=== step 3/7 train coarse (4-class) ==='
  $rc = Run $GPU "-m clf4.train --model gcnet_eb3 --samples $SAMPLES --raw . --out $ROOT --tag $Tag --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda"
  if ($rc -ne 0) { W "FATAL: coarse training exit=$rc"; exit 3 }
}
if (-not (Test-Path -LiteralPath $COARSE_PT)) { W "FATAL: coarse weights missing: $COARSE_PT"; exit 3 }

if (-not $SkipTrain) {
  W '=== step 4/7 train fine (12-class appendix, init from coarse) ==='
  $rc = Run $GPU "-m clf4.train --fine --model gcnet_eb3 --samples $SAMPLES --raw . --out $ROOT --tag $Tag --init-weights $COARSE_PT --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda"
  if ($rc -ne 0) { W "WARN: fine training exit=$rc (continuing without the 12-class head)" }
}

W '=== step 5/7 export ONNX (dual output logits+embedding) ==='
$rc = Run $CPU "-m clf4.export_onnx --model gcnet_eb3 --weights $COARSE_PT --out $COARSE_ONNX --n-classes 4"
if ($rc -ne 0) { W "FATAL: coarse ONNX export exit=$rc"; exit 3 }
$HAVE_FINE = $false
if (Test-Path -LiteralPath $FINE_PT) {
  $rc = Run $CPU "-m clf4.export_onnx --model gcnet_eb3 --weights $FINE_PT --out $FINE_ONNX --n-classes 12"
  if ($rc -eq 0) { $HAVE_FINE = $true } else { W "WARN: fine ONNX export exit=$rc" }
} else {
  W "WARN: no fine weights at $FINE_PT - skipping 12-class export"
}

if ($SkipBank) {
  W "=== step 6/7 skipped (SkipBank): reusing $BANK ==="
  if (-not (Test-Path -LiteralPath $BANK)) { W "FATAL: bank missing but SkipBank given: $BANK"; exit 3 }
} else {
  W '=== step 6/7 rebuild kNN bank (excludes every eval sha1) ==='
  $rc = Run $CPU "-m tools.build_knn_bank --onnx $COARSE_ONNX --out $BANK --samples $SAMPLES"
  if ($rc -ne 0) { W "FATAL: kNN bank exit=$rc"; exit 3 }
}

if ($SkipCalib) {
  W '=== step 7/7 skipped (SkipCalib): tau_*/fuse_w_* left as-is ==='
} else {
W '=== step 7/7 recalibrate: search fusion weights on CALIB domains only, then write config ==='
# --search-weights is mandatory here; without it --write-config updates tau only and the new
# weights never reach the service (the D-22/D-25 class of drift).
$fineArg = ''
if ($HAVE_FINE) { $fineArg = "--fine-onnx $FINE_ONNX --fine-run-id gcnet_eb3-s0$Tag-fine" }
$rc = Run $CPU "-m tools.calibrate_evidence --objective acc-floor --onnx $COARSE_ONNX $fineArg --bank $BANK --calib realwaste_split:val,garbage12:val@0,taco:val@0,household30:val@0 --report realwaste_split:test,taco:val@1,household30:test,trashbox:test --search-weights --write-config --run-id gcnet_eb3-s0$Tag"
if ($rc -ne 0) { W "FATAL: calibration exit=$rc"; exit 3 }
}

if ($SkipRestart) {
  # D-51: config is on disk but the running service still holds the OLD model. Use this
  # switch when the demo must not blink (public tunnel) and restart it by hand later.
  W '=== serve restart skipped (SkipRestart): running service still uses the old config ==='
} else {
  W '=== restart serve so the new config is read ==='
  # D-51 fix: the old block killed the port listener and relied on a scheduled-task
  # watchdog to respawn it. That watchdog is not always registered, so the demo could
  # stay dead after a chain run. New behaviour: kill the listener by PID read from
  # netstat, then immediately relaunch through tools/serve_demo.ps1 (idempotent).
  $pat = ':' + $PORT + ' '
  $pids = @()
  foreach ($l in (& netstat.exe -ano | Select-String -SimpleMatch $pat | Select-String -SimpleMatch 'LISTENING')) {
    $tok = ($l.ToString() -split '\s+') | Where-Object { $_ -ne '' }
    if ($tok.Count -ge 5) { $pids += $tok[$tok.Count - 1] }
  }
  $pids = $pids | Sort-Object -Unique
  if ($pids.Count -gt 0) {
    foreach ($procId in $pids) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue }
    W ('stopped pid(s) ' + ($pids -join ','))
    Start-Sleep -Seconds 3
  } else {
    W 'no listener on port; nothing to stop'
  }
  Run 'powershell.exe' ('-NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\serve_demo.ps1 -Root D:\wood -Port ' + $PORT)
  Start-Sleep -Seconds 25
}
W "=== chain done (tag=$Tag, fine=$HAVE_FINE) ==="