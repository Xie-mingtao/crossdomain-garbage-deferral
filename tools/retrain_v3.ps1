# tools/retrain_v3.ps1 - D-24/D-27 full chain:
#   extra datasets -> v3 pool -> retrain coarse+fine -> export ONNX -> rebuild kNN bank
#   -> recalibrate (with fusion-weight search) + write config -> restart serve
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\retrain_v3.ps1
# ASCII only: PowerShell 5.1 parses non-ASCII script bytes as ANSI.
# Training uses the GPU venv; pool build / bank / calibration use the CPU conda env
# (onnxruntime only needs CPU).
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$CPU = 'C:\Users\13399\anaconda3\envs\wood\python.exe'
$GPU = 'D:\wood\_venv\gpu\Scripts\python.exe'
$LOG = 'D:\wood\artifacts\clf4r\logs\retrain_v3.log'
$PORT = 5080
Set-Location 'D:\wood'

function W($m) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
  Add-Content -Path $LOG -Value $line -Encoding UTF8
  Write-Output $line
}
function Run($exe, $argline) {
  W ("run {0} {1}" -f $exe, $argline)
  $a = $argline -split ' '
  & $exe @a 2>&1 | ForEach-Object { W $_ }
  $rc = $LASTEXITCODE
  W ("  exit={0}" -f $rc)
  return $rc
}

$COARSE_RUN = 'artifacts/clf4r/runs/gcnet_eb3-s0v3'
$FINE_RUN   = 'artifacts/clf4r/runs/gcnet_eb3-s0v3-fine'
$COARSE_ONNX = 'artifacts/clf4/models/gcnet_eb3v3.onnx'
$FINE_ONNX   = 'artifacts/clf4/models/gcnet_eb3v3-fine.onnx'
$BANK        = 'artifacts/clf4/knn/bank_v3.npz'

W '=== step 1/7 extract ==='
Run $CPU '-m tools.extract_datasets --which all'

W '=== step 2/7 build pool v3 ==='
Run $CPU '-m tools.build_pool_v3'

W '=== step 3/7 train coarse (4-class) ==='
Run $GPU "-m clf4.train --model gcnet_eb3 --samples data4/splits/samples4v3.csv --raw . --out $COARSE_RUN --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda"

W '=== step 4/7 train fine (12-class appendix, init from coarse) ==='
Run $GPU "-m clf4.train --fine --model gcnet_eb3 --samples data4/splits/samples4v3.csv --raw . --out $FINE_RUN --init-weights $COARSE_RUN/best.pt --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda"

W '=== step 5/7 export ONNX (dual output logits+embedding) ==='
Run $CPU "-m clf4.export_onnx --model gcnet_eb3 --weights $COARSE_RUN/best.pt --out $COARSE_ONNX --n-classes 4"
Run $CPU "-m clf4.export_onnx --model gcnet_eb3 --weights $FINE_RUN/best.pt --out $FINE_ONNX --n-classes 12"

W '=== step 6/7 rebuild kNN bank (excludes every eval sha1) ==='
Run $CPU "-m tools.build_knn_bank --samples data4/splits/samples4v3.csv --onnx $COARSE_ONNX --out $BANK"

W '=== step 7/7 recalibrate: search fusion weights on CALIB domains only, then write config ==='
# NOTE: --search-weights is mandatory here; without it --write-config updates tau only and
# the new weights would never reach the service (the D-22/D-25 class of drift).
Run $CPU "-m tools.calibrate_evidence --objective acc-floor --onnx $COARSE_ONNX --fine-onnx $FINE_ONNX --bank $BANK --calib realwaste_split:val,garbage12:val@0,taco:val@0,household30:val@0 --report realwaste_split:test,taco:val@1,household30:test,trashbox:test --search-weights --write-config --run-id gcnet_eb3-s0v3 --fine-run-id gcnet_eb3-s0v3-fine"

W '=== restart serve so the new config is read (watchdog respawns within 2 min) ==='
$listen = Get-NetTCPConnection -LocalPort $PORT -State Listen -ErrorAction SilentlyContinue
if ($listen) {
  foreach ($c in $listen) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }
  W ("stopped pid(s) " + (($listen | ForEach-Object { $_.OwningProcess }) -join ','))
} else {
  W 'no listener on port; nothing to stop'
}
W 'queue done'
