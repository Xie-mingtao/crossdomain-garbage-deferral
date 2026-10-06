# tools/retrain_v3.ps1 - D-24 全链路：扩样数据 -> v3 训练池 -> 重训 -> 建库 -> 重标定 -> 重启服务
# 用法: powershell -NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\retrain_v3.ps1
# 说明: 训练用 GPU venv；建库/标定用 CPU conda env `wood`（onnxruntime）。
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$CPU = 'C:\Users\13399\anaconda3\envs\wood\python.exe'
$GPU = 'D:\wood\_venv\gpu\Scripts\python.exe'
$LOG = 'D:\wood\artifacts\clf4r\logs\retrain_v3.log'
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
  W ("  exit={0}" -f $LASTEXITCODE)
  return $LASTEXITCODE
}

W '=== step 1/6 extract ==='
Run $CPU '-m tools.extract_datasets --which all'

W '=== step 2/6 build pool v3 ==='
Run $CPU '-m tools.build_pool_v3'

W '=== step 3/6 train coarse ==='
Run $GPU '-m clf4.train --model gcnet_eb3 --samples data4/splits/samples4v3.csv --raw . --out artifacts/clf4r/runs/gcnet_eb3-s0v3 --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda'

W '=== step 4/6 train fine (init from coarse) ==='
Run $GPU '-m clf4.train --fine --model gcnet_eb3 --samples data4/splits/samples4v3.csv --raw . --out artifacts/clf4r/runs/gcnet_eb3-s0v3-fine --init-weights artifacts/clf4r/runs/gcnet_eb3-s0v3/best.pt --epochs1 3 --epochs2 18 --batch 24 --aug-profile strong --device cuda'

W '=== step 5/6 export onnx + rebuild knn bank ==='
Run $CPU '-m clf4.export_onnx --model gcnet_eb3 --weights artifacts/clf4r/runs/gcnet_eb3-s0v3/best.pt --out artifacts/clf4/models/gcnet_eb3v3.onnx --n-classes 4'
Run $CPU '-m clf4.export_onnx --model gcnet_eb3 --weights artifacts/clf4r/runs/gcnet_eb3-s0v3-fine/best.pt --out artifacts/clf4/models/gcnet_eb3v3-fine.onnx --n-classes 12'
Run $CPU '-m tools.build_knn_bank --samples data4/splits/samples4v3.csv --onnx artifacts/clf4/models/gcnet_eb3v3.onnx --out artifacts/clf4/knn/bank_v3.npz'

W '=== step 6/6 recalibrate thresholds ==='
Run $CPU '-m tools.calibrate_evidence --objective acc-floor --onnx artifacts/clf4/models/gcnet_eb3v3.onnx --fine-onnx artifacts/clf4/models/gcnet_eb3v3-fine.onnx --bank artifacts/clf4/knn/bank_v3.npz --calib realwaste_split:val,garbage12:val@0,taco:val@0,household30:val@0 --report realwaste_split:test,taco:val@1,household30:test,trashbox:test --write-config'

W '=== done; restart wood_serve to pick up new config ==='
W 'queue done'
