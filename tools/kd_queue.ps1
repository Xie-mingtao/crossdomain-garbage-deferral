# tools/kd_queue.ps1 - 等教师软标签就绪后跑蒸馏训练，并导出 FP16 ONNX
param([string]$Root = "D:\wood")
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "_venv\gpu313\Scripts\python.exe"
$logDir = Join-Path $Root "artifacts\clf4\logs"
$log = Join-Path $logDir "kd_queue.log"
$softDone = Join-Path $logDir "soft_done.flag"
Set-Location $Root
$env:PYTHONPATH = $Root
for ($i = 0; $i -lt 90; $i++) {
  if (Test-Path $softDone) { break }
  Start-Sleep -Seconds 60
}
if (-not (Test-Path $softDone)) { Add-Content $log "soft not ready, abort" -Encoding utf8; exit 1 }
Add-Content $log ("[{0}] soft ready, start KD training" -f (Get-Date -Format "HH:mm:ss")) -Encoding utf8
$kd = "artifacts/clf4/soft/efficientnet_b0-s1-mt.npz,artifacts/clf4/soft/efficientnet_b0-s0-mt.npz"
& $py -m tools.train_lite --model mobilenet_v3_large --seed 0 --kd $kd --kd-alpha 0.5 --kd-temp 4.0 --samples data4/splits/samples4v3.csv --raw . --out artifacts/clf4/runs --batch 64 --num-workers 4 --aug-profile base --epochs2 15 --patience 4 --resume 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
Add-Content $log ("[{0}] train rc={1}" -f (Get-Date -Format "HH:mm:ss"), $LASTEXITCODE) -Encoding utf8
$run = "artifacts/clf4/runs/mobilenet_v3_large-s0-kd-mt/best.pt"
if (Test-Path $run) {
  & $py -m tools.export_mt --model mobilenet_v3_large --weights $run --out artifacts/clf4/models/mobilenet_v3_large-kd.onnx 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  & $py tools/quantize_onnx.py --input artifacts/clf4/models/mobilenet_v3_large-kd.onnx --out artifacts/clf4/models/mobilenet_v3_large-kd-fp16.onnx --mode fp16 --report artifacts/clf4/tables/T-L7_kd_fp16_quant.json 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
}
Add-Content $log "kd queue done" -Encoding utf8
Set-Content -Path (Join-Path $logDir "kd_done.flag") -Value (Get-Date -Format "o") -Encoding ASCII
