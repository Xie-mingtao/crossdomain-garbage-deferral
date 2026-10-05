# tools/clf4_post_run.ps1 - post-process a finished clf4 run: export ONNX, calibrate+wire config,
# evaluate (T8-T10/F8), cross-domain (T17/F10), review-loop simulation (T11). ASCII only.
param(
  [string]$Run = "artifacts/clf4/runs/gcnet_eb3-s0",
  [string]$Model = "gcnet_eb3",
  [string]$Root = "D:\wood"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
Set-Location $Root
$weights = Join-Path $Run "best.pt"
if (-not (Test-Path $weights)) { Write-Output ("SKIP: no best.pt at " + $weights); exit 2 }
Write-Output "=== 1/5 export 4-class ONNX ==="
& $py -m clf4.export_onnx --model $Model --weights $weights --out ("artifacts/clf4/models/" + $Model + ".onnx")
Write-Output "=== 2/5 calibrate + wire configs/app.yaml ==="
& $py -m tools.wire_clf4_config --run $Run
Write-Output "=== 3/5 evaluate (T8-T10 / F8) ==="
& $py -m clf4.evaluate
Write-Output "=== 4/5 cross-domain TrashNet (T17 / F10) ==="
& $py -m tools.eval_clf4_cross --run $Run
Write-Output "=== 5/5 review-loop simulation (T11) ==="
& $py -m tools.eval_review_sim --run $Run --target-defer-rate 0.10
$fineRun = $Run + "-fine"
if (Test-Path (Join-Path $fineRun "best.pt")) {
  Write-Output "=== extra: export 12-class fine ONNX ==="
  & $py -m clf4.export_onnx --model $Model --weights (Join-Path $fineRun "best.pt") --out ("artifacts/clf4/models/" + $Model + "-fine.onnx") --n-classes 12
}
Write-Output "POST_DONE"
