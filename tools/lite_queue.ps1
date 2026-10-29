# tools/lite_queue.ps1 - 顺序训练轻量多任务模型（可断点续跑）
param(
  [string]$Root = "D:\wood",
  [string]$Models = "mobilenet_v3_large,efficientnet_b0",
  [string]$Seeds = "0,1",
  [int]$Batch = 64,
  [int]$Workers = 4
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $Root "_venv\gpu313\Scripts\python.exe"
$logDir = Join-Path $Root "artifacts\clf4\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$doneFlag = Join-Path $logDir "lite_done.flag"
$stopFlag = Join-Path $logDir "lite_stop.flag"
if (Test-Path $stopFlag) { Write-Output "stop"; exit 0 }
Remove-Item $doneFlag -ErrorAction SilentlyContinue
$log = Join-Path $logDir ("lite_" + (Get-Date -Format "yyyyMMddTHHmmssZ") + ".log")
Set-Content -Path (Join-Path $logDir "lite_current.txt") -Value $log -Encoding ASCII
function Say($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) -Encoding utf8 }
Set-Location $Root
Say "lite queue start models=$Models seeds=$Seeds batch=$Batch workers=$Workers"
foreach ($m in $Models.Split(",")) {
  foreach ($s in $Seeds.Split(",")) {
    $m = $m.Trim(); $s = $s.Trim()
    if (-not $m -or -not $s) { continue }
    $runDir = Join-Path $Root ("artifacts\clf4\runs\" + $m + "-s" + $s + "-mt")
    if (Test-Path (Join-Path $runDir "best.pt")) { Say "skip $m-s$s (exists)"; continue }
    Say "=== train $m seed $s ==="
    & $py -m tools.train_lite --model $m --seed $s --samples data4/splits/samples4v3.csv --raw . --out artifacts/clf4/runs --batch $Batch --num-workers $Workers --aug-profile base --epochs2 15 --patience 4 --resume 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
    Say "train $m-s$s rc=$LASTEXITCODE"
    if ($LASTEXITCODE -ne 0) { Say "failed -> retry once"; Start-Sleep -Seconds 30;
      & $py -m tools.train_lite --model $m --seed $s --samples data4/splits/samples4v3.csv --raw . --out artifacts/clf4/runs --batch $Batch --num-workers $Workers --aug-profile base --epochs2 15 --patience 4 --resume 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 } }
  }
}
Say "lite queue done"
Set-Content -Path $doneFlag -Value (Get-Date -Format "o") -Encoding ASCII
