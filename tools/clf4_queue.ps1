# tools/clf4_queue.ps1 - sequential training queue for 5 models x N seeds (unattended, resumable)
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
$stamp = Get-Date -Format "yyyyMMddTHHmmssZ"
$log = Join-Path $logDir "queue_$stamp.log"
Set-Content -Path (Join-Path $logDir "queue_current.txt") -Value $log -Encoding ASCII
function Say($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m) -Encoding utf8 }
Set-Location $Root
$first = $Models.Split(",")[0].Trim()
Say "queue start models=$Models seeds=$Seeds fine=$FineMain"
foreach ($m0 in $Models.Split(",")) {
  $m = $m0.Trim()
  if (-not $m) { continue }
  $extra = @()
  if ($FineMain -and $m -eq $first) { $extra += "--fine-main" }
  Say "=== model $m ==="
  & $py -m tools.clf4_run_all --models $m --seeds $Seeds --skip-existing @extra 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  Say "model $m rc=$LASTEXITCODE"
  & $py -m clf4.evaluate 2>&1 | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
  Say "evaluate rc=$LASTEXITCODE"
}
Say "queue done"
