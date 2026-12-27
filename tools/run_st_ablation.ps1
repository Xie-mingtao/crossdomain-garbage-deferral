$ErrorActionPreference = "Continue"
$py = "D:\wood\_venv\gpu313\Scripts\python.exe"
Set-Location "D:\wood"
$log = "D:\wood\artifacts\clf4\tables\T-L5_st_ablation.log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
"=== start $(Get-Date -Format o) ===" | Out-File -Encoding utf8 $log
foreach ($seed in 0,1) {
  foreach ($task in "coarse","fine") {
    "=== seed=$seed task=$task $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
    & $py -u -m tools.train_st_ablation --task $task --seed $seed 2>&1 | Out-File -Append -Encoding utf8 $log
    "=== exit=$LASTEXITCODE $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
  }
}
"=== done $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
