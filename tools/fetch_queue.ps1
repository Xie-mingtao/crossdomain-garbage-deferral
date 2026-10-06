# tools/fetch_queue.ps1 - 顺序下载 clf4 扩样数据（单连接，避免 Kaggle 并发惩罚）
# 由计划任务 wood_fetch 调用（计划任务在 sandbox 之外，具备完整网络）。
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'C:\Users\13399\anaconda3\envs\wood\python.exe'
$log = 'D:\wood\logs\fetch_queue.log'

function W($m) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
  Add-Content -Path $log -Value $line -Encoding UTF8
  Write-Output $line
}

function Invoke-Dataset($ref, $out) {
  W ("start {0}" -f $ref)
  & $py -u -m tools.fetch_kaggle --ref $ref --out $out 2>&1 | ForEach-Object { W $_ }
  W ("end   {0} exit={1}" -f $ref, $LASTEXITCODE)
}

Set-Location 'D:\wood'
Invoke-Dataset 'alistairking/recyclable-and-household-waste-classification' 'D:\wood\data4\raw\_zips\householdwaste.zip'
Invoke-Dataset 'thanhnt6469/trashbox-train-dataset-subfolders' 'D:\wood\data4\raw\_zips\trashbox.zip'
W 'queue done'
