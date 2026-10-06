# tools/gpu_run.ps1 - launch a long GPU job detached, logging into the workspace (never C:)
param(
  [Parameter(Mandatory=$true)][string]$TaskName,
  [Parameter(Mandatory=$true)][string]$PyArgs,
  [string]$Root = "D:\wood",
  [string]$LogDir = "artifacts\clf4r\logs"
)
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
$ld = Join-Path $Root $LogDir
New-Item -ItemType Directory -Force $ld | Out-Null
$log = Join-Path $ld ("{0}_{1}.log" -f $TaskName, (Get-Date -Format "yyyyMMddTHHmmssZ"))
$err = Join-Path $ld ("{0}_{1}.err.log" -f $TaskName, (Get-Date -Format "yyyyMMddTHHmmssZ"))
$env:PYTHONIOENCODING = "utf-8"
$argList = @("-u") + ($PyArgs -split " ")
$p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $Root `
      -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru
Write-Output ("started pid={0}" -f $p.Id)
Write-Output ("log={0}" -f $log)
Write-Output ("err={0}" -f $err)
Set-Content -Path (Join-Path $ld ("{0}_current.txt" -f $TaskName)) -Value ("{0}`n{1}`n{2}" -f $p.Id, $log, $err) -Encoding UTF8
