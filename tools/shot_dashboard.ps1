# tools/shot_dashboard.ps1 - headless Chrome screenshot of a local URL (design review / acceptance)
param(
  [string]$Url = "http://127.0.0.1:5071/dashboard",
  [string]$Out = "D:\wood\.tmp\shots\dashboard.png",
  [int]$W = 1600,
  [int]$H = 1600,
  [string]$Chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
)
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
if (-not (Test-Path $Chrome)) { $Chrome = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" }
& $Chrome --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --virtual-time-budget=8000 --window-size=$W,$H --screenshot=$Out $Url 2>&1 | Out-Null
if (Test-Path $Out) { "OK $Out $((Get-Item $Out).Length) bytes" } else { "FAILED" }
