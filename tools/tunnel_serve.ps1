# tools/tunnel_serve.ps1 - keep a Cloudflare quick tunnel to the local dashboard alive,
# and append its public URL to logs\tunnel.log so it can be read at any time.
# Registered as scheduled task wood_tunnel (at logon). See docs\36.
param(
  [string]$Root = "D:\wood",
  [int]$Port = 5080
)
$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "tunnel.log"
$exe = "C:\Users\13399\AppData\Local\npm-cache\_npx\8a26fc3a61fe4212\node_modules\cloudflared\bin\cloudflared.exe"
function L($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }
if (-not (Test-Path $exe)) { L "FATAL cloudflared.exe not found: $exe"; exit 1 }
L ("starting tunnel -> http://127.0.0.1:" + $Port)
& $exe tunnel --url ("http://127.0.0.1:" + $Port) --no-autoupdate 2>&1 |
  ForEach-Object { Add-Content -Path $log -Value $_ -Encoding utf8 }
L "tunnel exited"
