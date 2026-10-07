# tools/tunnel_ngrok.ps1 - keep an ngrok tunnel up on a FIXED static domain (D-55).
# Idempotent: if the local ngrok agent already serves the wanted domain, do nothing.
# Invoked (detached) from tools/serve_demo.ps1 via scheduled task wood_serve (every 2 min).
# Never waits for the tunnel to come up; only starts it and returns.
param(
  [string]$Root = "D:\wood",
  [int]$Port = 5080
)
$ErrorActionPreference = "Continue"
$logDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "tunnel.log"
function L($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }

$cfgPath = Join-Path $Root "configs\tunnel.local.json"
if (-not (Test-Path $cfgPath)) { L "FATAL configs/tunnel.local.json missing - cannot resolve ngrok domain"; exit 2 }
$domain = ""
try { $domain = [string]((ConvertFrom-Json ([IO.File]::ReadAllText($cfgPath))).ngrok_domain) } catch { $domain = "" }
$domain = $domain.Trim()
if ([string]::IsNullOrWhiteSpace($domain)) { L "FATAL ngrok_domain empty in configs/tunnel.local.json"; exit 2 }
L ("ensure tunnel for domain: " + $domain)

# Already up?  Ask the local ngrok agent API (127.0.0.1:4040).
$up = $false
try {
  $api = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 5
  foreach ($t in $api.tunnels) { if ($t.public_url -like ("*" + $domain + "*")) { $up = $true } }
} catch { $up = $false }
if ($up) { L "already up - no action"; exit 0 }

# Domain mismatch or no agent: stop stray ngrok.exe by explicit PID.
# NEVER use the full-kill pattern Get-Process python | Stop-Process (it kills the
# training queue / live service - this repo has been burned by that once).
Get-Process ngrok -ErrorAction SilentlyContinue | ForEach-Object {
  L ("stopping stray ngrok.exe pid=" + $_.Id)
  Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 400

$exe = Join-Path $Root "tools\bin\ngrok.exe"
if (-not (Test-Path $exe)) { L ("FATAL ngrok.exe not found: " + $exe); exit 3 }
$out = Join-Path $logDir "tunnel.out.log"
$err = Join-Path $logDir "tunnel.err.log"
$ngArgs = @("http", ("--url=https://" + $domain), "$Port", "--log", "stdout")
try {
  Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList $ngArgs -RedirectStandardOutput $out -RedirectStandardError $err | Out-Null
  L ("started: ngrok http --url=https://" + $domain + " " + $Port)
} catch { L ("FATAL start failed: " + $_.Exception.Message); exit 4 }
exit 0
