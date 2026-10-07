# tools/tunnel_serve.ps1 - legacy tunnel entry point (was Cloudflare quick tunnel).
# D-55: superseded by tools/tunnel_ngrok.ps1 (ngrok static domain). Kept as a thin
# forwarder so the historical wood_tunnel task keeps working and so at most ONE
# tunnel mechanism competes for the origin. See docs/36 and docs/47.
param(
  [string]$Root = "D:\wood",
  [int]$Port = 5080
)
$ErrorActionPreference = "Continue"
$target = Join-Path $Root "tools\tunnel_ngrok.ps1"
if (-not (Test-Path $target)) { exit 5 }
& $target -Root $Root -Port $Port
exit $LASTEXITCODE
