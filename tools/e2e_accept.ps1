# tools/e2e_accept.ps1 - end-to-end acceptance for the four-class product surface (ASCII only).
# Starts a throwaway server on its own port, runs classify -> review -> classify(memory) for one image
# per GB/T class, prints the evidence, then stops ONLY that server (by listening port owner).
param(
  [string]$Root = "D:\wood",
  [string]$Config = "configs/app_demo_clf4.yaml",
  [int]$Port = 5099
)
$ErrorActionPreference = "Continue"
$py = Join-Path $Root "_venv\gpu\Scripts\python.exe"
$tmp = Join-Path $Root ".tmp"
New-Item -ItemType Directory -Force $tmp | Out-Null
$p = Start-Process -FilePath $py -ArgumentList @("-m","app.serve","--config",$Config,"--port","$Port") -WorkingDirectory $Root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $tmp "e2e_serve.log") -RedirectStandardError (Join-Path $tmp "e2e_serve.err")
$ok = $false
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Seconds 2
  try { $null = Invoke-WebRequest -Uri ("http://127.0.0.1:" + $Port + "/healthz") -UseBasicParsing -TimeoutSec 3; $ok = $true; break } catch { }
}
if (-not $ok) { Write-Output "SERVER_FAILED"; Get-Content (Join-Path $tmp "e2e_serve.err") -Tail 20; exit 2 }
$base = "http://127.0.0.1:" + $Port
$cases = @(
  @{ cls = "paper"; label = "recyclable" },
  @{ cls = "battery"; label = "hazardous" },
  @{ cls = "biological"; label = "kitchen" },
  @{ cls = "trash"; label = "residual" }
)
$jsonPath = Join-Path $tmp "e2e_review.json"
foreach ($c in $cases) {
  $dir = Join-Path $Root ("data4\raw\garbage12\" + $c.cls)
  $img = (Get-ChildItem $dir -File | Select-Object -First 1).FullName
  $r1 = curl.exe -s -X POST -F "image=@$img" ($base + "/classify") | ConvertFrom-Json
  $sha = $r1.image_sha1
  $body = "{""sha1"":""" + $sha + """,""coarse4"":""" + $c.label + """,""reviewer"":""e2e"",""note"":""acceptance""}"
  Set-Content -Path $jsonPath -Value $body -Encoding ASCII -NoNewline
  $r2 = curl.exe -s -X POST -H "Content-Type: application/json" --data-binary "@$jsonPath" ($base + "/review") | ConvertFrom-Json
  $r3 = curl.exe -s -X POST -F "image=@$img" ($base + "/classify") | ConvertFrom-Json
  Write-Output ("CASE " + $c.cls.PadRight(11) + " schema=" + $r1.schema_version + " c1=" + $r1.decision.state + "/" + $r1.coarse4.code + " | review ok=" + $r2.ok + " created=" + $r2.created + " rebuilt=" + $r2.prototypes_rebuilt + " | c2=" + $r3.decision.state + "/" + $r3.coarse4.code + " cos=" + $r3.memory.cos + " expect=" + $c.label)
}
$st = curl.exe -s ($base + "/review/stats") | ConvertFrom-Json
Write-Output ("STATS total=" + $st.n_total + " confirmed=" + $st.n_confirmed + " defer=" + $st.defer_rate + " memhit=" + $st.memory_hit_rate + " recovered=" + $st.recovered_accuracy)
$ex = curl.exe -s ($base + "/review/export?format=jsonl")
Write-Output ("EXPORT lines=" + (($ex -split "`n") | Where-Object { $_.Trim() -ne "" }).Count)
$owner = (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess
if ($owner) { Stop-Process -Id $owner -Force -ErrorAction SilentlyContinue }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Write-Output "DONE"
