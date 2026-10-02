param([string]$Path)
$ErrorActionPreference = "Stop"
try {
    $w = New-Object -ComObject Word.Application
    Write-Output ("word created, version=" + $w.Version)
    $w.Visible = $false
    $w.DisplayAlerts = 0
    Write-Output "alerts set"
    $d = $w.Documents.Open($Path, $false, $true, $false)
    Write-Output ("opened, paragraphs=" + $d.Paragraphs.Count)
    Write-Output ("pages=" + $d.ComputeStatistics(2))
    $d.Close(0)
    $w.Quit()
    Write-Output "done"
}
catch { Write-Output ("ERROR: " + $_.Exception.Message) }