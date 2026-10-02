param(
    [Parameter(Mandatory=$true)][string]$Docx,
    [Parameter(Mandatory=$true)][string]$Pdf
)
$ErrorActionPreference = "Stop"
$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $doc = $word.Documents.Open($Docx, $false, $true, $false)
    $pages = $doc.ComputeStatistics(2)
    $words = $doc.ComputeStatistics(0)
    $shapes = $doc.InlineShapes.Count
    $tables = $doc.Tables.Count
    $doc.ExportAsFixedFormat($Pdf, 17)
    $doc.Close(0)
    $doc = $null
    Write-Output "pages=$pages words=$words shapes=$shapes tables=$tables pdf=$Pdf"
}
catch {
    Write-Output ("ERROR: " + $_.Exception.Message)
}
finally {
    if ($doc -ne $null) { try { $doc.Close(0) } catch {} }
    if ($word -ne $null) { try { $word.Quit() } catch {} }
}