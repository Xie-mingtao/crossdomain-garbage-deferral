param(
    [Parameter(Mandatory=$true)][string]$Docx,
    [Parameter(Mandatory=$true)][string]$Pdf,
    [switch]$Mapping
)
$ErrorActionPreference = "Stop"
$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($Docx, $false, $true, $false)
    $pages = $doc.ComputeStatistics(2)
    $words = $doc.ComputeStatistics(0)
    $shapes = $doc.InlineShapes.Count
    $tables = $doc.Tables.Count
    if ($Mapping) {
        $n = $doc.Paragraphs.Count
        $rows = New-Object System.Collections.ArrayList
        for ($i = 1; $i -le $n; $i++) {
            $p = $doc.Paragraphs.Item($i)
            $pg = $p.Range.Information(3)
            $txt = ($p.Range.Text -replace "[\r\n\t\a]", " ").Trim()
            [void]$rows.Add([pscustomobject]@{ Page = $pg; Text = $txt })
        }
        $rows | Group-Object Page | Sort-Object { [int]$_.Name } | ForEach-Object {
            $nonEmpty = @($_.Group | Where-Object { $_.Text -ne "" })
            if ($nonEmpty.Count -gt 0) {
                $f = $nonEmpty[0].Text; $l = $nonEmpty[-1].Text
                $fs = $f.Substring(0, [Math]::Min(34, $f.Length))
                $ls = $l.Substring(0, [Math]::Min(34, $l.Length))
            } else { $fs = "(empty)"; $ls = "(empty)" }
            Write-Output ("page {0,2}: paras={1,2} | {2} || {3}" -f $_.Name, $_.Count, $fs, $ls)
        }
    }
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