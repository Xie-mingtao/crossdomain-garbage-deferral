<#
.SYNOPSIS
  wood D2 auto-learning scheduler (ASCII only).

.DESCRIPTION
  Idle-only incremental-learning trigger for docs/52 section 4.  This script only
  computes and runs steps; it NEVER registers a Windows scheduled task -- the
  operator registers this file, e.g. every 30 minutes.

  Decision order:
    1. exit 0 unless configs/autolearn.yaml has autolearn.enabled true;
    2. exit 0 when another python process runs train_lite / retrain_incremental
       (idle-only: never compete with training);
    3. acquire mutex Global\wood_autolearn (skip if another scheduler is running);
    4. local hour == autolearn.daily_hour (default 0) -> full pipeline
         collect -> fetch --max-per-class 20 -> retrain
       otherwise -> light pipeline
         collect -> retrain only when the db has >= autolearn.min_new new accepted
         samples since the last run (state.json in the auto model dir);
    5. append every step and its output to artifacts/clf4/logs/autolearn.log.

  Operator/test parameters:
    -DryRun              compute mode/action/plan, print MODE= / ACTION= / PLAN=
                         lines, execute nothing.
    -ConfigPath PATH     override configs/autolearn.yaml
    -LogPath PATH        override log file
    -OutDir PATH         override artifacts/clf4/models/auto (retrain --out)
    -DbPath PATH         override artifacts/autolearn/autolearn.db
    -NowHourOverride H   force local hour 0..23 (tests)
    -SimulateBusy        pretend another trainer is running (tests)
    -NewAcceptedOverride N  pretend N new accepted samples (tests)
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$ConfigPath = '',
    [string]$LogPath = '',
    [string]$OutDir = '',
    [string]$DbPath = '',
    [int]$NowHourOverride = -1,
    [switch]$SimulateBusy,
    [int]$NewAcceptedOverride = -1
)

$ErrorActionPreference = 'Stop'

$ScriptRoot = $PSScriptRoot
if (-not $ScriptRoot) { $ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path }
$RepoRoot = Split-Path -Parent $ScriptRoot
if (-not $ConfigPath) { $ConfigPath = Join-Path $RepoRoot 'configs\autolearn.yaml' }

$script:LogFile = ''

function Write-SchedLog {
    param([string]$Message)
    $line = '[' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + '] ' + $Message
    if ($script:LogFile) {
        try {
            $dir = Split-Path -Parent $script:LogFile
            if ($dir -and -not (Test-Path $dir)) {
                New-Item -ItemType Directory -Force -Path $dir | Out-Null
            }
            Add-Content -Path $script:LogFile -Value $line -Encoding UTF8
        } catch { }
    }
    Write-Output $line
}

function ConvertFrom-SimpleYaml {
    param([string]$Text)
    $root = @{}
    $stack = New-Object System.Collections.ArrayList
    [void]$stack.Add(@{ Indent = -1; Map = $root })
    foreach ($raw in ($Text -split "[\r\n]+")) {
        if ($raw -match '^\s*(#|$)') { continue }
        $line = $raw.TrimEnd()
        $indent = $line.Length - $line.TrimStart().Length
        $content = $line.Trim()
        $colon = $content.IndexOf(':')
        if ($colon -lt 1) { continue }
        $key = $content.Substring(0, $colon).Trim()
        $val = $content.Substring($colon + 1).Trim()
        while ($stack.Count -gt 1 -and $stack[$stack.Count - 1].Indent -ge $indent) {
            [void]$stack.RemoveAt($stack.Count - 1)
        }
        $parent = $stack[$stack.Count - 1].Map
        if ($val.Length -eq 0) {
            $child = @{}
            $parent[$key] = $child
            [void]$stack.Add(@{ Indent = $indent; Map = $child })
        } else {
            $val = ($val -replace '\s+#.*$', '').Trim().Trim('"').Trim("'")
            if ($val -match '^(?i:true|false)$') {
                $parent[$key] = ($val -match '^(?i:true)$')
            } elseif ($val -match '^-?[0-9]+$') {
                $parent[$key] = [int]$val
            } elseif ($val -match '^-?[0-9]+\.[0-9]+$') {
                $parent[$key] = [double]$val
            } else {
                $parent[$key] = $val
            }
        }
    }
    return $root
}

function Get-ConfigValue {
    param($Config, [string[]]$Path)
    $node = $Config
    foreach ($key in $Path) {
        if ($null -eq $node) { return $null }
        if (-not ($node -is [hashtable])) { return $null }
        if (-not $node.ContainsKey($key)) { return $null }
        $node = $node[$key]
    }
    return $node
}

function Get-AutolearnValue {
    param($Config, [string]$Key, [string[]]$AltPath)
    $value = Get-ConfigValue -Config $Config -Path @('autolearn', $Key)
    if ($null -ne $value) { return $value }
    if ($AltPath) {
        $value = Get-ConfigValue -Config $Config -Path $AltPath
        if ($null -ne $value) { return $value }
    }
    return $null
}

function Get-DailyHour {
    param($Config)
    $daily = Get-AutolearnValue -Config $Config -Key 'daily_hour' -AltPath @('schedule', 'daily')
    if ($daily -is [int]) { return [int]$daily }
    if ($daily -is [long]) { return [int]$daily }
    if ($daily -is [string] -and $daily -match '^([0-9]{1,2}):[0-9]{2}') {
        return [int]$Matches[1]
    }
    return 0
}

function Resolve-RepoPath {
    param([string]$Path)
    if ($Path -match '^[A-Za-z]:') { return $Path }
    if ($Path.StartsWith('\\')) { return $Path }
    return (Join-Path $RepoRoot $Path)
}

function Test-TrainerRunning {
    $pattern = 'train_lite|retrain_incremental'
    try {
        $procs = Get-CimInstance -ClassName Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop
        foreach ($p in $procs) {
            if ($p.ProcessId -eq $PID) { continue }
            $cmd = [string]$p.CommandLine
            if ($cmd -match $pattern) { return $true }
        }
        return $false
    } catch {
        return $false
    }
}

function Get-NewAcceptedCount {
    param([int]$Override)
    if ($Override -ge 0) { return [long]$Override }
    $retrain = Join-Path $RepoRoot 'tools\retrain_incremental.py'
    if (-not (Test-Path $retrain)) { return [long]0 }
    try {
        $out = & $script:Python $retrain '--check-new' '--db' $script:DbPath '--out' $script:OutDir 2>$null
        $text = ($out | Out-String).Trim()
        if ($text) {
            $obj = $text | ConvertFrom-Json
            if ($null -ne $obj.new_accepted) { return [long]$obj.new_accepted }
        }
    } catch { }
    return [long]0
}

function Invoke-PythonStep {
    param([string]$Label, [string]$Script, [string[]]$StepArgs)
    $scriptPath = Join-Path $RepoRoot $Script
    if (-not (Test-Path $scriptPath)) {
        Write-SchedLog ('step=' + $Label + ' skipped: missing ' + $Script)
        return 0
    }
    $argv = @($scriptPath) + @($StepArgs)
    Write-SchedLog ('step=' + $Label + ' run: ' + $script:Python + ' ' + ($argv -join ' '))
    try {
        & $script:Python @argv 2>&1 | ForEach-Object {
            $text = [string]$_
            if ($script:LogFile) { Add-Content -Path $script:LogFile -Value $text -Encoding UTF8 }
            else { Write-Output $text }
        }
        $rc = $LASTEXITCODE
        Write-SchedLog ('step=' + $Label + ' exit=' + $rc)
        return $rc
    } catch {
        Write-SchedLog ('step=' + $Label + ' error: ' + $_.Exception.Message)
        return 1
    }
}

# --------------------------------------------------------------------------- main
$exitCode = 0
$mutex = $null
$owned = $false
try {
    $config = @{}
    if (Test-Path $ConfigPath) {
        $configText = (Get-Content -Path $ConfigPath -Encoding UTF8) -join [Environment]::NewLine
        $config = ConvertFrom-SimpleYaml -Text $configText
    } else {
        Write-SchedLog ('config missing: ' + $ConfigPath + ' (treated as disabled)')
    }

    $logCfg = Get-AutolearnValue -Config $config -Key 'log' -AltPath @('log')
    if ($LogPath) {
        $script:LogFile = Resolve-RepoPath $LogPath
    } elseif ($logCfg) {
        $script:LogFile = Resolve-RepoPath ([string]$logCfg)
    } else {
        $script:LogFile = Join-Path $RepoRoot 'artifacts\clf4\logs\autolearn.log'
    }

    if (-not $OutDir) {
        $outCfg = Get-AutolearnValue -Config $config -Key 'out' -AltPath @('out')
        if (-not $outCfg) { $outCfg = 'artifacts\clf4\models\auto' }
        $OutDir = Resolve-RepoPath ([string]$outCfg)
    }
    if (-not $DbPath) {
        $dbCfg = Get-AutolearnValue -Config $config -Key 'db' -AltPath @('store', 'db_path')
        if (-not $dbCfg) { $dbCfg = 'artifacts\autolearn\autolearn.db' }
        $DbPath = Resolve-RepoPath ([string]$dbCfg)
    }
    $pythonCfg = Get-AutolearnValue -Config $config -Key 'python' -AltPath @('python')
    if ($pythonCfg) { $script:Python = [string]$pythonCfg }
    else { $script:Python = Join-Path $RepoRoot '_venv\gpu313\Scripts\python.exe' }
    if (-not (Test-Path $script:Python)) { $script:Python = 'python' }
    $script:DbPath = $DbPath
    $script:OutDir = $OutDir

    $enabled = Get-AutolearnValue -Config $config -Key 'enabled' -AltPath @('enabled')
    if ($enabled -ne $true) {
        Write-SchedLog 'MODE=disabled ACTION=none reason=autolearn.enabled is not true'
        $exitCode = 0
    } else {
        $mutexCfg = Get-AutolearnValue -Config $config -Key 'mutex' -AltPath @('mutex')
        $mutexName = 'Global\wood_autolearn'
        if ($mutexCfg) { $mutexName = [string]$mutexCfg }

        if ($DryRun) {
            Write-SchedLog ('DRYRUN enabled=true mutex=' + $mutexName)
        } else {
            try {
                $mutex = New-Object -TypeName System.Threading.Mutex -ArgumentList $false, $mutexName
                $owned = $mutex.WaitOne(0)
            } catch {
                Write-SchedLog ('MODE=busy ACTION=skip reason=mutex_error ' + $_.Exception.Message)
                $owned = $false
            }
            if ($owned -eq $false) {
                Write-SchedLog 'MODE=busy ACTION=skip reason=mutex'
                $exitCode = 0
            }
        }

        if ($owned -or $DryRun) {
            if ($SimulateBusy) { $busy = $true } else { $busy = Test-TrainerRunning }
            $hour = (Get-Date).Hour
            if ($NowHourOverride -ge 0) { $hour = [int]$NowHourOverride }
            $dailyHour = Get-DailyHour -Config $config
            $minNew = Get-AutolearnValue -Config $config -Key 'min_new' -AltPath @('min_new')
            if ($null -eq $minNew) { $minNew = 300 }
            $minNew = [int]$minNew

            if ($busy) {
                Write-SchedLog 'MODE=busy ACTION=skip reason=trainer_running'
                $exitCode = 0
            } elseif ($hour -eq [int]$dailyHour) {
                Write-SchedLog ('MODE=full ACTION=run min_new=' + $minNew)
                if ($DryRun) {
                    Write-Output 'PLAN=collect tools/autolearn_collect.py'
                    Write-Output 'PLAN=fetch tools/fetch_datasets.py --max-per-class 20'
                    Write-Output ('PLAN=retrain tools/retrain_incremental.py --min-new ' + $minNew)
                } else {
                    [void](Invoke-PythonStep -Label 'collect' -Script 'tools\autolearn_collect.py' -StepArgs @('--db', $DbPath))
                    [void](Invoke-PythonStep -Label 'fetch' -Script 'tools\fetch_datasets.py' -StepArgs @('--max-per-class', '20', '--db', $DbPath))
                    $rc = Invoke-PythonStep -Label 'retrain' -Script 'tools\retrain_incremental.py' -StepArgs @('--min-new', [string]$minNew, '--db', $DbPath, '--out', $OutDir)
                    if ($rc -ne 0) { $exitCode = 1 }
                }
            } else {
                $newCount = Get-NewAcceptedCount -Override $NewAcceptedOverride
                if ($newCount -ge $minNew) {
                    Write-SchedLog ('MODE=light ACTION=retrain new=' + $newCount + ' min_new=' + $minNew)
                    if ($DryRun) {
                        Write-Output 'PLAN=collect tools/autolearn_collect.py'
                        Write-Output ('PLAN=retrain tools/retrain_incremental.py --min-new ' + $minNew)
                    } else {
                        [void](Invoke-PythonStep -Label 'collect' -Script 'tools\autolearn_collect.py' -StepArgs @('--db', $DbPath))
                        $rc = Invoke-PythonStep -Label 'retrain' -Script 'tools\retrain_incremental.py' -StepArgs @('--min-new', [string]$minNew, '--db', $DbPath, '--out', $OutDir)
                        if ($rc -ne 0) { $exitCode = 1 }
                    }
                } else {
                    Write-SchedLog ('MODE=light ACTION=skip new=' + $newCount + ' min_new=' + $minNew)
                    $exitCode = 0
                }
            }
        }
    }
} catch {
    Write-SchedLog ('FATAL ' + $_.Exception.Message)
    $exitCode = 1
} finally {
    if ($owned -and $null -ne $mutex -and $mutex) {
        try { [void]$mutex.ReleaseMutex() } catch { }
    }
    if ($null -ne $mutex -and $mutex) {
        try { $mutex.Dispose() } catch { }
    }
}
exit $exitCode
