# 全矩阵实验：训练 -> 导出 -> 温度 -> 指标（GPU 本机执行）
#
# 用 GPU venv，不走 conda（本机 conda create 会崩，见 docs\17 §14）。
# 分四段，便于中断后续跑：
#   1) msp 训练（3 seeds）
#   2) ens 训练（成员种子 0..4）
#   3) 导出 msp + mcd（mcd 复用 msp 权重，契约 §2.7）
#   4) 导出 ens
#
# 用法：
#   pwsh -File tools\run_matrix_gpu.ps1
#   pwsh -File tools\run_matrix_gpu.ps1 -SkipTrain      # 只跑导出
#
# 日志：logs\matrix_run.log

param(
    [switch]$SkipTrain,
    [string]$Seeds = "0,1,2"
)

$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$PY = 'D:\wood\_venv\gpu\Scripts\python.exe'
Set-Location 'D:\wood'

if (-not (Test-Path $PY)) {
    Write-Error "GPU 解释器不存在：$PY（先按 docs\17 §14 建环境）"
    exit 2
}

function Step($name, $args) {
    Write-Output ""
    Write-Output "=== $name ==="
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $PY -X utf8 @args
    $code = $LASTEXITCODE
    $sw.Stop()
    $secs = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    if ($code -eq 0) {
        Write-Output "--- $name OK（${secs}s）"
    } else {
        Write-Output "--- $name 失败（退出码 $code，${secs}s）"
    }
    return $code
}

$fails = 0

if (-not $SkipTrain) {
    $fails += (Step "1/4 训练 msp" @('-m', 'tools.run_pipeline', '--methods', 'msp',
                                     '--seeds', $Seeds, '--stages', 'train'))
    $fails += (Step "2/4 训练 ens" @('-m', 'tools.run_pipeline', '--methods', 'ens',
                                     '--seeds', $Seeds, '--stages', 'train'))
}

$fails += (Step "3/4 导出 msp+mcd（mcd 复用 msp 权重）" @(
    '-m', 'tools.run_pipeline', '--methods', 'msp,mcd', '--seeds', $Seeds,
    '--stages', 'export,temperature,metrics', '--reuse-msp-weights'))

$fails += (Step "4/4 导出 ens" @(
    '-m', 'tools.run_pipeline', '--methods', 'ens', '--seeds', $Seeds,
    '--stages', 'export,temperature,metrics'))

Write-Output ""
if ($fails -eq 0) {
    Write-Output "全矩阵完成。下一步：python -m tools.make_all 重出全部论文素材。"
} else {
    Write-Output "完成，但有步骤失败（见上）。缺失项通常可在补齐权重后重跑本脚本 -SkipTrain。"
}
exit 0
