# Локальный прогон решения в имитации платформы (venv вне OneDrive).
# Использование:
#   powershell -File scripts/run_local.ps1 -Task task1_energy [-Budget 600] [-LlmMode off] [-Subsample 20000] [-Tag name]
# Копирует data/<Task> и solution/*.py во временный каталог C:\Users\Vaint\alfa_runs\<Task>_<Tag>,
# запускает python solution.py task.md, затем check_submission.py. Лог в run.log.
param(
    [Parameter(Mandatory=$true)][string]$Task,
    [int]$Budget = 600,
    [string]$LlmMode = "off",
    [int]$Subsample = 0,
    [string]$Tag = "",
    [string]$Python = "C:\Users\Vaint\venvs\alfa\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if ($Tag -eq "") { $Tag = Get-Date -Format "MMdd_HHmm" }
$work = "C:\Users\Vaint\alfa_runs\${Task}_$Tag"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force $work | Out-Null
Copy-Item -Recurse -Force "$root\data\$Task\*" $work
Copy-Item -Force "$root\solution\*.py" $work
Copy-Item -Force "$root\solution\requirements.txt" $work
$env:TIME_BUDGET_SEC = "$Budget"
$env:LLM_MODE = $LlmMode
if ($Subsample -gt 0) { $env:DEBUG_SUBSAMPLE = "$Subsample" } else { Remove-Item Env:DEBUG_SUBSAMPLE -ErrorAction SilentlyContinue }
$env:N_JOBS = "4"
$env:PYTHONIOENCODING = "utf-8"
Write-Host "Рабочий каталог: $work"
Write-Host "Бюджет: $Budget с, LLM_MODE=$LlmMode, subsample=$Subsample"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
Push-Location $work
try {
    & $Python -u solution.py task.md 2>&1 | ForEach-Object { $_; Add-Content -Path "$work\run.log" -Value "$_" -Encoding utf8 }
    $code = $LASTEXITCODE
} finally { Pop-Location }
$sw.Stop()
Write-Host ("Время: {0:N0} с, код выхода: {1}" -f $sw.Elapsed.TotalSeconds, $code)
$sample = Get-ChildItem -Path $work -Recurse -Filter sample_submission.csv | Select-Object -First 1
$train = Get-ChildItem -Path $work -Recurse -Filter train.csv | Select-Object -First 1
if (Test-Path "$work\submission.csv") {
    & $Python "$root\scripts\check_submission.py" "$work\submission.csv" $sample.FullName $train.FullName
} else {
    Write-Host "FAIL: submission.csv не создан"
    exit 1
}
