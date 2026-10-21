# Прогон решения в Docker-образе alfa-automl:py312 (имитация платформы: python:3.12 + requirements.txt).
# Сборка образа: docker build -t alfa-automl:py312 -f scripts/Dockerfile .
# Использование:
#   powershell -File scripts/run_docker.ps1 -Task task1_energy [-Budget 600] [-LlmMode off] [-Subsample 0] [-Tag name]
param(
    [Parameter(Mandatory=$true)][string]$Task,
    [int]$Budget = 600,
    [string]$LlmMode = "off",
    [int]$Subsample = 0,
    [string]$Tag = "",
    [string]$Image = "alfa-automl:py312"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if ($Tag -eq "") { $Tag = Get-Date -Format "MMdd_HHmm" }
$work = "C:\Users\Vaint\alfa_runs\docker_${Task}_$Tag"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force $work | Out-Null
Copy-Item -Recurse -Force "$root\data\$Task\*" $work
Copy-Item -Force "$root\solution\*.py" $work
Copy-Item -Force "$root\solution\requirements.txt" $work
$sub = if ($Subsample -gt 0) { "$Subsample" } else { "" }
Write-Host "Рабочий каталог: $work (в контейнере /task)"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
docker run --rm --cpus 4 --memory 7g -v "${work}:/task" -w /task `
  -e TIME_BUDGET_SEC=$Budget -e LLM_MODE=$LlmMode -e DEBUG_SUBSAMPLE=$sub -e N_JOBS=4 -e PYTHONIOENCODING=utf-8 `
  $Image python3 -u solution.py task.md 2>&1 | ForEach-Object { $_; Add-Content -Path "$work\run.log" -Value "$_" -Encoding utf8 }
$sw.Stop()
Write-Host ("Время: {0:N0} с" -f $sw.Elapsed.TotalSeconds)
$sample = Get-ChildItem -Path $work -Recurse -Filter sample_submission.csv | Select-Object -First 1
$train = Get-ChildItem -Path $work -Recurse -Filter train.csv | Select-Object -First 1
if (Test-Path "$work\submission.csv") {
    & "C:\Users\Vaint\venvs\alfa\Scripts\python.exe" "$root\scripts\check_submission.py" "$work\submission.csv" $sample.FullName $train.FullName
} else {
    Write-Host "FAIL: submission.csv не создан"
    exit 1
}
