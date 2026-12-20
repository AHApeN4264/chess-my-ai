$ErrorActionPreference = "Stop"
$env:CHESSNNUE_AUTO_PREPARE_OLLAMA = "0"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv-py313\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "[Chess AI] Создаю виртуальное окружение .venv-py313..." -ForegroundColor Cyan
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        & $py.Source -3.13 -m venv (Join-Path $PSScriptRoot ".venv-py313")
    } elseif (Test-Path (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe")) {
        & (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe") -m venv (Join-Path $PSScriptRoot ".venv-py313")
    }
}
if (-not (Test-Path $python)) {
    throw "Python 3.13 virtual environment was not created: $python"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "              [Chess AI Launcher]" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Недостающие зависимости установятся автоматически." -ForegroundColor Yellow
Write-Host "Автоматическая подготовка Ollama отключена для быстрого запуска." -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

& $python (Join-Path $PSScriptRoot "main.py") @args
exit $LASTEXITCODE
