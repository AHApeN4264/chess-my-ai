$ErrorActionPreference = "Stop"
$Base = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Base
$env:PYTHONUTF8 = "1"
$env:CHESSNNUE_AUTO_PREPARE_OLLAMA = "0"
$env:CHESSNNUE_AUTO_TRAIN_3M = "0"
$env:CHESSNNUE_TRAIN_RESUME = "1"
& (Join-Path $Base "run.bat")
exit $LASTEXITCODE
