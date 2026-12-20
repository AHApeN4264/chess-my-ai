@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv-py313\Scripts\python.exe" (
  echo [vision-server] .venv-py313 not found. Run run.bat first.
  exit /b 1
)
set "PY=.venv-py313\Scripts\python.exe"
set KEY=%CHESS_VISION_KEY%
if "%KEY%"=="" set KEY=chess_secret_2024
set PORT=%CHESS_VISION_PORT%
if "%PORT%"=="" set PORT=9001
echo [vision-server] starting on 127.0.0.1:%PORT% ...
"%PY%" chess_vision_server.py --port %PORT% --key "%KEY%"
pause
