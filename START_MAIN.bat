@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "CHESSNNUE_AUTO_PREPARE_OLLAMA=0"
set "CHESSNNUE_AUTO_TRAIN_3M=0"
set "CHESSNNUE_TRAIN_RESUME=1"
"%~dp0.venv-py313\Scripts\python.exe" "%~dp0main.py" web
if errorlevel 1 pause
