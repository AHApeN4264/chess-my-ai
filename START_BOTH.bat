@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "CHESSNNUE_AUTO_PREPARE_OLLAMA=0"
set "CHESSNNUE_AUTO_TRAIN_3M=0"
set "CHESSNNUE_TRAIN_RESUME=1"
if not exist "%~dp0.venv-py313\Scripts\python.exe" (
  echo Virtual environment not found: %~dp0.venv-py313\Scripts\python.exe
  pause
  exit /b 1
)
start "ChessNNUE Web" "%~dp0.venv-py313\Scripts\python.exe" "%~dp0main.py" web
start "ChessNNUE Screen Control" "%~dp0.venv-py313\Scripts\python.exe" "%~dp0chess_ai_pro_launcher.py"
exit /b 0
