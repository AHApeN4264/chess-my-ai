@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "CHESSNNUE_AUTO_PREPARE_OLLAMA=0"
set "CHESSNNUE_AUTO_TRAIN_3M=0"
set "CHESSNNUE_TRAIN_RESUME=1"
set "CHESSNNUE_SCREEN_ONLY=1"
if exist "%~dp0.venv-py313\Scripts\python.exe" goto :run
where py >nul 2>&1
if not errorlevel 1 py -3.13 -m venv "%~dp0.venv-py313"
if not exist "%~dp0.venv-py313\Scripts\python.exe" if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" -m venv "%~dp0.venv-py313"
if not exist "%~dp0.venv-py313\Scripts\python.exe" goto :fail

:run
"%~dp0.venv-py313\Scripts\python.exe" "%~dp0chess_ai_pro_launcher.py"
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0

:fail
echo.
if not defined RC set "RC=1"
echo Python 3.13 virtual environment is missing. Install an App Control-approved Python 3.13 runtime.
echo Chess AI failed with exit code %RC%.
pause
exit /b %RC%
