@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
"%~dp0.venv-py313\Scripts\python.exe" "%~dp0launcher.py" --prepare-only
if errorlevel 1 pause
exit /b %ERRORLEVEL%
