@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-py313\Scripts\python.exe" (
    echo Error: Run this from the chess_ai project directory with .venv-py313 installed.
    pause
    exit /b 1
)
".venv-py313\Scripts\python.exe" -m pip install --upgrade dxcam
if errorlevel 1 (
    echo DXCam installation failed. Existing MSS capture will continue working.
    pause
    exit /b 1
)
".venv-py313\Scripts\python.exe" -c "import dxcam; print('DXCam import OK')"
echo Restart Chess AI Pro and check backend and actual capture rate.
pause
