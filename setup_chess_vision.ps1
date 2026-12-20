$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$target = Join-Path $root 'tools\chess-vision'
$python = Join-Path $root '.venv-py313\Scripts\python.exe'
if (-not (Test-Path $python)) {
    $python = 'python'
}

Write-Host "Python: $python"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git is not installed or not in PATH. Install Git for Windows, then run this script again.'
}

if (-not (Test-Path $target)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Write-Host 'Cloning fedoxyz/chess-vision...'
    git clone https://github.com/fedoxyz/chess-vision.git $target
} else {
    Write-Host "chess-vision already exists: $target"
}

Write-Host 'Upgrading pip...'
& $python -m pip install --upgrade pip

# There is a different PyPI package named "websocket" which can shadow the
# module provided by websocket-client. Remove it first, then install the real
# client used by screen_autoplay.py. The GitHub server itself uses its own
# requirements; installing websockets explicitly is harmless and fixes missing
# server dependencies on some environments.
Write-Host 'Removing conflicting websocket package if present...'
& $python -m pip uninstall -y websocket 2>$null

Write-Host 'Installing chess-vision requirements...'
& $python -m pip install -r (Join-Path $target 'requirements.txt')

Write-Host 'Installing WebSocket client/server packages...'
& $python -m pip install --upgrade websocket-client websockets

Write-Host 'Verifying websocket-client import...'
& $python -c "import websocket; print('websocket module:', websocket.__file__); print('create_connection:', hasattr(websocket, 'create_connection')); assert hasattr(websocket, 'create_connection'), 'Wrong websocket package is still being imported'"

Write-Host ''
Write-Host 'Installation OK.' -ForegroundColor Green
Write-Host ''
Write-Host 'Start chess-vision in a SECOND PowerShell window:'
Write-Host "  & '$python' '$(Join-Path $target 'main.py')' --no-debug --ws-port 9001 --ws-key chess_secret_2024"
Write-Host ''
Write-Host 'Then start Chess AI Pro normally and select:'
Write-Host '  Stockfish 19 - LIVE SCREEN'
Write-Host ''
Write-Host 'The launcher now uses hybrid vision automatically:'
Write-Host '  builtin screen vision + ws://127.0.0.1:9001 when chess-vision is running.'
Write-Host 'If the WebSocket server is offline, builtin screen vision continues to work.'
