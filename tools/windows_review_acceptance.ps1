param(
    [Parameter(Mandatory=$true)][string]$StockfishPath,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$stockfish = (Resolve-Path -LiteralPath $StockfishPath).Path
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $env:CHESS_STOCKFISH_PATH = $stockfish
    & $Python -c "import tkinter, screen_autoplay, chess_ai_pro_launcher; import os, chess.engine; engine = chess.engine.SimpleEngine.popen_uci(os.environ['CHESS_STOCKFISH_PATH'], timeout=5); engine.quit()"
    if ($LASTEXITCODE -ne 0) { throw 'Desktop imports or Stockfish UCI handshake failed' }
    foreach ($suite in @('tests/test_move_reviewer.py', 'tests/test_screen_authority.py', 'tests/test_review_screen_integration.py', 'tests/test_release_launcher_ipc.py')) {
        & $Python tools/run_tests.py --quiet --suite $suite
        if ($LASTEXITCODE -ne 0) { throw "Failed: $suite" }
    }
    Write-Host 'Prerequisites and deterministic contracts passed. Interactive capture/DPI/Vision/shutdown still require manual verification; see docs/release-hardening.md.'
} finally {
    Pop-Location
}
