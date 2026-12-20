"""Explicit runtime prerequisites for tests that exercise real assets."""
import os
from pathlib import Path
import shutil
import unittest

ROOT = Path(__file__).resolve().parents[1]


def require_stockfish():
    configured = os.environ.get('CHESS_STOCKFISH_PATH', '').strip()
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f'Invalid CHESS_STOCKFISH_PATH: {path}')
        return str(path)
    installed = shutil.which('stockfish')
    if installed:
        return installed
    path = (ROOT / 'stockfish' / 'stockfish-windows-x86-64-universal.exe'
            if os.name == 'nt' else Path('/usr/games/stockfish'))
    if path.is_file() and os.access(path, os.X_OK):
        return str(path)
    raise unittest.SkipTest('Stockfish UCI executable unavailable; set CHESS_STOCKFISH_PATH')


def require_checkpoints(*paths):
    missing = [name for name in paths if not (ROOT / name).is_file()]
    if missing:
        raise unittest.SkipTest('ASSET_REQUIRED: install real checkpoint(s): ' + ', '.join(missing))
