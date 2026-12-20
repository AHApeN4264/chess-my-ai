"""Syzygy tablebase probe. Tablebase truth (WDL/DTZ) outranks heuristics.

If no tablebase files are configured, everything reports `available=False`
and callers fall back to heuristics — never fabricated results.
Configure with: TABLEBASE_PATH env var or engine/tablebase.py TB_PATHS edit.
"""

from __future__ import annotations

import os

TB_PATHS = [p for p in (
    os.environ.get("TABLEBASE_PATH", ""),
    os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "syzygy"),
    r"C:\syzygy",
    "/usr/share/syzygy",
) if p]


def available(path: str | None = None) -> bool:
    try:
        import chess.syzygy  # noqa: F401
    except Exception:
        return False
    dirs = [path] if path else TB_PATHS
    return any(d and os.path.isdir(d) for d in dirs)


def probe_wdl(board, path: str | None = None) -> int | None:
    """WDL from side-to-move perspective: 2/1 win, 0 draw, -1/-2 loss."""
    try:
        import chess.syzygy as _syz
    except Exception:
        return None
    dirs = [path] if path else [d for d in TB_PATHS if os.path.isdir(d)]
    if not dirs:
        return None
    try:
        pieces = len(board.piece_map())
    except Exception:
        return None
    if pieces > 7:
        return None
    for d in dirs:
        try:
            with _syz.open_tablebase(d) as tb:
                return int(tb.probe_wdl(board))
        except Exception:
            continue
    return None


def probe_dtz(board, path: str | None = None) -> int | None:
    try:
        import chess.syzygy as _syz
    except Exception:
        return None
    dirs = [path] if path else [d for d in TB_PATHS if os.path.isdir(d)]
    if not dirs:
        return None
    try:
        if len(board.piece_map()) > 7:
            return None
    except Exception:
        return None
    for d in dirs:
        try:
            with _syz.open_tablebase(d) as tb:
                return int(tb.probe_dtz(board))
        except Exception:
            continue
    return None


def status() -> dict:
    return {"available": available(),
            "paths": [d for d in TB_PATHS if os.path.isdir(d)],
            "backend": "python-chess-syzygy" if _has_backend() else "missing"}


def _has_backend() -> bool:
    try:
        import chess.syzygy  # noqa: F401
        return True
    except Exception:
        return False
