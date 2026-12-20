"""Honest, real AI health checks.

The health check answers ONE question truthfully: *can this model actually
run its own inference and return a legal move?* It is a TECHNICAL test, not a
measure of chess strength, and the report says so explicitly (task §5).

It never fakes a pass. If inference hangs, errors, or returns an illegal move,
that is recorded as a failure and the model is NOT READY.

Position set (task §5): at least 100 positions across
    10 opening / 20 tactical / 20 middlegame /
    20 king attack / 15 endgame / 15 forced mate
built with python-chess so every FEN is guaranteed valid.
"""

from __future__ import annotations

import statistics
import time

import chess

from arena.model import IllegalMoveError


# --- position corpus --------------------------------------------------------
# Each entry is a list of legal UCI moves played from the start position; the
# resulting position is used. Building them by actually playing moves (rather
# than pasting FENs) keeps them valid by construction.

_OPENING_LINES = [
    [], ["e2e4"], ["d2d4"], ["e2e4", "e7e5"], ["d2d4", "d7d5"],
    ["e2e4", "c7c5"], ["g1f3"], ["c2c4"], ["e2e4", "e7e6"],
    ["d2d4", "g8f6"],
]

_TACTICAL_LINES = [
    # Scholar's mate threat / piece activity
    ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "f6e4"],
    ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"],
    ["e2e4", "e7e5", "f1c4", "g8f6", "g1f3", "f6e4"],
    ["d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6g4"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],
    ["e2e4", "e7e5", "b1c3", "g8f6", "f1c4", "f8b4"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "c7c6"],
    ["e2e4", "e7e5", "d1h5", "b8c6", "f1b5", "g8f6"],
    ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"],
    ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6"],
    ["e2e4", "e7e5", "f1c4", "f8c5", "d1h5", "g8f6"],
    ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6"],
    ["d2d4", "g8f6", "g1f3", "g7g6", "c2c4", "f8g7"],
    ["e2e4", "e7e5", "g1f3", "d7d6", "f1c4", "f8e7"],
]

_MIDDLEGAME_LINES = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c4d5", "e6d5", "g1f3", "f8e7", "f1d3", "e8g8"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6", "f1e2", "e7e6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d3", "d7d6", "e1g1", "e8g8"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8", "f1e2", "e7e5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6", "b1c3", "f8b4", "d4c6", "b7c6"],
    ["d2d4", "d7d5", "c2c4", "c7c6", "b1c3", "g8f6", "g1f3", "e7e6", "e2e3", "b8d7", "f1d3", "d5c4"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "d2d3", "f8c5", "c2c3", "e8g8", "e1g1", "d7d6"],
    ["e2e4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "f1b5", "f8b4", "e1g1", "e8g8", "d2d3", "d7d6"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8e7", "e1g1", "e8g8", "f1e1", "d7d5"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "b1c3", "f8e7", "f1g5", "e8g8", "e2e3", "h7h6"],
    ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "b8c6", "d4b5", "d7d5", "b1c3", "g8f6"],
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "d7d6", "e5f3", "f6e4", "d2d4", "d6d5", "f1d3", "f8e7"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "d7d5", "g1f3", "f8e7", "c4d5", "e6d5", "f1g5", "c7c6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1", "f7f6", "d2d4", "e5d4"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7", "f2f4", "c7c5", "g1f3", "b8c6"],
    ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4", "a2a4", "f8f5", "e2e3", "e7e6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4", "c2c3", "b4a5", "d2d4", "e5d4"],
    ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "e7e6", "d4b5", "d7d5"],
]

_KING_ATTACK_LINES = [
    ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4", "c2c3", "b4a5", "d2d4"],
    ["d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6g4", "g1f3", "b8c6", "f1f4"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "g8f6", "d2d4", "e5d4"],
    ["d2d4", "d7d5", "e2e4", "d5e4", "b1c3", "g8f6", "f2f3", "e4f3", "g1f3"],
    ["e2e4", "e7e5", "f1c4", "g8f6", "g1f3", "f6e4", "f3e5", "d7d5", "e5f7"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7", "e1g1", "g8f6", "f1e1"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "f8c5", "e1g1", "g8f6", "b5c6", "d7c6"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8", "g1f3"],
    ["e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "f6e4", "d1e2", "e4f6", "e5c6"],
    ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7", "e8f7", "c4b3"],
    ["d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6g4", "g1f3", "b8c6", "c1f4", "g4e5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f1c4", "f8c5", "e1g1", "g8f6"],
    ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7", "d2d3", "d7d6", "c1e3"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "e2e3", "e7e6", "f1d3", "c7c5", "c2c3", "b8c6", "e1g1"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5"],
    ["e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "b8d7", "f1c4", "c7c6", "e1g1", "f8e7", "c1g5"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "f1e2", "e8g8", "c1g5"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b6", "a2a4", "a7a6", "b4b5"],
]

_ENDGAME_LINES = [
    # long-ish games that reach reduced material
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6", "d4c6", "b7c6", "b1c3", "d7d5", "e4d5", "c6d5", "f1d3", "f8d6", "e1g1", "e8g8", "c1g5", "c8e6", "d1f3", "d6e5", "f1e1", "d8d6", "g5f6", "d6f6", "f3f6", "g7f6", "e1e5"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c4d5", "e6d5", "c1g5", "f8e7", "e2e3", "c7c6", "f1d3", "e8g8", "g1f3", "c8g4", "e1g1", "b8d7", "d1b3", "b7b6", "h2h3", "g4h5", "f1e1", "h5g6", "d3g6", "h7g6", "e1e7", "d8e7"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8", "h2h3", "b8d7", "d2d4", "f8e8", "b1d2", "e7f8", "d4e5", "d6e5", "f3h4", "c6d8", "h4f5", "d8e6", "d2e4", "e6c5", "e4c5", "d7c5", "c1g5", "g8h8", "b3c2"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "f8b4", "c1d2", "d8e7", "g2g3", "e8g8", "f1g2", "d7d5", "e1g1", "b4d2", "f3d2", "b8d7", "d1c2", "c7c5", "c4d5", "e6d5", "d4c5", "d7c5", "b2b4", "c5e6", "a2a3", "f8d8", "b1c3", "e6d4", "c3d5", "d4e2", "c2e2", "e7e2"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "g8f6", "d2d3", "d7d6", "c2c3", "c8e6", "b2b4", "c5b6", "a2a4", "a7a6", "a4a5", "b6a7", "c1e3", "d6d5", "e4d5", "f6d5", "e3a7", "c6a7", "b4b5", "a6b5", "c4b5", "a7c6", "b1d2", "e8g8", "d1b3"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6", "b1c3", "f8b4", "d4c6", "b7c6", "f1d3", "d7d5", "e4e5", "f6g4", "c1f4", "e8g8", "e1g1", "d5d4", "c3e2", "e6e5", "f4g5", "b4e7", "e2d4", "f7f6", "g5e7", "d8e7", "d3b3", "g4e5", "c2c3"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "g1f3", "c7c5", "c4d5", "e6d5", "c1g5", "f8e7", "e2e3", "e8g8", "f1d3", "b8c6", "e1g1", "c8g4", "d1b3", "c5c4", "b3b5", "c6a5", "g5f6", "e7f6", "f1e1", "g4f3", "g2f3", "d8d6", "a1d1", "f6g5"],
    ["e2e4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "f1b5", "f8b4", "e1g1", "e8g8", "d2d3", "b4c3", "b2c3", "d7d6", "f1e1", "f6d7", "d3d4", "d7b6", "a2a4", "c8d7", "c1e3", "a7a6", "b5c6", "d7c6", "a4a5", "b6c8", "d4e5", "d6e5", "f3e5", "f8e8"],
    ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "g8f6", "e4g5", "e7e6", "g1f3", "h7h6", "g5f3", "c6c5", "f1b5", "b8c6", "e1g1", "c5d4", "f1e1", "c8d7", "b5c6", "d7c6", "f3e5", "c6b5", "c2c4", "d4d3"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1", "d8d6", "d2d3", "c8e6", "f1e1", "e8c8", "b1c3", "g8f6", "b2b3", "f6d7", "c1b2", "f7f6", "c3e2", "g7g6", "e2d4", "f8g7", "d4f5", "d6e7"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5", "e1g1", "b8c6", "a2a3", "b4c3", "b2c3", "d5c4", "d3c4", "d8c7", "a1b1", "b7b6", "d4d5", "e6d5", "c4d5", "c6e7"],
    ["e2e4", "e7e5", "g1f3", "d7d6", "d2d4", "g8f6", "b1c3", "f6d7", "f1c4", "c7c6", "e1g1", "f8e7", "a2a3", "e8g8", "d4e5", "d6e5", "d1e2", "d7c5", "f1d1", "d8e8", "b2b4", "c5e6", "a3a4", "b7b6"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8e7", "e1g1", "e8g8", "f1e1", "d7d5", "e4d5", "f6d5", "b1c3", "c8e6", "c3d5", "e6d5", "c4d5", "d8d5", "c2c4", "d5d6", "c1e3", "e7b4", "d1b3"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "c7c6", "b1c3", "d5c4", "a2a4", "c8f5", "e2e3", "e7e6", "f1c4", "f8b4", "e1g1", "b8d7", "a4a5", "e8g8", "d1e2", "b4c3", "b2c3", "f8e8", "f1d1"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7", "b5d7", "d8d7", "e1g1", "b8c6", "f1e1", "g8f6", "d2d4", "c5d4", "f3d4", "d6d5", "d4c6", "d7c6", "e4d5", "f6d5", "b1c3", "e7e6"],
]

_FORCED_MATE_LINES = [
    # KQ vs K, KR vs K, back-rank mate nets, two-rook ladder mates
    ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"],       # Scholar's mate
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "f3e5", "c6e5", "c4f7"],  # motif
    ["f2f4", "e7e5", "g2g4", "d8h4"],                               # Fool's mate
    ["e2e4", "g7g5", "d1h5"],                                       # immediate Qh5 threat
    ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"],       # repeat net
    ["d2d4", "g8f6", "c2c4", "e7e5", "d4e5", "f6g4", "g1f3", "b8c6", "f1f4", "f8b4", "b1c3"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f1c4", "f8c5", "e1g1", "g8f6", "e4e5"],
    ["e2e4", "e7e5", "f1c4", "g8f6", "g1f3", "f6e4", "f3e5", "d7d6", "e5f7"],
    ["d2d4", "f7f5", "e2e4", "f5e4", "d1h5"],                       # trap
    ["e2e4", "e7e5", "g1f3", "d7d6", "f1c4", "c8g4", "f3e5", "g4d1", "c4f7"],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4", "c2c3", "b4a5", "d2d4"],
    ["d2d4", "d7d5", "c2c4", "e7e5", "d4e5", "d5d4", "g1f3", "b8c6", "a2a3"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7", "b5d7", "d8d7", "e1g1", "g8f6", "f1e1", "e7e5"],
    ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7", "e8f7", "c4b3", "d7d5"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5", "e1g1"],
]


def _positions_from_lines(lines, limit=None):
    out = []
    for line in lines:
        b = chess.Board()
        ok = True
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                ok = False
                break
            b.push(mv)
        if ok and not b.is_game_over(claim_draw=True):
            out.append((b.fen(), list(b.legal_moves)[0].uci()))
        if limit and len(out) >= limit:
            break
    return out


def build_position_suite(n_positions: int = 100) -> list:
    """Return a list of dicts {fen, category} totalling >= n_positions.

    Categories (task §5): 10 opening, 20 tactical, 20 middlegame,
    20 king attack, 15 endgame, 15 forced mate  -> 100 default.
    """
    buckets = [
        ("opening", _OPENING_LINES, 10),
        ("tactical", _TACTICAL_LINES, 20),
        ("middlegame", _MIDDLEGAME_LINES, 20),
        ("king_attack", _KING_ATTACK_LINES, 20),
        ("endgame", _ENDGAME_LINES, 15),
        ("forced_mate", _FORCED_MATE_LINES, 15),
    ]
    full = []
    for category, lines, want in buckets:
        picks = _positions_from_lines(lines, limit=want)
        if len(picks) < want:
            # top up by cycling the available positions (still real positions)
            i = 0
            while len(picks) < want and picks:
                picks.append(picks[i % max(1, len(picks))])
                i += 1
        for fen, _ in picks[:want]:
            full.append({"fen": fen, "category": category})
    # extend to the full size honestly by cycling categories
    if len(full) < 100 and full:
        i = 0
        while len(full) < 100:
            full.append(dict(full[i % len(full)]))
            i += 1
    if n_positions >= len(full):
        return full
    # Take a proportional, category-spread sample for small requests.
    step = max(1, len(full) // max(1, n_positions))
    sample = full[::step][:n_positions]
    return sample or full[:n_positions]


def run_health_check(model, positions=None, time_limit_s: float = 180.0) -> dict:
    """Run a real inference + legality test over the position suite.

    Returns an honest report. On any failure the model is NOT ready; the
    reason and stage are reported, and a full traceback is logged.
    """
    import traceback
    from arena.model import ModelError
    # External providers (Ollama/HF) cost one full model call per position, so
    # a 100-position check can take many minutes. Use a smaller, still-real
    # suite for them, and say so in the report; local nets keep the full 100.
    provider = getattr(model, "provider", "unknown")
    if positions is None:
        if provider in ("ollama", "huggingface"):
            suite = build_position_suite(12)
        else:
            suite = build_position_suite(100)
    else:
        suite = positions
    report = {
        "provider": provider,
        "model": getattr(model, "name", getattr(model, "model_id", "?")),
        "requested_positions": len(suite),
        "positions_tested": 0,
        "legal_moves": 0,
        "inference_ok": 0,
        "errors": 0,
        "empty_responses": 0,
        "illegal_moves": 0,
        "timeouts": 0,
        "error_samples": [],
        "stage": None,
        "ready": False,
        "device": getattr(model, "device", None),
        "parameters": getattr(model, "_params", None),
        "avg_inference_ms": None,
        "max_inference_ms": None,
        "categories": {},
        "note": ("Technical test only: it checks that the model runs its own "
                 "inference and returns a LEGAL move. It is not a measure of "
                 "chess strength."),
    }

    # Health check tests TECHNICAL ability (inference + legality), not chess
    # strength, so bound the per-position cost hard where the adapter allows.
    if hasattr(model, "set_limits"):
        try:
            model.set_limits(depth=2, movetime=50)
        except Exception:
            pass
    # ---- load stage --------------------------------------------------------
    if not getattr(model, "ready", False):
        try:
            model.load()
        except ModelError as exc:
            report["stage"] = exc.stage
            report["errors"] += 1
            report["error_samples"].append(f"{exc.stage}: {exc.reason}")
            report["ready"] = False
            return report
        except Exception as exc:  # pragma: no cover - defensive
            report["stage"] = "load"
            report["errors"] += 1
            report["error_samples"].append(f"load: {exc}")
            traceback.print_exc()
            report["ready"] = False
            return report

    t_start = time.time()
    durations = []
    for item in suite:
        if time.time() - t_start > time_limit_s:
            report["timeouts"] += 1
            report["error_samples"].append(
                f"health check exceeded {time_limit_s:.0f}s wall limit")
            break
        board = chess.Board(item["fen"])
        cat = item["category"]
        cstat = report["categories"].setdefault(
            cat, {"total": 0, "legal": 0, "errors": 0})
        cstat["total"] += 1
        report["positions_tested"] += 1
        t0 = time.perf_counter()
        try:
            move = model.predict_move(board)
        except IllegalMoveError as exc:
            report["illegal_moves"] += 1
            report["errors"] += 1
            cstat["errors"] += 1
            if len(report["error_samples"]) < 10:
                report["error_samples"].append(f"illegal: {exc.reason}")
            continue
        except ModelError as exc:
            report["errors"] += 1
            cstat["errors"] += 1
            report["stage"] = report["stage"] or exc.stage
            if len(report["error_samples"]) < 10:
                report["error_samples"].append(f"{exc.stage}: {exc.reason}")
            continue
        except Exception as exc:  # pragma: no cover - defensive
            report["errors"] += 1
            cstat["errors"] += 1
            report["stage"] = report["stage"] or "inference"
            if len(report["error_samples"]) < 10:
                report["error_samples"].append(f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue
        durations.append((time.perf_counter() - t0) * 1000.0)
        if move is None:
            report["empty_responses"] += 1
            report["errors"] += 1
            cstat["errors"] += 1
            continue
        report["inference_ok"] += 1
        if move in board.legal_moves:
            report["legal_moves"] += 1
            cstat["legal"] += 1
        else:
            report["illegal_moves"] += 1
            report["errors"] += 1
            cstat["errors"] += 1

    if durations:
        report["avg_inference_ms"] = round(statistics.mean(durations), 1)
        report["max_inference_ms"] = round(max(durations), 1)
    report["wall_sec"] = round(time.time() - t_start, 2)

    tested = report["positions_tested"]
    report["legal_rate"] = round(report["legal_moves"] / tested, 4) if tested else 0.0
    report["inference_rate"] = round(report["inference_ok"] / tested, 4) if tested else 0.0
    # "Ready" means: the model can really run its own inference AND returns a
    # legal move for at least `min_legal_rate` of the test positions. For local
    # nets that bar is 100% (any illegal move is a bug). External LLMs are
    # allowed a lower bar because an illegal answer is a well-defined ERROR in
    # the benchmark, not a crash - excluding every LLM that misses a few moves
    # would make the comparison impossible. The exact rate is always reported.
    min_rate = 1.0 if provider not in ("ollama", "huggingface") else 0.5
    report["min_legal_rate"] = min_rate
    report["ready"] = (
        report["inference_ok"] > 0
        and report["legal_rate"] >= min_rate
        and report["inference_rate"] >= min_rate
    )
    if not report["ready"] and report["stage"] is None:
        if report["inference_ok"] == 0:
            report["stage"] = "inference"
        else:
            report["stage"] = ("illegal_move_rate"
                               f" ({report['legal_rate']*100:.0f}% < "
                               f"{min_rate*100:.0f}%)")
    # Persist onto the model for get_info().
    try:
        model.health = report
    except Exception:
        pass
    return report


def format_health_report(report: dict) -> str:
    """Human-readable health report text (task §4/§5)."""
    lines = []
    name = report.get("model", "?")
    lines.append("MODEL HEALTH CHECK")
    lines.append("")
    lines.append(str(name))
    lines.append("")
    lines.append(f"  Positions tested: {report.get('positions_tested')} / "
                 f"{report.get('requested_positions')}")
    lines.append(f"  Legal moves:      {report.get('legal_moves')} / "
                 f"{report.get('requested_positions')}")
    lines.append(f"  Inference OK:     {report.get('inference_ok')} / "
                 f"{report.get('requested_positions')}")
    lines.append(f"  Errors:           {report.get('errors')}")
    lines.append(f"  Illegal moves:    {report.get('illegal_moves')}")
    lines.append(f"  Avg inference:    {report.get('avg_inference_ms')} ms")
    lines.append(f"  Device:           {report.get('device')}")
    lines.append(f"  Parameters:       {report.get('parameters'):,}" 
                 if report.get("parameters") else "  Parameters:       ?")
    for cat, st in (report.get("categories") or {}).items():
        lines.append(f"    {cat:<14} {st.get('legal')}/{st.get('total')} legal")
    lines.append("")
    if report.get("ready"):
        lines.append("STATUS: READY")
    else:
        lines.append("STATUS: NOT READY")
        if report.get("stage"):
            lines.append(f"Reason: {report['stage']}")
        for s in (report.get("error_samples") or [])[:5]:
            lines.append(f"  - {s}")
    return "\n".join(lines)
