"""Policy alignment helpers (§116-117 label sanity).

KNOWN ISSUE (documented, NOT silently patched):
  model.features.board_to_features() uses STM perspective for Black
  (mirrors squares via sq ^ 56 and swaps colors), so the VALUE head is
  correctly STM-aligned. But training policy targets (V8Dataset and
  derivatives) use RAW from_square/to_square without mirroring, and
  engine/search.py consumes pf[m.from_square] raw as well.

  Result: for White to move everything is aligned; for Black to move the
  policy head learns/consumes squares in the UNMIRRORED frame while the
  trunk features are MIRRORED. Value is unaffected (STM scalar), policy
  ordering for Black may be systematically weaker — a plausible contributor
  to the 10M-vs-100K conversion gap (§112-113).

  Compatibility rule: V10.3 weights were trained with the current
  convention, so inference MUST keep the same convention for V10.3
  (frozen baseline). V10.4 data pipeline SHOULD adopt the corrected
  STM-mirrored policy targets (opt-in) and A/B the difference.

  This module provides the correct STM mapping helpers + a checker used
  by the label-sanity test. No inference path imports this to change
  behavior implicitly.
"""
from __future__ import annotations

import chess


def mirror_sq(sq: int) -> int:
    return int(sq) ^ 56


def stm_policy_squares(move: chess.Move, turn: bool) -> tuple[int, int]:
    """Correct STM-frame (from,to) for a move played by `turn`."""
    f, t = int(move.from_square), int(move.to_square)
    if turn == chess.WHITE:
        return f, t
    return mirror_sq(f), mirror_sq(t)


def raw_policy_squares(move: chess.Move) -> tuple[int, int]:
    return int(move.from_square), int(move.to_square)


def alignment_report(board: chess.Board, move: chess.Move) -> dict:
    raw = raw_policy_squares(move)
    stm = stm_policy_squares(move, board.turn)
    return {
        "turn": "white" if board.turn == chess.WHITE else "black",
        "raw": raw,
        "stm": stm,
        "mismatched": raw != stm,
        "fen": board.fen(),
        "uci": move.uci(),
    }
