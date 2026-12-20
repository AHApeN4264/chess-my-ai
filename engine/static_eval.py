"""Instant static evaluation: material + piece-square tables.

Deterministic, side-to-move perspective, centipawns.  No neural net, no
engine: a full 30-reply ranking costs well under a millisecond, so it can
run on EVERY fresh position (ponder ordering, fast-lane triggers, threat
radar) without touching engine time budgets.

 Positive  = good for the side to move.
 Negative  = bad  for the side to move.
"""

import chess

VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_PAWN = (
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
)
_KNIGHT = (
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
)
_BISHOP = (
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
)
_ROOK = (
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
)
_QUEEN = (
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
)
_KING = (
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
)

_PST = {
    chess.PAWN: _PAWN,
    chess.KNIGHT: _KNIGHT,
    chess.BISHOP: _BISHOP,
    chess.ROOK: _ROOK,
    chess.QUEEN: _QUEEN,
    chess.KING: _KING,
}


def _pst_index(piece_type, square, color):
    """Tables above are written rank8-first (a8 = index 0)."""
    if color == chess.WHITE:
        rank_from_top = 7 - chess.square_rank(square)
    else:
        rank_from_top = chess.square_rank(square)
    return rank_from_top * 8 + chess.square_file(square)


def score_static(board) -> int:
    """Centipawns from the side-to-move point of view."""
    total = 0
    try:
        items = board.piece_map().items()
    except Exception:
        return 0
    for sq, pc in items:
        try:
            v = VALUES.get(pc.piece_type, 0) + \
                _PST[pc.piece_type][_pst_index(pc.piece_type, sq, pc.color)]
        except Exception:
            v = 0
        total += v if pc.color == chess.WHITE else -v
    try:
        if board.turn == chess.BLACK:
            total = -total
    except Exception:
        pass
    return int(total)


def rank_replies(board):
    """All legal replies, most dangerous for us FIRST.

    ``board`` is the position with the OPPONENT to move.  Returns a list
    of ``(uci, static_cp)`` where ``static_cp`` is our static score AFTER
    the reply (side-to-move = us), ascending: the lowest value is the
    reply that hurts us most.  Pure python, no engine involved.
    """
    out = []
    try:
        legal = list(board.legal_moves)
    except Exception:
        return out
    for m in legal:
        try:
            bb = board.copy(stack=False)
            bb.push(m)
            out.append((m.uci(), score_static(bb)))
        except Exception:
            continue
    out.sort(key=lambda r: r[1])
    return out
