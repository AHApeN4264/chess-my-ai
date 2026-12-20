"""Audit probe: legality + speed + value sanity on real positions.

Boards are built with python-chess (never hand-typed FENs), so the probe
cannot fail for its own reasons.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess
import torch

from engine.uci import UCIEngine
from engine.search import SearchLimits
from engine.adaptive import (complexity_score, level_for, adaptive_depth,
                             LEVEL_NAMES)


def line(fens_line):
    b = chess.Board()
    for u in fens_line:
        b.push(chess.Move.from_uci(u))
    return b


POSITIONS = [
    chess.Board(),
    line(["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    line(["d2d4", "d7d5", "c2c4", "e7e6"]),
    line(["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4"]),
    line(["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]),
]

ENDGAME = chess.Board(chess.STARTING_FEN)
ENDGAME.clear()
for sq, pc in ((chess.E1, chess.Piece(chess.KING, chess.WHITE)),
               (chess.E8, chess.Piece(chess.KING, chess.BLACK)),
               (chess.D1, chess.Piece(chess.QUEEN, chess.WHITE))):
    ENDGAME.set_piece_at(sq, pc)
ENDGAME.turn = chess.WHITE
ENDGAME.clear_stack()
POSITIONS.append(ENDGAME)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = UCIEngine(model_path="models/v8_3m_strong.pt", device=device,
                       hash_size_mb=64)
    print("[probe] device=" + device)
    bad = 0
    for board in POSITIONS:
        c = complexity_score(board)
        lvl = level_for(c)
        depth = adaptive_depth(8, lvl, c)
        t0 = time.perf_counter()
        move, score, _pv = engine.searcher.iterative_deepening(
            board.copy(stack=True), SearchLimits(movetime=800,
                                                 use_book=False,
                                                 use_experience=False),
            depth_cap=depth)
        ms = int((time.perf_counter() - t0) * 1000)
        has_legal = len(list(board.legal_moves)) > 0
        if not has_legal:
            legal = (move is None)        # no legal moves -> None is correct
        else:
            legal = (move is not None and move in board.legal_moves)
        if not legal:
            bad += 1
        print("%-40s complex=%5.2f %-10s depth=%2d -> %-6s score=%7d "
              "nodes=%8d nps=%8d ms=%5d legal=%s"
              % (board.fen()[:40], c, LEVEL_NAMES[lvl], depth, str(move),
                 score, engine.searcher.stats.nodes,
                 engine.searcher.stats.nps(), ms, legal))
    print("[probe] illegal moves:", bad, "/", len(POSITIONS))


if __name__ == "__main__":
    main()
