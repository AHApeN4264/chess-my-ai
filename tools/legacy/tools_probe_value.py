"""Probe the value head against positions with a known ground truth.

The value is side-to-move relative centipawns. python-chess builds the
boards, so the FENs are always valid.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess

from engine.fast_evaluate import FastNNUEEvaluator

W = chess.WHITE
B = chess.BLACK
K, Q, R, P = chess.KING, chess.QUEEN, chess.ROOK, chess.PAWN


def board_from(placements, turn=W):
    b = chess.Board(None)
    for square, piece in placements:
        b.set_piece_at(square, piece)
    b.turn = turn
    b.clear_stack()
    return b


START = chess.Board()

CASES = [
    ("startpos (w to move)", START.copy(), 0),
    ("white KQ vs K", board_from([(chess.E1, chess.Piece(K, W)),
                                  (chess.D1, chess.Piece(Q, W)),
                                  (chess.E8, chess.Piece(K, B))]), 900),
    ("black KQ vs K", board_from([(chess.E1, chess.Piece(K, W)),
                                  (chess.E8, chess.Piece(K, B)),
                                  (chess.D8, chess.Piece(Q, B))]), -900),
    ("white KR vs K", board_from([(chess.E1, chess.Piece(K, W)),
                                  (chess.D1, chess.Piece(R, W)),
                                  (chess.E8, chess.Piece(K, B))]), 500),
    ("white KP vs K", board_from([(chess.E1, chess.Piece(K, W)),
                                  (chess.E2, chess.Piece(P, W)),
                                  (chess.E8, chess.Piece(K, B))]), 100),
    ("black KP vs K", board_from([(chess.E1, chess.Piece(K, W)),
                                  (chess.E8, chess.Piece(K, B)),
                                  (chess.E7, chess.Piece(P, B))]), -100),
    ("white KQ vs KR", board_from([(chess.E1, chess.Piece(K, W)),
                                   (chess.D1, chess.Piece(Q, W)),
                                   (chess.E8, chess.Piece(K, B)),
                                   (chess.H8, chess.Piece(R, B))]), 400),
]


def main():
    ev = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    print(f"{'case':22s} {'truth':>7} {'eval':>8} {'abs_err':>8}")
    tot = 0
    for name, board, truth in CASES:
        v = ev.evaluate(board)
        tot += abs(v - truth)
        print(f"{name:22s} {truth:>7} {v:>8} {abs(v - truth):>8}")
    print(f"{'MEAN ABS ERROR':22s} {'':>7} {'':>8} {tot / len(CASES):>8.0f}")


if __name__ == "__main__":
    main()
