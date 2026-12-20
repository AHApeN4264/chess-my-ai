"""Players: neural model wrapper + fast baselines (random, material heuristic).

Baselines run fully on CPU with no inference; neural play goes through the
shared BatchInferenceEngine (never one engine per game).
"""
import random

import chess

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material_eval(board):
    s = 0
    for pt, v in PIECE_CP.items():
        s += len(board.pieces(pt, chess.WHITE)) * v
        s -= len(board.pieces(pt, chess.BLACK)) * v
    return s if board.turn == chess.WHITE else -s


class RandomPlayer:
    key = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def select(self, boards, **_):
        out = []
        for b in boards:
            legal = list(b.legal_moves)
            out.append((self.rng.choice(legal) if legal else None, 1.0 / max(1, len(legal)), 0.0))
        return out


class MaterialPlayer:
    """1-ply material greedy with tiny noise tiebreak. No search, no net."""
    key = "material"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def select(self, boards, **_):
        out = []
        for b in boards:
            legal = list(b.legal_moves)
            if not legal:
                out.append((None, 0.0, 0.0))
                continue
            best, best_s = legal[0], -10**18
            for m in legal:
                cap = b.piece_at(m.to_square)
                s = (PIECE_CP[cap.piece_type] if cap else 0)
                if b.gives_check(m):
                    s += 50
                if m.promotion:
                    s += 800
                s += self.rng.random()
                if s > best_s:
                    best, best_s = m, s
            out.append((best, 1.0, float(material_eval(b)) / 1000.0))
        return out


class ModelSpec:
    def __init__(self, name, path, params, model_hash):
        self.name = name
        self.path = path
        self.params = params
        self.hash = model_hash
