"""Shared council context. All agents reuse ONE board, ONE candidate list,
ONE NN-eval cache, ONE PV map, ONE transposition/eval cache and ONE
deadline — no agent re-computes the position from scratch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

MATE_SCORE = 1_000_000

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


@dataclass
class CandidateMove:
    move: chess.Move
    base_score: float = 0.0      # search score (cp, STM)
    nn_score: float = 0.0        # raw NN eval after the move (cp, STM)
    pv: list = field(default_factory=list)


@dataclass
class AgentResult:
    agent: str
    deltas: dict = field(default_factory=dict)   # uci -> score delta (cp)
    vetoes: list = field(default_factory=list)   # (uci, reason)
    info: dict = field(default_factory=dict)     # per-move diagnostics
    ms: float = 0.0


class AgentContext:
    """Everything agents share. `nn_eval(board)` is cached by FEN."""

    def __init__(self, board: chess.Board, candidates: list[CandidateMove],
                 nn_eval=None, pv_map: dict | None = None,
                 eval_cache: dict | None = None,
                 history_counts: dict | None = None,
                 current_eval_cp: float = 0.0,
                 deadline: float | None = None,
                 winning_threshold_cp: int = 500):
        self.board = board
        self.candidates = list(candidates)
        self.nn_eval = nn_eval
        self.pv_map = pv_map or {}
        self.eval_cache: dict = eval_cache if eval_cache is not None else {}
        self.history_counts = history_counts or {}
        self.current_eval_cp = float(current_eval_cp)
        self.deadline = deadline
        self.winning_threshold_cp = int(winning_threshold_cp)
        self.shared: dict = {}

    def time_left(self) -> float:
        if self.deadline is None:
            return 1e9
        return max(0.0, self.deadline - time.perf_counter())

    def out_of_time(self) -> bool:
        return self.time_left() <= 0.0

    def cached_eval(self, board: chess.Board) -> float | None:
        try:
            key = board.fen()
        except Exception:
            return None
        if key in self.eval_cache:
            return self.eval_cache[key]
        if self.nn_eval is None:
            return None
        try:
            v = float(self.nn_eval(board))
        except Exception:
            return None
        self.eval_cache[key] = v
        return v


class Agent:
    name = "base"
    expensive = False
    # Tier: 0 = micro-checks (always), 1 = normal review, 2 = deep
    # re-search (only when the TimeAgent allows it).
    tier = 1

    def evaluate(self, ctx: AgentContext) -> AgentResult:
        raise NotImplementedError


def material_cp_stm(board: chess.Board) -> int:
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * len(board.pieces(pt, chess.WHITE))
        s -= v * len(board.pieces(pt, chess.BLACK))
    return s if board.turn == chess.WHITE else -s


def uci_of(m: chess.Move) -> str:
    try:
        return m.uci()
    except Exception:
        return str(m)


def is_real_legal(board: chess.Board, move: chess.Move) -> bool:
    """True legal move in REAL chess. Rejects the python-chess quirk where
    capturing the enemy king passes the move generator."""
    try:
        if move not in board.legal_moves:
            return False
        victim = board.piece_at(move.to_square)
        if victim is not None and victim.piece_type == chess.KING:
            return False
        return True
    except Exception:
        return False
