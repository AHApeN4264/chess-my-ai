"""Honest win adjudication for fast tournaments (§3-§7).

Never adjudicates on a single value spike. A resignation requires ALL of:
  * high |value| (STM POV, tanh units),
  * high policy confidence,
  * stability over a window (low stddev, consistent sign, no big reversal),
  * same leading side through the window,
  * material confirmation (STM centipawns),
  * only STRONGLY_WINNING / FORCED_WIN / MATE levels may resign early.

Levels: DRAWISH < UNCLEAR < SLIGHT_ADVANTAGE < CLEAR_ADVANTAGE <
        STRONGLY_WINNING < FORCED_WIN < MATE.
CLEAR_ADVANTAGE never resigns by itself.

Also: cheap king-attack signal (§30) and decisive-state detector (§6)
used for adjudication gating and suspicious mining (auxiliary only,
never a substitute for teacher evidence).
"""
from collections import deque
from dataclasses import dataclass, field

import chess

DRAWISH = "DRAWISH"
UNCLEAR = "UNCLEAR"
SLIGHT_ADVANTAGE = "SLIGHT_ADVANTAGE"
CLEAR_ADVANTAGE = "CLEAR_ADVANTAGE"
STRONGLY_WINNING = "STRONGLY_WINNING"
FORCED_WIN = "FORCED_WIN"
MATE = "MATE"

_LEVEL_RANK = {DRAWISH: 0, UNCLEAR: 1, SLIGHT_ADVANTAGE: 2,
               CLEAR_ADVANTAGE: 3, STRONGLY_WINNING: 4, FORCED_WIN: 5,
               MATE: 6}

# tanh(value) cut points for the *neural* levels (no teacher evidence).
_V_STRONG = 0.90
_V_CLEAR = 0.65
_V_SLIGHT = 0.35
_V_DRAWISH = 0.12


def assess_level(value, conf=0.0, material_cp=0, mate=False,
                 teacher_forced=False):
    """Map evidence to an advantage level. MATE/FORCED_WIN need hard proof:
    actual checkmate threat confirmed on board, or teacher evidence."""
    a = abs(float(value or 0.0))
    if mate:
        return MATE
    if teacher_forced and a >= _V_STRONG:
        return FORCED_WIN
    if a >= _V_STRONG:
        return STRONGLY_WINNING
    if a >= _V_CLEAR:
        return CLEAR_ADVANTAGE
    if a >= _V_SLIGHT:
        return SLIGHT_ADVANTAGE
    if a <= _V_DRAWISH:
        return DRAWISH
    return UNCLEAR


@dataclass
class AdjudConfig:
    enabled: bool = True
    window: int = 8
    min_value: float = 0.90
    min_conf: float = 0.55
    max_std: float = 0.06
    min_material_cp: int = 150
    max_reversal: float = 0.35
    resign_plies: int = 8  # consecutive adjudicable plies before resign


@dataclass
class _Window:
    vals: deque = field(default_factory=deque)
    confs: deque = field(default_factory=deque)

    def push(self, v_white, conf, n):
        self.vals.append(float(v_white))
        self.confs.append(float(conf))
        while len(self.vals) > n:
            self.vals.popleft()
            self.confs.popleft()

    def stats(self):
        n = len(self.vals)
        if not n:
            return None
        mean = sum(self.vals) / n
        var = sum((x - mean) ** 2 for x in self.vals) / n
        return {"n": n, "mean": mean, "std": var ** 0.5,
                "min": min(self.vals), "max": max(self.vals),
                "mean_conf": sum(self.confs) / n,
                "sign": 1 if mean >= 0 else -1,
                "consistent": all((x >= 0) == (mean >= 0) for x in self.vals),
                "swing": max(self.vals) - min(self.vals)}


class AdjudicationPolicy:
    """Per-game stability tracker. Cheap: O(window) only when gated."""

    def __init__(self, cfg=None):
        self.cfg = cfg or AdjudConfig()
        self._w = _Window()
        self._run = 0
        self.level = UNCLEAR
        self._material_ok = False

    def reset(self):
        self._w = _Window()
        self._run = 0
        self.level = UNCLEAR

    def update(self, value_stm, conf, material_cp_stm, board_turn_white):
        """value_stm: tanh STM POV. Returns (winner|'1-0'|'0-1'|None, level).

        Must be called every ply; internally gates expensive stats behind
        |value| >= min_value so quiet play costs ~nothing."""
        cfg = self.cfg
        v_white = float(value_stm) if board_turn_white else -float(value_stm)
        m_white = float(material_cp_stm) if board_turn_white else -float(
            material_cp_stm)
        self.level = assess_level(value_stm, conf, m_white)
        if not cfg.enabled:
            return None, self.level
        if abs(float(value_stm)) < cfg.min_value:
            self._run = 0
            self._w = _Window()  # advantage lost -> restart stability
            return None, self.level
        self._w.push(v_white, conf, cfg.window)
        st = self._w.stats()
        ok = (
            st is not None
            and st["n"] >= min(cfg.window, cfg.resign_plies)
            and abs(st["mean"]) >= cfg.min_value
            and st["consistent"]
            and st["std"] <= cfg.max_std
            and st["mean_conf"] >= cfg.min_conf
            and st["swing"] <= cfg.max_reversal
            and ((m_white >= cfg.min_material_cp and st["sign"] > 0)
                 or (m_white <= -cfg.min_material_cp and st["sign"] < 0))
        )
        self._material_ok = abs(m_white) >= cfg.min_material_cp and (
            (m_white >= 0) == (st["sign"] > 0) if st else False)
        if ok and _LEVEL_RANK[self.level] >= _LEVEL_RANK[STRONGLY_WINNING]:
            self._run += 1
        else:
            self._run = 0
        if self._run >= cfg.resign_plies:
            return ("1-0" if st["sign"] > 0 else "0-1"), self.level
        return None, self.level


def king_attack_score(board):
    """Cheap 0..1 king-attack signal (§30): checks available, attackers near
    the enemy king, queen/rook coordination. Bitboards only, no search."""
    try:
        enemy = not board.turn
        ksq = board.king(enemy)
        if ksq is None:
            return 0.0
        score = 0.0
        attackers = board.attackers(board.turn, ksq)
        score += min(3, len(attackers)) / 3.0 * 0.35
        # sliding coordination: queen/rook on same rank/file/diag zone
        king_file = chess.square_file(ksq)
        king_rank = chess.square_rank(ksq)
        coord = 0
        for pt in (chess.QUEEN, chess.ROOK):
            for sq in board.pieces(pt, board.turn):
                if (chess.square_file(sq) == king_file
                        or chess.square_rank(sq) == king_rank
                        or abs(chess.square_file(sq) - king_file)
                        == abs(chess.square_rank(sq) - king_rank)):
                    coord += 1
                    break
        score += min(2, coord) / 2.0 * 0.25
        if board.is_check():
            score += 0.25
        # exposed king: few friendly pawns on adjacent files near king
        shield = 0
        for df in (-1, 0, 1):
            f = king_file + df
            if 0 <= f <= 7:
                for r in range(8):
                    p = board.piece_at(chess.square(f, r))
                    if p is not None and p.piece_type == chess.PAWN \
                            and p.color == enemy:
                        shield += 1
                        break
        score += max(0.0, (3 - shield) / 3.0) * 0.15
        return min(1.0, score)
    except Exception:
        return 0.0


def decisive_candidate(value, conf, material_cp, ka_score, level):
    """§6 detector: strong+confident+stable-looking winning state.

    Advisory only — real adjudication still goes through AdjudicationPolicy
    with its stability window and thresholds."""
    try:
        return (abs(float(value)) >= 0.85 and float(conf) >= 0.5
                and abs(float(material_cp)) >= 120
                and ka_score >= 0.25
                and _LEVEL_RANK[level] >= _LEVEL_RANK[STRONGLY_WINNING])
    except Exception:
        return False
