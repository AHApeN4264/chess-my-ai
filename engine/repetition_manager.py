"""Central repetition authority (§6, §31-32, §36-37).

ONE place that owns, for every game-playing mode:

    Position History -> Repetition Detector -> Cycle Detector
    -> Anti-Shuffle Detector -> Move Risk Analysis
    -> Model-specific Penalty -> Search / Candidate Ranking

Two rule sets (never scattered ``if threefold:`` across files):

    ChessRulesConfig      standard chess: threefold claim ENDS the game.
    BenchmarkRulesConfig  benchmark/training/eval/arena/tournament:
                          threefold/fivefold/fifty-move NEVER end the game.
                          The game continues to checkmate, stalemate,
                          insufficient material, seventyfive-move safety or
                          MAX_BENCHMARK_PLIES. Repetitions become diagnostic
                          events + escalating negative move signal.

Human GUI games keep ChessRulesConfig. Every benchmark-like loop MUST
use BenchmarkRulesConfig via helpers here.

Chess legality is NEVER touched: a repeating move stays LEGAL, only
VERY BAD per benchmark policy (§9). Old match records are never
rewritten (§33).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

try:
    import chess.polyglot as _polyglot
except Exception:  # pragma: no cover
    _polyglot = None


# --------------------------------------------------------------------------
# Rules configuration (§31-32)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RulesConfig:
    name: str
    # False -> threefold/fivefold/fifty-move do NOT terminate the game.
    repetition_ends_game: bool
    repetition_penalty: bool = True
    cycle_penalty: bool = True
    anti_shuffle: bool = True


CHESS_RULES = RulesConfig(name="chess", repetition_ends_game=True)
BENCHMARK_RULES = RulesConfig(
    name="benchmark",
    repetition_ends_game=False,
    repetition_penalty=True,
    cycle_penalty=True,
    anti_shuffle=True,
)


# --------------------------------------------------------------------------
# Position identity + terminal classification
# --------------------------------------------------------------------------

def position_key(board: chess.Board) -> int:
    """Full chess-state hash: pieces, side, castling, en passant."""
    if _polyglot is not None:
        try:
            return _polyglot.zobrist_hash(board)
        except Exception:
            pass
    return hash(board.fen().split(" ")[:4].__str__())


def benchmark_terminal(board: chess.Board) -> str | None:
    """Terminal condition under benchmark rules (§2, §30).

    CHECKMATE / STALEMATE / INSUFFICIENT / SEVENTYFIVE end the game.
    THREEFOLD / FIVEFOLD / FIFTY-MOVE never do (return None -> CONTINUE).
    """
    if board.is_checkmate():
        return "CHECKMATE"
    if board.is_stalemate():
        return "STALEMATE"
    if board.is_insufficient_material():
        return "INSUFFICIENT_MATERIAL"
    try:
        if board.is_seventyfive_moves():
            return "SEVENTYFIVE_MOVE"
    except Exception:
        pass
    return None


def standard_terminal(board: chess.Board) -> str | None:
    """Terminal condition under standard chess rules (diagnostic §29).

    Used ONLY to record what standard rules WOULD say
    (``standard_result``) while the benchmark game continues.
    """
    term = benchmark_terminal(board)
    if term is not None:
        return term
    try:
        if board.is_fivefold():
            return "FIVEFOLD_REPETITION"
    except Exception:
        pass
    try:
        if board.is_repetition(3):
            return "THREEFOLD_REPETITION"
    except Exception:
        pass
    try:
        if board.is_fifty_moves():
            return "FIFTY_MOVE"
    except Exception:
        pass
    return None


def benchmark_game_over(board: chess.Board) -> bool:
    """Drop-in game-over check for benchmark-like loops."""
    return benchmark_terminal(board) is not None


# --------------------------------------------------------------------------
# Per-model repetition policies (§5, §7, §11)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RepetitionPolicy:
    """Centipawn penalties, applied as FinalScore = Eval - penalties.

    occurrence >= 3 uses threefold_cp + escalation_cp * (occurrence - 2):
    the penalty MUST escalate the longer a cycle continues (§11, §18).
    All values stay far below mate scores (~1e6): a repeat that is the
    only way not to lose is never vetoed into a loss (§8: no forced
    block, legality unchanged).
    """
    name: str
    twofold_cp: int
    threefold_cp: int
    cycle_cp: int
    shuffle_cp: int
    lookahead_cp: int
    lookahead_twofold_cp: int
    escalation_cp: int


DEEP_POLICY = RepetitionPolicy(
    name="deep",
    twofold_cp=120,
    threefold_cp=250,
    cycle_cp=120,
    shuffle_cp=60,
    lookahead_cp=80,
    lookahead_twofold_cp=40,
    escalation_cp=100,
)

FAST_POLICY = RepetitionPolicy(
    name="fast",
    twofold_cp=30,
    threefold_cp=60,
    cycle_cp=30,
    shuffle_cp=15,
    lookahead_cp=20,
    lookahead_twofold_cp=10,
    escalation_cp=25,
)


def policy_for_mode(mode: str | None) -> RepetitionPolicy:
    """Resolve a policy by thinking mode (deep/experimental_deep -> DEEP).

    Unknown modes fall back to FAST: a misconfigured model gets light
    penalties, never a heavy surprise.
    """
    if str(mode or "").lower() in ("deep", "experimental_deep"):
        return DEEP_POLICY
    return FAST_POLICY


def policy_for_model(model_path: str | None) -> RepetitionPolicy:
    """Resolve a policy by checkpoint path (lazy import: no cycles)."""
    try:
        from engine.model_profiles import get_thinking_mode
        return policy_for_mode(get_thinking_mode(model_path))
    except Exception:
        return FAST_POLICY


def escalated_threefold_penalty(policy: RepetitionPolicy,
                                already_seen: int) -> int:
    """Penalty for a move whose result was already seen N times.

    `already_seen` is the PRE-move count (history only, new position
    excluded): 2 -> the move claims threefold (threefold_cp); 3 -> the
    position already survived a claim and repeats AGAIN
    (threefold_cp + escalation_cp); each further repeat adds another
    escalation step: STOP SHUFFLING, FIND AN ALTERNATIVE (§18).
    Below 2 -> 0 (no claim).
    """
    if already_seen < 2:
        return 0
    return int(policy.threefold_cp
               + policy.escalation_cp * max(0, already_seen - 2))


def scaled_repetition_penalty(policy: RepetitionPolicy,
                              already_seen: int,
                              eval_cp: int | float | None = None) -> int:
    """Eval-dependent repetition penalty (§15 stabilization).

    Winning  (eval >= +150):  VERY LARGE  (2.0x, min 400cp) — never throw a win.
    Equal    (|eval| < 150):  significant (1.0x base escalated value).
    Losing   (eval <= -150):  small       (0.25x) — a draw beats a loss.

    Never forces a loss to avoid a draw: losing side keeps the draw option.
    """
    try:
        base = escalated_threefold_penalty(policy, int(already_seen))
    except Exception:
        base = 0
    if base <= 0:
        return 0
    try:
        ev = None if eval_cp is None else float(eval_cp)
    except Exception:
        ev = None
    if ev is None:
        return int(base)
    if ev >= 150:
        return max(400, int(base * 2.0))
    if ev <= -150:
        return int(base * 0.25)
    return int(base)


def occurrence_of(board: chess.Board) -> int:
    """How many times the CURRENT position occurred in game history."""
    try:
        key = position_key(board)
    except Exception:
        return 1
    tmp = board.copy(stack=True)
    moves = list(tmp.move_stack)
    while tmp.move_stack:
        try:
            tmp.pop()
        except Exception:
            break
    n = 0
    try:
        if position_key(tmp) == key:
            n += 1
        for mv in moves:
            tmp.push(mv)
            if position_key(tmp) == key:
                n += 1
    except Exception:
        pass
    return max(1, n)


# --------------------------------------------------------------------------
# Per-game tracker (§4, §6, §24, §28)
# --------------------------------------------------------------------------

@dataclass
class GameRepetitionTracker:
    """Counts repetition-family events of ONE game, ply by ply.

    threefold_events: plies after which some position has occ >= 3.
    fivefold_events:  plies after which some position has occ >= 5.
    cycle_events:     plies creating a 2nd occurrence (cycle drift).
    shuffle_events:   own-piece immediate backtracks (A->B->A maneuvers).
    standard_would_stop_at: first ply where standard rules WOULD have
                            stopped the game (diagnostic §29).
    """

    threefold_events: int = 0
    fivefold_events: int = 0
    cycle_events: int = 0
    shuffle_events: int = 0
    standard_would_stop_at: int | None = None
    _last_own_move: dict = field(default_factory=dict, repr=False)

    def observe(self, board: chess.Board, move: chess.Move | None = None,
                ply: int = 0) -> dict:
        """Record one pushed move. Cheap: no search. Returns ply events."""
        events: dict = {"threefold": False, "fivefold": False,
                        "cycle": False, "shuffle": False}
        try:
            occ = occurrence_of(board)
        except Exception:
            return events
        if occ >= 3:
            self.threefold_events += 1
            events["threefold"] = True
        if occ >= 5:
            self.fivefold_events += 1
            events["fivefold"] = True
        elif occ == 2:
            self.cycle_events += 1
            events["cycle"] = True
        if self.standard_would_stop_at is None and occ >= 3:
            self.standard_would_stop_at = int(ply)
        if move is not None:
            try:
                side = not board.turn  # side that just moved
                prev = self._last_own_move.get(side)
                cur = (move.from_square, move.to_square)
                if prev is not None and (cur[0], cur[1]) == (prev[1], prev[0]):
                    self.shuffle_events += 1
                    events["shuffle"] = True
                self._last_own_move[side] = cur
            except Exception:
                pass
        return events

    def summary(self) -> dict:
        return {
            "repetition_events": int(self.threefold_events),
            "threefold_events": int(self.threefold_events),
            "fivefold_events": int(self.fivefold_events),
            "cycle_events": int(self.cycle_events),
            "shuffle_events": int(self.shuffle_events),
            "standard_would_stop_at": self.standard_would_stop_at,
        }
