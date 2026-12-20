"""Repetition / cycle / anti-shuffle detection + penalties.

Chess rules are NEVER disabled: this module only makes move *selection*
strongly avoid repetitions, with a bounded penalty so a repetition that is
the only way not to lose can still be played.

Priority enforced by callers (engine/move_guard.py, engine/v8_deep.py):
    1. legal move  2. checkmate/forced win  3. tactical safety
    4. material safety  5. avoid immediate loss  6. avoid repetition
    7. positional quality

Position identity uses the full Zobrist hash (piece placement, side to
move, castling rights, en passant) via chess.polyglot.zobrist_hash —
never just the move string.
"""

from __future__ import annotations

import chess
import chess.polyglot

# Canonical penalty table lives in engine.repetition_manager (single
# source of truth, §6/§32). These aliases stay for backwards-compatible
# imports; values are asserted equal in tests.
try:
    from engine.repetition_manager import (
        DEEP_POLICY as _DEEP,
        FAST_POLICY as _FAST,
    )
    REPETITION_PENALTY_CP = _DEEP.threefold_cp      # 250
    TWO_FOLD_RISK_PENALTY_CP = _DEEP.twofold_cp     # 120
    CYCLE_RISK_PENALTY_CP = _DEEP.cycle_cp          # 120
    SHUFFLE_PENALTY_CP = _DEEP.shuffle_cp           # 60
    LIGHT_REPETITION_PENALTY_CP = _FAST.threefold_cp  # 60
    LOOKAHEAD_REPEAT_CP = _DEEP.lookahead_cp        # 80
    LOOKAHEAD_TWOFOLD_CP = _DEEP.lookahead_twofold_cp  # 40
except Exception:  # pragma: no cover - manager must always exist
    REPETITION_PENALTY_CP = 250
    TWO_FOLD_RISK_PENALTY_CP = 120
    CYCLE_RISK_PENALTY_CP = 120
    SHUFFLE_PENALTY_CP = 60
    LIGHT_REPETITION_PENALTY_CP = 60
    LOOKAHEAD_REPEAT_CP = 80
    LOOKAHEAD_TWOFOLD_CP = 40


def position_key(board: chess.Board) -> int:
    """Full chess-state hash: pieces, side, castling, en passant."""
    return chess.polyglot.zobrist_hash(board)


def history_keys(board: chess.Board) -> list:
    """Zobrist keys for every position in the current game history."""
    # Rebuild from the true initial position: peel the stack back to the
    # root, then replay. (Never replay the stack on top of the CURRENT
    # fen — old moves are not pseudo-legal there.)
    tmp = board.copy(stack=True)
    moves = list(tmp.move_stack)
    while tmp.move_stack:
        tmp.pop()
    keys = [position_key(tmp)]
    for mv in moves:
        tmp.push(mv)
        keys.append(position_key(tmp))
    return keys


def would_repeat(board: chess.Board, move: chess.Move) -> bool:
    """True if playing `move` claims threefold repetition right now."""
    board.push(move)
    try:
        return board.is_repetition(3)
    finally:
        board.pop()


def occurrence_count(board: chess.Board, move: chess.Move) -> int:
    """How many times the resulting position already occurred (0..N)."""
    board.push(move)
    try:
        key = position_key(board)
    finally:
        board.pop()
    return sum(1 for k in history_keys(board) if k == key)


def creates_two_fold(board: chess.Board, move: chess.Move) -> bool:
    return occurrence_count(board, move) >= 1


def detect_cycle(board: chess.Board, move: chess.Move) -> str | None:
    """Detect A->B->A, A->B->C->A and longer hash cycles.

    Returns a short cycle label or None. Uses real position hashes from
    the game history plus the candidate resulting position.
    """
    board.push(move)
    try:
        new_key = position_key(board)
    finally:
        board.pop()
    keys = history_keys(board)
    if new_key not in keys:
        return None
    first_idx = keys.index(new_key)
    cycle_len = len(keys) - first_idx  # plies to close the loop
    if cycle_len <= 2:
        return "A-B-A"
    if cycle_len <= 4:
        return "A-B-C-A"
    return f"cycle-{cycle_len}"


def is_immediate_backtrack(board: chess.Board, move: chess.Move) -> bool:
    """Our piece goes straight back to where it just came from."""
    stack = board.move_stack
    idx = len(stack) - 2  # our own last move
    while idx >= 0:
        prev = stack[idx]
        if prev.to_square == move.from_square and prev.from_square == move.to_square:
            return True
        break
    return False


def repeated_maneuver_count(board: chess.Board, move: chess.Move) -> int:
    """How many times we already played this exact (from,to) maneuver."""
    count = 0
    stack = board.move_stack
    start = 0 if board.turn == chess.WHITE else 1
    for i in range(start, len(stack), 2):
        m = stack[i]
        if m.from_square == move.from_square and m.to_square == move.to_square:
            count += 1
    return count


class RepetitionPenalty:
    """History-aware penalty for one candidate move (V8 strength).

    Threefold penalty ESCALATES with occurrence count (§11/§18): the
    longer a cycle continues, the stronger the STOP SHUFFLING signal.
    """

    def __init__(self, strong: bool = True, policy=None):
        self.strong = strong
        if policy is None:
            try:
                from engine.repetition_manager import (
                    DEEP_POLICY, FAST_POLICY)
                policy = DEEP_POLICY if strong else FAST_POLICY
            except Exception:
                policy = None
        self.policy = policy

    def score(self, board: chess.Board, move: chess.Move) -> tuple:
        """Returns (penalty_cp, flags: dict). 0 penalty = no history risk."""
        flags: dict = {}
        scale = 1.0 if self.strong else 0.25

        if would_repeat(board, move):
            flags["repeats_threefold"] = True
            try:
                from engine.repetition_manager import (
                    escalated_threefold_penalty)
                occ = occurrence_count(board, move)
                flags["occurrence"] = int(occ)
                base = escalated_threefold_penalty(self.policy, int(occ)) \
                    if self.policy is not None else REPETITION_PENALTY_CP
            except Exception:
                base = REPETITION_PENALTY_CP
            return int(base * scale), flags

        penalty = 0
        if creates_two_fold(board, move):
            flags["two_fold_risk"] = True
            penalty += int(TWO_FOLD_RISK_PENALTY_CP * scale)
        cycle = detect_cycle(board, move)
        if cycle and cycle != "A-B-A":
            # two-fold already counted; longer cycles add cycle risk only
            # if not already a plain two-fold of the final position.
            if "two_fold_risk" not in flags:
                flags["cycle"] = cycle
                penalty += int(CYCLE_RISK_PENALTY_CP * scale)
            else:
                flags["cycle"] = cycle
        elif cycle:
            flags["cycle"] = cycle
        if is_immediate_backtrack(board, move):
            flags["backtrack"] = True
            penalty += int(SHUFFLE_PENALTY_CP * scale)
        if repeated_maneuver_count(board, move) >= 2:
            flags["repeated_maneuver"] = True
            penalty += int(SHUFFLE_PENALTY_CP * scale)
        return penalty, flags


class AntiShufflePenalty:
    """Aimless туда-сюда detector: piece returns with no new purpose."""

    def score(self, board: chess.Board, move: chess.Move,
              purpose_bonus: int = 0) -> tuple:
        flags: dict = {}
        penalty = 0
        if is_immediate_backtrack(board, move):
            flags["backtrack"] = True
            # Only punish when the move does nothing else (no capture,
            # check, promotion, escape). Callers pass purpose_bonus.
            if purpose_bonus <= 0 and not board.is_capture(move) \
                    and not board.gives_check(move) and not move.promotion:
                penalty += SHUFFLE_PENALTY_CP
        n = repeated_maneuver_count(board, move)
        if n >= 2 and purpose_bonus <= 0:
            flags["maneuver_x%d" % (n + 1)] = True
            penalty += SHUFFLE_PENALTY_CP
        return penalty, flags


def rank_by_history(board: chess.Board, moves: list, strong: bool = True) -> list:
    """Sort moves by ascending history risk (stable; pure moves first)."""
    pen = RepetitionPenalty(strong=strong)
    scored = []
    for m in moves:
        p, _ = pen.score(board, m)
        scored.append((p, m))
    scored.sort(key=lambda x: x[0])
    return [m for _, m in scored]


def gives_mate_in_one(board: chess.Board, move: chess.Move) -> bool:
    """True if `move` delivers checkmate (never filtered as repetition)."""
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


def move_risks(board: chess.Board, move: chess.Move) -> dict:
    """Per-move 0/1 risk scores, actually consumed by search (§7).

    repetition_risk: move claims threefold right now.
    cycle_risk:      resulting position closes any history cycle.
    shuffle_risk:    aimless back-and-forth with no chess purpose.
    """
    rep = would_repeat(board, move)
    cyc = detect_cycle(board, move)
    back = is_immediate_backtrack(board, move)
    purpose = board.is_capture(move) or move.promotion
    try:
        gives_chk = board.gives_check(move)
    except Exception:
        gives_chk = False
    shuffle = bool(back and not purpose and not gives_chk)
    if not shuffle and repeated_maneuver_count(board, move) >= 2 \
            and not purpose and not gives_chk:
        shuffle = True
    return {
        "repetition_risk": 1 if rep else 0,
        "cycle_risk": 1 if cyc else 0,
        "shuffle_risk": 1 if shuffle else 0,
        "cycle": cyc,
        "backtrack": bool(back),
    }


def filter_repeating_moves(board: chess.Board, moves: list) -> tuple:
    """HARD FILTER (§2-3: REPETITION_MOVE_FORBIDDEN).

    Split `moves` into (kept, rejected) where rejected moves claim
    threefold repetition right now. Mate-delivering moves are NEVER
    rejected (mate ends the game; repetition becomes impossible).
    When every move repeats, nothing is rejected (last resort — chess
    rules stay intact, §13/§17).
    """
    repeating, rest = [], []
    for m in moves:
        try:
            if would_repeat(board, m) and not gives_mate_in_one(board, m):
                repeating.append(m)
            else:
                rest.append(m)
        except Exception:
            rest.append(m)
    if rest:
        return rest, repeating
    return list(moves), []


# Bounded lookahead penalties (cp). Far below mate scores: a lookahead
# risk never forces a clearly losing move, it only orders near-equal
# lines (§17 balance). Canonical values in repetition_manager.
try:
    LOOKAHEAD_IMMEDIATE_REPEAT_CP = LOOKAHEAD_REPEAT_CP
    LOOKAHEAD_TWOFOLD_RISK_CP = LOOKAHEAD_TWOFOLD_CP
except NameError:  # pragma: no cover
    LOOKAHEAD_IMMEDIATE_REPEAT_CP = 80
    LOOKAHEAD_TWOFOLD_RISK_CP = 40


def lookahead_repetition_risk(board: chess.Board, cand: chess.Move,
                              opp_best=None) -> tuple:
    """Variation-level repetition risk (§5).

    After `cand`, can the opponent claim threefold immediately, or does
    the resulting position (after their best reply) repeat an earlier
    one? Pure Zobrist/history checks — no extra search, safe anywhere.
    Returns (penalty_cp, flags).
    """
    flags: dict = {}
    board.push(cand)
    try:
        if board.is_checkmate():
            return 0, flags  # forced mate: no repetition possible
        # (a) opponent's immediate threefold claim after our move
        try:
            for om in board.legal_moves:
                board.push(om)
                try:
                    if board.is_repetition(3):
                        flags["opp_immediate_repeat"] = om.uci()
                        return LOOKAHEAD_IMMEDIATE_REPEAT_CP, flags
                finally:
                    board.pop()
        except Exception:
            pass
        # (b) our continuation position already seen (twofold+)
        if opp_best is not None:
            try:
                board.push(opp_best)
                try:
                    key = position_key(board)
                finally:
                    board.pop()
                keys = history_keys(board)
                occ = sum(1 for k in keys if k == key)
                if occ >= 2:
                    flags["continuation_repeats"] = True
                    return LOOKAHEAD_IMMEDIATE_REPEAT_CP, flags
                if occ >= 1:
                    flags["continuation_twofold"] = True
                    return LOOKAHEAD_TWOFOLD_RISK_CP, flags
            except Exception:
                pass
    finally:
        board.pop()
    return 0, flags
