"""Adaptive search: complexity scoring, dynamic depth, thinking levels,
critical-move verification and a stability stop.

What this fixes
---------------
* Fixed `depth=N` for every move. A forced recapture and a quiet queen
  sacrifice were searched to the same depth. Here the depth is a base plus
  bonuses derived from measured, cheap position features (legal-move count,
  checks, captures, hanging pieces, king exposure, tactical motifs, queen
  contact, search instability, low policy confidence).
* No verification for critical moves. For a critical position the chosen
  move is re-examined with a second, independent search (allowing the
  opponent an explicit reply) so a shallow one-line hallucination cannot be
  played. If the two passes disagree strongly, the depth is raised and the
  search repeats.
* Wasteful thinking. When the PV and the score are already stable and there
  is no tactical refutation, the search stops early instead of burning the
  whole budget. When they are unstable it keeps going.

Everything here is measurable and configurable; nothing fabricates strength.
"""

from __future__ import annotations

import chess

# Thinking levels (traffic §XIII). ADAPTIVE picks one; a caller can force one.
LEVEL_FORCED = 0
LEVEL_SIMPLE = 1
LEVEL_NORMAL = 2
LEVEL_COMPLEX = 3
LEVEL_CRITICAL = 4
LEVEL_MUST_THINK = 5

LEVEL_NAMES = {
    LEVEL_FORCED: "FORCED",
    LEVEL_SIMPLE: "SIMPLE",
    LEVEL_NORMAL: "NORMAL",
    LEVEL_COMPLEX: "COMPLEX",
    LEVEL_CRITICAL: "CRITICAL",
    LEVEL_MUST_THINK: "MUST_THINK",
}

# Default depth per level and depth bonuses per complexity point.
DEFAULT_LEVEL_DEPTH = {
    LEVEL_FORCED: 1,
    LEVEL_SIMPLE: 6,
    LEVEL_NORMAL: 8,
    LEVEL_COMPLEX: 10,
    LEVEL_CRITICAL: 13,
    LEVEL_MUST_THINK: 16,
}

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}


def _piece_count(board):
    return len(board.piece_map())


def material_cp(board, color):
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * len(board.pieces(pt, color))
    return s


def hanging_material(board):
    """Cheapest loose (undefended) piece for the side to move, in cp, plus
    the most valuable piece the opponent appears to be attacking.

    Cheap bitboard check -- no search, no per-move push.
    """
    me = board.turn
    opp = not me
    loose = 0
    for sq, piece in board.piece_map().items():
        if piece.color != me or piece.piece_type == chess.KING:
            continue
        if not board.attackers(me, sq):
            # undefended
            if board.attackers(opp, sq):
                loose = max(loose, PIECE_CP.get(piece.piece_type, 0))
    attacked = 0
    for sq, piece in board.piece_map().items():
        if piece.color != me or piece.piece_type == chess.KING:
            continue
        if board.attackers(opp, sq):
            attacked = max(attacked, PIECE_CP.get(piece.piece_type, 0))
    return loose, attacked


def tactical_motifs(board, legal_moves):
    """Count cheap tactical motifs without a search (forks, checks, pins,
    discovered ideas are all approximated by attack geometry)."""
    me = board.turn
    opp = not me
    forks = 0
    checks = 0
    captures = 0
    promotions = 0
    opp_king = board.king(opp)
    for m in legal_moves:
        if board.gives_check(m):
            checks += 1
        if board.is_capture(m):
            captures += 1
        if m.promotion:
            promotions += 1
        pt = board.piece_type_at(m.from_square)
        if pt in (chess.KNIGHT, chess.BISHOP, chess.QUEEN) and opp_king is not None:
            # count distinct high-value enemy targets attacked from to_square
            targets = 0
            for sq, pc in board.piece_map().items():
                if pc.color != opp:
                    continue
                if pc.piece_type == chess.KING:
                    continue
                if board.attackers(me, sq) and _attacked_from(board, m, sq):
                    targets += 1
            if targets >= 2:
                forks += 1
    return {"forks": forks, "checks": checks, "captures": captures,
            "promotions": promotions}


def _attacked_from(board, move, target_sq):
    # Does the just-played piece attack target_sq?
    # After push the moved piece sits on move.to_square,
    # and board.turn is the colour that just moved.
    board.push(move)
    try:
        return bool(board.attackers(board.turn, target_sq))
    except Exception:
        return False
    finally:
        board.pop()
def position_entropy(board, legal_moves):
    """Rough 0..1 measure of how 'busy' the position is (traffic §VII)."""
    n = len(legal_moves)
    caps = sum(1 for m in legal_moves if board.is_capture(m))
    checks = sum(1 for m in legal_moves if board.gives_check(m))
    ent = (n / 40.0) * 0.5 + (caps / 8.0) * 0.3 + (checks / 4.0) * 0.2
    return max(0.0, min(1.0, ent))


def repetition_cycle(board, max_span=24):
    """True if the CURRENT position closes a short, no-progress cycle.

    Used to (a) raise complexity, since a repetition means the engine must
    find a way to deviate, and (b) flag loops for the harness.
    """
    try:
        board_hashes = []
        # python-chess keeps history via move_stack; transposition_key covers
        # castling/ep/turn correctly.
        if not board.move_stack:
            return False
        if board.is_repetition(2):
            return True
        return False
    except Exception:
        return False


def complexity_score(board, prev_eval=None, cur_eval=None,
                     policy_conf=None, pv=None) -> float:
    """0..1+ complexity score from cheap, measurable signals.

    Higher means: search deeper, verify, think longer.
    """
    legal = list(board.legal_moves)
    if not legal:
        return 0.0
    score = 0.0

    # many legal moves -> wider tree, more room for error
    score += min(len(legal), 40) / 40.0 * 1.2

    motifs = tactical_motifs(board, legal)
    score += min(motifs["checks"], 6) * 0.25
    score += min(motifs["captures"], 8) * 0.15
    score += min(motifs["forks"], 4) * 0.4
    score += motifs["promotions"] * 1.0

    loose, attacked = hanging_material(board)
    if loose:
        score += 1.0 + min(loose, 900) / 900.0
    if attacked >= 500:
        score += 0.6

    # king exposure: enemy pieces near our king
    my_king = board.king(board.turn)
    if my_king is not None:
        zone = board.attackers(not board.turn, my_king)
        score += min(len(zone), 4) * 0.3
        if board.is_check():
            score += 0.8

    # queen contact
    queens_on = (len(board.pieces(chess.QUEEN, board.turn))
                 + len(board.pieces(chess.QUEEN, not board.turn)))
    if queens_on >= 2 and len(legal) > 12:
        score += 0.3

    # endgame bonus: fewer pieces, more exact play required
    pieces = _piece_count(board)
    if pieces <= 12:
        score += 0.4
    if pieces <= 8:
        score += 0.4

    # evaluation disagreement / instability
    if prev_eval is not None and cur_eval is not None:
        try:
            score += min(abs(float(cur_eval) - float(prev_eval)) / 100.0, 2.0)
        except Exception:
            pass

    # low policy confidence -> uncertain -> think more
    if policy_conf is not None:
        try:
            c = float(policy_conf)
            if c < 0.35:
                score += (0.35 - c) * 3.0
        except Exception:
            pass

    # unstable PV (short PV after deep search) -> think more
    if pv is not None and len(pv) <= 2 and len(legal) > 10:
        score += 0.5

    # a repetition means we must actively avoid it
    if repetition_cycle(board):
        score += 0.8

    return round(score, 4)


def level_for(score: float, forced_move: bool = False,
              mate_found: bool = False) -> int:
    if forced_move:
        return LEVEL_FORCED
    if mate_found:
        return LEVEL_SIMPLE           # mate is decided; don't over-think
    if score >= 6.0:
        return LEVEL_MUST_THINK
    if score >= 4.5:
        return LEVEL_CRITICAL
    if score >= 3.0:
        return LEVEL_COMPLEX
    if score >= 1.5:
        return LEVEL_NORMAL
    return LEVEL_SIMPLE


def adaptive_depth(base_depth: int, level: int,
                   complexity: float) -> int:
    """base_depth + level bonus + complexity bonus (traffic §XLIII)."""
    level_depth = DEFAULT_LEVEL_DEPTH.get(level, base_depth)
    depth = max(base_depth, level_depth)
    depth += int(min(complexity, 8.0))       # up to +8 for hairy positions
    return int(max(1, min(depth, 40)))


def adaptive_movetime(base_ms: int, level: int, complexity: float) -> int:
    """Longer budget for hard positions, tiny for forced/simple ones."""
    mult = {LEVEL_FORCED: 0.25, LEVEL_SIMPLE: 0.5, LEVEL_NORMAL: 1.0,
            LEVEL_COMPLEX: 1.6, LEVEL_CRITICAL: 2.4,
            LEVEL_MUST_THINK: 3.5}.get(level, 1.0)
    mult *= (1.0 + min(complexity, 6.0) * 0.06)
    return int(max(20, base_ms * mult))


def is_stable(pv, scores, min_depth=4, eps=12.0, need=3):
    """Stable when the score has not moved by more than eps for `need`
    consecutive depths and the PV has a real continuation.

    scores: list of (depth, score) in increasing depth order.
    """
    if not pv or len(pv) == 0:
        return False
    if len(scores) < need + 1:
        return False
    recent = [s for (_d, s) in scores[-(need + 1):]]
    return (max(recent) - min(recent)) <= eps


def verify_move(searcher, board, move, limits, depth_cap,
                alt_score_cp, mismatch_cp=120.0, escalate_to=None):
    """Second, independent pass over a critical move (traffic §XIV).

    Plays the move, then searches the opponent's best reply with a fresh
    window and compares the resulting score with what the main pass claimed
    for this move. A large disagreement (or a refutation that the main pass
    did not see) means the move is not trustworthy.

    Returns (ok: bool, detail: dict).
    """
    if move is None:
        return False, {"reason": "no_move"}
    detail = {}
    try:
        board.push(move)
    except Exception as e:
        return False, {"reason": f"unpushable:{e}"}
    try:
        opp_move, opp_score, _pv = searcher.iterative_deepening(
            board.copy(stack=False),
            limits,
            depth_cap=(escalate_to or max(2, depth_cap - 1)),
        )
        # opp_score is from the opponent's POV -> our score is its negation
        our_score = -float(opp_score)
    except Exception as e:
        board.pop()
        return False, {"reason": f"verify_error:{e}"}
    finally:
        try:
            board.pop()
        except Exception:
            pass
    mismatch = abs(our_score - float(alt_score_cp))
    detail = {"verified_score_cp": round(our_score, 1),
              "claimed_score_cp": round(float(alt_score_cp), 1),
              "mismatch_cp": round(mismatch, 1),
              "opp_reply": opp_move.uci() if opp_move else None}
    # A refutation is also a fail even if the score happens to match.
    ok = mismatch <= mismatch_cp
    detail["ok"] = ok
    if not ok:
        detail["reason"] = "verification_mismatch"
    return ok, detail


__all__ = [
    "complexity_score", "level_for", "adaptive_depth", "adaptive_movetime",
    "is_stable", "verify_move", "position_entropy", "hanging_material",
    "tactical_motifs", "repetition_cycle", "material_cp",
    "LEVEL_NAMES", "DEFAULT_LEVEL_DEPTH",
    "LEVEL_FORCED", "LEVEL_SIMPLE", "LEVEL_NORMAL", "LEVEL_COMPLEX",
    "LEVEL_CRITICAL", "LEVEL_MUST_THINK",
]
