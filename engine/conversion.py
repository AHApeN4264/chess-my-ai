"""ConversionEvaluator — shared conversion analysis for Council, training
and evaluation benchmarks. Answers: does this move/position convert an
advantage into a win, or simplify into a dead draw?

Pure functions over python-chess boards + scalar evals. No model inside,
so training and benchmarks reuse the exact same logic as the live engine.
"""

from __future__ import annotations

import chess

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material_stm(board: chess.Board) -> int:
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * len(board.pieces(pt, chess.WHITE))
        s -= v * len(board.pieces(pt, chess.BLACK))
    return s if board.turn == chess.WHITE else -s


def passed_pawns(board: chess.Board, color: bool) -> list[int]:
    """Squares of passed pawns for `color`."""
    out = []
    for sq in board.pieces(chess.PAWN, color):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        blocked = False
        rng = range(r + 1, 8) if color == chess.WHITE else range(r - 1, -1, -1)
        for rr in rng:
            for df in (-1, 0, 1):
                ff = f + df
                if 0 <= ff < 8:
                    p = board.piece_at(chess.square(ff, rr))
                    if p and p.piece_type == chess.PAWN and \
                            p.color != color:
                        blocked = True
                        break
            if blocked:
                break
        if not blocked:
            out.append(sq)
    return out


def is_dead_draw_material(board: chess.Board) -> bool:
    """K vs K, K+minor vs K, K+minor vs K+minor (same color bishops excluded
    conservatively — only the obviously dead cases)."""
    try:
        pieces = [(sq, p) for sq, p in board.piece_map().items()
                  if p.piece_type != chess.KING]
        if not pieces:
            return True
        if len(pieces) == 1 and pieces[0][1].piece_type in (
                chess.KNIGHT, chess.BISHOP):
            return True
        return False
    except Exception:
        return False


def exchange_analysis(board: chess.Board, move: chess.Move) -> dict:
    """Was this capture a GOOD simplification or a DRAWISH one?"""
    before_n = len(board.piece_map())
    is_cap = board.is_capture(move)
    try:
        mover = board.piece_at(move.from_square)
        victim = board.piece_at(move.to_square)
    except Exception:
        mover = victim = None
    try:
        b = board.copy(stack=False)
        b.push(move)
        after_n = len(b.piece_map())
        dead = is_dead_draw_material(b)
        gives_stalemate = b.is_stalemate()
    except Exception:
        after_n, dead, gives_stalemate = before_n, False, False
    queens_off = bool(
        mover and victim and mover.piece_type == chess.QUEEN
        and victim.piece_type == chess.QUEEN)
    return {"capture": bool(is_cap),
            "pieces_removed": before_n - after_n,
            "queen_trade": queens_off,
            "dead_draw": dead,
            "gives_stalemate": gives_stalemate,
            "simplification": "drawish" if (dead or gives_stalemate)
            else ("queen_trade" if queens_off else "normal")}


def conversion_score(board: chess.Board, move: chess.Move,
                     eval_before_cp: float, eval_after_cp: float) -> dict:
    """Positive = converts better; negative = leaks the advantage."""
    gain = float(eval_after_cp) - float(eval_before_cp)
    ex = exchange_analysis(board, move)
    score = max(-300.0, min(300.0, gain * 0.5))
    flags = []
    if move.promotion:
        score += 80
        flags.append("promotion")
    try:
        pc = board.piece_at(move.from_square)
        if pc and pc.piece_type == chess.PAWN:
            adv = chess.square_rank(move.to_square) - chess.square_rank(
                move.from_square)
            if (board.turn == chess.WHITE and adv > 0) or \
               (board.turn == chess.BLACK and adv < 0):
                score += 12 * abs(adv)
                flags.append("pawn_push")
    except Exception:
        pass
    if ex["capture"] and eval_before_cp >= 200 and gain <= -150:
        score -= 120
        flags.append("drawish_simplification")
    if ex["dead_draw"] and eval_before_cp >= 100:
        score -= 250
        flags.append("dead_draw_risk")
    if ex["gives_stalemate"] and eval_before_cp >= 100:
        score -= 300
        flags.append("stalemate_risk")
    return {"score": round(score, 1), "eval_gain": round(gain, 1),
            "exchange": ex["simplification"], "flags": flags}


def winning_chances_kept(win_prob_before: float,
                         win_prob_after: float) -> float:
    return round(float(win_prob_after) - float(win_prob_before), 4)


def progress_score(before: chess.Board, after: chess.Board,
                   us: bool) -> dict:
    """Advisory progress diagnostic (§7): did the move make PROGRESS?

    Components (all from `us` perspective, cp-ish scale, advisory only —
    never a final evaluation):
      pawn_advance: pawns pushed toward promotion
      passed_progress: passed pawns created/advanced
      simplification: winning side removed enemy pieces
      king_activity: king centralized (endgame-ish)
      counterplay_cut: fewer enemy attacks after the move
    """
    comp: dict[str, float] = {}
    try:
        # pawn advancement (own pawns, rank progress weighted)
        def _pawn_score(b: chess.Board) -> float:
            s = 0.0
            for sq in b.pieces(chess.PAWN, us):
                r = chess.square_rank(sq)
                adv = (r - 1) if us == chess.WHITE else (6 - r)
                s += max(0, adv) * 4.0
            return s
        comp["pawn_advance"] = _pawn_score(after) - _pawn_score(before)
        # passed pawns
        pb, pa = passed_pawns(before, us), passed_pawns(after, us)
        comp["passed_progress"] = (len(pa) - len(pb)) * 25.0
        try:
            adv_pa = sum(chess.square_rank(s) if us == chess.WHITE
                         else 7 - chess.square_rank(s) for s in pa)
            adv_pb = sum(chess.square_rank(s) if us == chess.WHITE
                         else 7 - chess.square_rank(s) for s in pb)
            comp["passed_progress"] += (adv_pa - adv_pb) * 3.0
        except Exception:
            pass
        # simplification: enemy non-pawn material removed
        def _enemy_mat(b: chess.Board) -> float:
            return sum(PIECE_CP.get(p.piece_type, 0)
                       for p in b.piece_map().values()
                       if p.color != us and p.piece_type != chess.KING)
        comp["simplification"] = _enemy_mat(before) - _enemy_mat(after)
        # king activity (only when few pieces left)
        try:
            n = len(before.piece_map())
            if n <= 14:
                kb, ka = before.king(us), after.king(us)
                if kb is not None and ka is not None:
                    cb = abs(chess.square_file(kb) - 3.5) + abs(
                        chess.square_rank(kb) - 3.5)
                    ca = abs(chess.square_file(ka) - 3.5) + abs(
                        chess.square_rank(ka) - 3.5)
                    comp["king_activity"] = (cb - ca) * 6.0
                else:
                    comp["king_activity"] = 0.0
            else:
                comp["king_activity"] = 0.0
        except Exception:
            comp["king_activity"] = 0.0
        # counterplay: enemy attack count change
        def _enemy_attacks(b: chess.Board) -> int:
            n = 0
            for sq in chess.SQUARES:
                if b.is_attacked_by(not us, sq):
                    n += 1
            return n
        comp["counterplay_cut"] = (
            _enemy_attacks(before) - _enemy_attacks(after)) * 1.5
    except Exception:
        pass
    total = sum(float(v) for v in comp.values())
    comp = {k: round(float(v), 1) for k, v in comp.items()}
    comp["total"] = round(total, 1)
    return comp


def anti_draw_warnings(board: chess.Board, move: chess.Move,
                       eval_before_cp: float, occurrences: int,
                       progress_total: float = 0.0) -> list[str]:
    """Warnings when ahead: repetition/shuffle/no-progress (§8, §13)."""
    warns: list[str] = []
    try:
        winning = float(eval_before_cp) >= 250
        if occurrences >= 2 and winning:
            warns.append("repeats_position_while_winning")
        if occurrences >= 2 and progress_total <= 0 and winning:
            warns.append("winning_no_progress")
        # shuffle: non-pawn, non-capture move while clearly winning with
        # no progress is loop-suspicious
        try:
            pc = board.piece_at(move.from_square)
            if (winning and pc is not None
                    and pc.piece_type not in (chess.PAWN, chess.KING)
                    and not board.is_capture(move)
                    and progress_total <= 0):
                warns.append("winning_shuffle_suspect")
        except Exception:
            pass
    except Exception:
        pass
    return warns
