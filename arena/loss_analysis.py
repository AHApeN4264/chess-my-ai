"""Per-defeat analysis for the agent loop (§7).

For every game the target side LOST, replays the moves with the model's
own search and pinpoints the critical position: the ply with the largest
single-move evaluation collapse. Each loss is classified into exactly one
bucket:

    missed_mate / mate_blunder / material_blunder / king_safety /
    endgame / repetition / search_failure / positional

All numbers come from real search on the real positions — the `best move`
is what the same engine finds one depth deeper, never an invented line.
"""

from __future__ import annotations

import chess

CLASSES = ["missed_mate", "mate_blunder", "material_blunder", "king_safety",
           "endgame", "repetition", "search_failure", "positional"]


def _hang_loss(board: chess.Board, move: chess.Move) -> int:
    try:
        from engine.llm_evaluate import _move_hang_loss as _hl
        return int(_hl(board, move))
    except Exception:
        return 0


def _search_best(searcher, board: chess.Board, depth: int):
    from engine.search import SearchLimits
    lim = SearchLimits(depth=depth, movetime=60000, use_book=False,
                       use_experience=False)
    try:
        move, score, _pv = searcher.iterative_deepening(
            board.copy(stack=False), lim)
    except Exception:
        return None, 0
    return move, int(score or 0)


def _opp_has_mate_in_1(board: chess.Board) -> bool:
    for om in board.legal_moves:
        if not board.gives_check(om):
            continue
        board.push(om)
        try:
            if board.is_checkmate():
                return True
        finally:
            board.pop()
    return False


def _we_have_mate_in_1(board: chess.Board):
    for m in board.legal_moves:
        board.push(m)
        try:
            if board.is_checkmate():
                return m
        finally:
            board.pop()
    return None


def analyze_loss(searcher, moves_uci: list, our_color: bool,
                 depth: int = 4) -> dict:
    """Analyze one lost game. `moves_uci` from the game start (all plies)."""
    board = chess.Board()
    try:
        for u in moves_uci:
            board.push(chess.Move.from_uci(u))
    except Exception as exc:
        return {"class": "positional", "error": f"replay: {exc}",
                "plies": len(moves_uci)}
    # find critical ply: biggest eval collapse on OUR moves
    sched = []
    probe = chess.Board()
    for i, u in enumerate(moves_uci):
        mover_is_us = (probe.turn == chess.WHITE) == our_color
        if mover_is_us:
            _bm, sc = _search_best(searcher, probe, depth)
            sched.append((i, u, sc))
        try:
            probe.push(chess.Move.from_uci(u))
        except Exception:
            break
    if not sched:
        return {"class": "positional", "plies": len(moves_uci)}
    # collapse = our eval now vs our eval at our previous turn
    worst, worst_drop = None, 0
    prev = None
    for i, u, sc in sched:
        if prev is not None:
            drop = prev - sc
            if drop > worst_drop:
                worst_drop, worst = drop, (i, u, sc, prev)
        prev = sc
    if worst is None:
        worst = (sched[-1][0], sched[-1][1], sched[-1][2], sched[-1][2])
        worst_drop = 0
    ply, played_uci, sc_after, sc_before = worst
    # rebuild the critical position
    crit = chess.Board()
    for u in moves_uci[:ply]:
        crit.push(chess.Move.from_uci(u))
    played = chess.Move.from_uci(played_uci)
    detail = {"ply": ply, "move": played_uci, "eval_before": sc_before,
              "eval_after": sc_after, "drop": worst_drop,
              "fen": crit.fen()}
    # material change on the played move
    try:
        cap = crit.piece_at(played.to_square)
        vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900}
        detail["captured_value"] = vals.get(cap.piece_type, 0) if cap else 0
    except Exception:
        detail["captured_value"] = 0
    detail["hang_loss"] = _hang_loss(crit, played)
    # --- classify (ordered, first match wins) ---
    mate_for_us = _we_have_mate_in_1(crit)
    if mate_for_us is not None and mate_for_us != played:
        detail["missed_mate_move"] = mate_for_us.uci()
        return {"class": "missed_mate", **detail}
    after = crit.copy(stack=False)
    after.push(played)
    if _opp_has_mate_in_1(after):
        return {"class": "mate_blunder", **detail}
    if detail["hang_loss"] >= 150:
        return {"class": "material_blunder", **detail}
    try:
        ksq = after.king(chess.WHITE if our_color else chess.BLACK)
        if ksq is not None and after.is_attacked_by(not after.turn, ksq):
            pass
        # king moved into contact / exposure: king moved and drop is big
        mover = crit.piece_at(played.from_square)
        if mover is not None and mover.piece_type == chess.KING \
                and worst_drop >= 150:
            return {"class": "king_safety", **detail}
    except Exception:
        pass
    try:
        nonpawn = sum(len(after.pieces(pt, c))
                      for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK,
                                 chess.QUEEN)
                      for c in (chess.WHITE, chess.BLACK))
        if nonpawn <= 6:
            return {"class": "endgame", **detail}
    except Exception:
        pass
    if after.is_repetition(3) or after.is_fifty_moves():
        return {"class": "repetition", **detail}
    # search failure: deeper look finds a clearly better move here
    best_deep, sc_deep = _search_best(searcher, crit, depth + 2)
    if best_deep is not None and best_deep != played \
            and sc_deep - sc_after >= 150:
        detail["better_move"] = best_deep.uci()
        detail["better_score"] = sc_deep
        # is it move ordering (best was searched late) or evaluation?
        return {"class": "search_failure", **detail}
    if detail["hang_loss"] > 0 or worst_drop >= 120:
        return {"class": "material_blunder", **detail}
    return {"class": "positional", **detail}


def summarize(losses: list[dict]) -> dict:
    counts = {c: 0 for c in CLASSES}
    for l in losses:
        counts[l.get("class", "positional")] = \
            counts.get(l.get("class", "positional"), 0) + 1
    order = sorted(counts, key=lambda c: -counts[c])
    return {"total": len(losses), "by_class": counts, "priority": order}
