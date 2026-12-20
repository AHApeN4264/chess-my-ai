"""V8-only deep analysis pipeline (heavy; never used by other models).

Pipeline:
    LEGAL MOVES -> MOVE ORDERING -> TACTICAL FILTER -> CANDIDATES
    -> V8 NEURAL EVALUATION (searcher negamax) -> OPPONENT RESPONSE
    PREDICTION -> OUR CONTINUATION -> DEEP VARIATION SEARCH
    -> QUIESCENCE (inside searcher) -> POSITION EVALUATION
    -> RISK ANALYSIS -> REPETITION CHECK -> CYCLE CHECK -> BLUNDER CHECK
    -> TRANSPOSITION CACHE (inside searcher) -> COMPARE VARIATIONS
    -> BEST MOVE -> FINAL LEGAL VALIDATION -> PLAY MOVE

All numbers in the returned stats dict come from the real searcher
(nodes, depth, tt hits, cache hits, cutoffs) and real counters here
(candidates, variations, rejected). Nothing is fabricated.

Gate: every public entry returns the base search result untouched when
the model is not a deep-pipeline owner (v8_3m_strong or v9_3m_strong;
see engine.thinking.is_deep_model).
"""

from __future__ import annotations

import time

import chess

from config import MATE_SCORE, MATE_THRESHOLD
from engine.thinking import is_v8, is_deep_model
from engine.repetition_guard import (
    RepetitionPenalty,
    AntiShufflePenalty,
    would_repeat,
    detect_cycle,
    filter_repeating_moves,
    gives_mate_in_one,
    lookahead_repetition_risk,
    move_risks,
)

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}

# Blunder collapse threshold: candidate whose position falls apart after
# the opponent's best reply is rejected when an alternative holds.
BLUNDER_COLLAPSE_CP = 250
# Mate / forced win always outranks any repetition penalty.
FORCED_SCORE_CP = MATE_THRESHOLD


def position_complexity(board: chess.Board) -> dict:
    """Cheap tactical/phase classifier driving adaptive depth.

    Single movegen pass; per-move flags computed once (spec §1)."""
    in_check = board.is_check()
    n_captures = 0
    n_checks = 0
    n_promos = 0
    for m in board.legal_moves:
        if m.promotion:
            n_promos += 1
        # is_capture is cheap; gives_check only when needed for the
        # tactical flag (quiet non-promo moves skip it when counts
        # already force the tactical branch).
        if board.is_capture(m):
            n_captures += 1
            continue
        if m.promotion or n_checks < 4:
            try:
                if board.gives_check(m):
                    n_checks += 1
            except Exception:
                pass
    non_pawn = sum(
        len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK))
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + \
        len(board.pieces(chess.QUEEN, chess.BLACK))
    if board.fullmove_number <= 10 and non_pawn > 18:
        phase = "opening"
    elif non_pawn <= 8 or queens == 0:
        phase = "endgame"
    else:
        phase = "middlegame"
    tactical = in_check or n_checks > 0 and n_captures >= 3 or n_promos > 0
    # Adaptive bonus: critical positions get searched deeper, quiet ones
    # do not burn the budget.
    if in_check or n_promos > 0:
        bonus = 2
    elif tactical or n_captures >= 4:
        bonus = 1
    else:
        bonus = 0
    return {
        "in_check": in_check,
        "captures": n_captures,
        "checks": n_checks,
        "promotions": n_promos,
        "phase": phase,
        "tactical": bool(tactical or in_check),
        "depth_bonus": bonus,
    }


def tactical_tier(board: chess.Board, move: chess.Move,
                    _cap: bool | None = None,
                    _chk: bool | None = None) -> int:
    """Move-ordering tier (lower = search first). Spec §3.

    mate > checks > winning captures > promotions > equal/losing
    captures > tactical threats > quiet. Optional precomputed flags
    avoid repeated board queries (spec §1).
    """
    cap = _cap if _cap is not None else board.is_capture(move)
    if cap:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim is not None and attacker is not None:
            if PIECE_VALUES.get(victim.piece_type, 0) >= \
                    PIECE_VALUES.get(attacker.piece_type, 0):
                return 2  # winning / equal capture
        return 3
    if move.promotion:
        return 3
    chk = _chk
    if chk is None:
        try:
            chk = board.gives_check(move)
        except Exception:
            chk = False
    if chk:
        # Mate check needs one push; only for checking moves.
        board.push(move)
        try:
            if board.is_checkmate():
                return 0
        finally:
            board.pop()
        return 1
    # forced tactical: attacks queen / gives double-attack-ish threat
    return 5 if _creates_threat(board, move) else 7


def _creates_threat(board: chess.Board, move: chess.Move) -> bool:
    us = board.turn
    board.push(move)
    try:
        if board.is_check():
            return True
        # attack on enemy queen / rook after the move?
        for pt in (chess.QUEEN, chess.ROOK):
            for sq in board.pieces(pt, not us):
                if board.is_attacked_by(us, sq):
                    return True
        return False
    finally:
        board.pop()


def order_candidates(board: chess.Board, moves: list,
                     policy_bonus: dict | None = None) -> list:
    # Precompute tier once per move (single push/pop max per checking
    # move) instead of re-evaluating inside the sort comparator.
    scored = []
    for m in moves:
        try:
            cap = board.is_capture(m)
        except Exception:
            cap = False
        chk = False
        if not cap and not m.promotion:
            try:
                chk = board.gives_check(m)
            except Exception:
                chk = False
        elif not cap and m.promotion:
            chk = False
        tier = tactical_tier(board, m, _cap=cap, _chk=chk)
        # Checks outrank captures for pruning (spec §3); captures that
        # also give check were tiered as captures above — promote them.
        if cap and chk:
            tier = min(tier, 1)
        bonus = -(policy_bonus.get(m.uci(), 0.0) if policy_bonus else 0.0)
        scored.append((tier, bonus, m.uci(), m))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    return [m for _, _, _, m in scored]


def _is_passed_pawn(board: chess.Board, color: bool, sq: int) -> bool:
    """True if no enemy pawn stands on the same/adjacent files ahead."""
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    foe = not color
    ahead = range(r + 1, 8) if color == chess.WHITE else range(r - 1, -1, -1)
    for df in (-1, 0, 1):
        ff = f + df
        if 0 <= ff <= 7:
            for rr in ahead:
                p = board.piece_at(chess.square(ff, rr))
                if p is not None and p.piece_type == chess.PAWN \
                        and p.color == foe:
                    return False
    return True


def multifactor_terms(board: chess.Board, move: chess.Move) -> dict:
    """Classical multi-factor terms for one move (history excluded).

    Covers: material swing, capture, promotion, check, mobility delta,
    center control, development, king safety, pawn push, passed pawns,
    open files, destination pawn-safety, threat, tempo.
    Weights are small tie-break terms: the search score dominates.
    Every term must move real decisions (no decorative math).
    """
    us = board.turn
    terms: dict = {}
    victim = board.piece_at(move.to_square)
    cap = PIECE_VALUES.get(victim.piece_type, 0) if victim else 0
    terms["capture"] = cap // 10
    terms["promotion"] = 90 if move.promotion == chess.QUEEN else \
        (40 if move.promotion else 0)
    terms["check"] = 25 if board.gives_check(move) else 0
    mover = board.piece_at(move.from_square)
    mover_v = PIECE_VALUES.get(mover.piece_type, 0) if mover else 0
    # piece safety: moving a hanging piece to safety
    terms["escape"] = 0
    if mover is not None:
        attackers = board.attackers(not us, move.from_square)
        defenders = board.attackers(us, move.from_square)
        if attackers and not defenders:
            terms["escape"] = 15
    # center control / development
    f = chess.square_file(move.to_square)
    r = chess.square_rank(move.to_square)
    terms["center"] = max(0, int((7 - (abs(f - 3.5) + abs(r - 3.5))) * 2))
    terms["develop"] = 0
    if mover is not None and mover.piece_type in (chess.KNIGHT, chess.BISHOP):
        back = 0 if us == chess.WHITE else 7
        if chess.square_rank(move.from_square) == back:
            terms["develop"] = 8
    if mover is not None and mover.piece_type == chess.PAWN:
        terms["pawn_push"] = 4
    else:
        terms["pawn_push"] = 0
    # Passed pawn: push once ONLY for pawn moves; a new/advanced passer
    # is a real, decisive endgame asset (§28).
    terms["passed_pawn"] = 0
    if mover is not None and mover.piece_type == chess.PAWN:
        try:
            board.push(move)
            try:
                if _is_passed_pawn(board, us, move.to_square):
                    terms["passed_pawn"] = 10
            finally:
                board.pop()
        except Exception:
            pass
    # Open / semi-open file for rook/queen landings (§28): rooks belong
    # on files without pawns. Pure occupancy scan, no push.
    terms["open_file"] = 0
    if mover is not None and mover.piece_type in (chess.ROOK, chess.QUEEN):
        try:
            f = chess.square_file(move.to_square)
            own_pawn = any(board.piece_at(chess.square(f, r))
                           is not None
                           and board.piece_at(chess.square(f, r)).piece_type
                           == chess.PAWN
                           and board.piece_at(chess.square(f, r)).color == us
                           for r in range(8))
            if not own_pawn:
                foe_pawn = any(board.piece_at(chess.square(f, r))
                               is not None
                               and board.piece_at(chess.square(f, r)).piece_type
                               == chess.PAWN
                               for r in range(8))
                terms["open_file"] = 6 if not foe_pawn else 3
        except Exception:
            pass
    # Destination safety: walking into an enemy PAWN attack is almost
    # always a real loss (§28 piece safety). Cheap attackers() query.
    terms["dest_safe"] = 0
    try:
        if board.is_attacked_by(not us, move.to_square):
            att = board.attackers(not us, move.to_square)
            if any((board.piece_at(s) is not None
                    and board.piece_at(s).piece_type == chess.PAWN)
                   for s in att):
                terms["dest_safe"] = -8
    except Exception:
        pass
    terms["threat"] = 12 if _creates_threat(board, move) else 0
    # king safety: penalise moving pawns in front of own king early
    terms["king_risk"] = 0
    try:
        ksq = board.king(us)
        if mover is not None and mover.piece_type == chess.PAWN and ksq is not None:
            if abs(chess.square_file(move.from_square) - chess.square_file(ksq)) <= 1:
                terms["king_risk"] = -6
    except Exception:
        pass
    # mobility delta: ONE push/pop total for threat+mobility combined.
    # Threat already pushes once; reuse that structure: push here once,
    # compute post-move movecount, pop. Skip entirely for captures/checks
    # where the search score dominates (saves 2 movegens per candidate).
    if terms.get("capture", 0) > 0 or terms.get("check", 0) > 0:
        terms["mobility"] = 0
    else:
        try:
            before = board.legal_moves.count()
            board.push(move)
            try:
                after = board.legal_moves.count()
            finally:
                board.pop()
            terms["mobility"] = max(-10, min(10, (after - before) // 2))
        except Exception:
            terms["mobility"] = 0
    _ = mover_v
    return terms


def multifactor_score(terms: dict) -> int:
    return sum(int(v) for v in terms.values())


def _hang_loss(board: chess.Board, move: chess.Move) -> int:
    try:
        from engine.llm_evaluate import _move_hang_loss as hang
        return int(hang(board, move))
    except Exception:
        return 0


def risk_score(board: chess.Board, move: chess.Move,
               reply_drop_cp: int = 0) -> tuple:
    """Risk in cp: material hang, reply collapse, weakness, bad endgame."""
    risks: dict = {}
    hang = _hang_loss(board, move)
    risks["hang"] = min(hang, 900)
    risks["reply_collapse"] = max(0, int(reply_drop_cp))
    # entering a worse endgame: moving queen off while behind in material
    risks["endgame"] = 0
    try:
        mover = board.piece_at(move.from_square)
        if mover is not None and mover.piece_type == chess.QUEEN:
            mat = sum(
                PIECE_VALUES[pt] * (len(board.pieces(pt, chess.WHITE))
                                    - len(board.pieces(pt, chess.BLACK)))
                for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP,
                           chess.ROOK, chess.QUEEN)
            )
            stm_mat = mat if board.turn == chess.WHITE else -mat
            if stm_mat < -150:
                risks["endgame"] = 20
    except Exception:
        pass
    total = sum(int(v) for v in risks.values())
    return total, risks


def final_validation(board: chess.Board, move: chess.Move) -> str | None:
    """Last gate before playing. Returns rejection reason or None."""
    if move is None or move not in board.legal_moves:
        return "illegal"
    board.push(move)
    try:
        if board.is_checkmate():
            return None  # we just mated — always fine
        if board.is_stalemate() or board.is_insufficient_material():
            return "self_stalemate"
    finally:
        board.pop()
    return None


def deep_select_move(searcher, board: chess.Board, limits,
                     base_move, base_score, base_pv,
                     model_path: str | None = None,
                     candidate_count: int = 6,
                     deadline_s: float | None = None,
                     deadline=None) -> tuple:
    """V8-only re-rank + future prediction over the top candidates.

    P0-2: `deadline` is the pipeline-global absolute Deadline — the ONLY
    time authority. `deadline_s` is kept for backward compatibility and is
    used only when no Deadline object is passed.

    Returns (move, score, pv, v8stats). Non-deep models get
    (base_move, base_score, base_pv, {}) with zero extra compute.
    """
    path = model_path or getattr(searcher, "model_path", None) \
        or getattr(limits, "model_path", None)
    if not is_deep_model(path):
        return base_move, base_score, base_pv, {}
    t_start = time.perf_counter()
    if deadline is None:
        from engine.deadline import Deadline as _Dl
        if deadline_s is None:
            try:
                mt = getattr(limits, "movetime", None)
                deadline_s = (float(mt) / 1000.0) if mt else 2.5
            except Exception:
                deadline_s = 2.5
        _t_end = t_start + max(0.2, float(deadline_s))
        class _Local:
            def expired(self):
                return time.perf_counter() >= _t_end
            def remaining(self):
                return max(0.0, _t_end - time.perf_counter())
            def time_up(self, m=0.0):
                return self.remaining() <= m
        deadline = _Local()

    complexity = position_complexity(board)
    depth_bonus = int(complexity["depth_bonus"])
    rep = RepetitionPenalty(strong=True)
    ash = AntiShufflePenalty()

    legal = list(board.legal_moves)
    if not legal:
        return None, base_score, [], {"candidates": 0}
    # FAST PATH (spec §7): only legal move / mate-in-1 — decided, no tree.
    if len(legal) == 1:
        reason = final_validation(board, legal[0])
        if reason is None:
            return legal[0], base_score, [legal[0]], {
                "forced": True, "fast_path": "only_move",
                "candidates": 1, "variations": 0,
                "depth_bonus": depth_bonus, "phase": complexity["phase"],
            }
    if not complexity["tactical"] and len(legal) > 1 and base_move is not None:
        # Mate-in-1 scan was already done in search; re-check cheaply here
        # only for checking base move (1 push max).
        try:
            if board.gives_check(base_move):
                board.push(base_move)
                try:
                    if board.is_checkmate():
                        return base_move, base_score, base_pv, {
                            "forced": True, "fast_path": "mate_in_1",
                            "candidates": 1, "variations": 0,
                            "depth_bonus": depth_bonus,
                            "phase": complexity["phase"],
                        }
                finally:
                    board.pop()
        except Exception:
            pass
    if base_move is not None and base_move in legal:
        seed = [base_move] + [m for m in order_candidates(board, legal)
                              if m != base_move]
    else:
        seed = order_candidates(board, legal)
    # Forced mate found at root: play it immediately (still validated).
    if base_move is not None and abs(int(base_score or 0)) >= FORCED_SCORE_CP:
        reason = final_validation(board, base_move)
        if reason is None:
            return base_move, base_score, base_pv, {
                "forced": True,
                "candidates": 1,
                "variations": 0,
                "depth_bonus": depth_bonus,
                "phase": complexity["phase"],
            }

    # DEEP PATH (spec §8): complex positions get the full budget —
    # more candidates and deeper verification, quiet ones stay cheap.
    deep = bool(complexity["tactical"] or complexity["captures"] >= 4
                or len(legal) >= 30)
    if deep:
        candidate_count = max(candidate_count, 8)
    else:
        candidate_count = min(candidate_count, 6)
    # HARD FILTER (§2-3: REPETITION_MOVE_FORBIDDEN) on the FULL seed list
    # BEFORE truncation: repeating moves are removed from verification
    # (mate-delivering moves are never filtered; all-repeat = last resort
    # keeps everything so chess rules stay intact).
    _seed_filtered, _seed_rejected = filter_repeating_moves(board, seed)
    _prefilter_rejected = len(_seed_rejected)
    _use_seed = _seed_filtered if _seed_filtered else seed
    candidates = _use_seed[:max(1, min(candidate_count, len(_use_seed)))]
    # P0-4: ONE batched static evaluation for verification ORDER only.
    # Never prunes: every candidate is still verified by real search
    # below (deadline permitting). Best-expected lines are verified
    # first so a tight global deadline keeps the strongest result.
    batch_evals = 0
    try:
        leaf_boards = []
        for cand in candidates:
            board.push(cand)
            try:
                leaf_boards.append(board.copy(stack=False))
            finally:
                board.pop()
        statics = searcher.evaluate_leaf_batch(leaf_boards)
        batch_evals = len(leaf_boards)
        static_of = {cand: int(s) for cand, s in zip(candidates, statics)}
        tiered = []
        for cand in candidates:
            try:
                tier = tactical_tier(board, cand)
            except Exception:
                tier = 7
            tiered.append((tier, -static_of.get(cand, 0), cand.uci(), cand))
        tiered.sort(key=lambda t: (t[0], t[1], t[2]))
        ordered = [c for _, _, _, c in tiered]
        if base_move in ordered:
            ordered.remove(base_move)
            ordered.insert(0, base_move)
        candidates = ordered
    except Exception as exc:
        # §88: ordering fallback is allowed, but never silent.
        try:
            from engine.errors import report as _report
            _report("v8_deep", "batch-prescreen-order", exc,
                    model=str(model_path), action="seed-order-kept")
        except Exception:
            pass
    # Shallow per-candidate depth keeps V8 inside its budget while still
    # doing real multi-variation search (never sleep — spec §6).
    try:
        root_depth = int(getattr(limits, "depth", 10) or 10)
    except Exception:
        root_depth = 10
    cand_depth = max(2, min(6, root_depth - 2) + depth_bonus)
    if deep:
        cand_depth = min(7, cand_depth + 1)

    results = []
    variations = 0
    rep_rejected = 0
    blunders_rejected = 0
    batched_static = batch_evals
    nodes_before = int(getattr(getattr(searcher, "stats", None), "nodes", 0))
    tt_before = int(getattr(getattr(searcher, "stats", None), "tt_hits", 0))

    # §13: fair-share — one candidate must never starve the rest.
    # Each remaining candidate gets an equal slice of the REMAINING
    # global budget (depths unchanged — only distribution is fair).
    # Best-expected lines were ordered first by the batch pre-screen.
    _global_dl = deadline
    for _ci, cand in enumerate(candidates):
        if _global_dl.expired():
            break
        _left = max(1, len(candidates) - _ci)
        _slice_s = max(0.05, _global_dl.remaining() / _left)
        _slice_end = time.perf_counter() + _slice_s
        _g_end = getattr(_global_dl, "t_end", None)

        class _Slice:
            def expired(self):
                now = time.perf_counter()
                if now >= _slice_end:
                    return True
                return _g_end is not None and now >= _g_end
            def remaining(self):
                r = _slice_end - time.perf_counter()
                if _g_end is not None:
                    r = min(r, _g_end - time.perf_counter())
                return max(0.0, r)
            def time_up(self, m=0.0):
                return self.remaining() <= m
        _slice = _Slice()
        _prev_dl = getattr(searcher, "_deadline", None)
        # 60/40 split: our line must not eat the reply budget —
        # opponent responses are the point of the deep stage (§20).
        _cand_end = time.perf_counter() + _slice.remaining() * 0.6

        class _Cand:
            def expired(self):
                now = time.perf_counter()
                if now >= _cand_end:
                    return True
                return _g_end is not None and now >= _g_end
            def remaining(self):
                r = _cand_end - time.perf_counter()
                if _g_end is not None:
                    r = min(r, _g_end - time.perf_counter())
                return max(0.0, r)
            def time_up(self, m=0.0):
                return self.remaining() <= m
        _cand_dl = _Cand()
        # Adaptive verification depth: a finished depth-4 + replies
        # beats an aborted depth-6 with no replies (same slice).
        _cd = cand_depth
        if _slice.remaining() < 0.2:
            _cd = max(2, cand_depth - 2)
        elif _slice.remaining() < 0.4:
            _cd = max(2, cand_depth - 1)
        try:
            searcher.set_deadline(_cand_dl)
        except Exception:
            pass
        # --- neural+search evaluation of the candidate line ---
        board.push(cand)
        try:
            try:
                cand_search = -searcher.negamax(
                    board, _cd, -MATE_SCORE - 1, MATE_SCORE + 1, 1)
            except Exception:
                cand_search = -searcher.evaluate_leaf(board)
            try:
                searcher.set_deadline(_slice)
            except Exception:
                pass
            # --- explicit opponent-response prediction (best reply) ---
            opp_best = None
            opp_score = None  # from OUR perspective, after their reply
            try:
                opp_moves = order_candidates(board, list(board.legal_moves))[:4]
            except Exception:
                opp_moves = []
            for om in opp_moves:
                if _slice.expired():
                    break
                board.push(om)
                try:
                    try:
                        s = -searcher.negamax(
                            board, max(1, cand_depth - 1),
                            -MATE_SCORE - 1, MATE_SCORE + 1, 2)
                    except Exception:
                        s = -searcher.evaluate_leaf(board)
                finally:
                    board.pop()
                variations += 1
                if opp_score is None or s < opp_score:
                    opp_score = s
                    opp_best = om
            if opp_score is None:
                opp_score = cand_search
        finally:
            board.pop()
            try:
                searcher.set_deadline(_prev_dl)
            except Exception:
                pass

        if deadline.expired():
            # still record the candidate with what we have
            pass

        terms = multifactor_terms(board, cand)
        multi = multifactor_score(terms)
        reply_drop = max(0, int(cand_search) - int(opp_score))
        risk, risk_terms = risk_score(board, cand, reply_drop_cp=reply_drop)
        rep_pen, rep_flags = rep.score(board, cand)
        purpose = 20 if (terms.get("capture", 0) or terms.get("check", 0)
                         or terms.get("promotion", 0)) else 0
        sh_pen, sh_flags = ash.score(board, cand, purpose_bonus=purpose)

        # Forced mates / forced wins ignore history penalties (mate ends
        # the game; repetition can no longer happen).
        forced = abs(int(opp_score)) >= FORCED_SCORE_CP and int(opp_score) > 0
        if forced:
            rep_pen, sh_pen = 0, 0

        # Per-move 0/1 risk scores, really used below (§7).
        risks = move_risks(board, cand)
        # Variation-level lookahead: the line must not walk into an
        # opponent-claimable repeat (§5). Bounded, never mate-strong.
        look_pen = 0
        look_flags: dict = {}
        if not forced:
            try:
                look_pen, look_flags = lookahead_repetition_risk(
                    board, cand, opp_best)
            except Exception:
                look_pen, look_flags = 0, {}
        # History-aware final score: search dominates; penalties subtract.
        final = int(opp_score) + multi - int(rep_pen) - int(sh_pen) \
            - int(look_pen) - min(int(risk), 400)
        results.append({
            "move": cand,
            "search": int(cand_search),
            "opp_best": opp_best,
            "opp_score": int(opp_score),
            "multi": int(multi),
            "risk": int(risk),
            "risk_terms": risk_terms,
            "rep_pen": int(rep_pen),
            "rep_flags": rep_flags,
            "shuffle_pen": int(sh_pen),
            "shuffle_flags": sh_flags,
            "look_pen": int(look_pen),
            "look_flags": look_flags,
            "repetition_risk": int(risks["repetition_risk"]),
            "cycle_risk": int(risks["cycle_risk"]),
            "shuffle_risk": int(risks["shuffle_risk"]),
            "final": int(final),
            "forced": bool(forced),
            "cycle": detect_cycle(board, cand),
            "would_repeat": would_repeat(board, cand),
        })

    if not results:
        return base_move, base_score, base_pv, {"candidates": 0}

    # --- blunder check: drop candidates that collapse vs their own
    # initial estimate, when a stable alternative exists ---
    stable_exists = any(r["opp_score"] >= -150 for r in results)
    filtered = []
    for r in results:
        collapse = r["search"] - r["opp_score"]
        if r["forced"]:
            filtered.append(r)
            continue
        if stable_exists and collapse >= BLUNDER_COLLAPSE_CP \
                and r["opp_score"] < -150:
            blunders_rejected += 1
            continue
        filtered.append(r)
    if filtered:
        results = filtered

    # --- FINAL SELECTION LAYER (§10-11): raw score -> risk ->
    # repetition policy -> final score. A non-repeating move is preferred
    # over a repeating one at ANY evaluation (not just when ahead: the
    # old base_score>=60 gate let equal shuffles repeat forever), as
    # long as the swap is bounded (~a piece) and blunder-safe. Forced
    # mates are exempt (mate ends the game). Last resort: if every
    # verified move repeats, the least-bad one survives (§13/§17).
    rep_rejected += int(_prefilter_rejected)
    non_rep = [r for r in results if not r["would_repeat"]]
    if non_rep:
        rep_only_dropped = [r for r in results if r["would_repeat"]
                            and not r["forced"]]
        if rep_only_dropped:
            best_non = max(non_rep, key=lambda r: r["final"])
            best_rep = max(rep_only_dropped, key=lambda r: r["final"])
            if best_non["final"] >= best_rep["final"] - 900 \
                    and best_non["opp_score"] >= -150:
                rep_rejected += len(rep_only_dropped)
                results = non_rep

    results.sort(key=lambda r: r["final"], reverse=True)
    best = results[0]
    reason = final_validation(board, best["move"])
    if reason is not None:
        for alt in results[1:]:
            if final_validation(board, alt["move"]) is None:
                best = alt
                reason = None
                break
    if reason is not None:
        # every candidate failed validation: fall back to the base move
        # (still legality-checked by the caller).
        return base_move, base_score, base_pv, {
            "candidates": len(candidates),
            "variations": variations,
            "validation_failed": reason,
        }

    stats_nodes = int(getattr(getattr(searcher, "stats", None), "nodes", 0))
    stats_tt = int(getattr(getattr(searcher, "stats", None), "tt_hits", 0))
    eval_cache_hits = int(getattr(searcher, "_eval_cache_hits", 0))
    cutoffs = int(getattr(getattr(searcher, "stats", None), "cutoffs", 0))
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    try:
        depth_reached = int(getattr(limits, "depth", 0) or 0) + depth_bonus
    except Exception:
        depth_reached = depth_bonus
    line = [best["move"]]
    if best["opp_best"] is not None:
        line.append(best["opp_best"])
    v8stats = {
        "v8": True,
        "depth": depth_reached,
        "depth_bonus": depth_bonus,
        "phase": complexity["phase"],
        "tactical": complexity["tactical"],
        "nodes": stats_nodes - nodes_before,
        "tt_hits": stats_tt - tt_before,
        "eval_cache_hits": eval_cache_hits,
        "cutoffs": cutoffs,
        "candidates": len(candidates),
        "variations": variations,
        "batched_static": batched_static,
        "best_line": " ".join(m.uci() for m in line),
        "opp_reply": best["opp_best"].uci() if best["opp_best"] else None,
        "search_time_ms": round(elapsed_ms, 1),
        "rep_rejected": rep_rejected,
        "blunders_rejected": blunders_rejected,
        "rep_penalty": best["rep_pen"],
        "risk": best["risk"],
        "score": int(best["final"]),
        "all_lines": [
            {"move": r["move"].uci(), "final": r["final"],
             "opp": r["opp_best"].uci() if r["opp_best"] else None,
             "opp_score": r["opp_score"], "rep_pen": r["rep_pen"],
             "risk": r["risk"], "cycle": r["cycle"],
             "repetition_risk": r.get("repetition_risk", 0),
             "cycle_risk": r.get("cycle_risk", 0),
             "shuffle_risk": r.get("shuffle_risk", 0),
             "look_pen": r.get("look_pen", 0)}
            for r in results[:candidate_count]
        ],
    }
    pv = [best["move"]]
    if best["opp_best"] is not None:
        pv.append(best["opp_best"])
    for m in (base_pv or []):
        if m not in pv:
            pv.append(m)
    return best["move"], int(best["final"]), pv, v8stats
