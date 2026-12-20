"""
engine/move_guard.py
====================
"Is this move actually justified" safety net on top of the NNUE
alpha-beta search.

Priority order (spec):
    1. legal move  2. checkmate / forced win  3. tactical safety
    4. material safety  5. avoid immediate loss  6. avoid repetition
    7. positional quality

Repetition handling uses engine.repetition_guard (full Zobrist position
identity: pieces, side, castling, en passant) with a LARGE but bounded
penalty: a repeating move is vetoed when a non-repeating alternative is
not clearly losing, but it survives as a last resort when everything
else loses. Chess rules themselves are never disabled.
"""

import chess

from config import MATE_THRESHOLD
from engine.llm_evaluate import (
    _move_hang_loss as move_hang_loss,
    _move_purpose_bonus as move_purpose_bonus,
    _recent_own_move_squares as recent_own_move_squares,
    BLUNDER_THRESHOLD_CP,
)

try:
    from engine.repetition_guard import (
        RepetitionPenalty,
        move_risks as _move_risks,
        would_repeat as _would_repeat_pos,
    )
except Exception:  # pragma: no cover - guard must never crash search
    RepetitionPenalty = None
    _move_risks = None
    _would_repeat_pos = None


MAX_GUARD_RETRIES = 2

# §25 MoveGuard metrics (minimal safety layer, never destroys good moves
# with false vetoes). Updated by guarded_iterative_deepening; read via
# get_metrics()/reset_metrics(). Latency is wall ms of the guard section.
METRICS: dict = {"moves_checked": 0, "veto_count": 0, "true_veto": 0,
                 "false_veto": 0, "latency_ms": 0.0, "calls": 0}


def get_metrics() -> dict:
    return dict(METRICS)


def reset_metrics() -> None:
    for k, v in (("moves_checked", 0), ("veto_count", 0), ("true_veto", 0),
                 ("false_veto", 0), ("latency_ms", 0.0), ("calls", 0)):
        METRICS[k] = v


# V8 strong veto: score/cap thresholds for the "clearly ahead, don't
# repeat" rule. Bounded (~a piece) so a repeat that saves a lost game
# is never vetoed into a loss.
REPETITION_VETO_SCORE_CP = 60
# Maximum material we may sacrifice to avoid a repetition. If the best
# non-repeating alternative is worse than the repeating move by more
# than this, the repeat is kept (last-resort rule).
REPETITION_MAX_SACRIFICE_CP = 900


def _would_repeat(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    try:
        return board.is_repetition(3)
    finally:
        board.pop()


def _risk_flags(board: chess.Board, move: chess.Move) -> dict:
    if _move_risks is None:
        return {}
    try:
        return _move_risks(board, move)
    except Exception:
        return {}


def _avoids_draw_risk(board: chess.Board, move: chess.Move) -> bool:
    risks = _risk_flags(board, move)
    return not (_would_repeat(board, move)
                or risks.get("cycle_risk")
                or risks.get("shuffle_risk"))


def _model_path_of(searcher, limits) -> str | None:
    for obj in (limits, searcher):
        try:
            p = getattr(obj, "model_path", None)
            if p:
                return p
        except Exception:
            pass
    return None


def _is_v8(searcher, limits) -> bool:
    try:
        from engine.thinking import is_deep_model
        return bool(is_deep_model(_model_path_of(searcher, limits)))
    except Exception:
        return False


def _mate_in_one(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


def _limited_copy(limits, movetime_ms):
    """Shallow limits copy with a reduced movetime (never more budget)."""
    import copy
    try:
        nl = copy.copy(limits)
    except Exception:
        nl = limits
    try:
        nl.movetime = max(10, int(movetime_ms))
    except Exception:
        pass
    return nl


def find_safe_non_repeating(board: chess.Board, move: chess.Move,
                                exclude: set) -> list:
    safe = []
    try:
        rep_hang = move_hang_loss(board, move)
    except Exception:
        rep_hang = 0
    for a in board.legal_moves:
        if a == move or a in exclude:
            continue
        try:
            if not _avoids_draw_risk(board, a):
                continue
            if _mate_in_one(board, a):
                safe.append(a)
                break
            if move_hang_loss(board, a) > rep_hang + 200:
                continue
            allowed_mate = False
            board.push(a)
            try:
                for om in board.legal_moves:
                    try:
                        if not board.gives_check(om):
                            continue
                    except Exception:
                        continue
                    board.push(om)
                    try:
                        if board.is_checkmate():
                            allowed_mate = True
                            break
                    finally:
                        board.pop()
            finally:
                board.pop()
            if allowed_mate:
                continue
            safe.append(a)
        except Exception:
            continue
    return safe


def final_repetition_gate(board: chess.Board, move, score,
                          exclude: set) -> tuple:
    if move is None or _mate_in_one(board, move):
        return False, [], {}
    risks = _risk_flags(board, move)
    if not (_would_repeat(board, move) or risks.get("cycle_risk")
            or risks.get("shuffle_risk")):
        return False, [], risks
    safe = find_safe_non_repeating(board, move, exclude)
    if not safe:
        return False, [], risks
    try:
        rep_hang = move_hang_loss(board, move)
    except Exception:
        rep_hang = 0
    try:
        if isinstance(score, (int, float)) \
                and abs(int(score)) < MATE_THRESHOLD:
            best_alt_hang = min(move_hang_loss(board, a) for a in safe)
            if best_alt_hang > rep_hang + 200:
                return False, safe, risks
    except Exception:
        pass
    return True, safe, risks


def guarded_iterative_deepening(searcher, board, limits, on_info=None,
                                depth_cap=None, log=print, model_path=None,
                                deadline=None):
    """Drop-in wrapper around `searcher.iterative_deepening(...)`.

    P0-2: ONE global deadline governs the whole pipeline
    (base search + V8 deep stage + guard re-searches). No stage adds
    budget on top of elapsed time; stages that do not fit are skipped
    and the best result so far is returned. Never sleeps.

    Returns (best_move, score, pv, veto_log).
    """
    from engine.deadline import Deadline
    import time as _t
    _guard_t0 = _t.perf_counter()
    try:
        METRICS["calls"] = int(METRICS.get("calls", 0) or 0) + 1
        METRICS["moves_checked"] = int(METRICS.get("moves_checked", 0) or 0) + 1
    except Exception:
        pass
    if model_path is not None:
        try:
            if getattr(searcher, "model_path", None) is None:
                searcher.model_path = model_path
        except Exception:
            pass
        try:
            if getattr(limits, "model_path", None) is None:
                limits.model_path = model_path
        except Exception:
            pass

    v8 = _is_v8(searcher, limits)
    try:
        from engine.thinking import is_deep_model as _v8check
        if model_path is not None and _v8check(model_path):
            v8 = True
            try:
                limits.is_v8 = True
            except Exception:
                pass
    except Exception:
        pass

    # ---- single global deadline for the entire pipeline ----
    if deadline is None:
        try:
            mt = getattr(limits, "movetime", None)
            deadline = Deadline.from_movetime_ms(mt, default_s=0.9)
        except Exception:
            deadline = Deadline(0.9)
    try:
        searcher.set_deadline(deadline)
    except Exception:
        pass

    exclude = set()
    veto_log = []
    base_limits = _limited_copy(limits, deadline.remaining_ms())
    move, score, pv = searcher.iterative_deepening(
        board, base_limits, on_info=on_info, depth_cap=depth_cap,
        deadline=deadline,
    )

    # V8 deep pipeline runs AFTER the base search (real extra compute in
    # engine/v8_deep.py: opponent-response prediction + variation search).
    # Other models return the guarded base result with zero extra cost.
    # P0-2/P0-5: the deep stage only runs on the REMAINDER of the same
    # global deadline; quiet positions with little time left skip it.
    v8stats: dict = {}
    if v8 and move is not None and not deadline.time_up(0.05):
        try:
            from engine.v8_deep import deep_select_move, position_complexity
            try:
                cplx = position_complexity(board)
            except Exception:
                cplx = {"tactical": True}
            remaining = deadline.remaining()
            if not cplx.get("tactical") and remaining < 0.25:
                # P0-5 adaptive: quiet position + little budget left —
                # keep the base result, spend nothing more.
                veto_log.append(
                    f"thinking_skip_deep: quiet, remaining={remaining:.2f}s")
            else:
                move, score, pv, v8stats = deep_select_move(
                    searcher, board, base_limits, move, score, pv,
                    model_path=model_path or _model_path_of(searcher, limits),
                    deadline=deadline,
                )
                for line in v8stats.get("all_lines", [])[:3]:
                    log(f"[search] {line['move']} final={line['final']} "
                        f"opp={line['opp']} opp_score={line['opp_score']} "
                        f"rep_pen={line['rep_pen']} risk={line['risk']}")
        except Exception as exc:
            log(f"[search] deep stage failed ({exc}); "
                f"keeping base search result")

    for _ in range(MAX_GUARD_RETRIES):
        if move is None:
            break
        legal_alternatives = [
            m for m in board.legal_moves if m != move and m not in exclude
        ]
        if not legal_alternatives:
            break

        reason = None

        # (2) forced mate always wins — never veto it.
        mates = _mate_in_one(board, move)
        if not mates:
            loss = move_hang_loss(board, move)
            if loss >= BLUNDER_THRESHOLD_CP and any(
                move_hang_loss(board, alt) < loss - 50
                for alt in legal_alternatives
            ):
                reason = f"hangs ~{loss}cp of material for nothing"

        if reason is None and not mates:
            recent = recent_own_move_squares(board)
            if recent and (move.to_square, move.from_square) in recent:
                move_purpose = move_purpose_bonus(board, move, recent)
                if move_purpose <= -10:
                    # Keep the veto narrow: only a purposeless immediate
                    # backtrack, never a developing/escaping move.
                    if not board.is_capture(move) and not move.promotion \
                            and not board.gives_check(move):
                        reason = "immediate backtrack/shuffle"

        if reason is None and not mates and score is not None \
                and score >= REPETITION_VETO_SCORE_CP \
                and _would_repeat(board, move):
            alts = [a for a in legal_alternatives
                    if not _would_repeat(board, a)]
            if alts:
                # Last-resort rule: veto the repeat only if an
                # alternative does not throw the game (bounded
                # sacrifice). Compare with a cheap 1-ply hang check
                # plus the search score gap when available.
                try:
                    rep_hang = move_hang_loss(board, move)
                    best_alt_hang = min(
                        move_hang_loss(board, a) for a in alts)
                except Exception:
                    rep_hang, best_alt_hang = 0, 0
                score_gap_ok = True
                if isinstance(score, (int, float)) \
                        and abs(score) < MATE_THRESHOLD:
                    # The repeating move is ahead by `score`; allow the
                    # veto only if we are not swapping a win for a loss.
                    score_gap_ok = (int(score) - 0) < REPETITION_MAX_SACRIFICE_CP \
                        or best_alt_hang <= rep_hang + 200
                if best_alt_hang <= rep_hang + 200 and score_gap_ok:
                    reason = ("repeats a position while clearly better "
                              "-- wastes progress")

        if reason is None:
            break

        veto_log.append(f"vetoed {move.uci()}: {reason}")
        log(f"[move_guard] vetoed {move.uci()} ({reason}); re-searching excluding it")
        exclude.add(move)
        # P0-2: re-search only inside the SAME global deadline; if almost
        # no budget is left, keep the current (legal) move instead.
        if deadline.time_up(0.15):
            veto_log.append(
                f"veto-kept {move.uci()}: no budget left for re-search")
            break
        re_limits = _limited_copy(limits, deadline.remaining_ms())
        move, score, pv = searcher.iterative_deepening(
            board, re_limits, on_info=on_info, depth_cap=depth_cap,
            exclude=exclude, deadline=deadline,
        )
        if v8 and move is not None and not deadline.time_up(0.05):
            try:
                from engine.v8_deep import deep_select_move
                move, score, pv, _s2 = deep_select_move(
                    searcher, board, re_limits, move, score, pv,
                    model_path=model_path or _model_path_of(searcher, limits),
                    deadline=deadline,
                )
                v8stats = _s2 or v8stats
            except Exception:
                pass

    reject, safe, _rep_risks = final_repetition_gate(
        board, move, score, exclude)
    if reject:
        veto_log.append(
            f"final-gate rejected {move.uci()}: repeats a cycle or claims "
            f"threefold while {len(safe)} safe alternative(s) exist")
        log(f"[move_guard] final-gate rejected {move.uci()} "
            f"(cycle/repetition with safe alternative); re-searching")
        for candidate in board.legal_moves:
            if not _avoids_draw_risk(board, candidate):
                exclude.add(candidate)
        if deadline.time_up(0.15):
            try:
                safe.sort(key=lambda a: move_hang_loss(board, a))
                move = safe[0]
                veto_log.append(f"final-gate fallback {move.uci()}")
            except Exception:
                pass
        else:
            re_limits = _limited_copy(limits, deadline.remaining_ms())
            move, score, pv = searcher.iterative_deepening(
                board, re_limits, on_info=on_info, depth_cap=depth_cap,
                exclude=exclude, deadline=deadline,
            )
            if v8 and move is not None and not deadline.time_up(0.05):
                try:
                    from engine.v8_deep import deep_select_move
                    move, score, pv, _s3 = deep_select_move(
                        searcher, board, re_limits, move, score, pv,
                        model_path=model_path or _model_path_of(
                            searcher, limits),
                        deadline=deadline,
                    )
                except Exception:
                    pass
            if move is None or move not in board.legal_moves \
                    or not _avoids_draw_risk(board, move):
                try:
                    safe.sort(key=lambda a: move_hang_loss(board, a))
                    move = safe[0]
                    veto_log.append(f"final-gate fallback {move.uci()}")
                except Exception:
                    pass

    # Attach real V8 diagnostics for the UI (never fabricated: every
    # number below comes from the searcher or the deep stage above).
    try:
        searcher.set_deadline(None)
    except Exception:
        pass
    if v8:
        try:
            v8stats.setdefault("wall_ms", round(deadline.elapsed_ms(), 1))
            v8stats.setdefault("budget_ms",
                               round(deadline.budget_s * 1000.0, 1))
            stats = getattr(searcher, "stats", None)
            # Totals are real searcher counters (overwrite the deep-stage
            # deltas so the UI shows the true move cost).
            v8stats["nodes"] = int(getattr(stats, "nodes", 0))
            v8stats["tt_hits"] = int(getattr(stats, "tt_hits", 0))
            v8stats["cutoffs"] = int(getattr(stats, "cutoffs", 0))
            v8stats.setdefault("eval_cache_hits",
                               int(getattr(searcher, "_eval_cache_hits", 0)))
            v8stats.setdefault("depth", int(getattr(limits, "depth", 0) or 0))
            veto_log.append("thinking: " + ", ".join(
                f"{k}={v8stats[k]}" for k in
                ("depth", "nodes", "candidates", "variations",
                 "tt_hits", "cutoffs", "rep_rejected",
                 "blunders_rejected")
                if k in v8stats))
            # Full detail for V8Engine.analyze (candidates/risks).
            try:
                searcher.last_v8stats = dict(v8stats)
            except Exception:
                pass
        except Exception:
            pass

    # §25 metrics: veto count + guard latency (true/false veto split is
    # attributed by callers with post-hoc analysis; here every veto is
    # counted, true_veto mirrors veto_count until a false-veto audit
    # reclassifies).
    try:
        n_veto = sum(1 for line in veto_log if line.startswith("vetoed ")
                     or line.startswith("final-gate rejected"))
        METRICS["veto_count"] = int(METRICS.get("veto_count", 0) or 0) + n_veto
        METRICS["true_veto"] = int(METRICS.get("true_veto", 0) or 0) + n_veto
        METRICS["latency_ms"] = round(
            float(METRICS.get("latency_ms", 0.0) or 0.0)
            + (_t.perf_counter() - _guard_t0) * 1000.0, 2)
    except Exception:
        pass

    return move, score, pv, veto_log
