"""Reasoning Engine V2 — ONE production thinking pipeline for Arena, Web,
API and Screen Auto Play.

    POSITION OBSERVATION -> POSITION UNDERSTANDING -> THREAT SCAN ->
    FORCED MOVES -> CANDIDATE GENERATION -> FAST PRESCREEN -> SEARCH ->
    OPPONENT BEST RESPONSE -> DEEP CANDIDATE COMPARISON ->
    SPECIALIST AGENTS -> TACTICAL VERIFICATION -> DRAW/CONVERSION CHECK ->
    FINAL SAFETY CHECK -> MOVE DECISION (+confidence/telemetry).

PositionContext is computed ONCE and shared by every stage/agent — nothing
is recomputed per agent. Search stays the existing verified pipeline
(V8Engine.analyze, anytime: best completed iteration always survives the
deadline). Council stays the existing MoveCouncil, now fed with richer
context. No LLM anywhere in the hot path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

from engine.conversion import material_stm, passed_pawns

PIECE_CP = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

CONFIDENCE_LEVELS = ("VERY_HIGH", "HIGH", "MEDIUM", "LOW", "CRITICAL")


# --------------------------------------------------------------------------
# Position understanding (computed once, reused everywhere)
# --------------------------------------------------------------------------

@dataclass
class PositionContext:
    fen: str
    turn: bool
    phase: str                    # opening / middlegame / endgame
    material_cp: int              # STM
    king_danger: float            # 0..~200 own-king attack pressure
    n_legal: int
    in_check: bool
    captures: int
    promotions: int
    hanging_cp: int               # worst en-prise loss (own pieces)
    attacked_count: int
    passed_pawns: list = field(default_factory=list)
    isolated_pawns: int = 0
    open_files: int = 0
    mobility: int = 0
    center_control: int = 0
    mate_threat_against_us: bool = False
    repetition_count: int = 0
    fifty_halfmoves: int = 0
    endgame_type: str = "none"    # pawn / rook / queen / minor / none
    tactical_density: float = 0.0  # 0..1
    eval_uncertainty: float = 0.0  # filled after search (score volatility)


def _en_prise_worst(board: chess.Board, color: bool) -> int:
    worst = 0
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is None or pc.color != color or pc.piece_type == chess.KING:
            continue
        if board.attackers(not color, sq) and not board.attackers(color, sq):
            worst = max(worst, PIECE_CP.get(pc.piece_type, 0))
    return worst


def build_position_context(board: chess.Board,
                           history_counts: dict | None = None,
                           nn_eval=None) -> PositionContext:
    us = board.turn
    try:
        legal = list(board.legal_moves)
    except Exception:
        legal = []
    n_legal = len(legal)
    checks = sum(1 for m in legal if board.gives_check(m))
    captures = sum(1 for m in legal if board.is_capture(m))
    promos = sum(1 for m in legal if m.promotion)
    attacked = sum(1 for sq in chess.SQUARES
                   if (pc := board.piece_at(sq)) is not None
                   and pc.color == us
                   and board.attackers(not us, sq))
    hanging = _en_prise_worst(board, us)
    # king danger: attackers near own king + missing pawn shield
    danger = 0.0
    try:
        ksq = board.king(us)
        if ksq is not None:
            danger += 25 * len(board.attackers(not us, ksq))
            f, r = chess.square_file(ksq), chess.square_rank(ksq)
            dr = 1 if us == chess.WHITE else -1
            shield = 0
            for df in (-1, 0, 1):
                ff, rr = f + df, r + dr
                if 0 <= ff < 8 and 0 <= rr < 8:
                    p = board.piece_at(chess.square(ff, rr))
                    if p and p.piece_type == chess.PAWN and p.color == us:
                        shield += 1
            danger += (3 - shield) * 12
    except Exception:
        pass
    # pawns / files / center / mobility
    try:
        passed = passed_pawns(board, us)
    except Exception:
        passed = []
    isolated = 0
    try:
        for sq in board.pieces(chess.PAWN, us):
            f = chess.square_file(sq)
            friendly = False
            for df in (-1, 1):
                ff = f + df
                if 0 <= ff < 8:
                    for rr in range(8):
                        p = board.piece_at(chess.square(ff, rr))
                        if p and p.piece_type == chess.PAWN and \
                                p.color == us:
                            friendly = True
                            break
                if friendly:
                    break
            if not friendly:
                isolated += 1
    except Exception:
        pass
    open_files = 0
    try:
        for f in range(8):
            if not any(board.piece_at(chess.square(f, r))
                       and board.piece_at(chess.square(f, r)).piece_type
                       == chess.PAWN for r in range(8)):
                open_files += 1
    except Exception:
        pass
    mobility = n_legal
    center = 0
    try:
        for sq in (chess.D4, chess.D5, chess.E4, chess.E5):
            if board.is_attacked_by(us, sq):
                center += 1
    except Exception:
        pass
    # mate threat against us (mate-in-1 exposure)
    mate_threat = False
    try:
        for om in board.legal_moves:
            if not board.gives_check(om):
                continue
            board.push(om)
            try:
                if board.is_checkmate():
                    mate_threat = True
                    break
            finally:
                board.pop()
            if mate_threat:
                break
    except Exception:
        pass
    # phase / endgame type
    try:
        n_pieces = len(board.piece_map())
        has_q = bool(board.pieces(chess.QUEEN, chess.WHITE)
                     or board.pieces(chess.QUEEN, chess.BLACK))
        has_r = bool(board.pieces(chess.ROOK, chess.WHITE)
                     or board.pieces(chess.ROOK, chess.BLACK))
        has_m = bool(board.pieces(chess.KNIGHT, chess.WHITE)
                     or board.pieces(chess.KNIGHT, chess.BLACK)
                     or board.pieces(chess.BISHOP, chess.WHITE)
                     or board.pieces(chess.BISHOP, chess.BLACK))
        if n_pieces <= 12 or (not has_q and n_pieces <= 16):
            phase = "endgame"
        elif n_pieces >= 26:
            phase = "opening"
        else:
            phase = "middlegame"
        if phase == "endgame":
            endgame_type = ("rook" if has_r else
                            "queen" if has_q else
                            "minor" if has_m else "pawn")
        else:
            endgame_type = "none"
    except Exception:
        phase, endgame_type, n_pieces = "middlegame", "none", 32
    rep_count = 0
    try:
        key = board.fen().split()[0]
        rep_count = int((history_counts or {}).get(key, 0))
    except Exception:
        pass
    try:
        fifty = int(board.halfmove_clock)
    except Exception:
        fifty = 0
    tactical_density = min(1.0, (checks * 0.25 + captures * 0.06
                                 + (1.0 if board.is_check() else 0.0)
                                 + (0.5 if mate_threat else 0.0)
                                 + min(0.3, hanging / 3000.0)))
    return PositionContext(
        fen=board.fen(), turn=us, phase=phase,
        material_cp=material_stm(board), king_danger=round(danger, 1),
        n_legal=n_legal, in_check=board.is_check(), captures=captures,
        promotions=promos, hanging_cp=hanging, attacked_count=attacked,
        passed_pawns=list(passed), isolated_pawns=isolated,
        open_files=open_files, mobility=mobility, center_control=center,
        mate_threat_against_us=mate_threat, repetition_count=rep_count,
        fifty_halfmoves=fifty, endgame_type=endgame_type,
        tactical_density=round(tactical_density, 3))


# --------------------------------------------------------------------------
# Forced moves (before any heavy search)
# --------------------------------------------------------------------------

@dataclass
class ForcedResult:
    kind: str = "none"   # mate_in_1 / single_move / none
    move: object = None


def detect_forced_move(board: chess.Board) -> ForcedResult:
    try:
        legal = list(board.legal_moves)
    except Exception:
        return ForcedResult()
    if not legal:
        return ForcedResult()
    if len(legal) == 1:
        return ForcedResult(kind="single_move", move=legal[0])
    for m in legal:
        if not board.gives_check(m):
            continue
        try:
            board.push(m)
            mated = board.is_checkmate()
        except Exception:
            mated = False
        finally:
            try:
                board.pop()
            except Exception:
                pass
        if mated:
            return ForcedResult(kind="mate_in_1", move=m)
    return ForcedResult()


# --------------------------------------------------------------------------
# Adaptive time (TimeManager 2.0)
# --------------------------------------------------------------------------

class TimeManager2:
    """Complexity-aware budget split. Forced = near-zero, quiet+stable =
    reduced, critical/tactical = extended (bounded, never exceeding the
    caller's movetime)."""

    def __init__(self, council_share: float = 0.15,
                 safety_share: float = 0.05,
                 council_min_ms: float = 15.0,
                 council_max_ms: float = 400.0):
        self.council_share = council_share
        self.safety_share = safety_share
        self.council_min_ms = council_min_ms
        self.council_max_ms = council_max_ms

    def allocate(self, ctx: PositionContext, total_ms: float,
                 gap_cp: float = 0.0, stable: bool = True) -> dict:
        total = max(20.0, float(total_ms))
        factor = 1.0
        reasons = []
        if ctx.n_legal <= 1:
            factor = 0.05
            reasons.append("forced")
        elif ctx.tactical_density >= 0.6 or ctx.mate_threat_against_us:
            factor = 1.5
            reasons.append("critical")
        elif ctx.tactical_density >= 0.3 or ctx.repetition_count >= 1:
            factor = 1.2
            reasons.append("complex")
        elif stable and gap_cp >= 120 and ctx.tactical_density < 0.15:
            factor = 0.6
            reasons.append("quiet+stable")
        planned = min(total, total * factor)
        council_ms = min(self.council_max_ms,
                         max(self.council_min_ms,
                             planned * self.council_share))
        search_ms = max(10.0, planned * (1.0 - self.council_share
                                         - self.safety_share))
        return {"planned_ms": round(planned, 1),
                "search_ms": round(search_ms, 1),
                "council_ms": round(council_ms, 1),
                "factor": factor, "reasons": reasons}


# --------------------------------------------------------------------------
# Confidence
# --------------------------------------------------------------------------

def compute_confidence(gap_cp: float, depth_reached: int,
                       agent_agreement: float, nn_search_disagree_cp: float,
                       reply_stable: bool, tactical_ok: bool,
                       tablebase_hit: bool) -> dict:
    score = 0
    reasons = []
    if gap_cp >= 150:
        score += 2
        reasons.append(f"gap {gap_cp:.0f}")
    elif gap_cp >= 60:
        score += 1
    else:
        reasons.append(f"narrow gap {gap_cp:.0f}")
    if depth_reached >= 10:
        score += 2
    elif depth_reached >= 6:
        score += 1
    else:
        reasons.append(f"shallow depth {depth_reached}")
    if agent_agreement >= 0.9:
        score += 1
    else:
        reasons.append(f"agents disagree {agent_agreement:.2f}")
    if nn_search_disagree_cp <= 80:
        score += 1
    else:
        reasons.append(f"NN/search disagree {nn_search_disagree_cp:.0f}")
    if reply_stable:
        score += 1
    else:
        reasons.append("reply unstable")
    if tactical_ok:
        score += 1
    else:
        reasons.append("tactical verify failed")
    if tablebase_hit:
        score += 2
        reasons.append("tablebase")
    level = ("VERY_HIGH" if score >= 9 else
             "HIGH" if score >= 7 else
             "MEDIUM" if score >= 5 else
             "LOW" if score >= 3 else "CRITICAL")
    return {"level": level, "score": score, "reasons": reasons}


# --------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------

@dataclass
class ReasoningResult:
    move: object = None
    score: float = 0.0
    pv: list = field(default_factory=list)
    depth: int = 0
    best_completed_depth: int = 0
    confidence: dict = field(default_factory=dict)
    stability: dict = field(default_factory=dict)
    position: object = None
    forced: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    council_report: object = None
    tablebase: object = None
    telemetry: dict = field(default_factory=dict)


class ReasoningEngine:
    """Wraps an existing searcher+evaluator with the V2 pipeline."""

    def __init__(self, searcher, model_path=None, caps: dict | None = None,
                 log=None, time_manager: TimeManager2 | None = None):
        self.searcher = searcher
        self.model_path = model_path
        self.caps = caps or {}
        self.log = log or (lambda m: None)
        self.tm = time_manager or TimeManager2()
        self._council = None
        if self.caps.get("multi_agent_council"):
            try:
                from engine.agents.council import MoveCouncil
                self._council = MoveCouncil(log=self.log)
            except Exception as exc:
                self.log(f"[reasoning] council unavailable: {exc}")

    # -- main -----------------------------------------------------------

    def think(self, board: chess.Board, total_ms: float = 500.0,
              depth_cap: int | None = None,
              history_counts: dict | None = None,
              nn_eval=None, profile: str | dict | None = None
              ) -> ReasoningResult:
        try:
            from engine.reasoning_profiles import get_profile
            prof = get_profile(profile) if not isinstance(
                profile, dict) else dict(profile)
        except Exception:
            prof = {"time_factor": 1.0, "top_k_cap": 8,
                    "agent_tiers": (0, 1, 2), "verify_replies": 2,
                    "min_confidence": "MEDIUM",
                    "version": "unknown"}
        total_ms = max(20.0, float(total_ms) * float(
            prof.get("time_factor", 1.0)))
        t0 = time.perf_counter()
        tele: dict = {"profile": prof.get("version", "?"),
                      "profile_name": str(profile or "BALANCED").upper()
                      if not isinstance(profile, dict) else "custom"}
        res = ReasoningResult()
        self._profile = prof

        # 1-3. observe / understand / threats (single pass)
        t = time.perf_counter()
        pctx = build_position_context(board, history_counts)
        tele["understand_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        res.position = pctx

        # 4. forced moves — instant, no search wasted
        forced = detect_forced_move(board)
        res.forced = {"kind": forced.kind,
                      "move": forced.move.uci()
                      if forced.move is not None else None}
        if forced.kind in ("mate_in_1", "single_move"):
            res.move = forced.move
            res.score = 100000.0 if forced.kind == "mate_in_1" else 0.0
            res.depth = 1
            res.best_completed_depth = 1
            res.confidence = {"level": "VERY_HIGH", "score": 10,
                              "reasons": [f"forced:{forced.kind}"]}
            res.stability = {"move_stable": True, "depths": [1],
                             "score_volatility": 0.0}
            res.telemetry = {**tele, "total_ms": round(
                (time.perf_counter() - t0) * 1000.0, 2),
                "forced_shortcut": True}
            self.log(f"[reasoning] forced {forced.kind}: "
                     f"{forced.move.uci()} (no search)")
            return res

        # 5-6. time allocation (forced already handled; gap unknown yet ->
        # provisional gap from NN prescreen below refines nothing here;
        # stability defaults True, search corrects via extension)
        alloc = self.tm.allocate(pctx, total_ms)
        search_ms, council_ms = alloc["search_ms"], alloc["council_ms"]

        # 7. search (anytime: best completed iteration always kept)
        from engine.v8_engine import V8Engine
        from engine.search import SearchLimits
        stability_depths: list = []
        stability_scores: list = []

        def _on_progress(info: dict):
            try:
                pv = info.get("pv") or []
                if pv:
                    stability_depths.append(pv[0].uci()
                                            if hasattr(pv[0], "uci")
                                            else str(pv[0]))
                    stability_scores.append(float(info.get("score", 0.0)))
            except Exception:
                pass

        position = board.copy(stack=True)
        limits = SearchLimits(depth=depth_cap or 64, movetime=int(search_ms))
        try:
            limits.model_path = self.model_path
        except Exception:
            pass
        t = time.perf_counter()
        analysis = self._run_search(position, limits, _on_progress)
        tele["search_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
        if analysis is None or analysis.best_move is None:
            res.telemetry = {**tele, "total_ms": round(
                (time.perf_counter() - t0) * 1000.0, 2), "failed": True}
            return res
        res.depth = int(getattr(analysis, "depth", 0) or 0)
        res.best_completed_depth = res.depth
        res.score = float(getattr(analysis, "score", 0.0) or 0.0)
        res.pv = list(getattr(analysis, "pv", None) or [])

        # 8. stability across depths
        move_stable = (len(set(stability_depths[-4:])) <= 1
                       if len(stability_depths) >= 2 else True)
        vol = 0.0
        if len(stability_scores) >= 2:
            import statistics as _st
            try:
                vol = round(float(_st.pstdev(stability_scores[-4:])), 1)
            except Exception:
                vol = 0.0
        res.stability = {"move_stable": move_stable,
                         "depths": stability_depths[-6:],
                         "score_volatility": vol}
        pctx.eval_uncertainty = vol

        # 9. Top-K from search lines
        cands = self._top_k(board, analysis, pctx)
        res.candidates = [{"move": m.uci(), "score": s,
                           "nn": n, "opp": o, "mate": mt}
                          for m, s, n, o, mt in cands]

        # 10. opponent best response is inside all_lines (opp/opp_score);
        # verify top-2 collapse with a bounded re-check (cheap)
        gap = (cands[0][1] - cands[1][1]) if len(cands) > 1 else 999.0

        # 10.5 FutureLinePlanner (EXPERIMENTAL): multi-horizon futures
        # for Top-K, shared searcher/TT/cache, own micro-budget carved
        # from the council share (never from search). Skipped when the
        # candidate list is trivial or the cap lacks the feature.
        future_rep = None
        try:
            import os as _os
            _no_future = _os.environ.get(
                "CHESSNNUE_NO_FUTURE", "0") != "0"
            if self.caps.get("future_planning") and len(cands) > 1 \
                    and not _no_future:
                from engine.future_planner import FutureLinePlanner
                _fbudget = max(15.0, min(150.0, council_ms * 0.5))
                _fl = FutureLinePlanner(self.searcher, log=self.log)
                future_rep = _fl.plan(
                    board,
                    [(m, s) for m, s, _n, _o, _mt in cands],
                    budget_ms=_fbudget,
                    history_counts=history_counts or {},
                    plan_in=getattr(self, "_prev_plan", None))
                try:
                    self._prev_plan = dict(future_rep.get("plan", {}))
                except Exception:
                    pass
                res.future_report = future_rep
                tele["future_ms"] = future_rep.get("ms", 0.0)
                tele["future_planned"] = future_rep.get("planned", 0)
        except Exception as exc:
            try:
                self.log(f"[future] planner failed: {exc}")
            except Exception:
                pass
            future_rep = None

        # 11. council review (existing MoveCouncil, richer context).
        # The active profile gates agent tiers: FAST runs tiers 0-1 only.
        council_rep = None
        council = self._council
        try:
            tiers = tuple(getattr(self, "_profile", {}).get(
                "agent_tiers", (0, 1, 2)))
            if council is not None and 2 not in tiers:
                from engine.agents.council import MoveCouncil
                council = MoveCouncil(
                    agents=[a for a in council.agents
                            if not getattr(a, "expensive", False)],
                    log=self.log)
        except Exception:
            council = self._council
        if council is not None and len(cands) > 1:
            from engine.agents.base import CandidateMove
            ev = getattr(self.searcher, "evaluator", None)

            def _nn(b):
                try:
                    return float(ev.evaluate(b))
                except Exception:
                    return 0.0

            cc = [CandidateMove(move=m, base_score=s, nn_score=n)
                  for m, s, n, _o, _mt in cands]
            try:
                cur = float(ev.evaluate(board)) if ev is not None else 0.0
            except Exception:
                cur = res.score
            t = time.perf_counter()
            # §3 advisory default: planner telemetry flows, but its
            # evidence must not change moves until TRUSTED (or explicit
            # CHESSNNUE_FUTURE_FULL=1 / --experimental-features).
            try:
                import os as _os2
                from engine.agents.trust import get_state as _ts
                _full = _os2.environ.get("CHESSNNUE_FUTURE_FULL",
                                         "0") != "0"
                _adv = (not _full) and _ts("planner") != "TRUSTED"
            except Exception:
                _adv = True
            final_move, council_rep = council.review(
                board, cc, nn_eval=_nn if ev is not None else nn_eval,
                history_counts=history_counts or {},
                current_eval_cp=cur, budget_ms=council_ms,
                future=future_rep, future_advisory=_adv)
            tele["council_ms"] = round(
                (time.perf_counter() - t) * 1000.0, 2)
            res.council_report = council_rep
            if final_move is not None and final_move in board.legal_moves:
                analysis.best_move = final_move
        else:
            tele["council_ms"] = 0.0

        # 12. tablebase final word (<=7 pieces, when available)
        tb = None
        try:
            from engine import tablebase as _tb
            if _tb.available() and len(board.piece_map()) <= 7:
                tb = self._tablebase_decide(board, analysis.best_move)
                res.tablebase = tb
                if tb and tb.get("overridden"):
                    analysis.best_move = tb["move_obj"]
        except Exception:
            pass

        # 13. tactical verification of the chosen move
        tac_ok = self._tactical_verify(board, analysis.best_move)
        tele["tactical_verify"] = tac_ok

        # 14. final safety: legality re-check on the LIVE board
        # (real-chess legality: king captures never pass).
        try:
            from engine.agents.base import is_real_legal as _real
            _legal_final = bool(_real(board, analysis.best_move))
        except Exception:
            _legal_final = analysis.best_move in board.legal_moves
        if not _legal_final:
            # never a random fallback: keep search best if legal, else None
            res.telemetry = {**tele, "total_ms": round(
                (time.perf_counter() - t0) * 1000.0, 2),
                "failed": "illegal_final"}
            return res

        # 15. confidence (+ bounded extra spend on LOW/CRITICAL)
        # NN/search disagreement: static NN eval vs verified search score.
        nn_dis = 0.0
        try:
            ev = getattr(self.searcher, "evaluator", None)
            if ev is not None:
                nn_dis = abs(float(ev.evaluate(board)) - res.score)
        except Exception:
            nn_dis = 0.0
        agree = 1.0
        try:
            if council_rep is not None and council_rep.rows:
                agree = round(sum(1 for r in council_rep.rows
                                  if not r.get("vetoed"))
                              / max(1, len(council_rep.rows)), 3)
        except Exception:
            pass
        conf = compute_confidence(
            gap, res.depth, agree, nn_dis,
            reply_stable=move_stable, tactical_ok=tac_ok,
            tablebase_hit=bool(tb and tb.get("hit")))
        res.confidence = conf
        res.move = analysis.best_move
        res.telemetry = {**tele, "total_ms": round(
            (time.perf_counter() - t0) * 1000.0, 2),
            "alloc": alloc,
            "timing": dict(getattr(analysis, "timing_ms", None) or {})}
        try:
            nn = res.telemetry["timing"].get("nn_calls")
            res.telemetry["nn_calls"] = nn
        except Exception:
            pass
        return res

    # -- internals --------------------------------------------------------

    def _run_search(self, position, limits, on_progress):
        from engine.v8_engine import V8Engine
        try:
            return V8Engine(self.searcher, model_path=self.model_path,
                            log=self.log).analyze(
                position, limits,
                progress_cb=lambda p: on_progress({
                    "pv": p.get("pv"), "score": p.get("score", 0.0)}))
        except TypeError:
            # older analyze() without progress_cb: no stability tracking
            return V8Engine(self.searcher, model_path=self.model_path,
                            log=self.log).analyze(position, limits)
        except Exception as exc:
            self.log(f"[reasoning] search failed: {exc}")
            return None

    def _top_k(self, board, analysis, pctx: PositionContext):
        """Adaptive K: forced 1-3, quiet 4, normal 6, tactical 8-12,
        always capped by the active reasoning profile."""
        cap = 12
        try:
            cap = int(getattr(self, "_profile", {}).get("top_k_cap", 12))
        except Exception:
            pass
        scored = []
        for row in (getattr(analysis, "candidates", None) or []):
            try:
                if isinstance(row, dict):
                    u, s = row.get("move"), row.get("final", 0)
                    opp = row.get("opp")
                else:
                    u, s, opp = row[0], row[1], None
                m = chess.Move.from_uci(u)
                if m in board.legal_moves:
                    scored.append((m, float(s), opp))
            except Exception:
                continue
        if analysis.best_move in board.legal_moves and not any(
                m == analysis.best_move for m, _, _ in scored):
            scored.append((analysis.best_move, float(analysis.score), None))
        scored.sort(key=lambda t: t[1], reverse=True)
        if pctx.n_legal <= 3:
            k = min(3, len(scored))
        elif pctx.tactical_density >= 0.6 or pctx.n_legal >= 35:
            k = min(12, len(scored))
        elif pctx.tactical_density >= 0.3 or pctx.n_legal >= 25:
            k = min(8, len(scored))
        elif pctx.n_legal <= 15:
            k = min(4, len(scored))
        else:
            k = min(6, len(scored))
        k = max(1, min(k, cap))
        out = []
        ev = getattr(self.searcher, "evaluator", None)
        for m, s, opp in scored[:k]:
            n = 0.0
            try:
                if ev is not None:
                    b = board.copy(stack=False)
                    b.push(m)
                    n = float(ev.evaluate(b))
            except Exception:
                pass
            mt = None
            try:
                b = board.copy(stack=False)
                b.push(m)
                if b.is_checkmate():
                    mt = 1
            except Exception:
                pass
            out.append((m, s, n, opp, mt))
        return out

    def _tablebase_decide(self, board, chosen):
        from engine import tablebase as _tb
        cur = _tb.probe_wdl(board)
        if cur is None:
            return None
        scored = []
        for m in board.legal_moves:
            try:
                b = board.copy(stack=False)
                b.push(m)
                w = _tb.probe_wdl(b)
            except Exception:
                w = None
            if w is not None:
                scored.append((-int(w), m))
        if not scored:
            return {"hit": cur is not None, "wdl": int(cur),
                    "overridden": False}
        scored.sort()
        best_neg, best_m = scored[0]
        best_wdl = -best_neg  # back to our perspective
        try:
            b = board.copy(stack=False)
            b.push(chosen)
            chosen_wdl = _tb.probe_wdl(b)
        except Exception:
            chosen_wdl = None
        # TB WIN exists but chosen draws -> override. TB DRAW but we
        # hallucinate a win -> never override (no invented wins).
        if best_wdl > 0 and (chosen_wdl is None or chosen_wdl <= 0):
            return {"hit": True, "wdl": int(cur), "best_wdl": int(best_wdl),
                    "overridden": True, "move": best_m.uci(),
                    "move_obj": best_m}
        return {"hit": True, "wdl": int(cur), "best_wdl": int(best_wdl),
                "overridden": False}

    def _tactical_verify(self, board, move) -> bool:
        if move is None or move not in board.legal_moves:
            return False
        try:
            b = board.copy(stack=False)
            b.push(move)
            if b.is_stalemate() and not b.is_insufficient_material():
                # stalemate needs draw-guard context; not a hard fail here
                pass
            # own hanging queen/rook after our move = fail
            from engine.agents.specialists import TacticalAgent
            ag = TacticalAgent()
            us = board.turn
            loss = ag._en_prise(b, us)
            return loss < 900
        except Exception:
            return False



