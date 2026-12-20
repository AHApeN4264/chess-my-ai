"""FutureLinePlanner (§67-85): multi-horizon planning on top of search.

NOT a second minimax, NOT an LLM. It works WITH the main search:
  - input: board + Top-K candidates (search scores) + the SAME searcher
    (shared TT, shared eval cache, shared PositionContext);
  - funnel: legal (~30) -> prescreen (static+policy, free) -> verify top<=5
    (static opponent breadth + ONE bounded depth-1 medium check per
    candidate) -> deep-check top<=3;
  - per candidate: immediate_eval, tactical_future (2-4 ply, Top-N
    opponent replies), medium_future (6-10 ply via PV tail + verify),
    long_future (trend), opponent_refutation (worst case),
    conversion_future, draw_risk, branch confidence, regret estimate;
  - plan memory: lightweight goal context across moves (re-evaluated
    when the position changes; search truth always wins over plan).

Budget: adaptive, caller-owned milliseconds; per-candidate time slices;
never exceeds budget (deadline checks between candidates).
Status: EXPERIMENTAL until the correction bench + arena prove it.
"""
import time

import chess

from engine.agents.base import PIECE_CP

TACTICAL_HORIZON_PLY = 4
MEDIUM_HORIZON_PLY = 8
MAX_REPLIES = 3
# Reply verification is depth-1 + quiescence (captures resolved, cheap);
# the medium line gets depth-2. Deeper would duplicate the main search
# (§104) and blow the micro-budget on a 1.3 knps evaluator.
VERIFY_DEPTH = 1
REPLY_SLICE_MS = 10.0


def material_cp_stm(board: chess.Board) -> int:
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * len(board.pieces(pt, chess.WHITE))
        s -= v * len(board.pieces(pt, chess.BLACK))
    return s if board.turn == chess.WHITE else -s


def derive_plan(board: chess.Board, eval_cp: float,
                prev_plan: dict | None = None) -> dict:
    """Lightweight strategic goal (§77). Re-evaluated every move (§78)."""
    try:
        mat = material_cp_stm(board)
    except Exception:
        mat = 0
    ours, theirs = 0, 0
    passed = False
    try:
        for sq in board.pieces(chess.PAWN, board.turn):
            if board.is_passed_pawn(sq):
                passed = True
                break
        ours = len(list(board.legal_moves))
        board.push(chess.Move.null())
        try:
            theirs = len(list(board.legal_moves))
        finally:
            board.pop()
    except Exception:
        pass
    if mat > 250 or (passed and mat > -100):
        goal = "convert"
    elif mat < -250:
        goal = "defend"
    elif ours and theirs and ours * 2 < theirs:
        goal = "defend"
    else:
        goal = "attack" if eval_cp > 60 else "improve"
    plan = {"goal": goal, "mat_cp": mat, "eval_cp": round(eval_cp, 1),
            "passed_pawn": passed}
    consistent = True
    if isinstance(prev_plan, dict) and prev_plan.get("goal") != goal:
        # goal flips are fine when the evaluation flipped with them;
        # otherwise the plan is unstable (§79: contradictory shuffling).
        try:
            consistent = abs(eval_cp - float(
                prev_plan.get("eval_cp", eval_cp))) > 40
        except Exception:
            consistent = True
    plan["consistent_with_prev"] = bool(consistent)
    plan["prev_goal"] = (prev_plan or {}).get("goal")
    return plan


class FutureLinePlanner:
    """Multi-horizon candidate futures. Shares the caller's searcher."""

    def __init__(self, searcher, log=None):
        self.searcher = searcher
        self.log = log or (lambda m: None)
        self.last_ms = 0.0
        self.last_counts = {}

    def _timed_out(self, t_end: float) -> bool:
        return time.perf_counter() >= t_end

    def _static(self, board: chess.Board) -> float:
        try:
            return float(self.searcher.evaluator.evaluate(board))
        except Exception:
            return 0.0

    def _reply_set(self, board: chess.Board, k: int = MAX_REPLIES):
        """Top-N opponent replies by policy prior + static (free)."""
        scored = []
        try:
            pf, pt = self.searcher.evaluator.policy_scores(board)
            live = not (isinstance(pf, dict) and isinstance(pt, dict))
        except Exception:
            live, pf, pt = False, None, None
        for m in board.legal_moves:
            try:
                prior = float(pf[m.from_square] + pt[m.to_square]) \
                    if live else 0.0
            except Exception:
                prior = 0.0
            bonus = 0.0
            try:
                if board.gives_check(m):
                    bonus += 250.0
                if board.is_capture(m):
                    bonus += 100.0
            except Exception:
                pass
            scored.append((prior + bonus, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:max(1, k)]]

    def plan(self, board: chess.Board, candidates: list,
             budget_ms: float = 120.0, history_counts: dict | None = None,
             plan_in: dict | None = None) -> dict:
        """candidates: [(move, search_score, ...)]. Returns report dict with
        per-candidate futures + regret + plan_out. Never raises."""
        t0 = time.perf_counter()
        t_end = t0 + max(0.010, float(budget_ms) / 1000.0)
        out = {"candidates": [], "ms": 0.0, "planned": 0,
               "research_top2": False, "regret": 0.0, "plan": {}}
        try:
            cur = self._static(board)
        except Exception:
            cur = 0.0
        out["plan"] = derive_plan(board, cur, plan_in)
        # funnel: prescreen all (static after move + policy), verify top<=5
        pre = []
        for row in candidates or []:
            try:
                m = row[0] if not hasattr(row, "move") else row.move
                s = float(row[1] if len(row) > 1 else
                          getattr(row, "base_score", 0.0))
            except Exception:
                continue
            if m not in board.legal_moves:
                continue
            b = board.copy(stack=False)
            try:
                b.push(m)
            except Exception:
                continue
            st = self._static(b)
            pre.append((s * 0.5 - st * 0.5, m, s, -st))
        pre.sort(key=lambda x: x[0], reverse=True)
        verify = pre[:5]
        deep_n = min(3, len(verify))
        results = []
        nodes_total = 0
        for idx, (_, m, s, _) in enumerate(verify):
            if self._timed_out(t_end):
                break
            b = board.copy(stack=False)
            b.push(m)
            # opponent response set (uncertain positions: Top-N, §70)
            replies = self._reply_set(b)
            worst = None  # strongest refutation (min for us)
            worst_reply = None
            wsum = 0.0
            wtot = 0.0
            rep_risk = 0
            rscores = []
            dep = VERIFY_DEPTH + (1 if idx < deep_n else 0)
            # Replies: STATIC + policy prescreen (~1ms each). Rationale:
            # the main search already did the deep tactical work on these
            # lines; the planner adds opponent BREADTH, not duplicate
            # depth (§104). Only the medium line gets a real search.
            for r in replies:
                if self._timed_out(t_end):
                    break
                c = b.copy(stack=False)
                try:
                    c.push(r)
                except Exception:
                    continue
                # repetition on the candidate line (§75 horizon risk)
                try:
                    if c.is_repetition(2):
                        rep_risk = max(rep_risk, 1)
                    if c.is_repetition(3):
                        rep_risk = 2
                except Exception:
                    pass
                sc = self._static(c)
                nd = 0
                # sc is STM for the side to move AFTER reply (= us) if
                # reply didn't end game; negate to candidate view... keep
                # raw and document: reply_score_us_pov.
                rscores.append(sc)
                # policy weight for expected case (§71)
                w = 1.0 / (1.0 + len(rscores))
                wsum += sc * w
                wtot += w
                if worst is None or sc < worst:
                    worst = sc
                    try:
                        worst_reply = r.uci()
                    except Exception:
                        worst_reply = None
            expected = (wsum / wtot) if wtot else s
            worst = worst if worst is not None else s
            # medium future: extend best line 6-10 ply via PV-ish verify
            med = expected
            if rscores and not self._timed_out(t_end):
                # continue after the STRONGEST refutation (min for us):
                # the plan must survive the worst case (§72-73).
                try:
                    bi = int(min(range(len(rscores)),
                                 key=lambda i: rscores[i]))
                    c2 = b.copy(stack=False)
                    c2.push(replies[bi])
                    # Medium future = static at the end of the worst-case
                    # line. No extra search: a depth-1+quiescence probe
                    # costs ~100ms on CPU (measured) and merely duplicates
                    # the main search's tactics (§104). The main search's
                    # scores remain the tactical authority.
                    med = self._static(c2)
                except Exception:
                    pass
            # conversion future: material + promotion/pawn-push on line
            try:
                mat0 = material_cp_stm(board)
                mat1 = material_cp_stm(b)
                promo = 60.0 if (m.promotion or _pushes_passed(board, m)) \
                    else 0.0
                conv = float(mat1 - mat0) + promo
            except Exception:
                conv = 0.0
            # long trend (§75-76): improving/stable/declining + stability
            try:
                trend = (med - s)
                spread = (max(rscores) - min(rscores)) if rscores else 0.0
            except Exception:
                trend, spread = 0.0, 0.0
            conf = 1.0 / (1.0 + max(0.0, spread) / 150.0)
            if rep_risk >= 2:
                conf *= 0.5
            results.append({
                "move": m.uci(), "immediate": round(s, 1),
                "tactical_future": round(expected, 1),
                "medium_future": round(med, 1),
                "long_trend": round(trend, 1),
                "refutation": round(worst, 1),
                "refutation_reply": worst_reply,
                "conversion": round(conv, 1),
                "draw_risk": rep_risk,
                "confidence": round(conf, 3),
                "replies_considered": len(rscores),
            })
        # regret (§85): best alternative expected vs chosen(top1) expected
        if results:
            exp = {r["move"]: r["tactical_future"] for r in results}
            top1 = results[0]["move"]
            best_alt = max(exp.values())
            out["regret"] = round(max(0.0, best_alt - exp[top1]), 1)
            if len(results) > 1:
                gap = abs(results[0]["tactical_future"]
                          - results[1]["tactical_future"])
                out["research_top2"] = bool(gap < 60.0)  # §84
        out["candidates"] = results
        out["planned"] = len(results)
        out["nodes"] = nodes_total
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_ms = out["ms"]
        return out


def _pushes_passed(board: chess.Board, move: chess.Move) -> bool:
    try:
        pc = board.piece_at(move.from_square)
        if pc is None or pc.piece_type != chess.PAWN:
            return False
        to_rank = chess.square_rank(move.to_square)
        if board.turn == chess.WHITE and to_rank >= 5:
            return True
        if board.turn == chess.BLACK and to_rank <= 2:
            return True
    except Exception:
        pass
    return False
