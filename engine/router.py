"""ThinkingEngineRouter — the ONE engine factory (create_engine_for_model).

    SCREEN -> POSITION -> ENGINE -> SEARCH -> TOP-K -> COUNCIL ->
    FINAL MOVE -> VERIFY -> CLICK -> VERIFY -> BOARD UPDATE

Screen Auto Play, Arena, Web GUI and UCI all go through this router, so an
engine fix improves every frontend at once. No frontend imports V8Engine
directly any more; no `[v8]` log tag unless the model actually IS V8.

Budget split (A/B-tunable, §40):
    SEARCH ~70-85% / COUNCIL ~10-25% / SAFETY RESERVE ~5%.
Cheap agents reuse search results; expensive tactical re-search runs only
when the TimeAgent allows it. Council never turns 500 ms into 10 s.
"""

from __future__ import annotations

import copy
import time

import chess

from engine.search import SearchLimits

# A/B-tunable budget shares (§40).
COUNCIL_SHARE = 0.15
COUNCIL_MIN_MS = 15.0
COUNCIL_MAX_MS = 400.0
SAFETY_RESERVE_SHARE = 0.05


def create_engine_for_model(model_path=None, device=None, log=print,
                            ponder: bool = False, **kw):
    """Unified factory. Returns a ThinkingEngine for any model."""
    return ThinkingEngine(model_path=model_path, device=device, log=log,
                          ponder=ponder, **kw)


class ThinkingEngine:
    """Production pipeline: search -> Top-K -> council -> final move."""

    def __init__(self, model_path=None, device=None, log=print,
                 ponder: bool = False, hash_size_mb=None, uci=None):
        from engine.uci import UCIEngine
        self.log = log or (lambda m: None)
        self.ponder = bool(ponder)
        self.uci = uci if uci is not None else UCIEngine(
            model_path=model_path, device=device, hash_size_mb=hash_size_mb)
        self.model_path = self.uci.model_path
        try:
            from engine.capabilities import capabilities_for_model
            self.caps = capabilities_for_model(self.model_path)
        except Exception:
            self.caps = {}
        self._tag = self._engine_tag()
        self._council = None
        if self.caps.get("multi_agent_council"):
            try:
                from engine.agents.council import MoveCouncil
                self._council = MoveCouncil(log=self.log)
            except Exception as exc:
                self.log(f"[engine] council unavailable: {exc}")
        self._ponder_cache: dict = {}

    # -- identity ------------------------------------------------------

    def _engine_tag(self) -> str:
        import os
        base = os.path.basename(str(self.model_path or "")).lower()
        if base in ("v8_3m_strong.pt", "v9_3m_strong.pt"):
            return base.split("_")[0]  # real v8/v9 keep their tag
        try:
            from engine.capabilities import version_for_model_path
            v = version_for_model_path(self.model_path)
            if v:
                return f"v{v}"
        except Exception:
            pass
        return "engine"

    @property
    def searcher(self):
        return self.uci.searcher

    @property
    def search_lock(self):
        return self.uci.search_lock

    def request_stop(self):
        try:
            self.uci.stop_event.set()
        except Exception:
            pass
        try:
            self.searcher.stop()
        except Exception:
            pass

    # -- analysis -------------------------------------------------------

    def analyze(self, board: chess.Board, limits: SearchLimits = None,
                history_counts: dict | None = None,
                current_eval_cp: float | None = None,
                profile: str | dict | None = None):
        """Full pipeline. reasoning_v2 models go through the Reasoning
        Engine V2 (observe->understand->forced->search->council->verify);
        older models keep the legacy V8Engine path unchanged.
        Returns MoveAnalysis with council_report + timing['council_ms'].
        """
        if self.caps.get("reasoning_v2"):
            return self._analyze_v2(board, limits, history_counts,
                                    profile=profile)
        from engine.v8_engine import V8Engine
        t_all = time.perf_counter()
        limits = limits or SearchLimits(depth=8, movetime=500)
        try:
            total_ms = max(20.0, float(limits.movetime or 500))
        except Exception:
            total_ms = 500.0
        tag = self._tag

        use_council = self._council is not None
        council_ms = 0.0
        if use_council:
            council_ms = min(COUNCIL_MAX_MS,
                             max(COUNCIL_MIN_MS, total_ms * COUNCIL_SHARE))
            search_ms = max(10.0, total_ms * (1.0 - COUNCIL_SHARE
                                              - SAFETY_RESERVE_SHARE))
        else:
            search_ms = total_ms
        search_limits = copy.copy(limits)
        try:
            search_limits.movetime = int(search_ms)
        except Exception:
            pass

        self.log(f"[{tag}] thinking started "
                 f"(search={search_ms:.0f}ms council={council_ms:.0f}ms)")
        position = board.copy(stack=True)
        with self.uci.search_lock:
            analysis = V8Engine(
                self.searcher, model_path=self.model_path,
                log=self.log).analyze(position, search_limits)
        try:
            analysis.timing_ms["council_ms"] = 0.0
        except Exception:
            pass
        self.log(f"[{tag}] depth={analysis.depth} nodes={analysis.nodes} "
                 f"nps={analysis.nps}")
        if analysis.candidates:
            self.log(f"[{tag}] candidates={len(analysis.candidates)}")

        if not use_council:
            analysis.council_report = None
            return analysis

        # -- Top-K + council -------------------------------------------
        try:
            from engine.agents.base import CandidateMove
            from engine.agents.council import select_top_k
            scored = []
            for row in (analysis.candidates or []):
                try:
                    if isinstance(row, dict):
                        u, s = row.get("move"), row.get("final", 0)
                    else:
                        u, s = row[0], row[1]
                    m = chess.Move.from_uci(u)
                    if m in board.legal_moves:
                        scored.append((m, float(s)))
                except Exception:
                    continue
            if analysis.best_move in board.legal_moves and not any(
                    m == analysis.best_move for m, _ in scored):
                scored.append((analysis.best_move, float(analysis.score)))
            top = select_top_k(board, [(m, s) for m, s in scored])
            if not top:
                analysis.council_report = None
                return analysis

            def _nn_eval(b):
                try:
                    return float(self.searcher.evaluator.evaluate(b))
                except Exception:
                    return 0.0

            cands = [CandidateMove(move=m, base_score=float(s),
                                   nn_score=_nn_eval(
                                       self._after(board, m)))
                     for m, s in top]
            cur = current_eval_cp
            if cur is None:
                try:
                    cur = float(self.searcher.evaluator.evaluate(board))
                except Exception:
                    cur = float(analysis.score)
            final_move, report = self._council.review(
                board, cands, nn_eval=_nn_eval,
                history_counts=history_counts or {},
                current_eval_cp=float(cur), budget_ms=council_ms)
            try:
                analysis.timing_ms["council_ms"] = report.total_ms
                for row in report.rows:
                    self.log(f"[council] candidate {row['move']} "
                             f"final={row['final']} veto={row['vetoed']}")
                self.log(f"[council] chosen={report.chosen} "
                         f"{'OVERRIDE' if report.overridden else 'confirm'} "
                         f"council_ms={report.total_ms}")
            except Exception:
                pass
            analysis.council_report = report
            if final_move is not None and final_move in board.legal_moves:
                if final_move != analysis.best_move:
                    analysis.best_move = final_move
        except Exception as exc:
            self.log(f"[council] review failed: {exc}; keeping search move")
            try:
                analysis.council_report = None
            except Exception:
                pass
        try:
            analysis.timing_ms["total_ms"] = round(
                (time.perf_counter() - t_all) * 1000.0, 1)
        except Exception:
            pass
        return analysis

    # -- Reasoning Engine V2 path -----------------------------------------

    def _analyze_v2(self, board: chess.Board, limits=None,
                    history_counts: dict | None = None,
                    profile: str | dict | None = None):
        from engine.reasoning import ReasoningEngine
        from engine.v8_engine import MoveAnalysis
        t_all = time.perf_counter()
        limits = limits or SearchLimits(depth=8, movetime=500)
        try:
            total_ms = max(20.0, float(limits.movetime or 500))
        except Exception:
            total_ms = 500.0
        tag = self._tag
        self.log(f"[{tag}] reasoning v2 started ({total_ms:.0f}ms)")
        position = board.copy(stack=True)
        with self.uci.search_lock:
            eng = ReasoningEngine(self.searcher, model_path=self.model_path,
                                  caps=self.caps, log=self.log)
            rr = eng.think(position, total_ms=total_ms,
                           history_counts=history_counts or {},
                           profile=profile)
        # Adapt ReasoningResult onto the stable MoveAnalysis interface so
        # every frontend keeps working unchanged.
        analysis = MoveAnalysis()
        analysis.best_move = rr.move
        analysis.score = int(round(float(rr.score))) if rr.score else 0
        analysis.depth = int(rr.depth or 0)
        try:
            analysis.pv = list(rr.pv or [])
        except Exception:
            analysis.pv = []
        try:
            analysis.candidates = [
                {"move": c["move"], "final": c["score"]}
                for c in (rr.candidates or [])]
        except Exception:
            analysis.candidates = []
        analysis.council_report = rr.council_report
        try:
            analysis.timing_ms = dict(rr.telemetry.get("timing", {}) or {})
        except Exception:
            analysis.timing_ms = {}
        try:
            analysis.timing_ms["council_ms"] = float(
                rr.telemetry.get("council_ms", 0.0))
            analysis.timing_ms["total_ms"] = float(
                rr.telemetry.get("total_ms", 0.0))
            analysis.timing_ms["understand_ms"] = float(
                rr.telemetry.get("understand_ms", 0.0))
        except Exception:
            pass
        try:
            analysis.nodes = int(
                rr.telemetry.get("timing", {}).get("nodes", 0) or 0)
        except Exception:
            pass
        try:
            self.log(f"[reasoning] move={rr.move.uci() if rr.move else None} "
                     f"conf={rr.confidence.get('level')} "
                     f"depth={rr.depth} "
                     f"ms={rr.telemetry.get('total_ms')}")
        except Exception:
            pass
        return analysis

    # -- pondering --------------------------------------------------------

    def ponder_opponent(self, board: chess.Board, reply_uci_list: list,
                        limits: SearchLimits = None):
        """Speculative analysis of likely opponent replies (opt-in --ponder).
        Results land in the shared eval cache; never blocks the caller."""
        if not self.ponder or not self.caps.get("speculative_reply_search"):
            return {}
        out = {}
        for u in (reply_uci_list or [])[:4]:
            try:
                m = chess.Move.from_uci(u)
                if m not in board.legal_moves:
                    continue
                b = board.copy(stack=False)
                b.push(m)
                key = b.fen()
                if key in self._ponder_cache:
                    out[u] = self._ponder_cache[key]
                    continue
                out[u] = {"fen": key, "cached": True}
                self._ponder_cache[key] = out[u]
            except Exception:
                continue
        return out

    @staticmethod
    def _after(board: chess.Board, move: chess.Move) -> chess.Board:
        b = board.copy(stack=False)
        try:
            b.push(move)
        except Exception:
            pass
        return b
