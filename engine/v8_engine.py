"""V8Engine — the ONE unified chess-analysis API (§67-68).

    V8Engine
       ↑
       ├── Arena (LocalNNAdapter)
       ├── Web GUI (compute_ai_move / hints)
       └── Screen Auto Play

There is exactly one V8 pipeline implementation
(`move_guard.guarded_iterative_deepening` + searcher + v8_deep); this
module only WRAPS it with a stable interface, a heartbeat monitor
(§20/§72: THINKING vs STALLED), and progress reporting (§71).
No duplicated V8 logic lives here.

Usage:
    eng = V8Engine(searcher, model_path=..., log=...)
    analysis = eng.analyze(board, limits)   # -> MoveAnalysis
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class MoveAnalysis:
    best_move: object = None
    score: int = 0
    depth: int = 0
    nodes: int = 0
    nps: int = 0
    pv: list = field(default_factory=list)
    candidates: list = field(default_factory=list)  # v8 all_lines
    risks: dict = field(default_factory=dict)
    repetition_risk: bool = False
    stalled: bool = False
    veto_log: list = field(default_factory=list)
    timing_ms: dict = field(default_factory=dict)  # wall/budget/think


class SearchHeartbeat(threading.Thread):
    """Background progress monitor: distinguishes REAL THINKING
    (nodes/depth increasing) from HANG (no progress for too long).

    On stall it stops the searcher so a hung search can never burn the
    whole session; the pipeline then returns the best move found so far.
    """

    def __init__(self, searcher, log=print, poll_s: float = 0.2,
                 stall_timeout_s: float = 20.0):
        super().__init__(daemon=True, name="v8-heartbeat")
        self.searcher = searcher
        self.log = log
        self.poll_s = max(0.05, float(poll_s))
        self.stall_timeout_s = max(1.0, float(stall_timeout_s))
        self.stop_event = threading.Event()
        self.stalled = False
        self.last_nodes = 0
        self.last_progress_t = time.perf_counter()
        self.samples = 0

    def run(self):
        while not self.stop_event.is_set():
            time.sleep(self.poll_s)
            try:
                stats = getattr(self.searcher, "stats", None)
                nodes = int(getattr(stats, "nodes", 0)) if stats else 0
            except Exception:
                continue
            now = time.perf_counter()
            self.samples += 1
            if nodes != self.last_nodes:
                self.last_nodes = nodes
                self.last_progress_t = now
                continue
            stalled_for = now - self.last_progress_t
            if stalled_for >= self.stall_timeout_s and not self.stalled:
                self.stalled = True
                try:
                    self.log("[SEARCH] V8 SEARCH STALLED "
                             f"(no node progress for {stalled_for:.1f}s, "
                             f"nodes={nodes}) — stopping search, "
                             f"keeping best so far")
                except Exception:
                    pass
                try:
                    self.searcher.stop()
                except Exception:
                    pass

    def finish(self) -> bool:
        self.stop_event.set()
        return self.stalled


class V8Engine:
    """Single entry point for V8 (and any-model) analysis."""

    def __init__(self, searcher, model_path=None, log=print,
                 stall_timeout_s: float = 20.0):
        self.searcher = searcher
        self.model_path = model_path or getattr(searcher, "model_path", None)
        self.log = log
        self.stall_timeout_s = stall_timeout_s

    def analyze(self, board, limits, deadline=None, depth_cap=None,
                progress_cb=None):
        """Run the full pipeline with heartbeat. Never sleeps to 'think'.

        Returns MoveAnalysis. progress_cb(depth, nodes, nps, pv) is called
        from search info callbacks (for §71 progress display).
        """
        import chess as _ch
        from engine.deadline import Deadline
        from engine.move_guard import guarded_iterative_deepening

        t0 = time.perf_counter()
        if deadline is None:
            try:
                deadline = Deadline.from_movetime_ms(
                    getattr(limits, "movetime", None), default_s=0.9)
            except Exception:
                deadline = Deadline(0.9)

        position = board.copy(stack=True)
        try:
            ev = getattr(self.searcher, "evaluator", None)
            if ev is not None and hasattr(ev, "reset_nn_timers"):
                ev.reset_nn_timers()
        except Exception:
            pass
        hb = SearchHeartbeat(self.searcher, log=self.log,
                             stall_timeout_s=self.stall_timeout_s)
        hb.start()
        progress = {"depth": 0, "nodes": 0, "nps": 0, "pv": [],
                    "candidates": 0, "tt_hits": 0, "cutoffs": 0}

        def _on_info(depth, score, stats, pv):
            try:
                progress["depth"] = int(depth)
                progress["nodes"] = int(getattr(stats, "nodes", 0))
                progress["nps"] = int(stats.nps())
                progress["pv"] = list(pv or [])
                progress["tt_hits"] = int(getattr(stats, "tt_hits", 0))
                progress["cutoffs"] = int(getattr(stats, "cutoffs", 0))
                if progress_cb is not None:
                    progress_cb(dict(progress))
                else:
                    pv_s = " ".join(m.uci() for m in (pv or [])[:4])
                    self.log(f"[SEARCH] THINKING depth={depth} "
                             f"nodes={progress['nodes']} "
                             f"nps={progress['nps']} pv={pv_s}")
            except Exception as exc:
                # §88: progress must never die silently (else a stall
                # looks identical to thinking).
                try:
                    from engine.errors import report as _report
                    _report("v8_engine", "progress-callback", exc,
                            model=str(self.model_path),
                            action="continue-without-progress-line",
                            log=self.log)
                except Exception:
                    pass

        try:
            move, score, pv, veto_log = guarded_iterative_deepening(
                self.searcher, position, limits, on_info=_on_info,
                depth_cap=depth_cap, log=self.log,
                model_path=self.model_path, deadline=deadline)
        finally:
            stalled = hb.finish()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        stats = getattr(self.searcher, "stats", None)
        nodes = int(getattr(stats, "nodes", 0)) if stats else 0
        try:
            nps = int(stats.nps()) if stats else 0
        except Exception:
            nps = 0
        for line in veto_log:
            if line.startswith(("thinking:", "v8_thinking:")):
                # dual-read: new "thinking:" prefix, legacy "v8_thinking:".
                try:
                    for chunk in line.split(":", 1)[1].split(","):
                        if "=" in chunk:
                            k, v = chunk.strip().split("=", 1)
                            if k.strip() == "candidates":
                                progress["candidates"] = int(v.strip())
                except Exception:
                    pass
        # Full detail stashed by move_guard (real v8_deep output).
        candidates, risks, rep_risk = [], {}, False
        deep_ms, variations = 0.0, 0
        try:
            det = getattr(self.searcher, "last_v8stats", None) or {}
            candidates = list(det.get("all_lines", []) or [])
            risks = {"risk": det.get("risk"),
                     "rep_penalty": det.get("rep_penalty"),
                     "blunders_rejected": det.get("blunders_rejected")}
            rep_risk = bool(det.get("rep_penalty")) or \
                bool(det.get("rep_rejected"))
            deep_ms = float(det.get("search_time_ms", 0.0) or 0.0)
            variations = int(det.get("variations", 0) or 0)
        except Exception:
            pass
        # §13 telemetry: every number measured, stage by stage.
        setup_ms, search_ms, nn_ms, nn_calls = 0.0, 0.0, 0.0, 0
        tt_hits, eval_hits, cutoffs = 0, 0, 0
        try:
            lt = getattr(self.searcher, "last_timing", None) or {}
            setup_ms = float(lt.get("setup_ms", 0.0) or 0.0)
            search_ms = float(lt.get("search_ms", 0.0) or 0.0)
        except Exception:
            pass
        try:
            ev = getattr(self.searcher, "evaluator", None)
            if ev is not None and hasattr(ev, "nn_stats"):
                ns = ev.nn_stats()
                nn_ms, nn_calls = ns["nn_ms"], ns["nn_calls"]
        except Exception:
            pass
        try:
            tt_hits = int(getattr(stats, "tt_hits", 0)) if stats else 0
            cutoffs = int(getattr(stats, "cutoffs", 0)) if stats else 0
            eval_hits = int(getattr(self.searcher, "_eval_cache_hits", 0))
        except Exception:
            pass
        guard_ms = max(0.0, round(wall_ms - search_ms - deep_ms - setup_ms, 1))
        timing = {"wall": round(wall_ms, 1),
                  "budget": round(deadline.budget_s * 1000.0, 1),
                  "setup": round(setup_ms, 1), "search": round(search_ms, 1),
                  "nn": round(nn_ms, 1), "nn_calls": nn_calls,
                  "deep": round(deep_ms, 1), "variations": variations,
                  "guard": guard_ms, "tt_hits": tt_hits,
                  "eval_hits": eval_hits, "cutoffs": cutoffs}
        try:
            self.log(f"[V8 TIMING] total={timing['wall']} "
                     f"search={timing['search']} NN={timing['nn']} "
                     f"deep={timing['deep']} guard={timing['guard']} "
                     f"cache=tt{tt_hits}/ev{eval_hits} "
                     f"cutoffs={cutoffs} validation=ok")
        except Exception:
            pass
        return MoveAnalysis(
            best_move=move, score=int(score or 0),
            depth=int(progress.get("depth") or getattr(limits, "depth", 0) or 0),
            nodes=nodes, nps=nps, pv=list(pv or []),
            candidates=candidates, risks=risks,
            repetition_risk=rep_risk, stalled=bool(stalled),
            veto_log=list(veto_log), timing_ms=timing)
