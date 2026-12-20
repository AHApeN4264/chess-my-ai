"""High-level tournament manager: single match, auto benchmark, pause/resume.

This is the object the web server talks to. It owns the currently running
:class:`arena.benchmark.MatchRunner` (if any), a background thread for the
"auto benchmark" progression over a size-ordered model list, and the
pause / resume / stop controls.

Auto benchmark (task §20, §43): start the baseline model against the smallest
opponent, and when that match finishes, automatically start the next larger
opponent — but ONLY if the next model is actually READY (real health check).
It never fabricates a result and it stops honestly if an opponent isn't ready.
"""

from __future__ import annotations

import threading
import time
import traceback

from arena.model import ModelStatus
from arena.benchmark import MatchRunner, MatchConfig
from arena.store import ArenaStore


# Rough size ordering (in millions of params) for external models, used by the
# auto-benchmark ladder. Local .pt models are sorted by their real param count.
def _size_key(info: dict) -> float:
    p = info.get("parameters")
    if p:
        return float(p) / 1e6
    label = (info.get("size_label") or "").strip()
    try:
        if label.endswith("B"):
            return float(label[:-1]) * 1000
        if label.endswith("M"):
            return float(label.rstrip("M~"))
    except Exception:
        pass
    return 1e18  # unknown -> sort last


class TournamentManager:
    def __init__(self, store: ArenaStore = None):
        self._store = store
        self._lock = threading.Lock()
        self.runner: MatchRunner = None
        self.thread: threading.Thread = None
        self.auto_thread: threading.Thread = None
        self.series_id = None
        self._auto_state = {}
        self._auto_stop = None

    @property
    def store(self):
        # Lazy: do not touch the DB until a match actually starts.
        if self._store is None:
            self._store = ArenaStore()
        return self._store
    # ---- single match ------------------------------------------------------

    def start_match(self, model_a, model_b, cfg: MatchConfig,
                    workers="AUTO", parallel: bool = True) -> dict:
        with self._lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("a match is already running")
            # Parallel Worker Pool (spec §17-19). Sequential only on demand.
            if parallel:
                from arena.benchmark import ParallelMatchRunner
                self.runner = ParallelMatchRunner(
                    model_a, model_b, cfg, store=self.store, workers=workers)
            else:
                self.runner = MatchRunner(model_a, model_b, cfg, store=self.store)
            self.series_id = self.runner.series_id
            self.thread = threading.Thread(target=self._run_runner,
                                           args=(self.runner,), daemon=True,
                                           name="arena-match")
            self.thread.start()
        return self.status()

    def _run_runner(self, runner: MatchRunner):
        try:
            runner.run()
        except Exception:
            traceback.print_exc()
            runner.status = "error"

    # ---- auto benchmark ----------------------------------------------------

    def start_auto(self, baseline, opponents, cfg: MatchConfig,
                   prepare: bool = True) -> dict:
        """Run baseline vs opponents from smallest to largest, automatically,
        starting the next match as soon as the previous one finishes."""
        with self._lock:
            if self.auto_thread and self.auto_thread.is_alive():
                raise RuntimeError("auto benchmark already running")
            self._auto_stop = threading.Event()
            self.auto_thread = threading.Thread(
                target=self._run_auto, args=(baseline, opponents, cfg, prepare),
                daemon=True, name="arena-auto")
            self.auto_thread.start()
        return {"status": "auto_started", "prepare": prepare,
                "opponents": [getattr(o, "model_id", "?") for o in opponents],
                "full_progress": self.full_progress()}

    def _auto_stage(self, stage: str, model_id: str):
        with self._lock:
            self._auto_state.update({"stage": stage, "model": model_id,
                                     "updated_at": time.time()})
    def full_progress(self) -> dict:
        return dict(getattr(self, "_auto_state", {}))
    def _prepare_model(self, model):
        # Download (HF only, if needed) -> load -> health check.
        # Returns (ok, detail). Never substitutes another model on failure.
        mid = getattr(model, "model_id", "?")
        try:
            if getattr(model, "provider", "") == "huggingface" \
                    and not model.downloaded():
                self._auto_stage(f"Downloading {mid}", mid)
                model.download()
            self._auto_stage(f"Loading {mid}", mid)
            if not getattr(model, "ready", False):
                model.load()
            self._auto_stage(f"Health check {mid}", mid)
            from arena.health import run_health_check
            report = run_health_check(model)
            if not report.get("ready"):
                return False, (report.get("stage") or "health check failed")
            return True, "ready"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _run_auto(self, baseline, opponents, cfg, prepare=True):
        ok, detail = self._prepare_model(baseline)
        if not ok:
            print(f"[TOURNAMENT] baseline not ready: {detail}", flush=True)
            self._auto_stage(f"Baseline NOT READY: {detail}",
                             getattr(baseline, "model_id", "?"))
            return
        for opp in opponents:
            if getattr(self, "_auto_stop", None) and self._auto_stop.is_set():
                break
            mid = getattr(opp, "model_id", "?")
            if prepare:
                ok, detail = self._prepare_model(opp)
                if not ok:
                    # Honest skip: never substitute; record the reason.
                    print(f"[TOURNAMENT] opponent {mid} not ready ({detail}), "
                          f"SKIPPING", flush=True)
                    with self._lock:
                        self._auto_state.setdefault("skipped", []).append(
                            {mid: detail})
                    try:
                        opp.unload()
                    except Exception:
                        pass
                    continue
            print(f"[TOURNAMENT] AUTO: {getattr(baseline,'name','?')} vs "
                  f"{getattr(opp,'name','?')}", flush=True)
            self._auto_stage(f"Tournament {mid}", mid)
            from arena.benchmark import ParallelMatchRunner as _PMR
            runner = _PMR(baseline, opp, cfg, store=self.store,
                          workers="AUTO")
            with self._lock:
                self.runner = runner
                self.series_id = runner.series_id
            runner.run()
            # Free memory before the next model (task section 23).
            self._auto_stage(f"Unloading {mid}", mid)
            try:
                if getattr(opp, "provider", "") != "local_nn":
                    opp.unload()
            except Exception:
                pass
        self._auto_stage("Auto benchmark finished", "")

    # ---- controls ----------------------------------------------------------

    def pause(self) -> dict:
        if self.runner:
            self.runner.pause()
        return self.status()

    def resume(self) -> dict:
        if self.runner:
            self.runner.resume()
        return self.status()

    def stop(self) -> dict:
        if self.runner:
            self.runner.stop()
        return self.status()

    # ---- status ------------------------------------------------------------

    def live(self) -> dict:
        """Live arena statistics (spec §22-23)."""
        r = self.runner
        if r is None:
            return {"running": False, "total_games": 0, "finished": 0}
        if hasattr(r, "live_stats"):
            try:
                d = r.live_stats()
                d["status"] = getattr(r, "status", "?")
                return d
            except Exception:
                pass
        s = self.status()
        return {
            "total_games": s.get("target", 0),
            "running": 1 if s.get("running") else 0,
            "finished": s.get("games_done", 0),
            "queued": max(0, s.get("target", 0) - s.get("games_done", 0)),
            "wins": s.get("wins", 0), "losses": s.get("losses", 0),
            "draws": s.get("draws", 0), "errors": s.get("errors", 0),
            "games_per_sec": s.get("games_per_sec", 0.0),
            "moves_per_sec": s.get("moves_per_sec", 0.0),
            "status": s.get("status"),
        }

    def status(self) -> dict:
        if self.runner is None:
            return {"running": False, "status": "idle",
                    "full_progress": self.full_progress()}
        r = self.runner
        # §17 authority: prefer runner-provided started/finished/elapsed.
        started = getattr(r, "wall_start_time", None)
        finished = getattr(r, "wall_end_time", None)
        elapsed = self._live_wall()
        tstate = ("FINISHED" if getattr(r, "status", "") in (
            "finished", "stopped", "error") else "RUNNING")
        try:
            if hasattr(r, "_timer_authority"):
                auth = r._timer_authority()
                started = auth.get("started_at", started)
                finished = auth.get("finished_at", finished)
                elapsed = auth.get("elapsed_s", elapsed)
                tstate = auth.get("timer_state", tstate)
        except Exception:
            pass
        return {
            "running": self.runner.thread_alive() if hasattr(self.runner, "thread_alive") else True,
            "series_id": self.runner.series_id,
            "model_a": getattr(self.runner.a, "name", "?"),
            "model_b": getattr(self.runner.b, "name", "?"),
            "status": self.runner.status,
            "paused": self.runner.is_paused(),
            "stopped": self.runner.is_stopped(),
            "games_done": self.runner.games_done,
            "target": self.runner.cfg.games,
            "wins": self.runner.wins,
            "losses": self.runner.losses,
            "draws": self.runner.draws,
            "invalid": self.runner.invalid,
            "errors": self.runner.errors,
            "max_plies_games": self.runner.max_plies_games,
            "moves_total": self.runner.moves_total,
            "current_game": self.runner.current_game,
            "current_move": self.runner.current_move,
            "current_fen": self.runner.current_fen,
            "current_white": self.runner.current_white,
            "current_black": self.runner.current_black,
            "current_last_move": self.runner.current_last_move,
            "wall_time": self._live_wall(),
            "compute_time": round(self.runner.compute_time, 2),
            "avg_game_time": (round(self.runner.compute_time / max(1, self.runner.games_done), 3)
                              if self.runner.games_done else 0.0),
            # Wall-clock anchors (§12-15): backend match start (epoch sec +
            # human-readable). Frontend computes elapsed = now - start.
            "tournament_start_time": getattr(self.runner, "wall_start_time", None),
            "match_start_time": getattr(self.runner, "wall_start_time", None),
            "tournament_start_iso": getattr(self.runner, "tournament_start_iso", None),
            # §16-18 backend timer authority (frozen after finish).
            "started_at": started,
            "finished_at": finished,
            "elapsed_s": elapsed,
            "timer_state": tstate,
            "threshold": self.runner.cfg.threshold,
            "min_games": self.runner.cfg.min_games,
            "allow_fallback": self.runner.cfg.allow_fallback,
            "win_rate": self._win_rate(),
            "games_per_sec": self._rate("games"),
            "moves_per_sec": self._rate("moves"),
        }

    def _live_wall(self) -> float:
        r = self.runner
        if r is None:
            return 0.0
        if r.wall_start is None:
            return r.wall_time or 0.0
        if r.status in ("finished", "stopped", "error") and r.wall_time:
            return r.wall_time
        return round(time.perf_counter() - r.wall_start, 2)

    def _win_rate(self) -> float:
        r = self.runner
        if r is None:
            return 0.0
        valid = r.wins + r.losses + r.draws
        return round(r.wins / valid, 4) if valid else 0.0

    def _rate(self, what: str) -> float:
        r = self.runner
        if r is None:
            return 0.0
        wall = self._live_wall()
        if not wall:
            return 0.0
        if what == "games":
            return round(r.games_done / wall, 2)
        return round(r.moves_total / wall, 1)


def build_ladder(models: list) -> list:
    # Order ModelInfo dicts from smallest to largest (task 20).
    # Local nets use their real param count; external models use size_label.
    # Unknown sizes sort last but are NEVER dropped.
    return sorted(models, key=_size_key)

# Singleton for the web server.
_MANAGER = TournamentManager()


def get_tournament_manager() -> TournamentManager:
    return _MANAGER
