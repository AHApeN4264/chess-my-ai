"""The honest benchmark/tournament engine.

A "match" plays N games between model A and model B, colour-swapped. Every
game is played by BOTH models using their OWN inference. There are NO
substitute moves:

  * if a model cannot produce a legal move (error, illegal answer, timeout)
    the game is immediately terminated and classified INVALID or ERROR —
    it is NOT scored as a win for the other side and it does NOT count in
    the win rate denominator;
  * if a game exceeds the ply limit it is terminated and classified
    MAX_PLIES / MAX_LENGTH (official result stays DRAW, tracked separately
    with max_length_game=true; adjudicated classification is stored
    separately and NEVER replaces the official result);
  * repetition / threefold / fivefold / 50-move NEVER terminate a
    benchmark game: the game CONTINUES to checkmate, stalemate,
    insufficient material, seventyfive-move safety or MAX_BENCHMARK_PLIES.
    Repetitions are recorded as diagnostic events + escalating penalty
    (standard_result records what standard rules WOULD have said).
    Human GUI games keep standard chess rules.

Timing is reported separately (task §29):
    wall_time       — real clock time of the whole match
                      (tournament_end - tournament_start, wall clock)
    compute_time    — sum of per-game wall times (parallel games stack,
                      so compute_time >= wall_time under parallelism)
    avg_game_time   — compute_time / games
    avg_inference   — mean per-move inference time (all sides)
    games/sec, moves/sec, positions/sec

    Wall-clock anchor: wall_start_time (time.time() epoch, e.g.
    2026-09-15 23:52:10) is recorded at match start and exposed in
    every snapshot so a frontend that (re)connects later computes
    elapsed = now - wall_start_time instead of restarting at 00:00.

Pause/resume (task §26): state is snapshotted to the store after every game
so a long tournament can be resumed after a restart.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict

import chess

from arena.model import ModelError, IllegalMoveError, ModelStatus
try:
    from training.version_policy import (
        PROMOTION_WIN_RATE_THRESHOLD as _PROMOTION_THRESHOLD,
        STAGES as _VP_STAGES,
    )
except Exception:  # pragma: no cover - importable in tests without torch
    _PROMOTION_THRESHOLD = 0.70
    _VP_STAGES = {"A": 100, "B": 250, "C": 500, "FINAL": 1000}
from arena.store import (
    ArenaStore, RESULT_WIN, RESULT_LOSS, RESULT_DRAW, RESULT_INVALID,
    RESULT_ERROR,
)
from engine.repetition_manager import (
    BENCHMARK_RULES,
    GameRepetitionTracker,
    benchmark_terminal,
    standard_terminal,
)

# Explicit benchmark ply cap (§8). Reaching it is recorded as
# result=MAX_LENGTH / DRAW with max_length_game=true — never masked as
# a win. Adjudication is stored separately (adjudicated_* fields).
MAX_BENCHMARK_PLIES = 300


def _draw_reason(termination: str) -> str:
    """Draw taxonomy for draw diagnosis (§9, §67-68)."""
    t = str(termination or "").upper()
    if t in ("STALEMATE", "INSUFFICIENT_MATERIAL", "SEVENTYFIVE_MOVE",
             "MAX_PLIES", "MAX_LENGTH", "CHECKMATE", "MODEL_ERROR"):
        return "MAX_LENGTH" if t in ("MAX_PLIES", "MAX_LENGTH") else t
    return "OTHER" if t else "OTHER"


def classify_benchmark_end(board: chess.Board, tracker: GameRepetitionTracker,
                           max_plies: int, a_is_white: bool):
    """Benchmark result taxonomy (§30), shared by every game loop.

    CHECKMATE -> WIN/LOSS, STALEMATE/INSUFFICIENT/SEVENTYFIVE -> draw
    with the real terminal name, ply limit -> MAX_LENGTH draw tag
    (official result DRAW + max_length_game=true, never a win).
    THREEFOLD/FIVEFOLD/FIFTY never terminate: the game CONTINUES and
    repetitions are counted as events (tracker.summary()).
    standard_result records what standard rules WOULD have said (§29).
    Draw taxonomy for draw diagnosis: STALEMATE / INSUFFICIENT_MATERIAL /
    SEVENTYFIVE_MOVE / MAX_LENGTH / OTHER.
    """
    ev = tracker.summary()
    std = standard_terminal(board)
    term = benchmark_terminal(board)
    if term == "CHECKMATE":
        outcome = board.outcome()
        a_won = (outcome.winner == chess.WHITE) == a_is_white
        return (RESULT_WIN if a_won else RESULT_LOSS,
                "model_a won" if a_won else "model_b won",
                "white" if outcome.winner == chess.WHITE else "black",
                "CHECKMATE", False, ev,
                std or "CHECKMATE")
    if term in ("STALEMATE", "INSUFFICIENT_MATERIAL", "SEVENTYFIVE_MOVE"):
        return (RESULT_DRAW, term.lower(), "", term, False, ev,
                std or term)
    return (RESULT_DRAW, f"terminated by move limit ({max_plies})", "",
            "MAX_PLIES", True, ev, std or "MAX_PLIES_OR_OPEN")

# A balanced set of start positions (built by playing real moves).
_START_LINES = [
    [],
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
]


def build_starts():
    out = []
    for line in _START_LINES:
        b = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                break
            b.push(mv)
        out.append(b.fen())
    return out


DEFAULT_STARTS = build_starts()


@dataclass
class MatchConfig:
    games: int = 100
    max_plies: int = 300
    # Version-promotion default comes from training/version_policy.py (the ONE
    # source of truth). Adjudication/conversion thresholds elsewhere stay
    # untouched.
    threshold: float = _PROMOTION_THRESHOLD
    min_games: int = 100
    allow_fallback: bool = False          # official default: OFF
    stderr: bool = False
    seed: int = 20260914
    # per-side inference controls (adapter-specific)
    movetime_ms: int = 200
    depth: int = 8


@dataclass
class GameResult:
    number: int
    white_model: str
    black_model: str
    initial_fen: str
    result: str                 # WIN / LOSS / DRAW / INVALID / ERROR
    result_detail: str = ""
    winner_color: str = ""
    moves_uci: list = field(default_factory=list)
    num_moves: int = 0
    inference_time_ms: float = 0.0
    errors: int = 0
    termination: str = ""
    duration_sec: float = 0.0
    max_plies: bool = False
    max_length_game: bool = False  # §8: ply limit reached, official DRAW
    # Draw taxonomy for draw diagnosis (§9): one of CHECKMATE /
    # STALEMATE / INSUFFICIENT_MATERIAL / SEVENTYFIVE_MOVE /
    # MAX_LENGTH / MODEL_ERROR / OTHER.
    draw_reason: str = ""
    # Repetition-family diagnostics (§4, §28). Draws are never
    # reclassified: these count EVENTS while the game continues.
    repetition_events: int = 0
    threefold_events: int = 0
    fivefold_events: int = 0
    cycle_events: int = 0
    shuffle_events: int = 0
    # What standard chess rules WOULD have said (§29 transparency).
    standard_result: str = ""
    # Per-move telemetry (§28, §102): one record per ply —
    # {mover, uci, score_stm, depth, nodes, nps}. score_stm is the
    # mover's own search score (already computed, zero extra cost).
    plies: list = field(default_factory=list)


class MatchRunner:
    """Runs one match between two adapters. Thread-safe, resumable."""

    def __init__(self, model_a, model_b, cfg: MatchConfig,
                 store: ArenaStore = None, series_id: str = None,
                 progress_cb=None, log_cb=None):
        self.a = model_a
        self.b = model_b
        self.cfg = cfg
        self.store = store or ArenaStore()
        self.series_id = series_id or f"match_{int(time.time()*1000)}"
        self.progress_cb = progress_cb
        self.log_cb = log_cb or (lambda m: print(m, flush=True))
        self.starts = DEFAULT_STARTS

        self._stop = threading.Event()
        self._pause = threading.Event()
        self._lock = threading.Lock()

        # running tallies (from model A's perspective)
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.invalid = 0
        self.errors = 0
        self.max_plies_games = 0
        # repetition-family event totals (§4, §28)
        self.repetition_events = 0
        self.threefold_events = 0
        self.fivefold_events = 0
        self.cycle_events = 0
        self.shuffle_events = 0
        self.games_done = 0
        self.moves_total = 0
        self.inference_ms_total = 0.0
        self.inference_count = 0
        self.compute_time = 0.0
        self.wall_start = None
        self.wall_start_time = None  # epoch seconds (time.time) for reconnect
        self.wall_time = 0.0
        # §17 backend timer authority: started_at/finished_at/elapsed_s.
        # After finish: elapsed_s = finished_at - started_at (never now-start).
        self.wall_end_time = None  # epoch seconds, set once on finish/stop
        self.tournament_start_iso = None  # human-readable UTC wall start

        self.current_game = 0
        self.current_move = 0
        self.current_fen = ""
        self.current_white = ""
        self.current_black = ""
        self.current_last_move = ""
        self.status = "idle"
        self.error_detail = ""
        # Per-game records retained in memory for post-match diagnosis
        # (draw taxonomy, conversion stats, hard mining). Additive only.
        self.game_records: list = []

    # ---- control -----------------------------------------------------------

    def stop(self):
        self._stop.set()
        self._pause.clear()

    def pause(self):
        self._pause.set()
        self.status = "paused"

    def resume(self):
        self._pause.clear()
        self.status = "running"

    def is_paused(self) -> bool:
        return self._pause.is_set()

    def is_stopped(self) -> bool:
        return self._stop.is_set()

    # ---- helpers -----------------------------------------------------------

    def _name(self, adapter):
        return getattr(adapter, "name", getattr(adapter, "model_id", "?"))

    def _apply_move_limits(self, adapter):
        """Give each side a bounded, equal thinking budget."""
        if hasattr(adapter, "set_limits"):
            try:
                adapter.set_limits(depth=self.cfg.depth,
                                   movetime=self.cfg.movetime_ms)
            except Exception:
                pass

    def _snapshot(self) -> dict:
        snap = {
            "series_id": self.series_id,
            "status": self.status,
            "model_a": {"id": self.a.model_id, "name": self._name(self.a)},
            "model_b": {"id": self.b.model_id, "name": self._name(self.b)},
            "target": self.cfg.games,
            "games_done": self.games_done,
            "wins": self.wins, "losses": self.losses, "draws": self.draws,
            "invalid": self.invalid, "errors": self.errors,
            "max_plies_games": self.max_plies_games,
            "max_length_games": self.max_plies_games,
            "repetition_events": self.repetition_events,
            "threefold_events": self.threefold_events,
            "fivefold_events": self.fivefold_events,
            "cycle_events": self.cycle_events,
            "shuffle_events": self.shuffle_events,
            "moves_total": self.moves_total,
            "current_game": self.current_game,
            "current_move": self.current_move,
            "current_fen": self.current_fen,
            "current_white": self.current_white,
            "current_black": self.current_black,
            "current_last_move": self.current_last_move,
            # Timer anchors (§12-15): wall_start_time is the backend match
            # start (epoch sec). Frontend MUST compute
            # elapsed = now - wall_start_time on (re)connect.
            "tournament_start_time": self.wall_start_time,
            "match_start_time": self.wall_start_time,
            "tournament_start_iso": self.tournament_start_iso,
            "wall_time": self._live_wall(),
            "compute_time": round(self.compute_time, 2),
            "avg_game_time": (round(self.compute_time / max(1, self.games_done), 3)
                              if self.games_done else 0.0),
            "avg_inference_time": (round(self.inference_ms_total / max(1, self.inference_count), 1)
                                   if self.inference_count else 0.0),
            "threshold": self.cfg.threshold,
            "min_games": self.cfg.min_games,
            "allow_fallback": self.cfg.allow_fallback,
            "config": asdict(self.cfg),
        }
        try:
            snap.update(self._timer_authority())
            # §16-19: every termination type freezes the clock.
            # started_at/finished_at/elapsed_s are the authority; wall_time
            # stays as legacy alias of the frozen elapsed.
        except Exception:
            pass
        return snap

    def _live_wall(self) -> float:
        """Live wall-clock since match start (backend anchor for the UI).

        Finished/stopped matches report the final wall_time; running ones
        report now - wall_start. Frontend computes elapsed = now -
        wall_start_time on (re)connect and never restarts at 00:00.
        After finish elapsed_s = finished_at - started_at (frozen).
        """
        if self.wall_start is None:
            return float(self.wall_time or 0.0)
        if self.status in ("finished", "stopped", "error",
                           "paused") and self.wall_time:
            # paused also freezes the visible clock (resume continues from
            # the frozen base via wall_time offset below).
            if self.status == "paused":
                return float(self.wall_time)
            return float(self.wall_time)
        if self.status == "paused" and self.wall_time:
            return float(self.wall_time)
        return round(time.perf_counter() - self.wall_start, 2)

    def _timer_authority(self) -> dict:
        """§17: started_at / finished_at / elapsed_s (frozen after finish)."""
        started = self.wall_start_time
        finished = getattr(self, "wall_end_time", None)
        if self.status in ("finished", "stopped", "error") and finished:
            try:
                elapsed = round(float(finished) - float(started or finished), 2)
            except Exception:
                elapsed = float(self.wall_time or 0.0)
        else:
            elapsed = self._live_wall()
            finished = None
        return {"started_at": started, "finished_at": finished,
                "elapsed_s": round(float(elapsed or 0.0), 2),
                "timer_state": ("FINISHED" if self.status in (
                    "finished", "stopped", "error") else "RUNNING")}

    def _persist(self):
        try:
            self.store.save_tournament(self.series_id, self._snapshot())
        except Exception:
            pass

    def _emit_progress(self):
        if self.progress_cb:
            try:
                self.progress_cb(self._snapshot())
            except Exception:
                pass

    # ---- the game ----------------------------------------------------------

    def play_game(self, number: int, start_fen: str, a_is_white: bool) -> GameResult:
        board = chess.Board(start_fen)
        white = self.a if a_is_white else self.b
        black = self.b if a_is_white else self.a
        moves_uci = []
        errors = 0
        infer_ms = 0.0
        # Benchmark rules: repetitions are events, not terminals (§37).
        rep = GameRepetitionTracker()
        g = GameResult(
            number=number,
            white_model=self._name(white),
            black_model=self._name(black),
            initial_fen=start_fen,
            result=RESULT_DRAW,
        )
        self._apply_move_limits(white)
        self._apply_move_limits(black)

        with self._lock:
            self.current_game = number
            self.current_white = g.white_model
            self.current_black = g.black_model
            self.current_fen = start_fen

        t0 = time.perf_counter()
        for ply in range(self.cfg.max_plies):
            if self._stop.is_set():
                g.result = RESULT_INVALID
                g.result_detail = "stopped"
                g.moves_uci = moves_uci
                g.num_moves = len(moves_uci)
                g.duration_sec = round(time.perf_counter() - t0, 3)
                return g
            # pause support
            while self._pause.is_set() and not self._stop.is_set():
                time.sleep(0.05)
            if benchmark_terminal(board) is not None:
                break

            side = white if board.turn == chess.WHITE else black
            side_name = self._name(side)
            with self._lock:
                self.current_move = board.fullmove_number
                self.current_fen = board.fen()

            mt0 = time.perf_counter()
            try:
                move = side.predict_move(board)
            except (IllegalMoveError, ModelError) as exc:
                # A model failed. The game is INVALID/ERROR — never scored as
                # a win for the opponent, and never replaced by a fallback.
                errors += 1
                g.result = RESULT_ERROR
                g.result_detail = f"{side_name}: {type(exc).__name__}: {getattr(exc, 'reason', str(exc))}"
                g.termination = "MODEL_ERROR"
                g.errors = errors
                g.moves_uci = moves_uci
                g.num_moves = len(moves_uci)
                g.inference_time_ms = round(infer_ms, 1)
                g.duration_sec = round(time.perf_counter() - t0, 3)
                self.log_cb(f"[GAME] game #{number} ERROR at move "
                            f"{board.fullmove_number} — {g.result_detail}")
                return g
            except Exception as exc:  # unexpected — still no substitution
                errors += 1
                g.result = RESULT_ERROR
                g.result_detail = f"{side_name}: {type(exc).__name__}: {exc}"
                g.termination = "MODEL_ERROR"
                g.errors = errors
                g.moves_uci = moves_uci
                g.num_moves = len(moves_uci)
                g.inference_time_ms = round(infer_ms, 1)
                g.duration_sec = round(time.perf_counter() - t0, 3)
                traceback.print_exc()
                self.log_cb(f"[GAME] game #{number} ERROR — {g.result_detail}")
                return g
            infer_ms += (time.perf_counter() - mt0) * 1000.0

            if move not in board.legal_moves:
                errors += 1
                g.result = RESULT_ERROR
                g.result_detail = f"{side_name}: illegal move {move}"
                g.termination = "MODEL_ERROR"
                g.errors = errors
                g.moves_uci = moves_uci
                g.num_moves = len(moves_uci)
                g.inference_time_ms = round(infer_ms, 1)
                g.duration_sec = round(time.perf_counter() - t0, 3)
                return g

            board.push(move)
            moves_uci.append(move.uci())
            rep.observe(board, move, ply=len(moves_uci))
            # Per-move evals (§28, §102): mover's own search score.
            try:
                _la = dict(getattr(side, "last_analysis", None) or {})
                if _la:
                    g.plies.append({
                        "mover": ("white" if len(moves_uci) % 2 == 1
                                  else "black"),
                        "uci": move.uci(),
                        "score_stm": int(_la.get("score", 0) or 0),
                        "depth": int(_la.get("depth", 0) or 0),
                        "nodes": int(_la.get("nodes", 0) or 0),
                        "nps": int(_la.get("nps", 0) or 0),
                    })
            except Exception:
                pass
            with self._lock:
                self.current_last_move = move.uci()

        # ---- game over: classify (benchmark taxonomy, §30) ---------------
        g.moves_uci = moves_uci
        g.num_moves = len(moves_uci)
        g.inference_time_ms = round(infer_ms, 1)
        g.duration_sec = round(time.perf_counter() - t0, 3)

        (g.result, g.result_detail, g.winner_color, g.termination,
         g.max_plies, ev, g.standard_result) = classify_benchmark_end(
            board, rep, self.cfg.max_plies, a_is_white)
        g.max_length_game = bool(g.max_plies)
        g.draw_reason = _draw_reason(g.termination)
        g.repetition_events = ev["repetition_events"]
        g.threefold_events = ev["threefold_events"]
        g.fivefold_events = ev["fivefold_events"]
        g.cycle_events = ev["cycle_events"]
        g.shuffle_events = ev["shuffle_events"]
        return g

    # ---- whole match -------------------------------------------------------

    def run(self) -> dict:
        self.status = "running"
        self.wall_start = time.perf_counter()
        self.wall_start_time = time.time()
        try:
            import datetime as _dt
            self.tournament_start_iso = _dt.datetime.fromtimestamp(
                self.wall_start_time).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            self.tournament_start_iso = None
        self.log_cb(f"[TOURNAMENT] {self._name(self.a)} vs {self._name(self.b)} "
                    f"| {self.cfg.games} games | fallback="
                    f"{'ON' if self.cfg.allow_fallback else 'OFF'}")
        self._persist()

        for number in range(1, self.cfg.games + 1):
            if self._stop.is_set():
                break
            while self._pause.is_set() and not self._stop.is_set():
                time.sleep(0.05)
            start_fen = self.starts[(number - 1) // 2 % len(self.starts)]
            a_is_white = (number % 2 == 1)
            gr = self.play_game(number, start_fen, a_is_white)

            with self._lock:
                self.games_done += 1
                self.moves_total += gr.num_moves
                self.compute_time += gr.duration_sec
                if gr.inference_time_ms:
                    self.inference_ms_total += gr.inference_time_ms
                    self.inference_count += 1
                if gr.result == RESULT_WIN:
                    self.wins += 1
                elif gr.result == RESULT_LOSS:
                    self.losses += 1
                elif gr.result == RESULT_DRAW:
                    if getattr(gr, "max_plies", False):
                        self.max_plies_games += 1
                    self.draws += 1
                elif gr.result == RESULT_INVALID:
                    self.invalid += 1
                elif gr.result == RESULT_ERROR:
                    self.errors += 1
                self.repetition_events += int(getattr(
                    gr, "repetition_events", 0))
                self.threefold_events += int(getattr(
                    gr, "threefold_events", 0))
                self.fivefold_events += int(getattr(
                    gr, "fivefold_events", 0))
                self.cycle_events += int(getattr(gr, "cycle_events", 0))
                self.shuffle_events += int(getattr(gr, "shuffle_events", 0))

            # retain lightweight per-game record for diagnosis
            try:
                self.game_records.append({
                    "number": number,
                    "white_model": gr.white_model,
                    "black_model": gr.black_model,
                    "initial_fen": gr.initial_fen,
                    "current_fen": "",
                    "moves_uci": list(gr.moves_uci),
                    "result": gr.result,
                    "result_detail": gr.result_detail,
                    "termination": getattr(gr, "termination", ""),
                    "draw_reason": getattr(gr, "draw_reason", ""),
                    "max_plies": bool(getattr(gr, "max_plies", False)),
                    "max_length_game": bool(getattr(
                        gr, "max_length_game", False)),
                    "repetition_events": int(getattr(
                        gr, "repetition_events", 0)),
                    "threefold_events": int(getattr(
                        gr, "threefold_events", 0)),
                    "fivefold_events": int(getattr(
                        gr, "fivefold_events", 0)),
                    "cycle_events": int(getattr(gr, "cycle_events", 0)),
                    "shuffle_events": int(getattr(gr, "shuffle_events", 0)),
                    "standard_result": getattr(gr, "standard_result", ""),
                    "errors": gr.errors,
                    "plies": list(getattr(gr, "plies", None) or []),
                })
            except Exception:
                pass

            # record the game
            try:
                self.store.record_game(
                    series_id=self.series_id, game_number=number,
                    white_model=gr.white_model, black_model=gr.black_model,
                    initial_fen=gr.initial_fen, moves_uci=gr.moves_uci,
                    result=gr.result, result_detail=gr.result_detail,
                    num_moves=gr.num_moves,
                    inference_time_ms=gr.inference_time_ms,
                    errors=gr.errors,
                    events={
                        "repetition_events": int(getattr(
                            gr, "repetition_events", 0)),
                        "threefold_events": int(getattr(
                            gr, "threefold_events", 0)),
                        "fivefold_events": int(getattr(
                            gr, "fivefold_events", 0)),
                        "cycle_events": int(getattr(gr, "cycle_events", 0)),
                        "shuffle_events": int(getattr(
                            gr, "shuffle_events", 0)),
                        "standard_result": getattr(
                            gr, "standard_result", ""),
                        "termination": getattr(gr, "termination", ""),
                    },
                    plies=list(getattr(gr, "plies", None) or []))
            except Exception:
                traceback.print_exc()

            self._persist()
            self._emit_progress()

        self.wall_time = round(time.perf_counter() - self.wall_start, 2)
        try:
            self.wall_end_time = time.time()
        except Exception:
            self.wall_end_time = None
        if self._stop.is_set():
            self.status = "stopped"
        else:
            self.status = "finished"

        # Final aggregate + Elo (only valid games count).
        summary = self.store.record_match(
            self.a.model_id, self.b.model_id,
            wins=self.wins, losses=self.losses, draws=self.draws,
            invalid=self.invalid, errors=self.errors,
            series_id=self.series_id,
            name_a=self._name(self.a), name_b=self._name(self.b),
            wall_time=self.wall_time,
            compute_time=round(self.compute_time, 2),
            avg_game_time=round(self.compute_time / max(1, self.games_done), 3),
            avg_inference_time=round(
                self.inference_ms_total / max(1, self.inference_count), 1),
            moves=self.moves_total,
            threshold=self.cfg.threshold, min_games=self.cfg.min_games,
            extra={"max_plies_games": self.max_plies_games,
                   "max_length_games": self.max_plies_games,
                   "repetition_events": self.repetition_events,
                   "threefold_events": self.threefold_events,
                   "fivefold_events": self.fivefold_events,
                   "cycle_events": self.cycle_events,
                   "shuffle_events": self.shuffle_events,
                   "allow_fallback": self.cfg.allow_fallback,
                   "config": asdict(self.cfg)},
        )
        self._persist()
        self._emit_progress()
        self.log_cb(f"[TOURNAMENT] finished: {self.wins}W/{self.losses}L/"
                    f"{self.draws}D invalid={self.invalid} errors={self.errors} "
                    f"rep_events={self.repetition_events} "
                    f"max_length={self.max_plies_games} "
                    f"winrate={summary['win_rate']*100:.2f}% "
                    f"passed={summary['passed']}")
        return {**self._snapshot(), "summary": summary,
                "wall_time": self.wall_time,
                "compute_time": round(self.compute_time, 2)}


def auto_worker_count(requested="AUTO", model_kind: str = "cpu_nnue") -> int:
    """Workers: AUTO or manual (spec §18-19).

    Considers CPU cores, RAM, GPU/VRAM. NNUE search is CPU-bound;
    GPU inference is NOT fanned out recklessly (spec §20): cap workers
    so simultaneous inferences don't thrash each other.
    """
    import os as _os
    cpu = _os.cpu_count() or 4
    if isinstance(requested, int) and requested >= 1:
        return max(1, min(int(requested), 64))
    if isinstance(requested, str) and requested.strip().isdigit():
        return max(1, min(int(requested.strip()), 64))
    # AUTO heuristic
    try:
        import psutil as _ps
        ram_gb = _ps.virtual_memory().total / 1e9
    except Exception:
        ram_gb = 8.0
    gpu = False
    try:
        import torch as _t
        gpu = bool(_t.cuda.is_available())
    except Exception:
        gpu = False
    if model_kind.startswith("gpu") or gpu:
        # GPU queue: few workers sharing one batched queue.
        base = min(cpu, 8)
    else:
        base = min(cpu, max(2, int(ram_gb // 1.5)))
    return max(1, min(base, 32))


class ParallelMatchRunner(MatchRunner):
    """Tournament Worker Pool (spec §17-18): N games truly in parallel.

    Each game owns an isolated Board + cloned adapters (spec §21), so no
    board/history leaks between workers. Live stats via snapshot()
    (spec §22-23): total/running/finished/queued, W/L/D, errors,
    avg game time, games/sec, moves/sec.
    """

    def __init__(self, model_a, model_b, cfg: MatchConfig,
                 store=None, series_id=None, progress_cb=None, log_cb=None,
                 workers="AUTO", clone_fn=None, inference_concurrency=None,
                 resource_manager=None):
        super().__init__(model_a, model_b, cfg, store=store,
                         series_id=series_id, progress_cb=progress_cb,
                         log_cb=log_cb)
        self.workers_setting = workers
        self.num_workers = auto_worker_count(workers)
        self.clone_fn = clone_fn  # (adapter) -> per-worker clone
        self._per_game = {}  # number -> {move, fen, white, black, status}
        self._queued = 0
        # P0-12: resource manager (game pool + inference gate). Shared
        # gate across the match bounds concurrent NN searches.
        # Local-NNUE matches must NOT be throttled to 1 stream: the
        # evaluator is read-only nogil numba, so the gate opens to the
        # full worker pool. HF/Ollama stay narrow (see resource_manager).
        if inference_concurrency is None:
            try:
                from arena.resource_manager import \
                    default_inference_concurrency_for
                inference_concurrency = \
                    default_inference_concurrency_for(
                        model_a, model_b, self.num_workers)
            except Exception:
                inference_concurrency = None
        if resource_manager is None:
            from arena.resource_manager import ResourceManager
            resource_manager = ResourceManager(
                game_workers=self.num_workers,
                inference_concurrency=inference_concurrency)
        self.resources = resource_manager
        self._gate = resource_manager.gate

    def thread_alive(self) -> bool:
        return self.status == "running"

    def live_stats(self) -> dict:
        wall = 0.0
        if self.wall_start is not None:
            if self.status in ("finished", "stopped", "error") and self.wall_time:
                wall = self.wall_time
            else:
                wall = round(time.perf_counter() - self.wall_start, 2)
        running = sum(1 for v in self._per_game.values()
                      if v.get("status") == "RUNNING")
        with self._lock:
            done = self.games_done
            moves = self.moves_total
        total = self.cfg.games
        return {
            "total_games": total,
            "running": running,
            "finished": done,
            "queued": max(0, total - done - running),
            "wins": self.wins, "losses": self.losses,
            "draws": self.draws, "errors": self.errors,
            "invalid": self.invalid,
            "repetition_events": self.repetition_events,
            "threefold_events": self.threefold_events,
            "cycle_events": self.cycle_events,
            "shuffle_events": self.shuffle_events,
            "max_length_games": self.max_plies_games,
            # Timer anchors: frontend computes elapsed from these.
            "tournament_start_time": self.wall_start_time,
            "match_start_time": self.wall_start_time,
            "tournament_start_iso": self.tournament_start_iso,
            "wall_time": wall,
            "compute_time": round(self.compute_time, 2),
            "average_game_time": round(self.compute_time / max(1, done), 3) if done else 0.0,
            "games_per_sec": round(done / wall, 2) if wall else 0.0,
            "moves_per_sec": round(moves / wall, 1) if wall else 0.0,
            "workers": self.num_workers,
            "inference_gate": self._gate.stats(),
            "games": {n: dict(v) for n, v in self._per_game.items()},
        }

    def _clone(self, adapter):
        if self.clone_fn is not None:
            try:
                return self.clone_fn(adapter)
            except Exception:
                pass
        # P0-13: per-game isolated clone (own Searcher/TT/orderer/cache).
        # Shares only the read-only evaluator weights.
        try:
            cloner = getattr(adapter, "clone_for_worker", None)
            if callable(cloner):
                return cloner()
        except Exception:
            pass
        return adapter

    def _play_one(self, number: int):
        from arena.store import (RESULT_WIN as _W, RESULT_LOSS as _L,
                                 RESULT_DRAW as _D, RESULT_INVALID as _I,
                                 RESULT_ERROR as _E)
        start_fen = self.starts[(number - 1) // 2 % len(self.starts)]
        a_is_white = (number % 2 == 1)
        wa = self._clone(self.a)
        wb = self._clone(self.b)
        # Isolated per-game state (spec §21)
        board = chess.Board(start_fen)
        white = wa if a_is_white else wb
        black = wb if a_is_white else wa
        try:
            if hasattr(white, "set_limits"):
                white.set_limits(depth=self.cfg.depth, movetime=self.cfg.movetime_ms)
            if hasattr(black, "set_limits"):
                black.set_limits(depth=self.cfg.depth, movetime=self.cfg.movetime_ms)
        except Exception:
            pass
        moves_uci: list = []
        plies: list = []  # per-move evals (§28, §102)
        infer_ms = 0.0
        errors = 0
        t0 = time.perf_counter()
        termination = ""
        result, detail, winner_color, max_plies = _D, "draw", "", False
        gr_max = False
        gr = None
        rep = GameRepetitionTracker()
        rep_ev = {"repetition_events": 0, "threefold_events": 0,
                  "fivefold_events": 0, "cycle_events": 0,
                  "shuffle_events": 0}
        standard_result = ""
        with self._lock:
            self._per_game[number] = {
                "status": "RUNNING", "move": 0, "fen": start_fen,
                "white": getattr(white, "name", "?"),
                "black": getattr(black, "name", "?"),
                "thinking_ms": 0.0, "depth": self.cfg.depth,
                "game_start_time": time.time(),
            }
        try:
            for _ply in range(self.cfg.max_plies):
                if self._stop.is_set():
                    result, detail = _I, "stopped"
                    break
                while self._pause.is_set() and not self._stop.is_set():
                    time.sleep(0.05)
                if benchmark_terminal(board) is not None:
                    break
                side = white if board.turn == chess.WHITE else black
                with self._lock:
                    pg = self._per_game.get(number, {})
                    pg.update({"move": board.fullmove_number,
                               "fen": board.fen()})
                mt0 = time.perf_counter()
                try:
                    # P0-12: inference gate — bounded concurrent NN
                    # searches, never an uncontrolled stampede.
                    with self._gate:
                        move = side.predict_move(board)
                except Exception as exc:
                    errors += 1
                    result = _E
                    detail = f"{getattr(side, 'name', '?')}: {type(exc).__name__}: {exc}"
                    termination = "MODEL_ERROR"
                    break
                infer_ms += (time.perf_counter() - mt0) * 1000.0
                with self._lock:
                    pg = self._per_game.get(number, {})
                    pg.update({"thinking_ms": round((time.perf_counter() - mt0) * 1000.0, 1)})
                if move not in board.legal_moves:
                    errors += 1
                    result, detail = _E, f"illegal move {move}"
                    termination = "MODEL_ERROR"
                    break
                board.push(move)
                moves_uci.append(move.uci())
                rep.observe(board, move, ply=len(moves_uci))
                # Per-move evals (§28, §102): mover's own search score.
                try:
                    _la2 = dict(getattr(side, "last_analysis", None) or {})
                    if _la2:
                        plies.append({
                            "mover": ("white" if len(moves_uci) % 2 == 1
                                      else "black"),
                            "uci": move.uci(),
                            "score_stm": int(_la2.get("score", 0) or 0),
                            "depth": int(_la2.get("depth", 0) or 0),
                            "nodes": int(_la2.get("nodes", 0) or 0),
                            "nps": int(_la2.get("nps", 0) or 0),
                        })
                except Exception:
                    pass
                with self._lock:
                    pg = self._per_game.get(number, {})
                    pg.update({"last_move": move.uci()})
            else:
                result, detail, termination, max_plies = _D, \
                    f"terminated by move limit ({self.cfg.max_plies})", "MAX_PLIES", True
                gr_max = True
            if termination != "MODEL_ERROR" and result != _I:
                (result, detail, winner_color, termination, max_plies,
                 rep_ev, standard_result) = classify_benchmark_end(
                    board, rep, self.cfg.max_plies, a_is_white)
            gr_max = bool(max_plies)
        except Exception as exc:
            errors += 1
            result, detail, termination = _E, f"worker crash: {exc}", "MODEL_ERROR"
        finally:
            duration = round(time.perf_counter() - t0, 3)
            gr = GameResult(number=number,
                            white_model=getattr(white, "name", "?"),
                            black_model=getattr(black, "name", "?"),
                            initial_fen=start_fen, result=result,
                            result_detail=detail, winner_color=winner_color,
                            moves_uci=moves_uci, num_moves=len(moves_uci),
                            inference_time_ms=round(infer_ms, 1),
                            errors=errors, termination=termination,
                            duration_sec=duration, max_plies=gr_max,
                            max_length_game=gr_max,
                            draw_reason=_draw_reason(termination),
                            repetition_events=rep_ev.get(
                                "repetition_events", 0),
                            threefold_events=rep_ev.get(
                                "threefold_events", 0),
                            fivefold_events=rep_ev.get(
                                "fivefold_events", 0),
                            cycle_events=rep_ev.get("cycle_events", 0),
                            shuffle_events=rep_ev.get("shuffle_events", 0),
                            standard_result=standard_result,
                            plies=plies)
            with self._lock:
                self.games_done += 1
                self.moves_total += gr.num_moves
                self.compute_time += gr.duration_sec
                if gr.inference_time_ms:
                    self.inference_ms_total += gr.inference_time_ms
                    self.inference_count += 1
                if gr.result == _W:
                    self.wins += 1
                elif gr.result == _L:
                    self.losses += 1
                elif gr.result == _D:
                    if gr.max_plies:
                        self.max_plies_games += 1
                    self.draws += 1
                elif gr.result == _I:
                    self.invalid += 1
                elif gr.result == _E:
                    self.errors += 1
                self.repetition_events += int(getattr(
                    gr, "repetition_events", 0))
                self.threefold_events += int(getattr(
                    gr, "threefold_events", 0))
                self.fivefold_events += int(getattr(
                    gr, "fivefold_events", 0))
                self.cycle_events += int(getattr(gr, "cycle_events", 0))
                self.shuffle_events += int(getattr(
                    gr, "shuffle_events", 0))
                self._per_game[number] = {
                    "status": "FINISHED", "move": len(moves_uci),
                    "fen": board.fen(),
                    "white": gr.white_model, "black": gr.black_model,
                    "last_move": moves_uci[-1] if moves_uci else "",
                    "result": gr.result,
                    "repetition_events": int(getattr(
                        gr, "repetition_events", 0)),
                    "threefold_events": int(getattr(
                        gr, "threefold_events", 0)),
                }
            try:
                self.store.record_game(
                    series_id=self.series_id, game_number=number,
                    white_model=gr.white_model, black_model=gr.black_model,
                    initial_fen=gr.initial_fen, moves_uci=gr.moves_uci,
                    result=gr.result, result_detail=gr.result_detail,
                    num_moves=gr.num_moves,
                    inference_time_ms=gr.inference_time_ms, errors=gr.errors,
                    events={
                        "repetition_events": int(getattr(
                            gr, "repetition_events", 0)),
                        "threefold_events": int(getattr(
                            gr, "threefold_events", 0)),
                        "fivefold_events": int(getattr(
                            gr, "fivefold_events", 0)),
                        "cycle_events": int(getattr(gr, "cycle_events", 0)),
                        "shuffle_events": int(getattr(
                            gr, "shuffle_events", 0)),
                        "standard_result": getattr(
                            gr, "standard_result", ""),
                        "termination": getattr(gr, "termination", ""),
                    },
                    plies=list(getattr(gr, "plies", None) or []))
            except Exception:
                traceback.print_exc()
            try:
                self.game_records.append({
                    "number": number,
                    "white_model": gr.white_model,
                    "black_model": gr.black_model,
                    "initial_fen": gr.initial_fen,
                    "current_fen": "",
                    "moves_uci": list(gr.moves_uci),
                    "result": gr.result,
                    "result_detail": gr.result_detail,
                    "termination": getattr(gr, "termination", ""),
                    "draw_reason": getattr(gr, "draw_reason", ""),
                    "max_plies": bool(getattr(gr, "max_plies", False)),
                    "max_length_game": bool(getattr(
                        gr, "max_length_game", False)),
                    "repetition_events": int(getattr(
                        gr, "repetition_events", 0)),
                    "threefold_events": int(getattr(
                        gr, "threefold_events", 0)),
                    "fivefold_events": int(getattr(
                        gr, "fivefold_events", 0)),
                    "cycle_events": int(getattr(gr, "cycle_events", 0)),
                    "shuffle_events": int(getattr(gr, "shuffle_events", 0)),
                    "standard_result": getattr(gr, "standard_result", ""),
                    "errors": gr.errors,
                    "plies": list(getattr(gr, "plies", None) or []),
                })
            except Exception:
                pass
            try:
                self._persist()
                self._emit_progress()
            except Exception:
                pass
        return gr  # set in finally; never None after _play_one body

    def run(self) -> dict:
        from concurrent.futures import ThreadPoolExecutor as _Pool
        from concurrent.futures import as_completed as _done
        self.status = "running"
        self.wall_start = time.perf_counter()
        self.wall_start_time = time.time()
        try:
            import datetime as _dt
            self.tournament_start_iso = _dt.datetime.fromtimestamp(
                self.wall_start_time).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            self.tournament_start_iso = None
        self.num_workers = auto_worker_count(self.workers_setting)
        try:
            gpu_note = "cuda" if __import__("torch").cuda.is_available() \
                else "cpu"
        except Exception:
            gpu_note = "cpu"
        self.log_cb(f"[TOURNAMENT-PARALLEL] {self._name(self.a)} vs "
                    f"{self._name(self.b)} | {self.cfg.games} games | "
                    f"workers={self.num_workers} "
                    f"inference_concurrency={self._gate.max_concurrent} "
                    f"device={gpu_note} "
                    f"[model] loaded_once=true (clones share evaluator)")
        self._persist()
        with _Pool(max_workers=self.num_workers,
                   thread_name_prefix="arena-worker") as pool:
            # Results collected AS COMPLETED: game #17 may finish before
            # game #1; every result stays bound to its game_id (number).
            futs = {pool.submit(self._play_one, n): n
                    for n in range(1, self.cfg.games + 1)}
            for f in _done(futs):
                try:
                    f.result()
                except Exception:
                    traceback.print_exc()
                n = futs.get(f, "?")
                try:
                    self.log_cb(f"[arena] workers={self.num_workers} "
                                f"running={sum(1 for v in self._per_game.values() if v.get('status') == 'RUNNING')} "
                                f"completed={self.games_done}/{self.cfg.games} "
                                f"W={self.wins} L={self.losses} D={self.draws} "
                                f"E={self.errors} (last finished game #{n})")
                    try:
                        gate = self._gate.stats()
                        self.log_cb(f"[scheduler] queue={max(0, self.cfg.games - self.games_done)} "
                                    f"gate_in_use={gate.get('in_use', 0)}/{gate.get('max_concurrent', 0)} "
                                    f"gate_max_seen={gate.get('max_seen', 0)}")
                    except Exception:
                        pass
                except Exception:
                    pass
                if self._stop.is_set():
                    break
        self.wall_time = round(time.perf_counter() - self.wall_start, 2)
        try:
            self.wall_end_time = time.time()
        except Exception:
            self.wall_end_time = None
        self.status = "stopped" if self._stop.is_set() else "finished"
        summary = self.store.record_match(
            self.a.model_id, self.b.model_id,
            wins=self.wins, losses=self.losses, draws=self.draws,
            invalid=self.invalid, errors=self.errors,
            series_id=self.series_id,
            name_a=self._name(self.a), name_b=self._name(self.b),
            wall_time=self.wall_time,
            compute_time=round(self.compute_time, 2),
            avg_game_time=round(self.compute_time / max(1, self.games_done), 3),
            avg_inference_time=round(
                self.inference_ms_total / max(1, self.inference_count), 1),
            moves=self.moves_total,
            threshold=self.cfg.threshold, min_games=self.cfg.min_games,
            extra={"max_plies_games": self.max_plies_games,
                   "max_length_games": self.max_plies_games,
                   "repetition_events": self.repetition_events,
                   "threefold_events": self.threefold_events,
                   "fivefold_events": self.fivefold_events,
                   "cycle_events": self.cycle_events,
                   "shuffle_events": self.shuffle_events,
                   "allow_fallback": self.cfg.allow_fallback,
                   "workers": self.num_workers,
                   "parallel": True,
                   "config": asdict(self.cfg)},
        )
        self._persist()
        self._emit_progress()
        try:
            gate = self._gate.stats()
        except Exception:
            gate = {}
        wall = self.wall_time or 0.0
        comp = round(self.compute_time, 2)
        self.log_cb(f"[TOURNAMENT-PARALLEL] finished: {self.wins}W/"
                    f"{self.losses}L/{self.draws}D workers={self.num_workers} "
                    f"gate_max_seen={gate.get('max_seen', 0)}")
        self.log_cb(f"[perf] wall_time={wall}s compute_time={comp}s "
                    f"games/sec={round(self.games_done / wall, 2) if wall else 0.0} "
                    f"avg_game={round(comp / max(1, self.games_done), 2)}s "
                    f"moves={self.moves_total} "
                    f"avg_inference={round(self.inference_ms_total / max(1, self.inference_count), 1)}ms")
        try:
            import torch as _t
            if _t.cuda.is_available():
                self.log_cb(f"[GPU] cuda_available=true "
                            f"devices={_t.cuda.device_count()}")
            else:
                self.log_cb("[GPU] cuda_available=false (CPU NNUE pool)")
        except Exception:
            pass
        return {**self._snapshot(), "summary": summary,
                "wall_time": self.wall_time,
                "compute_time": round(self.compute_time, 2),
                "live": self.live_stats()}


# Spec §13 name for the concurrent tournament worker pool. Same object as
# ParallelMatchRunner (no second implementation to drift).
TournamentScheduler = ParallelMatchRunner
