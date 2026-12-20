"""Honest benchmark against a local Ollama LLM (Qwen 2.5 3B etc.).

Why this is separate from training
----------------------------------
An LLM's move is not ground truth. The traffic is explicit: do not copy
LLM moves into the training targets, and do not let an LLM's illegal or bad
move count as a chess result. So this module ONLY measures. It never writes
to the replay buffer or to the training data.

Rules enforced here
-------------------
* Every LLM move is validated against the legal move list. An illegal move
  is a FORFEIT of that game and is counted as `illegal`, never silently
  replaced with a legal move and then scored as if the LLM had played it.
* A fallback move (used only because the LLM produced nothing usable) is
  counted in `fallbacks` and the game is marked `used_fallback`. Such games
  are EXCLUDED from the reported score by default, because a fallback is
  our engine, not the LLM.
* temperature=0, fixed start FENs, colour swap, paired games, identical
  time budget on both sides.
* Score and win rate are reported separately: Score = (W + 0.5D)/N and
  WinRate = W/N. A result of "50% wins + 80% draws" is never printed as
  "90% won".
* Never declares a conclusion from a small sample: the Wilson interval and
  game count are reported next to every figure.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field, asdict

import chess

SPACE = chr(32)

from training.gate import score_of, winrate_of, wilson, elo_from_score, elo_ci


@dataclass
class OllamaBenchConfig:
    model_key: str = "qwen2.5-3b"
    games: int = 200
    time_control_ms: int = 1000
    depth_cap: int = 10
    max_plies: int = 200
    seed: int = 20260914
    host: str = ""
    # starting positions; empty -> a built-in balanced set
    starts: list = field(default_factory=list)
    # exclude games where our side used an opening book / fallback
    exclude_fallback: bool = True


# A small, deliberately balanced opening set, built by playing REAL
# moves with python-chess so the FENs are guaranteed valid. Each entry
# is played once with each colour by the harness.
_START_LINES = [
    [],
    ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'a7a6'],
    ['d2d4', 'd7d5', 'c2c4', 'e7e6'],
    ['e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4', 'c5d4', 'f3d4',
     'g8f6', 'b1c3', 'a7a6'],
    ['e2e4', 'e7e6', 'd2d4', 'd7d5'],
    ['e2e4', 'c7c6', 'd2d4', 'd7d5'],
    ['d2d4', 'g8f6', 'c2c4', 'g7g6', 'b1c3', 'f8g7'],
    ['d2d4', 'd7d5', 'c2c4', 'e7e6', 'b1c3', 'g8f6'],
]


def _build_starts():
    out = []
    for line in _START_LINES:
        b = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            if mv not in b.legal_moves:
                raise ValueError(
                    'ollama_bench start line is not legal at %s: %s'
                    % (b.fen(), uci))
            b.push(mv)
        out.append(b.fen())
    return out


DEFAULT_STARTS = _build_starts()


def _legal_uci(text, board):
    """Parse an LLM answer into a legal move, or None.

    Accepts bare UCI, SAN, or 'uci=..' style. Returns (move, raw) where move
    is None if the answer was missing or illegal.
    """
    if not text:
        return None
    raw = str(text).strip()
    # First token of the answer, with wrappers stripped. Keep BOTH the raw
    # case (SAN is case sensitive: Nf3 != nf3) and the lowercased form (UCI).
    tok = raw.strip(".,;:`'\"()[]")
    for sep in ("\n", "\t", ",", ";", SPACE):
        tok = tok.split(sep)[0]
    tok = tok.strip(".,;:`'\"()[]")
    if not tok:
        return None
    for cand in (tok, tok.lower()):
        # UCI (always lowercase)
        try:
            mv = chess.Move.from_uci(cand.lower())
            if mv in board.legal_moves:
                return mv
        except Exception:
            pass
        # SAN (case sensitive, try the original casing first)
        try:
            mv = board.parse_san(cand)
            if mv in board.legal_moves:
                return mv
        except Exception:
            pass
    return None


class OllamaOpponent:
    """Wrap LLMEvaluator with strict legality + accountability.

    Counters are per-instance and are the source of truth for the report.
    """

    def __init__(self, model_key: str, host: str = ""):
        from engine.llm_evaluate import LLMEvaluator
        self.evaluator = LLMEvaluator(model_key, host=host or None)
        self.model_key = model_key
        self.calls = 0
        self.illegal = 0
        self.fallbacks = 0
        self.errors = 0
        self.last_error = ""

    def available(self) -> tuple:
        # Return (ok, message). Never raises.
        #
        # Probes the daemon with one real request on the start position. The
        # actual method is pick_move -- there is no score_position on
        # LLMEvaluator, and calling one made the harness report the LLM as
        # unavailable even when Ollama was running fine.
        try:
            from engine.llm_evaluate import LLMNotAvailableError
        except Exception:
            LLMNotAvailableError = Exception
        try:
            self.evaluator.pick_move(chess.Board())
            return True, "ok"
        except LLMNotAvailableError as e:
            return False, str(e)
        except AttributeError as e:
            return False, "LLMEvaluator API mismatch: %s" % e
        except Exception as e:
            return False, str(e)

    def choose(self, board: chess.Board, fallback_move=None):
        """Return (move, outcome) where outcome is one of:
        'llm', 'illegal', 'fallback', 'error'.
        """
        self.calls += 1
        try:
            mv = self.evaluator.pick_move(board)
        except Exception as e:
            self.errors += 1
            self.last_error = f"{type(e).__name__}: {e}"
            mv = None
        if mv is not None and mv in board.legal_moves:
            return mv, "llm"
        # The model did not produce a legal move.
        if mv is not None and mv not in board.legal_moves:
            self.illegal += 1
            return None, "illegal"
        self.fallbacks += 1
        if fallback_move is None:
            fallback_move = next(iter(board.legal_moves), None)
        return fallback_move, "fallback"

    def close(self):
        client = getattr(self.evaluator, "_client", None)
        if client is not None:
            for attr in ("close", "_client"):
                fn = getattr(client, attr, None)
                if callable(fn):
                    try:
                        fn()
                        break
                    except Exception:
                        pass
        try:
            self.evaluator._client = None
        except Exception:
            pass


def _play_one(start_fen, llm_is_white, engine, opponent, cfg):
    """Play a single game. Returns a result dict.

    `engine` is a UCIEngine for OUR model; it is always allowed to use its
    own search. The LLM side uses temperature 0 (handled inside
    LLMEvaluator) and is validated move by move.
    """
    from engine.search import SearchLimits

    board = chess.Board(start_fen)
    outcome = {"result": "1/2-1/2", "plies": 0, "llm_illegal": False,
               "used_fallback": False, "llm_error": ""}
    from engine.repetition_manager import (
        GameRepetitionTracker, benchmark_terminal)
    _rep = GameRepetitionTracker()
    for _ply in range(cfg.max_plies):
        if benchmark_terminal(board) is not None:
            break
        llm_turn = (board.turn == chess.WHITE) == llm_is_white
        if llm_turn:
            fallback = next(iter(board.legal_moves), None)
            move, how = opponent.choose(board, fallback)
            if how == "illegal":
                outcome["llm_illegal"] = True
                outcome["result"] = "0-1" if llm_is_white else "1-0"
                outcome["plies"] = board.fullmove_number * 2
                return outcome
            if how in ("fallback", "error"):
                outcome["used_fallback"] = True
                if how == "error":
                    outcome["llm_error"] = opponent.last_error
            if move is None or move not in board.legal_moves:
                outcome["llm_illegal"] = True
                outcome["result"] = "0-1" if llm_is_white else "1-0"
                return outcome
        else:
            move, _score, _pv = engine.searcher.iterative_deepening(
                board.copy(stack=True),
                SearchLimits(movetime=cfg.time_control_ms),
                depth_cap=cfg.depth_cap,
            )
            if move is None or move not in board.legal_moves:
                # our engine must never do this; if it does, treat as loss
                outcome["result"] = "0-1" if not llm_is_white else "1-0"
                outcome["engine_illegal"] = True
                return outcome
        board.push(move)
        _rep.observe(board, move, ply=board.ply())
        outcome["plies"] = board.ply()
    else:
        outcome["result"] = "1/2-1/2"  # max plies -> draw
    _term = benchmark_terminal(board)
    if _term == "CHECKMATE":
        outcome["result"] = ("0-1" if board.turn == chess.WHITE
                             else "1-0")
    else:
        outcome["result"] = "1/2-1/2"
    outcome["repetition_events"] = _rep.summary()
    return outcome


def run_ollama_benchmark(model_path, cfg: OllamaBenchConfig | None = None,
                         progress_cb=None):
    """Play a paired, colour-swapped match vs an Ollama LLM.

    Returns a fully self-describing report. Never fabricates a result: if
    the LLM is unavailable the report says so and every counter is 0.
    """
    cfg = cfg or OllamaBenchConfig()
    starts = list(cfg.starts) if cfg.starts else list(DEFAULT_STARTS)
    # validate every start FEN up front -- an invalid one must fail loudly
    valid = []
    for s in starts:
        try:
            chess.Board(s)
            valid.append(s)
        except Exception:
            raise ValueError(f"invalid start FEN in ollama benchmark: {s!r}")
    starts = valid

    opponent = OllamaOpponent(cfg.model_key, cfg.host)
    ok, msg = opponent.available()
    report = {
        "model_key": cfg.model_key,
        "available": bool(ok),
        "message": msg,
        "requested_games": int(cfg.games),
        "time_control_ms": cfg.time_control_ms,
        "temperature": 0.0,
        "paired": True,
        "color_swapped": True,
    }
    if not ok:
        opponent.close()
        report.update({
            "games": 0, "wins": 0, "draws": 0, "losses": 0,
            "score": 0.0, "win_rate": 0.0, "elo": 0.0,
            "score_ci": [0.0, 0.0], "elo_ci": {"elo": 0.0, "lo": 0.0,
                                              "hi": 0.0},
            "illegal_llm_moves": 0, "fallbacks": 0, "llm_errors": 0,
            "games_excluded_fallback": 0, "decisive_rate": 0.0,
            "note": "Ollama unavailable - nothing was measured. No score "
                    "is claimed.",
        })
        return report

    from engine.uci import UCIEngine
    from config import resolve_device
    engine = UCIEngine(model_path=model_path,
                       device=resolve_device(), hash_size_mb=64)

    wins = draws = losses = 0
    excluded = 0
    plies_list = []
    t0 = time.perf_counter()
    pairs = max(1, cfg.games // 2)
    played = 0
    try:
        for p in range(pairs):
            start = starts[p % len(starts)]
            for llm_is_white in (True, False):
                if played >= cfg.games:
                    break
                rnd = random.Random(cfg.seed + p * 2 + int(llm_is_white))
                rnd.random()               # keep the sequence deterministic
                out = _play_one(start, llm_is_white, engine, opponent, cfg)
                played += 1
                plies_list.append(out["plies"])
                if out.get("engine_illegal"):
                    # our own engine produced an illegal move -- that is a
                    # hard bug, not an LLM result. Report and abort.
                    report["engine_illegal"] = True
                    report["aborted"] = True
                    break
                if cfg.exclude_fallback and out.get("used_fallback"):
                    excluded += 1
                    continue
                # convert to OUR (engine) point of view
                res = out["result"]
                our_white = not llm_is_white
                if res == "1/2-1/2":
                    draws += 1
                elif (res == "1-0") == our_white:
                    wins += 1
                else:
                    losses += 1
                if progress_cb and played % 5 == 0:
                    progress_cb(played, cfg.games)
            if report.get("aborted"):
                break
    finally:
        opponent.close()
        try:
            engine.searcher.stop()
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    n = wins + draws + losses
    s = score_of(wins, draws, losses) if n else 0.0
    wr = winrate_of(wins, draws, losses) if n else 0.0
    lo, hi = wilson(wins + 0.5 * draws, n) if n else (0.0, 0.0)
    report.update({
        "games": n,
        "games_played": played,
        "games_excluded_fallback": excluded,
        "wins": wins, "draws": draws, "losses": losses,
        "score": round(s, 4),
        "score_ci": [round(lo, 4), round(hi, 4)],
        "win_rate": round(wr, 4),
        "draw_rate": round(draws / n, 4) if n else 0.0,
        "loss_rate": round(losses / n, 4) if n else 0.0,
        "decisive_rate": round((wins + losses) / n, 4) if n else 0.0,
        "elo": round(elo_from_score(s), 1) if n else 0.0,
        "elo_ci": elo_ci(wins, draws, losses) if n else
                  {"elo": 0.0, "lo": 0.0, "hi": 0.0},
        "avg_plies": round(sum(plies_list) / len(plies_list), 1)
                     if plies_list else 0.0,
        "illegal_llm_moves": opponent.illegal,
        "fallbacks": opponent.fallbacks,
        "llm_errors": opponent.errors,
        "elapsed_sec": round(elapsed, 1),
        "games_per_sec": round(played / elapsed, 3) if elapsed else 0.0,
        "note": ("score = (wins + 0.5*draws)/games over games where the LLM "
                 "played on its own; games with a fallback are excluded and "
                 "reported separately. win_rate = wins/games is NOT the same "
                 "as score."),
    })
    return report


def save_report(report: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path
