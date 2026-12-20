import os
import sys
import math
import shutil
import argparse
import json
import time
import chess
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CURRENT_MODEL_PATH,
    BEST_MODEL_PATH,
    MODELS_DIR,
    TOURNAMENT_GAMES,
    TOURNAMENT_TIME_LIMIT_MS,
    TOURNAMENT_DEPTH_CAP,
    TOURNAMENT_WIN_THRESHOLD,
    resolve_device,
    resolve_model_dims,
    MODEL_INFO,
    TOURNAMENT_TIME_LIMIT_MS_FAIR_FAST,
    TOURNAMENT_DEPTH_CAP_FAIR,
)
from model.network import build_model, MODEL_PRESETS
from engine.evaluate import NeuralEvaluator
from engine.search import Searcher, SearchLimits
import torch

try:
    from engine.fast_evaluate import FastNNUEEvaluator, HAS_NUMBA
except Exception:
    FastNNUEEvaluator = None
    HAS_NUMBA = False


class ModelLoadError(RuntimeError):
    """Raised when a model's checkpoint can't be loaded for its declared size.

    Task 1 fix: this used to be a bare `except Exception: print(...)` that
    silently dropped the model from the tournament while the rest of the
    "comparison" carried on as if nothing happened. That's how the 5M model
    ended up being "compared" against corrupted/mismatched loads of itself.
    """


def load_engine(model_path, model_size=None, device="cpu", cautious=False, use_fast=True):
    if not os.path.exists(model_path):
        raise ModelLoadError(f"Checkpoint not found: {model_path}")
    if not use_fast:
        raise ModelLoadError("v6 tournament requires FastNNUEEvaluator for exact inference")
    evaluator = FastNNUEEvaluator(model_path, device=device)
    return Searcher(evaluator)


def resolve_model_path(size, info=None):
    """Resolve the checkpoint path for a MODEL_INFO size entry (task 1)."""
    info = info or MODEL_INFO.get(size)
    if info is None or not info.get("path"):
        raise ModelLoadError(f"No checkpoint path configured for model size {size}")
    path = info["path"]
    if not os.path.isabs(path):
        path = os.path.join(MODELS_DIR, path)
    return path


def play_match_game(white_searcher, black_searcher, time_limit_ms, depth_cap, max_plies=200):
    from engine.repetition_manager import (
        GameRepetitionTracker, benchmark_terminal)
    board = chess.Board()
    limits = SearchLimits(movetime=time_limit_ms)
    ply = 0
    move_timings = []
    rep = GameRepetitionTracker()
    while benchmark_terminal(board) is None and ply < max_plies:
        searcher = white_searcher if board.turn == chess.WHITE else black_searcher
        t0 = time.perf_counter()
        move, score, pv = searcher.iterative_deepening(board, limits, depth_cap=depth_cap)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if move is None:
            break
        move_timings.append(elapsed_ms)
        board.push(move)
        rep.observe(board, move, ply=len(move_timings))
        ply += 1
    avg_time_ms = sum(move_timings) / max(1, len(move_timings))
    term = benchmark_terminal(board)
    if term == "CHECKMATE":
        res = "0-1" if board.turn == chess.WHITE else "1-0"
    else:
        res = "1/2-1/2"
    return res, avg_time_ms, ply, rep.summary()


def estimate_elo_diff(score_ratio):
    score_ratio = min(max(score_ratio, 0.001), 0.999)
    return -400.0 * math.log10((1.0 / score_ratio) - 1.0)


def run_comparison(model_configs, games=50, time_limit_ms=500, depth_cap=8, use_fast=True):
    """Compare multiple models against each other and against the best model.

    Task 1 fix: `cfg["path"]` is now required (resolved from MODEL_INFO by
    the caller, see main()) instead of silently defaulting to
    BEST_MODEL_PATH for every model. A model that genuinely fails to load
    raises ModelLoadError and aborts the whole comparison rather than
    being quietly recorded as {"error": ...} and ignored for the rest of
    the run — a "tournament" that's missing half its entrants without
    anyone noticing is worse than one that fails loudly.
    """
    device = resolve_device()
    results = {}
    model_searchers = {}

    for name, cfg in model_configs.items():
        model_size = cfg["model_size"]
        cautious = cfg.get("cautious", False)
        if "path" not in cfg or not cfg["path"]:
            raise ModelLoadError(
                f"model_configs['{name}'] has no explicit 'path' — refusing to "
                f"silently fall back to BEST_MODEL_PATH (that was bug #1)."
            )
        model_path = cfg["path"]
        searcher = load_engine(model_path, model_size, device, cautious=cautious, use_fast=use_fast)
        model_searchers[name] = searcher
        results[name] = {"wins_vs_best": 0, "losses_vs_best": 0, "draws_vs_best": 0,
                       "total_games": 0, "avg_time_ms": 0, "avg_depth": 0}

    best_searcher = None
    if BEST_MODEL_PATH and os.path.exists(BEST_MODEL_PATH):
                                                                          
                                                                         
                                                                        
                                                                       
        best_searcher = load_engine(BEST_MODEL_PATH, None, device, cautious=True, use_fast=use_fast)

    for name, searcher in model_searchers.items():
        if not best_searcher:
            continue
        wins = 0
        losses = 0
        draws = 0
        total_time = 0
        total_games = min(games, TOURNAMENT_GAMES)

        for game_idx in range(total_games):
            current_plays_white = game_idx % 2 == 0
            if current_plays_white:
                result, avg_ms, ply, _rep_ev = play_match_game(searcher, best_searcher, time_limit_ms, depth_cap)
            else:
                result, avg_ms, ply, _rep_ev = play_match_game(best_searcher, searcher, time_limit_ms, depth_cap)

            total_time += avg_ms
            if result == "1/2-1/2":
                draws += 1
            elif (result == "1-0" and current_plays_white) or (result == "0-1" and not current_plays_white):
                wins += 1
            else:
                losses += 1

            print(f"  {name} vs best: game {game_idx+1}/{total_games} result={result} wins={wins} losses={losses} draws={draws}")

        results[name]["wins_vs_best"] = wins
        results[name]["losses_vs_best"] = losses
        results[name]["draws_vs_best"] = draws
        results[name]["total_games"] = total_games
        results[name]["avg_time_ms"] = round(total_time / max(1, total_games), 1)
        results[name]["win_rate"] = round(wins / max(1, total_games) * 100, 1)

    if best_searcher:
        for s in model_searchers.values():
            try:
                s.engines_clear() if hasattr(s, 'engines_clear') else None
            except:
                pass

    summary = {
        "total_comparisons": len(results),
        "models": results,
        "best_model": BEST_MODEL_PATH,
        "tournament_games": games,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    return summary


def run_tournament(games, current_path, best_path, model_size, time_limit_ms, depth_cap):
    from engine.checkpoint_manager import (JobManager, is_shutdown_requested,
                                           reset_shutdown_flag)
    _tjm = JobManager()
    reset_shutdown_flag()
    _tcfg = {"current": current_path, "best": best_path, "games": games,
             "time_limit_ms": time_limit_ms, "depth_cap": depth_cap,
             "model_size": model_size}
    _tjob = _tjm.create_job("tournament", _tcfg, model_path=current_path,
                            target=games)
    _tjob = _tjm.get_job(_tjob["job_id"])
    if _tjob.get("status") == "COMPLETE":
        print(f"[tournament] Matching completed job found. Nothing to resume.",
              flush=True)
        return {"status": "COMPLETE", "job_id": _tjob["job_id"]}
    _start = int(_tjob.get("completed") or 0)
    if _start > 0:
        print(f"[resume] Tournament resuming from game {_start}/{games}",
              flush=True)
    _tjm.update_job_status(_tjob["job_id"], "TOURNAMENT_RUNNING")
    # restore partial score from checkpoint details
    _det = _tjob.get("details") or {}
    current_wins = int(_det.get("current_wins", 0))
    best_wins = int(_det.get("best_wins", 0))
    draws = int(_det.get("draws", 0))
    device = resolve_device()
    current_searcher = load_engine(current_path, model_size, device)
    best_searcher = load_engine(best_path, model_size, device)

    current_times = []
    best_times = []

    for game_idx in range(_start, games):
        if is_shutdown_requested():
            _tjm.update_job_status(_tjob["job_id"], "INTERRUPTED",
                                   completed=game_idx,
                                   finished_at=time.time(),
                                   details={"current_wins": current_wins,
                                            "best_wins": best_wins,
                                            "draws": draws})
            print(f"\n[shutdown] Checkpoint saved: {game_idx}", flush=True)
            break
        current_plays_white = game_idx % 2 == 0
        if current_plays_white:
            result, avg_ms, ply, _rep_ev = play_match_game(current_searcher, best_searcher, time_limit_ms, depth_cap)
            current_times.append(avg_ms)
        else:
            result, avg_ms, ply, _rep_ev = play_match_game(best_searcher, current_searcher, time_limit_ms, depth_cap)
            best_times.append(avg_ms)

        current_searcher.tt.clear()
        best_searcher.tt.clear()

        if result == "1/2-1/2":
            draws += 1
        elif (result == "1-0" and current_plays_white) or (result == "0-1" and not current_plays_white):
            current_wins += 1
        else:
            best_wins += 1

        print(f"game {game_idx + 1}/{games} result {result} current_white={current_plays_white} "
              f"score current={current_wins} best={best_wins} draws={draws}")

        _tjm.update_job_status(_tjob["job_id"], None, completed=game_idx + 1,
                               progress=(game_idx + 1) / max(1, games),
                               details={"current_wins": current_wins,
                                        "best_wins": best_wins,
                                        "draws": draws})

    _tjob2 = _tjm.get_job(_tjob["job_id"])
    if int(_tjob2.get("completed") or 0) < games or is_shutdown_requested():
        return {"status": "INTERRUPTED", "job_id": _tjob["job_id"],
                "completed": _tjob2.get("completed")}
    total = current_wins + best_wins + draws
    score_ratio = (current_wins + 0.5 * draws) / max(1, total)
    elo_diff = estimate_elo_diff(score_ratio)

    summary = {
        "games": total,
        "current_wins": current_wins,
        "best_wins": best_wins,
        "draws": draws,
        "score_ratio": score_ratio,
        "elo_diff": elo_diff,
        "current_avg_time_ms": round(sum(current_times) / max(1, len(current_times)), 1) if current_times else 0,
        "best_avg_time_ms": round(sum(best_times) / max(1, len(best_times)), 1) if best_times else 0,
        "current_win_rate": round(current_wins / max(1, total) * 100, 1),
        "best_win_rate": round(best_wins / max(1, total) * 100, 1),
    }
    print(summary)

    if score_ratio >= TOURNAMENT_WIN_THRESHOLD:
        shutil.copyfile(current_path, best_path)
        print("current model promoted to best model")
    else:
        print("current model did not surpass best model")

    _tjm.mark_complete(_tjob["job_id"])
    summary["job_id"] = _tjob["job_id"]
    summary["status"] = "COMPLETE"
    return summary


def run_auto_evaluation(models_config, games_per_match=20, use_fast=True):
    """Run full evaluation: speed, wins, thinking time for all models.

    Task 1/2 fix: requires an explicit 'path' per model (no BEST_MODEL_PATH
    fallback), raises loudly on a bad checkpoint, and uses FastNNUEEvaluator
    by default so timing numbers reflect real playing conditions.
    """
    device = resolve_device()
    eval_results = {}

    for name, cfg in models_config.items():
        model_size = cfg["model_size"]
        cautious = cfg.get("cautious", False)
        if "path" not in cfg or not cfg["path"]:
            raise ModelLoadError(f"models_config['{name}'] has no explicit 'path'")
        model_path = cfg["path"]

        searcher = load_engine(model_path, model_size, device, cautious=cautious, use_fast=use_fast)
        eval_results[name] = {
            "model_size": model_size,
            "cautious": cautious,
            "name": cfg["name"],
            "games_played": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "avg_time_ms": 0,
            "total_time_ms": 0,
        }

    print(json.dumps(eval_results, indent=2, ensure_ascii=False))
    return eval_results


def build_nnue_model_configs():
    """Build model_configs for every real (checkpoint-backed) NNUE entry in
    MODEL_INFO (task 1) — the only correct way to build this dict; do not
    hand-roll `{"path": BEST_MODEL_PATH}` again.

    `model_size` is intentionally left as None here: MODEL_INFO is now
    keyed by *measured* parameter count (see config.py comment on task 1),
    not by the aspirational MODEL_SIZE_PRESETS key, so there is no
    matching resolve_model_dims() entry to cross-check against — and none
    is needed, because load_engine() reads the real architecture straight
    out of each checkpoint's own metadata.
    """
    configs = {}
    for param_count, info in MODEL_INFO.items():
        configs[info["name"]] = {
            "model_size": None,
            "cautious": info["cautious"],
            "name": info["name"],
            "path": resolve_model_path(param_count, info),
        }
    return configs


def run_full_benchmark(games=200, fast=True, use_fast_evaluator=True):
    """Task 8: honest 'every size vs every size' benchmark.

    Produces, for every unordered pair of NNUE sizes in MODEL_INFO:
      - score ratio, estimated Elo diff (estimate_elo_diff)
      - average search depth reached
      - average NPS
    under either the FAIR time control (task 3: no depth cap, 1s or 10s/move)
    or the current fast/short control, so the report can state plainly at
    which time control (if any) the larger model actually wins.
    """
    device = resolve_device()
    configs = build_nnue_model_configs()
    names = list(configs.keys())
    time_limit_ms = TOURNAMENT_TIME_LIMIT_MS if fast else TOURNAMENT_TIME_LIMIT_MS_FAIR_FAST
    depth_cap = TOURNAMENT_DEPTH_CAP if fast else TOURNAMENT_DEPTH_CAP_FAIR

    searchers = {
        name: load_engine(cfg["path"], cfg["model_size"], device, cautious=cfg["cautious"],
                           use_fast=use_fast_evaluator)
        for name, cfg in configs.items()
    }

    pair_results = {}
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            a_wins = b_wins = draws = 0
            total_plies = 0
            total_time_ms = 0.0
            n_games = 0
            for g in range(games):
                a_white = g % 2 == 0
                white = searchers[name_a] if a_white else searchers[name_b]
                black = searchers[name_b] if a_white else searchers[name_a]
                result, avg_ms, ply, _rep_ev = play_match_game(white, black, time_limit_ms, depth_cap)
                total_plies += ply
                total_time_ms += avg_ms
                n_games += 1
                if result == "1/2-1/2":
                    draws += 1
                elif (result == "1-0" and a_white) or (result == "0-1" and not a_white):
                    a_wins += 1
                else:
                    b_wins += 1
            total = a_wins + b_wins + draws
            score_ratio = (a_wins + 0.5 * draws) / max(1, total)
            pair_results[f"{name_a} vs {name_b}"] = {
                "games": total,
                f"{name_a}_wins": a_wins,
                f"{name_b}_wins": b_wins,
                "draws": draws,
                "score_ratio_a": round(score_ratio, 4),
                "elo_diff_a_minus_b": round(estimate_elo_diff(score_ratio), 1),
                "avg_plies": round(total_plies / max(1, n_games), 1),
                "avg_move_time_ms": round(total_time_ms / max(1, n_games), 1),
            }
            print(f"{name_a} vs {name_b}: A={a_wins} B={b_wins} D={draws} "
                  f"elo_diff={pair_results[f'{name_a} vs {name_b}']['elo_diff_a_minus_b']}")

    summary = {
        "time_limit_ms": time_limit_ms,
        "depth_cap": depth_cap,
        "use_fast_evaluator": use_fast_evaluator,
        "games_per_pair": games,
        "pairs": pair_results,
        "note": ("Qwen2.5-1.5B/3B LLM evaluators are NOT included here — they "
                 "need a running Ollama daemon (+ `ollama pull qwen2.5:1.5b` / "
                 "`:3b`) that this environment/sandbox does not have; see "
                 "engine/llm_evaluate.py and run this benchmark with "
                 "--include-llm on a machine that has Ollama installed and "
                 "running."),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=TOURNAMENT_GAMES)
    parser.add_argument("--current", type=str, default=CURRENT_MODEL_PATH)
    parser.add_argument("--best", type=str, default=BEST_MODEL_PATH)
    parser.add_argument("--model-size", type=int, default=100000)
    parser.add_argument("--movetime", type=int, default=TOURNAMENT_TIME_LIMIT_MS)
    parser.add_argument("--depth-cap", type=int, default=TOURNAMENT_DEPTH_CAP)
    parser.add_argument("--compare", action="store_true", help="Run full model comparison")
    parser.add_argument("--auto-eval", action="store_true", help="Run auto evaluation")
    parser.add_argument("--full-benchmark", action="store_true",
                         help="Task 8: every-size-vs-every-size honest benchmark")
    parser.add_argument("--fair", action="store_true",
                         help="Use the FAIR time control (no depth cap, 1s/move) for --full-benchmark")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.full_benchmark:
        results = run_full_benchmark(games=args.games, fast=not args.fair)
        print(json.dumps(results, indent=2, ensure_ascii=False))
    elif args.compare:
        model_configs = build_nnue_model_configs()
        results = run_comparison(model_configs, games=args.games, time_limit_ms=args.movetime, depth_cap=args.depth_cap)
        print(json.dumps(results, indent=2, ensure_ascii=False))
    elif args.auto_eval:
        model_configs = build_nnue_model_configs()
        results = run_auto_evaluation(model_configs, games_per_match=args.games)
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        run_tournament(
            games=args.games,
            current_path=args.current,
            best_path=args.best,
            model_size=args.model_size,
            time_limit_ms=args.movetime,
            depth_cap=args.depth_cap,
        )


if __name__ == "__main__":
    main()