import os
import sys
import json
import time
import random
import argparse
import chess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CURRENT_MODEL_PATH,
    GAMES_DIR,
    SELFPLAY_GAMES,
    SELFPLAY_MAX_PLIES,
    SELFPLAY_TEMPERATURE_MOVES,
    SELFPLAY_TEMPERATURE,
    SELFPLAY_TIME_LIMIT_MS,
    SELFPLAY_DEPTH_CAP,
    resolve_device,
    resolve_model_dims,
)
from model.network import build_model
from engine.evaluate import NeuralEvaluator
from engine.search import Searcher, SearchLimits
from engine.checkpoint_manager import JobManager
import torch

_JM = JobManager()


def load_model_for_selfplay(model_path, model_size, device):
    dims = resolve_model_dims(model_size)
    model = build_model(feature_dim=dims["feature_dim"], hidden1=dims["hidden1"], hidden2=dims["hidden2"], device=device)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state)
    model.eval()
    return model


def pick_move(searcher, board, limits, depth_cap, temperature_moves_left, temperature):
    move, score, pv = searcher.iterative_deepening(board, limits, depth_cap=depth_cap)
    if move is None:
        return None, score
    if temperature_moves_left > 0 and temperature > 0:
        legal_moves = list(board.legal_moves)
        if len(legal_moves) > 1 and random.random() < 0.15:
            move = random.choice(legal_moves)
    return move, score


def play_game(searcher, time_limit_ms, depth_cap, max_plies, temperature_moves, temperature):
    from engine.repetition_manager import (
        GameRepetitionTracker, benchmark_terminal)
    board = chess.Board()
    records = []
    limits = SearchLimits(movetime=time_limit_ms)
    rep = GameRepetitionTracker()

    ply = 0
    while benchmark_terminal(board) is None and ply < max_plies:
        temp_left = max(0, temperature_moves - ply)
        move, score = pick_move(searcher, board, limits, depth_cap, temp_left, temperature)
        if move is None:
            break
        stats = searcher.stats
        records.append({
            "fen": board.fen(),
            "move": move.uci(),
            "eval": score,
            "depth": depth_cap,
            "nodes": stats.nodes,
        })
        board.push(move)
        rep.observe(board, move, ply=len(records))
        ply += 1

    term = benchmark_terminal(board)
    if term == "CHECKMATE":
        result = "0-1" if board.turn == chess.WHITE else "1-0"
    else:
        result = "1/2-1/2"
    rep_ev = rep.summary()
    return records, result, board.fen(), rep_ev


def run_selfplay(games, model_path, model_size, time_limit_ms, depth_cap, max_plies,
                   temperature_moves, temperature, output_dir):
    device = resolve_device()

    job_config = {
        "model_path": model_path,
        "model_size": model_size,
        "games": games,
        "time_limit_ms": time_limit_ms,
        "depth_cap": depth_cap,
        "max_plies": max_plies,
        "temperature_moves": temperature_moves,
        "temperature": temperature,
    }
    from engine.checkpoint_manager import (is_shutdown_requested,
                                             reset_shutdown_flag)
    reset_shutdown_flag()
    job = _JM.create_job("selfplay", job_config, model_path=model_path, target=games)
    job = _JM.get_job(job["job_id"])

    if job["status"] == "COMPLETE":
        print(f"[selfplay] Matching completed job found. Nothing to resume.")
        return job.get("dataset_path")

    # stable archive path per job -> no duplicates dataset_2/_copy on resume
    os.makedirs(output_dir, exist_ok=True)
    output_path = job.get("dataset_path") or os.path.join(
        output_dir, f"selfplay_{job['job_id']}.jsonl")
    # verify real saved games on disk (checkpoint vs data cross-check)
    saved_games = 0
    if os.path.isfile(output_path):
        try:
            with open(output_path, "rb") as _f:
                for _ in _f:
                    saved_games += 1
        except Exception:
            saved_games = 0
    if saved_games != int(job.get("completed") or 0):
        print(f"[resume] Checkpoint mismatch detected", flush=True)
        print(f"[resume] Checkpoint: {int(job.get('completed') or 0)}", flush=True)
        print(f"[resume] Verified data: {saved_games}", flush=True)
        print(f"[resume] Rolling back to {saved_games}", flush=True)
        _JM.update_job_status(job["job_id"], None, completed=saved_games)
        job = _JM.get_job(job["job_id"])

    if (job["completed"] or 0) > 0:
        print(f"[games] Loaded saved games: {job['completed']}", flush=True)
        print(f"[selfplay] Resuming from game {job['completed']}/{games} "
              f"(next: Game #{job['completed'] + 1})", flush=True)

    _JM.update_job_status(job["job_id"], "SELFPLAY_RUNNING",
                          dataset_path=output_path)

    model = load_model_for_selfplay(model_path, model_size, device)
    evaluator = NeuralEvaluator(model, device=device)
    searcher = Searcher(evaluator)

    start_game = int(job["completed"] or 0)
    with open(output_path, "a", encoding="utf-8") as handle:
        for game_idx in range(start_game, games):
            if is_shutdown_requested():
                print(f"\n[shutdown] Graceful stop requested", flush=True)
                _JM.update_job_status(job["job_id"], "INTERRUPTED",
                                      completed=game_idx,
                                      finished_at=time.time())
                print(f"[shutdown] Checkpoint saved: {game_idx}", flush=True)
                print(f"[shutdown] Safe to exit.", flush=True)
                break
            searcher.tt.clear()
            try:
                searcher.orderer.clear()
            except Exception:
                pass
            try:
                records, result, final_fen, rep_ev = play_game(
                    searcher, time_limit_ms, depth_cap, max_plies,
                    temperature_moves, temperature
                )
            except Exception as exc:
                print(f"[game] Game #{game_idx + 1} error: {exc} "
                      f"(not counted, retrying next launch)", flush=True)
                continue
            # only completed games are persisted/counted
            game_record = {
                "game_index": game_idx,
                "result": result,
                "final_fen": final_fen,
                "moves": records,
                "repetition_events": rep_ev,
            }
            handle.write(json.dumps(game_record) + "\n")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except Exception:
                pass
            print(f"[game] Game #{game_idx + 1} saved", flush=True)
            print(f"selfplay game {game_idx + 1}/{games} result {result} plies {len(records)}")

            _JM.update_job_status(
                job["job_id"], None,
                completed=game_idx + 1,
                progress=(game_idx + 1) / max(1, games),
                dataset_path=output_path,
            )
            _JM.save_checkpoint(job["job_id"], "selfplay",
                                {"completed_games": game_idx + 1,
                                 "target": games})
            print(f"[games] Total saved games: {game_idx + 1}", flush=True)

    _job2 = _JM.get_job(job["job_id"])
    if int(_job2.get("completed") or 0) >= games:
        _JM.mark_complete(job["job_id"])
    return output_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=SELFPLAY_GAMES)
    parser.add_argument("--model", type=str, default=CURRENT_MODEL_PATH)
    parser.add_argument("--model-size", type=int, default=100000)
    parser.add_argument("--movetime", type=int, default=SELFPLAY_TIME_LIMIT_MS)
    parser.add_argument("--depth-cap", type=int, default=SELFPLAY_DEPTH_CAP)
    parser.add_argument("--max-plies", type=int, default=SELFPLAY_MAX_PLIES)
    parser.add_argument("--temp-moves", type=int, default=SELFPLAY_TEMPERATURE_MOVES)
    parser.add_argument("--temperature", type=float, default=SELFPLAY_TEMPERATURE)
    parser.add_argument("--output-dir", type=str, default=GAMES_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    run_selfplay(
        games=args.games,
        model_path=args.model,
        model_size=args.model_size,
        time_limit_ms=args.movetime,
        depth_cap=args.depth_cap,
        max_plies=args.max_plies,
        temperature_moves=args.temp_moves,
        temperature=args.temperature,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
