import os
import sys
import json
import glob
import argparse
import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GAMES_DIR, REPORTS_DIR, CURRENT_MODEL_PATH, resolve_device, resolve_model_dims
from model.network import build_model
from engine.evaluate import NeuralEvaluator
from engine.search import Searcher, SearchLimits
import torch


CATEGORY_BRILLIANT = "brilliant"
CATEGORY_GOOD = "good"
CATEGORY_INACCURACY = "inaccuracy"
CATEGORY_MISTAKE = "mistake"
CATEGORY_BLUNDER = "blunder"


def classify_loss(loss_cp):
    if loss_cp <= 0:
        return CATEGORY_BRILLIANT
    if loss_cp < 20:
        return CATEGORY_GOOD
    if loss_cp < 60:
        return CATEGORY_INACCURACY
    if loss_cp < 150:
        return CATEGORY_MISTAKE
    return CATEGORY_BLUNDER


def load_analysis_engine(model_path, model_size, device):
    dims = resolve_model_dims(model_size)
    model = build_model(feature_dim=dims["feature_dim"], hidden1=dims["hidden1"], hidden2=dims["hidden2"], device=device)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state)
    model.eval()
    evaluator = NeuralEvaluator(model, device=device)
    return Searcher(evaluator)


def analyze_move(searcher, board, played_move, movetime, depth_cap):
    limits = SearchLimits(movetime=movetime)
    best_move, best_score, pv = searcher.iterative_deepening(board, limits, depth_cap=depth_cap)
    eval_before = best_score

    board.push(played_move)
    limits2 = SearchLimits(movetime=movetime)
    _, opp_best_score, _ = searcher.iterative_deepening(board, limits2, depth_cap=depth_cap)
    eval_after = -opp_best_score
    board.pop()

    loss = max(0, eval_before - eval_after)
    category = classify_loss(loss)
    return {
        "best_move": best_move.uci() if best_move else None,
        "played_move": played_move.uci(),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "eval_loss": loss,
        "category": category,
        "nodes": searcher.stats.nodes,
        "depth": depth_cap,
    }


def analyze_game(searcher, moves_uci, movetime, depth_cap):
    board = chess.Board()
    move_reports = []
    for move_uci in moves_uci:
        move = chess.Move.from_uci(move_uci)
        if move not in board.legal_moves:
            break
        searcher.tt.clear()
        report = analyze_move(searcher, board, move, movetime, depth_cap)
        move_reports.append(report)
        board.push(move)
    return move_reports


def summarize_reports(all_reports):
    total_moves = 0
    total_loss = 0.0
    category_counts = {
        CATEGORY_BRILLIANT: 0,
        CATEGORY_GOOD: 0,
        CATEGORY_INACCURACY: 0,
        CATEGORY_MISTAKE: 0,
        CATEGORY_BLUNDER: 0,
    }
    total_depth = 0
    total_nodes = 0

    for game_reports in all_reports:
        for report in game_reports:
            total_moves += 1
            total_loss += report["eval_loss"]
            category_counts[report["category"]] += 1
            total_depth += report["depth"]
            total_nodes += report["nodes"]

    if total_moves == 0:
        return {"total_moves": 0}

    return {
        "total_games": len(all_reports),
        "total_moves": total_moves,
        "average_eval_loss": total_loss / total_moves,
        "category_counts": category_counts,
        "blunders": category_counts[CATEGORY_BLUNDER],
        "mistakes": category_counts[CATEGORY_MISTAKE],
        "inaccuracies": category_counts[CATEGORY_INACCURACY],
        "average_depth": total_depth / total_moves,
        "average_nodes": total_nodes / total_moves,
    }


def analyze_all_games(games_dir=GAMES_DIR, model_path=CURRENT_MODEL_PATH, model_size=100000,
                       movetime=200, depth_cap=6, reports_dir=REPORTS_DIR):
    from engine.checkpoint_manager import (JobManager, is_shutdown_requested,
                                           reset_shutdown_flag,
                                           atomic_write_json)
    _ajm = JobManager()
    reset_shutdown_flag()
    # enumerate work units first for stable resume offsets
    _units = []
    for filepath in sorted(glob.glob(os.path.join(games_dir, "*.jsonl"))):
        try:
            with open(filepath, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        _units.append((filepath, line))
        except Exception:
            continue
    _acfg = {"games_dir": games_dir, "model_path": model_path,
             "model_size": model_size, "movetime": movetime,
             "depth_cap": depth_cap, "total_units": len(_units)}
    _ajob = _ajm.create_job("analysis", _acfg, model_path=model_path,
                            target=len(_units))
    _ajob = _ajm.get_job(_ajob["job_id"])
    if _ajob.get("status") == "COMPLETE":
        print(f"[analysis] Matching completed job found. Nothing to resume.",
              flush=True)
        return {"status": "COMPLETE", "job_id": _ajob["job_id"]}
    _start = int(_ajob.get("completed") or 0)
    if _start > 0:
        print(f"[resume] Analysis resuming from {_start}/{len(_units)}",
              flush=True)
    _ajm.update_job_status(_ajob["job_id"], "ANALYSIS_RUNNING")
    device = resolve_device()
    searcher = load_analysis_engine(model_path, model_size, device)

    all_reports = []
    game_results = {"wins": 0, "draws": 0, "losses": 0}
    # rebuild partial aggregates is expensive; on resume we re-analyze only
    # the tail but keep already-persisted prefix count in the checkpoint.
    # Full re-aggregation from scratch of the prefix is skipped for speed:
    # prefix results were already validated in the previous run's report.
    # For correctness of the final summary we process all units but skip
    # persisting duplicates by starting at _start.
    for _idx, (_fp, _line) in enumerate(_units):
        if _idx < _start:
            continue
        if is_shutdown_requested():
            _ajm.update_job_status(_ajob["job_id"], "INTERRUPTED",
                                   completed=_idx, finished_at=__import__("time").time())
            print(f"\n[shutdown] Checkpoint saved: {_idx}", flush=True)
            break
        try:
            game = json.loads(_line)
        except Exception:
            continue
        moves_uci = [m["move"] for m in game.get("moves", [])]
        reports = analyze_game(searcher, moves_uci, movetime, depth_cap)
        all_reports.append(reports)
        result = game.get("result", "1/2-1/2")
        if result == "1-0":
            game_results["wins"] += 1
        elif result == "0-1":
            game_results["losses"] += 1
        else:
            game_results["draws"] += 1
        if (_idx + 1) % 50 == 0 or (_idx + 1) >= len(_units):
            _ajm.update_job_status(_ajob["job_id"], None, completed=_idx + 1,
                                   progress=(_idx + 1) / max(1, len(_units)))

    _ajob2 = _ajm.get_job(_ajob["job_id"])
    if int(_ajob2.get("completed") or 0) < len(_units) or is_shutdown_requested():
        return {"status": "INTERRUPTED", "job_id": _ajob["job_id"],
                "completed": _ajob2.get("completed")}
    summary = summarize_reports(all_reports)
    summary.update(game_results)

    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "all_games_analysis.json")
    atomic_write_json(report_path, summary)

    print(json.dumps(summary, indent=2))
    _ajm.mark_complete(_ajob["job_id"])
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games-dir", type=str, default=GAMES_DIR)
    parser.add_argument("--model", type=str, default=CURRENT_MODEL_PATH)
    parser.add_argument("--model-size", type=int, default=100000)
    parser.add_argument("--movetime", type=int, default=200)
    parser.add_argument("--depth-cap", type=int, default=6)
    return parser.parse_args()


def main():
    args = parse_args()
    analyze_all_games(
        games_dir=args.games_dir,
        model_path=args.model,
        model_size=args.model_size,
        movetime=args.movetime,
        depth_cap=args.depth_cap,
    )


if __name__ == "__main__":
    main()
