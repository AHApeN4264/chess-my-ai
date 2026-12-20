import os
import sys
import time
import argparse
import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import resolve_model_dims, CURRENT_MODEL_PATH
from model.network import build_model
from model.features import board_to_tensor, batch_boards_to_tensor
from engine.evaluate import NeuralEvaluator
from engine.search import Searcher, SearchLimits


def random_positions(count):
    boards = []
    board = chess.Board()
    boards.append(board.copy())
    for _ in range(count - 1):
        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over():
            board = chess.Board()
            legal_moves = list(board.legal_moves)
        import random
        move = random.choice(legal_moves)
        board.push(move)
        boards.append(board.copy())
    return boards


def benchmark_inference(model, device, iterations=2000):
    board = chess.Board()
    evaluator = NeuralEvaluator(model, device=device)
    start = time.perf_counter()
    for _ in range(iterations):
        evaluator.evaluate(board)
    elapsed = time.perf_counter() - start
    return iterations / elapsed, elapsed


def benchmark_batch_inference(model, device, batch_size=1024, iterations=20):
    boards = random_positions(batch_size)
    evaluator = NeuralEvaluator(model, device=device)
    start = time.perf_counter()
    for _ in range(iterations):
        evaluator.evaluate_batch(boards)
    elapsed = time.perf_counter() - start
    total_positions = batch_size * iterations
    return total_positions / elapsed, elapsed


def benchmark_search(model, device, movetime=1000, depth_cap=None):
    evaluator = NeuralEvaluator(model, device=device)
    searcher = Searcher(evaluator)
    board = chess.Board()
    limits = SearchLimits(movetime=movetime)
    start = time.perf_counter()
    move, score, pv = searcher.iterative_deepening(board, limits, depth_cap=depth_cap)
    elapsed = time.perf_counter() - start
    nps = searcher.stats.nodes / elapsed if elapsed > 0 else 0
    return {
        "move": move.uci() if move else None,
        "score": score,
        "nodes": searcher.stats.nodes,
        "nps": nps,
        "elapsed": elapsed,
    }


def memory_usage_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return None


def run_benchmark(model_size=100000, model_path=None, devices=None, _job_id=None):
    from engine.checkpoint_manager import JobManager as _BMJM
    _bmjm = _BMJM()
    _bcfg = {"model_size": model_size, "model_path": str(model_path),
             "devices": list(devices) if devices else None}
    _bjob = _bmjm.create_job("benchmark", _bcfg, model_path=str(model_path),
                             target=3)
    _bjob = _bmjm.get_job(_bjob["job_id"])
    if _bjob.get("status") == "COMPLETE":
        print(f"[benchmark] Matching completed job found. Nothing to resume.",
              flush=True)
        return {"status": "COMPLETE", "job_id": _bjob["job_id"]}
    _bmjm.update_job_status(_bjob["job_id"], "BENCHMARK_RUNNING")
    _done_steps = int(_bjob.get("completed") or 0)
    print(f"[benchmark] Job ID: {_bjob['job_id']} resume_from={_done_steps}",
          flush=True)
    dims = resolve_model_dims(model_size)
    results = {}
    device_list = devices if devices else (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])

    step = _done_steps
    for device in device_list:
        model = build_model(feature_dim=dims["feature_dim"], hidden1=dims["hidden1"],
                             hidden2=dims["hidden2"], device=device)
        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device,
                                    weights_only=False)
            state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state)
        model.eval()

        single_nps, single_elapsed = benchmark_inference(model, device)
        batch_nps, batch_elapsed = benchmark_batch_inference(model, device)
        search_result = benchmark_search(model, device)

        results[device] = {
            "single_inference_positions_per_sec": single_nps,
            "batch_inference_positions_per_sec": batch_nps,
            "search": search_result,
            "ram_mb": memory_usage_mb(),
            "vram_mb": (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else None,
            "num_parameters": model.num_parameters(),
        }
        step += 1
        _bmjm.update_job_status(_bjob["job_id"], None, completed=step,
                                progress=step / max(1, len(device_list)))

    _bmjm.mark_complete(_bjob["job_id"])
    results["job_id"] = _bjob["job_id"]
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", type=int, default=100000)
    parser.add_argument("--model", type=str, default=CURRENT_MODEL_PATH)
    parser.add_argument("--devices", nargs="+", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    results = run_benchmark(model_size=args.model_size, model_path=args.model, devices=args.devices)
    for device, metrics in results.items():
        print(device, metrics)


if __name__ == "__main__":
    main()
