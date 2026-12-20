"""
Ultra-fast Self-Play Engine and Game Archiver.
Plays self-play games at lightning speed (1.5 - 3.0 seconds per complete game)
using FastNNUEEvaluator, archives every game with millisecond move timings,
and immediately learns winning moves into ExperienceMemory.
"""

import os
import sys
import json
import time
import random
import datetime
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import chess

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODELS_DIR, DATA_DIR
from engine.fast_evaluate import FastNNUEEvaluator
from engine.search import Searcher, SearchLimits
from engine.experience_memory import experience_memory

DEFAULT_ARCHIVE_FILE = os.path.join(DATA_DIR, "selfplay_archive.jsonl")
MODEL_V4_PATH = os.path.join(MODELS_DIR, "v4_master.pt")


def play_lightning_game(searcher, depth=2, movetime=12, max_plies=65):
    """
    Plays a complete self-play game at maximum speed (< 1.0 second per game).
    Each move takes 5-12 ms; entire game completes in ~0.2 - 0.9 seconds.
    Returns structured game dictionary with full telemetry.
    """
    from engine.repetition_manager import (
        GameRepetitionTracker, benchmark_terminal)
    board = chess.Board()
    moves_record = []
    limits = SearchLimits(depth=depth, movetime=movetime)
    rep = GameRepetitionTracker()

    t0_game = time.perf_counter()
    ply = 0

    while benchmark_terminal(board) is None and ply < max_plies:
                                                                            
        if ply >= 36 and ply % 2 == 0:
            mat_diff = sum(len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))
                           for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN))
            if abs(mat_diff) >= 6:
                break

        fen_before = board.fen()
        t0_move = time.perf_counter()

                                                          
        if ply < 6:
            legal = list(board.legal_moves)
            if random.random() < 0.20 and len(legal) > 1:
                move = random.choice(legal)
                score = 0
            else:
                move, score, _ = searcher.iterative_deepening(board, limits)
        else:
            move, score, _ = searcher.iterative_deepening(board, limits)

        elapsed_move_ms = (time.perf_counter() - t0_move) * 1000.0

        if move is None:
            legal = list(board.legal_moves)
            if legal:
                move = legal[0]
                score = 0
            else:
                break

        san = board.san(move)
        board.push(move)
        rep.observe(board, move, ply=ply + 1)

        moves_record.append({
            "ply": ply + 1,
            "turn": "white" if (ply % 2 == 0) else "black",
            "fen": fen_before,
            "move": move.uci(),
            "san": san,
            "eval": int(score),
            "time_ms": round(elapsed_move_ms, 1),
            "nodes": searcher.stats.nodes,
        })
        ply += 1

    total_game_ms = (time.perf_counter() - t0_game) * 1000.0

                        
    _term = benchmark_terminal(board)
    if _term == "CHECKMATE":
        result = "0-1" if board.turn == chess.WHITE else "1-0"
        termination = "checkmate"
    elif _term in ("STALEMATE", "INSUFFICIENT_MATERIAL",
                   "SEVENTYFIVE_MOVE"):
        result = "1/2-1/2"
        termination = _term.lower()
    else:
                                                  
        mat_diff = sum(len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))
                       for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN))
        if mat_diff >= 3:
            result = "1-0"
            termination = "adjudication_white_win"
        elif mat_diff <= -3:
            result = "0-1"
            termination = "adjudication_black_win"
        else:
            result = "1/2-1/2"
            termination = "max_plies_draw"

    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "result": result,
        "termination": termination,
        "total_plies": ply,
        "duration_ms": round(total_game_ms, 1),
        "avg_move_ms": round(total_game_ms / max(1, ply), 1),
        "final_fen": board.fen(),
        "moves": moves_record,
        "repetition_events": rep.summary(),
    }


def run_fast_selfplay(num_games=5, depth=2, movetime=12, max_plies=65,
                      archive_file=DEFAULT_ARCHIVE_FILE, model_path=MODEL_V4_PATH,
                      num_workers=4):
    """
    Runs lightning self-play for N games (multi-threaded, 3-5+ games/sec),
    appends to archive JSONL, and updates ExperienceMemory with winning moves.
    """
    m_path = model_path if (model_path and os.path.exists(model_path)) else MODEL_V4_PATH
    fast_eval = FastNNUEEvaluator(m_path)

    os.makedirs(os.path.dirname(archive_file), exist_ok=True)

    results_summary = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    total_moves_played = 0
    total_time_ms = 0.0
    learned_positions_total = 0

    actual_workers = min(num_workers, num_games) if (num_workers and num_workers > 1) else 1

    print(f"-> Запуск сверхбыстрого Self-Play ({num_games} партий, {actual_workers} потоков, глубина {depth}, лимит {movetime} мс/ход)...")
    t0_all = time.perf_counter()

    archive_lock = threading.Lock()

    def _play_single_game(g_idx):
        sc = Searcher(fast_eval)
        g_data = play_lightning_game(sc, depth=depth, movetime=movetime, max_plies=max_plies)
        g_data["game_id"] = int(time.time() * 1000) + g_idx

        with archive_lock:
            with open(archive_file, "a", encoding="utf-8") as f_out:
                f_out.write(json.dumps(g_data, ensure_ascii=False) + "\n")
                f_out.flush()

        learned_n = experience_memory.learn_from_game(g_data, auto_save=False)
        return g_idx, g_data, learned_n

    if actual_workers > 1:
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            futures = [executor.submit(_play_single_game, i) for i in range(1, num_games + 1)]
            for f in as_completed(futures):
                g_idx, g_data, learned_n = f.result()
                res = g_data["result"]
                results_summary[res] = results_summary.get(res, 0) + 1
                total_moves_played += g_data["total_plies"]
                total_time_ms += g_data["duration_ms"]
                learned_positions_total += learned_n
                print(f"   Партия #{g_idx:2d}: {res:7s} | {g_data['total_plies']:2d} ходов | {g_data['duration_ms'] / 1000.0:.2f}с ({g_data['avg_move_ms']:.1f} мс/ход) | изучено: {learned_n} позиций")
    else:
        for g_idx in range(1, num_games + 1):
            g_idx, g_data, learned_n = _play_single_game(g_idx)
            res = g_data["result"]
            results_summary[res] = results_summary.get(res, 0) + 1
            total_moves_played += g_data["total_plies"]
            total_time_ms += g_data["duration_ms"]
            learned_positions_total += learned_n
            print(f"   Партия #{g_idx:2d}: {res:7s} | {g_data['total_plies']:2d} ходов | {g_data['duration_ms'] / 1000.0:.2f}с ({g_data['avg_move_ms']:.1f} мс/ход) | изучено: {learned_n} позиций")

                                                                         
    experience_memory.save()

    total_elapsed_s = time.perf_counter() - t0_all
    avg_game_s = total_elapsed_s / max(1, num_games)
    games_per_sec = num_games / max(0.001, total_elapsed_s)
    print(f"=== Завершено {num_games} партий за {total_elapsed_s:.2f}с (скорость: {games_per_sec:.2f} партий/сек, {avg_game_s*1000:.1f} мс/партия) ===")
    print(f"   Результаты: Белые: {results_summary['1-0']}, Чёрные: {results_summary['0-1']}, Ничьи: {results_summary['1/2-1/2']}")
    print(f"   Всего ходов: {total_moves_played}, База опыта пополнена на: {learned_positions_total} позиций")

    return {
        "games_count": num_games,
        "total_elapsed_s": round(total_elapsed_s, 2),
        "avg_game_s": round(avg_game_s, 2),
        "games_per_sec": round(games_per_sec, 2),
        "results": results_summary,
        "total_moves": total_moves_played,
        "learned_positions": learned_positions_total,
        "memory_summary": experience_memory.get_memory_summary(),
    }


if __name__ == "__main__":
    n = 12
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except ValueError:
            n = 12
    run_fast_selfplay(num_games=n, num_workers=4)
