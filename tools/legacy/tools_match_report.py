"""Quality match report (§38-39): wins/losses/draws + termination mix.

Runs a small honest match (no fallback, invalid/error never wins) and
then REPLAYS every stored game from the DB to classify how draws
happened: threefold repetition, fifty-move, stalemate, insufficient
material, max-plies. Draws are never reclassified (rules intact) — the
report only shows WHERE they come from so voluntary shuffles cannot
hide inside a draw count.

Usage:
    python -m tools.legacy.tools_match_report --a models/v8_3m_strong.pt
        --b models/target_100k.pt --games 20 --out reports/quality_v8.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess

from arena.adapters.local_nn import LocalNNAdapter
from arena.benchmark import ParallelMatchRunner, MatchConfig
from arena.store import ArenaStore


def classify(initial_fen: str, moves_uci: str) -> str:
    # Benchmark taxonomy (§30): threefold/fivefold/fifty NEVER terminate;
    # the suffix _WOULD_STOP records what standard rules would have said.
    from engine.repetition_manager import (
        benchmark_terminal, standard_terminal)
    b = chess.Board(initial_fen)
    for uci in (moves_uci or "").split():
        try:
            mv = chess.Move.from_uci(uci)
        except Exception:
            return "UNREPLAYABLE"
        if mv not in b.legal_moves:
            return "UNREPLAYABLE"
        b.push(mv)
    term = benchmark_terminal(b)
    if term is not None:
        return term
    std = standard_terminal(b)
    if std in ("THREEFOLD_REPETITION", "FIVEFOLD_REPETITION",
               "FIFTY_MOVE"):
        return std + "_WOULD_STOP"
    if std is not None:
        return std
    return "MAX_PLIES_OR_OPEN"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--movetime", type=int, default=50)
    ap.add_argument("--max-plies", type=int, default=120)
    ap.add_argument("--workers", default="4")
    ap.add_argument("--out", default="reports/quality_report.json")
    args = ap.parse_args()

    a = LocalNNAdapter(args.a, name="A"); a.load()
    b = LocalNNAdapter(args.b, name="B"); b.load()
    try:
        workers: object = int(args.workers)
    except (TypeError, ValueError):
        workers = args.workers
    cfg = MatchConfig(games=args.games, max_plies=args.max_plies,
                      depth=args.depth, movetime_ms=args.movetime)
    store = ArenaStore()
    t0 = time.perf_counter()
    runner = ParallelMatchRunner(a, b, cfg, workers=workers, store=store)
    out = runner.run()
    wall = time.perf_counter() - t0
    series = out.get("series_id", "")

    # replay stored games of this series
    import sqlite3
    terms: dict = {}
    draws_terms: dict = {}
    n_replayed = 0
    try:
        con = sqlite3.connect(store.path)
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT initial_fen, moves_uci, result FROM games "
            "WHERE series_id=?", (series,)).fetchall()
        for r in rows:
            t = classify(r["initial_fen"], r["moves_uci"])
            terms[t] = terms.get(t, 0) + 1
            if (r["result"] or "").upper() == "DRAW":
                draws_terms[t] = draws_terms.get(t, 0) + 1
            n_replayed += 1
        con.close()
    except Exception as exc:
        terms = {"STORE_READ_FAILED": str(exc)}

    valid = runner.wins + runner.losses + runner.draws
    report = {
        "a": args.a, "b": args.b, "games": args.games,
        "wins": runner.wins, "losses": runner.losses,
        "draws": runner.draws,
        "win_rate": round(runner.wins / valid, 4) if valid else 0.0,
        "invalid": runner.invalid, "errors": runner.errors,
        "fallback": 0,
        "termination_mix": terms,
        "draw_terminations": draws_terms,
        "repetition_events": int(getattr(
            runner, "repetition_events", 0)),
        "threefold_events": int(getattr(
            runner, "threefold_events", 0)),
        "fivefold_events": int(getattr(
            runner, "fivefold_events", 0)),
        "cycle_events": int(getattr(runner, "cycle_events", 0)),
        "shuffle_events": int(getattr(runner, "shuffle_events", 0)),
        "max_length_games": int(getattr(
            runner, "max_plies_games", 0)),
        "replayed": n_replayed,
        "wall_s": round(wall, 1),
        "series_id": series,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
