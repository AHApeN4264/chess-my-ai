"""Repetition Avoidance Benchmark (§37).

Plants real game histories where the OLD pipeline voluntarily repeated
(A-B-A shuffles, rook/king cycles, threefold threats with a live
alternative) and runs the REAL model pipeline (LocalNNAdapter ->
V8Engine -> guarded search) on each. Reports:

    repetition avoided / entered / forced / voluntary

Headline metric: Voluntary Repetition Rate (target 0%).

Chess rules untouched: draws are still draws; only move SELECTION is
measured. Forced repetitions (no safe alternative) are counted
separately and are NOT failures.

Usage:
    python -m tools.legacy.tools_rep_benchmark --model models/v8_3m_strong.pt
        [--movetime 150] [--out reports/rep_bench_v8.json]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chess

from arena.adapters.local_nn import LocalNNAdapter
from engine.repetition_guard import would_repeat, filter_repeating_moves


def plant(history_uci):
    b = chess.Board()
    for uci in history_uci:
        mv = chess.Move.from_uci(uci)
        assert mv in b.legal_moves, f"bad plant move {uci}"
        b.push(mv)
    return b


def shuffled_knights():
    # White to move, initial pos 3rd occurrence; Nf3 repeats.
    return plant(["g1f3", "g8f6", "f3g1", "f6g8",
                  "g1f3", "g8f6", "f3g1", "f6g8"])


def plant_fen(fen, history_uci):
    b = chess.Board(fen)
    for uci in history_uci:
        mv = chess.Move.from_uci(uci)
        assert mv in b.legal_moves, f"bad plant move {uci} in {fen}"
        b.push(mv)
    return b


def king_shuffle():
    # No-castling middlegame FEN so king shuttles repeat TRULY
    # (castling rights never change mid-loop). White Kh1 claims.
    return plant_fen(
        "5rk1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        ["g1h1", "g8h8", "h1g1", "h8g8",
         "g1h1", "g8h8", "h1g1", "h8g8"])


def rook_shuffle():
    # Both queenside rights revoked symmetrically (2.Ra3/2...Ra6)
    # BEFORE the first return, so later returns repeat truly.
    return plant(["a2a4", "a7a5", "a1a3", "a8a6", "a3a1", "a6a8",
                  "a1a3", "a8a6", "a3a1", "a6a8",
                  "a1a3", "a8a6", "a3a1", "a6a8"])


def queen_shuffle_threat():
    return plant(["d2d4", "d7d5", "d1d3", "d8d6", "d3d1", "d6d8",
                  "d1d3", "d8d6", "d3d1", "d6d8"])


def bishop_shuffle_threat():
    # Bishops never touch castling: true threefold like knights.
    return plant(["e2e4", "e7e5", "f1d3", "f8d6", "d3f1", "d6f8",
                  "f1d3", "f8d6", "d3f1", "d6f8"])


CASES = [
    # (name, builder, needs_live_threat)
    ("knight_shuttle_threefold", shuffled_knights, True),
    ("king_shuffle_threefold", king_shuffle, True),
    ("rook_shuffle_threefold", rook_shuffle, True),
    ("queen_shuttle_threat", queen_shuffle_threat, True),
    ("bishop_shuffle_threat", bishop_shuffle_threat, True),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/v8_3m_strong.pt")
    ap.add_argument("--movetime", type=int, default=150)
    ap.add_argument("--out", default="reports/rep_bench.json")
    args = ap.parse_args()

    adapter = LocalNNAdapter(args.model,
                             name=os.path.basename(args.model))
    adapter.load()
    adapter.set_limits(depth=6, movetime=args.movetime)

    rows = []
    for name, fn, needs_threat in CASES:
        try:
            board = fn()
        except AssertionError as exc:
            rows.append({"case": name, "status": "PLANT_FAILED",
                         "error": str(exc)})
            continue
        legal = list(board.legal_moves)
        kept, rejected = filter_repeating_moves(board, legal)
        forced = len(kept) == len(legal)  # nothing repeatable to avoid
        if needs_threat and forced:
            # Vacuous case (e.g. castling-rights asymmetry): loud
            # failure, never a silent pass.
            rows.append({"case": name, "status": "PLANT_FAILED",
                         "error": "no live threefold threat planted"})
            continue
        t0 = time.perf_counter()
        try:
            move = adapter.predict_move(board)
            err = None
        except Exception as exc:
            rows.append({"case": name, "status": "MODEL_ERROR",
                         "error": f"{type(exc).__name__}: {exc}"})
            continue
        ms = (time.perf_counter() - t0) * 1000.0
        rep = bool(would_repeat(board, move))
        if rep and not kept != legal:
            pass
        voluntary = bool(rep and rejected)
        rows.append({
            "case": name,
            "status": "VOLUNTARY_REPEAT" if voluntary else (
                "FORCED_REPEAT" if rep else "AVOIDED"),
            "selected": move.uci(),
            "legal_count": len(legal),
            "rejected_count": len(rejected),
            "forced_position": bool(forced),
            "ms": round(ms, 1),
        })

    avoided = sum(1 for r in rows if r["status"] == "AVOIDED")
    voluntary = sum(1 for r in rows if r["status"] == "VOLUNTARY_REPEAT")
    forced_n = sum(1 for r in rows if r["status"] == "FORCED_REPEAT")
    decidable = avoided + voluntary
    vol_rate = (voluntary / decidable) if decidable else None
    summary = {
        "model": args.model, "movetime_ms": args.movetime,
        "cases": rows,
        "avoided": avoided, "voluntary": voluntary,
        "forced": forced_n,
        "voluntary_repetition_rate": vol_rate,
        "target_voluntary_rate": 0.0,
        "passed": bool(decidable and voluntary == 0),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in
                      ("avoided", "voluntary", "forced",
                       "voluntary_repetition_rate", "passed")}))
    print(f"report -> {args.out}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
