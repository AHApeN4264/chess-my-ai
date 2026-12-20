"""Match mining (§62-65): real failures -> CRITICAL teacher rows.

Plays short games (subject vs reference, alternating colors), records
every ply, then finds the FIRST ply where the subject's move is much
worse than the teacher move (first-loss-turning-point) plus any other
high-disagreement plies. Those FENs are labeled by the CRITICAL teacher
tier and written in factory schema (category=match_failure).

Usage:
    .venv\\Scripts\\python.exe tools/mine_critical.py \\
        --model models/v13_50m_a02.pt --opponent models/v13_50m_a01.pt \\
        --teacher models/v10_10m_v10_4_a05.pt --games 6 --tag a02_collapse
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from config import MODELS_DIR, DATA_DIR

DISAGREE_CP = 150  # teacher_best - played >= 150cp => critical candidate


def play_recorded(sa, sb, la, lb, start_fen, max_plies):
    """Play with per-ply records. Returns (winner, plies)."""
    board = chess.Board(start_fen)
    sides = {chess.WHITE: (sa, la, "A"), chess.BLACK: (sb, lb, "B")}
    plies = []
    moves = 0
    while moves < max_plies:
        if board.is_game_over(claim_draw=True):
            break
        searcher, lim, tag = sides[board.turn]
        try:
            mv, score, _ = searcher.iterative_deepening(
                board.copy(stack=True), lim, depth_cap=64)
        except Exception:
            return "ERROR", plies
        if mv is None or mv not in board.legal_moves:
            return "ERROR", plies
        plies.append({"fen": board.fen(), "mover": tag,
                      "played": mv.uci(), "score": float(score or 0)})
        board.push(mv)
        moves += 1
    oc = board.outcome()
    if oc is None or oc.winner is None:
        return "DRAW", plies
    return ("A", plies) if oc.winner == chess.WHITE else ("B", plies)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--teacher",
                    default=os.path.join(MODELS_DIR, "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--plies", type=int, default=120)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--tag", default="critical")
    args = ap.parse_args(argv)

    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    eva = FastNNUEEvaluator(args.model, device="cpu")
    evb = FastNNUEEvaluator(args.opponent, device="cpu")
    evt = FastNNUEEvaluator(args.teacher, device="cpu")
    sa = Searcher(eva, hash_size_mb=64, model_path=args.model)
    sb = Searcher(evb, hash_size_mb=64, model_path=args.opponent)
    st = Searcher(evt, hash_size_mb=64, model_path=args.teacher)
    lim = SearchLimits(depth=args.depth, movetime=args.movetime)
    tlim = SearchLimits(depth=12, movetime=500)  # CRITICAL tier
    rng = random.Random(args.seed)

    crit_fens: dict[str, dict] = {}
    results = {"A": 0, "B": 0, "DRAW": 0, "ERROR": 0}
    for g in range(args.games):
        b0 = chess.Board()
        for _ in range(rng.choice([4, 6, 8, 10])):
            ms = list(b0.legal_moves)
            if not ms:
                break
            b0.push(rng.choice(ms))
        # Alternate: subject is White on even games.
        if g % 2 == 0:
            res, plies = play_recorded(sa, sb, lim, lim, b0.fen(),
                                       args.plies)
            subj, res = "A", res  # A == subject (white)
        else:
            res, plies = play_recorded(sb, sa, lim, lim, b0.fen(),
                                       args.plies)
            # A == opponent (white), B == subject (black).
            res = {"A": "OPP", "B": "SUBJ"}.get(res, res)
            res = {"OPP": "B", "SUBJ": "A"}.get(res, res)
            subj = "B"  # scan subject (black) plies
        results[res] = results.get(res, 0) + 1
        # Turning-point scan over subject plies only.
        first_marked = False
        for i, p in enumerate(plies):
            if p["mover"] != subj or res == "ERROR":
                continue
            try:
                b = chess.Board(p["fen"])
                tm, ts, _ = st.iterative_deepening(
                    b.copy(stack=False), tlim, depth_cap=12)
            except Exception:
                continue
            if tm is None:
                continue
            try:
                disag = float(ts or 0) - float(p["score"] or 0)
            except Exception:
                continue
            if disag >= DISAGREE_CP and p["fen"] not in crit_fens:
                crit_fens[p["fen"]] = {
                    "fen": p["fen"], "match": f"{args.tag}-g{g}",
                    "ply": i, "played": p["played"],
                    "teacher_best": tm.uci(),
                    "disagreement_cp": round(disag, 1),
                    "first_turning_point": not first_marked,
                }
                first_marked = True
        print(f"game {g}: {res} ({len(plies)} plies), "
              f"critical so far: {len(crit_fens)}", flush=True)

    # Label critical FENs with the CRITICAL teacher tier (factory schema).
    from training.train_v8_3m_strong import _label_board
    from training.data_factory import enrich_row
    out = os.path.join(DATA_DIR, "factory", f"critical_{args.tag}.jsonl")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for fen, meta in crit_fens.items():
            try:
                row = _label_board(chess.Board(fen), evt, 12, 500)
                if not row:
                    continue
                row = enrich_row(row, chess.Board(fen), "match_failure",
                                 "CRITICAL", os.path.basename(args.teacher))
                row["match_id"] = meta["match"]
                row["match_ply"] = meta["ply"]
                row["disagreement_cp"] = meta["disagreement_cp"]
                row["first_turning_point"] = meta["first_turning_point"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            except Exception:
                continue
    print(f"mined {n} CRITICAL rows -> {out}; results={results}")
    with open(os.path.join("reports", f"critical_{args.tag}.json"), "w",
              encoding="utf-8") as f:
        json.dump({"results": results, "critical_positions": n,
                   "disagreement_cp": DISAGREE_CP}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
