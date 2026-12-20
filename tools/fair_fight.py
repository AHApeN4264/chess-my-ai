"""Asymmetric-limit fair fights (§81-82): weights vs engine separation.

Modes:
  time_odds   : A gets depth da/movetime mta, B gets db/mtb
  Example: V10 depth8/1000ms vs 100K depth6/200ms — do better weights win
  when the clock no longer starves them?
Writes reports/fair_fight_<tag>.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess


def play_pair(a, b, lim_a, lim_b, start_fen, max_plies, game_id):
    from engine.search import SearchLimits
    board = chess.Board(start_fen)
    sides = {chess.WHITE: a, chess.BLACK: b}
    lims = {chess.WHITE: lim_a, chess.BLACK: lim_b}
    moves = 0
    while moves < max_plies:
        term = None
        if board.is_checkmate() or board.is_stalemate() \
                or board.is_insufficient_material():
            term = True
        if term:
            break
        side = sides[board.turn]
        try:
            mv, _, _ = side["searcher"].iterative_deepening(
                board.copy(stack=True), lims[board.turn], depth_cap=64)
        except Exception:
            return "ERROR", moves, board.fen()
        if mv is None or mv not in board.legal_moves:
            return "ERROR", moves, board.fen()
        board.push(mv)
        moves += 1
    oc = board.outcome()
    if oc is None or oc.winner is None:
        return "DRAW", moves, board.fen()
    return ("A" if (oc.winner == chess.WHITE) == (True) else "B",
            moves, board.fen())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--da", type=int, default=8)
    ap.add_argument("--mta", type=int, default=1000)
    ap.add_argument("--db", type=int, default=6)
    ap.add_argument("--mtb", type=int, default=200)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--plies", type=int, default=160)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--tag", default="fair")
    args = ap.parse_args()
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    eva = FastNNUEEvaluator(args.a, device="cpu")
    evb = FastNNUEEvaluator(args.b, device="cpu")
    A = {"searcher": Searcher(eva, hash_size_mb=64, model_path=args.a)}
    B = {"searcher": Searcher(evb, hash_size_mb=64, model_path=args.b)}
    la = SearchLimits(depth=args.da, movetime=args.mta)
    lb = SearchLimits(depth=args.db, movetime=args.mtb)
    import random
    rng = random.Random(args.seed)
    res = {"A": 0, "B": 0, "DRAW": 0, "ERROR": 0, "games": []}
    for g in range(args.games):
        # random opening: 4-10 plies from startpos
        b0 = chess.Board()
        for _ in range(rng.choice([4, 6, 8, 10])):
            ms = list(b0.legal_moves)
            if not ms:
                break
            b0.push(rng.choice(ms))
        fen = b0.fen()
        if g % 2 == 0:
            r, n, f = play_pair(A, B, la, lb, fen, args.plies, g)
            # A is white
            key = {"A": "A", "B": "B", "DRAW": "DRAW", "ERROR": "ERROR"}[r]
        else:
            r, n, f = play_pair(B, A, lb, la, fen, args.plies, g)
            key = {"A": "B", "B": "A", "DRAW": "DRAW", "ERROR": "ERROR"}[r]
        res[key] += 1
        res["games"].append({"n": g, "winner": key, "plies": n})
        print(f"game {g}: {key} ({n} plies)", flush=True)
    out = {"a": args.a, "b": args.b, "limits_a": [args.da, args.mta],
           "limits_b": [args.db, args.mtb], **{k: v for k, v in res.items()
                                               if k != "games"}}
    json.dump({**out, "games": res["games"]},
              open(f"reports/fair_fight_{args.tag}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
