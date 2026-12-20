"""Search profiler (§199-201): where does time go in a real search?
Splits wall time into eval / movegen+ordering / TT+cache / other by
instrumenting counters + timed sections on a fixed position set.
Writes reports/search_profile.json
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

POS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/v10_10m_v10_4_a05.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--movetime", type=int, default=300)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--out", default="reports/search_profile.json")
    args = ap.parse_args(argv)
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(args.model, device=args.device)
    # wrap evaluator to time eval calls
    t_eval = [0.0, 0]
    orig = ev.evaluate
    orig_batch = ev.evaluate_batch

    def timed_eval(b):
        t0 = time.perf_counter()
        try:
            return orig(b)
        finally:
            t_eval[0] += (time.perf_counter() - t0)
            t_eval[1] += 1

    ev.evaluate = timed_eval
    ev.evaluate_batch = lambda bs: orig_batch(bs)
    import engine.search as S
    t_order = [0.0, 0]
    orig_order = S.MoveOrderer.order_moves

    def timed_order(self, board, moves, ply, hm, color):
        t0 = time.perf_counter()
        try:
            return orig_order(self, board, moves, ply, hm, color)
        finally:
            t_order[0] += (time.perf_counter() - t0)
            t_order[1] += 1

    S.MoveOrderer.order_moves = timed_order
    tot = {"wall": 0.0, "nodes": 0, "qnodes": 0}
    for fen in POS:
        s = Searcher(ev, hash_size_mb=16, model_path=args.model)
        t0 = time.perf_counter()
        s.iterative_deepening(chess.Board(fen).copy(stack=True),
                              SearchLimits(depth=args.depth,
                                           movetime=args.movetime),
                              depth_cap=args.depth)
        tot["wall"] += time.perf_counter() - t0
        tot["nodes"] += s.stats.nodes
        tot["qnodes"] += s.stats.qnodes
    rep = {
        "nodes": tot["nodes"], "qnodes": tot["qnodes"],
        "qshare": round(tot["qnodes"] / max(1, tot["nodes"]), 3),
        "eval_s": round(t_eval[0], 3), "eval_calls": t_eval[1],
        "eval_share": round(t_eval[0] / max(1e-9, tot["wall"]), 3),
        "order_s": round(t_order[0], 3), "order_calls": t_order[1],
        "order_share": round(t_order[0] / max(1e-9, tot["wall"]), 3),
        "wall_s": round(tot["wall"], 3),
        "other_share": round(1.0 - t_eval[0] / max(1e-9, tot["wall"])
                             - t_order[0] / max(1e-9, tot["wall"]), 3),
    }
    import json
    rep["model"] = args.model
    rep["device"] = args.device
    json.dump(rep, open(args.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
