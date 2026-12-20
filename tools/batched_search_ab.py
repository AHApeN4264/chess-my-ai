"""Frontier batch-ordering A/B (§41, §44, §54): classic vs batched-frontier.

Same weights, same budget. Metrics: nodes, completed depth proxy,
V8-reference agreement, leaf_batch_calls>0 proof (§131), wall time.
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

POS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    "r1bq1rk1/pp1pppbp/2np1np1/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQ - 0 9",
    "8/8/8/3k4/8/8/3PK3/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2bqkbn1/2pppppr/4n3/p1P5/3P4/5NP1/PP2PPBP/RNBQ1RK1 w - - 0 9",
]


def run(flag):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a05.pt", device="cpu")
    nodes = lbc = lbp = fmc = cut = 0
    moves = []
    t0 = time.perf_counter()
    for fen in POS:
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4_a05.pt")
        s.use_frontier_batch = flag
        mv, _, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=6, movetime=200), depth_cap=6)
        nodes += s.stats.nodes
        lbc += s.stats.leaf_batch_calls
        lbp += s.stats.leaf_batch_positions
        fmc += s.stats.first_move_cutoffs
        cut += s.stats.cutoffs
        moves.append(mv.uci() if mv else None)
    return {"nodes": nodes, "leaf_batch_calls": lbc,
            "leaf_batch_positions": lbp,
            "avg_batch": round(lbp / max(1, lbc), 1),
            "first_move_cutoff_rate": round(fmc / max(1, cut), 3),
            "moves": moves, "wall_s": round(time.perf_counter() - t0, 2)}


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev8 = FastNNUEEvaluator("models/v8_3m_strong.pt", device="cpu")
    refs = []
    for fen in POS:
        s = Searcher(ev8, hash_size_mb=16,
                     model_path="models/v8_3m_strong.pt")
        mv, _, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=8, movetime=800), depth_cap=8)
        refs.append(mv.uci() if mv else None)
    out = {}
    for tag, flag in (("classic", False), ("batched", True)):
        r = run(flag)
        ag = sum(1 for a, b in zip(r["moves"], refs) if a == b)
        r["agree_vs_v8ref"] = f"{ag}/{len(POS)}"
        out[tag] = r
    json.dump(out, open("reports/batched_search_ab.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
