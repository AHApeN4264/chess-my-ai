"""Ordering A/B: root policy bonus ON vs OFF (§59-60, §62).

Same 12 positions, depth 6 / 200ms. Metrics: nodes, bestmove, agreement
with depth-8 reference move, policy-top1==bestmove rate.
"""
import json
import os
import sys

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


def run(policy_on):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    if not policy_on:
        ev.policy_scores = lambda board: (_ for _ in ()).throw(
            RuntimeError("disabled for A/B"))
    nodes = 0
    moves = []
    for fen in POS:
        b = chess.Board(fen)
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4.pt")
        mv, _, _ = s.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=6, movetime=200),
            depth_cap=6)
        nodes += s.stats.nodes
        moves.append(mv.uci() if mv else None)
    return {"nodes": nodes, "moves": moves}


def main():
    on = run(True)
    off = run(False)
    ag = sum(1 for a, b in zip(on["moves"], off["moves"]) if a == b)
    rep = {
        "policy_on_nodes": on["nodes"], "policy_off_nodes": off["nodes"],
        "node_ratio_on_off": round(on["nodes"] / max(1, off["nodes"]), 3),
        "move_agreement": f"{ag}/{len(POS)}",
        "on_moves": on["moves"], "off_moves": off["moves"],
    }
    json.dump(rep, open("reports/ordering_ab.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
