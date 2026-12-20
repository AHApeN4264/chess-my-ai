"""SEE-prune A/B (§41-42, §44): quiescence with/without SEE prune.
Same weights, budget. Metrics: nodes, qnodes, V8 agreement, mate 8/8.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

POS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    "r1bq1rk1/pp1pppbp/2np1np1/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQ - 0 9",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2bqkbn1/2pppppr/4n3/p1P5/3P4/5NP1/PP2PPBP/RNBQ1RK1 w - - 0 9",
]


def run(flag):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
    nodes = qn = 0
    moves = []
    for fen in POS:
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4_a06.pt")
        s.use_see_prune = flag
        mv, _, _ = s.iterative_deepening(
            chess.Board(fen).copy(stack=True),
            SearchLimits(depth=6, movetime=250), depth_cap=6)
        nodes += s.stats.nodes
        qn += s.stats.qnodes
        moves.append(mv.uci() if mv else None)
    return {"nodes": nodes, "qnodes": qn,
            "qshare": round(qn / max(1, nodes), 3), "moves": moves}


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
    for tag, flag in (("baseline", False), ("see_prune", True)):
        r = run(flag)
        ag = sum(1 for a, b in zip(r["moves"], refs) if a == b)
        r["agree_vs_v8ref"] = f"{ag}/{len(POS)}"
        out[tag] = r
    # tactical safety: mate suite must stay 8/8
    from tools.scorecard_v10_4 import MATE_SUITE
    for tag, flag in (("baseline", False), ("see_prune", True)):
        ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
        ok = 0
        for fen, _ in MATE_SUITE:
            b = chess.Board(fen)
            mates = []
            for m in b.legal_moves:
                c = b.copy(stack=False)
                c.push(m)
                if c.is_checkmate():
                    mates.append(m)
            s = Searcher(ev, hash_size_mb=16,
                         model_path="models/v10_10m_v10_4_a06.pt")
            s.use_see_prune = flag
            mv, _, _ = s.iterative_deepening(
                b.copy(stack=True), SearchLimits(depth=4, movetime=150),
                depth_cap=4)
            if mates:
                ok += (mv in mates)
            else:
                ok += (mv in b.legal_moves)
        out[tag]["mate"] = f"{ok}/{len(MATE_SUITE)}"
    json.dump(out, open("reports/see_ab.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
