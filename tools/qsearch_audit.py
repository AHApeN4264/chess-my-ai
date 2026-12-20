"""QSearch audit (§40-44, §46-48): classify qnodes, qdepth distribution,
delta-pruning effect. Writes reports/qsearch_audit.json
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess
import json

POS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
]


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4_a06.pt", device="cpu")
    import engine.search as S
    calls = {"cap": 0, "chk": 0, "pro": 0, "maxq": 0, "stand": 0}
    orig_q = S.Searcher.quiescence

    def wrapped(self, board, alpha, beta, ply, qdepth):
        calls["maxq"] = max(calls["maxq"], qdepth)
        calls["stand"] += 1
        if board.is_check():
            calls["chk"] += 1
        else:
            try:
                ncap = sum(1 for _ in board.generate_legal_captures())
            except Exception:
                ncap = 0
            calls["cap"] += ncap
            try:
                if any(m.promotion for m in board.generate_legal_moves()):
                    calls["pro"] += 1
            except Exception:
                pass
        return orig_q(self, board, alpha, beta, ply, qdepth)

    S.Searcher.quiescence = wrapped
    tot_nodes = tot_q = 0
    for fen in POS:
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4_a06.pt")
        s.iterative_deepening(chess.Board(fen).copy(stack=True),
                              SearchLimits(depth=6, movetime=250),
                              depth_cap=6)
        tot_nodes += s.stats.nodes
        tot_q += s.stats.qnodes
    S.Searcher.quiescence = orig_q
    rep = {"nodes": tot_nodes, "qnodes": tot_q,
           "qshare": round(tot_q / max(1, tot_nodes), 3),
           "qstand_pat_calls": calls["stand"],
           "capture_candidates_total": calls["cap"],
           "in_check_nodes": calls["chk"],
           "promo_nodes": calls["pro"],
           "max_qdepth_seen": calls["maxq"]}
    json.dump(rep, open("reports/qsearch_audit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
