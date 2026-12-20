"""Ordering A/B judged: policy ON vs OFF vs V8-depth8 reference."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
from tools.ordering_ab import POS


def search(ev_path, fen, depth, mt):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(ev_path, device="cpu")
    s = Searcher(ev, hash_size_mb=16, model_path=ev_path)
    mv, sc, _ = s.iterative_deepening(
        chess.Board(fen).copy(stack=True),
        SearchLimits(depth=depth, movetime=mt), depth_cap=depth)
    return (mv.uci() if mv else None), s.stats.nodes


def main():
    ref_moves = []
    for fen in POS:
        m, _ = search("models/v8_3m_strong.pt", fen, 8, 800)
        ref_moves.append(m)
    res = {}
    for tag, pol in (("on", True), ("off", False)):
        from engine.fast_evaluate import FastNNUEEvaluator
        from engine.search import Searcher, SearchLimits
        ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
        if not pol:
            ev.policy_scores = lambda board: (_ for _ in ()).throw(
                RuntimeError("disabled"))
        ag = nd = 0
        for fen, rm in zip(POS, ref_moves):
            s = Searcher(ev, hash_size_mb=16,
                         model_path="models/v10_10m_v10_4.pt")
            mv, _, _ = s.iterative_deepening(
                chess.Board(fen).copy(stack=True),
                SearchLimits(depth=6, movetime=200), depth_cap=6)
            nd += s.stats.nodes
            ag += ((mv.uci() if mv else None) == rm)
        res[tag] = {"agree_vs_v8ref": f"{ag}/{len(POS)}", "nodes": nd}
    rep = {"reference": "v8_3m_strong depth8", "ref_moves": ref_moves, **res}
    json.dump(rep, open("reports/ordering_ab_judged.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
