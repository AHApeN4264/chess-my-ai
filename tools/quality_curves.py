"""Strength-vs-time curves (§99-108): teacher agreement @50/100/200/500/
1000/2000ms for a04 vs 100K (+V10.3 ref). Crossover point, model-size
cost, quality compensation verdict (§105-107).
Teacher = v8 depth-8 move (fixed reference for all budgets).
Writes reports/quality_curves.json
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess

POS = [
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    "r1bq1rk1/pp1pppbp/2np1np1/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQ - 0 9",
    "8/8/8/3k4/8/8/3PK3/8 w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2bqkbn1/2pppppr/4n3/p1P5/3P4/5NP1/PP2PPBP/RNBQ1RK1 w - - 0 9",
    "r3k2r/pp1q1ppp/2n1pn2/3p1b2/3P1B2/2P2P2/PP1N1PP1/R2Q1RK1 w kq - 5 8",
    "2kr3r/pp1b1ppp/2n1pn2/q1p5/2B1P3/2N2P2/PPPQ2PP/2KR3R w - - 8 12",
]
BUDGETS = [50, 100, 200, 500, 1000, 2000]
MODELS = {"a04": "models/v10_10m_v10_4_a04.pt",
          "100k": "models/target_100k.pt",
          "v10.3": "models/v10_10m_v10_3.pt"}


def search(ev_path, fen, mt, depth=16):
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator(ev_path, device="cpu")
    s = Searcher(ev, hash_size_mb=32, model_path=ev_path)
    t0 = time.perf_counter()
    mv, _, _ = s.iterative_deepening(
        chess.Board(fen).copy(stack=True),
        SearchLimits(depth=depth, movetime=mt), depth_cap=depth)
    return (mv.uci() if mv else None,
            (time.perf_counter() - t0) * 1000.0, s.stats.nodes)


def main():
    refs = []
    for fen in POS:
        m, _, _ = search("models/v8_3m_strong.pt", fen, 800, 8)
        refs.append(m)
    out = {"budgets": BUDGETS, "models": {}, "reference": "v8 d8"}
    for name, path in MODELS.items():
        curve = []
        for mt in BUDGETS:
            ag = tm = nd = 0
            for fen, rm in zip(POS, refs):
                m, ms, nn = search(path, fen, mt)
                tm += ms
                nd += nn
                ag += (m == rm)
            curve.append({"ms": mt, "agree": round(ag / len(POS), 3),
                          "avg_ms": round(tm / len(POS), 1),
                          "avg_nodes": round(nd / len(POS), 1)})
        out["models"][name] = curve
        print(name, [(c["ms"], c["agree"]) for c in curve], flush=True)
    # crossover: first budget where a04 > 100k
    cross = None
    for i, mt in enumerate(BUDGETS):
        a = out["models"]["a04"][i]["agree"]
        k = out["models"]["100k"][i]["agree"]
        if a > k:
            cross = mt
            break
    out["crossover_ms"] = cross
    # size cost
    import torch
    pa = sum(p.numel() for p in torch.load(
        "models/v10_10m_v10_4_a04.pt", map_location="cpu",
        weights_only=False)["model_state_dict"].values())
    pk = sum(p.numel() for p in torch.load(
        "models/target_100k.pt", map_location="cpu",
        weights_only=False)["model_state_dict"].values())
    out["size_cost"] = {"a04_params": pa, "k100_params": pk,
                        "ratio": round(pa / max(1, pk), 1)}
    json.dump(out, open("reports/quality_curves.json", "w"), indent=1)
    print("crossover:", cross, "size_ratio:", out["size_cost"]["ratio"])


if __name__ == "__main__":
    main()
