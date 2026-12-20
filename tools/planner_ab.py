"""Planner net-value A/B (§102): reasoning pipeline caps ± future_planning.

Same weights, same budget. Metrics: agreement vs V8-depth8 reference,
avg ms, override/confirm behavior. Then a 20-game micro-match ON vs OFF
(same weights) for net Elo.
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


def analyze_with(model_path, fen, depth, mt, future_on):
    from engine.router import ThinkingEngine
    from engine.search import SearchLimits
    te = ThinkingEngine(model_path=model_path, log=lambda m: None)
    if not future_on:
        te.caps = dict(te.caps)
        te.caps["future_planning"] = False
        try:
            from engine.reasoning import ReasoningEngine
            orig = ReasoningEngine.think
        except Exception:
            orig = None
    import time
    t0 = time.perf_counter()
    a = te.analyze(chess.Board(fen).copy(stack=True),
                   SearchLimits(depth=depth, movetime=mt))
    ms = (time.perf_counter() - t0) * 1000.0
    fut = None
    try:
        from engine.reasoning import ReasoningEngine as _RE
        # future report is attached by _analyze_v2 path
        fut = getattr(a, "future_report", None)
    except Exception:
        pass
    return a, ms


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
    for tag, on in (("planner_on", True), ("planner_off", False)):
        ag = ms_tot = over = n = 0
        fut_used = 0
        for fen, rm in zip(POS, refs):
            a, ms = analyze_with("models/v10_10m_v10_4.pt", fen, 6, 400, on)
            ms_tot += ms
            n += 1
            ag += ((a.best_move.uci() if a.best_move else None) == rm)
            rep = getattr(a, "council_report", None)
            if rep is not None and getattr(rep, "overridden", False):
                over += 1
        out[tag] = {"agree_vs_v8ref": f"{ag}/{n}",
                    "avg_ms": round(ms_tot / max(1, n), 1),
                    "overrides": over}
    json.dump(out, open("reports/planner_ab.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
