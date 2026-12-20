"""Search quality audit (§36-38): fixed suite, fixed time, measured deltas.

- ordering: first-move cutoff rate, policy-top1==bestmove rate
- mate solver: hit rate + node cost on mate suite
- batch: serial evaluate vs evaluate_leaf_batch (speed-only A/B)
- stability: depth-4 vs depth-8 move agreement
- compute: nodes/qnodes/NN positions/batches per move (avg)
Writes reports/search_audit.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

SUITE = [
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

MATE_SUITE = [
    ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 1),
    ("7k/5R2/6K1/8/8/8/8/8 w - - 0 1", 1),
    ("6rk/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1", 1),
    ("8/8/8/8/8/6k1/5q2/7K b - - 0 1", 1),
    ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 0),
    # mate in 2: Q sac forces mate
    ("5rk1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", 2),
    ("6k1/6pp/8/8/8/8/5PPP/4R1K1 w - - 0 1", 2),
]


def main():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    rep = {"positions": len(SUITE)}

    # ordering quality at fixed budget
    cut = fmc = pol_top = dec = 0
    agg = {"nodes": 0, "qnodes": 0, "nnpos": 0, "batches": 0, "tt": 0,
           "cut": 0}
    for fen in SUITE:
        b = chess.Board(fen)
        s = Searcher(ev, hash_size_mb=16,
                     model_path="models/v10_10m_v10_4.pt")
        lim = SearchLimits(depth=6, movetime=200)
        mv, sc, pv = s.iterative_deepening(b.copy(stack=True), lim,
                                           depth_cap=6)
        st = s.stats
        cut += st.cutoffs
        fmc += st.first_move_cutoffs
        agg["nodes"] += st.nodes
        agg["qnodes"] += st.qnodes
        agg["nnpos"] += getattr(s, "_eval_cache_unique", 0)
        agg["batches"] += st.leaf_batch_calls
        agg["tt"] += st.tt_hits
        agg["cut"] += st.cutoffs
        try:
            pf, pt = ev.policy_scores(b)
            if not (isinstance(pf, dict)):
                best = max(b.legal_moves,
                           key=lambda m: float(pf[m.from_square]
                                               + pt[m.to_square]))
                dec += 1
                pol_top += (best == mv)
        except Exception:
            pass
    n = len(SUITE)
    rep["ordering"] = {
        "cutoffs_total": cut,
        "first_move_cutoff_rate": round(fmc / max(1, cut), 3),
        "policy_top1_is_bestmove": f"{pol_top}/{dec}",
    }
    rep["compute_per_move_avg"] = {
        "nodes": round(agg["nodes"] / n, 1),
        "qnodes": round(agg["qnodes"] / n, 1),
        "nn_positions": round(agg["nnpos"] / n, 1),
        "leaf_batch_calls": round(agg["batches"] / n, 2),
        "tt_hits": round(agg["tt"] / n, 1),
    }

    # mate solver
    from engine.mate_solver import mate_in_1, mate_in_2
    hits = cost = 0
    for fen, depth in MATE_SUITE:
        b = chess.Board(fen)
        m1 = mate_in_1(b)
        if depth == 1 and m1:
            hits += 1
            continue
        if depth == 2:
            m2, nd = mate_in_2(b)
            cost += nd
            # verify: m2 must force mate (check all replies mated in 1)
            ok = m2 is not None
            if ok:
                b.push(m2)
                try:
                    for r in b.legal_moves:
                        b.push(r)
                        try:
                            if b.is_stalemate():
                                ok = False
                                break
                            if not mate_in_1(b):
                                ok = False
                                break
                        finally:
                            b.pop()
                        if not ok:
                            break
                finally:
                    b.pop()
            hits += 1 if ok else 0
    rep["mate_solver"] = {"hits": f"{hits}/{len(MATE_SUITE)}",
                          "avg_nodes_m2": round(cost / 2, 1)}

    # batch micro-benchmark: 64 leaves serial vs batched
    leaves = []
    bb = chess.Board()
    for m in list(bb.legal_moves):
        c = bb.copy(stack=False)
        c.push(m)
        for m2 in list(c.legal_moves)[:6]:
            d = c.copy(stack=False)
            d.push(m2)
            leaves.append(d)
            if len(leaves) >= 64:
                break
        if len(leaves) >= 64:
            break
    s2 = Searcher(ev, hash_size_mb=16,
                  model_path="models/v10_10m_v10_4.pt")
    t0 = time.perf_counter()
    r1 = [s2.evaluate_leaf(b) for b in leaves]
    t_serial = time.perf_counter() - t0
    s3 = Searcher(ev, hash_size_mb=16,
                  model_path="models/v10_10m_v10_4.pt")
    t0 = time.perf_counter()
    r2 = s3.evaluate_leaf_batch(leaves)
    t_batch = time.perf_counter() - t0
    rep["batch_microbench"] = {
        "leaves": len(leaves),
        "serial_s": round(t_serial, 3), "batched_s": round(t_batch, 3),
        "speedup": round(t_serial / max(t_batch, 1e-9), 2),
        "identical": bool(list(r1) == list(r2)),
    }

    # stability: depth4 vs depth8 agreement
    ag = tot = 0
    for fen in SUITE:
        b = chess.Board(fen)
        s4 = Searcher(ev, hash_size_mb=16,
                      model_path="models/v10_10m_v10_4.pt")
        m4, _, _ = s4.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=4, movetime=150),
            depth_cap=4)
        s8 = Searcher(ev, hash_size_mb=16,
                      model_path="models/v10_10m_v10_4.pt")
        m8, _, _ = s8.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=8, movetime=600),
            depth_cap=8)
        tot += 1
        ag += (m4 == m8)
    rep["stability_d4_vs_d8"] = f"{ag}/{tot}"

    with open("reports/search_audit.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
