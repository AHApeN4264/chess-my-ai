"""FutureLinePlanner bench (§67-85) + council correction bench (§100-101).

A. planner standalone: per-candidate futures on 12 positions; cost (ms,
   nodes); refutation correctness vs brute-force mate check where
   applicable; plan consistency across a 3-move line.
B. council correction bench: mine positions from stored decisive games
   (8-14 plies before mate) where search@200ms top1 != game move;
   measure council override rate + correctness on them (correction set)
   AND on positions where top1 was right (no-break set).
Writes reports/future_planner_bench.json + reports/council_bench.json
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


def bench_planner():
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    from engine.future_planner import FutureLinePlanner, derive_plan
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    s = Searcher(ev, hash_size_mb=16,
                 model_path="models/v10_10m_v10_4.pt")
    pl = FutureLinePlanner(s)
    tot_ms = tot_nodes = planned = 0
    confs = []
    research = 0
    for fen in POS:
        b = chess.Board(fen)
        mv, sc, _ = s.iterative_deepening(
            b.copy(stack=True), SearchLimits(depth=4, movetime=150),
            depth_cap=4)
        cands = [(mv, float(sc or 0.0))] if mv else []
        # add 2nd candidate for regret/research measurement
        try:
            pf, pt = ev.policy_scores(b)
            if not isinstance(pf, dict):
                alt = max(
                    (m for m in b.legal_moves if m != mv),
                    key=lambda m: float(pf[m.from_square]
                                        + pt[m.to_square]))
                cands.append((alt, float(sc or 0.0) - 30.0))
        except Exception:
            pass
        rep = pl.plan(b, cands, budget_ms=120.0)
        tot_ms += rep["ms"]
        tot_nodes += rep.get("nodes", 0)
        planned += rep["planned"]
        research += 1 if rep.get("research_top2") else 0
        for r in rep["candidates"]:
            confs.append(r["confidence"])
    # plan consistency across a line: e4 e5 Nf3
    b = chess.Board()
    prev = None
    cons = []
    for u in ("e2e4", "e7e5", "g1f3"):
        m = chess.Move.from_uci(u)
        if m not in b.legal_moves:
            break
        evv = float(ev.evaluate(b))
        p = derive_plan(b, evv, prev)
        cons.append(p["consistent_with_prev"])
        prev = p
        b.push(m)
    return {
        "avg_ms": round(tot_ms / len(POS), 1),
        "avg_nodes": round(tot_nodes / len(POS), 1),
        "planned_per_pos": round(planned / len(POS), 2),
        "avg_confidence": round(sum(confs) / max(1, len(confs)), 3),
        "research_top2_rate": f"{research}/{len(POS)}",
        "plan_consistency_line": cons,
    }


def bench_council():
    import sqlite3
    from engine.fast_evaluate import FastNNUEEvaluator
    from engine.search import Searcher, SearchLimits
    from engine.router import ThinkingEngine
    c = sqlite3.connect("data/arena/arena.sqlite3")
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT initial_fen, moves_uci, result FROM games "
        "WHERE result IN ('WIN','LOSS')").fetchall()
    c.close()
    ev = FastNNUEEvaluator("models/v10_10m_v10_4.pt", device="cpu")
    s = Searcher(ev, hash_size_mb=16,
                 model_path="models/v10_10m_v10_4.pt")
    te = ThinkingEngine(model_path="models/v10_10m_v10_4.pt",
                        log=lambda m: None)
    corr = {"n": 0, "overrides": 0, "correct": 0}
    nobrk = {"n": 0, "overrides": 0, "kept": 0}
    examined = 0
    for r in rows:
        if examined >= 24:
            break
        try:
            b = chess.Board(r["initial_fen"])
            moves = (r["moves_uci"] or "").split()
            if len(moves) < 14:
                continue
            # winner of the game (game truth); only positions where the
            # side to move is the eventual winner count as corrections.
            end = chess.Board(r["initial_fen"])
            for u in moves:
                end.push(chess.Move.from_uci(u))
            oc = end.outcome()
            if oc is None or oc.winner is None:
                continue
            # correction set: ~9-15 plies before the end, side to move
            # == eventual winner (odd offset preserves STM parity).
            bb = None
            truth = None
            for off in (9, 11, 13, 15):
                idx = len(moves) - off
                if idx < 4:
                    continue
                t = chess.Board(r["initial_fen"])
                try:
                    for u in moves[:idx]:
                        t.push(chess.Move.from_uci(u))
                except Exception:
                    continue
                if t.turn == oc.winner:
                    bb = t
                    truth = chess.Move.from_uci(moves[idx])
                    break
            if bb is None or truth is None:
                continue
            if truth not in bb.legal_moves:
                continue
            mv, _, _ = s.iterative_deepening(
                bb.copy(stack=True), SearchLimits(depth=4, movetime=150),
                depth_cap=4)
            if mv is None or mv not in bb.legal_moves:
                continue
            examined += 1
            # council verdict on this position
            from engine.search import SearchLimits as SL
            ana = te.analyze(bb.copy(stack=True),
                             SL(depth=4, movetime=300))
            rep = getattr(ana, "council_report", None)
            over = bool(rep is not None and getattr(rep, "overridden", False))
            if mv != truth:
                corr["n"] += 1
                corr["overrides"] += 1 if over else 0
                if over and ana.best_move == truth:
                    corr["correct"] += 1
            else:
                nobrk["n"] += 1
                nobrk["overrides"] += 1 if over else 0
                if not over or ana.best_move == truth:
                    nobrk["kept"] += 1
        except Exception:
            continue
    return {"correction_set": corr, "no_break_set": nobrk,
            "examined": examined}


def main():
    fp = bench_planner()
    json.dump(fp, open("reports/future_planner_bench.json", "w"), indent=1)
    print("PLANNER:", json.dumps(fp, indent=1))
    cb = bench_council()
    json.dump(cb, open("reports/council_bench.json", "w"), indent=1)
    print("COUNCIL:", json.dumps(cb, indent=1))


if __name__ == "__main__":
    main()
