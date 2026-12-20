"""100K anomaly forensic (PRIORITY ZERO, §4-13).

Answers with measurements, not opinions:
  1. identical conditions?  (limits/hash/is_v8/council per model)
  2. weights vs engine?     (move-choice matrix: model x is_v8 on/off)
  3. cross-evaluator consistency (sign/scale/policy on fixed suite)
  4. value scale audit (range vs material scale; mate dominance)
  5. value POV audit (mirror test: v(mirror) == -v(board))
  6. material constants audit (toy values in runtime path?)
  7. adjudication presence (can decisive games terminate early?)

Writes reports/forensic_100k.json. No training, no matches (fast).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

SUITE = [
    # openings / quiet middlegame
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    # tactics: white to move wins material
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",  # italian
    "r2q1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 10",
    "3rr1k1/pp3ppp/2p5/3p4/3P4/2P2PPP/PP2R1K1/3R4 w - - 0 25",
    # mate in 1 (white)
    "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
    "7k/5R2/6K1/8/8/8/8/8 w - - 0 1",
    "6rk/5ppp/8/8/8/8/5PPP/5RK1 w - - 0 1",
    # mate in 1 (black)
    "8/8/8/8/8/6k1/5q2/7K b - - 0 1",
    # winning conversions
    "8/8/4k3/8/8/3K4/3Q4/8 w - - 0 1",          # KQ vs K
    "8/8/4k3/8/8/3K4/3R4/8 w - - 0 1",          # KR vs K
    "8/5pk1/8/4P3/8/6K1/8/8 w - - 0 1",         # KPK won
    "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
    # equal / drawish
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",            # KvK
    "8/8/4k3/8/8/4K3/8/4R3 b - - 0 1",          # KR vs K, black to move
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    # king danger / must-defend
    "r1bq1rk1/pp1pppbp/2np1np1/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQ - 0 9",
    "6k1/pp3ppp/8/2r5/8/2R5/PP3PPP/6K1 w - - 0 1",
    # endgames
    "8/8/8/3k4/8/8/3PK3/8 w - - 0 1",
    "8/2p5/3p4/2PK4/8/8/8/4k3 w - - 0 1",
    # traps / anti-greed: grabbing queen loses
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
]

MATERIAL_IDEAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                  chess.ROOK: 500, chess.QUEEN: 900}


def load_eval(path):
    from engine.fast_evaluate import FastNNUEEvaluator
    ev = FastNNUEEvaluator(path, device="cpu")
    return ev


def main():
    from engine.search import Searcher, SearchLimits
    from engine.model_profiles import resolve_search_limits, resolve_hash_mb
    from engine.thinking import is_deep_model

    models = {
        "100k": "models/target_100k.pt",
        "v10.3": "models/v10_10m_v10_3.pt",
        "v10.4a01": "models/v10_10m_v10_4.pt",
    }
    rep = {"positions": len(SUITE), "models": {}}
    evs = {}
    for name, path in models.items():
        ev = load_eval(path)
        evs[name] = ev
        lim = resolve_search_limits(path, 6, 200)
        rep["models"][name] = {
            "kind": getattr(ev, "kind", "?"),
            "policy_convention": getattr(ev, "policy_convention", "?"),
            "value_pov": getattr(ev, "value_pov", "?"),
            "limits": {"depth": lim.depth, "movetime": lim.movetime,
                       "is_v8": bool(getattr(lim, "is_v8", False))},
            "is_deep_model": bool(is_deep_model(path)),
            "hash_mb": int(resolve_hash_mb(path, 16)),
            "policy_scores_live": None,
        }
        try:
            pf, pt = ev.policy_scores(chess.Board())
            live = not (isinstance(pf, dict) and isinstance(pt, dict)
                        and pf == {} and pt == {})
            rep["models"][name]["policy_scores_live"] = bool(live)
        except Exception as exc:
            rep["models"][name]["policy_scores_live"] = f"ERR {exc}"

    # ---- value scale + sign + POV mirror ----
    vals = {n: [] for n in models}
    for fen in SUITE:
        b = chess.Board(fen)
        for n, ev in evs.items():
            try:
                vals[n].append(int(ev.evaluate(b)))
            except Exception:
                vals[n].append(None)
    import statistics as st
    for n in models:
        vs = [v for v in vals[n] if v is not None]
        rep["models"][n]["value"] = {
            "min": min(vs), "max": max(vs),
            "mean": round(st.mean(vs), 1),
            "abs_mean": round(st.mean([abs(v) for v in vs]), 1),
        }
    # sign agreement matrix
    names = list(models)
    agree = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b_ = vals[names[i]], vals[names[j]]
            pairs = [(x, y) for x, y in zip(a, b_) if x and y]
            s = sum(1 for x, y in pairs if (x > 0) == (y > 0))
            agree[f"{names[i]}~{names[j]}"] = {
                "sign_agree": round(s / max(1, len(pairs)), 3),
                "n": len(pairs),
            }
    rep["sign_agreement"] = agree
    # POV mirror: chess.Board.mirror() swaps colors AND turn, so under
    # correct STM POV v(mirror) must == v(board) (same side-to-move value).
    # Metric: mean |v1 - v2| (0 = perfect POV symmetry).
    pov = {}
    for n, ev in evs.items():
        errs = []
        for fen in SUITE:
            b = chess.Board(fen)
            try:
                v1 = int(ev.evaluate(b))
                m = b.mirror()
                assert m.turn != b.turn
                v2 = int(ev.evaluate(m))
                errs.append(abs(v1 - v2))
            except Exception:
                pass
        pov[n] = {"mean_abs_diff": round(sum(errs) / max(1, len(errs)), 1),
                  "max_abs_diff": max(errs) if errs else None,
                  "n": len(errs)}
    rep["pov_mirror_test"] = pov

    # ---- engine matrix: move choice per model x is_v8 flag ----
    mat = {}
    for n, path in models.items():
        ev = evs[n]
        for flag in (False, True):
            moves, nodes, t = [], 0, 0.0
            for fen in SUITE:
                b = chess.Board(fen)
                s = Searcher(ev, hash_size_mb=16, model_path=path)
                lim = SearchLimits(depth=5, movetime=150)
                lim.is_v8 = flag
                lim.model_path = path
                t0 = time.perf_counter()
                try:
                    mv, sc, pv = s.iterative_deepening(
                        b.copy(stack=True), lim, depth_cap=5)
                except Exception:
                    mv = None
                t += time.perf_counter() - t0
                nodes += int(getattr(getattr(s, "stats", None), "nodes", 0))
                moves.append(mv.uci() if mv is not None else None)
            mat[f"{n}/is_v8={flag}"] = {"moves": moves, "nodes": nodes,
                                        "sec": round(t, 2)}
    # agreement of each cell vs 100k/is_v8=False baseline
    base = mat["100k/is_v8=False"]["moves"]
    agr = {}
    for k, v in mat.items():
        a = sum(1 for x, y in zip(base, v["moves"]) if x == y)
        agr[k] = {"agree_vs_100k_base": f"{a}/{len(base)}",
                  "nodes": v["nodes"], "sec": v["sec"]}
    rep["engine_matrix"] = agr

    # ---- policy top-1 agreement with search move (self-consistency) ----
    pol = {}
    for n, ev in evs.items():
        agree_self = tot = 0
        for fen in SUITE:
            b = chess.Board(fen)
            try:
                pf, pt = ev.policy_scores(b)
                if isinstance(pf, dict) and isinstance(pt, dict):
                    continue
                best = None
                bests = -1e18
                for m in b.legal_moves:
                    s_ = float(pf[m.from_square] + pt[m.to_square])
                    if s_ > bests:
                        bests, best = s_, m
                # search move at fixed budget
                s = Searcher(ev, hash_size_mb=16, model_path=path
                             if (path := models[n]) else None)
                lim = SearchLimits(depth=4, movetime=120)
                mv, _, _ = s.iterative_deepening(b.copy(stack=True), lim,
                                                 depth_cap=4)
                tot += 1
                agree_self += (mv == best)
            except Exception:
                pass
        pol[n] = {"policy_search_agree": f"{agree_self}/{tot}"}
    rep["policy_self_consistency"] = pol

    # ---- material constants audit (runtime path) ----
    import re
    toy = []
    for root, _, files in os.walk("engine"):
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            try:
                txt = open(p, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            for i, line in enumerate(txt.splitlines(), 1):
                if re.search(r"\b(queen|QUEEN)\s*[:=]\s*[1-9]\b", line) and \
                        not re.search(r"900|950|20000", line):
                    if "100" not in line and "320" not in line:
                        toy.append(f"{p}:{i}:{line.strip()[:90]}")
    rep["toy_material_hits"] = toy[:20]

    # ---- adjudication presence ----
    adj = {"has_early_adjudication": None, "terminals": []}
    try:
        txt = open("arena/benchmark.py", encoding="utf-8").read()
        adj["has_early_adjudication"] = (
            "adjudicat" in txt.lower() and "resign" in txt.lower())
        adj["terminals"] = ["checkmate", "stalemate", "insufficient",
                            "seventyfive", "MAX_PLIES"]
    except Exception:
        pass
    rep["adjudication"] = adj

    with open("reports/forensic_100k.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1)[:6000])


if __name__ == "__main__":
    main()
