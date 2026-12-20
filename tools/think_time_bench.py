"""Think-time bench (§29-32, §101-108): strength vs time curve.

For each model, probe fixed think budgets:
    100ms / 250ms / 500ms / 1s / 2s / 5s
and record nodes, depth, NPS + teacher agreement (best-move match on a
small labeled suite). Defines the three performance profiles:

    QUALITY_5S  — max strength at 5s
    FAST_2S     — same quality at 2s (delta reported)
    REALTIME_1S — max strength at 1s (delta reported)

Usage:
    python tools/think_time_bench.py --model models/v8_3m_strong.pt
    python tools/think_time_bench.py --all --budgets 100,500,1000,2000,5000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUDGETS_MS = (100, 250, 500, 1000, 2000, 5000)

SUITE = ("/pawn", "startpos", "tactical", "quiet")


def _positions() -> list[str]:
    return [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
        "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1",
        "r1bq1rk1/pp1pppbp/2n2np1/2p5/2P5/2N2NP1/PP1PPPBP/R1BQ1RK1 w - - 0 1",
    ]


def bench_model(path: str, budgets=BUDGETS_MS, moves_per_budget: int = 4,
                teacher_best: dict | None = None) -> dict:
    import chess
    from arena.adapters.local_nn import LocalNNAdapter
    from engine.search import Searcher, SearchLimits
    from engine.v8_engine import V8Engine
    ad = LocalNNAdapter(path, name="thinkbench")
    ad.load()
    try:
        from training import model_metrics as MM
        MM.ensure_model(path)
        MM.mark_benchmarking(path)
    except Exception:
        pass
    has_teacher = bool(teacher_best)
    curve = []
    first_found_ms: dict = {}
    stable_ms: dict = {}
    for ms in budgets:
        # Explicit budget (bypasses per-model profile overrides) so the
        # curve really measures 100ms..5s thinking, not the profile.
        searcher = Searcher(ad.evaluator, hash_size_mb=16,
                            model_path=path)
        limits = SearchLimits(depth=64, movetime=int(ms))
        try:
            limits.model_path = path
        except Exception:
            pass
        lats, depths, nps_l, nodes_l, agree = [], [], [], [], 0
        tried = 0
        for i, fen in enumerate(_positions()[:max(1, moves_per_budget)]):
            b = chess.Board(fen)
            prog = {"depth": 0, "nodes": 0, "nps": 0}

            def _cb(info, _p=prog):
                try:
                    _p["depth"] = int(info.get("depth", 0) or 0)
                    _p["nodes"] = int(info.get("nodes", 0) or 0)
                    _p["nps"] = int(info.get("nps", 0) or 0)
                except Exception:
                    pass

            t = time.perf_counter()
            try:
                analysis = V8Engine(
                    searcher, model_path=path,
                    log=lambda _: None).analyze(
                        b.copy(stack=True), limits, progress_cb=_cb)
                m = analysis.best_move
            except Exception:
                continue
            dt = (time.perf_counter() - t) * 1000.0
            lats.append(dt)
            depths.append(prog["depth"])
            nps_l.append(prog["nps"])
            nodes_l.append(prog["nodes"])
            tried += 1
            tb = (teacher_best or {}).get(fen)
            if tb and m is not None:
                try:
                    if m.uci() == tb:
                        agree += 1
                        first_found_ms.setdefault(fen, ms)
                        stable_ms[fen] = ms
                except Exception:
                    pass
        lats.sort()
        def _pct(p):
            return round(lats[min(len(lats) - 1, int(len(lats) * p))], 1) \
                if lats else None
        curve.append({
            "budget_ms": ms,
            "moves": tried,
            "p50_ms": _pct(0.5),
            "p95_ms": _pct(0.95),
            "avg_depth": round(sum(depths) / len(depths), 2) if depths else None,
            "avg_nps": int(sum(nps_l) / len(nps_l)) if nps_l else None,
            "avg_nodes": int(sum(nodes_l) / len(nodes_l)) if nodes_l else None,
            # No teacher labels -> None (never a fake 0% agreement).
            "teacher_agreement": (round(agree / tried, 3) if tried else None)
            if has_teacher else None,
        })
    by_budget = {c["budget_ms"]: c for c in curve}
    q5 = by_budget.get(5000, {})
    f2 = by_budget.get(2000, {})
    r1 = by_budget.get(1000, {})

    def _delta(a, b, key):
        try:
            if a.get(key) is None or b.get(key) is None:
                return None
            return round(a[key] - b[key], 4)
        except Exception:
            return None

    profiles = {
        "QUALITY_5S": q5,
        "FAST_2S": {**f2, "agreement_delta_vs_5s": _delta(
            f2, q5, "teacher_agreement")},
        "REALTIME_1S": {**r1, "agreement_delta_vs_2s": _delta(
            r1, f2, "teacher_agreement")},
    }
    res = {"model": os.path.basename(path), "path": path,
           "budgets_ms": list(budgets), "curve": curve,
           "profiles": profiles,
           "time_to_correct_move_ms": first_found_ms,
           "time_to_stable_best_ms": stable_ms}
    try:
        from training import model_metrics as MM
        patch = {}
        if any(c.get("moves") for c in curve):
            patch["bench_status"] = "READY"
        if q5.get("avg_nps"):
            patch["nps"] = q5["avg_nps"]
        if q5.get("avg_depth"):
            patch["avg_depth"] = q5["avg_depth"]
        if r1.get("p50_ms"):
            patch["p50_ms"] = r1["p50_ms"]
        if f2.get("p95_ms"):
            patch["p95_ms"] = f2["p95_ms"]
        MM.update_metrics(path, patch)
        from config import DATA_DIR
        outd = os.path.join(DATA_DIR, "perf")
        os.makedirs(outd, exist_ok=True)
        tag = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(outd, f"{tag}_thinkcurve.json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    except Exception:
        pass
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS_MS)))
    ap.add_argument("--moves", type=int, default=4)
    args = ap.parse_args(argv)
    budgets = tuple(int(x) for x in args.budgets.split(",") if x.strip())
    if args.model:
        targets = [args.model]
    elif args.all:
        from training.model_metrics import discover_models
        targets = discover_models()
    else:
        print("need --model PATH or --all")
        return 2
    for p in targets:
        try:
            r = bench_model(p, budgets=budgets, moves_per_budget=args.moves)
            print(f"{r['model']}: " + "; ".join(
                f"{c['budget_ms']}ms:depth={c['avg_depth']},"
                f"nps={c['avg_nps']},agree={c['teacher_agreement']}"
                for c in r["curve"]))
        except Exception as exc:
            print(f"{p}: FAILED {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
