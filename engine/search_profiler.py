"""Search profiler + A/B harness. Profiles the CURRENT search without
changing any algorithm, and compares two configurations on the SAME
position suite (tactical / mate / endgame regression + nodes / NPS /
latency / score agreement / actual move agreement).

Rule: no pruning/search change ships if tactics/mates regress or the
move agreement collapses — NPS alone never justifies a change.
"""

from __future__ import annotations

import time


def profile_analyze(think_fn, board, **kw) -> dict:
    """Run one think call and return its telemetry + wall time."""
    t0 = time.perf_counter()
    res = think_fn(board, **kw)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tele = dict(getattr(res, "telemetry", None) or {})
    timing = dict(tele.get("timing", None) or {})
    return {"move": res.move.uci() if res.move else None,
            "score": float(res.score or 0.0),
            "depth": int(res.depth or 0),
            "wall_ms": round(wall_ms, 2),
            "nodes": timing.get("nodes", getattr(res, "depth", 0)),
            "nn_calls": timing.get("nn_calls"),
            "confidence": (res.confidence or {}).get("level"),
            "telemetry": tele}


def ab_compare(think_a, think_b, positions: list, label_a="A",
               label_b="B", **kw) -> dict:
    """Same positions, two configs. Reports agreement + speed deltas."""
    rows = []
    for fen in positions:
        import chess
        b = chess.Board(fen)
        ra = profile_analyze(think_a, b, **kw)
        rb = profile_analyze(think_b, b, **kw)
        rows.append({"fen": fen, "A": ra, "B": rb,
                     "move_agree": ra["move"] == rb["move"],
                     "score_delta": round(rb["score"] - ra["score"], 1),
                     "speedup": round(ra["wall_ms"] / rb["wall_ms"], 3)
                     if rb["wall_ms"] else None})
    n = max(1, len(rows))
    return {"label_a": label_a, "label_b": label_b,
            "positions": len(rows),
            "move_agreement": round(
                sum(1 for r in rows if r["move_agree"]) / n, 4),
            "mean_score_delta": round(
                sum(r["score_delta"] for r in rows) / n, 2),
            "mean_speedup_b_over_a": round(
                sum(r["speedup"] for r in rows
                    if r["speedup"]) / n, 3) if rows else None,
            "rows": rows}
