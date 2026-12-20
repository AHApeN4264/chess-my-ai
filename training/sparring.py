"""Controlled sparring: candidate vs parent / champion / older champions /
different search profiles. Discovers hard positions, opening diversity and
conversion failures. Labels are NEVER trusted blindly: hard positions go
to strong-teacher reanalysis before training.
"""

from __future__ import annotations

import os
import time

try:
    from config import MODELS_DIR, REPORTS_DIR
except Exception:
    MODELS_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "models")
    REPORTS_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "reports")


def run_sparring(candidate_path: str, opponents: list[str],
                 games_each: int = 20, depth: int = 6, movetime_ms: int = 200,
                 workers="4", seed: int = 20260914) -> dict:
    """Play candidate vs each opponent (mirrored colours, equal settings).

    Returns per-opponent W/L/D + game records for hard mining. WEIGHTS_ONLY
    (identical engine) so the result measures the candidate weights.
    """
    from arena.adapters.local_nn import LocalNNAdapter
    from arena.benchmark import ParallelMatchRunner, MatchConfig
    summary = {"candidate": candidate_path, "started_at": time.time(),
               "matches": []}
    for opp in opponents:
        if not os.path.isfile(opp):
            summary["matches"].append({"opponent": opp, "skipped": True,
                                       "reason": "missing file"})
            continue
        a = LocalNNAdapter(candidate_path, name="candidate")
        a.load()
        b = LocalNNAdapter(opp, name="opponent")
        b.load()
        cfg = MatchConfig(games=int(games_each), depth=int(depth),
                          movetime_ms=int(movetime_ms), seed=int(seed))
        runner = ParallelMatchRunner(a, b, cfg, workers=workers)
        runner.run()
        summary["matches"].append({
            "opponent": opp,
            "wins": runner.wins, "losses": runner.losses,
            "draws": runner.draws, "invalid": runner.invalid,
            "errors": runner.errors,
            "win_rate": round(runner.wins / max(
                1, runner.wins + runner.losses + runner.draws), 4),
            "game_records": list(getattr(runner, "game_records", []) or []),
        })
    summary["finished_at"] = time.time()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = os.path.join(REPORTS_DIR,
                       f"sparring_{int(time.time())}.json")
    import json
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["report"] = out
    return summary
