"""Strength-gate match runner: champion vs candidate, parallel games.

Usage:
  python -m tools.legacy.tools_gate_match --a models/v8_3m_strong.pt --b models/v8_candidate_p1.pt
      --games 200 --depth 6 --movetime 200 --workers 8
      --out reports/gate_p1_match.json

Writes progress lines to stdout (redirect to a log) and the final JSON.
No fallback anywhere: MODEL ERROR/INVALID games never count as wins.

Parallelism is REAL: models load ONCE per side (ModelSession), workers run
games concurrently via TournamentScheduler (ParallelMatchRunner), results
are collected as-completed bound to game_id. The inference gate opens to
the full pool for local NNUE (read-only nogil) and stays narrow for GPU
transformers — see --inference-concurrency.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from arena.adapters.local_nn import LocalNNAdapter
from arena.benchmark import ParallelMatchRunner, MatchConfig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=120)
    ap.add_argument("--workers", default="8")
    ap.add_argument("--inference-concurrency", default=None,
                    help="override NN inference gate (default: auto — "
                         "local_nn opens to workers, HF stays at 1)")
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--device", default="cpu",
                    help="cpu (default) or cuda: GPU torch evaluator with "
                         "equivalence gate + loud fallback (§39, §205)")
    ap.add_argument("--device-b", default=None,
                    help="device override for side B (engine A/B, §44)")
    ap.add_argument("--frontier-batch", action="store_true",
                    help="hybrid frontier batch-ordering (§41, default OFF)")
    ap.add_argument("--see-prune-b", default="on", choices=("on", "off"),
                    help="SEE prune for side B only (engine A/B, §41)")
    ap.add_argument("--out", default="reports/gate_match.json")
    ap.add_argument("--stage", default="A",
                    help="promotion stage (A=100, B=250, C=500, FINAL=1000)")
    args = ap.parse_args()

    from training.gate import for_stage, required_wins, WIN_RATE_THRESHOLD
    gate = for_stage(args.stage)
    print(f"[gate] Current Gate: Stage {gate.stage} | Required games: "
          f"{gate.min_games} | Completed: 0 | "
          f"Required wins: {required_wins(gate.min_games)} "
          f"(>={WIN_RATE_THRESHOLD * 100:.0f}%)", flush=True)

    # MODEL POOL (spec §28): load ONCE per side, reuse for all games.
    t_load0 = time.perf_counter()
    a = LocalNNAdapter(args.a, name="champion", device=args.device,
                       frontier_batch=args.frontier_batch); a.load()
    t_load1 = time.perf_counter()
    _dev_b = args.device_b if args.device_b else args.device
    b = LocalNNAdapter(args.b, name="candidate", device=_dev_b,
                       frontier_batch=args.frontier_batch,
                       see_prune=(args.see_prune_b == "on")); b.load()
    t_load2 = time.perf_counter()
    print(f"[model] loaded_once=true champion={t_load1 - t_load0:.1f}s "
          f"candidate={t_load2 - t_load1:.1f}s", flush=True)
    try:
        workers: object = int(args.workers)
    except (TypeError, ValueError):
        workers = args.workers
    inf_conc = None
    if args.inference_concurrency is not None:
        try:
            inf_conc = int(args.inference_concurrency)
        except (TypeError, ValueError):
            inf_conc = None
    cfg = MatchConfig(games=args.games, max_plies=args.max_plies,
                      depth=args.depth, movetime_ms=args.movetime,
                      min_games=gate.min_games, seed=args.seed)
    t0 = time.perf_counter()
    runner = ParallelMatchRunner(a, b, cfg, workers=workers,
                                 inference_concurrency=inf_conc)
    print(f"[arena] workers={runner.num_workers} "
          f"inference_concurrency={runner._gate.max_concurrent} "
          f"games={args.games}", flush=True)
    out = runner.run()
    wall = time.perf_counter() - t0
    compute = float(out.get("compute_time", 0.0))
    print(f"[gate] Current Gate: Stage {gate.stage} | Required games: "
          f"{gate.min_games} | Completed: {args.games}", flush=True)
    # Bottleneck readout (spec §26): wall vs compute + throughput + gate use.
    try:
        gate_stats = runner._gate.stats()
    except Exception:
        gate_stats = {}
    games_per_sec = round(args.games / wall, 2) if wall else 0.0
    print(f"[perf] model_load_s={round(t_load2 - t_load0, 1)} "
          f"wall_s={round(wall, 1)} compute_s={round(compute, 1)} "
          f"games_per_sec={games_per_sec} "
          f"gate_max_seen={gate_stats.get('max_seen', 0)}/"
          f"{gate_stats.get('max_concurrent', 0)} "
          f"avg_game_s={round(compute / max(1, args.games), 2)}",
          flush=True)
    try:
        import torch
        print(f"[GPU] cuda_available={torch.cuda.is_available()}",
              flush=True)
    except Exception:
        pass
    valid = runner.wins + runner.losses + runner.draws
    summary = {
        "champion": args.a, "candidate": args.b,
        "games": args.games, "depth": args.depth,
        "movetime_ms": args.movetime, "workers": str(workers),
        "device_a": args.device, "device_b": _dev_b,
        "frontier_batch": bool(args.frontier_batch),
        "inference_concurrency": runner._gate.max_concurrent,
        "seed": args.seed,
        "gate_stage": gate.stage, "gate_min_games": gate.min_games,
        "gate_required_wins": required_wins(gate.min_games),
        "wins": runner.wins, "draws": runner.draws,
        "losses": runner.losses, "invalid": runner.invalid,
        "errors": runner.errors,
        "win_rate": round(runner.wins / valid, 4) if valid else 0.0,
        "draw_rate": round(runner.draws / valid, 4) if valid else 0.0,
        "loss_rate": round(runner.losses / valid, 4) if valid else 0.0,
        "sample": {"games": args.games, "valid": valid,
                   "invalid": runner.invalid, "errors": runner.errors},
        "max_plies_games": runner.max_plies_games,
        "max_length_games": runner.max_plies_games,
        "repetition_events": runner.repetition_events,
        "threefold_events": runner.threefold_events,
        "fivefold_events": runner.fivefold_events,
        "cycle_events": runner.cycle_events,
        "shuffle_events": runner.shuffle_events,
        "wall_s": round(wall, 1),
        "compute_s": round(compute, 1),
        "games_per_sec": games_per_sec,
        "gate_stats": gate_stats,
        "snapshot": out,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".",
                exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in
                      ("wins", "draws", "losses", "win_rate", "draw_rate",
                       "invalid", "errors",
                       "max_plies_games", "repetition_events",
                       "threefold_events", "cycle_events",
                       "shuffle_events", "wall_s", "compute_s",
                       "games_per_sec")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
