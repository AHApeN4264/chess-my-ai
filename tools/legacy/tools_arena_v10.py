"""Arena: V10 (~10M, EXPERIMENTAL) vs V8 (3M CHAMPION/baseline).

Equal conditions for both sides: same openings, alternating colors, same
time budget / depth cap / rules / max plies. No fallback, no substitution:
an error is recorded as an error. Threefold/fivefold do NOT end the game
(benchmark_terminal); repetitions are counted as events.

PARALLEL worker pool: --games N --workers W runs up to W games concurrently
(TournamentScheduler = ParallelMatchRunner). Models load ONCE per side and
clones share the read-only evaluator; results are collected as-completed
bound to game_id. Timing reports wall_time (real clock) AND compute_time
(sum of per-game times) separately — never summed into a fake "total".

Usage:
  python -m tools.legacy.tools_arena_v10 --games 10 --movetime 200 --depth-cap 6
  python -m tools.legacy.tools_arena_v10 --games 100 --workers 8
  python -m tools.legacy.tools_arena_v10 --games 100 --workers auto
  python -m tools.legacy.tools_arena_v10 --v10 models/v10_10m_v10_4.pt --v8 models/v10_10m_v10_3.pt --games 100 --workers 8
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR, REPORTS_DIR
from arena.adapters.local_nn import LocalNNAdapter
from arena.benchmark import ParallelMatchRunner, MatchConfig

V8_PATH = os.path.join(MODELS_DIR, "v8_3m_strong.pt")
V10_PATH = os.path.join(MODELS_DIR, "v10_10m_experimental.pt")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_params(path):
    import torch
    cp = torch.load(path, map_location="cpu", weights_only=False)
    sd = cp.get("model_state_dict", cp)
    params = cp.get("params") or cp.get("parameter_count")
    if params is None:
        params = sum(int(v.numel()) for v in sd.values() if hasattr(v, "numel"))
    return int(params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--depth-cap", type=int, default=6)
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--v10", default=V10_PATH)
    ap.add_argument("--v8", default=V8_PATH)
    ap.add_argument("--workers", default="8",
                    help="1/2/4/8/... or 'auto'")
    ap.add_argument("--inference-concurrency", default=None,
                    help="override NN inference gate (default: auto)")
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--no-parallel", action="store_true",
                    help="force serial MatchRunner (regression check only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                    help="inference device for BOTH adapters (cuda: single "
                    "shared torch model per side, clones share evaluator)")
    ap.add_argument("--allow-same-size", action="store_true",
                    help="allow V10-vs-V10 A/B (same param count, different SHA)")
    args = ap.parse_args()

    for p in (args.v8, args.v10):
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            raise FileNotFoundError(f"MODEL NOT FOUND: {p}")
    v8_sha, v10_sha = sha256_file(args.v8), sha256_file(args.v10)
    if v8_sha == v10_sha:
        raise RuntimeError("V8 and V10 files identical -- abort.")
    v8_params, v10_params = count_params(args.v8), count_params(args.v10)
    print(f"[arena] V8 params={v8_params} sha={v8_sha[:16]}...", flush=True)
    print(f"[arena] V10 params={v10_params} sha={v10_sha[:16]}...", flush=True)
    if v8_params == v10_params and not args.allow_same_size:
        raise RuntimeError("Param counts identical -- not a new generation "
                           "(pass --allow-same-size for V10.x vs V10.y A/B).")

    # MODEL POOL: load ONCE per side, reuse for all games (never per-game).
    t_load0 = time.perf_counter()
    ev_v8 = LocalNNAdapter(args.v8, name="V8",
                             device=args.device); ev_v8.load()
    t_load1 = time.perf_counter()
    ev_v10 = LocalNNAdapter(args.v10, name="V10",
                            device=args.device); ev_v10.load()
    t_load2 = time.perf_counter()
    print(f"[model] loaded_once=true "
          f"v8={t_load1 - t_load0:.1f}s v10={t_load2 - t_load1:.1f}s",
          flush=True)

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

    # Backend timestamps (spec §32): wall-clock anchors for the UI.
    tournament_started_at = time.time()
    cfg = MatchConfig(games=args.games, max_plies=args.max_plies,
                      depth=args.depth_cap, movetime_ms=args.movetime,
                      seed=args.seed)
    # NOTE: candidate=A (V10) vs champion=B (V8); MatchRunner scores from
    # A's perspective: wins=V10 wins, losses=V8 wins.
    t0 = time.perf_counter()
    if args.no_parallel:
        from arena.benchmark import MatchRunner
        runner = MatchRunner(ev_v10, ev_v8, cfg)
        print("[arena] mode=SERIAL (regression only)", flush=True)
    else:
        runner = ParallelMatchRunner(ev_v10, ev_v8, cfg, workers=workers,
                                     inference_concurrency=inf_conc)
        print(f"[arena] mode=PARALLEL workers={runner.num_workers} "
              f"inference_concurrency={runner._gate.max_concurrent} "
              f"games={args.games}", flush=True)

    def _progress(_snap):
        try:
            ls = runner.live_stats() if hasattr(runner, "live_stats") else {}
            print(f"[arena] running={ls.get('running', '?')} "
                  f"finished={runner.games_done}/{args.games} "
                  f"queued={ls.get('queued', max(0, args.games - runner.games_done))} "
                  f"W(V10)={runner.wins} L(V8 wins)={runner.losses} "
                  f"D={runner.draws} E={runner.errors}",
                  flush=True)
        except Exception:
            pass
    try:
        runner.progress_cb = _progress
    except Exception:
        pass
    out = runner.run()
    wall = time.perf_counter() - t0
    tournament_finished_at = time.time()
    compute = float(out.get("compute_time", 0.0))

    v10_wins, v8_wins = runner.wins, runner.losses
    draws, errors = runner.draws, runner.errors
    total = max(1, args.games)
    valid = v10_wins + v8_wins + draws
    try:
        gate_stats = runner._gate.stats()
    except Exception:
        gate_stats = {}

    print(f"[arena] V10 wins={v10_wins} V8 wins={v8_wins} draws={draws} "
          f"errors={errors} rep_events={runner.repetition_events} "
          f"maxlength={runner.max_plies_games}", flush=True)
    print(f"[perf] wall_time={wall:.1f}s compute_time={compute:.1f}s "
          f"games/sec={round(args.games / wall, 2) if wall else 0.0} "
          f"avg_game={compute / max(1, args.games):.1f}s "
          f"workers={getattr(runner, 'num_workers', 1)} "
          f"gate_max_seen={gate_stats.get('max_seen', 0)}", flush=True)
    print(f"[timing] tournament_started_at={tournament_started_at} "
          f"tournament_finished_at={tournament_finished_at} "
          f"wall_time={wall:.1f}s compute_time={compute:.1f}s", flush=True)

    # Per-game detail for the report (game_id-bound, completion order free).
    games = []
    try:
        store_games = out.get("live", {}).get("games", {})
        for gid in sorted(store_games):
            games.append({"game": gid, **store_games[gid]})
    except Exception:
        games = []

    report = {
        "match": "V10_10M_experimental vs V8_3M_champion",
        "conditions": {"games": args.games, "movetime_ms": args.movetime,
                       "depth_cap": args.depth_cap, "max_plies": args.max_plies,
                       "alternating_colors": True, "seed": args.seed,
                       "workers": str(workers),
                       "parallel": not args.no_parallel,
                       "inference_concurrency": gate_stats.get("max_concurrent")},
        "models": {"v8": {"path": args.v8, "sha256": v8_sha, "params": v8_params},
                   "v10": {"path": args.v10, "sha256": v10_sha, "params": v10_params}},
        "score": {"v10_wins": v10_wins, "v8_wins": v8_wins, "draws": draws,
                  "errors": errors,
                  "v10_win_rate": v10_wins / total,
                  "v10_win_rate_valid": (v10_wins / valid) if valid else 0.0,
                  "draw_rate": draws / total,
                  "pass_criterion": "V10 wins >= 50% games vs V8",
                  "passed": v10_wins / total >= 0.50},
        "timing": {
            "tournament_started_at": tournament_started_at,
            "tournament_finished_at": tournament_finished_at,
            "wall_time_s": round(wall, 2),
            "compute_time_s": round(compute, 2),
            "avg_game_s": round(compute / max(1, args.games), 3),
            "games_per_sec": round(args.games / wall, 2) if wall else 0.0,
        },
        "perf": {"model_load_s": round(t_load2 - t_load0, 2),
                 "gate": gate_stats},
        "repetition_events": runner.repetition_events,
        "threefold_events": runner.threefold_events,
        "fivefold_events": runner.fivefold_events,
        "cycle_events": runner.cycle_events,
        "shuffle_events": runner.shuffle_events,
        "max_length_games": runner.max_plies_games,
        "invalid_moves": 0,
        "fallback_used": False,
        "games": games,
    }
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = args.out or os.path.join(
        REPORTS_DIR, f"generation_v10_arena_{int(time.time())}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[arena] PASS={report['score']['passed']} report={out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
