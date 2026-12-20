"""Universal version-promotion gate: candidate vs baseline, equal conditions.

Official rule (training/version_policy.py, the ONE source of truth):
    candidate_win_rate = candidate_wins / valid_games >= 0.70
Draws do NOT count as half-wins for promotion. Only stage FINAL promotes.

Stages: A=100 (screening), B=250, C=500 (confirmation), FINAL=1000 (official).
Near-boundary results (within 2pp above threshold) trigger an automatic
cumulative extension of +500 games unless --no-auto-extend is passed.

Fairness: identical depth/movetime/max-plies/openings/hardware/threads/
inference/adjudication/engine/time-control for both sides — only the weights
differ. Colours are balanced with mirrored opening pairs (each start FEN is
played twice with swapped colours). Deterministic master seed; per-game
variation comes from the opening rotation + colour swap, never from a
hand-picked seed.

Usage:
    python -m tools.legacy.tools_version_gate --candidate models/v10_10m_v10_4.pt \\
        --baseline models/v10_10m_v10_3.pt \\
        --candidate-version 10.4 --baseline-version 10.3 --stage FINAL
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR, REPORTS_DIR
from arena.adapters.local_nn import LocalNNAdapter, sha256_file
from arena.benchmark import (
    ParallelMatchRunner, MatchConfig, DEFAULT_STARTS,
)
from training.version_policy import (
    PROMOTION_WIN_RATE_THRESHOLD as THRESHOLD,
    STAGES,
    BOUNDARY_BAND,
    BOUNDARY_EXTENSION_GAMES,
    MIN_VALID_RATIO,
    MAX_ERROR_RATE,
    stage_for,
    version_verdict,
    required_baseline,
    parse_version,
)
from training.gate import elo_ci, wilson, elo_from_score

MASTER_SEED_DEFAULT = 20260914


def opening_set_hash() -> str:
    h = hashlib.sha256()
    for fen in DEFAULT_STARTS:
        h.update(fen.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def color_split(runner) -> dict:
    """White/black W/L/D from the candidate's perspective."""
    per = getattr(runner, "_per_game", {}) or {}
    cand_name = getattr(runner.a, "name", "?")
    out = {"white": {"W": 0, "L": 0, "D": 0, "games": 0},
           "black": {"W": 0, "L": 0, "D": 0, "games": 0}}
    for _n, g in per.items():
        if g.get("status") != "FINISHED":
            continue
        res = g.get("result", "")
        cand_is_white = (g.get("white") == cand_name)
        side = "white" if cand_is_white else "black"
        if res == "WIN":
            out[side]["W"] += 1
        elif res == "LOSS":
            out[side]["L"] += 1
        elif res == "DRAW":
            out[side]["D"] += 1
        else:
            continue
        out[side]["games"] += 1
    return out


def run_match(candidate_path: str, baseline_path: str, games: int,
              depth: int, movetime: int, max_plies: int, workers,
              inference_concurrency, seed: int,
              cand_label: str, base_label: str, log=print,
              full_generation: bool = False) -> dict:
    # WEIGHTS-ONLY (default): identical engine both sides, only weights
    # differ — measures neural quality. FULL-GENERATION: each side runs
    # its own production capabilities (council if introduced) — measures
    # the generation as a system. Both are reported, never conflated.
    cand = LocalNNAdapter(candidate_path, name=cand_label,
                          full_generation=full_generation)
    cand.load()
    base = LocalNNAdapter(baseline_path, name=base_label,
                          full_generation=full_generation)
    base.load()
    try:
        w: object = int(workers)
    except (TypeError, ValueError):
        w = workers
    inf_conc = None
    if inference_concurrency is not None:
        try:
            inf_conc = int(inference_concurrency)
        except (TypeError, ValueError):
            inf_conc = None
    cfg = MatchConfig(games=games, max_plies=max_plies, depth=depth,
                      movetime_ms=movetime, seed=seed,
                      threshold=THRESHOLD,
                      min_games=STAGES.get("FINAL", 1000))
    t0 = time.perf_counter()
    runner = ParallelMatchRunner(cand, base, cfg, workers=w,
                                 inference_concurrency=inf_conc)
    try:
        gate_stats = runner._gate.stats()
    except Exception:
        gate_stats = {}
    mode = "FULL_GENERATION" if full_generation else "WEIGHTS_ONLY"
    log(f"[version-gate] {cand_label} vs {base_label} | games={games} "
        f"workers={runner.num_workers} "
        f"inference_concurrency={gate_stats.get('max_concurrent', '?')} "
        f"depth={depth} movetime={movetime}ms max_plies={max_plies} "
        f"seed={seed} mode={mode} "
        f"(mirrored opening pairs, balanced colours)",
        flush=True)
    out = runner.run()
    wall = time.perf_counter() - t0
    try:
        cand_caps = cand.capabilities()
    except Exception:
        cand_caps = {}
    try:
        base_caps = base.capabilities()
    except Exception:
        base_caps = {}
    return {"runner": runner, "snapshot": out, "wall": wall,
            "workers": runner.num_workers,
            "mode": mode,
            "candidate_caps": cand_caps,
            "baseline_caps": base_caps,
            "gate_stats": runner._gate.stats()
            if hasattr(runner._gate, "stats") else {}}


def draw_taxonomy(game_records: list) -> dict:
    """Draw classification (§15/§48). FORCED vs AVOIDABLE needs per-move
    evals; without them eval-dependent buckets report 'unknown' honestly
    instead of fabricating numbers."""
    draws = [g for g in (game_records or [])
             if str(g.get("result", "")).upper() == "DRAW"]
    tax = {"draws": len(draws), "voluntary_draws": 0,
           "avoidable_draws": "unknown (no per-move evals)",
           "forced_draws": "unknown (no per-move evals)",
           "bad_draws": 0, "good_save_draws": 0,
           "repetition_draws": 0, "stalemates": 0,
           "insufficient_material": 0, "max_length": 0,
           "fortress_draws": "unknown (no per-move evals)",
           "winning_to_draw": "unknown (no per-move evals)",
           "winning_to_loss": sum(
               1 for g in (game_records or [])
               if str(g.get("result", "")).upper() == "LOSS"),
           "mate_conversion": "n/a (needs mate-annotated games)"}
    for g in draws:
        term = str(g.get("termination", "") or "").upper()
        detail = str(g.get("result_detail", "") or "").upper()
        rep = int(g.get("repetition_events", 0) or 0)
        three = int(g.get("threefold_events", 0) or 0)
        if g.get("max_plies") or g.get("max_length_game"):
            tax["max_length"] += 1
            tax["bad_draws"] += 1  # max-length = never converted
        if three >= 1 or rep >= 2 or "REPETITION" in term:
            tax["repetition_draws"] += 1
        if "STALEMATE" in term or "STALEMATE" in detail:
            tax["stalemates"] += 1
            tax["bad_draws"] += 1
        if "INSUFFICIENT" in term or "INSUFFICIENT" in detail:
            tax["insufficient_material"] += 1
    return tax


def conversion_report(game_records: list) -> dict:
    try:
        from training.hard_mining import conversion_stats
        return conversion_stats(game_records or [])
    except Exception as exc:
        return {"error": str(exc)}


def build_report(args, total: dict, wall: float) -> dict:
    wins = total["wins"]
    losses = total["losses"]
    draws = total["draws"]
    invalid = total["invalid"]
    errors = total["errors"]
    verdict = version_verdict(wins, draws, losses, invalid=invalid,
                              errors=errors, stage=args.stage)
    n = wins + draws + losses
    wr_lo, wr_hi = wilson(wins, n) if n else (0.0, 1.0)
    ci = elo_ci(wins, draws, losses)
    return {
        "match": (f"{args.candidate_version}_candidate vs "
                  f"{args.baseline_version}_baseline"),
        "candidate": args.candidate,
        "baseline": args.baseline,
        "candidate_version": args.candidate_version,
        "baseline_version": args.baseline_version,
        "candidate_sha256": (sha256_file(args.candidate)
                             if os.path.isfile(args.candidate) else None),
        "baseline_sha256": (sha256_file(args.baseline)
                            if os.path.isfile(args.baseline) else None),
        "conditions": {
            "games": total["games_played"],
            "depth": args.depth,
            "movetime_ms": args.movetime,
            "max_plies": args.max_plies,
            "seed": args.seed,
            "workers": str(total["workers"]),
            "inference_concurrency": total["gate_stats"].get(
                "max_concurrent"),
            "gate_max_seen": total["gate_stats"].get("max_seen"),
            "parallel": True,
            "mirrored_opening_pairs": True,
            "balanced_colours": True,
            "opening_set_hash": opening_set_hash(),
            "opening_set_size": len(DEFAULT_STARTS),
            "mode": total.get("mode", "WEIGHTS_ONLY"),
            "mode_note": ("WEIGHTS_ONLY: identical engine both sides, only "
                          "weights differ (neural quality). FULL_GENERATION: "
                          "each side runs its own production capabilities "
                          "(system strength). Never conflated."),
            "candidate_caps": total.get("candidate_caps", {}),
            "baseline_caps": total.get("baseline_caps", {}),
            "engine": ("arena.benchmark.ParallelMatchRunner "
                       "(identical both sides in WEIGHTS_ONLY)"),
        },
        "draw_taxonomy": draw_taxonomy(total.get("game_records", [])),
        "conversion": conversion_report(total.get("game_records", [])),
        # Full per-game records (moves + termination + events) feed the
        # post-gate pipeline: DIAGNOSE -> HARD MINE -> teacher reanalysis.
        "game_records": total.get("game_records", []),
        "score": {
            "wins": wins, "losses": losses, "draws": draws,
            "win_rate": verdict["win_rate"],
            "draw_rate": verdict["draw_rate"],
            "loss_rate": verdict["loss_rate"],
            "chess_score": verdict["chess_score"],
            "valid": verdict["valid"], "invalid": invalid,
            "errors": errors,
        },
        "colour_split": total["colour_split"],
        "statistics": {
            "win_rate_95ci": [round(wr_lo, 4), round(wr_hi, 4)],
            "elo_vs_baseline": ci["elo"],
            "elo_95ci": [round(ci["lo"], 1), round(ci["hi"], 1)],
        },
        "diagnostics": {
            "max_length_games": total["max_plies_games"],
            "repetition_events": total["repetition_events"],
            "threefold_events": total["threefold_events"],
            "fivefold_events": total["fivefold_events"],
            "cycle_events": total["cycle_events"],
            "shuffle_events": total["shuffle_events"],
            "adjudications": "none (benchmark rules: no early adjudication; "
                             "standard_result stored per game)",
            "crashes": errors,
        },
        "timing": {
            "wall_s": round(wall, 2),
            "compute_s": round(total["compute"], 2),
            "games_per_sec": (round(total["games_played"] / wall, 2)
                              if wall else 0.0),
        },
        "gate": {
            "policy": "training/version_policy.py",
            "threshold": THRESHOLD,
            "stage": verdict["stage"],
            "stage_min_games": verdict["stage_min_games"],
            "required_wins": verdict["required_wins"],
            "passed": bool(verdict["promote"]),
            "verdict": verdict["verdict"],
            "needs_extension": verdict["needs_extension"],
            "extension_games": verdict["extension_games"],
            "reasons": verdict["reasons"],
            "note": ("Promotion needs RAW win_rate >= 70% on a FINAL-size "
                     "sample. Chess score / Elo are informational only."),
        },
    }


def store_gate_matches(report: dict) -> int:
    """Persist every gate game into the Match History Store (moves +
    metadata + version snapshot). Returns games stored."""
    from arena.matches import (begin_match, record_moves_bulk,
                               finish_match)
    try:
        from engine.versions import snapshot as _vsnap
        versions = _vsnap()
    except Exception:
        versions = {}
    cond = report.get("conditions", {}) or {}
    versions = {**versions,
                "candidate_version": report.get("candidate_version"),
                "baseline_version": report.get("baseline_version"),
                "mode": cond.get("mode"),
                "stage": (report.get("gate") or {}).get("stage")}
    n = 0
    for g in report.get("game_records", []) or []:
        white, black = g.get("white_model", ""), g.get("black_model", "")
        is_cand_white = "candidate" in str(white).lower()
        res = str(g.get("result", "")).upper()
        if res == "WIN":
            pgn_res = "1-0" if is_cand_white else "0-1"
        elif res == "LOSS":
            pgn_res = "0-1" if is_cand_white else "1-0"
        elif res == "DRAW":
            pgn_res = "1/2-1/2"
        else:
            pgn_res = "*"
        cand_meta = {"model": report.get("candidate", ""),
                     "version": report.get("candidate_version", ""),
                     "hash": (report.get("candidate_sha256") or "")[:16]}
        base_meta = {"model": report.get("baseline", ""),
                     "version": report.get("baseline_version", ""),
                     "hash": (report.get("baseline_sha256") or "")[:16]}
        mid = begin_match(
            source=f"gate-{versions.get('stage', '')}-"
                   f"{versions.get('mode', '')}",
            white=cand_meta if is_cand_white else base_meta,
            black=base_meta if is_cand_white else cand_meta,
            versions=versions,
            hardware={"workers": cond.get("workers"),
                      "inference_concurrency": cond.get(
                          "inference_concurrency")},
            seed=cond.get("seed"), opening="")
        record_moves_bulk(mid, g.get("moves_uci") or [],
                          g.get("initial_fen", ""))
        finish_match(mid, result=pgn_res,
                     termination=g.get("termination", ""))
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate-version", default=None)
    ap.add_argument("--baseline-version", default=None)
    ap.add_argument("--stage", default="A",
                    help="A=100, B=250, C=500, FINAL=1000")
    ap.add_argument("--games", type=int, default=None,
                    help="override games for this run (default: stage size)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--workers", default="8")
    ap.add_argument("--inference-concurrency", default=None)
    ap.add_argument("--threshold", type=float, default=THRESHOLD,
                    help="override (default: official 0.70 from policy)")
    ap.add_argument("--seed", type=int, default=MASTER_SEED_DEFAULT)
    ap.add_argument("--no-auto-extend", action="store_true",
                    help="do not auto-extend near-boundary results")
    ap.add_argument("--full-generation", action="store_true",
                    help="FULL-GENERATION A/B: each side runs its own "
                         "production capabilities (default: WEIGHTS-ONLY, "
                         "identical engine, only weights differ)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    stage = str(args.stage).upper()
    if stage not in STAGES:
        print(f"unknown stage {args.stage!r} (A/B/C/FINAL)", flush=True)
        return 2
    games = int(args.games) if args.games else int(STAGES[stage])

    for p in (args.candidate, args.baseline):
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            print(f"MODEL NOT FOUND: {p}", flush=True)
            return 2
    if os.path.abspath(args.candidate) == os.path.abspath(args.baseline):
        print("candidate and baseline are the same file -- abort.", flush=True)
        return 2

    # Lineage sanity: candidate baseline should be the immediate predecessor.
    if args.candidate_version and args.baseline_version:
        try:
            expect = required_baseline(args.candidate_version)
            if expect != str(args.baseline_version).strip():
                print(f"[warn] baseline {args.baseline_version} is not the "
                      f"required predecessor ({expect}) of candidate "
                      f"{args.candidate_version}; result is informational.",
                      flush=True)
        except Exception as exc:
            print(f"[warn] version check skipped: {exc}", flush=True)

    cand_label = f"v{args.candidate_version}-candidate" if args.candidate_version else "candidate"
    base_label = f"v{args.baseline_version}-baseline" if args.baseline_version else "baseline"

    first = run_match(args.candidate, args.baseline, games, args.depth,
                      args.movetime, args.max_plies, args.workers,
                      args.inference_concurrency, args.seed,
                      cand_label, base_label,
                      full_generation=bool(args.full_generation))
    runner = first["runner"]
    total = {
        "wins": runner.wins, "losses": runner.losses, "draws": runner.draws,
        "invalid": runner.invalid, "errors": runner.errors,
        "max_plies_games": runner.max_plies_games,
        "repetition_events": runner.repetition_events,
        "threefold_events": runner.threefold_events,
        "fivefold_events": runner.fivefold_events,
        "cycle_events": runner.cycle_events,
        "shuffle_events": runner.shuffle_events,
        "compute": float(first["snapshot"].get("compute_time", 0.0)),
        "games_played": games,
        "workers": first["workers"],
        "gate_stats": first["gate_stats"],
        "colour_split": color_split(runner),
        "mode": first.get("mode", "WEIGHTS_ONLY"),
        "candidate_caps": first.get("candidate_caps", {}),
        "baseline_caps": first.get("baseline_caps", {}),
        "game_records": list(getattr(runner, "game_records", []) or []),
    }
    wall = first["wall"]

    # --- automatic boundary extension (cumulative) -------------------------
    verdict = version_verdict(total["wins"], total["draws"], total["losses"],
                              invalid=total["invalid"], errors=total["errors"],
                              stage=stage, threshold=float(args.threshold))
    if verdict["needs_extension"] and not args.no_auto_extend:
        extra = int(BOUNDARY_EXTENSION_GAMES)
        print(f"[version-gate] boundary result "
              f"{verdict['win_rate'] * 100:.1f}% within "
              f"{BOUNDARY_BAND * 100:.0f}pp of threshold — auto-extending by "
              f"+{extra} games (cumulative).", flush=True)
        second = run_match(args.candidate, args.baseline, extra, args.depth,
                           args.movetime, args.max_plies, args.workers,
                           args.inference_concurrency, int(args.seed) + 1,
                           cand_label, base_label,
                           full_generation=bool(args.full_generation))
        r2 = second["runner"]
        for k in ("wins", "losses", "draws", "invalid", "errors",
                  "max_plies_games", "repetition_events", "threefold_events",
                  "fivefold_events", "cycle_events", "shuffle_events"):
            total[k] += getattr(r2, k, 0)
        total["game_records"] = list(total.get("game_records", [])) + list(
            getattr(r2, "game_records", []) or [])
        total["compute"] += float(second["snapshot"].get("compute_time", 0.0))
        total["games_played"] += extra
        wall += second["wall"]
        # merge colour split
        cs2 = color_split(r2)
        for side in ("white", "black"):
            for k in ("W", "L", "D", "games"):
                total["colour_split"][side][k] += cs2[side][k]

    report = build_report(args, total, wall)
    g = report["gate"]
    s = report["score"]
    print(f"[version-gate] W={s['wins']} L={s['losses']} D={s['draws']} "
          f"win_rate={s['win_rate'] * 100:.1f}% "
          f"draw_rate={s['draw_rate'] * 100:.1f}% "
          f"loss_rate={s['loss_rate'] * 100:.1f}% "
          f"chess_score={s['chess_score']:.3f} "
          f"valid={s['valid']}/{total['games_played']} "
          f"invalid={s['invalid']} errors={s['errors']}", flush=True)
    cs = report["colour_split"]
    print(f"[version-gate] white(cand) W/L/D={cs['white']['W']}/"
          f"{cs['white']['L']}/{cs['white']['D']} "
          f"black(cand) W/L/D={cs['black']['W']}/"
          f"{cs['black']['L']}/{cs['black']['D']}", flush=True)
    st = report["statistics"]
    print(f"[version-gate] 95% CI win_rate={st['win_rate_95ci']} "
          f"elo={st['elo_vs_baseline']:+.0f} "
          f"elo_CI={st['elo_95ci']}", flush=True)
    print(f"[version-gate] max_length={report['diagnostics']['max_length_games']} "
          f"rep={report['diagnostics']['repetition_events']} "
          f"threefold={report['diagnostics']['threefold_events']} "
          f"fivefold={report['diagnostics']['fivefold_events']}", flush=True)
    print(f"[perf] wall_s={report['timing']['wall_s']} "
          f"compute_s={report['timing']['compute_s']} "
          f"games/sec={report['timing']['games_per_sec']}", flush=True)
    if g["passed"] and stage != "FINAL":
        print(f"[version-gate] stage={stage} PASS (screening) — champion "
              f"unchanged; confirm on FINAL (1000 games).", flush=True)
    elif g["passed"]:
        print("[version-gate] FINAL PASS — candidate may be promoted (atomic "
              "promotion via training/model_registry).", flush=True)
    else:
        print(f"[version-gate] {stage} FAIL ({'; '.join(g['reasons']) or 'below bar'}) "
              f"— do NOT create the next version; diagnose -> hard-mine -> "
              f"teacher reanalysis -> retrain same version -> arena again.",
              flush=True)

    try:
        stored = store_gate_matches(report)
        print(f"[match-store] stored {stored} games", flush=True)
    except Exception as exc:
        print(f"[match-store] skipped: {exc}", flush=True)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = args.out or os.path.join(
        REPORTS_DIR,
        f"version_gate_{str(args.candidate_version or 'cand')}_vs_"
        f"{str(args.baseline_version or 'base')}_{stage}_{int(time.time())}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[version-gate] report={out_path}", flush=True)
    return 0 if (g["passed"] and float(args.threshold) >= THRESHOLD - 1e-12) else 2


if __name__ == "__main__":
    raise SystemExit(main())
