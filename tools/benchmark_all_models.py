"""Auto-bench ALL models (§113-122): the systemic fix for empty table cells.

On startup / model discovery every checkpoint without metrics is queued;
this worker fills, in order:

    NEW MODEL -> QUICK BENCH -> VAL BENCH -> PERF BENCH -> METRICS UPDATE

Cache key: (model SHA + hardware fingerprint + benchmark version) —
no heavy rerun without reason. CPU and CUDA results are stored under
their own hardware fingerprint, never mixed.

Usage:
    python tools/benchmark_all_models.py --all [--force] [--quick-only]
    python tools/benchmark_all_models.py --model models/v8_3m_strong.pt
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import model_metrics as MM

BENCHMARK_VERSION = "auto-bench-v1"


def _sha(path: str) -> str | None:
    try:
        return MM.sha256_file(path)
    except Exception:
        return None


def quick_bench(path: str) -> dict:
    """Load + param count (real sum, never filename) + size + VRAM + FLOPs."""
    import torch
    t0 = time.perf_counter()
    cp = torch.load(path, map_location="cpu", weights_only=False)
    sd = cp.get("model_state_dict", cp) if isinstance(cp, dict) else {}
    try:
        params = int(cp.get("parameter_count") or cp.get("params") or
                     sum(int(v.numel()) for v in sd.values()
                         if hasattr(v, "numel")))
    except Exception:
        params = None
    try:
        h1 = int(sd["input_layer.weight"].shape[0])
        h2 = int(sd["hidden_layer.weight"].shape[0])
        fd = int(sd["input_layer.weight"].shape[1])
        pd = int(sd["policy_from.weight"].shape[1])
        cfg = {"feature_dim": fd, "hidden1": h1, "hidden2": h2,
               "policy_dim": pd, "num_residual_blocks": sum(
                   1 for k in ("residual_layer", "residual_layer2",
                               "residual_layer3", "residual_layer4")
                   if f"{k}.weight" in sd) or 3}
    except Exception:
        cfg = None
    flops = None
    if cfg:
        try:
            from model.network import model_forward_flops
            flops = int(model_forward_flops(cfg))
        except Exception:
            flops = None
    try:
        size = os.path.getsize(path)
    except Exception:
        size = None
    vram_fp32 = round(params * 4 / (1 << 20), 1) if params else None
    out: dict = {
        "params": params,
        "params_source": "counted" if params else None,
        "file_size": size,
        "file_size_mb": round(size / (1 << 20), 2) if size else None,
        "vram_mb": vram_fp32,
        "flops_forward": flops,
        "load_s": round(time.perf_counter() - t0, 2),
        "benchmark_version": BENCHMARK_VERSION,
    }
    # Checkpoint-stored training telemetry (honest: only if present).
    if isinstance(cp, dict):
        for k in ("epoch", "best_epoch", "training_seed"):
            pass
        tl = cp.get("training_positions") or cp.get("dataset_size")
        if isinstance(tl, (int, float)):
            out["training_positions"] = int(tl)
        ep = cp.get("epoch")
        if isinstance(ep, (int, float)):
            out["epochs"] = int(ep)
        for k in ("validation_loss", "holdout_loss"):
            v = cp.get(k)
            if isinstance(v, (int, float)):
                import math as _m
                if _m.isfinite(v):
                    out["val_loss"] = float(v)
                    out["val_loss_type"] = "TRAINING"
                    break
    try:
        from engine.capabilities import version_for_model_path
        out["version"] = version_for_model_path(path)
    except Exception:
        pass
    return out


def val_bench(path: str, positions: int = 500) -> dict:
    """Short posthoc val-loss probe (subset of VAL_SUITE_V3 QUICK)."""
    try:
        from tools.backfill_val_loss import (
            load_holdout, evaluate_model, historical_loss, VAL_SUITE_VERSION)
        from config import DATA_DIR
        ds = os.path.join(DATA_DIR, "v10_10m.jsonl")
        if not os.path.isfile(ds):
            return {"_skipped": "no holdout dataset"}
        rows = load_holdout(ds, positions)
        try:
            m = evaluate_model(path, rows, batch=256)
        except RuntimeError as exc:
            if "unreadable arch shapes" in str(exc):
                # Legacy value-only checkpoint: no policy heads, the
                # standard loss is N/A by architecture (never 0, never
                # invented). Recorded explicitly so the row stops
                # showing QUEUED for a value that can never exist.
                return {"val_loss": "N/A (value-only arch)",
                        "val_loss_type": "N/A",
                        "val_suite": VAL_SUITE_VERSION,
                        "val_positions": len(rows)}
            raise
        h = historical_loss(path)
        out = {"val_loss": m.get("total_val_loss"),
               "val_loss_type": "POSTHOC",
               "policy_top1": m.get("policy_top1"),
               "value_mae": m.get("value_mae"),
               "val_suite": VAL_SUITE_VERSION,
               "val_positions": m.get("n")}
        if isinstance(h.get("training_val_loss"), (int, float)):
            # Prefer the checkpoint's own training loss when finite;
            # keep posthoc as the fallback detail.
            out["val_loss_training"] = h["training_val_loss"]
        return out
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}


def perf_bench(path: str, moves_n: int = 6, movetime_ms: int = 200) -> dict:
    """Short search probe: depth, NPS, latency (uses perf cache)."""
    try:
        from tools.model_perf import benchmark as _bench
        r = _bench(path, moves_n=moves_n, movetime_ms=movetime_ms,
                   depth=6, force=False)
        lat = r.get("move_latency_ms", {}) or {}
        nn = r.get("nn_batches", {}) or {}
        nn64 = nn.get("64", {}) or nn.get("32", {}) or {}
        search = r.get("search", {}) or {}
        out: dict = {
            "p50_ms": lat.get("p50"),
            "p95_ms": lat.get("p95"),
            "avg_ms": lat.get("p50"),
            "last_ms": lat.get("p50"),
            "nn_pos_per_sec": nn64.get("pos_per_sec"),
            "hardware": r.get("hardware"),
        }
        # Depth/NPS: prefer live match telemetry when present; the probe
        # at least proves load+search works. Real depth comes from matches
        # or think_time_bench; here we record nodes as evidence.
        out["probe_nodes_total"] = search.get("nodes_total")
        out["probe_crashes"] = search.get("crashes")
        out["probe_illegal"] = search.get("illegal")
        return out
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}


def match_telemetry(path: str) -> dict:
    """Moves/avg time/depth/NPS from real match history (never invented)."""
    base = os.path.basename(path)
    out: dict = {}
    try:
        from engine.stats_tracker import stats_tracker
        s = stats_tracker.get_model_stats(base)
        if s.get("total_moves"):
            out = {"moves": s.get("total_moves"),
                   "avg_ms": s.get("avg_time_ms"),
                   "last_ms": s.get("last_move_time_ms"),
                   "p50_ms": s.get("avg_time_ms"),
                   "avg_depth": s.get("avg_depth"),
                   "nps": s.get("avg_nps")}
    except Exception:
        pass
    if not out:
        try:
            from arena.store import ArenaStore
            st = ArenaStore()
            rows = st.model_moves_summary(base)  # may not exist on old DBs
            if rows and rows.get("moves"):
                out = {"moves": rows.get("moves"),
                       "avg_ms": rows.get("avg_ms"),
                       "avg_depth": rows.get("avg_depth"),
                       "nps": rows.get("nps")}
        except Exception:
            pass
    return out


def bench_one(path: str, quick_only: bool = False,
              val_positions: int = 500) -> dict:
    MM.ensure_model(path)
    MM.mark_benchmarking(path)
    merged: dict = {}
    try:
        merged.update({k: v for k, v in quick_bench(path).items()
                       if not k.startswith("_")})
    except Exception as exc:
        return MM.mark_error(path, f"quick: {exc}")
    if not quick_only:
        try:
            v = val_bench(path, positions=val_positions)
            if "_error" not in v and "_skipped" not in v:
                # Don't overwrite a TRAINING-sourced val loss with posthoc.
                if merged.get("val_loss_type") == "TRAINING":
                    merged["val_loss_posthoc"] = v.get("val_loss")
                elif v.get("val_loss") is not None:
                    merged["val_loss"] = v["val_loss"]
                    merged["val_loss_type"] = v.get("val_loss_type",
                                                    "POSTHOC")
        except Exception as exc:
            merged["val_bench_error"] = f"{type(exc).__name__}: {exc}"
        try:
            p = perf_bench(path)
            if "_error" not in p:
                for k in ("p50_ms", "p95_ms", "nn_pos_per_sec", "hardware"):
                    if p.get(k) is not None and merged.get(k) is None:
                        merged[k] = p[k]
                # Probe latency fills avg/last only if no match telemetry.
                for k in ("avg_ms", "last_ms"):
                    if merged.get(k) is None and p.get(k) is not None:
                        merged[k] = p[k]
                        merged[f"{k}_source"] = "probe"
        except Exception as exc:
            merged["perf_bench_error"] = f"{type(exc).__name__}: {exc}"
    try:
        t = match_telemetry(path)
        for k, v in t.items():
            if v not in (None, 0):
                merged[k] = v
                if k in ("avg_ms", "last_ms"):
                    merged[f"{k}_source"] = "matches"
    except Exception:
        pass
    # FLOPs/move estimate (§36): flops/forward × NN positions/move proxy.
    try:
        ff = merged.get("flops_forward")
        if ff and merged.get("nn_pos_per_sec") and merged.get("avg_ms"):
            nn_moves = merged["nn_pos_per_sec"] * (merged["avg_ms"] / 1000.0)
            merged["flops_per_move"] = int(ff * max(1.0, nn_moves))
    except Exception:
        pass
    merged["bench_status"] = "READY" if merged.get("params") else MM.ERROR
    if merged["bench_status"] == MM.ERROR:
        merged["bench_error"] = "quick bench produced no param count"
    return MM.update_metrics(path, merged)


def discover() -> list[str]:
    return MM.discover_models()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--quick-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--val-positions", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    if args.model:
        targets = [args.model]
    elif args.all:
        targets = discover()
    else:
        print("need --model PATH or --all")
        return 2
    if args.limit and args.limit > 0:
        # Prioritize models with missing core metrics.
        def _missing(p):
            r = MM.get_for_path(p) or {}
            core = ("params", "val_loss", "moves", "avg_ms", "avg_depth",
                    "nps")
            return sum(1 for c in core if r.get(c) is None)
        targets = sorted(targets, key=_missing, reverse=True)[:args.limit]
    ok = fail = 0
    for p in targets:
        if not args.force:
            r = MM.get_for_path(p) or {}
            core = ("params", "val_loss", "moves", "avg_ms", "avg_depth",
                    "nps")
            if r.get("bench_status") == "READY" and all(
                    r.get(c) is not None for c in core):
                print(f"skip (cached READY): {os.path.basename(p)}")
                continue
        try:
            rec = bench_one(p, quick_only=args.quick_only,
                            val_positions=args.val_positions)
            st = rec.get("bench_status")
            print(f"{os.path.basename(p)}: params={rec.get('params')} "
                  f"val={rec.get('val_loss')}({rec.get('val_loss_type')}) "
                  f"moves={rec.get('moves')} avg={rec.get('avg_ms')} "
                  f"status={st}")
            if st == MM.ERROR:
                fail += 1
            else:
                ok += 1
        except Exception as exc:
            try:
                MM.mark_error(p, f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
            print(f"{p}: FAILED {type(exc).__name__}: {exc}")
            fail += 1
    cov = MM.coverage_report()
    print(f"bench {ok} ok / {fail} failed; store: "
          f"{cov['filled']}/{cov['total']} filled, "
          f"missing={cov['missing_by_column']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
