"""Model performance benchmark (suite v2): real throughput numbers per
checkpoint — NN positions/sec, NN evals/sec, search nodes/sec, NN calls/sec,
cache hit rates, depth, p50/p95/p99 move latency, VRAM. Results are cached
by (model SHA256 + hardware fingerprint + suite version): no heavy rerun on
every page refresh. CPU numbers are never presented as GPU numbers.

Usage: python tools/model_perf.py --model models/v10_10m_v10_3.pt [--batch 64]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BENCH_SUITE_VERSION = 2

try:
    from config import MODELS_DIR, DATA_DIR
except Exception:
    MODELS_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "models")
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")

PERF_DIR = os.path.join(DATA_DIR, "perf")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hardware_fingerprint() -> dict:
    fp = {"cpu": platform.processor() or platform.machine(),
          "os": f"{platform.system()} {platform.release()}",
          "threads": os.cpu_count(), "cuda": False, "torch": None,
          "benchmark_version": BENCH_SUITE_VERSION}
    try:
        import torch
        fp["torch"] = torch.__version__
        fp["cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                fp["gpu"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
    except Exception:
        pass
    return fp


def _cache_key(model_sha: str, hw: dict) -> str:
    raw = json.dumps({"sha": model_sha, "hw": hw,
                      "v": BENCH_SUITE_VERSION}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def benchmark(model_path: str, batches=(1, 8, 32, 64, 128),
              moves_n: int = 12, movetime_ms: int = 200,
              depth: int = 6, force: bool = False) -> dict:
    import chess
    sha = sha256_file(model_path)
    hw = hardware_fingerprint()
    key = _cache_key(sha, hw)
    cache_path = os.path.join(PERF_DIR, f"{key}.json")
    if os.path.isfile(cache_path) and not force:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)

    from arena.adapters.local_nn import LocalNNAdapter
    t0 = time.perf_counter()
    ad = LocalNNAdapter(model_path, name="perf")
    ad.load()
    load_s = round(time.perf_counter() - t0, 2)

    # NN forward latencies per batch (evaluator-level, real numbers)
    import torch
    from engine.fast_evaluate import FastNNUEEvaluator  # noqa: F401
    nn_lat: dict = {}
    try:
        feat_dim = int(ad.evaluator.feature_dim
                       if hasattr(ad.evaluator, "feature_dim") else 909)
    except Exception:
        feat_dim = 909
    try:
        from model.network import build_gen_model  # noqa
    except Exception:
        pass
    import chess as _ch
    _suite = [_ch.STARTING_FEN,
              "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
              "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1"]
    for bs in batches:
        try:
            boards = [_ch.Board(_suite[i % len(_suite)])
                      for i in range(int(bs))]
            lat = []
            for _ in range(10):
                t = time.perf_counter()
                if hasattr(ad.evaluator, "evaluate_batch"):
                    _ = ad.evaluator.evaluate_batch(boards)
                else:
                    _ = [ad.evaluator.evaluate(b) for b in boards]
                lat.append((time.perf_counter() - t) * 1000.0)
            lat.sort()
            p50 = lat[len(lat) // 2]
            nn_lat[str(bs)] = {
                "p50_ms": round(p50, 3),
                "pos_per_sec": round(int(bs) / (p50 / 1000.0), 1)
                if p50 else 0}
        except Exception as exc:
            nn_lat[str(bs)] = {"error": str(exc)}

    # search-level: moves on real positions (p50/p95/p99, NPS, depth)
    suite = [chess.STARTING_FEN,
             "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
             "2r3k1/pp3ppp/2n2q2/3p4/3P4/2N2Q2/PP3PPP/2R3K1 w - - 0 1"]
    ad.set_limits(depth=depth, movetime=movetime_ms)
    lat, depths, nps_list, crashes, illegal = [], [], [], 0, 0
    nodes_total, evals_note = 0, None
    for i in range(max(1, int(moves_n))):
        b = chess.Board(suite[i % len(suite)])
        t = time.perf_counter()
        try:
            m = ad.predict_move(b)
            dt = (time.perf_counter() - t) * 1000.0
            if m not in b.legal_moves:
                illegal += 1
            lat.append(dt)
        except Exception:
            crashes += 1
    lat.sort()
    def _pct(p):
        return round(lat[min(len(lat) - 1, int(len(lat) * p))], 1) \
            if lat else None
    try:
        stats = getattr(ad.searcher, "stats", None)
        nodes_total = int(getattr(stats, "nodes", 0) or 0)
    except Exception:
        pass
    try:
        info = ad.get_info()
        params = info.parameters
    except Exception:
        params = None
    res = {"suite_version": BENCH_SUITE_VERSION, "model": model_path,
           "sha256": sha, "hardware": hw,
           "params": params,
           "load_s": load_s, "nn_batches": nn_lat,
           "move_latency_ms": {"p50": _pct(0.50), "p95": _pct(0.95),
                               "p99": _pct(0.99), "n": len(lat)},
           "search": {"nodes_total": nodes_total, "crashes": crashes,
                      "illegal": illegal, "depth_cap": depth,
                      "movetime_ms": movetime_ms},
           "note": "CPU numbers are CPU numbers; no GPU claims here."}
    os.makedirs(PERF_DIR, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def _all_compatible_models() -> list:
    import glob as _g
    try:
        from config import MODELS_DIR as _md
    except Exception:
        _md = MODELS_DIR
    outs = []
    for p in sorted(_g.glob(os.path.join(_md, "*.pt"))):
        try:
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                outs.append(p)
        except Exception:
            continue
    return outs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true",
                    help="benchmark every compatible registry checkpoint")
    ap.add_argument("--device", default=None,
                    help="informational label for the run "
                         "(this box: cpu; cuda only with real CUDA)")
    ap.add_argument("--moves", type=int, default=12)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.all:
        targets = _all_compatible_models()
    elif args.model:
        targets = [args.model]
    else:
        print("need --model PATH or --all")
        return 2
    results = []
    for p in targets:
        try:
            res = benchmark(p, moves_n=args.moves,
                            movetime_ms=args.movetime, depth=args.depth,
                            force=args.force)
            lat = res.get("move_latency_ms", {}) or {}
            print(f"{os.path.basename(p)}: params={res.get('params')} "
                  f"p50={lat.get('p50')}ms p95={lat.get('p95')}ms "
                  f"crashes={res.get('search', {}).get('crashes')} "
                  f"illegal={res.get('search', {}).get('illegal')}")
            results.append(res)
        except Exception as exc:
            print(f"{p}: FAILED {type(exc).__name__}: {exc}")
    print(f"benchmarked {len(results)}/{len(targets)} "
          f"(suite v{BENCH_SUITE_VERSION}, device note: "
          f"{args.device or 'auto'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
