"""Factory auto-loop (§6-7): bounded foreground batches to a unique target.

    .venv\\Scripts\\python.exe tools/factory_loop.py --target-unique 500000 \\
        --batch 15000 --workers 12 --teacher models/v10_10m_v10_4_a05.pt

Resume-safe: loop state in data/factory/loop_state.json + the factory's
own dedup index. Unique counting = base combined manifest unique +
accepted rows from shards written after loop start (all pre-deduped).
Manifest rebuild happens ONCE at target (or --rebuild-every N iters),
never per batch.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.data_factory import (FACTORY_DIR, FactoryState, run_factory)

LOOP_STATE = os.path.join(FACTORY_DIR, "loop_state.json")


def latest_combined() -> tuple:
    cands = sorted(glob.glob(os.path.join(FACTORY_DIR,
                                          "combined-v*.manifest.json")),
                   key=os.path.getmtime)
    if not cands:
        return None, 0, 0.0
    mp = cands[-1]
    try:
        unique = int(json.load(open(mp, encoding="utf-8"))
                     .get("unique_positions") or 0)
    except Exception:
        unique = 0
    return mp, unique, os.path.getmtime(mp)


def load_loop() -> dict:
    try:
        return json.load(open(LOOP_STATE, encoding="utf-8"))
    except Exception:
        return {}


def save_loop(d: dict) -> None:
    tmp = LOOP_STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, LOOP_STATE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-unique", type=int, default=500000)
    ap.add_argument("--batch", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--teacher",
                    default=os.path.join("models", "v10_10m_v10_4_a05.pt"))
    ap.add_argument("--max-iters", type=int, default=1000)
    ap.add_argument("--rebuild-every", type=int, default=0,
                    help="rebuild combined manifest every N iters (0=only "
                         "at target)")
    ap.add_argument("--no-rebuild", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    target = int(args.target_unique)
    state = FactoryState()
    _mp, base_unique, _mt = latest_combined()
    prev = load_loop()
    if prev.get("target") == target and prev.get("base_manifest") == _mp:
        accepted = int(prev.get("accepted_so_far", 0))
        iters_done = int(prev.get("iters_done", 0))
        print(f"[loop] resume: base={base_unique} accepted_so_far={accepted} "
              f"iters_done={iters_done}", flush=True)
    else:
        accepted, iters_done = 0, 0
    out = args.out or os.path.join(
        FACTORY_DIR, f"knowledge-{target // 1000}k-v1.jsonl")
    t0 = time.time()
    it = 0
    while base_unique + accepted < target and it < args.max_iters:
        it += 1
        i0 = time.time()
        rep = run_factory(args.teacher, out, args.batch, args.workers,
                          state=state)
        got = int(rep.get("accepted", 0))
        accepted += got
        iters_done += 1
        el = time.time() - t0
        uh = accepted / max(el, 1e-6) * 3600.0
        tel = rep.get("telemetry", {})
        print(f"[loop] iter={iters_done} +{got} "
              f"total={base_unique + accepted}/{target} "
              f"unique/hour={uh:.0f} "
              f"dup={tel.get('duplicates')} rej={tel.get('rejected')} "
              f"iter_s={time.time() - i0:.0f}", flush=True)
        save_loop({"target": target, "base_manifest": _mp,
                   "base_unique": base_unique,
                   "accepted_so_far": accepted, "iters_done": iters_done,
                   "unique_per_hour": round(uh, 1), "at": time.time()})
        if args.rebuild_every and iters_done % args.rebuild_every == 0 \
                and not args.no_rebuild:
            _rebuild()
            _mp, base_unique, _mt = latest_combined()
            accepted = 0
            save_loop({"target": target, "base_manifest": _mp,
                       "base_unique": base_unique,
                       "accepted_so_far": 0, "iters_done": iters_done,
                       "at": time.time()})
    print(f"[loop] done: base={base_unique} accepted={accepted} "
          f"total={base_unique + accepted} target={target} "
          f"wall_h={(time.time() - t0) / 3600:.2f}", flush=True)
    if not args.no_rebuild and base_unique + accepted >= target:
        _rebuild()
    return 0


def _rebuild() -> None:
    from tools.build_knowledge_corpus import main as _build
    manifests = sorted(glob.glob(os.path.join(FACTORY_DIR,
                                              "combined-v*.manifest.json")))
    nxt = 1
    for m in manifests:
        try:
            v = int(os.path.basename(m).split("combined-v")[1].split(".")[0])
            nxt = max(nxt, v + 1)
        except Exception:
            continue
    out = os.path.join(FACTORY_DIR, f"combined-v{nxt}.jsonl")
    man = os.path.join(FACTORY_DIR, f"combined-v{nxt}.manifest.json")
    print(f"[loop] rebuilding -> {out}", flush=True)
    _build(["--out", out, "--manifest", man])


if __name__ == "__main__":
    raise SystemExit(main())
