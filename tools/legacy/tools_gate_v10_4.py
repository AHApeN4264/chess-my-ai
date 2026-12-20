"""Backwards-compatible wrapper: V10.4 vs V10.3 via the universal gate.

All promotion rules live in training/version_policy.py; the match itself is
run by tools.legacy.tools_version_gate. This file only maps the old CLI onto it so
existing commands keep working:

    python -m tools.legacy.tools_gate_v10_4 --games 100 --workers 8
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MODELS_DIR
from tools.legacy.tools_version_gate import main as _universal_main

CANDIDATE = os.path.join(MODELS_DIR, "v10_10m_v10_4.pt")
BASELINE = os.path.join(MODELS_DIR, "v10_10m_v10_3.pt")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--candidate", default=CANDIDATE)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--workers", default="8")
    ap.add_argument("--inference-concurrency", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--stage", default="A")
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-same-size", action="store_true")
    ap.add_argument("--no-auto-extend", action="store_true")
    ap.add_argument("--full-generation", action="store_true")
    known, _rest = ap.parse_known_args(argv)
    fwd = ["--candidate", known.candidate, "--baseline", known.baseline,
           "--candidate-version", "10.4", "--baseline-version", "10.3",
           "--stage", str(known.stage),
           "--depth", str(known.depth), "--movetime", str(known.movetime),
           "--max-plies", str(known.max_plies), "--workers", str(known.workers),
           "--seed", str(known.seed)]
    if known.games is not None:
        fwd += ["--games", str(known.games)]
    if known.inference_concurrency is not None:
        fwd += ["--inference-concurrency", str(known.inference_concurrency)]
    if known.threshold is not None:
        fwd += ["--threshold", str(known.threshold)]
    if known.out:
        fwd += ["--out", known.out]
    if known.no_auto_extend:
        fwd += ["--no-auto-extend"]
    if known.full_generation:
        fwd += ["--full-generation"]
    return int(_universal_main(fwd))


if __name__ == "__main__":
    raise SystemExit(main())
