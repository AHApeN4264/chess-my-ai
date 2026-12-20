"""Data scaling policy: dataset must grow with model capacity (§10-14).

Honest contract: the numbers below are ORIENTING minimums, not absolute
truth. Rapid generations (V11-V14) are never blocked by LOW readiness,
but the site must label them UNDERTRAINED FOR CAPACITY when the corpus
is clearly too small. V15 (deep mode) SHOULD be data-ready.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.version_policy import MAJOR_PARAM_CLASS, PARAM_TARGETS

# Orienting minimums: verified unique positions per generation.
MIN_VERIFIED_POSITIONS: dict[int, int] = {
    10: 30_000,
    11: 200_000,
    12: 400_000,
    13: 1_000_000,
    14: 2_000_000,
    15: 4_000_000,
    16: 5_000_000,
    17: 6_000_000,
}

KNOWLEDGE_TYPES = ("opening", "middlegame", "endgame", "quiet",
                   "tactics", "conversion", "defense")


def recommended_minimum(major: int) -> int:
    return int(MIN_VERIFIED_POSITIONS.get(int(major), 200_000))


def count_verified_positions(paths: list[str]) -> dict:
    """Count unique positions (by FEN norm) across jsonl datasets."""
    seen: set[str] = set()
    files = 0
    rows = 0
    for p in paths:
        if not p or not os.path.isfile(p):
            continue
        files += 1
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rows += 1
                    try:
                        import json as _j
                        r = _j.loads(line)
                        fen = str(r.get("fen", "")).strip().split(" ;")[0]
                        # Normalize: board + side + castling + ep (no clocks).
                        parts = fen.split()
                        key = " ".join(parts[:4]) if len(parts) >= 4 else fen
                        if key:
                            seen.add(key)
                    except Exception:
                        continue
        except Exception:
            continue
    return {"unique_positions": len(seen), "rows": rows, "files": files}


def readiness(major: int, verified_unique: int) -> dict:
    """LOW / MEDIUM / GOOD + UNDERTRAINED flag for rapid generations."""
    minimum = recommended_minimum(major)
    ratio = (verified_unique / minimum) if minimum else 0.0
    if ratio >= 1.0:
        level = "GOOD"
    elif ratio >= 0.4:
        level = "MEDIUM"
    else:
        level = "LOW"
    try:
        target = PARAM_TARGETS[MAJOR_PARAM_CLASS[int(major)]]
    except Exception:
        target = None
    undertrained = bool(level == "LOW" and int(major) >= 11)
    return {
        "generation": f"V{major}",
        "model_capacity_params": target,
        "verified_unique": int(verified_unique),
        "recommended_minimum": minimum,
        "coverage_ratio": round(ratio, 3),
        "readiness": level,
        "undertrained_for_capacity": undertrained,
        "label": ("UNDERTRAINED FOR CAPACITY" if undertrained
                  else ("DATA-READY" if level == "GOOD" else "PARTIAL DATA")),
        "blocks_training": False,  # rapid scale never blocked (§13)
        "blocks_deep_v15": bool(int(major) == 15 and level != "GOOD"),
    }


def default_corpus_paths(data_dir: str | None = None) -> list[str]:
    import glob as _g
    base = data_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    outs: list[str] = []
    for pat in ("*.jsonl", "datasets/*.jsonl", "v11_bank/*.jsonl"):
        outs.extend(sorted(_g.glob(os.path.join(base, pat))))
    return outs


def report(major: int, paths: list[str] | None = None) -> dict:
    paths = paths if paths is not None else default_corpus_paths()
    counts = count_verified_positions(paths)
    r = readiness(major, counts["unique_positions"])
    return {**r, **counts,
            "knowledge_types_expected": list(KNOWLEDGE_TYPES)}


def main(argv=None) -> int:
    import argparse
    import json as _j
    ap = argparse.ArgumentParser()
    ap.add_argument("--major", type=int, default=11)
    ap.add_argument("--paths", nargs="*", default=None)
    args = ap.parse_args(argv)
    r = report(args.major, args.paths)
    print(f"Model capacity: "
          f"{r['model_capacity_params'] or '?'} params "
          f"(V{args.major})")
    print(f"Verified positions: {r['unique_positions']:,}")
    print(f"Recommended minimum: {r['recommended_minimum']:,}")
    print(f"Readiness: {r['readiness']} "
          f"(coverage {r['coverage_ratio']:.1%}) — {r['label']}")
    if r["blocks_deep_v15"]:
        print("V15 deep training SHOULD WAIT for more verified data.")
    print(_j.dumps(r, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
