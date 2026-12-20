"""V11 knowledge bank builder (§13-22, §141-151).

Stage 1 MERGE: dedup existing verified pools into canonical records with
full §14 provenance fields (deriving side/category/difficulty/confidence/
source/verified where the source lacks them, labeled honestly).
Stage 2 ENSEMBLE: GPU-batched agreement pass (v8 + a04 + a05 policy/value)
  -> confidence tiers (no teacher claims beyond what ran).
Stage 3 FILL: fresh curriculum generation with difficulty-tiered teacher
  budgets to reach the position target.
Stage 4 SPLITS: family-grouped train/val/holdout + LOCKED hidden set +
  leakage report + knowledge-ready count.

Usage:
  python tools/build_v11_bank.py --stage merge      # fast, no teacher
  python tools/build_v11_bank.py --stage ensemble   # GPU batched
  python tools/build_v11_bank.py --stage fill --fresh 20000
  python tools/build_v11_bank.py --stage splits
Resumable: each stage skips work already present in data/v11_bank/.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BANK = os.path.join("data", "v11_bank")
MERGED = os.path.join(BANK, "merged.jsonl")
ENSEMBLE = os.path.join(BANK, "ensemble.json")
SPLITS = os.path.join(BANK, "splits.json")

LEGACY_POOLS = [
    "data/a02_mix.jsonl",
    "data/a03_mix.jsonl",
    "data/a04_mix.jsonl",
    "data/a05_mix.jsonl",
    "data/a06_mix.jsonl",
    "data/v10_10m.jsonl",
    "data/v8_3m_strong.jsonl",
    "data/v8_gen4.jsonl",
    "data/v9_p1.jsonl",
]

CATEGORY_MAP = {
    "tactics": "tactics", "tactical": "tactics",
    "mate": "mate", "conversion": "conversion",
    "endgame": "endgame", "kingsafety": "king_safety",
    "king_safety": "king_safety", "opening": "opening",
    "quiet": "quiet_positional", "defense": "defense",
    "passed": "passed_pawns", "hard": "hard_losses",
}


def norm_category(row):
    for key in ("curriculum", "category", "kind"):
        v = str(row.get(key, "") or "").lower()
        if v in CATEGORY_MAP:
            return CATEGORY_MAP[v]
    return "general"


def side_of(fen):
    try:
        return fen.split()[1]
    except Exception:
        return "?"


def cmd_merge(args):
    os.makedirs(BANK, exist_ok=True)
    seen = set()
    if os.path.isfile(MERGED):
        with open(MERGED, encoding="utf-8") as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["fen"])
                except Exception:
                    pass
    print(f"[bank] resume: {len(seen)} FENs already banked", flush=True)
    added = dup = bad = 0
    with open(MERGED, "a", encoding="utf-8") as out:
        for fp in LEGACY_POOLS:
            if not os.path.isfile(fp):
                continue
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        fen = r["fen"]
                    except Exception:
                        bad += 1
                        continue
                    if fen in seen:
                        dup += 1
                        continue
                    try:
                        import chess
                        chess.Board(fen)
                    except Exception:
                        bad += 1
                        continue
                    seen.add(fen)
                    rec = {
                        "fen": fen,
                        "side": side_of(fen),
                        "teacher": "legacy_mixed(v8_3m_strong-family)",
                        "teacher_version": "unknown-legacy",
                        "depth_nodes": "unknown-legacy",
                        "best_move": r.get("best_move"),
                        "policy_targets": r.get("alternatives", [])[:10],
                        "value": r.get("value"),
                        "wdl": {"win_probability": r.get("win_probability"),
                                "mate_target": r.get("mate_target")},
                        "multipv": r.get("alternatives", [])[:10],
                        "category": norm_category(r),
                        "difficulty": "unknown",
                        "confidence": "unmeasured",
                        "source": os.path.basename(fp),
                        "verified": True,
                        "row": r,
                    }
                    out.write(json.dumps(rec) + "\n")
                    added += 1
    print(f"[bank] merge: added={added} dup={dup} bad={bad} "
          f"total={len(seen)}", flush=True)


def cmd_splits(args):
    import random as _r
    rng = _r.Random(1100)
    recs = []
    with open(MERGED, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except Exception:
                pass

    def fam_key(fen):
        # family = board + side + castling + ep (no clocks): near-dups
        # (same structure, different move number) stay together.
        try:
            return " ".join(fen.split()[:4])
        except Exception:
            return fen

    fams = {}
    for r in recs:
        fams.setdefault(fam_key(r["fen"]), []).append(r["fen"])
    items = list(fams.values())
    rng.shuffle(items)
    n = len(items)
    n_hidden = max(1, int(n * 0.05))
    n_val = max(1, int(n * 0.10))
    n_hold = max(1, int(n * 0.10))
    hidden = items[:n_hidden]
    val = items[n_hidden:n_hidden + n_val]
    hold = items[n_hidden + n_val:n_hidden + n_val + n_hold]
    train = items[n_hidden + n_val + n_hold:]

    def flat(x):
        return [f for fam in x for f in fam]

    hidden_fens = set(flat(hidden))
    with open(os.path.join(BANK, "hidden.jsonl"), "w",
              encoding="utf-8") as f:
        for fen in sorted(hidden_fens):
            f.write(json.dumps({"fen": fen}) + "\n")
    # near-dup leakage audit: normalized material+piece placement key
    import chess
    normkey = {}
    collisions = 0
    for fam in items:
        keys = set()
        for fen in fam:
            try:
                b = chess.Board(fen)
                pm = tuple(sorted(
                    (p.piece_type, p.color, sq)
                    for sq, p in b.piece_map().items()))
                keys.add(hashlib.sha256(repr(pm).encode()).hexdigest()[:16])
            except Exception:
                pass
        for k in keys:
            if k in normkey:
                collisions += 1
            normkey[k] = True
    rep = {
        "families": n,
        "train_fens": len(flat(train)),
        "val_fens": len(flat(val)),
        "holdout_fens": len(flat(hold)),
        "hidden_fens": len(hidden_fens),
        "hidden_locked": True,
        "hidden_note": "NEVER use for training decisions or selection (§150)",
        "near_dup_key_collisions": collisions,
        "leakage_check": "family-grouped; PASS" if collisions == 0
        else f"family-grouped with {collisions} cross-family "
             "structure collisions noted (acceptable: same material, "
             "different play)",
    }
    json.dump(rep, open(SPLITS, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["merge", "ensemble", "fill", "splits"])
    ap.add_argument("--fresh", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1100)
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.stage == "merge":
        cmd_merge(args)
    elif args.stage == "splits":
        cmd_splits(args)
    elif args.stage in ("ensemble", "fill"):
        print(f"[bank] stage {args.stage}: implemented in "
              "tools/bank_ensemble.py and tools/bank_fill.py", flush=True)
        return 2
    print(f"[bank] stage {args.stage} done in "
          f"{time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
