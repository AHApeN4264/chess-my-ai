"""Build versioned knowledge corpus (§24): absorb + convert + dedup.

Combines:
  * same-schema jsonl datasets (a02/a03/a05/v8/v9/curriculum/hard...)
  * data/v11_bank/merged.jsonl via adapter (nested `row` + wdl/category)
  * data/factory/knowledge-*-v1.jsonl (fresh factory rows)
into data/factory/combined-v1.jsonl + manifest JSON
(hash/unique/category/teacher distribution).

tiers.jsonl (no moves) and selfplay_archive.jsonl (unlabeled games)
are NOT absorbed — recorded as future sources, never silently dropped.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess

from config import DATA_DIR
from training.data_factory import (fen_key, phase_of, difficulty_of,
                                    FactoryState)

FACTORY_DIR = os.path.join(DATA_DIR, "factory")

# Same-schema files worth absorbing (training schema: fen/best_move/value).
ABSORB_PATTERNS = [
    "a02_mix.jsonl", "a02_curriculum.jsonl", "a02_base_12k.jsonl",
    "a03_mix.jsonl", "a04_mix.jsonl", "a04_mined_labeled.jsonl",
    "a05_mix.jsonl", "a05_distilled.jsonl", "a05_defense_labeled.jsonl",
    "a06_mix.jsonl", "a06_conv_labeled.jsonl",
    "v10_10m.jsonl", "v10_10m_v10_4_a01.jsonl",
    "v10_4_hard_mix.jsonl", "v10_4_mined_hard*.jsonl",
    "v12_gen_1k5.jsonl",
    "v8_3m_strong.jsonl", "v8_fixed.jsonl", "v8_gen3.jsonl",
    "v8_gen4*.jsonl", "v8_hard_master.jsonl", "v8_hard_p1.jsonl",
    "v8_material_fix*.jsonl",
    "v9_foundation.jsonl", "v9_p1.jsonl", "v9_p2.jsonl", "v9_p3.jsonl",
    "v9_p4.jsonl",
    "conversion_v2.jsonl", "rep_hard_labeled.jsonl", "value_hard.jsonl",
    "a02_extra_labeled.jsonl", "a02_hard_labeled.jsonl",
    "a03_extra_labeled.jsonl", "a04_attack.jsonl", "a03_attack.jsonl",
    "a06_rank.jsonl", "policy_ab_600.jsonl",
]


def adapt_merged_row(r: dict) -> dict | None:
    inner = r.get("row") or {}
    fen = inner.get("fen") or r.get("fen")
    best = inner.get("best_move") or r.get("best_move")
    if not fen or not best:
        return None
    try:
        b = chess.Board(fen)
        if chess.Move.from_uci(best) not in b.legal_moves:
            return None
    except Exception:
        return None
    wdl = r.get("wdl") or {}
    alts = inner.get("alternatives") or r.get("multipv") or []
    try:
        alt_list = [[str(u), float(s)] for u, s in alts[:10]]
    except Exception:
        alt_list = []
    val = float(inner.get("value", r.get("value", 0.0)))
    return {
        "fen": fen, "best_move": best, "value": val,
        "alternatives": alt_list,
        "tactical": 0,
        "win_probability": float(wdl.get("win_probability", 0.5)),
        "mate_target": float(wdl.get("mate_target", 0.5)),
        "conversion": 1.0 if val >= 0.55 else 0.0,
        "material": 0.0,
        "source": f"merged:{r.get('source', '?')}",
        "teacher": str(r.get("teacher", "legacy_mixed")),
        "teacher_strength": "NORMAL",
        "confidence": 0.5 if r.get("confidence") == "unmeasured" else 0.7,
        "phase": phase_of(b),
        "color": "white" if b.turn == chess.WHITE else "black",
        "category": r.get("category", "general"),
        "difficulty": (r.get("difficulty")
                       if r.get("difficulty") not in (None, "unknown")
                       else difficulty_of(val, alt_list)),
        "family": fen_key(fen),
        "verification_status": ("teacher-verified"
                                if r.get("verified") else "legacy-unverified"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        FACTORY_DIR, "combined-v1.jsonl"))
    ap.add_argument("--manifest", default=os.path.join(
        FACTORY_DIR, "combined-v1.manifest.json"))
    args = ap.parse_args(argv)

    state = FactoryState()  # noqa: F841 (kept for future quota use)
    # NOTE: corpus assembly uses its own LOCAL dedup set, NOT the global
    # factory novelty index (which already contains the whole corpus —
    # filtering against it would absorb zero rows).
    local_seen: set[str] = set()

    absorbed: list[dict] = []
    teachers: dict[str, int] = {}
    files_used: list[dict] = []

    def _take(row: dict, origin: str):
        key = fen_key(row.get("fen", ""))
        if not key or key in local_seen:
            return False
        local_seen.add(key)
        # Enrich minimal quality fields if absent (legacy files).
        try:
            b = chess.Board(row["fen"])
            row.setdefault("phase", phase_of(b))
            row.setdefault("color",
                           "white" if b.turn == chess.WHITE else "black")
            row.setdefault("difficulty",
                           difficulty_of(float(row.get("value", 0.0)),
                                         row.get("alternatives", [])))
            row.setdefault("family", key)
            row.setdefault("verification_status", "legacy-unverified")
            row.setdefault("source", f"legacy:{origin}")
            row.setdefault("teacher", "unknown-legacy")
            row.setdefault("teacher_strength", "UNKNOWN")
            row.setdefault("category", "general")
        except Exception:
            return False
        absorbed.append(row)
        teachers[str(row.get("teacher"))] = \
            teachers.get(str(row.get("teacher")), 0) + 1
        return True

    for pat in ABSORB_PATTERNS:
        for p in sorted(glob.glob(os.path.join(DATA_DIR, pat))):
            n_take, n_all = 0, 0
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        n_all += 1
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if "fen" not in r or "best_move" not in r:
                            continue
                        try:
                            b = chess.Board(r["fen"])
                            if chess.Move.from_uci(r["best_move"]) \
                                    not in b.legal_moves:
                                continue
                        except Exception:
                            continue
                        if _take(r, os.path.basename(p)):
                            n_take += 1
            except Exception as exc:
                print(f"[corpus] skip {p}: {exc}")
                continue
            files_used.append({"file": os.path.basename(p), "rows": n_all,
                               "absorbed": n_take})

    # merged.jsonl via adapter.
    n_take = n_all = 0
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "v11_bank",
                                           "merged.jsonl"))):
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    n_all += 1
                    try:
                        r = adapt_merged_row(json.loads(line))
                    except Exception:
                        continue
                    if r and _take(r, "v11_bank/merged.jsonl"):
                        n_take += 1
        except Exception as exc:
            print(f"[corpus] skip {p}: {exc}")
    files_used.append({"file": "v11_bank/merged.jsonl", "rows": n_all,
                       "absorbed": n_take})

    # Fresh factory rows (shards + critical mining + material curriculum).
    n_take = n_all = 0
    pats = [os.path.join(FACTORY_DIR, "knowledge-*.jsonl"),
            os.path.join(FACTORY_DIR, "critical_*.jsonl"),
            os.path.join(FACTORY_DIR, "material-*.jsonl"),
            os.path.join(FACTORY_DIR, "loops-*.jsonl"),
            os.path.join(FACTORY_DIR, "corrections_verified.jsonl")]
    factory_files = []
    for pat in pats:
        factory_files.extend(sorted(glob.glob(pat)))
    for p in factory_files:
        if os.path.abspath(p) == os.path.abspath(args.out):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    n_all += 1
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if _take(r, os.path.basename(p)):
                        n_take += 1
        except Exception as exc:
            print(f"[corpus] skip {p}: {exc}")
    files_used.append({"file": "factory/knowledge-*.jsonl", "rows": n_all,
                       "absorbed": n_take})

    # Commit dedup AFTER collecting (all-or-nothing per build).
    for r in absorbed:
        local_seen.add(fen_key(r["fen"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in absorbed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256()
    with open(args.out, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    from collections import Counter
    cats = Counter(r.get("category") for r in absorbed)
    phases = Counter(r.get("phase") for r in absorbed)
    colors = Counter(r.get("color") for r in absorbed)
    diffs = Counter(r.get("difficulty") for r in absorbed)
    manifest = {
        "name": os.path.basename(args.out),
        "sha256": h.hexdigest(),
        "unique_positions": len(absorbed),
        "files": files_used,
        "category_distribution": dict(cats),
        "phase_distribution": dict(phases),
        "color_distribution": dict(colors),
        "difficulty_distribution": dict(diffs),
        "teacher_distribution": teachers,
        "future_sources_skipped": [
            "v11_bank/tiers.jsonl (no moves, unscored positions only)",
            "data/selfplay_archive.jsonl (unlabeled games, needs teacher)",
        ],
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    state.save()
    print(json.dumps({k: v for k, v in manifest.items()
                      if k not in ("files",)}, indent=2))
    print(f"[corpus] files={len(files_used)} "
          f"unique={len(absorbed)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
