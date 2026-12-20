"""Build Model Lab rating cards from REAL measured evidence only.

Sources (all local, all measured):
  arena.sqlite games  -> per-model raw W/L/D (valid games only: WIN/LOSS/
                         DRAW with a non-empty move list; ERROR excluded).
  data/perf/*.json    -> pos/sec, p50 think latency, crashes/illegal moves.
  (measurement/tactics, conversion, Elo-CI stay unscored when absent:
   missing category = UNKNOWN, never 0.)

Ambiguous arena labels ('champion', 'A', 'good', ...) are NOT attributed
to any version. Only exact checkpoint basenames (+ explicit V10.x
baseline/candidate labels) count.

Usage: python tools/build_lab_cards.py [--version 10.3]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import DATA_DIR, MODELS_DIR
except Exception:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(_ROOT, "data")
    MODELS_DIR = os.path.join(_ROOT, "models")


def _version_of(basename: str) -> str | None:
    try:
        from engine.capabilities import version_for_model_path
        return version_for_model_path(
            os.path.join(MODELS_DIR, basename))
    except Exception:
        return None


def name_map() -> dict:
    """Arena label (lowercased) -> version. High-confidence only."""
    m = {}
    for p in glob.glob(os.path.join(MODELS_DIR, "*.pt")):
        b = os.path.basename(p)
        try:
            if os.path.getsize(p) <= 0:
                continue
        except Exception:
            continue
        v = _version_of(b)
        if v:
            m[b.lower()] = v
            m[p.lower()] = v
    for label, v in (("v10.3-baseline", "10.3"), ("v10.3-candidate", "10.3"),
                     ("v10.2-baseline", "10.2"), ("v10.4-candidate", "10.4"),
                     ("v10", "10.0")):
        m[label] = v
    return m


def arena_wld(nmap: dict) -> dict:
    """version -> {games, wins, draws, losses}. Result is stored from
    WHITE's perspective (WIN = white won)."""
    db = os.path.join(DATA_DIR, "arena", "arena.sqlite3")
    out: dict = {}
    if not os.path.isfile(db):
        return out
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    try:
        rows = c.execute("SELECT white_model, black_model, result, "
                         "moves_uci FROM games").fetchall()
    finally:
        c.close()
    for r in rows:
        res = (r["result"] or "").upper()
        if res not in ("WIN", "LOSS", "DRAW"):
            continue  # ERROR/INVALID never count as wins for anyone
        if not (r["moves_uci"] or "").strip():
            continue  # eval probes carry no moves
        for side, model in (("w", r["white_model"]), ("b", r["black_model"])):
            v = nmap.get(str(model or "").strip().lower())
            if not v:
                continue
            d = out.setdefault(v, {"games": 0, "wins": 0, "draws": 0,
                                   "losses": 0})
            d["games"] += 1
            if res == "DRAW":
                d["draws"] += 1
            elif (res == "WIN") == (side == "w"):
                d["wins"] += 1
            else:
                d["losses"] += 1
    return out


def perf_evidence() -> dict:
    """basename -> {pos_per_sec, p50_think_ms, moves, crashes, illegal}."""
    out: dict = {}
    for p in glob.glob(os.path.join(DATA_DIR, "perf", "*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        base = os.path.basename(d.get("model", ""))
        if not base:
            continue
        ev: dict = {}
        try:
            b1 = (d.get("nn_batches") or {}).get("1") or {}
            if b1.get("pos_per_sec"):
                ev["pos_per_sec"] = float(b1["pos_per_sec"])
        except Exception:
            pass
        try:
            ml = d.get("move_latency_ms") or {}
            if ml.get("p50") is not None:
                ev["p50_think_ms"] = float(ml["p50"])
                ev["moves"] = int(ml.get("n", 0) or 0)
        except Exception:
            pass
        try:
            s = d.get("search") or {}
            ev["crashes"] = int(s.get("crashes", 0) or 0)
            ev["illegal"] = int(s.get("illegal", 0) or 0)
        except Exception:
            pass
        if ev:
            prev = out.get(base)
            # keep the entry with more timed moves (richer evidence)
            if prev is None or ev.get("moves", 0) >= prev.get("moves", 0):
                out[base] = ev
    return out


def build(version: str | None = None) -> list:
    from arena.model_lab import save_card
    nmap = name_map()
    wld = arena_wld(nmap)
    perf = perf_evidence()
    # version -> representative basename (for perf join)
    ver_base: dict = {}
    for label, v in nmap.items():
        if os.path.sep not in label and label.endswith(".pt"):
            ver_base.setdefault(v, label)
    targets = [version] if version else sorted(
        set(list(wld) + [v for v in ver_base]))
    cards = []
    for v in targets:
        ev: dict = {}
        if v in wld:
            d = wld[v]
            ev["arena"] = {**d, "baseline": "mixed arena field"}
        for vv, base in ver_base.items():
            if vv == v and base in perf:
                p = perf[base]
                if p.get("pos_per_sec") or p.get("p50_think_ms") is not None:
                    ev["perf"] = {
                        "pos_per_sec": p.get("pos_per_sec"),
                        "p50_think_ms": p.get("p50_think_ms")}
                ev["stability"] = {
                    "moves": p.get("moves", 0),
                    "crashes": p.get("crashes", 0),
                    "illegal_moves": p.get("illegal", 0)}
                break
        if not ev:
            print(f"{v}: no evidence -> card not written (stays UNRATED)")
            continue
        # Merge with existing card evidence (§120: never drop measured
        # sections like conversion/measurement/policy/council). Fresh
        # arena/perf/stability overwrite; everything else is preserved.
        try:
            from arena.model_lab import LAB_DIR
            _old_path = os.path.join(LAB_DIR, f"{v}.json")
            if os.path.isfile(_old_path):
                with open(_old_path, encoding="utf-8") as _f:
                    _old_ev = (json.load(_f) or {}).get("evidence", {}) or {}
                for _k, _vv in _old_ev.items():
                    ev.setdefault(_k, _vv)
        except Exception:
            pass
        card = save_card(v, ev)
        r = card["rating"]
        print(f"{v}: state={r['state']} conf={r['confidence']} "
              f"overall={r['overall']} subs={r['sub_scores']} "
              f"samples={r['samples']}")
        cards.append(card)
    return cards


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    args = ap.parse_args(argv)
    cards = build(args.version)
    print(f"wrote {len(cards)} rating cards (evidence-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
