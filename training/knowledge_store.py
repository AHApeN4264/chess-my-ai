"""Continuous knowledge store: versioned, deduplicated, retention-managed.

Collect -> verify -> deduplicate -> teacher analysis -> quality filter ->
next training cycle. Weights are NEVER updated mid-game; ingestion runs
offline only (arena/gate/selfplay/autoplay-postmortem).

Storage: data/knowledge/positions.jsonl (append-only) + index by canonical
FEN. Retention: canonical dedup + family clustering + difficulty/novelty/
importance/failure-frequency scoring — high-value positions survive.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

try:
    from config import DATA_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")

STORE_DIR = os.path.join(DATA_DIR, "knowledge")
POSITIONS_PATH = os.path.join(STORE_DIR, "positions.jsonl")

SCHEMA_FIELDS = ("fen", "source_game", "model_version", "candidate_moves",
                 "chosen_move", "result", "teacher_move", "teacher_score",
                 "multipv", "wdl", "mate", "failure_reason",
                 "council_correction", "difficulty", "novelty",
                 "times_trained", "last_used", "verified")


def canonical_fen(fen: str) -> str:
    try:
        return " ".join(str(fen).split()[:4])
    except Exception:
        return str(fen)


def _load_all() -> list[dict]:
    rows = []
    if not os.path.isfile(POSITIONS_PATH):
        return rows
    with open(POSITIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def importance(row: dict) -> float:
    """Retention score: failures + council corrections + novelty win."""
    s = 1.0
    if row.get("failure_reason"):
        s += 3.0
    if row.get("council_correction"):
        s += 2.0
    if row.get("mate") not in (None, 0):
        s += 2.0
    s += float(row.get("difficulty", 0.0) or 0.0)
    s += float(row.get("novelty", 0.0) or 0.0)
    s -= 0.1 * int(row.get("times_trained", 0) or 0)
    return round(s, 3)


def ingest(rows: list[dict], verify_teacher=None) -> dict:
    """Offline ingest with canonical dedup. verify_teacher(fen)->teacher
    dict is optional; unverified rows land with verified=false and are
    EXCLUDED from training selection until verified."""
    os.makedirs(STORE_DIR, exist_ok=True)
    existing = {canonical_fen(r.get("fen", "")) for r in _load_all()}
    added, dupes = 0, 0
    with open(POSITIONS_PATH, "a", encoding="utf-8") as f:
        for r in rows:
            fen = canonical_fen(r.get("fen", ""))
            if not fen or fen in existing:
                dupes += 1
                continue
            rec = {k: r.get(k) for k in SCHEMA_FIELDS}
            rec["fen"] = r.get("fen", "")
            rec["times_trained"] = int(r.get("times_trained", 0) or 0)
            rec["last_used"] = r.get("last_used")
            teacher = None
            if verify_teacher is not None:
                try:
                    teacher = verify_teacher(rec["fen"])
                except Exception:
                    teacher = None
            if teacher:
                rec["teacher_move"] = teacher.get("best_move")
                rec["teacher_score"] = teacher.get("cp")
                rec["multipv"] = teacher.get("alternatives")
                rec["wdl"] = teacher.get("wdl")
                rec["mate"] = teacher.get("mate")
                rec["verified"] = True
            else:
                rec["verified"] = bool(r.get("verified", False))
            rec["importance"] = importance(rec)
            rec["stored_at"] = time.time()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing.add(fen)
            added += 1
    return {"added": added, "dupes": dupes, "path": POSITIONS_PATH}


def select_for_training(limit: int = 5000, min_importance: float = 2.0,
                        categories: dict | None = None) -> list[dict]:
    """Verified-only selection, importance-ordered (retention in action)."""
    rows = [r for r in _load_all() if r.get("verified")]
    if categories:
        rows = [r for r in rows
                if r.get("failure_reason") in categories
                or r.get("source_game") in categories
                or not categories.get("only")]
    rows.sort(key=lambda r: float(r.get("importance", 0.0)), reverse=True)
    return [r for r in rows
            if float(r.get("importance", 0.0)) >= min_importance][:limit]


def mark_trained(fens: list[str]) -> int:
    rows = _load_all()
    want = {canonical_fen(f) for f in fens}
    n = 0
    for r in rows:
        if canonical_fen(r.get("fen", "")) in want:
            r["times_trained"] = int(r.get("times_trained", 0) or 0) + 1
            r["last_used"] = time.time()
            n += 1
    os.makedirs(STORE_DIR, exist_ok=True)
    with open(POSITIONS_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n


def stats() -> dict:
    rows = _load_all()
    return {"total": len(rows),
            "verified": sum(1 for r in rows if r.get("verified")),
            "with_failures": sum(1 for r in rows
                                 if r.get("failure_reason")),
            "with_corrections": sum(1 for r in rows
                                    if r.get("council_correction")),
            "path": POSITIONS_PATH}
