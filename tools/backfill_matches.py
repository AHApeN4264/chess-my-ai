"""Match backfill: import historical games with REAL move lists into the
Match History Store. Sources: arena.sqlite `games` (moves_uci present),
gate reports with game_records. Evaluation probe rows carry no moves and
are SKIPPED (never fabricate). PGN results are reconstructed by replaying
the moves (real chess); non-terminal endings keep '*' with the stored
arena result preserved in metadata.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
import time

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _replay(initial_fen: str, moves: list):
    """Returns (played_moves, final_board_or_None). Stops at first illegal."""
    try:
        b = chess.Board(initial_fen or chess.STARTING_FEN)
    except Exception:
        b = chess.Board()
    played = []
    for u in moves or []:
        try:
            m = chess.Move.from_uci(u)
            if m not in b.legal_moves:
                break
            b.push(m)
            played.append(u)
        except Exception:
            break
    return played, b


def _pgn_result(board, stored: str) -> str:
    try:
        if board.is_checkmate():
            return "0-1" if board.turn == chess.WHITE else "1-0"
        if (board.is_stalemate() or board.is_insufficient_material()
                or board.is_fifty_moves() or board.is_repetition(3)):
            return "1/2-1/2"
    except Exception:
        pass
    return "*"


def _already_imported() -> set:
    """Keys already present in the Match History Store, so a re-run never
    duplicates games (§95-safe). Keys: ('arena', game_id) and
    ('gate', imported_from, moves_hash)."""
    import hashlib as _h
    keys = set()
    try:
        from arena.matches import _conn, _migrate
        _migrate()
        with _conn() as c:
            rows = c.execute(
                "SELECT versions_json FROM matches WHERE source LIKE "
                "'%-backfill'").fetchall()
        for r in rows:
            try:
                v = json.loads(r[0] or "{}")
            except Exception:
                continue
            if "arena_game_id" in v:
                keys.add(("arena", v.get("arena_game_id")))
            elif "imported_from" in v:
                keys.add(("gate", v.get("imported_from"),
                          v.get("moves_hash")))
    except Exception:
        pass
    return keys


def backfill_arena(db_path: str, skip: set | None = None) -> dict:
    from arena.matches import begin_match, record_moves_bulk, finish_match
    try:
        from engine.versions import snapshot as _vsnap
        versions = _vsnap()
    except Exception:
        versions = {}
    skip = skip or set()
    c = sqlite3.connect(db_path)
    c.row_factory = sqlite3.Row
    rows = c.execute("SELECT * FROM games ORDER BY id").fetchall()
    done = skipped = dup = 0
    for r in rows:
        try:
            if ("arena", r["id"]) in skip:
                dup += 1
                continue
            moves = (r["moves_uci"] or "").split()
            if not moves:
                skipped += 1
                continue
            played, board = _replay(r["initial_fen"], moves)
            if not played:
                skipped += 1
                continue
            mid = begin_match(
                source="arena-backfill",
                white={"model": r["white_model"]},
                black={"model": r["black_model"]},
                versions={**versions, "imported_from": "arena.sqlite",
                          "arena_game_id": r["id"],
                          "series_id": r["series_id"],
                          "arena_result": r["result"],
                          "arena_detail": (r["result_detail"] or "")[:200]},
                hardware={}, seed=None, opening="")
            record_moves_bulk(mid, played, r["initial_fen"] or "")
            finish_match(mid, result=_pgn_result(board, r["result"]),
                         termination=r["result_detail"] or "")
            done += 1
        except Exception:
            skipped += 1
            continue
    c.close()
    return {"imported": done, "skipped": skipped, "duplicates": dup}


def backfill_gate_reports(pattern: str = "reports/*.json",
                          skip: set | None = None) -> dict:
    import hashlib as _h
    from arena.matches import begin_match, record_moves_bulk, finish_match
    try:
        from engine.versions import snapshot as _vsnap
        versions = _vsnap()
    except Exception:
        versions = {}
    skip = skip or set()
    done = skipped = dup = 0
    for p in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for g in d.get("game_records", []) or []:
            try:
                moves = g.get("moves_uci") or []
                if not moves:
                    skipped += 1
                    continue
                mh = _h.sha256(" ".join(moves).encode()).hexdigest()[:16]
                if ("gate", p, mh) in skip:
                    dup += 1
                    continue
                played, board = _replay(g.get("initial_fen", ""), moves)
                if not played:
                    skipped += 1
                    continue
                mid = begin_match(
                    source="gate-backfill",
                    white={"model": g.get("white_model", "")},
                    black={"model": g.get("black_model", "")},
                    versions={**versions, "imported_from": p,
                              "moves_hash": mh,
                              "gate_result": g.get("result", "")},
                    hardware={}, seed=None, opening="")
                record_moves_bulk(mid, played, g.get("initial_fen", ""))
                finish_match(mid, result=_pgn_result(board, ""),
                             termination=g.get("termination", ""))
                done += 1
            except Exception:
                skipped += 1
                continue
    return {"imported": done, "skipped": skipped, "duplicates": dup}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arena-db", default="data/arena/arena.sqlite3")
    ap.add_argument("--skip-arena", action="store_true")
    ap.add_argument("--skip-gate", action="store_true")
    args = ap.parse_args(argv)
    already = _already_imported()
    print(f"already in store: {len(already)} (skipped as duplicates)")
    total = {"imported": 0, "skipped": 0, "duplicates": 0}
    if not args.skip_arena and os.path.isfile(args.arena_db):
        r = backfill_arena(args.arena_db, skip=already)
        print(f"arena.sqlite: imported={r['imported']} "
              f"skipped={r['skipped']} duplicates={r['duplicates']}")
        for k in ("imported", "skipped", "duplicates"):
            total[k] += r[k]
    if not args.skip_gate:
        r = backfill_gate_reports(skip=already)
        print(f"gate reports: imported={r['imported']} "
              f"skipped={r['skipped']} duplicates={r['duplicates']}")
        for k in ("imported", "skipped", "duplicates"):
            total[k] += r[k]
    print(f"TOTAL imported={total['imported']} "
          f"skipped={total['skipped']} duplicates={total['duplicates']} "
          f"(eval probes: 0 moves -> skipped by design)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
