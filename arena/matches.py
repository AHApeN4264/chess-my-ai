"""Match History Store — every full game in one transactional database.

Sources: Arena, Gate, Autoplay, Self-play, Sparring, Benchmarks.
Schema versioned (match_format_version); migrations back up first.
Crash rule: matches left RUNNING are marked ABORTED on next open —
never silently vanished. Per-ply telemetry columns exist; callers fill
what they measured, the rest stays NULL (never fabricated).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager

try:
    from config import DATA_DIR
except Exception:
    DATA_DIR = os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "data")

MATCH_DIR = os.path.join(DATA_DIR, "matches")
DB_PATH = os.path.join(MATCH_DIR, "matches.sqlite")
SCHEMA_VERSION = 2


@contextmanager
def _conn():
    os.makedirs(MATCH_DIR, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        c.row_factory = sqlite3.Row
        with c:
            yield c
    finally:
        c.close()


import threading as _th

_MIGRATE_LOCK = _th.Lock()
_MIGRATED_FOR: str | None = None


def _migrate() -> None:
    """Idempotent schema ensure + crash recovery. Fast path: after the
    first successful pass for THIS db path in this process only a cheap
    check runs, so bulk backfill (100k+ plies) does not reopen the DB
    per ply. A different DB_PATH (tests) still migrates."""
    global _MIGRATED_FOR
    if _MIGRATED_FOR == DB_PATH:
        return
    with _MIGRATE_LOCK:
        if _MIGRATED_FOR == DB_PATH:
            return
        _migrate_slow()
        _MIGRATED_FOR = DB_PATH


def _migrate_slow() -> None:
    fresh = not os.path.isfile(DB_PATH)
    with _conn() as c:
        cur = c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='schema_info'")
        if cur.fetchone() is None:
            if not fresh:
                bak = DB_PATH + f".pre-v{SCHEMA_VERSION}.bak"
                try:
                    shutil.copyfile(DB_PATH, bak)
                except Exception:
                    pass
            c.execute("CREATE TABLE IF NOT EXISTS schema_info "
                      "(k TEXT PRIMARY KEY, v TEXT)")
            c.execute("INSERT OR REPLACE INTO schema_info(k,v) VALUES "
                      "('version',?)", (str(SCHEMA_VERSION),))
        c.execute("""CREATE TABLE IF NOT EXISTS matches(
            match_id TEXT PRIMARY KEY, ts REAL, source TEXT,
            white_model TEXT, white_version TEXT, white_hash TEXT,
            black_model TEXT, black_version TEXT, black_hash TEXT,
            versions_json TEXT, hardware_json TEXT, seed INTEGER,
            opening TEXT, result TEXT, termination TEXT,
            duration_s REAL, wall_s REAL, status TEXT, pgn TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS plies(
            match_id TEXT, ply INTEGER, move_number INTEGER, side TEXT,
            uci TEXT, san TEXT, fen_before TEXT, fen_after TEXT,
            evaluation REAL, depth INTEGER, seldepth INTEGER, nodes INTEGER,
            nps INTEGER, nn_calls INTEGER, pv TEXT, topk_json TEXT,
            confidence TEXT, council_json TEXT, draw_risk REAL,
            conversion REAL, think_ms REAL,
            PRIMARY KEY(match_id, ply))""")
        # live state: latest in-progress match snapshot (throttled reads)
        c.execute("""CREATE TABLE IF NOT EXISTS live(
            k TEXT PRIMARY KEY, v TEXT, ts REAL)""")
    # crash recovery: anything still RUNNING becomes ABORTED
    try:
        with _conn() as c:
            c.execute("UPDATE matches SET status='ABORTED' "
                      "WHERE status='RUNNING'")
    except Exception:
        pass


def _fen_to_board(fen: str):
    import chess
    return chess.Board(fen)


def begin_match(*, source: str, white: dict, black: dict,
                versions: dict | None = None, hardware: dict | None = None,
                seed=None, opening: str = "") -> str:
    _migrate()
    mid = f"{source}-{int(time.time() * 1000)}"
    with _conn() as c:
        c.execute("INSERT INTO matches(match_id,ts,source,white_model,"
                  "white_version,white_hash,black_model,black_version,"
                  "black_hash,versions_json,hardware_json,seed,opening,"
                  "result,termination,duration_s,wall_s,status,pgn) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (mid, time.time(), source,
                   white.get("model", ""), white.get("version", ""),
                   white.get("hash", ""), black.get("model", ""),
                   black.get("version", ""), black.get("hash", ""),
                   json.dumps(versions or {}),
                   json.dumps(hardware or {}), seed, opening,
                   "*", "", 0.0, 0.0, "RUNNING", ""))
    return mid


def record_ply(match_id: str, ply: int, **kw) -> None:
    """Write one ply. Merge-on-conflict: a partial update (e.g. think_ms
    arriving after the move) fills only the given columns and NEVER wipes
    already-stored telemetry with NULLs."""
    _migrate()
    with _conn() as c:
        old = c.execute("SELECT * FROM plies WHERE match_id=? AND ply=?",
                        (match_id, ply)).fetchone()
        old = dict(old) if old else {}
        topk = kw.get("topk")
        topk_json = json.dumps(topk or []) if topk is not None else \
            old.get("topk_json", "[]")
        council = kw.get("council")
        council_json = json.dumps(council or {}) \
            if council is not None else old.get("council_json", "{}")

        def _pick(name):
            v = kw.get(name)
            return v if v is not None else old.get(name)

        c.execute("INSERT OR REPLACE INTO plies(match_id,ply,move_number,"
                  "side,uci,san,fen_before,fen_after,evaluation,depth,"
                  "seldepth,nodes,nps,nn_calls,pv,topk_json,confidence,"
                  "council_json,draw_risk,conversion,think_ms) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (match_id, ply, _pick("move_number"),
                   _pick("side"), _pick("uci"), _pick("san"),
                   _pick("fen_before"), _pick("fen_after"),
                   _pick("evaluation"), _pick("depth"),
                   _pick("seldepth"), _pick("nodes"), _pick("nps"),
                   _pick("nn_calls"), _pick("pv"), topk_json,
                   _pick("confidence"), council_json,
                   _pick("draw_risk"), _pick("conversion"),
                   _pick("think_ms")))


def record_moves_bulk(match_id: str, moves_uci: list,
                      initial_fen: str = "") -> int:
    """Bulk import when only the move list is known (backfill). Per-ply
    telemetry stays NULL; FENs/SANs are recomputed (real chess, not data)."""
    import chess
    try:
        b = chess.Board(initial_fen or chess.STARTING_FEN)
    except Exception:
        b = chess.Board()
    n = 0
    for i, u in enumerate(moves_uci or []):
        try:
            m = chess.Move.from_uci(u)
            if m not in b.legal_moves:
                break
            san = b.san(m)
            fb = b.fen()
            b.push(m)
            record_ply(match_id, i + 1, move_number=i // 2 + 1,
                       side="white" if i % 2 == 0 else "black",
                       uci=u, san=san, fen_before=fb, fen_after=b.fen())
            n += 1
        except Exception:
            break
    return n


def finish_match(match_id: str, *, result: str, termination: str = "",
                 duration_s: float = 0.0, wall_s: float = 0.0,
                 events: list | None = None) -> str:
    """Finalize + build PGN. Returns the PGN string."""
    _migrate()
    pgn = export_pgn(match_id)
    with _conn() as c:
        c.execute("UPDATE matches SET result=?, termination=?, "
                  "duration_s=?, wall_s=?, status='DONE', pgn=? "
                  "WHERE match_id=?",
                  (result, termination, duration_s, wall_s, pgn, match_id))
    if events is not None:
        try:
            events.append({"match_id": match_id, "result": result})
        except Exception:
            pass
    return pgn


def _manual_movetext(m, plies) -> str:
    """Fallback PGN from STORED sans (real recorded data, no replay)."""
    moves = " ".join(
        f"{p['move_number']}.{p['san']}" if p["side"] == "white"
        else (p["san"] or "") for p in plies)
    return f'[White "{m["white_model"]}"]\n' \
           f'[Black "{m["black_model"]}"]\n' \
           f'[Result "{m["result"]}"]\n\n{moves} {m["result"]}\n'


def export_pgn(match_id: str) -> str:
    import chess
    with _conn() as c:
        m = c.execute("SELECT * FROM matches WHERE match_id=?",
                      (match_id,)).fetchone()
        plies = c.execute("SELECT * FROM plies WHERE match_id=? "
                          "ORDER BY ply", (match_id,)).fetchall()
    if m is None:
        return ""
    try:
        import chess.pgn as _pgn
    except Exception:
        return _manual_movetext(m, plies)
    try:
        # Replay from the RECORDED initial FEN (plies[0].fen_before):
        # backfilled arena games often start mid-game; replaying from the
        # standard startpos would make the first move illegal and the
        # whole export fail.
        try:
            start = chess.Board(plies[0]["fen_before"]) if plies and \
                plies[0]["fen_before"] else chess.Board()
        except Exception:
            start = chess.Board()
        game = _pgn.Game.from_board(start)
        game.headers["White"] = m["white_model"] or "?"
        game.headers["Black"] = m["black_model"] or "?"
        game.headers["Result"] = m["result"] or "*"
        game.headers["Source"] = m["source"] or ""
        node = game
        for p in plies:
            try:
                mv = chess.Move.from_uci(p["uci"])
                if mv not in node.board().legal_moves:
                    break
                node = node.add_variation(mv)
            except Exception:
                break
        import io
        buf = io.StringIO()
        print(game, file=buf, end="\n")
        return buf.getvalue()
    except Exception:
        return _manual_movetext(m, plies)


def get_match(match_id: str) -> dict | None:
    _migrate()
    with _conn() as c:
        m = c.execute("SELECT * FROM matches WHERE match_id=?",
                      (match_id,)).fetchone()
        if m is None:
            return None
        plies = [dict(r) for r in c.execute(
            "SELECT * FROM plies WHERE match_id=? ORDER BY ply",
            (match_id,)).fetchall()]
    out = dict(m)
    out["plies"] = plies
    return out


def list_matches(*, model=None, result=None, source=None, gate=None,
                 termination=None, limit=100, offset=0) -> list:
    _migrate()
    q = "SELECT match_id,ts,source,white_model,white_version,black_model," \
        "black_version,result,termination,status FROM matches WHERE 1=1"
    args: list = []
    if model:
        q += " AND (white_model LIKE ? OR black_model LIKE ? " \
             "OR white_version=? OR black_version=?)"
        args += [f"%{model}%", f"%{model}%", model, model]
    if result:
        q += " AND result=?"
        args.append(result)
    if source:
        q += " AND source=?"
        args.append(source)
    if gate:
        q += " AND source LIKE ?"
        args.append("%gate%")
    if termination:
        q += " AND termination LIKE ?"
        args.append(f"%{termination}%")
    q += " ORDER BY ts DESC LIMIT ? OFFSET ?"
    args += [int(limit), int(offset)]
    with _conn() as c:
        return [dict(r) for r in c.execute(q, args).fetchall()]


def eval_graph(match_id: str) -> dict:
    """Evaluation-over-ply + event markers. Positions without a recorded
    evaluation are NTT gaps (null) — never interpolated."""
    import chess
    with _conn() as c:
        plies = [dict(r) for r in c.execute(
            "SELECT ply,uci,evaluation,think_ms,confidence,draw_risk,"
            "conversion,council_json FROM plies WHERE match_id=? ORDER BY ply",
            (match_id,)).fetchall()]
    markers = []
    prev = None
    for p in plies:
        ev = p.get("evaluation")
        if ev is not None and prev is not None:
            try:
                if abs(float(ev) - float(prev)) >= 250:
                    markers.append({"ply": p["ply"],
                                    "kind": "large_eval_swing"})
            except Exception:
                pass
        if ev is not None:
            prev = ev
        try:
            cj = p.get("council_json")
            if cj and "override" in str(cj).lower():
                markers.append({"ply": p["ply"],
                                "kind": "council_override"})
        except Exception:
            pass
    return {"match_id": match_id, "points": [
        {"ply": p["ply"], "eval": p.get("evaluation"),
         "think_ms": p.get("think_ms")} for p in plies],
        "markers": markers}


def set_live(state: dict) -> None:
    _migrate()
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO live(k,v,ts) VALUES(?,?,?)",
                  ("live", json.dumps(state), time.time()))


def latency_stats(match_id: str | None = None) -> dict:
    """p50/p95/p99 over recorded per-ply think_ms (§13). NULL think_ms rows
    are excluded; if nothing was measured the result is INSUFFICIENT DATA,
    never zeros."""
    _migrate()
    q = "SELECT think_ms FROM plies WHERE think_ms IS NOT NULL"
    args: tuple = ()
    if match_id is not None:
        q += " AND match_id=?"
        args = (match_id,)
    with _conn() as c:
        vals = sorted(float(r[0]) for r in c.execute(q, args).fetchall())
    if not vals:
        return {"n": 0, "status": "INSUFFICIENT DATA"}
    import math as _m

    def _pct(p):
        return round(vals[min(len(vals) - 1, int(len(vals) * p))], 1)
    return {"n": len(vals), "p50_ms": _pct(0.50), "p95_ms": _pct(0.95),
            "p99_ms": _pct(0.99),
            "min_ms": round(vals[0], 1), "max_ms": round(vals[-1], 1)}


def get_live(max_age_s: float = 5.0) -> dict | None:
    _migrate()
    with _conn() as c:
        row = c.execute("SELECT v,ts FROM live WHERE k='live'").fetchone()
    if row is None:
        return None
    try:
        if time.time() - float(row["ts"]) > max_age_s:
            return None
        return json.loads(row["v"])
    except Exception:
        return None
