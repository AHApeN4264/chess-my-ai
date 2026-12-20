"""Persistent arena statistics: match history, Elo, and the promotion threshold.

Stored in a dedicated sqlite DB (``data/arena/arena.sqlite3``) so it never
clashes with the project's evaluation/jobs DBs.

Honesty rules baked into the schema:
  * A game is recorded with exactly one of: WIN, LOSS, DRAW, INVALID, ERROR.
  * Elo is updated ONLY from valid games (WIN/LOSS/DRAW); INVALID/ERROR games
    never count as a win for anyone.
  * Win rate = wins / valid_games, where valid_games = wins+losses+draws.
  * The version-promotion threshold verdict (training/version_policy.py, the
    ONE source of truth) is only issued after >= min_games valid games.
"""

from __future__ import annotations

import chess
import json
import math
import os
import sqlite3
import time

from config import DATA_DIR


ARENA_DIR = os.path.join(DATA_DIR, "arena")
DB_PATH = os.path.join(ARENA_DIR, "arena.sqlite3")

RESULT_WIN = "WIN"
RESULT_LOSS = "LOSS"
RESULT_DRAW = "DRAW"
RESULT_INVALID = "INVALID"
RESULT_ERROR = "ERROR"
VALID_RESULTS = (RESULT_WIN, RESULT_LOSS, RESULT_DRAW)

# Current-process start: "session" token scope (§41). Import time is the
# earliest honest session boundary for this process.
_SESSION_START = time.time()


from contextlib import contextmanager

def _raw_conn(path=None):
    path = os.fspath(DB_PATH if path is None else path)
    if path != ":memory:":
        path = os.path.abspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    c = sqlite3.connect(path, timeout=30)
    try:
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c
    except Exception:
        c.close()
        raise
@contextmanager
def _conn(path=None):
    # A real context manager that also CLOSES the connection: sqlite3's own
    # "with conn" only commits/rolls back, it never closes, which leaks file
    # handles in a long-running server.
    c = _raw_conn(path)
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def init_db(path=None):
    with _conn(path) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            series_id TEXT,
            model_a TEXT NOT NULL,
            model_b TEXT NOT NULL,
            games INTEGER NOT NULL,
            wins INTEGER NOT NULL,
            losses INTEGER NOT NULL,
            draws INTEGER NOT NULL,
            invalid INTEGER NOT NULL,
            errors INTEGER NOT NULL,
            win_rate REAL,
            elo REAL,
            elo_lo REAL, elo_hi REAL,
            wall_time REAL, compute_time REAL,
            avg_game_time REAL, avg_inference_time REAL,
            moves INTEGER,
            threshold REAL, min_games INTEGER,
            passed INTEGER,
            created_at REAL NOT NULL,
            extra_json TEXT
        );

        CREATE TABLE IF NOT EXISTS games (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id INTEGER,
            series_id TEXT,
            game_number INTEGER,
            white_model TEXT NOT NULL,
            black_model TEXT NOT NULL,
            initial_fen TEXT NOT NULL,
            moves_uci TEXT,
            result TEXT NOT NULL,
            result_detail TEXT,
            num_moves INTEGER,
            inference_time_ms REAL,
            errors INTEGER,
            created_at REAL NOT NULL,
            FOREIGN KEY(match_id) REFERENCES matches(id)
        );

        CREATE TABLE IF NOT EXISTS ratings (
            model_id TEXT PRIMARY KEY,
            name TEXT,
            elo REAL NOT NULL DEFAULT 1500.0,
            games INTEGER NOT NULL DEFAULT 0,
            wins INTEGER NOT NULL DEFAULT 0,
            draws INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0,
            invalid INTEGER NOT NULL DEFAULT 0,
            errors INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tournaments (
            series_id TEXT PRIMARY KEY,
            state_json TEXT NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            estimated INTEGER NOT NULL DEFAULT 0,
            estimation_method TEXT,
            cost REAL,
            operation TEXT
        );

        CREATE TABLE IF NOT EXISTS measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL,
            model_name TEXT,
            overall REAL,
            scores_json TEXT,
            avg_inference_ms REAL,
            created_at REAL NOT NULL
        );
        """)


# ---- Elo -----------------------------------------------------------------

def elo_delta(rating_a: float, rating_b: float, score_a: float,
              k: float = 24.0) -> float:
    expected = 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
    return k * (score_a - expected)


def elo_from_score(score: float) -> float:
    if score <= 0.0:
        return -1000.0
    if score >= 1.0:
        return 1000.0
    return 400.0 * math.log10(score / (1.0 - score))


def _wilson(successes: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


# ---- Store ----------------------------------------------------------------

class ArenaStore:
    def __init__(self, path=None):
        self.path = os.fspath(DB_PATH if path is None else path)
        if self.path != ":memory:":
            self.path = os.path.abspath(self.path)
        init_db(self.path)

    # -- ratings ------------------------------------------------------------

    def _get_rating(self, c, model_id: str) -> float:
        row = c.execute("SELECT elo FROM ratings WHERE model_id=?",
                        (model_id,)).fetchone()
        return row["elo"] if row else 1500.0

    def record_match(self, model_a: str, model_b: str, wins: int, losses: int,
                     draws: int, invalid: int, errors: int, *,
                     series_id: str = None, name_a: str = None,
                     name_b: str = None, wall_time: float = None,
                     compute_time: float = None, avg_game_time: float = None,
                     avg_inference_time: float = None, moves: int = None,
                     threshold: float | None = None, min_games: int = 100,
                     extra: dict = None) -> dict:
        # Version-promotion default resolved from the ONE source of truth.
        # Explicit values still win (backwards compatible).
        if threshold is None:
            try:
                from training.version_policy import (
                    PROMOTION_WIN_RATE_THRESHOLD as _THR)
                threshold = float(_THR)
            except Exception:
                threshold = 0.70
        valid = wins + losses + draws
        win_rate = (wins / valid) if valid else 0.0
        score_a = ((wins + 0.5 * draws) / valid) if valid else 0.0
        elo = elo_from_score(score_a) if valid else 0.0
        lo, hi = _wilson(wins + 0.5 * draws, valid) if valid else (0.0, 0.0)
        passed = (valid >= min_games) and (win_rate >= threshold)

        with _conn(self.path) as c:
            ra = self._get_rating(c, model_a)
            rb = self._get_rating(c, model_b)
            if valid:
                da = elo_delta(ra, rb, score_a)
                c.execute(
                    "INSERT INTO ratings(model_id,name,elo,games,wins,draws,"
                    "losses,invalid,errors,updated_at) "
                    "VALUES(" + ",".join(["?"] * 10) + ") "
                    "ON CONFLICT(model_id) DO UPDATE SET elo=elo+?, "
                    "games=games+?, wins=wins+?, draws=draws+?, losses=losses+?, "
                    "invalid=invalid+?, errors=errors+?, updated_at=?",
                    (model_a, name_a or model_a, ra + da, valid, wins, draws,
                     losses, invalid, errors, time.time(), da, valid, wins,
                     draws, losses, invalid, errors, time.time()))
                c.execute(
                    "INSERT INTO ratings(model_id,name,elo,games,wins,draws,"
                    "losses,invalid,errors,updated_at) "
                    "VALUES(" + ",".join(["?"] * 10) + ") "
                    "ON CONFLICT(model_id) DO UPDATE SET elo=elo+?, "
                    "games=games+?, wins=wins+?, draws=draws+?, losses=losses+?, "
                    "invalid=invalid+?, errors=errors+?, updated_at=?",
                    (model_b, name_b or model_b, rb - da, valid, losses, draws,
                     wins, invalid, errors, time.time(), -da, valid, losses,
                     draws, wins, invalid, errors, time.time()))
            cur = c.execute(
                "INSERT INTO matches(series_id,model_a,model_b,games,wins,"
                "losses,draws,invalid,errors,win_rate,elo,elo_lo,elo_hi,"
                "wall_time,compute_time,avg_game_time,avg_inference_time,"
                "moves,threshold,min_games,passed,created_at,extra_json) "
                "VALUES(" + ",".join(["?"] * 23) + ")",
                (series_id, model_a, model_b, valid, wins, losses, draws,
                 invalid, errors, round(win_rate, 4), round(elo, 1),
                 round(lo, 4), round(hi, 4), wall_time, compute_time,
                 avg_game_time, avg_inference_time, moves, threshold,
                 min_games, int(passed), time.time(),
                 json.dumps(extra or {}, ensure_ascii=False)))
            match_id = cur.lastrowid
        return {
            "match_id": match_id,
            "valid_games": valid,
            "win_rate": round(win_rate, 4),
            "score": round(score_a, 4),
            "elo": round(elo, 1),
            "elo_ci": [round(lo, 4), round(hi, 4)],
            "passed": bool(passed),
            "threshold": threshold,
            "min_games": min_games,
        }

    def record_game(self, *, match_id=None, series_id=None, game_number=None,
                    white_model: str, black_model: str, initial_fen: str,
                    moves_uci: list, result: str, result_detail: str = "",
                    num_moves: int = 0, inference_time_ms: float = 0.0,
                    errors: int = 0, events: dict | None = None,
                    plies: list | None = None):
        assert result in (RESULT_WIN, RESULT_LOSS, RESULT_DRAW,
                          RESULT_INVALID, RESULT_ERROR), result
        events_json = None
        if events:
            try:
                events_json = json.dumps(dict(events), ensure_ascii=False)
            except Exception:
                events_json = None
        plies_json = None
        if plies:
            try:
                plies_json = json.dumps([dict(p) for p in plies],
                                        ensure_ascii=False)
            except Exception:
                plies_json = None
        with _conn(self.path) as c:
            for _ddl in ("ALTER TABLE games ADD COLUMN events_json TEXT",
                         "ALTER TABLE games ADD COLUMN plies_json TEXT"):
                try:
                    c.execute(_ddl)
                except Exception:
                    pass  # column exists (or old sqlite): keep going
            cur = c.execute(
                "INSERT INTO games(match_id,series_id,game_number,white_model,"
                "black_model,initial_fen,moves_uci,result,result_detail,"
                "num_moves,inference_time_ms,errors,created_at,events_json,"
                "plies_json) "
                "VALUES(" + ",".join(["?"] * 15) + ")",
                (match_id, series_id, game_number, white_model, black_model,
                 initial_fen, " ".join(moves_uci), result, result_detail,
                 num_moves, inference_time_ms, errors, time.time(),
                 events_json, plies_json))
            return cur.lastrowid

    # -- reads --------------------------------------------------------------

    def leaderboard(self, limit: int = 50) -> list:
        with _conn(self.path) as c:
            rows = c.execute(
                "SELECT * FROM ratings WHERE games>0 ORDER BY elo DESC LIMIT ?",
                (limit,)).fetchall()
        return [dict(r) for r in rows]

    def all_ratings(self) -> list:
        with _conn(self.path) as c:
            rows = c.execute("SELECT * FROM ratings ORDER BY elo DESC").fetchall()
        return [dict(r) for r in rows]

    def get_rating(self, model_id: str) -> dict:
        with _conn(self.path) as c:
            row = c.execute("SELECT * FROM ratings WHERE model_id=?",
                            (model_id,)).fetchone()
        return dict(row) if row else {
            "model_id": model_id, "elo": 1500.0, "games": 0, "wins": 0,
            "draws": 0, "losses": 0, "invalid": 0, "errors": 0}

    def match_history(self, limit: int = 100) -> list:
        with _conn(self.path) as c:
            rows = c.execute(
                "SELECT * FROM matches ORDER BY created_at DESC LIMIT ?",
                (limit,)).fetchall()
        return [dict(r) for r in rows]

    def match_summary(self, model_a: str, model_b: str) -> dict:
        """Aggregate standings of model_a vs model_b across all matches."""
        with _conn(self.path) as c:
            rows = c.execute(
                "SELECT * FROM matches WHERE (model_a=? AND model_b=?) OR "
                "(model_a=? AND model_b=?) ORDER BY created_at",
                (model_a, model_b, model_b, model_a)).fetchall()
        agg = {"wins": 0, "losses": 0, "draws": 0, "invalid": 0, "errors": 0,
               "valid_games": 0, "games": 0}
        for r in rows:
            # orient toward model_a
            if r["model_a"] == model_a:
                agg["wins"] += r["wins"]; agg["losses"] += r["losses"]
            else:
                agg["wins"] += r["losses"]; agg["losses"] += r["wins"]
            agg["draws"] += r["draws"]
            agg["invalid"] += r["invalid"]
            agg["errors"] += r["errors"]
        agg["valid_games"] = agg["wins"] + agg["losses"] + agg["draws"]
        agg["win_rate"] = round(agg["wins"] / agg["valid_games"], 4) \
            if agg["valid_games"] else 0.0
        return agg

    # -- tournament state (pause/resume) ------------------------------------

    def save_tournament(self, series_id: str, state: dict):
        with _conn(self.path) as c:
            c.execute(
                "INSERT INTO tournaments(series_id,state_json,updated_at) "
                "VALUES(?,?,?) ON CONFLICT(series_id) DO UPDATE SET "
                "state_json=?, updated_at=?",

                (series_id, json.dumps(state, ensure_ascii=False), time.time(),
                 json.dumps(state, ensure_ascii=False), time.time()))

    def load_tournament(self, series_id: str) -> dict:
        with _conn(self.path) as c:
            row = c.execute("SELECT state_json FROM tournaments WHERE "
                            "series_id=?", (series_id,)).fetchone()
        return json.loads(row["state_json"]) if row else None

    def list_tournaments(self) -> list:
        with _conn(self.path) as c:
            rows = c.execute("SELECT series_id, updated_at FROM tournaments "
                             "ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    # -- finished interactive games (§56: history lives in the DB) --------
    def record_gui_game(self, *, white_model: str, black_model: str,
                        moves_uci: list, result: str, result_detail: str = "",
                        num_moves: int = 0, duration_s: float = 0.0):
        return self.record_game(
            series_id="gui", white_model=white_model,
            black_model=black_model,
            initial_fen=chess.STARTING_FEN, moves_uci=moves_uci,
            result=result, result_detail=result_detail, num_moves=num_moves,
            inference_time_ms=round(duration_s * 1000.0, 1), errors=0)

    def gui_history(self, limit: int = 100) -> list:
        with _conn(self.path) as c:
            rows = c.execute(
                "SELECT * FROM games WHERE series_id='gui' "
                "ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # -- token usage (§58-64) ----------------------------------------------
    def record_tokens(self, *, provider: str, model: str,
                      prompt_tokens: int = 0, completion_tokens: int = 0,
                      total_tokens: int = None, estimated: bool = False,
                      estimation_method: str = None, cost: float = None,
                      operation: str = "") -> int:
        total_tokens = int(total_tokens) if total_tokens is not None \
            else int(prompt_tokens) + int(completion_tokens)
        with _conn(self.path) as c:
            cur = c.execute(
                "INSERT INTO tokens(ts,provider,model,prompt_tokens,"
                "completion_tokens,total_tokens,estimated,estimation_method,"
                "cost,operation) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (time.time(), provider, model, int(prompt_tokens),
                 int(completion_tokens), total_tokens, int(bool(estimated)),
                 estimation_method, cost, operation))
            return cur.lastrowid

    def token_stats(self, since_s: float = None) -> dict:
        q = ("SELECT COALESCE(SUM(prompt_tokens),0) p, "
             "COALESCE(SUM(completion_tokens),0) c, "
             "COALESCE(SUM(total_tokens),0) t, COUNT(*) n, "
             "COALESCE(SUM(CASE WHEN estimated=1 THEN total_tokens "
             "ELSE 0 END),0) est, "
             "COALESCE(SUM(CASE WHEN estimated=0 THEN total_tokens "
             "ELSE 0 END),0) exa, "
             "MIN(ts) cov FROM tokens")
        args: tuple = ()
        if since_s is not None:
            q += " WHERE ts>=?"
            args = (since_s,)
        with _conn(self.path) as c:
            row = c.execute(q, args).fetchone()
        return {"prompt": int(row["p"]), "completion": int(row["c"]),
                "total": int(row["t"]), "events": int(row["n"]),
                "exact": int(row["exa"]), "estimated": int(row["est"]),
                "coverage_since": row["cov"]}

    def token_dashboard(self) -> dict:
        now = time.time()
        day = now - 86400
        week = now - 7 * 86400
        month = now - 30 * 86400
        import datetime as _dt
        today0 = _dt.datetime.fromtimestamp(now).replace(
            hour=0, minute=0, second=0, microsecond=0).timestamp()
        return {"session": self.token_stats(_SESSION_START),
                "session_since": _SESSION_START,
                "today": self.token_stats(today0),
                "day": self.token_stats(day),
                "week": self.token_stats(week),
                "month": self.token_stats(month),
                "all_time": self.token_stats()}

    # -- measurements (§64: persist, survive restart) -----------------------
    def record_measurement(self, *, model_id: str, model_name: str = "",
                           overall: float = 0.0, scores: dict = None,
                           avg_inference_ms: float = 0.0) -> int:
        with _conn(self.path) as c:
            cur = c.execute(
                "INSERT INTO measurements(model_id,model_name,overall,"
                "scores_json,avg_inference_ms,created_at) "
                "VALUES(?,?,?,?,?,?)",
                (model_id, model_name, float(overall or 0.0),
                 json.dumps(scores or {}), float(avg_inference_ms or 0.0),
                 time.time()))
            return cur.lastrowid

    def measurement_history(self, model_id: str = None,
                            limit: int = 100) -> list:
        with _conn(self.path) as c:
            if model_id:
                rows = c.execute(
                    "SELECT * FROM measurements WHERE model_id=? "
                    "ORDER BY created_at DESC LIMIT ?", (model_id, limit))
            else:
                rows = c.execute(
                    "SELECT * FROM measurements ORDER BY created_at DESC "
                    "LIMIT ?", (limit,))
            return [dict(r) for r in rows.fetchall()]
