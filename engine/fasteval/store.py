"""Persistent evaluation database: data/evaluation.sqlite3 (§53).

Summary mode stores aggregates only; full archive of every move is opt-in.
Bulk inserts keep fast tournaments fast (§19).
"""
import json
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS benchmarks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  benchmark_id TEXT UNIQUE NOT NULL,
  kind TEXT NOT NULL,
  preset TEXT,
  seed INTEGER,
  model_a TEXT, model_b TEXT,
  model_a_hash TEXT, model_b_hash TEXT,
  params_a INTEGER, params_b INTEGER,
  games_target INTEGER, games_done INTEGER DEFAULT 0,
  batch_size INTEGER, parallel_games INTEGER,
  temperature REAL, max_plies INTEGER,
  dataset_version TEXT, hardware_json TEXT,
  status TEXT DEFAULT 'RUNNING',
  created_at REAL, finished_at REAL,
  summary_json TEXT
);
CREATE TABLE IF NOT EXISTS benchmark_models(
  benchmark_id TEXT, side TEXT, model TEXT, params INTEGER, hash TEXT,
  PRIMARY KEY(benchmark_id, side)
);
CREATE TABLE IF NOT EXISTS benchmark_results(
  benchmark_id TEXT PRIMARY KEY,
  tier TEXT DEFAULT 'overall',
  wins_a INTEGER DEFAULT 0, draws INTEGER DEFAULT 0, wins_b INTEGER DEFAULT 0,
  win_rate_a REAL, elo_a REAL, elo_lo REAL, elo_hi REAL,
  avg_plies REAL, games_per_sec REAL, moves_per_sec REAL,
  positions_per_sec REAL, elapsed_s REAL,
  result_json TEXT
);
CREATE TABLE IF NOT EXISTS category_results(
  benchmark_id TEXT, tier TEXT, category TEXT,
  wins_a INTEGER DEFAULT 0, draws INTEGER DEFAULT 0, wins_b INTEGER DEFAULT 0,
  plies INTEGER DEFAULT 0, n INTEGER DEFAULT 0,
  PRIMARY KEY(benchmark_id, tier, category)
);
CREATE TABLE IF NOT EXISTS game_results(
  benchmark_id TEXT, game_id INTEGER,
  model_a TEXT, model_b TEXT, a_white INTEGER,
  start_fen TEXT, bucket TEXT, result TEXT, plies INTEGER,
  termination TEXT, avg_conf REAL, min_conf REAL, moves_json TEXT,
  draw_class TEXT DEFAULT '', rep_max INTEGER DEFAULT 0,
  loop_start_ply INTEGER DEFAULT -1, peak_fen TEXT DEFAULT '',
  PRIMARY KEY(benchmark_id, game_id)
);
CREATE TABLE IF NOT EXISTS regressions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  benchmark_new TEXT, benchmark_old TEXT,
  verdicts_json TEXT, delta_json TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS calibration_results(
  benchmark_id TEXT, tier TEXT, ece REAL, brier REAL, n INTEGER,
  buckets_json TEXT,
  PRIMARY KEY(benchmark_id, tier)
);
CREATE TABLE IF NOT EXISTS throughput_results(
  benchmark_id TEXT PRIMARY KEY,
  batch_size INTEGER, parallel_games INTEGER,
  games_per_sec REAL, moves_per_sec REAL, positions_per_sec REAL,
  inference_per_sec REAL, vram_gb REAL, cpu_pct REAL, gpu_pct REAL,
  raw_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_games_bm ON game_results(benchmark_id);
CREATE INDEX IF NOT EXISTS idx_cat_bm ON category_results(benchmark_id);
"""


def _path(path=None):
    if path:
        return path
    base = os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "data", "evaluation.sqlite3")


class EvalStore:
    def __init__(self, path=None):
        self.path = _path(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=60.0)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
        except Exception:
            pass
        self.conn.executescript(SCHEMA)
        # lightweight migrations for older DBs (never drop, only add)
        try:
            cols = {r[1] for r in self.conn.execute(
                "PRAGMA table_info(game_results)").fetchall()}
            for col in ("draw_class", "rep_max", "loop_start_ply",
                        "peak_fen"):
                if col not in cols:
                    self.conn.execute(
                        f"ALTER TABLE game_results ADD COLUMN {col} TEXT"
                        if col in ("draw_class", "peak_fen") else
                        f"ALTER TABLE game_results ADD COLUMN {col} INTEGER")
            self.conn.commit()
        except Exception:
            pass
        self.conn.commit()

    def close(self):
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass

    def create_benchmark(self, row):
        cols = ",".join(row.keys())
        self.conn.execute(
            f"INSERT OR REPLACE INTO benchmarks({cols}) VALUES(" +
            ",".join(["?"] * len(row)) + ")", tuple(row.values()))
        self.conn.commit()

    def update_benchmark(self, benchmark_id, **kw):
        s = ",".join(f"{k}=?" for k in kw)
        self.conn.execute(f"UPDATE benchmarks SET {s} WHERE benchmark_id=?",
                          (*kw.values(), benchmark_id))
        self.conn.commit()

    def bulk_insert_games(self, benchmark_id, rows):
        """rows: list of dicts from GamePool (summary or full)."""
        data = []
        for r in rows:
            data.append((benchmark_id, r["game_id"], r["model_a"], r["model_b"],
                         1 if r["a_white"] else 0, r["start_fen"], r["bucket"],
                         r["result"], r["plies"], r["termination"],
                         r.get("avg_conf"), r.get("min_conf"),
                         json.dumps(r["moves"]) if r.get("moves") else None,
                         r.get("draw_class", ""), r.get("rep_max", 0),
                         r.get("loop_start_ply", -1), r.get("peak_fen", "")))
        self.conn.executemany(
            """INSERT OR REPLACE INTO game_results(benchmark_id,game_id,model_a,
            model_b,a_white,start_fen,bucket,result,plies,termination,
            avg_conf,min_conf,moves_json,draw_class,rep_max,loop_start_ply,
            peak_fen) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            data)
        self.conn.commit()

    def put_result(self, benchmark_id, tier, payload):
        self.conn.execute(
            """INSERT OR REPLACE INTO benchmark_results(benchmark_id,tier,wins_a,
            draws,wins_b,win_rate_a,elo_a,elo_lo,elo_hi,avg_plies,
            games_per_sec,moves_per_sec,positions_per_sec,elapsed_s,
            result_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (benchmark_id, tier, payload.get("wins_a", 0),
             payload.get("draws", 0), payload.get("wins_b", 0),
             payload.get("win_rate_a"), payload.get("elo_a"),
             payload.get("elo_lo"), payload.get("elo_hi"),
             payload.get("avg_plies"), payload.get("games_per_sec"),
             payload.get("moves_per_sec"), payload.get("positions_per_sec"),
             payload.get("elapsed_s"),
             json.dumps(payload, ensure_ascii=False)))
        self.conn.commit()

    def put_categories(self, benchmark_id, tier, catdict):
        for cat, v in catdict.items():
            self.conn.execute(
                """INSERT OR REPLACE INTO category_results(benchmark_id,tier,
                category,wins_a,draws,wins_b,plies,n) VALUES(?,?,?,?,?,?,?,?)""",
                (benchmark_id, tier, cat, v.get("wa", 0), v.get("d", 0),
                 v.get("wb", 0), v.get("plies", 0), v.get("n", 0)))
        self.conn.commit()

    def put_calibration(self, benchmark_id, tier, ece, brier, n, buckets):
        self.conn.execute(
            """INSERT OR REPLACE INTO calibration_results(benchmark_id,tier,ece,
            brier,n,buckets_json) VALUES(?,?,?,?,?,?)""",
            (benchmark_id, tier, ece, brier, n, json.dumps(buckets)))
        self.conn.commit()

    def put_throughput(self, benchmark_id, payload):
        self.conn.execute(
            """INSERT OR REPLACE INTO throughput_results(benchmark_id,batch_size,
            parallel_games,games_per_sec,moves_per_sec,positions_per_sec,
            inference_per_sec,vram_gb,cpu_pct,gpu_pct,raw_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (benchmark_id, payload.get("batch_size"),
             payload.get("parallel_games"), payload.get("games_per_sec"),
             payload.get("moves_per_sec"), payload.get("positions_per_sec"),
             payload.get("inference_per_sec"), payload.get("vram_gb"),
             payload.get("cpu_pct"), payload.get("gpu_pct"),
             json.dumps(payload, ensure_ascii=False)))
        self.conn.commit()

    def add_regression(self, new_id, old_id, verdicts, delta):
        self.conn.execute(
            "INSERT INTO regressions(benchmark_new,benchmark_old,"
            "verdicts_json,delta_json,created_at) VALUES(?,?,?,?,?)",
            (new_id, old_id, json.dumps(verdicts), json.dumps(delta),
             time.time()))
        self.conn.commit()

    def leaderboard(self, limit=20):
        rows = self.conn.execute(
            """SELECT b.benchmark_id,b.model_a,b.model_b,b.games_done,
            r.win_rate_a,r.elo_a,t.games_per_sec,t.moves_per_sec
            FROM benchmarks b LEFT JOIN benchmark_results r
            ON r.benchmark_id=b.benchmark_id AND r.tier='overall'
            LEFT JOIN throughput_results t ON t.benchmark_id=b.benchmark_id
            WHERE b.status='COMPLETE' ORDER BY b.finished_at DESC LIMIT ?""",
            (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def get_summary(self, benchmark_id):
        r = self.conn.execute("SELECT summary_json FROM benchmarks "
                              "WHERE benchmark_id=?", (benchmark_id,)).fetchone()
        return json.loads(r[0]) if r and r[0] else None
