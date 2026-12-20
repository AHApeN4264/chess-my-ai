"""Persistent knowledge store: data/chess_knowledge.sqlite3 (§5, §35-37).

Durability: WAL mode, one transaction per batch, data commits always precede
any JobManager progress checkpoint (ordering enforced by pipeline callers).
Dedup: exact by pos_hash everywhere; near-dup via coarse_fp + embedding.
"""
import json
import os
import sqlite3
import time

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS positions(
  pos_hash TEXT PRIMARY KEY,
  fen TEXT NOT NULL,
  fingerprint TEXT,
  coarse_fp TEXT,
  embedding BLOB,
  feats_json TEXT,
  tags_json TEXT,
  novelty REAL DEFAULT 0,
  rarity REAL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS position_analysis(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pos_hash TEXT NOT NULL,
  model_version TEXT,
  model_move TEXT,
  model_cp REAL,
  model_conf REAL,
  teacher_move TEXT,
  teacher_cp REAL,
  mate_in INTEGER,
  pv_json TEXT,
  pv_len INTEGER DEFAULT 0,
  depth INTEGER,
  time_ms INTEGER,
  cp_loss REAL,
  policy_kl REAL,
  value_err REAL,
  surprise REAL,
  hard REAL,
  teaching REAL,
  tier TEXT,
  win_prob REAL,
  quality REAL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS winning_positions(
  pos_hash TEXT PRIMARY KEY,
  fen TEXT NOT NULL,
  best_move TEXT,
  cp REAL,
  mate_in INTEGER,
  pv_json TEXT,
  tier TEXT,
  novelty REAL DEFAULT 0,
  hard REAL DEFAULT 0,
  win_prob REAL DEFAULT 0.5,
  source_game TEXT,
  ply INTEGER,
  teacher_quality REAL DEFAULT 0,
  seq_id TEXT,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS hard_positions(
  pos_hash TEXT PRIMARY KEY,
  fen TEXT NOT NULL,
  hard REAL DEFAULT 0,
  reason_json TEXT,
  status TEXT DEFAULT 'HARD',
  priority REAL DEFAULT 1.0,
  repeats INTEGER DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS novel_positions(
  pos_hash TEXT PRIMARY KEY,
  fen TEXT NOT NULL,
  novelty REAL DEFAULT 0,
  dist REAL DEFAULT 0,
  status TEXT DEFAULT 'DISCOVERED',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS games(
  game_id TEXT PRIMARY KEY,
  result TEXT,
  termination TEXT,
  plies INTEGER DEFAULT 0,
  source TEXT,
  meta_json TEXT,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS game_moves(
  game_id TEXT NOT NULL,
  ply INTEGER NOT NULL,
  fen TEXT,
  pos_hash TEXT,
  move TEXT,
  cp_before REAL,
  cp_after REAL,
  swing REAL,
  turning_json TEXT,
  PRIMARY KEY(game_id, ply)
);
CREATE TABLE IF NOT EXISTS patterns(
  pattern TEXT PRIMARY KEY,
  seen INTEGER DEFAULT 0,
  solved INTEGER DEFAULT 0,
  accuracy REAL DEFAULT 0,
  generalization REAL DEFAULT 0,
  conversion REAL DEFAULT 0,
  stability REAL DEFAULT 0,
  score REAL DEFAULT 0,
  weight REAL DEFAULT 1.0,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS replay_samples(
  pos_hash TEXT NOT NULL,
  kind TEXT NOT NULL,
  priority REAL DEFAULT 1.0,
  freq INTEGER DEFAULT 0,
  status TEXT DEFAULT 'ACTIVE',
  updated_at REAL NOT NULL,
  PRIMARY KEY(pos_hash, kind)
);
CREATE TABLE IF NOT EXISTS model_errors(
  pos_hash TEXT NOT NULL,
  model_version TEXT NOT NULL,
  pred_move TEXT,
  best_move TEXT,
  cp_loss REAL,
  value_err REAL,
  conf REAL,
  tags_json TEXT,
  repeats INTEGER DEFAULT 1,
  status TEXT DEFAULT 'OPEN',
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY(pos_hash, model_version)
);
CREATE INDEX IF NOT EXISTS idx_pos_coarse ON positions(coarse_fp);
CREATE INDEX IF NOT EXISTS idx_pos_created ON positions(created_at);
CREATE INDEX IF NOT EXISTS idx_an_hash ON position_analysis(pos_hash);
CREATE INDEX IF NOT EXISTS idx_an_hard ON position_analysis(hard DESC);
CREATE INDEX IF NOT EXISTS idx_win_tier ON winning_positions(tier);
CREATE INDEX IF NOT EXISTS idx_hard_prio ON hard_positions(priority DESC);
CREATE INDEX IF NOT EXISTS idx_novel_nov ON novel_positions(novelty DESC);
CREATE INDEX IF NOT EXISTS idx_replay_kind ON replay_samples(kind, priority DESC);
CREATE INDEX IF NOT EXISTS idx_moves_hash ON game_moves(pos_hash);
CREATE INDEX IF NOT EXISTS idx_err_status ON model_errors(status, repeats DESC);
"""


def _db_path(path=None):
    if path:
        return path
    from config import DATA_DIR
    return os.path.join(DATA_DIR, "chess_knowledge.sqlite3")


class KnowledgeDB:
    """Thin transactional wrapper. All mutating methods commit (atomic)."""

    def __init__(self, path=None):
        self.path = _db_path(path)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._conn = sqlite3.connect(self.path, timeout=60.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self):
        try:
            self._conn.commit()
            self._conn.close()
        except Exception:
            pass

    def __del__(self):
        try:
            self._conn.close()
        except Exception:
            pass

    # -- generic helpers --
    def execute(self, sql, params=()):
        cur = self._conn.execute(sql, params)
        self._conn.commit()
        return cur

    def executemany(self, sql, rows):
        self._conn.executemany(sql, rows)
        self._conn.commit()

    # -- positions (§35 dedup) --
    def has_position(self, pos_hash: str) -> bool:
        r = self._conn.execute("SELECT 1 FROM positions WHERE pos_hash=?",
                               (pos_hash,)).fetchone()
        return r is not None

    def insert_position(self, pos_hash, fen, fingerprint="", coarse_fp="",
                        embedding=None, feats=None, tags=None, novelty=0.0,
                        rarity=0.0) -> bool:
        """Insert-or-ignore. Returns True if actually new (exact dedup)."""
        try:
            blob = None
            if embedding is not None:
                blob = np.ascontiguousarray(embedding,
                                            dtype=np.float32).tobytes()
            cur = self._conn.execute(
                """INSERT OR IGNORE INTO positions(pos_hash,fen,fingerprint,
                coarse_fp,embedding,feats_json,tags_json,novelty,rarity,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (pos_hash, fen, fingerprint, coarse_fp, blob,
                 json.dumps(feats or {}, ensure_ascii=False),
                 json.dumps(tags or [], ensure_ascii=False),
                 float(novelty), float(rarity), time.time()))
            self._conn.commit()
            return cur.rowcount > 0
        except Exception:
            return False

    def coarse_count(self, coarse_fp: str, exclude: str = "") -> int:
        r = self._conn.execute(
            "SELECT COUNT(*) c FROM positions WHERE coarse_fp=? AND pos_hash!=?",
            (coarse_fp, exclude)).fetchone()
        return int(r["c"]) if r else 0

    def fetch_embeddings(self, limit: int = 5000, offset: int = 0):
        rows = self._conn.execute(
            "SELECT pos_hash, embedding FROM positions WHERE embedding IS NOT NULL"
            " ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (int(limit), int(offset))).fetchall()
        out = []
        for r in rows:
            try:
                out.append((r["pos_hash"],
                            np.frombuffer(r["embedding"],
                                          dtype=np.float32).copy()))
            except Exception:
                continue
        return out

    # -- analysis / winning / hard / novel --
    def add_analysis(self, **kw):
        cols = ("pos_hash,model_version,model_move,model_cp,model_conf,"
                "teacher_move,teacher_cp,mate_in,pv_json,pv_len,depth,time_ms,"
                "cp_loss,policy_kl,value_err,surprise,hard,teaching,tier,"
                "win_prob,quality,created_at")
        self._conn.execute(
            f"INSERT INTO position_analysis({cols}) VALUES(" +
            ",".join(["?"] * 22) + ")",
            (kw.get("pos_hash"), kw.get("model_version"), kw.get("model_move"),
             kw.get("model_cp"), kw.get("model_conf"), kw.get("teacher_move"),
             kw.get("teacher_cp"), kw.get("mate_in"),
             json.dumps(kw.get("pv") or [], ensure_ascii=False),
             int(kw.get("pv_len") or 0), kw.get("depth"), kw.get("time_ms"),
             kw.get("cp_loss"), kw.get("policy_kl"), kw.get("value_err"),
             kw.get("surprise"), kw.get("hard"), kw.get("teaching"),
             kw.get("tier"), kw.get("win_prob"), kw.get("quality"),
             time.time()))
        self._conn.commit()

    def add_winning(self, pos_hash, fen, best_move="", cp=0.0, mate_in=None,
                    pv=None, tier="", novelty=0.0, hard=0.0, win_prob=0.5,
                    source_game="", ply=0, teacher_quality=0.0, seq_id=""):
        self._conn.execute(
            """INSERT OR IGNORE INTO winning_positions(pos_hash,fen,best_move,cp,
            mate_in,pv_json,tier,novelty,hard,win_prob,source_game,ply,
            teacher_quality,seq_id,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (pos_hash, fen, best_move, float(cp or 0.0), mate_in,
             json.dumps(pv or [], ensure_ascii=False), tier, float(novelty),
             float(hard), float(win_prob), source_game, int(ply or 0),
             float(teacher_quality), seq_id, time.time()))
        self._conn.commit()

    def add_hard(self, pos_hash, fen, hard, reason=None):
        now = time.time()
        self._conn.execute(
            """INSERT INTO hard_positions(pos_hash,fen,hard,reason_json,status,
            priority,repeats,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)
            ON CONFLICT(pos_hash) DO UPDATE SET hard=max(hard,excluded.hard),
            priority=priority+0.5,repeats=repeats+1,updated_at=excluded.updated_at""",
            (pos_hash, fen, float(hard),
             json.dumps(reason or {}, ensure_ascii=False), "HARD",
             float(hard), 0, now, now))
        self._conn.commit()

    def add_novel(self, pos_hash, fen, novelty, dist=0.0):
        self._conn.execute(
            """INSERT OR IGNORE INTO novel_positions(pos_hash,fen,novelty,dist,
            status,created_at) VALUES(?,?,?,?,?,?)""",
            (pos_hash, fen, float(novelty), float(dist), "DISCOVERED",
             time.time()))
        self._conn.commit()

    # -- games (§25) --
    def add_game(self, game_id, result="", termination="", plies=0,
                 source="", meta=None):
        self._conn.execute(
            """INSERT OR IGNORE INTO games(game_id,result,termination,plies,
            source,meta_json,created_at) VALUES(?,?,?,?,?,?,?)""",
            (game_id, result, termination, int(plies or 0), source,
             json.dumps(meta or {}, ensure_ascii=False), time.time()))
        self._conn.commit()

    def add_game_moves(self, rows):
        """rows: (game_id, ply, fen, pos_hash, move, cp_before, cp_after,
        swing, turning_dict)."""
        data = [(g, p, f, h, m, cb, ca, sw,
                 json.dumps(t or {}, ensure_ascii=False))
                for (g, p, f, h, m, cb, ca, sw, t) in rows]
        self._conn.executemany(
            """INSERT OR IGNORE INTO game_moves(game_id,ply,fen,pos_hash,move,
            cp_before,cp_after,swing,turning_json) VALUES(?,?,?,?,?,?,?,?,?)""",
            data)
        self._conn.commit()

    # -- patterns (§10) --
    def pattern_seen(self, pattern: str, solved: bool):
        now = time.time()
        self._conn.execute(
            """INSERT INTO patterns(pattern,seen,solved,accuracy,updated_at)
            VALUES(?,?,?, ?,?)
            ON CONFLICT(pattern) DO UPDATE SET seen=seen+1,
            solved=solved+?, updated_at=excluded.updated_at""",
            (pattern, 1, 1 if solved else 0, 1.0 if solved else 0.0,
             now, 1 if solved else 0))
        self._conn.commit()

    def pattern_update(self, pattern: str, **fields):
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        self._conn.execute(
            f"UPDATE patterns SET {cols} WHERE pattern=?",
            (*fields.values(), pattern))
        self._conn.commit()

    def pattern_stats(self):
        rows = self._conn.execute(
            "SELECT * FROM patterns ORDER BY seen DESC").fetchall()
        return [dict(r) for r in rows]

    # -- replay (§11, §28) --
    def replay_add(self, pos_hash, kind, priority=1.0):
        self._conn.execute(
            """INSERT INTO replay_samples(pos_hash,kind,priority,freq,status,
            updated_at) VALUES(?,?,?,?,?,?)
            ON CONFLICT(pos_hash,kind) DO UPDATE SET
            priority=max(priority,excluded.priority),updated_at=excluded.updated_at""",
            (pos_hash, kind, float(priority), 0, "ACTIVE", time.time()))
        self._conn.commit()

    def sample_replay(self, kind: str, limit: int, max_freq: int = 8):
        """Indexed weighted-ish sampling without loading the dataset (§35)."""
        rows = self._conn.execute(
            """SELECT pos_hash,priority FROM replay_samples
            WHERE kind=? AND status='ACTIVE' AND freq<?
            ORDER BY (priority * (0.5 + RANDOM()/9223372036854775808.0)) DESC
            LIMIT ?""", (kind, int(max_freq), int(limit))).fetchall()
        out = [r["pos_hash"] for r in rows]
        if out:
            self._conn.executemany(
                "UPDATE replay_samples SET freq=freq+1,updated_at=? "
                "WHERE pos_hash=? AND kind=?",
                [(time.time(), h, kind) for h in out])
            self._conn.commit()
        return out

    def replay_decay(self, factor: float = 0.97):
        self._conn.execute(
            "UPDATE replay_samples SET priority=priority*?,updated_at=? "
            "WHERE status='ACTIVE'", (float(factor), time.time()))
        self._conn.commit()

    def gold_evict(self, max_size: int):
        n = self._conn.execute(
            "SELECT COUNT(*) c FROM replay_samples WHERE kind='gold'").fetchone()
        if n and n["c"] > max_size:
            self._conn.execute(
                """DELETE FROM replay_samples WHERE rowid IN(
                SELECT rowid FROM replay_samples WHERE kind='gold'
                ORDER BY priority ASC LIMIT ?)""",
                (n["c"] - int(max_size),))
            self._conn.commit()

    # -- errors (§9, §30) --
    def record_error(self, pos_hash, model_version, pred_move="", best_move="",
                     cp_loss=0.0, value_err=0.0, conf=0.0, tags=None):
        now = time.time()
        self._conn.execute(
            """INSERT INTO model_errors(pos_hash,model_version,pred_move,best_move,
            cp_loss,value_err,conf,tags_json,repeats,status,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(pos_hash,model_version) DO UPDATE SET
            repeats=repeats+1,cp_loss=max(cp_loss,excluded.cp_loss),
            status='REPEATED',updated_at=excluded.updated_at""",
            (pos_hash, model_version, pred_move, best_move, float(cp_loss),
             float(value_err), float(conf),
             json.dumps(tags or [], ensure_ascii=False), 1, "OPEN", now, now))
        self._conn.commit()

    def mark_status(self, table: str, pos_hash: str, status: str):
        if table not in ("hard_positions", "novel_positions", "model_errors",
                         "replay_samples"):
            return
        if table == "replay_samples":
            self._conn.execute(
                "UPDATE replay_samples SET status=?,updated_at=? WHERE pos_hash=?",
                (status, time.time(), pos_hash))
        elif table == "model_errors":
            self._conn.execute(
                "UPDATE model_errors SET status=?,updated_at=? WHERE pos_hash=?",
                (status, time.time(), pos_hash))
        else:
            col = "updated_at" if table == "hard_positions" else None
            if col:
                self._conn.execute(
                    f"UPDATE {table} SET status=?,{col}=? WHERE pos_hash=?",
                    (status, time.time(), pos_hash))
            else:
                self._conn.execute(
                    f"UPDATE {table} SET status=? WHERE pos_hash=?",
                    (status, pos_hash))
        self._conn.commit()

    # -- queries (§27) --
    def top(self, table: str, order: str, limit: int = 20):
        allowed = {"winning_positions": ("cp", "win_prob", "hard", "novelty",
                                         "created_at"),
                   "hard_positions": ("hard", "priority", "repeats",
                                      "updated_at"),
                   "novel_positions": ("novelty", "dist", "created_at"),
                   "model_errors": ("repeats", "cp_loss", "updated_at")}
        if table not in allowed or order not in allowed[table]:
            return []
        rows = self._conn.execute(
            f'SELECT * FROM "{table}" ORDER BY "{order}" DESC LIMIT ?',
            (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        out = {}
        for t in ("positions", "position_analysis", "winning_positions",
                  "hard_positions", "novel_positions", "games", "game_moves",
                  "patterns", "replay_samples", "model_errors"):
            try:
                r = self._conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()
                out[t] = int(r["c"])
            except Exception:
                out[t] = 0
        try:
            r = self._conn.execute(
                "SELECT COUNT(*) c FROM replay_samples WHERE kind='gold'").fetchone()
            out["gold"] = int(r["c"])
        except Exception:
            out["gold"] = 0
        return out

    # -- maintenance (§38) --
    def maintenance(self, max_gold: int = 200000, decay: float = 0.97) -> dict:
        report = {}
        # remove corrupted samples (empty fen / hash)
        for t in ("positions", "winning_positions", "hard_positions",
                  "novel_positions"):
            try:
                cur = self._conn.execute(
                    f"DELETE FROM {t} WHERE pos_hash IS NULL OR pos_hash='' "
                    "OR fen IS NULL OR fen=''")
                report[f"clean_{t}"] = cur.rowcount
            except Exception:
                pass
        # decay replay priorities, evict gold overflow
        try:
            self.replay_decay(decay)
            report["decay"] = decay
        except Exception:
            pass
        try:
            before = self._conn.execute(
                "SELECT COUNT(*) c FROM replay_samples WHERE kind='gold'"
            ).fetchone()
            self.gold_evict(max_gold)
            after = self._conn.execute(
                "SELECT COUNT(*) c FROM replay_samples WHERE kind='gold'"
            ).fetchone()
            report["gold_evicted"] = int(before["c"]) - int(after["c"])
        except Exception:
            pass
        # rebuild pattern accuracy from seen/solved
        try:
            self._conn.execute(
                "UPDATE patterns SET accuracy=CASE WHEN seen>0 THEN "
                "CAST(solved AS REAL)/seen ELSE 0 END")
            self._conn.commit()
            report["patterns_rebuilt"] = True
        except Exception:
            pass
        try:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass
        return report
