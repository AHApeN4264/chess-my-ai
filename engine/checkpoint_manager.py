"""Persistent checkpoint/resume infrastructure for all long operations.

Guarantees:
- progress is always on disk (SQLite jobs DB + JSON checkpoints + JSONL shards),
  never only in RAM;
- checkpoint update order: data first (flush+fsync), checkpoint second;
- atomic checkpoint writes (tmp -> flush -> fsync -> os.replace) + .bak backup;
- stable job_id = operation + sha256(normalized config)[:16], no timestamps;
- resume auto-detects matching unfinished job; completed jobs are reused;
- validation: checkpoint progress is cross-checked against real data on disk,
  mismatch rolls back to verified data;
- graceful SIGINT/SIGTERM: sets shutdown flag, long loops must poll
  is_shutdown_requested() and persist checkpoint before exiting.
"""
import os
import sys
import json
import time
import hashlib
import sqlite3
import threading
import signal as _signal
import random
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime

try:
    import numpy as _np
except Exception:
    _np = None

if (os.environ.get("CHESSNNUE_SAFE_STOCKFISH_ONLY") == "1"
        or os.environ.get("CHESSNNUE_SCREEN_ONLY") == "1"):
    _torch = None
else:
    try:
        import torch as _torch
    except Exception:
        _torch = None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from config import BASE_DIR as CFG_BASE, DATA_DIR, MODELS_DIR

CHECKPOINTS_DIR = os.path.join(CFG_BASE, "data", "checkpoints")
DATASETS_DIR = os.path.join(CFG_BASE, "data", "datasets")
JOBS_DB = os.path.join(CFG_BASE, "data", "jobs.sqlite3")
SHARDS_DIR = os.path.join(DATASETS_DIR, "shards")

os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(SHARDS_DIR, exist_ok=True)

SIGNAL_RECEIVED = False
_SHUTDOWN_LOCK = threading.Lock()
_ORIG_SIGINT = None
_ORIG_SIGTERM = None


def _on_signal(signum, frame):
    global SIGNAL_RECEIVED
    with _SHUTDOWN_LOCK:
        SIGNAL_RECEIVED = True
    # Do NOT raise here: long loops poll is_shutdown_requested() and exit
    # gracefully, persisting their checkpoint first. Raising inside arbitrary
    # C code (e.g. torch) would skip the checkpoint write.


try:
    _ORIG_SIGINT = _signal.getsignal(_signal.SIGINT)
    _ORIG_SIGTERM = _signal.getsignal(_signal.SIGTERM)
    _signal.signal(_signal.SIGINT, _on_signal)
    _signal.signal(_signal.SIGTERM, _on_signal)
except Exception:
    pass


def is_shutdown_requested():
    with _SHUTDOWN_LOCK:
        return SIGNAL_RECEIVED


def reset_shutdown_flag():
    global SIGNAL_RECEIVED
    with _SHUTDOWN_LOCK:
        SIGNAL_RECEIVED = False


def request_shutdown():
    global SIGNAL_RECEIVED
    with _SHUTDOWN_LOCK:
        SIGNAL_RECEIVED = True


# ---------------------------------------------------------------- atomic IO

def _fsync_file(f):
    try:
        f.flush()
        os.fsync(f.fileno())
    except Exception:
        try:
            f.flush()
        except Exception:
            pass


def atomic_write_json(path, data):
    """Atomically write JSON + keep .bak backup of previous good checkpoint."""
    tmp = path + ".tmp"
    bak = path + ".bak"
    # backup current good file first
    try:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            try:
                with open(path, "r", encoding="utf-8") as _f:
                    json.load(_f)  # validate before backing up
                import shutil
                shutil.copyfile(path, bak)
            except Exception:
                pass
    except Exception:
        pass
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        _fsync_file(f)
    os.replace(tmp, path)
    try:
        _d = os.path.dirname(os.path.abspath(path))
        _dfd = os.open(_d, os.O_RDONLY)
        try:
            os.fsync(_dfd)
        finally:
            os.close(_dfd)
    except Exception:
        pass


def load_json_with_backup(path, default=None):
    """Load JSON; on corruption fall back to .bak backup."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        if default is not None:
            return default
        raise
    except Exception:
        bak = path + ".bak"
        if os.path.isfile(bak):
            try:
                with open(bak, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # restore backup as main
                try:
                    import shutil
                    shutil.copyfile(bak, path)
                except Exception:
                    pass
                print(f"[checkpoint] Main file corrupt, restored backup: {bak}", flush=True)
                return data
            except Exception:
                pass
        if default is not None:
            return default
        raise


def atomic_write_bytes(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        _fsync_file(f)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        _fsync_file(f)
    os.replace(tmp, path)


def atomic_save_torch(path, payload):
    """Atomic torch.save: save to tmp, fsync, os.replace. Keeps .bak."""
    import shutil
    tmp = path + ".tmp"
    bak = path + ".bak"
    if _torch is None:
        raise RuntimeError("torch is not available")
    _torch.save(payload, tmp)
    try:
        with open(tmp, "rb") as _f:
            os.fsync(_f.fileno())
    except Exception:
        pass
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            shutil.copyfile(path, bak)
        except Exception:
            pass
    os.replace(tmp, path)


def _file_sha256(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _count_lines(path):
    count = 0
    with open(path, "rb") as f:
        for _line in f:
            count += 1
    return count


# ================================================================== JobManager

class JobManager:

    STATUSES = [
        "CREATED",
        "GENERATION_RUNNING",
        "GENERATION_COMPLETE",
        "EVALUATION_RUNNING",
        "EVALUATION_COMPLETE",
        "TRAINING_RUNNING",
        "TRAINING_COMPLETE",
        "SELFPLAY_RUNNING",
        "SELFPLAY_COMPLETE",
        "ANALYSIS_RUNNING",
        "ANALYSIS_COMPLETE",
        "TOURNAMENT_RUNNING",
        "TOURNAMENT_COMPLETE",
        "BENCHMARK_RUNNING",
        "BENCHMARK_COMPLETE",
        "FINALIZING",
        "COMPLETE",
        "FAILED",
        "INTERRUPTED",
        "RUNNING",
    ]

    def __init__(self, db_path=None):
        self.db_path = db_path or JOBS_DB
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
            except Exception:
                pass
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._lock:
            with self._db() as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        operation TEXT NOT NULL,
                        model_path TEXT,
                        model_hash TEXT,
                        target INTEGER,
                        completed INTEGER DEFAULT 0,
                        remaining INTEGER,
                        dataset_path TEXT,
                        dataset_version TEXT,
                        seed INTEGER,
                        config_hash TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'CREATED',
                        progress REAL DEFAULT 0.0,
                        details_json TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        finished_at REAL,
                        error_text TEXT,
                        checkpoint_path TEXT,
                        shard_dir TEXT
                    );

                    CREATE TABLE IF NOT EXISTS job_checkpoints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL,
                        checkpoint_type TEXT NOT NULL,
                        checkpoint_data_json TEXT NOT NULL,
                        completed_at REAL NOT NULL,
                        verified_at REAL,
                        FOREIGN KEY(job_id) REFERENCES jobs(job_id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_jobs_operation ON jobs(operation);
                    CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
                    CREATE INDEX IF NOT EXISTS idx_jobs_config ON jobs(config_hash);
                """)
                conn.commit()
                # --- lightweight migrations for older DBs ---
                cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
                for col, ddl in (
                    ("eval_completed", "ALTER TABLE jobs ADD COLUMN eval_completed INTEGER DEFAULT 0"),
                    ("benchmark_id", "ALTER TABLE jobs ADD COLUMN benchmark_id INTEGER"),
                    ("generation_completed", "ALTER TABLE jobs ADD COLUMN generation_completed INTEGER DEFAULT 0"),
                ):
                    if col not in cols:
                        try:
                            conn.execute(ddl)
                            conn.commit()
                        except Exception:
                            pass

    # ---------------- config / job_id ----------------
    @staticmethod
    def _normalize_config(config_dict):
        """Drop volatile keys so the same logical task maps to the same job."""
        volatile = {"shard_dir", "dataset_path", "checkpoint_path", "resume",
                    "timestamp", "run_id", "log_dir", "output_path"}
        return {k: v for k, v in dict(config_dict or {}).items() if k not in volatile}

    def compute_config_hash(self, operation, config_dict):
        norm = self._normalize_config(config_dict)
        raw = json.dumps({"op": operation, **norm}, sort_keys=True,
                         ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def compute_job_id(self, operation, config_dict):
        return f"{operation}_{self.compute_config_hash(operation, config_dict)[:16]}"

    def create_job(self, operation, config_dict, model_path=None, model_hash=None,
                   target=None, dataset_path=None, seed=None, shard_dir=None,
                   status="CREATED", details=None):
        """Idempotent: same config -> same job_id, returns existing FULL job."""
        config_hash = self.compute_config_hash(operation, config_dict)
        job_id = self.compute_job_id(operation, config_dict)
        now = time.time()
        with self._lock:
            with self._db() as conn:
                existing = conn.execute(
                    "SELECT * FROM jobs WHERE job_id=?", (job_id,)
                ).fetchone()
                if existing is not None:
                    return self._row_to_dict(existing)
                conn.execute("""
                    INSERT INTO jobs (
                        job_id, operation, model_path, model_hash, target, completed,
                        remaining, dataset_path, dataset_version, seed, config_hash,
                        status, progress, details_json, created_at, updated_at,
                        checkpoint_path, shard_dir, eval_completed, generation_completed
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    job_id, operation, model_path, model_hash, target, 0,
                    target, dataset_path, None, seed, config_hash,
                    status, 0.0, json.dumps(details or {}, ensure_ascii=False),
                    now, now, None, shard_dir, 0, 0,
                ))
                conn.commit()
        return self.get_job(job_id)

    def find_matching_job(self, operation, config_dict):
        config_hash = self.compute_config_hash(operation, config_dict)
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE operation=? AND config_hash=? "
                "ORDER BY updated_at DESC LIMIT 1",
                (operation, config_hash)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_job(self, job_id):
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def _row_to_dict(self, row):
        d = dict(row)
        raw = d.get("details_json")
        if isinstance(raw, str) and raw:
            try:
                d["details"] = json.loads(raw)
            except Exception:
                d["details"] = {}
        else:
            d["details"] = {} if raw is None else raw
        for k in ("completed", "target", "eval_completed", "generation_completed",
                  "benchmark_id", "seed"):
            if d.get(k) is None and k in ("completed", "eval_completed",
                                          "generation_completed"):
                d[k] = 0
        return d

    def update_job_status(self, job_id, status=None, completed=None,
                          progress=None, error_text=None, details=None,
                          dataset_path=None, shard_dir=None, checkpoint_path=None,
                          finished_at=None, eval_completed=None,
                          generation_completed=None, benchmark_id=None,
                          target=None, remaining=None):
        """status=None means 'do not change status'. All writes are one
        SQLite transaction (atomic). completed/remaining/progress are kept
        consistent using the stored target."""
        with self._lock:
            with self._db() as conn:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id=?", (job_id,)
                ).fetchone()
                if row is None:
                    return None
                cur = dict(row)
                now = time.time()
                updates = {"updated_at": now}
                if status is not None:
                    updates["status"] = status
                _target = target if target is not None else cur.get("target")
                if completed is not None:
                    updates["completed"] = int(completed)
                    _t = _target or 0
                    updates["remaining"] = max(0, _t - int(completed)) if _t else 0
                    updates["progress"] = min(1.0, int(completed) / max(1, _t)) if _t else 0.0
                if target is not None:
                    updates["target"] = int(target)
                    _c = updates.get("completed", cur.get("completed") or 0)
                    updates["remaining"] = max(0, int(target) - int(_c))
                    updates["progress"] = min(1.0, int(_c) / max(1, int(target)))
                if remaining is not None:
                    updates["remaining"] = int(remaining)
                if progress is not None:
                    updates["progress"] = float(progress)
                if error_text is not None:
                    updates["error_text"] = str(error_text)
                if dataset_path is not None:
                    updates["dataset_path"] = dataset_path
                if shard_dir is not None:
                    updates["shard_dir"] = shard_dir
                if checkpoint_path is not None:
                    updates["checkpoint_path"] = checkpoint_path
                if finished_at is not None:
                    updates["finished_at"] = float(finished_at)
                if eval_completed is not None:
                    updates["eval_completed"] = int(eval_completed)
                if generation_completed is not None:
                    updates["generation_completed"] = int(generation_completed)
                if benchmark_id is not None:
                    updates["benchmark_id"] = benchmark_id
                if details is not None:
                    try:
                        old = json.loads(cur.get("details_json") or "{}")
                    except Exception:
                        old = {}
                    if isinstance(details, dict):
                        old.update(details)
                        updates["details_json"] = json.dumps(old, ensure_ascii=False)
                    else:
                        updates["details_json"] = json.dumps(details, ensure_ascii=False)
                set_clause = ", ".join(f"{k}=?" for k in updates.keys())
                conn.execute(f"UPDATE jobs SET {set_clause} WHERE job_id=?",
                             (*updates.values(), job_id))
                conn.commit()
        return self.get_job(job_id)

    def fix_stale_counters(self):
        """Safe metadata repair (audit --fix): recompute remaining where it
        is NULL/negative. Never touches completed/progress/data."""
        fixed = 0
        with self._lock:
            with self._db() as conn:
                rows = conn.execute(
                    "SELECT job_id, target, completed, remaining FROM jobs"
                ).fetchall()
                for r in rows:
                    try:
                        t = r["target"] or 0
                        c = r["completed"] or 0
                        rem = r["remaining"]
                        if rem is None or int(rem) < 0:
                            conn.execute(
                                "UPDATE jobs SET remaining=? WHERE job_id=?",
                                (max(0, t - c), r["job_id"]))
                            fixed += 1
                    except Exception:
                        continue
                conn.commit()
        return fixed

    # ---------------- checkpoints ----------------
    def add_checkpoint_record(self, job_id, checkpoint_type, checkpoint_data):
        with self._lock:
            with self._db() as conn:
                conn.execute("""
                    INSERT INTO job_checkpoints (job_id, checkpoint_type,
                        checkpoint_data_json, completed_at)
                    VALUES (?, ?, ?, ?)
                """, (job_id, checkpoint_type,
                      json.dumps(checkpoint_data, ensure_ascii=False, default=str),
                      time.time()))
                conn.commit()

    def get_last_checkpoint(self, job_id, checkpoint_type=None):
        with self._db() as conn:
            if checkpoint_type:
                row = conn.execute(
                    "SELECT * FROM job_checkpoints WHERE job_id=? AND checkpoint_type=? "
                    "ORDER BY completed_at DESC LIMIT 1",
                    (job_id, checkpoint_type)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM job_checkpoints WHERE job_id=? "
                    "ORDER BY completed_at DESC LIMIT 1",
                    (job_id,)
                ).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["checkpoint_data"] = json.loads(d.pop("checkpoint_data_json"))
        except Exception:
            d["checkpoint_data"] = {}
        return d

    def save_checkpoint(self, job_id, checkpoint_type, checkpoint_data):
        data = dict(checkpoint_data or {})
        data.setdefault("job_id", job_id)
        data.setdefault("type", checkpoint_type)
        data.setdefault("saved_at", time.time())
        cp_path = os.path.join(CHECKPOINTS_DIR, f"{job_id}_{checkpoint_type}.json")
        atomic_write_json(cp_path, data)
        self.add_checkpoint_record(job_id, checkpoint_type, data)
        self.update_job_status(job_id, None, checkpoint_path=cp_path)
        return cp_path

    def load_checkpoint_file(self, job_id, checkpoint_type):
        cp_path = os.path.join(CHECKPOINTS_DIR, f"{job_id}_{checkpoint_type}.json")
        if not os.path.isfile(cp_path):
            return None
        try:
            return load_json_with_backup(cp_path)
        except Exception:
            return None

    # ---------------- lifecycle ----------------
    def delete_job(self, job_id):
        with self._lock:
            with self._db() as conn:
                conn.execute("DELETE FROM job_checkpoints WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
                conn.commit()

    def mark_complete(self, job_id, completed=None):
        kw = {"finished_at": time.time()}
        if completed is not None:
            kw["completed"] = completed
        # also mirror generation/eval counters to target on full completion
        job = self.get_job(job_id)
        if job and job.get("target"):
            kw.setdefault("completed", job["target"])
        return self.update_job_status(job_id, "COMPLETE", **kw)

    def mark_failed(self, job_id, error_text=""):
        return self.update_job_status(job_id, "FAILED",
                                      error_text=error_text,
                                      finished_at=time.time())

    def mark_interrupted(self, job_id, completed=None):
        kw = {"finished_at": time.time()}
        if completed is not None:
            kw["completed"] = completed
        return self.update_job_status(job_id, "INTERRUPTED", **kw)

    def get_active_jobs(self):
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status NOT IN ('COMPLETE', 'FAILED') "
                "ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_all_jobs(self, limit=100):
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_stats(self):
        with self._db() as conn:
            total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            active = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status NOT IN ('COMPLETE','FAILED')"
            ).fetchone()[0]
            complete = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='COMPLETE'").fetchone()[0]
            failed = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status='FAILED'").fetchone()[0]
        return {"total": total, "active": active,
                "complete": complete, "failed": failed}


# ================================================================== Shards

class ShardManager:

    SHARD_SIZE = 50000

    def __init__(self, job_id, shard_dir=None):
        self.job_id = job_id
        self.shard_dir = shard_dir or os.path.join(SHARDS_DIR, job_id)
        os.makedirs(self.shard_dir, exist_ok=True)

    def shard_index(self, position_index):
        return int(position_index) // self.SHARD_SIZE

    def shard_path(self, shard_idx):
        return os.path.join(self.shard_dir, f"shard_{int(shard_idx):06d}.jsonl")

    def shard_meta_path(self, shard_idx):
        return os.path.join(self.shard_dir, f"shard_{int(shard_idx):06d}.meta")

    def _read_meta(self, shard_idx):
        mp = self.shard_meta_path(shard_idx)
        if not os.path.isfile(mp):
            return {}
        try:
            return load_json_with_backup(mp, default={})
        except Exception:
            return {}

    def get_shard_info(self, shard_idx):
        sp = self.shard_path(shard_idx)
        if not os.path.isfile(sp):
            return {"status": "MISSING", "shard_idx": shard_idx, "path": sp,
                    "count": 0}
        try:
            count = _count_lines(sp)
        except Exception:
            return {"status": "CORRUPT", "shard_idx": shard_idx, "path": sp,
                    "count": 0}
        meta = self._read_meta(shard_idx)
        meta_status = meta.get("status", "UNKNOWN")
        expected = meta.get("count")
        # integrity: meta count must match real lines for COMPLETE shards
        if meta_status == "COMPLETE" and count > 0:
            if expected is not None and int(expected) != int(count):
                return {"status": "CORRUPT", "shard_idx": shard_idx,
                        "count": count, "path": sp, "meta": meta}
            return {"status": "COMPLETE", "shard_idx": shard_idx,
                    "count": count, "path": sp, "meta": meta}
        if count > 0:
            return {"status": "PARTIAL", "shard_idx": shard_idx,
                    "count": count, "path": sp, "meta": meta}
        return {"status": "EMPTY", "shard_idx": shard_idx, "count": 0,
                "path": sp, "meta": meta}

    def get_total_shards(self):
        count = 0
        while os.path.isfile(self.shard_path(count)):
            count += 1
        return count

    def verified_complete_count(self):
        """Sum of leading COMPLETE shards only (guaranteed durable prefix)."""
        total = 0
        idx = 0
        while True:
            info = self.get_shard_info(idx)
            if info["status"] != "COMPLETE":
                break
            total += info["count"]
            idx += 1
        return total

    def get_verified_progress(self):
        """Durable progress = leading COMPLETE shards + validated tail.

        Tail (first non-COMPLETE shard with data) is counted only if its
        meta count matches the real line count; otherwise it is treated as
        torn (crash mid-write) and truncated so the next run regenerates
        exactly that tail batch — never duplicates, never phantom progress.
        """
        total = 0
        idx = 0
        while True:
            info = self.get_shard_info(idx)
            st = info["status"]
            if st == "MISSING":
                break
            if st == "COMPLETE":
                total += info["count"]
                idx += 1
                continue
            if st == "PARTIAL":
                meta = info.get("meta", {}) or {}
                expected = meta.get("count")
                # meta is written AFTER data fsync; if counts agree, tail is
                # durable and may be counted; else truncate torn tail.
                if expected is not None and int(expected) == int(info["count"]):
                    total += info["count"]
                else:
                    self._truncate_shard(idx)
                break
            # EMPTY / CORRUPT / UNKNOWN -> truncate and stop
            if st in ("CORRUPT",):
                self._truncate_shard(idx)
            break
        return total

    def _truncate_shard(self, shard_idx):
        """Remove torn tail shard so resume regenerates exactly this batch."""
        for p in (self.shard_path(shard_idx), self.shard_meta_path(shard_idx)):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass

    def truncate_torn_tail(self):
        """Public: drop first non-COMPLETE/inconsistent shard onwards."""
        idx = 0
        while True:
            info = self.get_shard_info(idx)
            if info["status"] == "MISSING":
                return idx
            if info["status"] != "COMPLETE":
                # remove this shard and everything after it
                j = idx
                while os.path.isfile(self.shard_path(j)):
                    self._truncate_shard(j)
                    j += 1
                return idx
            idx += 1

    def cleanup_partial_shards(self):
        """Remove only CORRUPT/EMPTY shards and torn tails beyond the first
        PARTIAL-with-valid-meta. Valid PARTIAL tails are KEPT (they hold real
        durable data)."""
        idx = 0
        seen_partial = False
        while True:
            info = self.get_shard_info(idx)
            if info["status"] == "MISSING":
                break
            if info["status"] == "COMPLETE":
                idx += 1
                continue
            if info["status"] == "PARTIAL":
                meta = info.get("meta", {}) or {}
                if not seen_partial and meta.get("count") == info["count"]:
                    seen_partial = True
                    idx += 1
                    continue
                # duplicate/over-long tail -> drop from here on
                j = idx if seen_partial else idx
                # if this is the first partial and meta mismatches, drop it too
                while os.path.isfile(self.shard_path(j)):
                    self._truncate_shard(j)
                    j += 1
                break
            # EMPTY/CORRUPT/UNKNOWN
            self._truncate_shard(idx)
            # do not increment: next shard shifted? (names are fixed, so just continue)
            # shard names are index-based; after removal, check same idx again
            # but to avoid infinite loop on undeletable files, advance.
            idx += 1
            if idx > 100000:
                break

    def write_shard_append(self, shard_idx, records):
        """Append records, fsync data FIRST, then atomically update meta.

        Order guarantees checkpoint(meta) => data durable.
        """
        if not records:
            return
        path = self.shard_path(shard_idx)
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _fsync_file(f)
        count = _count_lines(path)
        meta = {"shard_idx": shard_idx, "count": count, "job_id": self.job_id,
                "status": "PARTIAL", "updated_at": time.time()}
        atomic_write_json(self.shard_meta_path(shard_idx), meta)

    def mark_shard_complete(self, shard_idx):
        sp = self.shard_path(shard_idx)
        count = _count_lines(sp) if os.path.isfile(sp) else 0
        meta = {"shard_idx": shard_idx, "count": count, "job_id": self.job_id,
                "status": "COMPLETE", "updated_at": time.time()}
        atomic_write_json(self.shard_meta_path(shard_idx), meta)
        return count

    def set_shard_rng_state(self, shard_idx, rng_state):
        """Attach RNG state to shard meta (for exact deterministic resume)."""
        mp = self.shard_meta_path(shard_idx)
        meta = self._read_meta(shard_idx)
        meta["rng_state"] = rng_state
        meta["shard_idx"] = shard_idx
        meta["job_id"] = self.job_id
        meta["updated_at"] = time.time()
        atomic_write_json(mp, meta)

    def get_dataset_stats(self):
        total_shards = 0
        complete_shards = 0
        total_records = 0
        idx = 0
        while True:
            info = self.get_shard_info(idx)
            if info["status"] == "MISSING":
                break
            total_shards += 1
            total_records += info.get("count", 0)
            if info["status"] == "COMPLETE":
                complete_shards += 1
            idx += 1
        return {"total_shards": total_shards,
                "complete_shards": complete_shards,
                "total_records": total_records}

    def iter_records(self, limit=None):
        n = 0
        idx = 0
        while True:
            info = self.get_shard_info(idx)
            if info["status"] == "MISSING":
                break
            if info["status"] in ("COMPLETE", "PARTIAL") and os.path.isfile(info["path"]):
                with open(info["path"], "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            yield json.loads(line)
                        except Exception:
                            continue
                        n += 1
                        if limit is not None and n >= limit:
                            return
            idx += 1


class ShardWriter:
    """Buffered writer that always appends at the correct global offset."""

    def __init__(self, shard_manager, batch_size=5000, start_count=0):
        self.sm = shard_manager
        self.batch_size = int(batch_size)
        self._buffer = []
        self._count = int(start_count or 0)

    def add(self, record):
        self._buffer.append(record)
        if len(self._buffer) >= self.batch_size:
            self._flush()

    def _flush(self):
        if not self._buffer:
            return
        # split buffer across shard boundaries
        pos = 0
        total = len(self._buffer)
        while pos < total:
            shard_idx = self.sm.shard_index(self._count)
            shard_end = (shard_idx + 1) * self.sm.SHARD_SIZE
            room = shard_end - self._count
            chunk = self._buffer[pos:pos + room]
            self.sm.write_shard_append(shard_idx, chunk)
            self._count += len(chunk)
            pos += len(chunk)
            # shard just filled -> mark COMPLETE
            if self._count % self.sm.SHARD_SIZE == 0:
                try:
                    self.sm.mark_shard_complete(shard_idx)
                except Exception:
                    pass
        # CRITICAL: buffer must be cleared, otherwise the next flush
        # rewrites the same records again (duplicates + inflated counts).
        self._buffer = []

    def flush(self):
        self._flush()

    def finalize(self, total_records=None):
        self._flush()

    def get_current_count(self):
        return self._count + len(self._buffer)


# ================================================================== CheckpointManager

class CheckpointManager:

    def __init__(self, job_manager=None):
        self.job_manager = job_manager or JobManager()
        self._shutdown_handlers = []

    # -- delegation helpers (so callers can use either object) --
    def find_matching_job(self, operation, config_dict):
        return self.job_manager.find_matching_job(operation, config_dict)

    def update_job_status(self, *a, **k):
        return self.job_manager.update_job_status(*a, **k)

    def get_job(self, job_id):
        return self.job_manager.get_job(job_id)

    def register_shutdown_handler(self, fn):
        self._shutdown_handlers.append(fn)

    # -- RNG state (python + numpy + torch + cuda) --
    def save_random_state(self):
        return self.get_rng_state()

    def get_rng_state(self):
        state = {}
        try:
            state["python_random"] = random.getstate()
        except Exception:
            state["python_random"] = None
        try:
            if _np is not None:
                # tolist for JSON-serializability in shard meta
                kind, arr, pos, has_gauss, cached = _np.random.get_state()
                state["numpy_random"] = [kind, arr.tolist(), int(pos),
                                         int(has_gauss), float(cached)]
            else:
                state["numpy_random"] = None
        except Exception:
            state["numpy_random"] = None
        try:
            if _torch is not None:
                state["torch_random"] = _torch.get_rng_state().tolist()
                try:
                    if _torch.cuda.is_available():
                        state["torch_cuda_random"] = [
                            s.tolist() for s in _torch.cuda.get_rng_state_all()]
                except Exception:
                    state["torch_cuda_random"] = None
            else:
                state["torch_random"] = None
        except Exception:
            state["torch_random"] = None
        return state

    def set_rng_state(self, state):
        self.restore_random_state(state)

    def restore_random_state(self, state):
        if not state:
            return
        try:
            pr = state.get("python_random")
            if pr is not None:
                # shard meta stores python state as list; convert back to tuple
                if isinstance(pr, list):
                    pr = (tuple(pr[0]), tuple(pr[1]), pr[2])
                random.setstate(pr)
        except Exception:
            pass
        try:
            nr = state.get("numpy_random")
            if nr is not None and _np is not None:
                import numpy as _n2
                kind, arr, pos, has_gauss, cached = nr
                _n2.random.set_state((kind, _n2.array(arr, dtype="uint32"),
                                      int(pos), int(has_gauss), float(cached)))
        except Exception:
            pass
        try:
            tr = state.get("torch_random")
            if tr is not None and _torch is not None:
                import torch as _t2
                import io as _io
                _t2.set_rng_state(_t2.tensor(tr, dtype=_t2.uint8))
                tcr = state.get("torch_cuda_random")
                if tcr is not None and _t2.cuda.is_available():
                    _t2.cuda.set_rng_state_all(
                        [_t2.tensor(s, dtype=_t2.uint8) for s in tcr])
        except Exception:
            pass

    # -- validation / resume --
    def validate_checkpoint(self, job, shard_dir=None):
        """Cross-check job.completed against real durable data.

        Returns (ok, message, verified_count). Never trusts checkpoint blindly.
        """
        if not job:
            return False, "No job provided", 0
        job_id = job["job_id"]
        status = job.get("status")
        completed = int(job.get("completed") or 0)
        target = job.get("target")
        sdir = shard_dir or job.get("shard_dir")
        sm = ShardManager(job_id, sdir)
        verified = sm.get_verified_progress()
        if status == "COMPLETE":
            return True, f"Job already complete at {completed}/{target}", verified
        if verified != completed:
            return False, (f"Mismatch: checkpoint={completed:,}, "
                           f"verified={verified:,}"), verified
        return True, f"Verified: {verified:,}/{target}", verified

    def rollback_to_verified(self, job, shard_dir=None):
        """Set job.completed = verified durable count. Returns updated job."""
        sdir = shard_dir or (job.get("shard_dir") if job else None)
        sm = ShardManager(job["job_id"], sdir)
        verified = sm.get_verified_progress()
        if verified != int(job.get("completed") or 0):
            print(f"[resume] Checkpoint mismatch detected", flush=True)
            print(f"[resume] Checkpoint: {int(job.get('completed') or 0):,}", flush=True)
            print(f"[resume] Verified data: {verified:,}", flush=True)
            print(f"[resume] Rolling back to {verified:,}", flush=True)
            print(f"[resume] Continuing safely.", flush=True)
            job = self.job_manager.update_job_status(
                job["job_id"], None, completed=verified,
                generation_completed=verified)
        return job

    def ensure_job_dir(self, job_id):
        job_dir = os.path.join(CHECKPOINTS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        return job_dir

    def get_resume_info(self, operation, config_dict):
        job = self.job_manager.find_matching_job(operation, config_dict)
        if job is None:
            return None
        if job.get("status") == "COMPLETE":
            return {"type": "already_complete", "job": job}
        if job.get("status") in ("FAILED", "INTERRUPTED"):
            return {"type": "interrupted", "job": job}
        if job.get("status") in ("CREATED", "RUNNING", "GENERATION_RUNNING",
                                 "GENERATION_COMPLETE", "EVALUATION_RUNNING",
                                 "EVALUATION_COMPLETE", "TRAINING_RUNNING",
                                 "SELFPLAY_RUNNING", "ANALYSIS_RUNNING",
                                 "TOURNAMENT_RUNNING", "BENCHMARK_RUNNING",
                                 "FINALIZING"):
            # A previous process may have died without marking INTERRUPTED
            # (power loss / kill). Any non-COMPLETE matching job is resumable.
            rtype = "running" if job.get("completed", 0) else "new"
            return {"type": rtype, "job": job}
        return {"type": "interrupted", "job": job}


# ================================================================== graceful ctx

class GracefulContext:

    def __init__(self, checkpoint_manager_or_jobmanager, job_id, operation=""):
        if isinstance(checkpoint_manager_or_jobmanager, CheckpointManager):
            self.jm = checkpoint_manager_or_jobmanager.job_manager
        else:
            self.jm = checkpoint_manager_or_jobmanager
        self.job_id = job_id
        self.operation = operation
        self._interrupted = False
        self._orig_int = None
        self._orig_term = None

    def __enter__(self):
        reset_shutdown_flag()
        self._orig_int = _signal.signal(_signal.SIGINT, self._handler)
        try:
            self._orig_term = _signal.signal(_signal.SIGTERM, self._handler)
        except Exception:
            self._orig_term = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            _signal.signal(_signal.SIGINT,
                           self._orig_int if self._orig_int is not None else _signal.SIG_DFL)
            if self._orig_term is not None:
                _signal.signal(_signal.SIGTERM, self._orig_term)
        except Exception:
            pass
        if self._interrupted or is_shutdown_requested():
            try:
                job = self.jm.get_job(self.job_id)
                if job and job.get("status") != "COMPLETE":
                    self.jm.update_job_status(self.job_id, "INTERRUPTED",
                                              finished_at=time.time())
            except Exception:
                pass
        if exc_type is not None and not issubclass(exc_type, KeyboardInterrupt):
            try:
                job = self.jm.get_job(self.job_id)
                if job and job.get("status") != "COMPLETE":
                    self.jm.update_job_status(self.job_id, "FAILED",
                                              error_text=str(exc_val)[:2000],
                                              finished_at=time.time())
            except Exception:
                pass
            return False  # re-raise after checkpoint persisted
        return False

    def _handler(self, signum, frame):
        global SIGNAL_RECEIVED
        with _SHUTDOWN_LOCK:
            SIGNAL_RECEIVED = True
        self._interrupted = True
        print("\n[shutdown] Graceful stop requested", flush=True)
        print("[shutdown] Finishing current batch and saving checkpoint...",
              flush=True)


def create_graceful_context(cm, job_id, operation=""):
    return GracefulContext(cm, job_id, operation)


class GracefulShutdown:
    """try/finally helper: on SIGINT persists checkpoint via callback."""

    def __init__(self, job_manager, job_id, on_shutdown=None):
        self.jm = (job_manager.job_manager if isinstance(job_manager, CheckpointManager)
                   else job_manager)
        self.job_id = job_id
        self.on_shutdown = on_shutdown

    def __enter__(self):
        reset_shutdown_flag()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if is_shutdown_requested() or exc_type is not None:
            if self.on_shutdown:
                try:
                    self.on_shutdown()
                except Exception as e:
                    print(f"[shutdown] checkpoint-save error: {e}", flush=True)
            try:
                job = self.jm.get_job(self.job_id)
                if job and job.get("status") not in ("COMPLETE", "FAILED"):
                    st = "INTERRUPTED" if is_shutdown_requested() else "FAILED"
                    kw = {"finished_at": time.time()}
                    if exc_val is not None and st == "FAILED":
                        kw["error_text"] = str(exc_val)[:2000]
                    self.jm.update_job_status(self.job_id, st, **kw)
                    j2 = self.jm.get_job(self.job_id)
                    print(f"[shutdown] Checkpoint saved: "
                          f"{(j2.get('completed') or 0):,}", flush=True)
                    print("[shutdown] Safe to exit.", flush=True)
            except Exception:
                pass
        return False


class ProgressTracker:
    """Persistent progress: checkpoints every N items or M seconds."""

    def __init__(self, job_manager, job_id, total, checkpoint_interval=10000,
                 time_checkpoint_interval=10.0):
        self.jm = (job_manager.job_manager if isinstance(job_manager, CheckpointManager)
                   else job_manager)
        self.job_id = job_id
        self.total = max(1, int(total))
        self.completed = 0
        self.start_time = time.time()
        self.last_print = 0.0
        self.last_checkpoint_time = time.time()
        self.last_checkpoint_count = 0
        self.checkpoint_interval = int(checkpoint_interval)
        self.time_checkpoint_interval = float(time_checkpoint_interval)
        self.lock = threading.Lock()
        self._load_checkpoint()

    def _load_checkpoint(self):
        try:
            job = self.jm.get_job(self.job_id)
        except Exception:
            job = None
        if job and (job.get("completed") or 0) > 0:
            self.completed = int(job["completed"])
            self.last_checkpoint_count = self.completed

    def update(self, count=1):
        with self.lock:
            self.completed = min(self.total, self.completed + int(count))
            now = time.time()
            should_checkpoint = (
                (self.completed - self.last_checkpoint_count) >= self.checkpoint_interval
                or (now - self.last_checkpoint_time) >= self.time_checkpoint_interval
            )
            if should_checkpoint:
                self._persist_checkpoint()
                self.last_checkpoint_count = self.completed
                self.last_checkpoint_time = now
            if now - self.last_print >= 1.0 or self.completed >= self.total:
                self._print_progress()
                self.last_print = now

    def set(self, count):
        with self.lock:
            self.completed = min(self.total, max(0, int(count)))
            now = time.time()
            if ((self.completed - self.last_checkpoint_count) >= self.checkpoint_interval
                    or (now - self.last_checkpoint_time) >= self.time_checkpoint_interval):
                self._persist_checkpoint()
                self.last_checkpoint_count = self.completed
                self.last_checkpoint_time = now

    def force_checkpoint(self):
        with self.lock:
            self._persist_checkpoint()
            self.last_checkpoint_count = self.completed
            self.last_checkpoint_time = time.time()

    def _persist_checkpoint(self):
        try:
            self.jm.update_job_status(self.job_id, None, completed=self.completed)
        except Exception as e:
            print(f"\n[checkpoint] persist failed: {e}", flush=True)

    def _print_progress(self):
        elapsed = time.time() - self.start_time
        speed = self.completed / elapsed if elapsed > 0 else 0
        remaining = max(0, self.total - self.completed)
        eta = remaining / speed if speed > 0 else None
        percent = self.completed / self.total * 100
        age = time.time() - self.last_checkpoint_time
        print(
            f"\r[evaluate] {self.completed:,}/{self.total:,} "
            f"({percent:6.2f}%) | {speed:,.0f} pos/s | "
            f"elapsed {format_time(elapsed)} | "
            f"ETA {format_time(eta)} | "
            f"checkpoint: {self.last_checkpoint_count:,} | "
            f"last save: {age:.0f} sec ago",
            end="", flush=True
        )

    def finish(self):
        with self.lock:
            self.completed = self.total
            try:
                self.jm.update_job_status(self.job_id, None, completed=self.total)
                self.jm.mark_complete(self.job_id)
            except Exception:
                pass
            print()

    def get_progress(self):
        return self.completed, self.total, self.completed / self.total * 100


def format_time(seconds):
    if seconds is None or seconds < 0:
        return "--:--:--"
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_number(n):
    try:
        return f"{int(n):,}"
    except Exception:
        return str(n)


class ResumeChecker:

    @staticmethod
    def check_and_resume(cm, operation, config_dict, **kwargs):
        jm = cm.job_manager if isinstance(cm, CheckpointManager) else cm
        _cm = cm if isinstance(cm, CheckpointManager) else CheckpointManager(jm)
        resume_info = _cm.get_resume_info(operation, config_dict)
        if resume_info is None:
            return None, False
        if resume_info["type"] == "already_complete":
            print(f"[resume] Job {resume_info['job']['job_id']} already COMPLETE.",
                  flush=True)
            print("[resume] Nothing to resume.", flush=True)
            return resume_info["job"], True
        job = resume_info["job"]
        # validate against real data before trusting the checkpoint
        ok, msg, verified = _cm.validate_checkpoint(job)
        if not ok:
            job = _cm.rollback_to_verified(job)
        else:
            print(f"[resume] {msg}", flush=True)
        job_id = job["job_id"]
        completed = int(job.get("completed") or 0)
        target = job.get("target") or 0
        print("[resume] Interrupted job detected", flush=True)
        print(f"[resume] Job ID: {job_id}", flush=True)
        print(f"[resume] Progress: {format_number(completed)} / {format_number(target)}",
              flush=True)
        print(f"[resume] Remaining: {format_number(max(0, (target or 0) - completed))}",
              flush=True)
        print(f"[resume] Status: {job.get('status')}", flush=True)
        try:
            print(f"[resume] Last checkpoint: "
                  f"{datetime.fromtimestamp(job.get('updated_at') or time.time())}",
                  flush=True)
        except Exception:
            pass
        print("[resume] Continuing...", flush=True)
        return job, False


# Backwards-compatible alias
GracefulContextManager = GracefulContext
