import json
import math
import os
import random
import sqlite3
import statistics
import subprocess
import time
import hashlib
import sys
import threading
from dataclasses import dataclass, asdict
from pathlib import Path

from config import BASE_DIR, MODELS_DIR, REPORTS_DIR

sys.path.insert(0, BASE_DIR)
from engine.checkpoint_manager import (
    JobManager, ShardManager, CheckpointManager,
    ProgressTracker, ShardWriter, format_time, format_number,
    is_shutdown_requested, GracefulContext,
)

REGISTRY_DB = os.path.join(BASE_DIR, "data", "model_registry.sqlite3")
BENCHMARK_DIR = os.path.join(BASE_DIR, "data", "benchmark")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "data", "checkpoints")
JOBS_DB = os.path.join(BASE_DIR, "data", "jobs.sqlite3")
DATASETS_DIR = os.path.join(BASE_DIR, "data", "datasets")

os.makedirs(os.path.dirname(REGISTRY_DB), exist_ok=True)
os.makedirs(BENCHMARK_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(DATASETS_DIR, exist_ok=True)

_JM = JobManager()
_CM = CheckpointManager()

SCORING = {
    "best": 100.0,
    "top2": 90.0,
    "top3": 80.0,
    "top5": 60.0,
    "good": 40.0,
    "neutral": 20.0,
    "mistake": 0.0,
    "blunder": -100.0,
    "illegal": -500.0,
    "missed_mate": -150.0,
}


@dataclass
class BenchmarkConfig:
    positions: int = 100000
    seed: int = 20260914
    max_plies: int = 100
    model_time_ms: int = 30
    teacher_time_ms: int = 250
    teacher_depth: int = 12
    batch_commit: int = 500
    test_version: str = "deep-v1"


def _db():
    conn = sqlite3.connect(REGISTRY_DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_registry():
    with _db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                name TEXT NOT NULL,
                params INTEGER,
                file_size INTEGER,
                file_mtime REAL,
                model_hash TEXT,
                metadata_json TEXT,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_models_path ON models(path);

            CREATE TABLE IF NOT EXISTS benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL,
                test_version TEXT NOT NULL,
                config_json TEXT NOT NULL,
                started_at REAL NOT NULL,
                finished_at REAL,
                status TEXT NOT NULL,
                result_json TEXT,
                FOREIGN KEY(model_id) REFERENCES models(id)
            );

            CREATE TABLE IF NOT EXISTS ratings (
                model_id TEXT PRIMARY KEY,
                elo REAL NOT NULL DEFAULT 1500.0,
                games INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                draws INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_a TEXT NOT NULL,
                model_b TEXT NOT NULL,
                games INTEGER NOT NULL,
                wins_a INTEGER NOT NULL,
                wins_b INTEGER NOT NULL,
                draws INTEGER NOT NULL,
                time_control_ms INTEGER NOT NULL,
                depth INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                result_json TEXT,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS benchmark_positions (
                benchmark_id INTEGER NOT NULL,
                idx INTEGER NOT NULL,
                fen TEXT NOT NULL,
                category TEXT NOT NULL,
                target_move TEXT,
                teacher_cp REAL,
                model_cp REAL,
                cpl REAL,
                points REAL,
                correct INTEGER,
                top3 INTEGER,
                mate INTEGER,
                PRIMARY KEY(benchmark_id, idx)
            );
            """
        )


def sha256_file(path, chunk=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def checkpoint_info(path):
    import torch

    cp = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    state = cp.get("model_state_dict", cp) if isinstance(cp, dict) else cp
    params = cp.get("params") if isinstance(cp, dict) else None

    if params is None and isinstance(state, dict):
        params = sum(
            int(v.numel())
            for v in state.values()
            if hasattr(v, "numel")
        )

    name = cp.get("name") if isinstance(cp, dict) else None

    if not name:
        name = Path(path).stem

    meta = {}

    if isinstance(cp, dict):
        for key in (
            "epoch",
            "dataset_size",
            "teacher",
            "validation_loss",
            "training",
            "feature_dim",
            "hidden1",
            "hidden2",
            "policy_dim",
        ):
            if key in cp:
                value = cp[key]

                meta[key] = (
                    value.item()
                    if hasattr(value, "item")
                    else value
                )

    st = os.stat(path)

    return {
        "id": os.path.relpath(
            path,
            BASE_DIR,
        ).replace("\\", "/"),
        "path": os.path.abspath(path),
        "name": str(name),
        "params": int(params) if params is not None else None,
        "file_size": int(st.st_size),
        "model_hash": sha256_file(path),
        "metadata": meta,
    }


def discover_models(force: bool = False):
    """Incremental discovery: stat every .pt, torch.load + SHA ONLY the
    NEW or CHANGED files (size/mtime compare). Unchanged rows are served
    straight from SQLite. Missing files are pruned. Returns fresh infos
    for the (re)loaded files only."""
    init_registry()
    # Migration for DBs created before file_mtime existed.
    with _db() as conn:
        try:
            conn.execute("ALTER TABLE models ADD COLUMN file_mtime REAL")
        except Exception:
            pass
        try:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_models_path ON models(path)")
        except Exception:
            pass

    files = []

    for root, _, names in os.walk(MODELS_DIR):
        for name in names:
            if not name.endswith(".pt"):
                continue

            if "int8" in name.lower():
                continue

            files.append(
                os.path.join(root, name)
            )

    found = []
    with _db() as conn:
        existing = {r["id"]: dict(r) for r in conn.execute(
            "SELECT id, path, file_size, file_mtime FROM models")}
        seen_ids = set()
        for path in sorted(set(files)):
            try:
                st = os.stat(path)
            except Exception:
                continue
            info_id = os.path.relpath(path, BASE_DIR).replace("\\", "/")
            seen_ids.add(info_id)
            prev = existing.get(info_id)
            if not force and prev is not None and \
                    prev.get("file_size") == st.st_size and \
                    prev.get("file_mtime") == st.st_mtime:
                continue  # unchanged: serve cached row, no torch.load
            try:
                info = checkpoint_info(path)
            except Exception:
                continue

            conn.execute(
                """
                INSERT OR REPLACE INTO models(
                    id,
                    path,
                    name,
                    params,
                    file_size,
                    file_mtime,
                    model_hash,
                    metadata_json,
                    created_at
                )
                VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    info["id"],
                    info["path"],
                    info["name"],
                    info["params"],
                    info["file_size"],
                    st.st_mtime,
                    info["model_hash"],
                    json.dumps(
                        info["metadata"],
                        ensure_ascii=False,
                    ),
                    time.time(),
                ),
            )

            found.append(info)
        # Prune rows whose checkpoint file no longer exists.
        try:
            for eid, erow in existing.items():
                if eid not in seen_ids:
                    try:
                        if not os.path.isfile(erow.get("path") or ""):
                            conn.execute("DELETE FROM models WHERE id=?",
                                         (eid,))
                    except Exception:
                        continue
        except Exception:
            pass

    return found


def get_models():
    init_registry()
    discover_models()

    with _db() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM models
            ORDER BY COALESCE(params,0), name
            """
        ).fetchall()

    out = []

    for r in rows:
        out.append(
            {
                "id": r["id"],
                "path": r["path"],
                "name": r["name"],
                "params": r["params"],
                "file_size": r["file_size"],
                "model_hash": r["model_hash"],
                "metadata": json.loads(
                    r["metadata_json"] or "{}"
                ),
            }
        )

    return out


def _category(board):
    import chess

    pieces = len(board.piece_map())

    queens = (
        len(board.pieces(chess.QUEEN, chess.WHITE))
        + len(board.pieces(chess.QUEEN, chess.BLACK))
    )

    rooks = (
        len(board.pieces(chess.ROOK, chess.WHITE))
        + len(board.pieces(chess.ROOK, chess.BLACK))
    )

    legal = len(list(board.legal_moves))

    if board.is_check():
        return "tactical"

    if pieces <= 8:
        return "endgame"

    if queens == 0 and rooks <= 2:
        return "endgame"

    if legal <= 12:
        return "critical"

    if pieces >= 26:
        return "opening"

    return "middlegame"


def generate_positions(
    count,
    seed=20260914,
    max_plies=100,
    job_id=None,
    shard_dir=None,
    checkpoint_interval=10000,
    progress_callback=None,
    job_manager=None,
):
    """Idempotent resumable generation.

    Order per batch: generate -> append to shard (flush+fsync) -> update meta
    -> update job checkpoint. Checkpoint therefore always implies durable data.
    On resume, durable prefix is loaded from shards and RNG is fast-forwarded
    deterministically (same seed => same sequence), so only the missing tail
    is generated. Torn tail shards are truncated, never counted.
    """
    import chess

    jm = job_manager or _JM
    sm = ShardManager(job_id or "nogjob", shard_dir)

    seeds = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2nppn2/8/2BPP3/2N2N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/8/2BPP3/2N2N2/PPP2PPP/R2Q1RK1 w kq - 0 1",
    ]

    # --- load durable prefix from shards (REAL data, not checkpoint number)
    verified = sm.get_verified_progress()
    positions = []
    seen = set()
    dup_skipped = 0
    if verified > 0:
        print(f"[dataset] Loading {verified:,} saved positions from shards...",
              flush=True)
        for rec in sm.iter_records(limit=verified):
            try:
                fen = rec["fen"]
                if fen in seen:
                    dup_skipped += 1
                    continue  # tolerate pre-fix duplicate lines in old shards
                cat = rec.get("category") or _category(chess.Board(fen))
                positions.append((fen, cat))
                seen.add(fen)
            except Exception:
                continue
        if dup_skipped:
            print(f"[dataset] Skipped {dup_skipped:,} duplicate lines "
                  f"(old shards).", flush=True)
        # validate: checkpoint vs real data
        if len(positions) != verified:
            print(f"[resume] Checkpoint mismatch detected", flush=True)
            print(f"[resume] Checkpoint: {verified:,}", flush=True)
            print(f"[resume] Verified data: {len(positions):,}", flush=True)
            print(f"[resume] Rolling back to {len(positions):,}", flush=True)
            verified = len(positions)
        # show shard statuses
        try:
            stats = sm.get_dataset_stats()
            print(f"[dataset] shards total={stats['total_shards']} "
                  f"complete={stats['complete_shards']} "
                  f"records={stats['total_records']:,}", flush=True)
        except Exception:
            pass
        print(f"[resume] Found checkpoint", flush=True)
        print(f"[resume] Operation: position_generation", flush=True)
        print(f"[resume] Completed: {len(positions):,} / {count:,}", flush=True)
        print(f"[resume] Remaining: {max(0, count - len(positions)):,}", flush=True)
        print(f"[resume] Resuming...", flush=True)
        if job_id:
            try:
                jm.update_job_status(job_id, None, completed=len(positions),
                                     generation_completed=len(positions))
            except Exception:
                pass
    else:
        for f in seeds:
            if len(positions) >= count:
                break
            positions.append((f, _category(chess.Board(f))))
            seen.add(f)

    # --- RNG continuity on resume ---
    # The persisted RNG state (saved with every checkpoint AFTER the data
    # fsync) is restored when available. Fallback for old jobs without it:
    # seed shifted by the durable count -> a fresh deterministic sequence.
    # Correctness never depends on the RNG: every candidate is checked
    # against `seen`, so duplicates are impossible either way.
    rng = random.Random(seed)
    if len(positions) > len(seeds):
        restored = False
        if job_id:
            try:
                rec = jm.get_last_checkpoint(job_id, "generation")
                rs = (rec.get("checkpoint_data") or {}).get("rng_state") \
                    if rec else None
                if rs:
                    rng.setstate((rs[0], tuple(rs[1]), rs[2]))
                    restored = True
            except Exception:
                restored = False
        if restored:
            print(f"[resume] RNG state restored from checkpoint.", flush=True)
        else:
            rng = random.Random(seed + len(positions) * 7919)
            print(f"[resume] RNG re-seeded deterministically "
                  f"(seed+{len(positions)}).", flush=True)

    generation_start = time.time()
    last_print = 0.0
    last_ckpt_time = time.time()
    last_ckpt_count = len(positions)
    # NOTE: on a fresh start `positions` holds only the in-memory seeds,
    # which are NOT yet on disk (writer start_count must be 0 and seeds
    # must go through the writer, otherwise they are lost on resume).
    _fresh = (verified == 0 and len(positions) <= len(seeds))
    writer = ShardWriter(sm, batch_size=5000,
                         start_count=0 if _fresh else len(positions))
    pending = []  # in-memory tail not yet flushed
    if _fresh and positions:
        for _f, _c in list(positions):
            writer.add({"fen": _f, "category": _c, "seed": seed})
        writer.flush()
        last_ckpt_count = writer.get_current_count()
        last_ckpt_time = time.time()
        if job_id:
            try:
                jm.update_job_status(job_id, None, completed=last_ckpt_count,
                                     generation_completed=last_ckpt_count)
            except Exception:
                pass

    def _persist(force=False):
        nonlocal last_ckpt_time, last_ckpt_count
        writer.flush()
        # mark fully-filled shards COMPLETE (data already fsynced)
        try:
            cur = writer.get_current_count()
            filled = cur // sm.SHARD_SIZE
            for si in range(filled):
                info = sm.get_shard_info(si)
                if info["status"] == "PARTIAL":
                    sm.mark_shard_complete(si)
        except Exception:
            pass
        cur = writer.get_current_count()
        if job_id:
            try:
                try:
                    _rs = rng.getstate()
                    _rs = [_rs[0], list(_rs[1]), _rs[2]]
                except Exception:
                    _rs = None
                jm.update_job_status(job_id, None, completed=cur,
                                     generation_completed=cur)
                jm.save_checkpoint(job_id, "generation",
                                   {"completed": cur, "target": count,
                                    "rng_state": _rs,
                                    "saved_at": time.time()})
            except Exception as e:
                print(f"\n[checkpoint] persist failed: {e}", flush=True)
        last_ckpt_time = time.time()
        last_ckpt_count = cur

    if progress_callback:
        try:
            progress_callback(len(positions))
        except Exception:
            pass

    interrupted = False
    rejects_in_row = 0
    while len(positions) + len(pending) < count:
        if is_shutdown_requested():
            interrupted = True
            break
        if writer.get_current_count() >= count:
            break  # safety cap: durable count already reached target
        board = chess.Board()
        plies = rng.randint(8, max_plies)
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            if board.is_game_over(claim_draw=True):
                break
            checks = [m for m in legal if board.gives_check(m)]
            captures = [m for m in legal if board.is_capture(m)]
            r = rng.random()
            if checks and r < 0.18:
                move = rng.choice(checks)
            elif captures and r < 0.45:
                move = rng.choice(captures)
            else:
                move = rng.choice(legal)
            board.push(move)
            if board.is_game_over(claim_draw=True):
                break
        fen = board.fen()
        if (fen in seen or board.is_game_over(claim_draw=True)
                or not list(board.legal_moves)):
            rejects_in_row += 1
            if rejects_in_row > 5000000:
                raise RuntimeError(
                    "Generation stuck: 5M consecutive rejects. "
                    "Shard/seed state inconsistent — clean shard_dir.")
            continue
        rejects_in_row = 0
        seen.add(fen)
        rec = (fen, _category(board))
        pending.append(rec)
        # write-through to shard BEFORE counting as done (crash-safe order)
        writer.add({"fen": fen, "category": rec[1], "seed": seed})
        total_now = writer.get_current_count()

        now = time.time()
        if now - last_print >= 0.5:
            elapsed = now - generation_start
            speed = (total_now - last_ckpt_count + 0.0) / max(0.001, elapsed) \
                if elapsed > 0 else 0.0
            # overall speed from durable count
            speed_all = total_now / max(0.001, elapsed)
            remaining = max(0, count - total_now)
            eta = remaining / speed_all if speed_all > 0 else None
            age = now - last_ckpt_time
            print(f"\r[evaluate] {total_now:,}/{count:,} "
                  f"({total_now / count * 100:6.2f}%) | {speed_all:,.0f} pos/s | "
                  f"elapsed {_format_time(elapsed)} | ETA {_format_time(eta)} | "
                  f"checkpoint: {last_ckpt_count:,} | last save: {age:.0f} sec ago",
                  end="", flush=True)
            last_print = now
            if progress_callback:
                try:
                    progress_callback(total_now)
                except Exception:
                    pass
        # checkpoint every N positions or M seconds — data already on disk
        if (total_now - last_ckpt_count) >= int(checkpoint_interval or 10000) \
                or (now - last_ckpt_time) >= 10.0:
            _persist()

    # final persist: flush tail, mark last shard state, update job.
    # Order: data (flush+fsync) FIRST, checkpoint SECOND. The checkpoint
    # number is reconciled against the real file length so it can never
    # run ahead of the data on disk.
    writer.flush()
    positions.extend(pending)
    positions = positions[:count]
    try:
        real_total = sm.get_verified_progress()
    except Exception:
        real_total = len(positions)
    cur = min(writer.get_current_count(), real_total, len(positions))
    try:
        if cur >= count:
            # all shards that are full get COMPLETE; final partial tail keeps
            # PARTIAL-with-valid-meta so it is counted on next load
            filled = cur // sm.SHARD_SIZE
            for si in range(filled):
                info = sm.get_shard_info(si)
                if info["status"] == "PARTIAL":
                    sm.mark_shard_complete(si)
        if job_id and not interrupted:
            jm.update_job_status(job_id, None, completed=cur,
                                 generation_completed=cur)
    except Exception:
        pass
    if interrupted and job_id:
        try:
            try:
                _rs = rng.getstate()
                _rs = [_rs[0], list(_rs[1]), _rs[2]]
            except Exception:
                _rs = None
            print(f"\n[shutdown] Graceful stop requested", flush=True)
            print(f"[shutdown] Saving current batch...", flush=True)
            jm.update_job_status(job_id, "INTERRUPTED", completed=cur,
                                 generation_completed=cur,
                                 finished_at=time.time())
            jm.save_checkpoint(job_id, "generation",
                               {"completed": cur, "target": count,
                                "rng_state": _rs,
                                "interrupted": True, "saved_at": time.time()})
            print(f"[shutdown] Saving checkpoint...", flush=True)
            print(f"[shutdown] Checkpoint saved: {cur:,}", flush=True)
            print(f"[shutdown] Safe to exit.", flush=True)
        except Exception:
            pass
    print()
    return positions[:count]


def _uci_stockfish_path():
    env = os.environ.get(
        "STOCKFISH_PATH"
    )

    if env and os.path.isfile(env):
        return env

    for candidate in (
        "stockfish",
        "stockfish.exe",
    ):
        try:
            p = subprocess.run(
                [
                    candidate,
                    "--version",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=2,
            )

            if p.returncode == 0:
                return candidate

        except Exception:
            pass

    return None


class StockfishTeacher:
    def __init__(self, path=None):
        self.path = (
            path
            or _uci_stockfish_path()
        )

        self.proc = None
        self.ok = False

        if self.path:
            try:
                self.proc = subprocess.Popen(
                    [self.path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )

                self._send("uci")
                self._wait(
                    "uciok",
                    timeout=5,
                )

                self._send("isready")
                self._wait(
                    "readyok",
                    timeout=5,
                )

                self.ok = True

            except Exception:
                self.close()

    def _send(self, line):
        self.proc.stdin.write(
            line + "\n"
        )

        self.proc.stdin.flush()

    def _wait(self, token, timeout=5):
        end = time.time() + timeout

        while time.time() < end:
            line = self.proc.stdout.readline()

            if line and token in line:
                return True

        return False

    def analyse(
        self,
        board,
        movetime=250,
        depth=12,
    ):
        if not self.ok:
            return None

        self._send(
            "position fen " + board.fen()
        )

        self._send(
            f"go depth {int(depth)} "
            f"movetime {int(movetime)}"
        )

        best = None
        score = 0.0
        mate = None
        pv = []

        end = (
            time.time()
            + max(
                5.0,
                movetime / 1000.0 + 5.0,
            )
        )

        while time.time() < end:
            line = self.proc.stdout.readline()

            if not line:
                continue

            parts = line.strip().split()

            if parts[:1] == ["info"]:
                if "score" in parts:
                    i = parts.index("score")

                    if i + 2 < len(parts):
                        kind = parts[i + 1]
                        val = parts[i + 2]

                        try:
                            if kind == "mate":
                                score = (
                                    float(val)
                                    * (
                                        1000000.0
                                        / 100.0
                                    )
                                )

                                mate = int(val)

                            else:
                                score = float(val)

                        except Exception:
                            pass

                if "pv" in parts:
                    pv = parts[
                        parts.index("pv") + 1:
                    :]

            if parts[:1] == ["bestmove"]:
                if len(parts) > 1:
                    best = parts[1]

                break

        return {
            "best_move": best,
            "score_cp": score,
            "mate": mate,
            "pv": pv,
        }

    def close(self):
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass

        self.proc = None
        self.ok = False


def _get_device():
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"

    except Exception:
        pass

    return "cpu"


def _gpu_stats():
    try:
        import torch

        if not torch.cuda.is_available():
            return None

        device = torch.cuda.current_device()

        total = (
            torch.cuda.get_device_properties(
                device
            ).total_memory
            / 1024**3
        )

        allocated = (
            torch.cuda.memory_allocated(
                device
            )
            / 1024**3
        )

        reserved = (
            torch.cuda.memory_reserved(
                device
            )
            / 1024**3
        )

        return {
            "name": torch.cuda.get_device_name(
                device
            ),
            "total": total,
            "allocated": allocated,
            "reserved": reserved,
        }

    except Exception:
        return None


def _format_time(seconds):
    if seconds is None:
        return "--:--:--"

    if seconds < 0:
        seconds = 0

    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (
        seconds % 3600
    ) // 60
    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )


class BenchmarkProgress:
    def __init__(self, total):
        self.total = max(
            1,
            int(total),
        )

        self.completed = 0
        self.started = time.time()
        self.last_print = 0.0

    def update(self, completed=None):
        if completed is not None:
            self.completed = min(
                self.total,
                max(
                    0,
                    int(completed),
                ),
            )
        else:
            self.completed += 1

        now = time.time()

        if (
            now - self.last_print < 0.5
            and self.completed < self.total
        ):
            return

        self.last_print = now

        elapsed = now - self.started

        speed = (
            self.completed / elapsed
            if elapsed > 0
            else 0
        )

        remaining = max(
            0,
            self.total - self.completed,
        )

        eta = (
            remaining / speed
            if speed > 0
            else None
        )

        percent = (
            self.completed
            / self.total
            * 100.0
        )

        gpu = _gpu_stats()

        gpu_text = ""

        if gpu:
            gpu_text = (
                f" | VRAM "
                f"{gpu['allocated']:.2f}/"
                f"{gpu['total']:.2f} GB"
            )

        print(
            f"\r[evaluate] "
            f"{self.completed:,}/"
            f"{self.total:,} "
            f"({percent:6.2f}%) "
            f"| {speed:,.1f} pos/s "
            f"| elapsed "
            f"{_format_time(elapsed)} "
            f"| ETA "
            f"{_format_time(eta)}"
            f"{gpu_text}",
            end="",
            flush=True,
        )

    def finish(self):
        self.completed = self.total
        self.update(self.total)
        print()


def _create_model_engine(model_path):
    from engine.uci import UCIEngine

    device = _get_device()

    print(
        f"[evaluate] Model device: {device}",
        flush=True,
    )

    if device == "cuda":
        try:
            import torch

            print(
                f"[evaluate] GPU: "
                f"{torch.cuda.get_device_name(0)}",
                flush=True,
            )

        except Exception:
            pass

    return UCIEngine(
        model_path=model_path,
        device=device,
        hash_size_mb=64,
    )


def _model_move(
    engine,
    board,
    movetime_ms,
):
    from engine.search import SearchLimits

    t0 = time.perf_counter()

    move = None
    score = 0.0
    pv = []

    try:
        move, score, pv = (
            engine.searcher.iterative_deepening(
                board.copy(stack=False),
                SearchLimits(
                    movetime=movetime_ms
                ),
                depth_cap=16,
            )
        )

    finally:
        try:
            engine.searcher.stop()
        except Exception:
            pass

    latency = (
        time.perf_counter() - t0
    ) * 1000.0

    return (
        move,
        float(score),
        pv,
        latency,
    )


def _elo_from_score(score_ratio):
    score_ratio = min(
        0.999999,
        max(
            0.000001,
            float(score_ratio),
        ),
    )

    return 400.0 * math.log10(
        score_ratio
        / (1.0 - score_ratio)
    )


def _elo_error(
    games,
    score_ratio,
    z=1.96,
):
    games = max(
        1,
        int(games),
    )

    p = min(
        0.999999,
        max(
            0.000001,
            float(score_ratio),
        ),
    )

    se = math.sqrt(
        p * (1.0 - p) / games
    )

    return (
        400.0
        / math.log(10.0)
        * se
        * z
    )


def _eval_count_for_benchmark(benchmark_id):
    try:
        with _db() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM benchmark_positions WHERE benchmark_id=?",
                (benchmark_id,),
            ).fetchone()
            return int(row["c"]) if row else 0
    except Exception:
        return 0


def run_position_benchmark(
    model_id,
    config=None,
    teacher_path=None,
    progress_callback=None,
    progress=None,
    callback=None,
    on_progress=None,
):
    import chess
    from engine.checkpoint_manager import GracefulContext, reset_shutdown_flag

    _cb = progress_callback or progress or callback or on_progress

    config = config or BenchmarkConfig()
    reset_shutdown_flag()
    init_registry()

    models = {m["id"]: m for m in get_models()}
    if model_id not in models:
        raise FileNotFoundError(model_id)

    model = models[model_id]
    model_hash = model.get("model_hash", "")

    # normalize teacher path for stable job_id
    _tp = teacher_path or os.environ.get("STOCKFISH_PATH") or ""
    try:
        _tp_norm = os.path.abspath(_tp) if _tp and os.path.isfile(_tp) else (_tp or "")
    except Exception:
        _tp_norm = _tp or ""

    job_config = {
        "model_id": model_id,
        "model_path": model["path"],
        "positions": config.positions,
        "seed": config.seed,
        "teacher_path": _tp_norm,
        "test_version": config.test_version,
        "max_plies": config.max_plies,
        "model_time_ms": config.model_time_ms,
        "teacher_time_ms": config.teacher_time_ms,
        "teacher_depth": config.teacher_depth,
        "batch_commit": config.batch_commit,
    }

    # auto-resume: same config -> same job_id (no timestamp in id)
    job = _JM.create_job(
        operation="evaluate",
        config_dict=job_config,
        model_path=model["path"],
        model_hash=model_hash,
        target=config.positions,
        seed=config.seed,
    )
    job = _JM.get_job(job["job_id"])

    if job["status"] == "COMPLETE":
        print(f"[evaluate] Matching completed job found.", flush=True)
        print(f"[evaluate] Job ID: {job['job_id']}", flush=True)
        print(f"[evaluate] Nothing to resume.", flush=True)
        print(f"[evaluate] Using existing completed dataset/results.", flush=True)
        return _load_completed_benchmark(job)

    if (job["completed"] or 0) > 0 or job["status"] not in ("CREATED",):
        print(f"[resume] Interrupted job detected", flush=True)
        print(f"[resume] Job ID: {job['job_id']}", flush=True)
        print(f"[resume] Progress: {(job['completed'] or 0):,} / "
              f"{(job['target'] or config.positions):,}", flush=True)
        print(f"[resume] Remaining: "
              f"{max(0, (job['target'] or config.positions) - (job['completed'] or 0)):,}",
              flush=True)
        try:
            from datetime import datetime as _dt
            print(f"[resume] Last checkpoint: "
                  f"{_dt.fromtimestamp(job.get('updated_at') or time.time())}",
                  flush=True)
        except Exception:
            pass
        print(f"[resume] Continuing...", flush=True)
        print(f"[evaluate] Existing matching job found", flush=True)
        print(f"[evaluate] Resuming instead of starting over.", flush=True)
    else:
        print(f"[evaluate] Generating {config.positions:,} positions...", flush=True)

    print(f"[evaluate] Job ID: {job['job_id']}", flush=True)
    print(f"[evaluate] Status: {job['status']}", flush=True)

    shard_dir = os.path.join(DATASETS_DIR, "evaluate", job["job_id"])
    _JM.update_job_status(job["job_id"], None, shard_dir=shard_dir)
    job = _JM.get_job(job["job_id"])

    sm = ShardManager(job["job_id"], shard_dir)
    # validate checkpoint vs real data; roll back phantom progress
    verified_progress = sm.get_verified_progress()
    if verified_progress != int(job.get("completed") or 0):
        if int(job.get("completed") or 0) > 0 or verified_progress > 0:
            print(f"[resume] Checkpoint mismatch detected", flush=True)
            print(f"[resume] Checkpoint: {int(job.get('completed') or 0):,}", flush=True)
            print(f"[resume] Verified data: {verified_progress:,}", flush=True)
            print(f"[resume] Rolling back to {verified_progress:,}", flush=True)
            print(f"[resume] Continuing safely.", flush=True)
        _JM.update_job_status(job["job_id"], None, completed=verified_progress,
                              generation_completed=verified_progress)
        job = _JM.get_job(job["job_id"])

    if verified_progress >= config.positions:
        print(f"[evaluate] All positions already generated and verified.", flush=True)
        print(f"[evaluate] GENERATION_COMPLETE", flush=True)
        _JM.update_job_status(job["job_id"], "GENERATION_COMPLETE")
        job = _JM.get_job(job["job_id"])
        positions = _load_all_shards(sm, config.positions)
        return _run_benchmark_with_positions(
            model, positions, config, teacher_path, job, sm,
            progress_callback=_cb,
        )

    if is_shutdown_requested():
        reset_shutdown_flag()
    # graceful SIGINT: persist checkpoint, mark INTERRUPTED, safe to exit
    with GracefulContext(_JM, job["job_id"], "evaluate"):
        try:
            _JM.update_job_status(job["job_id"], "GENERATION_RUNNING")
            positions = generate_positions(
                config.positions,
                config.seed,
                config.max_plies,
                job_id=job["job_id"],
                shard_dir=shard_dir,
                checkpoint_interval=10000,
                progress_callback=_cb,
                job_manager=_JM,
            )
        except KeyboardInterrupt:
            print(f"\n[shutdown] Checkpoint saved: "
                  f"{(_JM.get_job(job['job_id']).get('completed') or 0):,}", flush=True)
            print(f"[shutdown] Safe to exit.", flush=True)
            raise
        except Exception as exc:
            import traceback
            try:
                cur = sm.get_verified_progress()
                _JM.update_job_status(job["job_id"], "FAILED",
                                      completed=cur, error_text=str(exc)[:2000],
                                      finished_at=time.time())
            except Exception:
                pass
            traceback.print_exc()
            raise
        if is_shutdown_requested():
            print(f"[resume] Resuming from "
                  f"{(_JM.get_job(job['job_id']).get('completed') or 0):,} "
                  f"on next launch.", flush=True)
            return {"status": "INTERRUPTED",
                    "job_id": job["job_id"],
                    "completed": _JM.get_job(job["job_id"]).get("completed"),
                    "positions": config.positions}
        if len(positions) < config.positions:
            # interrupted mid-generation (Ctrl+C path inside generate_positions)
            return {"status": "INTERRUPTED", "job_id": job["job_id"],
                    "completed": len(positions), "positions": config.positions}

    _JM.update_job_status(job["job_id"], "GENERATION_COMPLETE")
    job = _JM.get_job(job["job_id"])
    print(f"[evaluate] Generated {len(positions):,} positions.", flush=True)
    print(f"[evaluate] GENERATION_COMPLETE", flush=True)
    print(f"[evaluate] Starting evaluation...", flush=True)
    return _run_benchmark_with_positions(
        model, positions, config, teacher_path, job, sm,
        progress_callback=_cb,
    )
def _load_all_shards(sm, count):
    positions = []
    idx = 0
    while len(positions) < count:
        info = sm.get_shard_info(idx)
        if info["status"] == "MISSING":
            break
        path = info["path"]
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if len(positions) >= count:
                        break
                    try:
                        rec = json.loads(line.strip())
                        positions.append((rec["fen"], rec["category"]))
                    except Exception:
                        pass
        idx += 1
    return positions[:count]


def _load_completed_benchmark(job):
    job_id = job["job_id"]
    shard_dir = os.path.join(DATASETS_DIR, "evaluate", job_id)
    sm = ShardManager(job_id, shard_dir)
    total = sm.get_verified_progress()
    return {
        "benchmark_id": None,
        "model_id": job["model_path"],
        "job_id": job_id,
        "status": "COMPLETE",
        "positions": total,
        "completed": total,
        "result": "Previously completed",
    }


def _aggregate_totals_from_db(benchmark_id, total_to_eval):
    """Rebuild totals from already-persisted rows (crash-safe eval resume)."""
    totals = {"points": 0.0, "correct": 0, "top3": 0, "cpl": [],
              "mates": 0, "mate_total": 0, "latency": [],
              "completed": 0, "skipped": 0}
    try:
        with _db() as conn:
            rows = conn.execute(
                "SELECT points, correct, top3, cpl, mate, model_cp FROM "
                "benchmark_positions WHERE benchmark_id=?", (benchmark_id,)
            ).fetchall()
        for r in rows:
            try:
                totals["points"] += float(r["points"] or 0.0)
                totals["correct"] += int(r["correct"] or 0)
                totals["top3"] += int(r["top3"] or 0)
                if r["cpl"] is not None:
                    totals["cpl"].append(float(r["cpl"]))
                totals["completed"] += 1
                if int(r["mate"] or 0):
                    totals["mates"] += 1
                # mate_total approximated from persisted mate flags is not
                # exact; keep as completed-based lower bound
            except Exception:
                continue
    except Exception:
        pass
    return totals


def _run_benchmark_with_positions(model, positions, config, teacher_path, job, sm,
                                  progress_callback=None):
    import chess
    from engine.checkpoint_manager import GracefulContext

    teacher = StockfishTeacher(teacher_path)
    if not teacher.ok:
        raise RuntimeError("Не найден Stockfish.")

    model_engine = _create_model_engine(model["path"])

    # reuse benchmark_id across resumes: eval results accumulate in the SAME
    # benchmark row instead of a fresh empty one each launch.
    job = _JM.get_job(job["job_id"])
    benchmark_id = job.get("benchmark_id")
    if benchmark_id:
        try:
            with _db() as conn:
                row = conn.execute("SELECT id FROM benchmarks WHERE id=?",
                                   (benchmark_id,)).fetchone()
                if row is None:
                    benchmark_id = None
        except Exception:
            benchmark_id = None
    if not benchmark_id:
        with _db() as conn:
            cur = conn.execute(
                """INSERT INTO benchmarks(
                    model_id, test_version, config_json, started_at, status
                ) VALUES (?,?,?,?,?)""",
                (model["id"], config.test_version, json.dumps(asdict(config)), time.time(), "running"),
            )
            benchmark_id = cur.lastrowid
            conn.commit()
        _JM.update_job_status(job["job_id"], None, benchmark_id=benchmark_id)
        job = _JM.get_job(job["job_id"])
    else:
        print(f"[evaluate] Reusing benchmark #{benchmark_id} "
              f"(eval results preserved).", flush=True)

    total_to_eval = len(positions)
    # eval progress is tracked SEPARATELY from generation: persisted row count
    # for this benchmark_id + job.eval_completed. Never reuse generation's
    # `completed` counter for evaluation offset.
    persisted_eval = _eval_count_for_benchmark(benchmark_id)
    job_eval = int(job.get("eval_completed") or 0)
    start_idx = max(0, min(persisted_eval, job_eval, total_to_eval))
    if persisted_eval != job_eval:
        print(f"[resume] Eval checkpoint mismatch: job={job_eval:,} "
              f"db={persisted_eval:,} -> using {start_idx:,}", flush=True)
        _JM.update_job_status(job["job_id"], None, eval_completed=start_idx)
    totals = _aggregate_totals_from_db(benchmark_id, total_to_eval)
    totals["max_points"] = total_to_eval * SCORING["best"]
    totals["skipped"] = 0
    totals["latency"] = []

    if start_idx > 0:
        print(f"[resume] EVALUATION_RUNNING from {start_idx:,}/{total_to_eval:,} "
              f"(results preserved: {totals['completed']:,})", flush=True)
    _JM.update_job_status(job["job_id"], "EVALUATION_RUNNING")
    job = _JM.get_job(job["job_id"])

    progress = BenchmarkProgress(total_to_eval)
    progress.update(start_idx)
    if progress_callback:
        try:
            progress_callback(start_idx)
        except Exception:
            pass
    started = time.time()
    last_job_sync = time.time()

    print(f"[evaluate] Benchmark started ({total_to_eval} positions)", flush=True)

    interrupted = False
    for idx in range(start_idx, total_to_eval):
        if is_shutdown_requested():
            interrupted = True
            try:
                with _db() as conn:
                    conn.commit()
            except Exception:
                pass
            _JM.update_job_status(job["job_id"], "INTERRUPTED",
                                  eval_completed=idx, finished_at=time.time())
            _JM.save_checkpoint(job["job_id"], "evaluation",
                                {"eval_completed": idx, "target": total_to_eval,
                                 "benchmark_id": benchmark_id,
                                 "saved_at": time.time()})
            print(f"\n[shutdown] Graceful stop requested", flush=True)
            print(f"[shutdown] Saving checkpoint...", flush=True)
            print(f"[shutdown] Checkpoint saved: {idx:,}", flush=True)
            print(f"[shutdown] Safe to exit.", flush=True)
            break

        fen, category = positions[idx]
        try:
            board = chess.Board(fen)
            truth = teacher.analyse(
                board, config.teacher_time_ms, config.teacher_depth,
            )
            if not truth or not truth.get("best_move"):
                totals["skipped"] += 1
                progress.update(idx + 1)
                continue

            target = chess.Move.from_uci(truth["best_move"])
            move, model_cp, pv, latency = _model_move(
                model_engine, board, config.model_time_ms,
            )

            score_points = SCORING["illegal"]
            correct = int(move == target)
            top3 = 0
            cpl = None

            if move in board.legal_moves:
                totals["latency"].append(latency)
                if correct:
                    score_points = SCORING["best"]
                    top3 = 1
                else:
                    child = board.copy(stack=False)
                    child.push(move)
                    recheck = teacher.analyse(
                        child, min(config.teacher_time_ms, 150),
                        max(8, config.teacher_depth - 2),
                    )
                    chosen_cp = -float(recheck.get("score_cp", 0.0)) if recheck else 0.0
                    cpl = max(0.0, float(truth.get("score_cp", 0.0)) - chosen_cp)
                    if cpl <= 10: score_points = SCORING["top5"]
                    elif cpl <= 25:
                        score_points = SCORING["top3"]; top3 = 1
                    elif cpl <= 60: score_points = SCORING["good"]
                    elif cpl <= 120: score_points = SCORING["neutral"]
                    elif cpl <= 250: score_points = SCORING["mistake"]
                    else: score_points = SCORING["blunder"]

            if truth.get("mate") is not None:
                totals["mate_total"] += 1
                if correct: totals["mates"] += 1

            totals["points"] += score_points
            if correct: totals["correct"] += 1
            if top3: totals["top3"] += 1
            if cpl is not None: totals["cpl"].append(cpl)
            totals["completed"] += 1

            with _db() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO benchmark_positions
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (benchmark_id, idx, fen, category, target.uci(),
                     truth.get("score_cp", 0.0), model_cp, cpl,
                     score_points, correct, top3,
                     int(correct and truth.get("mate") is not None)),
                )
                if (idx + 1) % config.batch_commit == 0:
                    conn.commit()

        except Exception as exc:
            totals["skipped"] += 1
            print(f"\n[evaluate] position {idx + 1} error: {exc}", flush=True)
            # persist skip as checkpoint advance so resume does not retry forever
            try:
                with _db() as conn:
                    conn.execute(
                        """INSERT OR REPLACE INTO benchmark_positions
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (benchmark_id, idx, fen, category, "",
                         0.0, 0.0, None, 0.0, 0, 0, 0),
                    )
                    conn.commit()
            except Exception:
                pass

        progress.update(idx + 1)
        if progress_callback:
            try:
                progress_callback(idx + 1)
            except Exception:
                pass
        # persistent eval checkpoint every batch_commit AND every 10s
        now2 = time.time()
        if ((idx + 1) % int(config.batch_commit or 500) == 0
                or (now2 - last_job_sync) >= 10.0):
            last_job_sync = now2
            try:
                with _db() as conn:
                    conn.commit()
            except Exception:
                pass
            try:
                _JM.update_job_status(job["job_id"], None,
                                      eval_completed=idx + 1)
                _JM.save_checkpoint(job["job_id"], "evaluation",
                                    {"eval_completed": idx + 1,
                                     "target": total_to_eval,
                                     "benchmark_id": benchmark_id,
                                     "saved_at": time.time()})
            except Exception as e:
                print(f"\n[checkpoint] persist failed: {e}", flush=True)

    try:
        teacher.close()
    except Exception:
        pass
    try:
        model_engine.searcher.stop()
    except Exception:
        pass

    if interrupted or is_shutdown_requested():
        return {"status": "INTERRUPTED", "job_id": job["job_id"],
                "benchmark_id": benchmark_id,
                "eval_completed": _eval_count_for_benchmark(benchmark_id),
                "positions": total_to_eval}

    elapsed = time.time() - started
    n = max(1, totals["completed"])

    result = {
        "benchmark_id": benchmark_id, "model_id": model["id"],
        "model": model["name"], "parameters": model["params"],
        "test_version": config.test_version,
        "positions": len(positions), "completed": totals["completed"],
        "skipped": totals["skipped"],
        "points": round(totals["points"], 2),
        "max_points": round(totals["max_points"], 2),
        "score_percent": round(totals["points"] / max(1.0, totals["max_points"]) * 100.0, 4),
        "top1_percent": round(totals["correct"] / n * 100.0, 4),
        "top3_percent": round(totals["top3"] / n * 100.0, 4),
        "average_cpl": round(statistics.mean(totals["cpl"]), 3) if totals["cpl"] else None,
        "median_cpl": round(statistics.median(totals["cpl"]), 3) if totals["cpl"] else None,
        "mate_accuracy": round(totals["mates"] / max(1, totals["mate_total"]) * 100.0, 4),
        "p50_latency_ms": round(statistics.median(totals["latency"]), 3) if totals["latency"] else None,
        "p95_latency_ms": round(_percentile(totals["latency"], 0.95), 3) if totals["latency"] else None,
        "positions_per_second": round(len(positions) / max(0.001, elapsed), 2),
        "elapsed_sec": round(elapsed, 2),
        "teacher": "Stockfish", "teacher_path": teacher.path,
        "completed_at": time.time(),
    }

    progress.finish()
    print("\n[evaluate] COMPLETE", flush=True)
    print(f"[evaluate] positions={len(positions):,}", flush=True)
    print(f"[evaluate] completed={totals['completed']:,}", flush=True)
    print(f"[evaluate] speed={result['positions_per_second']:,.2f} pos/s", flush=True)

    with _db() as conn:
        conn.commit()
        conn.execute(
            """UPDATE benchmarks SET finished_at=?, status=?, result_json=? WHERE id=?""",
            (time.time(), "completed", json.dumps(result, ensure_ascii=False), benchmark_id),
        )
        conn.commit()

    report_path = os.path.join(REPORTS_DIR, f"benchmark_{benchmark_id}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    sm.cleanup_partial_shards()
    _JM.mark_complete(job["job_id"])
    return result


def _percentile(values, p):
    if not values:
        return 0.0

    xs = sorted(values)

    idx = min(
        len(xs) - 1,
        max(
            0,
            int(
                round(
                    (len(xs) - 1) * p
                )
            ),
        ),
    )

    return xs[idx]


def _expected_score(r_a, r_b):
    return 1.0 / (
        1.0
        + 10.0 ** (
            (r_b - r_a) / 400.0
        )
    )


def get_ratings():
    init_registry()

    with _db() as conn:
        rows = conn.execute(
            "SELECT * FROM ratings ORDER BY elo DESC"
        ).fetchall()

    return [
        dict(r)
        for r in rows
    ]


def _ensure_rating(conn, model_id):
    row = conn.execute(
        "SELECT * FROM ratings WHERE model_id=?",
        (model_id,),
    ).fetchone()

    if row is None:
        conn.execute(
            """
            INSERT INTO ratings(
                model_id,
                elo,
                games,
                wins,
                draws,
                losses,
                updated_at
            )
            VALUES(?,?,?,?,?,?,?)
            """,
            (
                model_id,
                1500.0,
                0,
                0,
                0,
                0,
                time.time(),
            ),
        )

        return 1500.0, 0

    return (
        float(row["elo"]),
        int(row["games"]),
    )


def update_ratings(
    model_a,
    model_b,
    wins_a,
    wins_b,
    draws,
):
    games = max(
        1,
        wins_a + wins_b + draws,
    )

    with _db() as conn:
        ra, ga = _ensure_rating(
            conn,
            model_a,
        )

        rb, gb = _ensure_rating(
            conn,
            model_b,
        )

        score_a = (
            wins_a + 0.5 * draws
        ) / games

        score_b = 1.0 - score_a

        expected_a = _expected_score(
            ra,
            rb,
        )

        expected_b = (
            1.0 - expected_a
        )

        k_a = (
            32.0
            if ga < 50
            else 16.0
        )

        k_b = (
            32.0
            if gb < 50
            else 16.0
        )

        ra2 = ra + k_a * (
            score_a - expected_a
        )

        rb2 = rb + k_b * (
            score_b - expected_b
        )

        now = time.time()

        conn.execute(
            """
            UPDATE ratings
            SET elo=?,
                games=games+?,
                wins=wins+?,
                draws=draws+?,
                losses=losses+?,
                updated_at=?
            WHERE model_id=?
            """,
            (
                ra2,
                games,
                wins_a,
                draws,
                wins_b,
                now,
                model_a,
            ),
        )

        conn.execute(
            """
            UPDATE ratings
            SET elo=?,
                games=games+?,
                wins=wins+?,
                draws=draws+?,
                losses=losses+?,
                updated_at=?
            WHERE model_id=?
            """,
            (
                rb2,
                games,
                wins_b,
                draws,
                wins_a,
                now,
                model_b,
            ),
        )

        conn.commit()

    return {
        "model_a_elo": round(
            ra2,
            2,
        ),
        "model_b_elo": round(
            rb2,
            2,
        ),
        "elo_diff_a": round(
            ra2 - rb2,
            2,
        ),
    }


def run_model_match(
    model_a_id,
    model_b_id,
    games=100,
    time_control_ms=100,
    depth=8,
    seed=20260914,
):
    import chess

    init_registry()

    models = {
        m["id"]: m
        for m in get_models()
    }

    if (
        model_a_id not in models
        or model_b_id not in models
    ):
        raise FileNotFoundError(
            "Одна из моделей не найдена"
        )

    from engine.uci import UCIEngine
    from engine.search import SearchLimits

    engine_a = UCIEngine(
        model_path=models[model_a_id]["path"],
        device=_get_device(),
        hash_size_mb=32,
    )

    engine_b = UCIEngine(
        model_path=models[model_b_id]["path"],
        device=_get_device(),
        hash_size_mb=32,
    )

    starts = generate_positions(
        max(2, games),
        seed=seed,
        max_plies=60,
    )

    wins_a = 0
    wins_b = 0
    draws = 0

    rows = []

    try:
        for i in range(games):
            base = chess.Board(
                starts[
                    i % len(starts)
                ][0]
            )

            a_white = (
                i % 2 == 0
            )

            board = base.copy(
                stack=True
            )

            max_plies = 180

            from engine.repetition_manager import (
                GameRepetitionTracker,
                benchmark_terminal,
                standard_terminal,
            )
            rep = GameRepetitionTracker()
            for ply in range(max_plies):
                if benchmark_terminal(
                    board
                ) is not None:
                    break

                eng = (
                    engine_a
                    if (
                        board.turn
                        == chess.WHITE
                    )
                    == a_white
                    else engine_b
                )

                (
                    move,
                    score,
                    pv,
                ) = eng.searcher.iterative_deepening(
                    board.copy(
                        stack=False
                    ),
                    SearchLimits(
                        movetime=time_control_ms
                    ),
                    depth_cap=depth,
                )

                if (
                    move is None
                    or move
                    not in board.legal_moves
                ):
                    break

                board.push(move)
                try:
                    rep.observe(board, move, ply=len(board.move_stack))
                except Exception:
                    pass

            _term = benchmark_terminal(
                board
            )
            _std = None
            try:
                _std = standard_terminal(board)
            except Exception:
                _std = None
            _reached_max = board.ply() >= max_plies and _term is None
            if _term == "CHECKMATE":
                result = (
                    "0-1"
                    if board.turn
                    == chess.WHITE
                    else "1-0"
                )
                draw_reason = "CHECKMATE"
                max_length_game = False
            else:
                result = "1/2-1/2"
                if _term in ("STALEMATE", "INSUFFICIENT_MATERIAL",
                             "SEVENTYFIVE_MOVE"):
                    draw_reason = _term
                    max_length_game = False
                elif _reached_max:
                    draw_reason = "MAX_LENGTH"
                    max_length_game = True
                else:
                    draw_reason = "OTHER"
                    max_length_game = False

            if result == "1/2-1/2":
                draws += 1
                winner = None

            elif (
                result == "1-0"
                and a_white
            ) or (
                result == "0-1"
                and not a_white
            ):
                wins_a += 1
                winner = model_a_id

            else:
                wins_b += 1
                winner = model_b_id

            rows.append(
                {
                    "game": i + 1,
                    "result": result,
                    "official_result": result,
                    "diagnostic_result": _term or (
                        "MAX_LENGTH" if max_length_game else "OTHER"),
                    "standard_result": _std or (
                        "MAX_LENGTH" if max_length_game else "OTHER"),
                    "draw_reason": draw_reason,
                    "max_length_game": max_length_game,
                    "repetition": rep.summary(),
                    "a_white": a_white,
                    "winner": winner,
                    "plies": board.ply(),
                }
            )

    finally:
        for e in (
            engine_a,
            engine_b,
        ):
            try:
                e.searcher.stop()
            except Exception:
                pass

    rating = update_ratings(
        model_a_id,
        model_b_id,
        wins_a,
        wins_b,
        draws,
    )

    result = {
        "model_a": model_a_id,
        "model_b": model_b_id,
        "games": games,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "score_a": round(
            (
                wins_a
                + 0.5 * draws
            )
            / max(1, games),
            4,
        ),
        "time_control_ms": time_control_ms,
        "depth": depth,
        "seed": seed,
        "rating": rating,
        "games_detail": rows,
    }

    with _db() as conn:
        conn.execute(
            """
            INSERT INTO matches(
                model_a,
                model_b,
                games,
                wins_a,
                wins_b,
                draws,
                time_control_ms,
                depth,
                seed,
                result_json,
                created_at
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                model_a_id,
                model_b_id,
                games,
                wins_a,
                wins_b,
                draws,
                time_control_ms,
                depth,
                seed,
                json.dumps(
                    result,
                    ensure_ascii=False,
                ),
                time.time(),
            ),
        )

        conn.commit()

    return result


def save_match_result(
    model_a,
    model_b,
    wins_a,
    wins_b,
    draws,
    games,
    time_control,
):
    score_a = (
        wins_a + 0.5 * draws
    ) / max(
        1,
        games,
    )

    return {
        "model_a": model_a,
        "model_b": model_b,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "games": games,
        "score_a": round(
            score_a,
            6,
        ),
        "elo_diff_a": round(
            _elo_from_score(
                score_a
            ),
            2,
        ),
        "elo_error": round(
            _elo_error(
                games,
                score_a,
            ),
            2,
        ),
        "time_control_ms": time_control,
    }


def get_benchmarks(
    model_id=None,
    limit=50,
):
    init_registry()

    with _db() as conn:
        if model_id:
            rows = conn.execute(
                """
                SELECT *
                FROM benchmarks
                WHERE model_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    model_id,
                    int(limit),
                ),
            ).fetchall()

        else:
            rows = conn.execute(
                """
                SELECT *
                FROM benchmarks
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

    out = []

    for r in rows:
        x = dict(r)

        x["config"] = json.loads(
            x.pop("config_json")
        )

        x["result"] = (
            json.loads(
                x.pop("result_json")
            )
            if x.get("result_json")
            else None
        )

        out.append(x)

    return out


def leaderboard():
    init_registry()

    models = {
        m["id"]: m
        for m in get_models()
    }

    latest = {}

    with _db() as conn:
        rating_rows = conn.execute(
            "SELECT * FROM ratings"
        ).fetchall()

        ratings = {
            r["model_id"]: dict(r)
            for r in rating_rows
        }

        rows = conn.execute(
            """
            SELECT model_id,result_json
            FROM benchmarks
            WHERE status='completed'
            ORDER BY id DESC
            """
        ).fetchall()

    for r in rows:
        if r["model_id"] in latest:
            continue

        result = json.loads(
            r["result_json"] or "{}"
        )

        latest[r["model_id"]] = result

    items = []

    for mid, model in models.items():
        res = latest.get(
            mid,
            {},
        )

        rating = ratings.get(
            mid,
            {},
        )

        items.append(
            {
                "id": mid,
                "name": model["name"],
                "params": model["params"],
                "elo": rating.get("elo"),
                "elo_error": res.get(
                    "elo_error"
                ),
                "rating_games": rating.get(
                    "games",
                    0,
                ),
                "score_percent": res.get(
                    "score_percent"
                ),
                "top1_percent": res.get(
                    "top1_percent"
                ),
                "top3_percent": res.get(
                    "top3_percent"
                ),
                "average_cpl": res.get(
                    "average_cpl"
                ),
                "mate_accuracy": res.get(
                    "mate_accuracy"
                ),
                "p50_latency_ms": res.get(
                    "p50_latency_ms"
                ),
                "p95_latency_ms": res.get(
                    "p95_latency_ms"
                ),
                "benchmarked": bool(res),
            }
        )

    items.sort(
        key=lambda x: (
            x["elo"] is None,
            -(x["elo"] or -10**9),
        )
    )

    for i, item in enumerate(
        items,
        1,
    ):
        item["rank"] = i

    return items


def model_detail(model_id):
    models = {
        m["id"]: m
        for m in get_models()
    }

    model = models.get(
        model_id
    )

    if not model:
        return None

    return {
        "model": model,
        "benchmarks": get_benchmarks(
            model_id,
            limit=100,
        ),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--discover",
        action="store_true",
    )

    parser.add_argument(
        "--model",
        default="",
    )

    parser.add_argument(
        "--positions",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--teacher",
        default=None,
    )

    args = parser.parse_args()

    init_registry()

    if args.discover:
        print(
            json.dumps(
                get_models(),
                ensure_ascii=False,
                indent=2,
            )
        )

    if args.model:
        cfg = BenchmarkConfig(
            positions=args.positions
        )

        print(
            json.dumps(
                run_position_benchmark(
                    args.model,
                    cfg,
                    args.teacher,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )