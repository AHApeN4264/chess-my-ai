"""Central model-metrics store (§75-78): ONE place for all per-model stats.

Every other writer (quick bench, val backfill, perf bench, match
telemetry) merges into data/model_metrics.json keyed by model SHA
(fallback: filename). Missing metrics are explicit states — never silent:

    QUEUED        — discovered, waiting for a benchmark worker
    BENCHMARKING  — a worker is measuring right now
    ERROR         — last attempt failed (error + log kept)
    value         — measured number

Frontend rule: show QUEUED/BENCHMARKING/ERROR instead of "—".
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time

try:
    from config import DATA_DIR, MODELS_DIR
except Exception:
    _BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(_BASE, "data")
    MODELS_DIR = os.path.join(_BASE, "models")

STORE_PATH = os.path.join(DATA_DIR, "model_metrics.json")

QUEUED = "QUEUED"
BENCHMARKING = "BENCHMARKING"
ERROR = "ERROR"

# §76 record fields. None = not measured yet (rendered as QUEUED/...).
FIELDS = ("model_sha", "version", "attempt", "filename", "path",
          "params", "params_source", "val_loss", "val_loss_type",
          "training_positions", "processed_positions", "epochs", "steps",
          "gpu_hours", "games", "moves", "avg_ms", "last_ms", "p50_ms",
          "p95_ms", "avg_depth", "max_depth", "nps", "nn_pos_per_sec",
          "flops_forward", "flops_per_move", "file_size", "file_size_mb",
          "estimated_flops_per_forward", "estimated_flops_per_training_sample",
          "estimated_total_training_flops",
          "vram_mb", "quality_per_billion_flops", "status", "bench_status",
          "bench_error", "updated_at", "hardware", "benchmark_version")

_lock = threading.RLock()
_subscribers: list = []

# In-process store cache: avoids re-reading the JSON on every request.
# Invalidated by STORE_PATH mtime/size change or any _save().
_cache: dict = {"store": None, "mtime": None, "size": None,
                "revision": 0}


def _load_cached() -> tuple[dict, int]:
    """(store_copy, revision). Revision bumps on every mutation."""
    try:
        st = os.stat(STORE_PATH)
        key = (st.st_mtime_ns, st.st_size)
    except Exception:
        key = None
    with _lock:
        if key is not None and _cache["store"] is not None and \
                (_cache["mtime"], _cache["size"]) == key:
            return dict(_cache["store"]), _cache["revision"]
    store = _load()
    with _lock:
        _cache["store"] = dict(store)
        _cache["mtime"], _cache["size"] = key if key else (None, None)
        return dict(store), _cache["revision"]


def metrics_revision() -> int:
    """Monotonic revision for SSE/ETag (§30, §43)."""
    _load_cached()
    with _lock:
        return _cache["revision"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load() -> dict:
    if os.path.isfile(STORE_PATH):
        try:
            with open(STORE_PATH, encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, dict):
                    d.setdefault("models", {})
                    return d
        except Exception:
            pass
    return {"models": {}, "updated_at": None}


def _save(store: dict) -> None:
    store["updated_at"] = time.time()
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    tmp = STORE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    os.replace(tmp, STORE_PATH)
    with _lock:
        _cache["store"] = dict(store)
        try:
            st = os.stat(STORE_PATH)
            _cache["mtime"] = st.st_mtime_ns
            _cache["size"] = st.st_size
        except Exception:
            _cache["mtime"] = _cache["size"] = None
        _cache["revision"] += 1


def _notify(key: str) -> None:
    for cb in list(_subscribers):
        try:
            cb(key)
        except Exception:
            pass


def subscribe(cb) -> None:
    _subscribers.append(cb)


def _key_for(path: str, sha: str | None = None) -> str:
    if sha:
        return f"sha:{sha[:16]}"
    return f"file:{os.path.basename(path)}"


def _stat(path: str) -> tuple | None:
    try:
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns)
    except Exception:
        return None


def _find_by_stat(store: dict, path: str,
                  size: int, mtime_ns: int) -> tuple[str | None, dict | None]:
    """Match record by filename + cached size/mtime (no SHA read)."""
    base = os.path.basename(path)
    for key, rec in store.get("models", {}).items():
        if rec.get("filename") == base and \
                rec.get("file_size") == size and \
                rec.get("file_mtime_ns") == mtime_ns:
            return key, rec
    return None, None


def ensure_model(path: str, version: str | None = None,
                 status: str = QUEUED) -> dict:
    """Register a discovered checkpoint as QUEUED (idempotent).

    Fast path: if a record with same filename + size + mtime exists,
    return it WITHOUT re-hashing the file. SHA is computed only for
    genuinely new/changed checkpoints."""
    fst = _stat(path)
    with _lock:
        store = _load()
        if fst is not None:
            _k, rec = _find_by_stat(store, path, fst[0], fst[1])
            if rec is not None:
                return dict(rec)
    try:
        sha = sha256_file(path)
    except Exception:
        sha = None
    key = _key_for(path, sha)
    with _lock:
        store = _load()
        rec = store["models"].get(key)
        if rec is None:
            rec = {k: None for k in FIELDS}
            rec.update({
                "model_sha": sha,
                "version": version,
                "filename": os.path.basename(path),
                "path": os.path.abspath(path),
                "file_size": fst[0] if fst else None,
                "file_size_mb": round(fst[0] / (1 << 20), 2) if fst else None,
                "file_mtime_ns": fst[1] if fst else None,
                "bench_status": QUEUED,
                "status": status,
                "updated_at": time.time(),
            })
            store["models"][key] = rec
            _save(store)
            _notify(key)
        elif fst is not None and rec.get("file_mtime_ns") != fst[1]:
            # Self-healing: backfill stat signature so the NEXT request
            # hits the stat fast-path and never re-hashes this file.
            rec["file_size"] = fst[0]
            rec["file_size_mb"] = round(fst[0] / (1 << 20), 2)
            rec["file_mtime_ns"] = fst[1]
            store["models"][key] = rec
            _save(store)
        return dict(rec)


def mark_benchmarking(path: str) -> dict:
    return update_metrics(path, {"bench_status": BENCHMARKING,
                                 "bench_error": None})


def mark_error(path: str, error: str) -> dict:
    return update_metrics(path, {"bench_status": ERROR,
                                 "bench_error": str(error)[:2000]})


def update_metrics(path: str, patch: dict) -> dict:
    fst = _stat(path)
    with _lock:
        store = _load()
        rec = None
        if fst is not None:
            _k, rec = _find_by_stat(store, path, fst[0], fst[1])
    sha = None
    if rec is None:
        try:
            sha = sha256_file(path)
        except Exception:
            sha = None
    key = _key_for(path, sha) if rec is None else _k
    with _lock:
        store = _load()
        rec = store["models"].get(key)
        if rec is None:
            rec = {k: None for k in FIELDS}
            rec.update({"model_sha": sha,
                        "filename": os.path.basename(path),
                        "path": os.path.abspath(path),
                        "file_size": fst[0] if fst else None,
                        "file_size_mb": round(fst[0] / (1 << 20), 2)
                        if fst else None,
                        "file_mtime_ns": fst[1] if fst else None})
        for k, v in patch.items():
            if k in FIELDS or k in ("bench_status", "bench_error"):
                rec[k] = v
        rec["updated_at"] = time.time()
        # Any real value clears the pending flag for that column only;
        # overall flag clears when core columns are filled.
        core = ("params", "val_loss", "moves", "avg_ms", "avg_depth", "nps")
        if all(rec.get(c) not in (None, QUEUED, BENCHMARKING, ERROR)
               for c in core):
            rec["bench_status"] = "READY"
        elif rec.get("bench_status") not in (QUEUED, BENCHMARKING, ERROR,
                                             "READY"):
            rec["bench_status"] = rec.get("bench_status")
        store["models"][key] = rec
        _save(store)
        _notify(key)
        return dict(rec)


def get_all() -> dict:
    store, _rev = _load_cached()
    return store


def get_for_path(path: str) -> dict | None:
    fst = _stat(path)
    store, _rev = _load_cached()
    if fst is not None:
        _k, rec = _find_by_stat(store, path, fst[0], fst[1])
        if rec is not None:
            return dict(rec)
    try:
        sha = sha256_file(path)
    except Exception:
        sha = None
    key = _key_for(path, sha)
    rec = store["models"].get(key)
    if rec is None:
        # fallback: match by filename
        base = os.path.basename(path)
        for r in store["models"].values():
            if r.get("filename") == base:
                return dict(r)
        return None
    return dict(rec)


def discover_models(models_dir: str | None = None,
                   full: bool = False) -> list[str]:
    """Incremental discovery: stat-only scan; ensure_model() hashes ONLY
    new/changed files. QUEUED records whose file vanished are pruned;
    measured records are kept (history is cheap). full=True forces
    re-validation of every file (developer action, not per-request)."""
    import glob as _g
    md = models_dir or MODELS_DIR
    outs = []
    store, _rev = _load_cached()
    live = set()
    for p in sorted(_g.glob(os.path.join(md, "*.pt"))):
        try:
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                live.add(os.path.basename(p))
                fst = _stat(p)
                if not full and fst is not None:
                    _k, rec = _find_by_stat(store, p, fst[0], fst[1])
                    if rec is not None:
                        outs.append(p)
                        continue
                outs.append(p)
                ensure_model(p)
        except Exception:
            continue
    # Prune QUEUED-only ghosts (never measured, file gone).
    with _lock:
        store = _load()
        drop = [k for k, r in store.get("models", {}).items()
                if r.get("filename") not in live and
                r.get("bench_status") == QUEUED and
                r.get("params") is None]
        for k in drop:
            store["models"].pop(k, None)
        if drop:
            _save(store)
    return outs


def coverage_report() -> dict:
    """BEFORE/AFTER style report: how many models still lack core metrics."""
    store = get_all()["models"]
    core = ("params", "val_loss", "moves", "avg_ms", "avg_depth", "nps")
    empty = filled = 0
    missing_cols: dict[str, int] = {c: 0 for c in core}
    for rec in store.values():
        miss = [c for c in core if rec.get(c) is None]
        if miss:
            empty += 1
            for c in miss:
                missing_cols[c] += 1
        else:
            filled += 1
    return {"total": len(store), "filled": filled, "pending": empty,
            "missing_by_column": missing_cols}
