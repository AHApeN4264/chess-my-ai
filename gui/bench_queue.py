"""Background benchmark queue (§58-62): NEW MODEL -> QUICK -> VAL -> PERF.

Started once from gui.web_server.run_web_gui(). Discovers checkpoints,
registers them as QUEUED in training/model_metrics.py, then benches them
one by one with tools/benchmark_all_models.bench_one (quick subset first
so the table fills fast). Publishes model_metrics_updated events the
frontend consumes via SSE — no F5 needed.
"""

from __future__ import annotations

import os
import threading
import time

_started = False
_lock = threading.Lock()
_version = 0
_version_cond = threading.Condition(_lock)

# Interactive searches (web analysis) pause the bench queue: benchmarking
# steals CPU and makes the user's move look sluggish ("иногда долго").
_active_search_lock = threading.Lock()
_active_search_count = 0


def set_active_search_count(n: int) -> None:
    global _active_search_count
    with _active_search_lock:
        _active_search_count = int(n)


def active_search_count() -> int:
    with _active_search_lock:
        return _active_search_count


def _bench_paused() -> bool:
    return active_search_count() > 0


def bump():
    global _version
    with _lock:
        _version += 1
        _version_cond.notify_all()


def current_version() -> int:
    with _lock:
        return _version


def _wire_metrics_notifications():
    try:
        from training import model_metrics as MM
        MM.subscribe(lambda _key: bump())
    except Exception:
        pass


def _one_pass(quick_only_first: bool = True) -> None:
    try:
        from training import model_metrics as MM
        from tools.benchmark_all_models import bench_one, discover
    except Exception as exc:
        print(f"[bench-queue] import failed: {exc}")
        return
    try:
        targets = discover()
    except Exception as exc:
        print(f"[bench-queue] discovery failed: {exc}")
        return
    # Quick pass first (params/size/load fill instantly), then full bench.
    core = ("params", "val_loss", "moves", "avg_ms", "avg_depth", "nps")
    pending = []
    for p in targets:
        try:
            r = MM.get_for_path(p) or {}
            if r.get("bench_status") in ("QUEUED", "BENCHMARKING") or any(
                    r.get(c) is None for c in core):
                pending.append(p)
        except Exception:
            pending.append(p)
    if not pending:
        return
    if quick_only_first:
        for p in pending:
            try:
                MM.ensure_model(p)
                while _bench_paused():
                    time.sleep(1.0)
                bench_one(p, quick_only=True)
            except Exception as exc:
                try:
                    MM.mark_error(p, f"quick: {exc}")
                except Exception:
                    pass
        bump()
    for p in pending:
        try:
            r = MM.get_for_path(p) or {}
            if r.get("bench_status") == "READY" and all(
                    r.get(c) is not None for c in core):
                continue
            while _bench_paused():
                time.sleep(1.0)
            bench_one(p, quick_only=False)
        except Exception as exc:
            try:
                from training import model_metrics as MM2
                MM2.mark_error(p, f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        bump()
        time.sleep(1.0)


def _lower_current_thread_priority() -> None:
    try:
        import ctypes as _ct
        _THREAD_PRIORITY_BELOW_NORMAL = -1
        _ct.windll.kernel32.SetThreadPriority(_ct.windll.kernel32.GetCurrentThread(), _THREAD_PRIORITY_BELOW_NORMAL)
    except Exception:
        try:
            import os as _os
            if hasattr(_os, "nice"):
                _os.nice(10)
        except Exception:
            pass


def _loop(poll_s: float = 30.0) -> None:
    _lower_current_thread_priority()
    _wire_metrics_notifications()
    time.sleep(120.0)
    try:
        _one_pass(quick_only_first=True)
    except Exception as exc:
        print(f"[bench-queue] initial pass failed: {exc}")
    while True:
        try:
            time.sleep(poll_s)
            # Re-discover: new checkpoints auto-enter the queue.
            # While an interactive search runs, benching waits: user's
            # move latency wins over the background metrics table.
            while _bench_paused():
                time.sleep(1.0)
            _one_pass(quick_only_first=True)
        except Exception as exc:
            print(f"[bench-queue] pass failed: {exc}")


def start_background_bench_queue(poll_s: float = 30.0) -> bool:
    global _started
    with _lock:
        if _started:
            return False
        _started = True
    _wire_metrics_notifications()
    t = threading.Thread(target=_loop, kwargs={"poll_s": poll_s},
                         daemon=True, name="bench-queue")
    t.start()
    print("[bench-queue] started "
          "(NEW MODEL -> QUICK BENCH -> VAL BENCH -> PERF BENCH)")
    return True
