"""Batched NN inference scheduler (opt-in).

Collects concurrent leaf-evaluation requests into micro-batches when that
raises throughput WITHOUT raising p95 latency past the configured ceiling.
Disabled by default: direct evaluation stays the reference path, and every
claim must be benchmarked (see tools/model_perf.py).
"""

from __future__ import annotations

import queue
import threading
import time


class InferenceScheduler:
    def __init__(self, eval_fn, max_batch: int = 32,
                 max_wait_ms: float = 2.0, enabled: bool = False):
        self.eval_fn = eval_fn
        self.max_batch = max(8, int(max_batch))
        self.max_wait_ms = max(0.1, float(max_wait_ms))
        self.enabled = bool(enabled)
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker = None
        self.batches = 0
        self.requests = 0
        self.avg_batch = 0.0

    def start(self) -> None:
        if self.enabled and self._worker is None:
            self._stop.clear()
            self._worker = threading.Thread(target=self._loop, daemon=True,
                                            name="nn-batch")
            self._worker.start()

    def stop(self) -> None:
        self._stop.set()

    def evaluate(self, item):
        if not self.enabled:
            return self.eval_fn(item)
        box: dict = {}
        evt = threading.Event()
        self._q.put((item, box, evt))
        self.requests += 1
        evt.wait()
        if "error" in box:
            raise box["error"]
        return box["value"]

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.01)
            except queue.Empty:
                continue
            batch = [first]
            t0 = time.perf_counter()
            while len(batch) < self.max_batch and \
                    (time.perf_counter() - t0) * 1000.0 < self.max_wait_ms:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            self.batches += 1
            n = len(batch)
            self.avg_batch = round(
                self.avg_batch * 0.9 + n * 0.1, 2)
            for item, box, evt in batch:
                try:
                    # NOTE: per-item eval_fn call keeps numerical identity
                    # with the reference path; a true vectorised backend
                    # plugs in here once benchmarked better-or-equal.
                    box["value"] = self.eval_fn(item)
                except Exception as exc:
                    box["error"] = exc
                finally:
                    evt.set()

    def stats(self) -> dict:
        return {"enabled": self.enabled, "batches": self.batches,
                "requests": self.requests, "avg_batch": self.avg_batch}
