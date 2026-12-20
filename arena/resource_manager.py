"""Arena resource manager (P0-12/13): truly parallel games, safe inference.

Architecture split (no uncontrolled concurrent GPU/CPU searches):

    game workers (ThreadPoolExecutor, N = Workers setting)
        |
        v
    InferenceGate (semaphore, M << N on GPU boxes)
        |
        v
    per-game Searcher clone  +  shared read-only evaluator
        |
        v
    batched leaf NN eval (engine.fast_evaluate.evaluate_batch)

Isolation guarantees:
- every game owns its Board + move history + Searcher (TT, killer/history
  tables, eval cache, stats, stop flag, deadline). Nothing mutable is
  shared between games;
- the ONLY shared object is the loaded evaluator (numpy weight arrays +
  compiled numba kernels), which is strictly read-only during inference
  (numba kernels run nogil on caller-owned buffers);
- the gate bounds how many searches execute NN code at once so models
  never thrash each other (spec: no reckless concurrent GPU inference).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor


def default_inference_concurrency() -> int:
    """Sane default: 1 stream on CUDA boxes (transformer GPU inference must
    not be fanned out recklessly), generous on CPU boxes where the local
    NNUE forward pass is nogil numba on read-only weights and scales with
    workers."""
    try:
        import torch

        if torch.cuda.is_available():
            return 1
    except Exception:
        pass
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu))


def default_inference_concurrency_for(adapter_a=None, adapter_b=None,
                                      num_workers: int = 4) -> int:
    """Per-match default (spec §16-17): local NNUE games share ONE loaded
    evaluator (read-only) and scale with the worker pool — the gate must NOT
    serialize them. GPU transformer / Ollama inference stays narrow."""
    try:
        provs = {getattr(adapter_a, "provider", ""),
                 getattr(adapter_b, "provider", "")}
    except Exception:
        provs = set()
    if provs and provs <= {"local_nn"}:
        return max(1, int(num_workers))
    if "huggingface" in provs:
        return 1
    if "ollama" in provs:
        return max(1, min(2, int(num_workers)))
    return default_inference_concurrency()


class InferenceGate:
    """Semaphore gate around model inference (P0-12)."""

    def __init__(self, max_concurrent: int | None = None):
        self.max_concurrent = max(
            1, int(max_concurrent if max_concurrent is not None
                   else default_inference_concurrency()))
        self._sem = threading.BoundedSemaphore(self.max_concurrent)
        self._lock = threading.Lock()
        self.in_use = 0
        self.max_seen = 0

    def acquire(self):
        self._sem.acquire()
        with self._lock:
            self.in_use += 1
            self.max_seen = max(self.max_seen, self.in_use)

    def release(self):
        with self._lock:
            self.in_use = max(0, self.in_use - 1)
        try:
            self._sem.release()
        except Exception:
            pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False

    def stats(self) -> dict:
        return {"max_concurrent": self.max_concurrent,
                "in_use": self.in_use, "max_seen": self.max_seen}


class ResourceManager:
    """Owns the game-worker pool and the inference gate (P0-12)."""

    def __init__(self, game_workers: int = 4,
                 inference_concurrency: int | None = None):
        self.game_workers = max(1, int(game_workers))
        self.gate = InferenceGate(inference_concurrency)
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()

    def pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=self.game_workers,
                    thread_name_prefix="arena-game")
            return self._pool

    def shutdown(self, wait: bool = False):
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            try:
                pool.shutdown(wait=wait, cancel_futures=True)
            except Exception:
                try:
                    pool.shutdown(wait=wait)
                except Exception:
                    pass

    def stats(self) -> dict:
        return {"game_workers": self.game_workers,
                "inference": self.gate.stats()}
