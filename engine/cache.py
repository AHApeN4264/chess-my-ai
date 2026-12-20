"""Eval/feature cache with Zobrist-keyed entries and real hit statistics.

Shared by the Reasoning Engine V2 context so position understanding,
agents and opponent modelling never evaluate the same position twice.
Thread-safe for parallel council use.
"""

from __future__ import annotations

import threading
from collections import OrderedDict


class EvalCache:
    def __init__(self, max_entries: int = 65536):
        self.max_entries = max(1, int(max_entries))
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def key(board) -> str:
        try:
            return f"{board.transposition_key()}:{board.turn}"
        except Exception:
            try:
                return board.fen()
            except Exception:
                return str(id(board))

    def get(self, board):
        k = self.key(board)
        with self._lock:
            if k in self._data:
                self.hits += 1
                self._data.move_to_end(k)
                return self._data[k]
            self.misses += 1
            return None

    def put(self, board, value) -> None:
        k = self.key(board)
        with self._lock:
            if k in self._data:
                self._data.move_to_end(k)
                self._data[k] = value
                return
            if len(self._data) >= self.max_entries:
                self._data.popitem(last=False)
                self.evictions += 1
            self._data[k] = value

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {"hits": self.hits, "misses": self.misses,
                    "evictions": self.evictions,
                    "entries": len(self._data),
                    "hit_rate": round(self.hits / total, 4)
                    if total else 0.0}

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = self.misses = self.evictions = 0
