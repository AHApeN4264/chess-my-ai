"""Single global thinking deadline for the whole V8 pipeline (P0-2).

Problem: ``movetime=900ms`` was NOT a global limit — base search consumed it,
then the V8 deep stage added ``budget*0.5`` on top, then a guard re-search
could add more (1.0–1.4+ s total).

Fix: ONE absolute deadline object created at pipeline entry
(:func:`engine.move_guard.guarded_iterative_deepening`). Every stage —
base search, V8 deep re-rank, guard re-searches — receives the SAME object
and must stop when it expires. No stage may add budget on top of elapsed
time. No sleep() is ever used for "thinking".
"""

from __future__ import annotations

import time


class Deadline:
    """Absolute perf_counter-based deadline shared by all V8 stages."""

    __slots__ = ("t_start", "budget_s", "t_end")

    def __init__(self, budget_s: float):
        self.t_start = time.perf_counter()
        self.budget_s = max(0.05, float(budget_s))
        self.t_end = self.t_start + self.budget_s

    @classmethod
    def from_movetime_ms(cls, movetime_ms, default_s: float = 0.9) -> "Deadline":
        try:
            budget = float(movetime_ms) / 1000.0 if movetime_ms else default_s
        except (TypeError, ValueError):
            budget = default_s
        return cls(max(0.05, budget))

    def elapsed(self) -> float:
        return time.perf_counter() - self.t_start

    def remaining(self) -> float:
        return max(0.0, self.t_end - time.perf_counter())

    def remaining_ms(self) -> float:
        return self.remaining() * 1000.0

    def expired(self) -> bool:
        return time.perf_counter() >= self.t_end

    def time_up(self, safety_margin_s: float = 0.0) -> bool:
        """True when less than safety_margin_s is left (for graceful exit)."""
        return self.remaining() <= safety_margin_s

    def elapsed_ms(self) -> float:
        return self.elapsed() * 1000.0
