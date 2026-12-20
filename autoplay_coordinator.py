"""Autoplay SearchCoordinator — ONE confirmed revision, ONE active search.

Key: (game_id, confirmed_revision, side_to_move).
States: IDLE -> THINK_REQUESTED -> THINKING -> MOVE_READY -> EXECUTING ->
VERIFYING -> WAIT_OPPONENT. A THINKING -> THINKING transition without a
confirmed position change is a state-machine error (counted, logged, and
the duplicate is refused). A finished MOVE_READY is reused, never recomputed.

Every SearchResult carries game_id / search_id / searched_revision /
position_hash / model_hash. Before use: current_revision ==
searched_revision, else DISCARD_STALE_RESULT (never reaches ActionWorker).
"""

from __future__ import annotations

import hashlib
import threading
import time

IDLE = "IDLE"
THINK_REQUESTED = "THINK_REQUESTED"
THINKING = "THINKING"
MOVE_READY = "MOVE_READY"
EXECUTING = "EXECUTING"
VERIFYING = "VERIFYING"
WAIT_OPPONENT = "WAIT_OPPONENT"


class StateMachineError(RuntimeError):
    pass


class SearchCoordinator:
    def __init__(self, game_id: str, log=None):
        self.game_id = str(game_id)
        self.log = log or (lambda m: None)
        self._lock = threading.RLock()
        self.state = IDLE
        self.search_seq = 0
        self.action_seq = 0
        self.active_key = None       # (rev, side) of running/finished search
        self.active_search_id = None
        self.ready = {}              # (rev, side) -> SearchResult
        self.counters = {"think_requested": 0, "think_started": 0,
                         "duplicate_think_refused": 0, "move_ready": 0,
                         "stale_discarded": 0, "executed": 0,
                         "state_errors": 0}

    # -- context ---------------------------------------------------------

    def ctx(self, search_id=None, action_id=None) -> str:
        rev = self.active_key[0] if self.active_key else "?"
        parts = [f"game={self.game_id}", f"rev={rev}"]
        if search_id is not None:
            parts.append(f"search={search_id}")
        if action_id is not None:
            parts.append(f"action={action_id}")
        return "[" + " ".join(parts) + "]"

    # -- API ---------------------------------------------------------------

    def request(self, confirmed_revision: int, side: str):
        """Ask for a move. Returns (status, payload).

        status 'run'     -> caller must run ONE search, then finish().
        status 'wait'     -> a search for this key is already running.
        status 'ready'    -> cached MOVE_READY, reuse it (no recompute).
        status 'stale'    -> key belongs to an old revision; discard caller.
        """
        key = (int(confirmed_revision), str(side))
        with self._lock:
            if self.active_key is not None and key != self.active_key \
                    and self.state in (THINKING, THINK_REQUESTED):
                # A newer confirmed revision supersedes the running search;
                # the runner must cancel it (stale result can never execute).
                pass
            if key in self.ready:
                return "ready", self.ready[key]
            if self.state in (THINKING, THINK_REQUESTED) \
                    and self.active_key == key:
                self.counters["duplicate_think_refused"] += 1
                self.log(f"[coordinator]{self.ctx(self.active_search_id)} "
                         f"DUPLICATE_THINK refused (state={self.state})")
                return "wait", None
            if self.state in (THINKING, THINK_REQUESTED) \
                    and self.active_key != key:
                # Previous key abandoned without a confirmed change on our
                # side is a state-machine error; count it, do not stack.
                self.counters["state_errors"] += 1
                self.log(f"[coordinator]{self.ctx()} STATE_ERROR "
                         f"THINKING->THINKING without position change "
                         f"({self.active_key} -> {key})")
                return "wait", None
            self.search_seq += 1
            self.active_key = key
            self.active_search_id = self.search_seq
            self.state = THINK_REQUESTED
            self.counters["think_requested"] += 1
            return "run", self.active_search_id

    def started(self, search_id: int) -> None:
        with self._lock:
            if search_id == self.active_search_id \
                    and self.state == THINK_REQUESTED:
                self.state = THINKING
                self.counters["think_started"] += 1

    def fail(self, search_id: int) -> None:
        """Search crashed/timed-out with no result: release the key so a
        later request may retry (bounded by the caller's retry budget)."""
        with self._lock:
            if search_id == self.active_search_id:
                self.active_key = None
                self.active_search_id = None
                self.state = IDLE
                self.counters["search_failed"] = \
                    self.counters.get("search_failed", 0) + 1

    def finish(self, search_id: int, result: dict) -> bool:
        """Store MOVE_READY. Returns False if the result is stale."""
        with self._lock:
            if search_id != self.active_search_id:
                self.counters["stale_discarded"] += 1
                return False
            result = dict(result or {})
            result.setdefault("game_id", self.game_id)
            result.setdefault("search_id", search_id)
            key = self.active_key
            result.setdefault("searched_revision", key[0] if key else None)
            self.ready[key] = result
            self.state = MOVE_READY
            self.counters["move_ready"] += 1
            return True

    def take_for_execute(self, confirmed_revision: int, side: str):
        """ActionWorker entry: returns cached result or None (with reason)."""
        key = (int(confirmed_revision), str(side))
        with self._lock:
            res = self.ready.get(key)
            if res is None:
                return None, "no-move-ready"
            if res.get("searched_revision") != int(confirmed_revision):
                self.counters["stale_discarded"] += 1
                self.ready.pop(key, None)
                return None, "DISCARD_STALE_RESULT"
            self.action_seq += 1
            res["action_id"] = self.action_seq
            self.state = EXECUTING
            self.counters["executed"] += 1
            return res, "ok"

    def executed_ok(self) -> None:
        with self._lock:
            self.ready.pop(self.active_key, None)
            self.active_key = None
            self.active_search_id = None
            self.state = WAIT_OPPONENT

    def reset_for_new_position(self) -> None:
        with self._lock:
            self.active_key = None
            self.active_search_id = None
            if self.state not in (WAIT_OPPONENT, IDLE):
                self.state = IDLE

    def position_hash(self, fen: str) -> str:
        try:
            return hashlib.sha256(fen.encode()).hexdigest()[:16]
        except Exception:
            return "?"
