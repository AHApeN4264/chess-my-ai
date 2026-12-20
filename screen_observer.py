"""ContinuousBoardObserver — the board is watched CONSTANTLY, even while
the engine thinks. CaptureWorker grabs frames (adaptive rate, latest-wins
queue); VisionWorker reconstructs the newest frame, validates the legal
transition vs the last confirmed board, and publishes observations with a
monotonic revision_id. Stale searches are cancelled; clicks require a
matching revision. Fault-injection hooks enable replay/chaos tests without
a real site.

No busy-spin: threads wait on events/conditions with adaptive timeouts.
"""

from __future__ import annotations

import collections
import hashlib
import queue
import threading
import time


def screen_signature(occupancy: dict) -> str:
    """Lightweight occupancy signature for fast change detection. It is a
    tripwire only — chess reconstruction always decides."""
    try:
        items = sorted((str(k), str(v)) for k, v in occupancy.items())
        return hashlib.sha256(repr(items).encode()).hexdigest()[:16]
    except Exception:
        return ""


class BoardObservation:
    __slots__ = ("revision_id", "fen", "board_fen", "turn",
                 "turn_confidence", "confidence", "geometry",
                 "screen_hash", "ts", "kind")

    def __init__(self, revision_id: int, fen: str, board_fen: str,
                 turn: bool, turn_confidence: float, confidence: float,
                 geometry, screen_hash: str, kind: str = "stable"):
        self.revision_id = revision_id
        self.fen = fen
        self.board_fen = board_fen
        self.turn = turn
        self.turn_confidence = turn_confidence
        self.confidence = confidence
        self.geometry = geometry
        self.screen_hash = screen_hash
        self.ts = time.monotonic()
        self.kind = kind  # stable | animation | lost | modal | gameover


class ContinuousBoardObserver:
    def __init__(self, capture_fn, reconstruct_fn, validate_fn=None,
                 log=None, fps_idle: float = 12.0, fps_active: float = 60.0):
        self.capture_fn = capture_fn
        self.reconstruct_fn = reconstruct_fn
        self.validate_fn = validate_fn  # (prev_board, new_board)->dict
        self.log = log or (lambda m: None)
        self.fps_idle = fps_idle
        self.fps_active = fps_active
        self._frames: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._active = threading.Event()  # animation/change suspected
        self._lock = threading.RLock()
        self._revision = 0          # CONFIRMED position revision (search key)
        self._frame_rev = 0         # observed frame revision (any frame)
        self._latest: BoardObservation | None = None
        self._confirmed_fen: str | None = None
        self._geometry = None
        self._lost_streak = 0
        self._cancel_cbs: list = []
        self._threads: list = []
        # fault injection (tests): drop/duplicate/delay/bad frames
        self.faults: dict = {"drop": 0, "duplicate": False, "delay_s": 0.0,
                             "bad_vision": 0}
        self.dropped_injected = 0

    # -- lifecycle ------------------------------------------------------

    def start(self) -> None:
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._capture_loop, daemon=True,
                             name="obs-capture"),
            threading.Thread(target=self._vision_loop, daemon=True,
                             name="obs-vision"),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def on_stale(self, cb) -> None:
        """cb() is invoked when a confirmed change cancels pending work."""
        self._cancel_cbs.append(cb)

    # -- state ------------------------------------------------------------

    @property
    def revision(self) -> int:
        """CONFIRMED position revision. Moves ONLY on a confirmed legal
        board transition — never on vision-failed, duplicate frames,
        animation, uncertain recognition, or the same FEN."""
        with self._lock:
            return self._revision

    @property
    def frame_revision(self) -> int:
        """Observed frame counter: every processed frame, even failed or
        duplicate ones. For latency/diagnostics only — NEVER a search key."""
        with self._lock:
            return self._frame_rev

    def latest(self) -> BoardObservation | None:
        with self._lock:
            return self._latest

    def confirm(self, fen: str, geometry=None) -> int:
        """Adopt a verified board as the new baseline. The revision moves
        ONLY when the FEN actually changed; re-confirming the same FEN is
        a no-op (same stable board x100 -> no revision change)."""
        with self._lock:
            if fen != self._confirmed_fen:
                self._revision += 1
                self._confirmed_fen = fen
                self._lost_streak = 0
            if geometry is not None:
                self._geometry = geometry
            return self._revision

    def poke_active(self) -> None:
        self._active.set()
        self._wake.set()

    def poke_idle(self) -> None:
        self._active.clear()

    # -- loops --------------------------------------------------------------

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            fps = self.fps_active if self._active.is_set() else self.fps_idle
            if self.faults.get("drop", 0) > 0:
                self.faults["drop"] -= 1
                self.dropped_injected += 1
                self._wake.wait(timeout=1.0 / max(1.0, fps))
                self._wake.clear()
                continue
            try:
                frame = self.capture_fn()
                if self.faults.get("delay_s", 0.0):
                    time.sleep(float(self.faults["delay_s"]))
                try:
                    self._frames.put_nowait(frame)
                except queue.Full:
                    try:
                        self._frames.get_nowait()  # LATEST FRAME WINS
                    except queue.Empty:
                        pass
                    try:
                        self._frames.put_nowait(frame)
                    except queue.Full:
                        pass
                if self.faults.get("duplicate"):
                    try:
                        self._frames.put_nowait(frame)
                    except queue.Full:
                        pass
            except Exception:
                pass
            self._wake.wait(timeout=1.0 / max(1.0, fps))
            self._wake.clear()

    def _vision_loop(self) -> None:
        import chess as _ch
        while not self._stop.is_set():
            try:
                frame = self._frames.get(timeout=0.2)
            except queue.Empty:
                continue
            with self._lock:
                self._frame_rev += 1
            if self.faults.get("bad_vision", 0) > 0:
                self.faults["bad_vision"] -= 1
                # vision failure is NOT a position change: keep watching,
                # never cancel the running search (see _publish(changed)).
                continue
            try:
                rec = self.reconstruct_fn(frame)
            except Exception:
                rec = None
            try:
                board = getattr(rec, "board", None)
            except Exception:
                board = None
            if board is None:
                with self._lock:
                    self._lost_streak += 1
                continue
            try:
                fen = board.fen()
                prev_fen = self._confirmed_fen
                if prev_fen is not None and fen != prev_fen:
                    try:
                        _prev_board = getattr(self, "_last_stable_board", None)
                    except Exception:
                        _prev_board = None
                    try:
                        _cur_key = (board.board_fen(), bool(board.turn))
                        _prev_key = (
                            (_prev_board.board_fen(), bool(_prev_board.turn))
                            if _prev_board is not None
                            else None
                        )
                    except Exception:
                        _cur_key, _prev_key = None, None
                    try:
                        self._last_stable_board = board
                    except Exception:
                        pass
                    if _prev_key is not None and _cur_key != _prev_key:
                        with self._lock:
                            self._lost_streak = 0
                        continue
                    verdict = self._validate_transition(prev_fen, board)
                    if verdict.get("status") == "single":
                        try:
                            self._last_verdict = "single"
                        except Exception:
                            pass
                        self._publish(board, verdict, changed=True)
                    elif verdict.get("status") == "same":
                        try:
                            self._last_verdict = "same"
                        except Exception:
                            pass
                        self._refresh_observation(board, verdict)
                    elif verdict.get("status") == "desync":
                        try:
                            _last_v = getattr(self, "_last_verdict", None)
                        except Exception:
                            _last_v = None
                        if _last_v != "desync":
                            try:
                                _n = int(getattr(self, "_desync_episodes", 0) or 0) + 1
                                self._desync_episodes = _n
                            except Exception:
                                _n = 0
                            self.log("[observer] DESYNC - legal transition "
                                     f"not found (advisory episode {_n}; "
                                     "authoritative tracker decides)")
                        try:
                            self._last_verdict = "desync"
                        except Exception:
                            pass
                    else:
                        try:
                            self._last_verdict = verdict.get("status")
                        except Exception:
                            pass
                elif prev_fen is not None:
                    self._refresh_observation(
                        board, {"turn_confidence": 0.9})
                elif prev_fen is None:
                    # First baseline: adopt silently, no cancellation —
                    # nothing was thinking yet.
                    self._publish(board, {"status": "initial",
                                          "turn_confidence": 0.5},
                                  changed=False)
            except Exception:
                continue

    def _validate_transition(self, prev_fen: str, new_board) -> dict:
        import chess as _ch
        try:
            if self.validate_fn is not None:
                return self.validate_fn(prev_fen, new_board)
        except Exception:
            pass
        try:
            old = _ch.Board(prev_fen)
        except Exception:
            return {"status": "ambiguous"}
        if old.board_fen() == new_board.board_fen():
            if old.turn == new_board.turn:
                return {"status": "same", "turn_confidence": 0.9}
            return {"status": "ambiguous", "turn_confidence": 0.4}
        if old.turn != new_board.turn:
            found = 0
            for m in old.legal_moves:
                t = old.copy(stack=False)
                try:
                    t.push(m)
                except Exception:
                    continue
                if t.board_fen() == new_board.board_fen():
                    found += 1
                    if found > 1:
                        break
            if found == 1:
                return {"status": "single", "turn_confidence": 0.98}
            if found == 0:
                return {"status": "desync", "turn_confidence": 0.2}
            return {"status": "ambiguous", "turn_confidence": 0.5}
        return {"status": "ambiguous", "turn_confidence": 0.5}

    def _refresh_observation(self, board, verdict: dict) -> None:
        """Same confirmed position: update the latest observation, keep
        the revision (and the running search) untouched."""
        with self._lock:
            self._latest = BoardObservation(
                self._revision, board.fen(), board.board_fen(),
                board.turn, float(verdict.get("turn_confidence", 0.5)),
                0.9, self._geometry, "", kind="stable")

    def _publish(self, board, verdict: dict, changed: bool) -> None:
        with self._lock:
            if changed:
                self._revision += 1
            self._confirmed_fen = board.fen()
            self._lost_streak = 0
            self._latest = BoardObservation(
                self._revision, board.fen(), board.board_fen(),
                board.turn, float(verdict.get("turn_confidence", 0.5)),
                0.9, self._geometry, "", kind="stable")
            rev = self._revision
        # Cancel callbacks fire ONLY on a real confirmed position change.
        # A vision failure / duplicate / same-frame observation must NEVER
        # cancel a healthy search.
        if changed:
            for cb in list(self._cancel_cbs):
                try:
                    cb(rev)
                except Exception:
                    pass
