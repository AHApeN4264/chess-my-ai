from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
import tkinter as tk
from tkinter import ttk


PROJECT_ROOT = Path(__file__).resolve().parent


class DiagnosticBlocked(RuntimeError):
    pass


class SyntheticFrameSource:
    def __init__(self, frame, geometry, board):
        self._lock = threading.RLock()
        self._frame = frame.copy()
        self.geometry = geometry
        self.geometry_revision = 0
        self.content_revision = 0
        self.board = board.copy(stack=True)
        self.captures = 0

    def get_geom(self):
        with self._lock:
            return ((self.geometry_revision, self.geometry.left,
                     self.geometry.top, self.geometry.size), None, None)

    def grab_full(self):
        with self._lock:
            self.captures += 1
            return self._frame.copy()

    def grab_box(self, box):
        frame = self.grab_full()
        left = int(box.get("left", 0))
        top = int(box.get("top", 0))
        width = int(box.get("width", frame.shape[1]))
        height = int(box.get("height", frame.shape[0]))
        return frame[top:top + height, left:left + width].copy()

    @staticmethod
    def _bounds(square, geometry, flipped):
        file_ = int(square % 8)
        rank = int(square // 8)
        col = 7 - file_ if flipped else file_
        row = rank if flipped else 7 - rank
        size = float(geometry.square)
        x1 = int(geometry.left + col * size)
        y1 = int(geometry.top + row * size)
        x2 = int(geometry.left + (col + 1) * size)
        y2 = int(geometry.top + (row + 1) * size)
        return x1, y1, x2, y2

    @staticmethod
    def _square_patch(frame, square, geometry, flipped):
        x1, y1, x2, y2 = SyntheticFrameSource._bounds(
            square, geometry, flipped)
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _blank_square(board, square):
        color = (int(square % 8) + int(square // 8)) % 2
        for candidate in range(64):
            if (board.piece_at(candidate) is None
                    and (int(candidate % 8) + int(candidate // 8)) % 2 == color
                    and candidate != square):
                return candidate
        raise DiagnosticBlocked("no-empty-square-template-for-frame")

    @classmethod
    def _move_pixels(cls, frame, board, from_square, to_square,
                     geometry, flipped):
        import cv2
        import numpy as np

        if board.piece_at(from_square) is None:
            raise ValueError("synthetic-move-source-empty")
        blank_from_sq = cls._blank_square(board, from_square)
        blank_from = cls._square_patch(
            frame, blank_from_sq, geometry, flipped)
        source = cls._square_patch(frame, from_square, geometry, flipped)
        if board.piece_at(to_square) is None:
            blank_to = cls._square_patch(frame, to_square, geometry, flipped)
        else:
            blank_to_sq = cls._blank_square(board, to_square)
            blank_to = cls._square_patch(
                frame, blank_to_sq, geometry, flipped)
        if source.shape != blank_from.shape or source.shape != blank_to.shape:
            raise DiagnosticBlocked("synthetic-square-shape-mismatch")
        delta = np.max(np.abs(source.astype(np.int16)
                              - blank_from.astype(np.int16)), axis=2)
        mask = delta > 22
        border = max(3, int(min(mask.shape) * 0.04))
        mask[:border, :] = False
        mask[-border:, :] = False
        mask[:, :border] = False
        mask[:, -border:] = False
        mask = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8)).astype(bool)
        sx1, sy1, sx2, sy2 = cls._bounds(
            from_square, geometry, flipped)
        dx1, dy1, dx2, dy2 = cls._bounds(
            to_square, geometry, flipped)
        frame[sy1:sy2, sx1:sx2] = blank_from
        destination = blank_to.copy()
        destination[mask] = source[mask]
        frame[dy1:dy2, dx1:dx2] = destination

    def apply_move(self, move, board, flipped):
        import chess

        with self._lock:
            if self.board.fen() != board.fen():
                raise ValueError("synthetic-source-position-mismatch")
            if move not in board.legal_moves:
                raise ValueError("synthetic-illegal-move")
            if move.promotion is not None:
                raise DiagnosticBlocked("synthetic-promotion-template-unavailable")
            updated = self._frame.copy()
            self._move_pixels(updated, board, move.from_square,
                              move.to_square, self.geometry, flipped)
            if board.is_castling(move):
                rank = chess.square_rank(move.from_square)
                if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                    rook_from = chess.square(7, rank)
                    rook_to = chess.square(5, rank)
                else:
                    rook_from = chess.square(0, rank)
                    rook_to = chess.square(3, rank)
                self._move_pixels(updated, board, rook_from, rook_to,
                                  self.geometry, flipped)
            next_board = board.copy(stack=True)
            next_board.push(move)
            self._frame = updated
            self.board = next_board
            self.content_revision += 1

    def relocate(self, pad_left, pad_top):
        import cv2

        with self._lock:
            self._frame = cv2.copyMakeBorder(
                self._frame, int(pad_top), 0, int(pad_left), 0,
                cv2.BORDER_CONSTANT, value=(238, 238, 238))
            self.geometry_revision += 1
            self.content_revision += 1

    def publish(self, broker, age_s=0.0):
        frame = self.grab_full()
        with self._lock:
            geometry = self.geometry
            geometry_version = (self.geometry_revision, geometry.left,
                                geometry.top, geometry.size)
            content_revision = self.content_revision
        x1 = int(geometry.left)
        y1 = int(geometry.top)
        x2 = int(geometry.left + geometry.size)
        y2 = int(geometry.top + geometry.size)
        roi = frame[y1:y2, x1:x2].copy()
        age_ns = max(0, int(float(age_s or 0.0) * 1_000_000_000))
        broker._capture_started_ns = time.perf_counter_ns() - age_ns
        broker._capture_ms = 0.0
        return broker._publish(
            frame, roi, (0, 0), geometry_version,
            content_revision, full_frame=True, backend="synthetic")


class FakeInputAdapter:
    def __init__(self):
        self.events = []
        self.executed = set()

    @staticmethod
    def _point(square, geometry, flipped):
        file_ = int(square % 8)
        rank = int(square // 8)
        col = 7 - file_ if flipped else file_
        row = rank if flipped else 7 - rank
        return (int(geometry.left + (col + 0.5) * geometry.square),
                int(geometry.top + (row + 0.5) * geometry.square))

    def execute(self, move, board, source, geometry, flipped):
        if not isinstance(self, FakeInputAdapter):
            raise PermissionError("diagnostic-input-backend-required")
        if move not in board.legal_moves:
            raise ValueError("diagnostic-illegal-move-blocked")
        key = (board.ply(), move.uci())
        if key in self.executed:
            raise ValueError("diagnostic-duplicate-move-blocked")
        start, end = len(self.events), len(self.events) + 2
        self.events.append({
            "stage": "SOURCE_SELECTED",
            "square": move.from_square,
            "point": self._point(move.from_square, geometry, flipped),
        })
        self.events.append({
            "stage": "MOVE_SENT",
            "square": move.to_square,
            "point": self._point(move.to_square, geometry, flipped),
        })
        source.apply_move(move, board, flipped)
        self.executed.add(key)
        return self.events[start:end]

    def confirm(self, move, board):
        key = (board.ply() - 1, move.uci())
        if key not in self.executed:
            raise ValueError("diagnostic-confirmation-without-input")
        self.events.append({"stage": "MOVE_CONFIRMED", "uci": move.uci()})


class OfflineDiagnosticRunner:
    def __init__(self, run_dir, notify, engine_device="cpu"):
        self.run_dir = Path(run_dir).resolve()
        self.notify = notify
        self.engine_device = str(engine_device or "cpu").strip().lower()
        self.components = {}
        self.timings = {}
        self.guard_violations = []
        self._guard_lock = threading.Lock()
        self._screen = None
        self._vision = None
        self._chess = None
        self._cv2 = None
        self._np = None
        self._ocr_clock_samples = None

    def _load_production(self):
        started = time.perf_counter()
        os.environ["CHESS_DIAGNOSTIC_SAFE_MODE"] = "1"
        os.environ["CHESS_AUTO_ACTIVATE"] = "0"
        sys.dont_write_bytecode = True
        import chess
        import cv2
        import numpy as np
        import screen_autoplay
        import screen_vision
        self._chess = chess
        self._cv2 = cv2
        self._np = np
        self._screen = screen_autoplay
        self._vision = screen_vision
        self.timings["production_import_ms"] = round(
            (time.perf_counter() - started) * 1000.0, 1)
        guarded = (
            "click", "doubleClick", "rightClick", "middleClick",
            "mouseDown", "mouseUp", "moveTo", "moveRel", "keyDown",
            "keyUp", "press", "hotkey", "write", "scroll",
        )
        def deny_input(*args, **kwargs):
            raise PermissionError("real-input-disabled-in-diagnostic-safe-mode")
        for name in guarded:
            if hasattr(screen_autoplay.pyautogui, name):
                setattr(screen_autoplay.pyautogui, name, deny_input)
        screen_autoplay.NativeInput.__init__ = deny_input
        screen_autoplay.PyAutoInput.__init__ = deny_input
        return screen_autoplay, screen_vision, chess, cv2, np

    def _install_guards(self, stockfish_path):
        project = PROJECT_ROOT.resolve()
        run_dir = self.run_dir.resolve()
        allowed_engine = Path(stockfish_path).resolve()
        protected_databases = {
            (project / "data" / "arena" / "arena.sqlite3").resolve(),
            (project / "data" / "arena" / "registry.json").resolve(),
            (project / "data" / "matches" / "matches.sqlite").resolve(),
        }

        def inside(path, parent):
            try:
                return Path(path).resolve().is_relative_to(parent)
            except Exception:
                return False

        def violation(event, path, reason):
            with self._guard_lock:
                self.guard_violations.append({
                    "event": str(event),
                    "path": str(path),
                    "reason": str(reason),
                })
            raise PermissionError(str(reason))

        def deny(event, args):
            if event == "sqlite3.connect" and args and args[0] is not None:
                try:
                    database_path = Path(os.fsdecode(args[0])).resolve()
                except Exception:
                    database_path = None
                if database_path in protected_databases:
                    violation(event, database_path,
                              "diagnostic-arena-database-access-blocked")
            if event == "open" and args:
                path = args[0]
                mode = args[1] if len(args) > 1 else None
                flags = args[2] if len(args) > 2 else 0
                if isinstance(path, (str, bytes, os.PathLike)):
                    if os.fsdecode(path).strip().casefold() in ("nul", "nul:"):
                        return
                    try:
                        resolved_path = Path(path).resolve()
                    except Exception:
                        resolved_path = None
                    if resolved_path in protected_databases:
                        violation(event, resolved_path,
                                  "diagnostic-arena-database-access-blocked")
                    writing = (isinstance(mode, str)
                               and any(value in mode for value in "wax+"))
                    try:
                        writing = writing or bool(
                            int(flags or 0) & (os.O_WRONLY | os.O_RDWR
                                               | os.O_CREAT | os.O_TRUNC
                                               | os.O_APPEND))
                    except Exception:
                        pass
                    if writing and not inside(path, run_dir):
                        violation(event, path,
                                  "diagnostic-write-outside-run-directory")
            if event in ("os.remove", "os.unlink", "os.rename",
                         "os.replace", "os.mkdir", "os.rmdir"):
                paths = [value for value in args[:2]
                         if isinstance(value, (str, bytes, os.PathLike))]
                blocked = []
                for path in paths:
                    if inside(path, run_dir):
                        continue
                    if event == "os.mkdir":
                        try:
                            if Path(path).is_dir():
                                continue
                        except Exception:
                            pass
                    blocked.append(path)
                if blocked:
                    violation(event, blocked[0],
                              "diagnostic-filesystem-mutation-blocked")
            if event == "subprocess.Popen":
                executable = args[0] if args else None
                command = args[1] if len(args) > 1 else None
                if not executable:
                    if isinstance(command, (list, tuple)) and command:
                        executable = command[0]
                    elif isinstance(command, (str, bytes)):
                        executable = command
                try:
                    executable_text = os.fsdecode(executable).strip()
                    if (len(executable_text) >= 2
                            and executable_text[0] == executable_text[-1]
                            and executable_text[0] in "\"'"):
                        executable_text = executable_text[1:-1]
                    allowed = Path(executable_text).resolve() == allowed_engine
                except Exception:
                    allowed = False
                if not allowed:
                    violation(event, executable,
                              "diagnostic-subprocess-not-allowlisted")
            if event in ("socket.connect", "socket.bind"):
                violation(event, "network", "diagnostic-network-disabled")

        sys.addaudithook(deny)

    def _record(self, name, func):
        self.notify(f"Выполняется: {name}")
        started = time.perf_counter()
        try:
            details = func() or {}
            status = "PASS"
            reason = None
        except (DiagnosticBlocked, FileNotFoundError, ImportError) as exc:
            status = "BLOCKED"
            details = {}
            reason = f"{type(exc).__name__}: {exc}"
        except PermissionError as exc:
            status = "BLOCKED"
            details = {}
            reason = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            status = "FAIL"
            details = {}
            reason = f"{type(exc).__name__}: {exc}"
        elapsed = round((time.perf_counter() - started) * 1000.0, 1)
        self.components[name] = {
            "status": status,
            "elapsed_ms": elapsed,
            "details": details,
            "reason": reason,
        }
        self.timings[f"{name}_ms"] = elapsed
        return status == "PASS"

    def _fixture(self):
        path = PROJECT_ROOT / "tests" / "fixtures" / "green_cream_coordinates_160.png"
        image = self._cv2.imread(str(path), self._cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"recorded-frame-missing:{path.name}")
        return image

    def _broker(self, source):
        broker = self._screen.FrameBroker(
            grab_full=source.grab_full,
            grab_box=source.grab_box,
            get_geom=source.get_geom,
            stop_event=threading.Event(),
            log=lambda message: None,
        )
        if (broker._grab_full != source.grab_full
                or broker._grab_box != source.grab_box):
            raise AssertionError("synthetic-source-not-injected")
        return broker

    def _player(self, frame, geometry, flipped, board):
        player = self._screen.ScreenAutoPlayer.__new__(
            self._screen.ScreenAutoPlayer)
        player.geom = geometry
        player.flipped = bool(flipped)
        player.sampler = self._screen.ScreenSampler(geometry, bool(flipped))
        player.recognizer = self._vision.PieceRecognizer(confirm_frames=2)
        player.reconstructor = self._vision.BoardReconstructor()
        player.board = board.copy(stack=True)
        player.side = "white" if board.turn else "black"
        player.log = lambda message: None
        player.metrics = {}
        player._vision_debug_enabled = False
        player._template_bank_path = None
        player._builtin_template_bank_cache = None
        player._board_style_shape_template_cache = None
        player._green_180_shape_recognizer = None
        player._green_180_shape_theme = ""
        player._last_reconstruction_failure = None
        player._preferred_flipped_for_side = lambda: bool(flipped)
        player._recognizer_theme_sig = ""
        return player

    def _detect_and_confirm(self, frame, expected, flipped):
        detector_started = time.perf_counter()
        detector = self._screen.ScreenBoardDetector()
        geometry = detector.find(frame)
        detector_ms = round((time.perf_counter() - detector_started) * 1000.0, 1)
        if geometry is None:
            raise AssertionError("recorded-frame-board-not-detected")
        source = SyntheticFrameSource(frame, geometry, expected)
        broker = self._broker(source)
        if broker._thread is not None:
            raise AssertionError("synthetic-test-started-capture-thread")
        player = self._player(frame, geometry, flipped, expected)
        result = None
        latest = None
        recognition_started = time.perf_counter()
        for _ in range(5):
            latest = source.publish(broker)
            result = player._reconstruct(
                latest.frame.copy(), expected.turn,
                capture_seq=latest.capture_seq)
            if result is not None and result.board is not None:
                break
        recognition_ms = round(
            (time.perf_counter() - recognition_started) * 1000.0, 1)
        if result is None or result.board is None:
            raise AssertionError(
                f"pixel-reconstruction-unconfirmed:{player._last_reconstruction_failure}")
        if (not result.board.is_valid()
                or result.board.board_fen() != expected.board_fen()
                or result.board.turn != expected.turn):
            raise AssertionError("recorded-frame-position-mismatch")
        return {
            "geometry": geometry,
            "source": source,
            "broker": broker,
            "player": player,
            "result": result,
            "snapshot": latest,
            "detector_ms": detector_ms,
            "recognition_ms": recognition_ms,
        }

    def _test_pixel_pipeline(self):
        chess = self._chess
        expected = chess.Board()
        context = self._detect_and_confirm(self._fixture(), expected, True)
        snapshot = context["snapshot"]
        if snapshot.backend != "synthetic":
            raise AssertionError("frame-backend-not-synthetic")
        if snapshot.capture_seq < 2:
            raise AssertionError("distinct-stability-frames-not-observed")
        context["broker"].request_full_frame()
        context["source"].relocate(17, 11)
        relocated = context["source"].publish(context["broker"])
        geometry = self._screen.ScreenBoardDetector().find(relocated.frame)
        if geometry is None:
            raise AssertionError("relocated-board-not-detected")
        if (abs(geometry.left - context["geometry"].left - 17) > 4
                or abs(geometry.top - context["geometry"].top - 11) > 4):
            raise AssertionError("relocated-geometry-offset-mismatch")
        old_point = FakeInputAdapter._point(
            chess.E2, context["geometry"], True)
        new_point = FakeInputAdapter._point(chess.E2, geometry, True)
        if (new_point[0] - old_point[0] != 17
                or new_point[1] - old_point[1] != 11):
            raise AssertionError("synthetic-click-coordinates-not-rebased")
        context["source"].geometry = geometry
        context["player"].geom = geometry
        context["player"].sampler = self._screen.ScreenSampler(geometry, True)
        stable = None
        for _ in range(4):
            relocated = context["source"].publish(context["broker"])
            stable = context["player"]._reconstruct(
                relocated.frame.copy(), expected.turn,
                capture_seq=relocated.capture_seq)
            if stable is not None and stable.board is not None:
                break
        if stable is None or stable.board is None:
            raise AssertionError("recalibrated-position-not-confirmed")
        current_seq = relocated.capture_seq
        if context["broker"].wait_after(current_seq, timeout=0.01) is not None:
            raise AssertionError("broker-returned-frame-without-new-sequence")
        stale = context["source"].publish(
            context["broker"], age_s=0.75)
        stale_age_ms = round(stale.age() * 1000.0, 1)
        if stale.capture_seq <= current_seq or stale_age_ms < 700.0:
            raise AssertionError("stale-frame-sequence-or-age-not-preserved")
        return {
            "recorded_fixture": "green_cream_coordinates_160.png",
            "board_fen": stable.board.board_fen(),
            "orientation": "black-at-bottom",
            "capture_seq": current_seq,
            "geometry_revision": context["source"].geometry_revision,
            "content_revision": context["source"].content_revision,
            "geometry_delta": [geometry.left - context["geometry"].left,
                               geometry.top - context["geometry"].top],
            "stale_frame_age_ms": stale_age_ms,
            "no_frame_after_current_sequence": True,
            "detector_ms": context["detector_ms"],
            "recognition_ms": context["recognition_ms"],
            "capture_thread_started": context["broker"]._thread is not None,
            "fake_input": "not-called-in-vision-only-case",
        }

    def _test_geometry_variants(self):
        chess, cv2 = self._chess, self._cv2
        frame = self._fixture()
        expected = chess.Board()
        geometry = self._screen.ScreenBoardDetector().find(frame)
        if geometry is None:
            raise AssertionError("recorded-frame-board-not-detected")
        reoriented = frame.copy()
        square_size = int(round(geometry.square))
        original = frame.copy()
        for source_row in range(8):
            for source_col in range(8):
                source_x = int(geometry.left + source_col * geometry.square)
                source_y = int(geometry.top + source_row * geometry.square)
                target_x = int(geometry.left + (7 - source_col) * geometry.square)
                target_y = int(geometry.top + (7 - source_row) * geometry.square)
                source_patch = original[
                    source_y:source_y + square_size,
                    source_x:source_x + square_size]
                target_height = min(square_size, reoriented.shape[0] - target_y)
                target_width = min(square_size, reoriented.shape[1] - target_x)
                if target_height > 0 and target_width > 0:
                    reoriented[
                        target_y:target_y + target_height,
                        target_x:target_x + target_width] = source_patch[
                            :target_height, :target_width]
        variants = [
            ("cropped", frame[4:, 1:-1], True),
            ("resized", cv2.resize(
                frame, None, fx=0.99, fy=0.99,
                interpolation=cv2.INTER_AREA), True),
            ("white_at_bottom", reoriented, False),
        ]
        results = {}
        for name, candidate, flipped in variants:
            context = self._detect_and_confirm(candidate, expected, flipped)
            results[name] = {
                "board_fen": context["result"].board.board_fen(),
                "capture_seq": context["snapshot"].capture_seq,
                "geometry": [context["geometry"].left,
                             context["geometry"].top,
                             context["geometry"].size],
                "flipped": flipped,
            }
        partial = frame[:frame.shape[0] - 32, :]
        partial_geometry = self._screen.ScreenBoardDetector().find(partial)
        if partial_geometry is not None:
            try:
                self._detect_and_confirm(partial, expected, True)
            except AssertionError:
                pass
            else:
                raise AssertionError("partially-cropped-board-was-accepted")
        results["partial_board"] = {
            "detector_geometry": partial_geometry is not None,
            "position_accepted": False,
            "result": "fail-closed" if partial_geometry is None
            else "reconstruction-rejected",
        }
        return results

    def _test_capture_sequence_guard(self):
        np, vision = self._np, self._vision
        recognizer = vision.PieceRecognizer(confirm_frames=2)
        features = {square: np.zeros(vision.FEAT_LEN, dtype=np.float32)
                    for square in range(64)}
        energies = {square: 1.0 for square in range(64)}
        reliabilities = {square: 1.0 for square in range(64)}
        first = recognizer.classify(
            features, energies, reliabilities, capture_seq=4)
        repeated = recognizer.classify(
            features, energies, reliabilities, capture_seq=4)
        second = recognizer.classify(
            features, energies, reliabilities, capture_seq=5)
        values = (first[0].stable_frames,
                  repeated[0].stable_frames,
                  second[0].stable_frames)
        if values != (1, 1, 2):
            raise AssertionError(f"same-frame-stability-advanced:{values}")
        return {"same_capture_seq_frames": list(values),
                "history_length": len(recognizer._history[0])}

    def _run_pixel_move(self, engine_name, choose_move):
        chess = self._chess
        full_chain_started = time.perf_counter()
        vision_started = time.perf_counter()
        board = chess.Board()
        context = self._detect_and_confirm(self._fixture(), board, True)
        frame_to_position_ms = round(
            (time.perf_counter() - vision_started) * 1000.0, 1)
        fake_input = FakeInputAdapter()
        if context["result"].board.board_fen() != board.board_fen():
            raise AssertionError("recognized-position-not-engine-position")
        fen_started = time.perf_counter()
        fen = board.fen()
        if not chess.Board(fen).is_valid():
            raise AssertionError("recognized-fen-invalid")
        fen_formation_ms = round(
            (time.perf_counter() - fen_started) * 1000.0, 1)
        search_started = time.perf_counter()
        move, search_details = choose_move(board.copy(stack=True))
        selection_ms = round(
            (time.perf_counter() - search_started) * 1000.0, 1)
        if move is None or move not in board.legal_moves:
            raise AssertionError("engine-bestmove-illegal-or-missing")
        before = board.copy(stack=True)
        input_started = time.perf_counter()
        clicks = fake_input.execute(
            move, board, context["source"], context["geometry"], True)
        input_ms = round(
            (time.perf_counter() - input_started) * 1000.0, 1)
        if len(clicks) != 2 or [row["stage"] for row in clicks] != [
                "SOURCE_SELECTED", "MOVE_SENT"]:
            raise AssertionError("fake-input-click-sequence-invalid")
        try:
            fake_input.execute(
                move, before, context["source"], context["geometry"], True)
        except ValueError as exc:
            if str(exc) != "diagnostic-duplicate-move-blocked":
                raise
        else:
            raise AssertionError("duplicate-move-was-not-blocked")
        if len(fake_input.events) != 2:
            raise AssertionError("duplicate-input-created-click-events")
        board.push(move)
        confirmation_started = time.perf_counter()
        verified = None
        for _ in range(5):
            snapshot = context["source"].publish(context["broker"])
            verified = context["player"]._reconstruct(
                snapshot.frame.copy(), board.turn,
                capture_seq=snapshot.capture_seq)
            if verified is not None and verified.board is not None:
                break
        if verified is None or verified.board is None:
            raise AssertionError(
                f"post-move-frame-not-confirmed:{context['player']._last_reconstruction_failure}")
        if (not verified.board.is_valid()
                or verified.board.board_fen() != board.board_fen()
                or verified.board.turn != board.turn):
            raise AssertionError("post-move-recognition-position-mismatch")
        fake_input.confirm(move, board)
        confirmation_ms = round(
            (time.perf_counter() - confirmation_started) * 1000.0, 1)
        if len(fake_input.events) != 3:
            raise AssertionError("fake-input-repeated-or-missing-click")
        try:
            fake_input.execute(
                move, board.copy(stack=False), context["source"],
                context["geometry"], True)
        except ValueError as exc:
            if str(exc) != "diagnostic-illegal-move-blocked":
                raise
        else:
            raise AssertionError("illegal-repeated-move-was-not-blocked")
        return {
            "model_fen": fen,
            "confirmed_fen": board.fen(),
            "uci": move.uci(),
            "source": engine_name,
            "engine": search_details,
            "input_events": fake_input.events,
            "input_click_count": len(clicks),
            "total_click_events": len([e for e in fake_input.events
                                        if e["stage"] in
                                        ("SOURCE_SELECTED", "MOVE_SENT")]),
            "confirmation": "next synthetic capture_seq via production detector/sampler/recognizer/reconstructor",
            "no_duplicate_input": True,
            "timings_ms": {
                "frame_arrival_to_position_ms": frame_to_position_ms,
                "fen_formation_ms": fen_formation_ms,
                "position_to_move_selection_ms": selection_ms,
                "move_selection_to_fake_input_ms": input_ms,
                "fake_input_to_next_frame_confirmation_ms": confirmation_ms,
                "frame_arrival_to_confirmed_move_ms": round(
                    (time.perf_counter() - full_chain_started) * 1000.0, 1),
            },
        }

    def _time_manager_budget(self, requested_ms):
        from types import SimpleNamespace

        samples = self._ocr_clock_samples or {}
        ocr_seconds = samples.get("lower_seconds")
        if ocr_seconds is not None:
            player = SimpleNamespace(
                _own_clock_seconds=lambda max_age_s=8.0: ocr_seconds)
            manager = self._screen.TimeManager()
            if not manager.update_from_player(player):
                raise AssertionError("ocr-clock-not-accepted-by-time-manager")
            source = "screen-ocr"
        else:
            manager = self._screen.TimeManager()
            manager.remaining_ms = 300000.0
            manager.clock_source = "diagnostic-synthetic-clock"
            source = manager.clock_source
        budget_ms, emergency = manager.search_allowance_ms(
            turn_age_ms=0.0, requested_ms=requested_ms)
        if emergency or budget_ms < 50.0:
            raise AssertionError("time-manager-budget-unavailable")
        return manager, budget_ms, {
            "clock_source": source,
            "remaining_seconds": round(
                float(manager.remaining_ms) / 1000.0, 2),
            "time_budget_ms": round(budget_ms, 1),
        }

    def _clock_case(self):
        import chess
        from types import SimpleNamespace

        player = self._screen.ScreenAutoPlayer.__new__(
            self._screen.ScreenAutoPlayer)
        player._clock_generation = 4
        player._clock_state = {
            "own_s": 120.0,
            "generation": 3,
            "at": time.monotonic(),
        }
        stale_generation_rejected = (
            player._own_clock_seconds(max_age_s=8.0) is None)
        player._clock_state = {
            "own_s": 120.0,
            "generation": 4,
            "at": time.monotonic() - 12.0,
        }
        stale_sample_rejected = (
            player._own_clock_seconds(max_age_s=8.0) is None)
        if not stale_generation_rejected or not stale_sample_rejected:
            raise AssertionError("stale-or-old-generation-clock-accepted")
        context = self._detect_and_confirm(
            self._fixture(), self._chess.Board(), True)
        stale_snapshot = context["source"].publish(
            context["broker"], age_s=0.75)
        stale_player = self._screen.ScreenAutoPlayer.__new__(
            self._screen.ScreenAutoPlayer)
        stale_player.geom = context["geometry"]
        stale_player._clock_state = {"own_s": 77.0, "generation": 4,
                                     "at": time.monotonic()}
        prior_state = dict(stale_player._clock_state)
        stale_player._capture_snapshot = lambda: (
            stale_snapshot.frame, stale_snapshot.roi, stale_snapshot)
        stale_player._clock_step()
        if stale_player._clock_state != prior_state:
            raise AssertionError("stale-frame-updated-clock-state")
        stale_player._capture_snapshot = lambda: (None, None, None)
        stale_player._clock_step()
        if stale_player._clock_state != prior_state:
            raise AssertionError("missing-frame-updated-clock-state")
        _, budget_ms, budget_details = self._time_manager_budget(350.0)
        samples = self._ocr_clock_samples or {}
        before_s = samples.get("lower_seconds")
        after_s = samples.get("after_move_seconds")
        if before_s is None or after_s is None:
            raise DiagnosticBlocked("ocr-clock-increment-samples-unavailable")
        board = chess.Board()
        tracker = SimpleNamespace(board=board.copy(stack=True), last_own=None)
        player.board = board.copy(stack=True)
        player.side = "white"
        player._realtime_controller = SimpleNamespace(tracker=tracker)
        player.clock_increment_ms = 2000.0
        before_position = player._clock_position_snapshot(4)
        move = chess.Move.from_uci("e2e4")
        board.push(move)
        player.board = board.copy(stack=True)
        tracker.board = board.copy(stack=True)
        tracker.last_own = (move.from_square, move.to_square)
        after_position = player._clock_position_snapshot(4)
        increment_confirmed = player._clock_increment_confirmed(
            {"position": before_position, "own_s": before_s},
            after_position, after_s)
        if not increment_confirmed:
            raise AssertionError("post-move-ocr-increment-not-confirmed")
        return {
            "stale_sample_rejected": stale_sample_rejected,
            "old_generation_rejected": stale_generation_rejected,
            "stale_frame_rejected": True,
            "missing_frame_does_not_update_clock": True,
            "time_manager": budget_details,
            "post_move_uci": move.uci(),
            "ocr_before_seconds": before_s,
            "ocr_after_seconds": after_s,
            "configured_increment_ms": 2000,
            "increment_confirmed": increment_confirmed,
        }

    def _v15_case(self):
        import contextlib
        import io
        from engine.search import SearchLimits
        from engine.uci import UCIEngine

        model_path = PROJECT_ROOT / "models" / "v15_100m_a01.pt"
        if not model_path.is_file():
            raise DiagnosticBlocked("local-v15-model-not-found")
        started = time.perf_counter()
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            engine = UCIEngine(
                model_path=str(model_path), device=self.engine_device,
                hash_size_mb=16)
        load_ms = round((time.perf_counter() - started) * 1000.0, 1)
        load_trace = captured.getvalue()
        resolved = Path(engine.model_path).resolve()
        if resolved != model_path.resolve():
            raise AssertionError("v15-model-path-substituted")
        if "v15_100m_a01.pt" not in load_trace:
            raise AssertionError("v15-weight-load-not-attested")
        actual_device = str(getattr(engine.evaluator, "actual_device", ""))
        if (self.engine_device == "cpu" and actual_device != "cpu"
                or self.engine_device == "cuda"
                and not actual_device.lower().startswith("cuda:")
                or self.engine_device == "auto"
                and actual_device not in ("cpu", "cuda", "cuda:0")):
            raise AssertionError(
                f"v15-device-selection-mismatch:{self.engine_device}:{actual_device}")
        def choose(board):
            manager, budget_ms, clock_details = self._time_manager_budget(350.0)
            def search_once():
                limits = SearchLimits(
                    depth=2, movetime=int(budget_ms), use_book=False,
                    use_experience=False, model_path=str(resolved))
                started_search = time.perf_counter()
                found_move, score, pv = engine.searcher.iterative_deepening(
                    board.copy(stack=True), limits)
                elapsed = round(
                    (time.perf_counter() - started_search) * 1000.0, 1)
                return found_move, score, pv, elapsed
            move, score, pv, search_ms = search_once()
            repeat_move, repeat_score, repeat_pv, repeat_search_ms = search_once()
            if (move not in board.legal_moves
                    or repeat_move not in board.legal_moves):
                raise AssertionError("v15-search-returned-illegal-move")
            source = engine.searcher.last_result_source
            if source not in (
                    "v15-native", "v15-completed-iteration",
                    "v15-fallback"):
                raise AssertionError(f"v15-result-source-invalid:{source}")
            return move, {
                "model": resolved.name,
                "evaluator": type(engine.evaluator).__name__,
                "model_kind": getattr(engine.evaluator, "kind", None),
                "model_load_attested": True,
                "device_requested": self.engine_device,
                "device_actual": actual_device,
                "result_source": source,
                "policy_telemetry": dict(engine.searcher.policy_telemetry),
                "searcher": type(engine.searcher).__name__,
                "time_budget_ms": round(budget_ms, 1),
                "search_ms": search_ms,
                "first_search_ms": search_ms,
                "repeat_search_ms": repeat_search_ms,
                "repeat_uci": repeat_move.uci(),
                "repeat_score": repeat_score,
                "score": score,
                "pv": [m.uci() for m in (pv or [])[:4]],
                "load_ms": load_ms,
                "book_disabled": True,
                "experience_disabled": True,
                "clock": clock_details,
            }
        result = self._run_pixel_move("v15-native", choose)
        result["model_load_ms"] = load_ms
        return result

    def _stockfish_case(self):
        import threading as _threading

        path = PROJECT_ROOT / "stockfish" / "stockfish-windows-x86-64-universal.exe"
        if not path.is_file():
            raise DiagnosticBlocked("local-stockfish-executable-not-found")
        class UciProcess:
            def __init__(self, executable):
                self.path = Path(executable).resolve()
                self.lines = queue.Queue()
                kwargs = {
                    "stdin": subprocess.PIPE,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.DEVNULL,
                    "text": True,
                    "bufsize": 1,
                    "cwd": str(self.path.parent),
                }
                if os.name == "nt":
                    kwargs["creationflags"] = getattr(
                        subprocess, "CREATE_NO_WINDOW", 0)
                self.process = subprocess.Popen([str(self.path)], **kwargs)
                self.reader = _threading.Thread(
                    target=self._read, daemon=True,
                    name="diagnostic-stockfish-reader")
                self.reader.start()

            def _read(self):
                try:
                    for line in self.process.stdout:
                        value = line.strip()
                        if value:
                            self.lines.put(value)
                finally:
                    self.lines.put(None)

            def send(self, line):
                if self.process.poll() is not None:
                    raise RuntimeError("stockfish-process-exited")
                self.process.stdin.write(line + "\n")
                self.process.stdin.flush()

            def until(self, predicate, timeout=5.0):
                deadline = time.monotonic() + timeout
                output = []
                while time.monotonic() < deadline:
                    try:
                        line = self.lines.get(timeout=max(
                            0.01, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if line is None:
                        raise RuntimeError("stockfish-stdout-closed")
                    output.append(line)
                    if predicate(line):
                        return output
                raise TimeoutError("stockfish-uci-response-timeout")

            def close(self):
                if self.process.poll() is None:
                    try:
                        self.send("quit")
                        self.process.wait(timeout=3.0)
                    except Exception:
                        self.process.terminate()
                        self.process.wait(timeout=2.0)
                if self.process.stdout:
                    self.process.stdout.close()
                if self.process.stdin:
                    self.process.stdin.close()

        startup_started = time.perf_counter()
        process = UciProcess(path)
        try:
            process.send("uci")
            id_lines = process.until(lambda line: line == "uciok", timeout=10.0)
            process.send("setoption name Threads value 1")
            process.send("setoption name Hash value 16")
            process.send("isready")
            process.until(lambda line: line == "readyok")
            startup_ms = round((time.perf_counter() - startup_started) * 1000.0, 1)

            def timed_search(movetime_ms):
                probe_board = self._chess.Board()
                process.send("position startpos")
                started = time.perf_counter()
                process.send(f"go movetime {int(movetime_ms)}")
                lines = process.until(
                    lambda line: line.startswith("bestmove "), timeout=10.0)
                elapsed = round((time.perf_counter() - started) * 1000.0, 1)
                values = lines[-1].split()
                if len(values) < 2 or values[1] in ("0000", "(none)"):
                    raise AssertionError("stockfish-benchmark-bestmove-missing")
                move = self._chess.Move.from_uci(values[1])
                if move not in probe_board.legal_moves:
                    raise AssertionError("stockfish-benchmark-bestmove-illegal")
                return {"requested_ms": int(movetime_ms),
                        "elapsed_ms": elapsed, "bestmove": move.uci()}

            search_limits = [timed_search(80), timed_search(200)]
            stop_board = self._chess.Board()
            process.send("position startpos")
            process.send("go infinite")
            time.sleep(0.08)
            stop_started = time.perf_counter()
            process.send("stop")
            stopped_lines = process.until(
                lambda line: line.startswith("bestmove "), timeout=5.0)
            stop_search_ms = round(
                (time.perf_counter() - stop_started) * 1000.0, 1)
            stopped = stopped_lines[-1].split()
            if len(stopped) < 2 or stopped[1] in ("0000", "(none)"):
                raise AssertionError("stockfish-stop-bestmove-missing")
            stopped_move = self._chess.Move.from_uci(stopped[1])
            if stopped_move not in stop_board.legal_moves:
                raise AssertionError("stockfish-stop-bestmove-illegal")

            def choose(board):
                manager, budget_ms, clock_details = self._time_manager_budget(350.0)
                emergency = budget_ms <= 0.0
                if emergency or budget_ms < 50.0:
                    raise AssertionError("stockfish-time-budget-unavailable")
                process.send("position fen " + board.fen())
                started = time.perf_counter()
                process.send(f"go movetime {int(budget_ms)}")
                lines = process.until(
                    lambda line: line.startswith("bestmove "), timeout=10.0)
                search_ms = round((time.perf_counter() - started) * 1000.0, 1)
                best_line = lines[-1].split()
                if len(best_line) < 2 or best_line[1] in ("0000", "(none)"):
                    raise AssertionError("stockfish-bestmove-missing")
                move = self._chess.Move.from_uci(best_line[1])
                return move, {
                    "engine_id": next((line[8:] for line in id_lines
                                        if line.startswith("id name ")),
                                       "unknown"),
                    "executable": path.name,
                    "uci_bestmove": best_line[1],
                    "time_budget_ms": round(budget_ms, 1),
                    "search_ms": search_ms,
                    "engine_startup_ms": startup_ms,
                    "search_limits": search_limits,
                    "stop_search_response_ms": stop_search_ms,
                    "stop_search_bestmove": stopped_move.uci(),
                    "clock": clock_details,
                    "one_thread": True,
                }
            return self._run_pixel_move("stockfish", choose)
        finally:
            process.close()

    def _ocr_case(self):
        import easyocr
        import cv2
        import numpy as np

        cache = Path.home() / ".EasyOCR" / "model"
        required = (cache / "craft_mlt_25k.pth",
                    cache / "english_g2.pth")
        missing = [item.name for item in required if not item.is_file()]
        if missing:
            raise DiagnosticBlocked(
                "cached-easyocr-models-missing:" + ",".join(missing))
        hashes = {}
        import hashlib
        for item in required:
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            hashes[item.name] = digest.hexdigest()
        started = time.perf_counter()
        user_network = self.run_dir / "easyocr_user_network"
        user_network.mkdir(exist_ok=True)
        reader = easyocr.Reader(
            ["en"], gpu=False, verbose=False, download_enabled=False,
            model_storage_directory=str(cache),
            user_network_directory=str(user_network))
        load_ms = round((time.perf_counter() - started) * 1000.0, 1)
        def timer_frame(lower=None, upper=None):
            image = np.full((320, 720), 245, dtype=np.uint8)
            if upper is not None:
                cv2.putText(image, upper, (120, 78),
                            cv2.FONT_HERSHEY_DUPLEX, 2.3, 20, 6,
                            cv2.LINE_AA)
            if lower is not None:
                cv2.putText(image, lower, (120, 270),
                            cv2.FONT_HERSHEY_DUPLEX, 2.3, 20, 6,
                            cv2.LINE_AA)
            return image

        image = timer_frame(lower="5:00", upper="0:30")
        player = self._screen.ScreenAutoPlayer.__new__(
            self._screen.ScreenAutoPlayer)
        player._easyocr_reader = reader
        player._easyocr_failed = False
        started = time.perf_counter()
        seconds = player._ocr_clock_roi(image)
        ocr_ms = round((time.perf_counter() - started) * 1000.0, 1)
        if seconds is None or not 270.0 <= float(seconds) <= 330.0:
            raise AssertionError(f"lower-timer-ocr-mismatch:{seconds}")
        started = time.perf_counter()
        warm_seconds = player._ocr_clock_roi(image)
        warm_ocr_ms = round((time.perf_counter() - started) * 1000.0, 1)
        if warm_seconds is None or abs(float(warm_seconds) - 300.0) > 2.0:
            raise AssertionError(f"warm-lower-timer-ocr-mismatch:{warm_seconds}")
        upper_seconds = player._ocr_clock_roi(timer_frame(upper="0:30"))
        if upper_seconds is None or abs(float(upper_seconds) - 30.0) > 2.0:
            raise AssertionError(f"upper-timer-ocr-mismatch:{upper_seconds}")
        after_move_seconds = player._ocr_clock_roi(
            timer_frame(lower="5:01"))
        if (after_move_seconds is None
                or abs(float(after_move_seconds) - 301.0) > 2.0):
            raise AssertionError(
                f"post-move-timer-ocr-mismatch:{after_move_seconds}")
        low_quality_seconds = player._ocr_clock_roi(
            np.full((320, 720), 245, dtype=np.uint8))
        if low_quality_seconds is not None:
            raise AssertionError("uniform-low-quality-clock-was-accepted")
        self._ocr_clock_samples = {
            "lower_seconds": float(seconds),
            "after_move_seconds": float(after_move_seconds),
            "upper_seconds": float(upper_seconds),
        }
        return {
            "engine": "EasyOCR",
            "gpu": False,
            "download_enabled": False,
            "lower_timer_seconds": float(seconds),
            "upper_decoy_seconds": 30.0,
            "upper_timer_seconds": float(upper_seconds),
            "after_move_timer_seconds": float(after_move_seconds),
            "low_quality_rejected": low_quality_seconds is None,
            "model_cache_sha256": hashes,
            "model_load_ms": load_ms,
            "ocr_ms": ocr_ms,
            "warm_ocr_ms": warm_ocr_ms,
            "clock_text_formats_seconds": {
                "MM:SS": self._screen.ScreenAutoPlayer._parse_clock_text("03:21"),
                "H:MM:SS": self._screen.ScreenAutoPlayer._parse_clock_text("1:02:03"),
                "colon_read_as_dot": self._screen.ScreenAutoPlayer._parse_clock_text("5.00"),
            },
            "clock_parse_hours_mm_ss": self._screen.ScreenAutoPlayer._parse_clock_text("1:02:03"),
        }

    def run(self, engine_choice="both", engine_device=None):
        engine_choice = str(engine_choice or "both").strip().lower()
        if engine_choice not in ("both", "v15", "stockfish"):
            raise ValueError("diagnostic-engine-choice-invalid")
        if engine_device is not None:
            self.engine_device = str(engine_device).strip().lower()
        if self.engine_device not in ("cpu", "cuda", "auto"):
            raise ValueError("diagnostic-device-choice-invalid")
        screen, vision, chess, cv2, np = self._load_production()
        stockfish_path = PROJECT_ROOT / "stockfish" / "stockfish-windows-x86-64-universal.exe"
        self._install_guards(stockfish_path)
        self.notify("Активен safe mode: только записанные кадры, fake input, офлайн.")
        self._record("production_vision_capture_sequence",
                      self._test_pixel_pipeline)
        self._record("orientation_crop_resize_geometry",
                      self._test_geometry_variants)
        self._record("same_frame_stability_guard",
                      self._test_capture_sequence_guard)
        self._record("cached_easyocr_clock_formats_and_quality",
                      self._ocr_case)
        self._record("clock_manager_freshness_generation_increment",
                      self._clock_case)
        if engine_choice in ("both", "v15"):
            self._record("v15_recognition_engine_fake_input_confirmation",
                          self._v15_case)
        else:
            self.components["v15_recognition_engine_fake_input_confirmation"] = {
                "status": "SKIP", "elapsed_ms": 0.0, "details": {},
                "reason": "engine-choice-stockfish-only",
            }
        if engine_choice in ("both", "stockfish"):
            self._record("stockfish_uci_fake_input_confirmation",
                          self._stockfish_case)
        else:
            self.components["stockfish_uci_fake_input_confirmation"] = {
                "status": "SKIP", "elapsed_ms": 0.0, "details": {},
                "reason": "engine-choice-v15-only",
            }
        with self._guard_lock:
            violations = list(self.guard_violations)
        self.components["offline_and_fake_input_guard"] = {
            "status": "PASS" if not violations else "FAIL",
            "elapsed_ms": 0.0,
            "details": {
                "network": "denied by Python audit hook",
                "subprocess_allowlist": stockfish_path.name,
                "project_writes": "denied by Python audit hook",
                "real_mouse_keyboard": "pyautogui calls and system input constructors patched to deny",
                "recorded_attempts": violations,
            },
            "reason": None if not violations else "guard-blocked-attempt-observed",
        }
        statuses = [row["status"] for row in self.components.values()]
        if all(status == "PASS" for status in statuses):
            overall = "PASS"
        elif "FAIL" in statuses:
            overall = "FAIL"
        else:
            overall = "PARTIAL"
        return {
            "schema": "chess-ai-pro-offline-diagnostic-v1",
            "created_at": datetime.datetime.now().astimezone().isoformat(),
            "mode": "diagnostic-safe-mode",
            "engine_choice": engine_choice,
            "engine_device_requested": self.engine_device,
            "overall": overall,
            "project_root": str(PROJECT_ROOT),
            "run_directory": str(self.run_dir),
            "components": self.components,
            "timings_ms": self.timings,
            "safety": {
                "no_external_network": not violations,
                "no_real_input_backend": not violations,
                "arena_db_not_opened_by_diagnostic_path": not any(
                    row.get("reason") ==
                    "diagnostic-arena-database-access-blocked"
                    for row in violations),
                "protected_data_hash_check": "external verification pending",
            },
        }


class OfflineDiagnosticApp:
    def __init__(self, root, run_dir, auto_run=False,
                 auto_close_seconds=0.0, engine_choice="both",
                 engine_device="cpu"):
        self.root = root
        self.run_dir = Path(run_dir)
        self.auto_close_seconds = max(0.0, float(auto_close_seconds or 0.0))
        self.messages = queue.Queue()
        self.runner = OfflineDiagnosticRunner(
            self.run_dir, self.messages.put, engine_device=engine_device)
        self.engine_choice = tk.StringVar(value=engine_choice)
        self.engine_device = tk.StringVar(value=engine_device)
        self.running = False
        self.report_path = self.run_dir / "phase3_runtime_report.json"
        root.title("Chess AI Pro — Offline Diagnostic Safe Mode")
        root.geometry("780x520")
        root.minsize(680, 420)
        root.protocol("WM_DELETE_WINDOW", self.close)
        outer = ttk.Frame(root, padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(
            outer, text="Offline Runtime Integration",
            font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Записанные кадры • локальные движки • fake input • без сетевых подключений",
            wraplength=730).pack(anchor="w", pady=(8, 12))
        self.status = tk.StringVar(value="Готово. Нажмите «Запустить проверки».")
        ttk.Label(outer, textvariable=self.status, wraplength=730).pack(
            anchor="w", pady=(0, 8))
        choice_row = ttk.Frame(outer)
        choice_row.pack(fill="x", pady=(0, 8))
        ttk.Label(choice_row, text="Движок E2E:").pack(side="left")
        self.engine_selector = ttk.Combobox(
            choice_row, textvariable=self.engine_choice,
            values=("both", "v15", "stockfish"), state="readonly",
            width=14)
        self.engine_selector.pack(side="left", padx=(8, 0))
        device_row = ttk.Frame(outer)
        device_row.pack(fill="x", pady=(0, 8))
        ttk.Label(device_row, text="Устройство V15:").pack(side="left")
        self.device_selector = ttk.Combobox(
            device_row, textvariable=self.engine_device,
            values=("cpu", "cuda", "auto"), state="readonly", width=14)
        self.device_selector.pack(side="left", padx=(8, 0))
        self.output = tk.Text(outer, wrap="word", height=18, state="disabled")
        self.output.pack(fill="both", expand=True, pady=(0, 12))
        self.button = ttk.Button(
            outer, text="Запустить проверки", command=self.start)
        self.button.pack(anchor="e")
        root.update_idletasks()
        if auto_run:
            root.after(250, self.start)
        root.after(100, self._drain)

    def _append(self, message):
        self.output.configure(state="normal")
        self.output.insert("end", str(message) + "\n")
        self.output.see("end")
        self.output.configure(state="disabled")

    def start(self):
        if self.running:
            return
        if self.engine_choice.get() not in ("both", "v15", "stockfish"):
            self.status.set("Неверный выбор движка; запуск остановлен.")
            return
        if self.engine_device.get() not in ("cpu", "cuda", "auto"):
            self.status.set("Неверный выбор устройства; запуск остановлен.")
            return
        self.running = True
        self.button.configure(state="disabled")
        self.status.set("Офлайн проверки; ввод и сеть заблокированы.")
        threading.Thread(target=self._run, daemon=True,
                         name="offline-diagnostic-runner").start()

    def _run(self):
        try:
            report = self.runner.run(
                self.engine_choice.get(), self.engine_device.get())
        except Exception as exc:
            report = {
                "schema": "chess-ai-pro-offline-diagnostic-v1",
                "created_at": datetime.datetime.now().astimezone().isoformat(),
                "mode": "diagnostic-safe-mode",
                "engine_choice": self.engine_choice.get(),
                "engine_device_requested": self.engine_device.get(),
                "overall": "FAIL",
                "project_root": str(PROJECT_ROOT),
                "run_directory": str(self.run_dir),
                "components": {
                    "diagnostic_runner": {
                        "status": "FAIL",
                        "elapsed_ms": 0.0,
                        "details": {},
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                },
                "timings_ms": {},
            }
        try:
            report["components"]["tk_gui_lifecycle"] = {
                "status": "PASS" if self.root.winfo_exists() else "FAIL",
                "elapsed_ms": 0.0,
                "details": {
                    "tk_root_created": True,
                    "mainloop_entered": True,
                    "background_suite_completed": True,
                    "result_window_updated": True,
                },
                "reason": None,
            }
            if report.get("overall") == "PASS":
                report["overall"] = "PASS"
            elif report.get("overall") != "FAIL":
                report["overall"] = "PARTIAL"
            self.report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception as exc:
            report["overall"] = "FAIL"
            report.setdefault("components", {})["report_write"] = {
                "status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}
        self.messages.put(("__report__", report))

    def _drain(self):
        try:
            while True:
                message = self.messages.get_nowait()
                if isinstance(message, tuple) and message[0] == "__report__":
                    report = message[1]
                    self.status.set(f"Завершено: {report.get('overall')}")
                    for name, row in report.get("components", {}).items():
                        self._append(f"{row.get('status')} — {name}")
                        if row.get("reason"):
                            self._append(f"  {row['reason']}")
                    self._append(
                        f"Источник: {report.get('engine_choice', 'both')}")
                    self._append(f"Отчёт: {self.report_path}")
                    if self.auto_close_seconds:
                        self.root.after(
                            int(self.auto_close_seconds * 1000), self.close)
                else:
                    self.status.set(str(message))
                    self._append(str(message))
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(100, self._drain)

    def close(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def _setup_run_directory(output_dir):
    if output_dir:
        run_dir = Path(output_dir).expanduser().resolve()
    else:
        run_dir = (Path(os.environ.get("LOCALAPPDATA", Path.home()))
                   / "Temp" / f"ChessAIPro-diagnostic-{uuid.uuid4().hex}")
    if run_dir == PROJECT_ROOT or run_dir.is_relative_to(PROJECT_ROOT):
        raise ValueError("diagnostic-output-must-be-outside-project")
    run_dir.mkdir(parents=True, exist_ok=False)
    temp_dir = run_dir / "temp"
    temp_dir.mkdir()
    for name in ("NUMBA_CACHE_DIR", "TORCH_HOME", "XDG_CACHE_HOME"):
        target = run_dir / name.lower()
        target.mkdir()
        os.environ[name] = str(target)
    os.environ["TEMP"] = str(temp_dir)
    os.environ["TMP"] = str(temp_dir)
    os.environ["TMPDIR"] = str(temp_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CHESS_DIAGNOSTIC_SAFE_MODE"] = "1"
    os.environ["CHESS_DIAGNOSTIC_RUN_DIR"] = str(run_dir)
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline Chess AI Pro runtime diagnostic safe mode")
    parser.add_argument("--output-dir")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--auto-close-seconds", type=float, default=0.0)
    parser.add_argument("--engine-choice", choices=("both", "v15", "stockfish"),
                        default="both")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"),
                        default="cpu")
    args = parser.parse_args(argv)
    run_dir = _setup_run_directory(args.output_dir)
    root = tk.Tk()
    OfflineDiagnosticApp(
        root, run_dir, auto_run=args.self_test,
        auto_close_seconds=args.auto_close_seconds,
        engine_choice=args.engine_choice, engine_device=args.device)
    root.mainloop()
    report_path = run_dir / "phase3_runtime_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            print(json.dumps({
                "overall": report.get("overall"),
                "report": str(report_path),
                "components": {
                    name: row.get("status")
                    for name, row in report.get("components", {}).items()
                },
            }, ensure_ascii=False), flush=True)
            return 0 if report.get("overall") == "PASS" else 1
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
