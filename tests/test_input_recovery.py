import json
import os
import threading
import tempfile
import time
import unittest
from types import SimpleNamespace

import chess
import cv2
import numpy as np
from unittest.mock import Mock, call, patch

from screen_autoplay import (
    BoardGeometry,
    DEFAULT_PROFILE,
    PROFILES,
    FailureCooldown,
    FrameBroker,
    LegalRoiTracker,
    NativeInput,
    RealtimeController,
    ScreenAutoPlayer,
    ScreenState,
    TimingLedger,
    extract_roi,
)
from tests.test_realtime_recovery_regressions import (
    GEOMETRY,
    make_controller,
    make_tracker,
    mock_player,
    render,
)


class BoardWindowOwnershipTests(unittest.TestCase):
    def player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = False
        player.dry_click = False
        player.geom = BoardGeometry(100, 100, 640)
        player._detected_board_hwnd = 77
        player._capture_to_input_xy = lambda x, y: (round(x), round(y))
        player._diag_error = lambda *args, **kwargs: None
        return player

    def test_visible_board_window_accepts_input_when_launcher_is_foreground(self):
        player = self.player()
        with patch("screen_autoplay.sys.platform", "win32"), \
                patch("screen_autoplay.hwnd_at_point", return_value=77):
            self.assertTrue(player._input_window_ready())

    def test_board_window_ownership_rejects_an_occluded_square(self):
        player = self.player()
        owners = [77, 77, 77, 77, 77, 77, 88]
        with patch("screen_autoplay.sys.platform", "win32"), \
                patch("screen_autoplay.hwnd_at_point", side_effect=owners):
            self.assertFalse(player._input_window_ready([(300, 300), (400, 400)]))


def live_controller(board, screen_fn, engine_move, click_mode="clicks"):
    import screen_autoplay as rt
    player, events = mock_player(board.copy(stack=True))
    player.click_mode = click_mode
    engine = object()
    player.stockfish = engine
    player._sf_lock = threading.Lock()
    controller = make_controller(player, make_tracker(board))
    controller.search = SimpleNamespace(
        engine=engine, choose=lambda *a, **kwargs: (engine_move, {"depth": 8}))
    clicks, drags, escs = [], [], []
    controller.input = SimpleNamespace(
        window_identity=lambda: ("w1",),
        click=lambda x, y: clicks.append((x, y)),
        drag=lambda s, d: drags.append((s, d)),
        esc=lambda: escs.append(1))
    controller.turn_detected_ns = time.perf_counter_ns()
    controller._no_effect_streak = 0
    controller._no_effect_rev = None
    controller._force_drag = False
    controller._force_drag_rev = None
    calls = {"n": 0}

    def fake_fresh(timeout=0.2):
        calls["n"] += 1
        roi = screen_fn(calls["n"])
        return SimpleNamespace(roi=roi, capture_seq=calls["n"],
                               capture_started_ns=time.perf_counter_ns(),
                               content_rev=calls["n"],
                               geometry_version=(0, 0, 384),
                               age=lambda: 0.001)

    controller.fresh = fake_fresh
    saved = (rt.hwnd_at_point, rt.hwnd_title)
    rt.hwnd_at_point = lambda x, y: 424242
    return controller, player, clicks, drags, escs, events, saved, rt


def restore(saved, rt):
    rt.hwnd_at_point = saved[0]
    rt.hwnd_title = saved[1]


class TestLogScenarioE2E4(unittest.TestCase):
    def test_single_static_frame_never_confirms(self):
        board = chess.Board()
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        move = chess.Move.from_uci("e2e4")
        calls = {"n": 0}

        def one_frame(timeout=0.2):
            calls["n"] += 1
            if calls["n"] > 1:
                return None
            return SimpleNamespace(roi=render(board), capture_seq=1,
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=1,
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = one_frame
        kind, transition, features = controller.verify(
            move, time.perf_counter_ns() + 300_000_000)
        self.assertIsNone(transition)
        self.assertIsNone(kind)
        self.assertEqual(player.board.fen(), board.fen())

    def test_repeated_source_missing_hits_safe_hold(self):
        import screen_autoplay as rt
        board = chess.Board()
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        controller.cooldown = FailureCooldown()
        controller._cooldown_wait = lambda reason: True
        controller.pending = {"move": chess.Move.from_uci("e2e4"), "info": {},
                              "revision": 1, "fen": board.fen(),
                              "at_ns": time.perf_counter_ns()}
        recoveries = []
        controller._recover_or_give_up = lambda reason: recoveries.append(reason) or True
        controller._save_input_debug = lambda tag: None
        holds = 0
        for _ in range(30):
            decision = controller._handle_block_wait("preinput_source_missing", 1)
            self.assertEqual(decision, "continue")
            if any("SAFE-HOLD" in m for m in events):
                holds += 1
                events.clear()
        self.assertEqual(holds, 1)
        self.assertIsNone(controller.pending)
        self.assertTrue(any("input-safe-hold" in r for r in recoveries))
        self.assertIn("preinput_source_missing", player._input_hold_reason)

    def test_no_highlight_success_still_confirms(self):
        board = chess.Board()
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        start_roi = render(board)
        after_roi = render(after)
        setup = live_controller(board, lambda n: start_roi if n <= 2 else after_roi,
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        try:
            self.assertTrue(controller.execute())
            self.assertEqual(player.board.fen(), after.fen())
            self.assertEqual(len(clicks), 1)
            self.assertFalse(bool(getattr(controller, "_selection_proven", False)))
        finally:
            restore(saved, rt)

    def test_native_fen_confirms_capture_with_ambiguous_highlight_identity(self):
        import screen_autoplay as rt
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        start_roi = render(board)
        after_roi = render(after)
        player, events = mock_player(board.copy(stack=True))
        engine = object()
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = SimpleNamespace(
            engine=engine,
            choose=lambda *args, **kwargs: (move, {"depth": 1, "score_mate": 1,
                                                   "reason": "mate-found"}))
        controller.tactical_safety_check = lambda *args: (True, "safe")
        controller.turn_detected_ns = time.perf_counter_ns()
        controller._no_effect_streak = 0
        controller._no_effect_rev = None
        controller._force_drag = False
        controller._force_drag_rev = None
        controller.can_click = lambda points=None: True
        controller.coordinates[move.from_square] = (100, 100)
        controller.coordinates[move.to_square] = (200, 200)
        source_samples = len(controller.tracker.atlas["Q"])
        state = {"selected": False, "moved": False, "frames": 0}
        clicks = []

        def click(x, y):
            clicks.append((x, y))
            if (x, y) == controller.coordinates[move.from_square]:
                state["selected"] = True
            elif state["selected"] and (x, y) == controller.coordinates[move.to_square]:
                state["moved"] = True

        controller.input.click = click
        drags = []

        def drag(source, destination):
            drags.append((source, destination))
            state["moved"] = True

        controller.input.drag = drag

        def fresh(timeout=0.2):
            state["frames"] += 1
            controller.seq = state["frames"]
            return SimpleNamespace(
                roi=after_roi if state["moved"] else start_roi,
                capture_seq=state["frames"],
                capture_started_ns=time.perf_counter_ns(),
                content_rev=state["frames"],
                geometry_version=(0, 0, 384),
                age=lambda: 0.001)

        controller.fresh = fresh
        native = SimpleNamespace(
            game_id="game-local",
            fetch_state=lambda: {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6 if state["moved"] else 5,
                "revision": 6 if state["moved"] else 5,
                "fen": after.fen() if state["moved"] else board.fen(),
            })
        player._native_adapter = lambda: native
        original_extract = rt.extract_roi

        def ambiguous_highlight(roi, flipped=False):
            features = original_extract(roi, flipped)
            if (float(features.texture[move.from_square])
                    < controller.tracker.empty_threshold
                    and float(features.texture[move.to_square])
                    >= controller.tracker.empty_threshold):
                features.pixels[move.to_square] = controller.tracker.atlas["p"][0].copy()
            return features

        with patch.object(rt, "extract_roi", side_effect=ambiguous_highlight):
            self.assertTrue(controller.execute(),
                            (controller._last_execute_block, events, clicks, state))
        self.assertEqual(player.board.fen(), after.fen())
        self.assertEqual(clicks, [(100, 100), (200, 200)])
        self.assertEqual(drags, [])
        self.assertTrue(player.board.is_checkmate())
        self.assertEqual(len(controller.tracker.atlas["Q"]), source_samples)
        self.assertTrue(any("native-screen transition confirmed g6g7" in message
                            for message in events))

    def test_native_fen_does_not_confirm_when_screen_occupancy_disagrees(self):
        import screen_autoplay as rt
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        controller._last_input_issued_proof = (0, controller.tracker.revision,
                                               board.fen(), move.uci())
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(board), capture_seq=1,
            geometry_version=(0, 0, 384), age=lambda: 0.001)
        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local",
            fetch_state=lambda: {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            })
        self.assertIsNone(controller._native_screen_confirmed_transition(
            move, controller.tracker.revision, board))
        self.assertEqual(player.board.fen(), board.fen())

    def test_native_fen_with_mismatched_session_does_not_confirm_screen_move(self):
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        controller._last_input_issued_proof = (0, controller.tracker.revision,
                                               board.fen(), move.uci())
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(after), capture_seq=1,
            geometry_version=(0, 0, 384), age=lambda: 0.001)
        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local",
            fetch_state=lambda: {
                "game_id": "game-local",
                "session_token": "other-session",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            })
        self.assertIsNone(controller._native_screen_confirmed_transition(
            move, controller.tracker.revision, board))
        self.assertEqual(player.board.fen(), board.fen())

    def test_native_screen_transition_rejected_when_generation_changes_during_fetch(self):
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._match_generation = 0
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        controller._last_input_issued_proof = (0, revision, board.fen(), move.uci())
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(after), capture_seq=1,
            geometry_version=(0, 0, 384), age=lambda: 0.001)

        def fetch_state():
            player._match_generation = 1
            return {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            }

        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local", fetch_state=fetch_state)
        self.assertIsNone(controller._native_screen_confirmed_transition(
            move, revision, board))
        self.assertEqual(player.board.fen(), board.fen())

    def test_native_screen_transition_rejected_when_stopped_during_fetch(self):
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._match_generation = 0
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        controller._last_input_issued_proof = (0, revision, board.fen(), move.uci())
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(after), capture_seq=1,
            geometry_version=(0, 0, 384), age=lambda: 0.001)

        def fetch_state():
            player.stop_event.set()
            return {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            }

        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local", fetch_state=fetch_state)
        self.assertIsNone(controller._native_screen_confirmed_transition(
            move, revision, board))
        self.assertEqual(player.board.fen(), board.fen())

    def test_trusted_native_commit_rejected_when_stopped_during_fetch(self):
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._match_generation = 0
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        controller._last_input_issued_proof = (0, revision, board.fen(), move.uci())
        transition = next(item for item in controller.tracker.transitions
                          if item.move == move and item.fen == after.fen())
        features = extract_roi(render(after))

        def fetch_state():
            player.stop_event.set()
            return {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            }

        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local", fetch_state=fetch_state)
        self.assertFalse(controller.commit(
            transition, features, own=True, trusted_native=True))
        self.assertEqual(player.board.fen(), board.fen())

    def test_stop_waits_for_inflight_board_commit(self):
        board = chess.Board("7k/5ppp/6Q1/8/8/8/8/6RK w - - 0 1")
        move = chess.Move.from_uci("g6g7")
        after = board.copy(stack=True)
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player._board_lock = threading.RLock()
        player._match_generation = 0
        player._native_game_id = "game-local"
        player._native_session_token = "session-local"
        player._native_server_revision = 5
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        controller._last_input_issued_proof = (0, revision, board.fen(), move.uci())
        transition = next(item for item in controller.tracker.transitions
                          if item.move == move and item.fen == after.fen())
        features = extract_roi(render(after))
        player._native_adapter = lambda: SimpleNamespace(
            game_id="game-local",
            fetch_state=lambda: {
                "game_id": "game-local",
                "session_token": "session-local",
                "server_revision": 6,
                "revision": 6,
                "fen": after.fen(),
            })
        push_entered = threading.Event()
        release_push = threading.Event()
        stop_finished = threading.Event()
        commit_result = []

        def blocked_push(candidate):
            push_entered.set()
            if not release_push.wait(2):
                return False
            player.board.push(candidate)
            return True

        player._board_push = blocked_push
        commit_thread = threading.Thread(
            target=lambda: commit_result.append(controller.commit(
                transition, features, own=True, trusted_native=True)))
        commit_thread.start()
        self.assertTrue(push_entered.wait(1))

        def stop_player():
            ScreenAutoPlayer.stop(player)
            stop_finished.set()

        stop_thread = threading.Thread(target=stop_player)
        stop_thread.start()
        try:
            self.assertFalse(stop_finished.wait(0.05))
            self.assertFalse(player.stop_event.is_set())
        finally:
            release_push.set()
            commit_thread.join(2)
            stop_thread.join(2)
        self.assertFalse(commit_thread.is_alive())
        self.assertFalse(stop_thread.is_alive())
        self.assertEqual(commit_result, [True])
        self.assertTrue(player.stop_event.is_set())
        self.assertEqual(player.board.fen(), after.fen())

    def test_unconfirmed_input_queues_only_one_retry_after_no_move_proof(self):
        board = chess.Board()
        start_roi = render(board)
        move = chess.Move.from_uci("e2e4")
        setup = live_controller(board, lambda n: start_roi, move,
                                click_mode="drag")
        controller, player, clicks, drags, escs, events, saved, rt = setup
        controller._normalize_click_mode = None
        try:
            self.assertFalse(controller.execute())
            self.assertEqual(player.board.fen(), board.fen())
            self.assertEqual(controller.pending.get("move"), move)
            self.assertEqual(controller._last_execute_block,
                             "input-uncertain-retry")
            sent = len(clicks) + len(drags)
            self.assertFalse(controller.execute())
            after_retry = len(clicks) + len(drags)
            self.assertEqual(after_retry, sent + 1)
            self.assertFalse(controller.execute())
            self.assertEqual(len(clicks) + len(drags), after_retry)
        finally:
            restore(saved, rt)

    def test_delayed_click_adopted_without_reclick(self):
        board = chess.Board()
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        start_roi = render(board)
        after_roi = render(after)
        setup = live_controller(board, lambda n: start_roi if n <= 2 else after_roi,
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        try:
            self.assertTrue(controller.execute())
            self.assertEqual(player.board.fen(), after.fen())
            self.assertEqual(clicks, [(10, 10)])
            self.assertEqual(drags, [])
        finally:
            restore(saved, rt)

    def test_selection_fallback_records_underlying_os_error(self):
        board = chess.Board()
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        controller._pending_fen_for_revision = lambda value: board.fen()
        controller.fresh = lambda timeout=0.2: SimpleNamespace(roi=render(board))
        controller.can_click = lambda points: True

        def fail_drag(source, destination):
            raise OSError("injected display access denied")

        controller.input.drag = fail_drag
        moved = controller._safe_drag_for_unseen_selection(
            chess.Move.from_uci("e2e4"), revision, (120, 312), (168, 216))
        self.assertFalse(moved)
        self.assertIn("OSError:injected display access denied",
                      controller._last_execute_block)

    def test_unseen_selection_uses_guarded_destination_click(self):
        board = chess.Board()
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        move = chess.Move.from_uci("e2e4")
        destination = (168, 216)
        clicks = []
        drags = []
        player._match_generation = 0
        controller.pending = {"move": move, "revision": revision,
                              "fen": board.fen(), "gen": 0}
        controller.tracker.revision += 1
        controller._pending_fen_for_revision = lambda value: board.fen()
        controller.fresh = lambda timeout=0.2: SimpleNamespace(roi=render(board))
        controller.can_click = lambda points: True
        controller.input.click = lambda *point: clicks.append(point)
        controller.input.drag = lambda source, target: drags.append((source, target))

        moved = controller._safe_click_for_unseen_selection(
            move, revision, (120, 312), destination)

        self.assertTrue(moved)
        self.assertEqual(clicks, [destination])
        self.assertEqual(drags, [])
        logged = " ".join(events)
        self.assertIn("guarded destination click fallback sent", logged)

    def test_unseen_selection_blocks_changed_position(self):
        board = chess.Board()
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        revision = controller.tracker.revision
        move = chess.Move.from_uci("e2e4")
        player._match_generation = 0
        controller.pending = {"move": move, "revision": revision,
                              "fen": board.fen(), "gen": 0}
        controller.tracker.revision += 1
        controller.tracker.board.push_uci("d2d4")
        controller._pending_fen_for_revision = lambda value: board.fen()
        clicks = []
        controller.input.click = lambda *point: clicks.append(point)

        moved = controller._safe_click_for_unseen_selection(
            move, revision, (120, 312), (168, 216))

        self.assertFalse(moved)
        self.assertEqual(clicks, [])
        self.assertEqual(controller._last_execute_block,
                         "selection-position-changed")

    def test_input_retry_limit_stops_clicks(self):
        board = chess.Board()
        start_roi = render(board)
        setup = live_controller(board, lambda n: start_roi,
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        try:
            for _ in range(3):
                self.assertFalse(controller.execute())
            before = len(clicks)
            with patch.object(controller, "_uncertain_hold_escalate",
                               return_value=False):
                for _ in range(5):
                    self.assertFalse(controller.execute())
            self.assertIn(controller._last_execute_block,
                          ("input-uncertain-hold", "uncertain-moved-reverify",
                           "own_transition_not_seen"))
            self.assertEqual(len(clicks), before)
            self.assertGreater(len(drags), 0)
            self.assertTrue(any("INPUT_UNCERTAIN" in m for m in events))
        finally:
            restore(saved, rt)


class TestUncertainRetryPlacement(unittest.TestCase):
    def test_native_escape_emits_keyboard_input_events(self):
        events = []
        input_driver = NativeInput.__new__(NativeInput)
        input_driver._send = lambda batch: events.extend(batch)

        input_driver.esc()

        self.assertEqual([event.type for event in events], [1, 1])
        self.assertEqual([event.ki.wVk for event in events], [0x1B, 0x1B])
        self.assertEqual([event.ki.dwFlags for event in events], [0, 2])

    def _highlight_last_move(self, image):
        square = chess.B6
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        row, column = 7 - rank, file
        x, y = column * 48, row * 48
        cv2.circle(image, (x + 24, y + 23), 12, (0, 255, 0), 2)
        return image

    def _overlay_source_cursor(self, image, move, board):
        square = move.from_square
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        row, column = 7 - rank, file
        x, y = column * 48, row * 48
        source_roi = image[row * 48:(row + 1) * 48,
                           column * 48:(column + 1) * 48]
        selected_tint = np.full_like(source_roi, (70, 155, 70))
        cv2.addWeighted(source_roi, 0.65, selected_tint, 0.35, 0, source_roi)
        cv2.circle(image, (x + 24, y + 24), 9, (0, 255, 0), -1)
        return self._overlay_legal_destinations(image, move, board)

    def _overlay_legal_destinations(self, image, move, board):
        for candidate in board.legal_moves:
            if candidate.from_square != move.from_square:
                continue
            file = chess.square_file(candidate.to_square)
            rank = chess.square_rank(candidate.to_square)
            row, column = 7 - rank, file
            x, y = column * 48, row * 48
            cv2.circle(image, (x + 24, y + 24), 6, (255, 255, 255), -1)
        return image

    def test_highlighted_unchanged_position_remains_provable(self):
        board = chess.Board()
        for uci in ("e2e4", "c7c6", "b1c3", "g8f6", "d2d4", "d8b6"):
            board.push_uci(uci)
        move = chess.Move.from_uci("e4e5")
        tracker = make_tracker(board)
        image = self._highlight_last_move(render(board))
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=image, capture_seq=1, geometry_version=(0, 0, 384), age=lambda: 0.01)
        features = extract_roi(image)

        self.assertTrue(tracker.theme_matches(features))
        self.assertFalse(controller._same_position_before_move(features, board, move))
        self.assertTrue(controller._same_placement_before_move(features, board, move))
        verdict, detail = controller._input_uncertain_diagnose(
            move, tracker.revision, board)
        self.assertEqual(verdict, "NOT_MOVED")
        self.assertTrue(detail.get("placement_unchanged"))

    def test_source_cursor_occlusion_does_not_override_exact_placement(self):
        board = chess.Board()
        for uci in ("e2e4", "c7c6", "b1c3", "g8f6", "d2d4", "d8b6"):
            board.push_uci(uci)
        move = chess.Move.from_uci("e4e5")
        tracker = make_tracker(board)
        image = self._overlay_source_cursor(
            self._highlight_last_move(render(board)), move, board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._selection_baseline_roi = render(board)
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=image, capture_seq=1, geometry_version=(0, 0, 384), age=lambda: 0.01)
        features = extract_roi(image)

        self.assertFalse(tracker.piece_identity_matches(
            "P", features.pixels[move.from_square]))
        self.assertFalse(controller._same_position_before_move(features, board, move))
        self.assertTrue(controller._same_placement_before_move(features, board, move))
        verdict, detail = controller._input_uncertain_diagnose(
            move, tracker.revision, board)
        self.assertEqual(verdict, "NOT_MOVED")
        self.assertFalse(detail.get("src_ours"))
        self.assertTrue(detail.get("placement_unchanged"))
        self.assertTrue(detail.get("source_selected"))

    def test_destination_markers_without_source_highlight_do_not_prove_selection(self):
        board = chess.Board()
        for uci in ("e2e4", "c7c6", "b1c3", "g8f6", "d2d4", "d8b6"):
            board.push_uci(uci)
        move = chess.Move.from_uci("e4e5")
        tracker = make_tracker(board)
        image = self._overlay_legal_destinations(
            self._highlight_last_move(render(board)), move, board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._selection_baseline_roi = render(board)
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=image, capture_seq=1, geometry_version=(0, 0, 384), age=lambda: 0.01)
        features = extract_roi(image)

        self.assertFalse(controller.source_selection_visible(features, move))
        self.assertFalse(controller._selection_markers_visible(image, move))
        verdict, detail = controller._input_uncertain_diagnose(
            move, tracker.revision, board)
        self.assertEqual(verdict, "NOT_MOVED")
        self.assertFalse(detail.get("source_selected"))

    def _selected_g1f3_case(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("c7c5")
        move = chess.Move.from_uci("g1f3")
        tracker = make_tracker(board)
        image = self._overlay_source_cursor(render(board), move, board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._selection_baseline_roi = render(board)
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": board.fen(), "gen": 0}
        features = extract_roi(image)
        features.texture[move.from_square] = tracker.empty_threshold - .001
        for candidate in board.legal_moves:
            if (candidate.from_square == move.from_square
                    and board.piece_at(candidate.to_square) is None):
                features.texture[candidate.to_square] = (
                    tracker.empty_threshold + .001)
        return board, move, tracker, controller, image, features

    def test_selected_source_proves_position_with_marker_occupancy_changes(self):
        board, move, tracker, controller, image, features = (
            self._selected_g1f3_case())

        self.assertTrue(controller._selection_markers_visible(image, move))
        self.assertFalse(tracker.occupancy_agrees(move.from_square, features))
        self.assertTrue(controller._selected_source_position_unchanged(
            features, image, move, tracker.revision))

    def test_source_center_glow_and_legal_markers_prove_selection(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        tracker = make_tracker(board)
        baseline = render(board)
        image = baseline.copy()
        file = chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        row, column = 7 - rank, file
        image[row * 48 + 14:row * 48 + 34,
              column * 48 + 14:column * 48 + 34] = (70, 150, 70)
        image = self._overlay_legal_destinations(image, move, board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._selection_baseline_roi = baseline
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": board.fen(), "gen": 0}
        features = extract_roi(image)

        self.assertLessEqual(
            abs(float(features.backgrounds[move.from_square])
                - float(tracker.baseline.backgrounds[move.from_square])), 8)
        self.assertTrue(controller._selection_markers_visible(image, move))
        self.assertTrue(controller._selected_source_position_unchanged(
            features, image, move, tracker.revision))

    def test_selected_source_still_rejects_unrelated_occupancy_change(self):
        board, move, tracker, controller, image, features = (
            self._selected_g1f3_case())
        features.texture[chess.A3] = tracker.empty_threshold + .001

        self.assertFalse(controller._selected_source_position_unchanged(
            features, image, move, tracker.revision))

    def test_selected_source_rejects_piece_on_a_legal_target(self):
        board, move, tracker, controller, image, features = (
            self._selected_g1f3_case())
        unselected = extract_roi(render(board))
        features.pixels[move.to_square] = unselected.pixels[move.from_square]
        features.texture[move.to_square] = tracker.empty_threshold + .1
        occupied_roi = image.copy()
        file = chess.square_file(move.to_square)
        rank = chess.square_rank(move.to_square)
        row, column = 7 - rank, file
        cv2.circle(occupied_roi, (column * 48 + 24, row * 48 + 24),
                   14, (20, 20, 20), -1)

        self.assertTrue(tracker.piece_identity_matches(
            "N", features.pixels[move.to_square]))
        self.assertFalse(controller._selected_source_position_unchanged(
            features, occupied_roi, move, tracker.revision))

    def test_source_highlight_uses_preinput_baseline_with_hint_overlay(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        move = chess.Move.from_uci("e2e4")
        baseline = render(board)
        cv2.arrowedLine(baseline, (24, 360), (44, 340), (0, 255, 80), 6,
                        tipLength=.45)
        selected = baseline.copy()
        file = chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        row, column = 7 - rank, file
        cell = selected[row * 48:(row + 1) * 48,
                        column * 48:(column + 1) * 48]
        background = (cell[:, :, 0] == cell[:, :, 1]) & (
            cell[:, :, 1] == cell[:, :, 2]) & (
            (cell[:, :, 0] == 145) | (cell[:, :, 0] == 190))
        tint = np.full_like(cell, (70, 155, 70))
        blended = cv2.addWeighted(cell, .65, tint, .35, 0)
        cell[background] = blended[background]
        controller._selection_baseline_roi = baseline
        controller._selection_cursor_parked_rev = tracker.revision
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": board.fen(), "gen": 0}
        player._match_generation = 0
        features = extract_roi(selected)
        original_match = tracker.piece_identity_matches
        tracker.piece_identity_matches = lambda symbol, pixels: (
            False if symbol == "R" and np.array_equal(
                pixels, features.pixels[chess.A1])
            else original_match(symbol, pixels))

        self.assertFalse(controller.source_selection_visible(
            features, move, board))
        self.assertFalse(controller._selection_markers_visible(
            selected, move, board))
        self.assertGreater(tracker.deltas(features)[chess.A1], .035)
        self.assertTrue(controller._source_selection_background_visible(
            features, selected, move, tracker.revision),
            f"background={controller._last_source_selection_background_reason}; "
            f"theme={tracker.theme_matches(features)}; "
            f"occupancy={set(np.flatnonzero(features.texture >= tracker.empty_threshold)) ^ set(board.piece_map())}")
        proved = controller._selected_source_position_unchanged(
            features, selected, move, tracker.revision,
            allow_source_background=True)
        self.assertTrue(proved,
                        f"proof={controller._last_selection_proof_reason}; "
                        f"overlay={getattr(controller, '_last_selection_overlay_reason', None)}; "
                        f"background={controller._last_source_selection_background_reason}; "
                        f"destination={getattr(controller, '_last_selection_detail', None)}")

    def test_source_highlight_rejects_new_unrelated_square_change(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        move = chess.Move.from_uci("e2e4")
        baseline = render(board)
        selected = baseline.copy()
        file = chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        row, column = 7 - rank, file
        cell = selected[row * 48:(row + 1) * 48,
                        column * 48:(column + 1) * 48]
        background = (cell[:, :, 0] == cell[:, :, 1]) & (
            cell[:, :, 1] == cell[:, :, 2]) & (
            (cell[:, :, 0] == 145) | (cell[:, :, 0] == 190))
        tint = np.full_like(cell, (70, 155, 70))
        blended = cv2.addWeighted(cell, .65, tint, .35, 0)
        cell[background] = blended[background]
        cv2.circle(selected, (24, 360), 8, (15, 15, 15), -1)
        controller._selection_baseline_roi = baseline
        controller._selection_cursor_parked_rev = tracker.revision
        features = extract_roi(selected)

        self.assertEqual(set(np.flatnonzero(
            features.texture >= tracker.empty_threshold)),
            set(board.piece_map()))
        self.assertFalse(controller._source_selection_background_visible(
            features, selected, move, tracker.revision))
        self.assertEqual(controller._last_source_selection_background_reason,
                         "unexpected-change:a1")

    def test_new_hint_arrow_does_not_change_live_occupancy_or_selection(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        baseline = render(board)
        selected = baseline.copy()
        file = chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        row, column = 7 - rank, file
        cell = selected[row * 48:(row + 1) * 48,
                        column * 48:(column + 1) * 48]
        background = (cell[:, :, 0] == cell[:, :, 1]) & (
            cell[:, :, 1] == cell[:, :, 2]) & (
            (cell[:, :, 0] == 145) | (cell[:, :, 0] == 190))
        tint = np.full_like(cell, (70, 155, 70))
        blended = cv2.addWeighted(cell, .65, tint, .35, 0)
        cell[background] = blended[background]
        selected = self._overlay_legal_destinations(selected, move, board)
        cv2.arrowedLine(selected, (336, 360), (360, 24), (0, 255, 80), 8,
                        tipLength=.45)
        controller._selection_baseline_roi = baseline
        controller._selection_cursor_parked_rev = tracker.revision
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": board.fen(), "gen": 0}
        player._match_generation = 0
        features = extract_roi(selected)

        self.assertEqual(set(np.flatnonzero(
            features.texture >= tracker.empty_threshold)),
            set(board.piece_map()))
        self.assertTrue(controller._selection_markers_visible(
            selected, move, board))
        self.assertTrue(controller._source_selection_background_visible(
            features, selected, move, tracker.revision),
            f"background={controller._last_source_selection_background_reason}; "
            f"theme={tracker.theme_matches(features)}; "
            f"occupancy={set(np.flatnonzero(features.texture >= tracker.empty_threshold)) ^ set(board.piece_map())}")
        self.assertTrue(controller._selected_source_position_unchanged(
            features, selected, move, tracker.revision,
            allow_source_background=True))

    def test_guarded_destination_click_accepts_selection_with_hint_overlay(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        tracker = make_tracker(board)
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        revision = tracker.revision
        baseline = render(board)
        cv2.arrowedLine(baseline, (24, 360), (44, 340), (0, 255, 80), 6,
                        tipLength=.45)
        selected = baseline.copy()
        file = chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        row, column = 7 - rank, file
        cell = selected[row * 48:(row + 1) * 48,
                        column * 48:(column + 1) * 48]
        background = (cell[:, :, 0] == cell[:, :, 1]) & (
            cell[:, :, 1] == cell[:, :, 2]) & (
            (cell[:, :, 0] == 145) | (cell[:, :, 0] == 190))
        tint = np.full_like(cell, (70, 155, 70))
        blended = cv2.addWeighted(cell, .65, tint, .35, 0)
        cell[background] = blended[background]
        controller.pending = {"move": move, "revision": revision,
                              "fen": board.fen(), "gen": 0}
        controller._selection_baseline_roi = baseline
        controller._selection_cursor_parked_rev = revision
        controller.geometry = lambda: tracker.geometry
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=selected, capture_seq=2, geometry_version=tracker.geometry,
            age=lambda: .01)
        controller.can_click = lambda points=None: True
        clicks = [(120, 312)]
        drags = []
        controller.input.click = lambda *point: clicks.append(point)
        controller.input.drag = lambda source, target: drags.append(
            (source, target))

        moved = controller._safe_click_for_unseen_selection(
            move, revision, (120, 312), (168, 216))

        self.assertTrue(moved)
        self.assertEqual(clicks, [(120, 312), (168, 216)])
        self.assertEqual(drags, [])
        self.assertIn("guarded destination click fallback sent", " ".join(events))

    def test_cursor_mismatch_gets_one_destination_click_after_selection_confirmation(self):
        board = chess.Board()
        for uci in ("e2e4", "c7c6", "b1c3", "g8f6", "d2d4", "d8b6"):
            board.push_uci(uci)
        move = chess.Move.from_uci("e4e5")
        current = {"board": board.copy(stack=True)}
        selected = {"value": False}

        def screen(_):
            image = render(current["board"])
            if selected["value"]:
                image = self._highlight_last_move(image)
                image = self._overlay_source_cursor(image, move, current["board"])
            return image

        setup = live_controller(board, screen, move)
        controller, player, clicks, drags, escs, events, saved, rt = setup
        player._match_generation = 1
        controller.can_click = lambda points=None: True

        def fail_click(x, y):
            clicks.append((x, y))
            if len(clicks) == 1:
                selected["value"] = True
                raise OSError("cursor-mismatch:target=(10,10)")
            current["board"].push(move)
            selected["value"] = False

        def clear_selection():
            escs.append(1)
            selected["value"] = False

        def complete_drag(source, destination):
            drags.append((source, destination))
            current["board"].push(move)

        controller.input.click = fail_click
        controller.input.esc = clear_selection
        controller.input.drag = complete_drag
        try:
            # Новое поведение: первый cursor-mismatch чинится немедленным
            # destination-кликом (нажатие уже было), а не тремя холостыми
            # циклами. Один лишний клик, ни одного drag/esc.
            self.assertTrue(controller.execute())
            self.assertEqual(len(clicks), 2)
            self.assertEqual(len(drags), 0)
            self.assertEqual(len(escs), 0)
            self.assertEqual(player.board.fen(), current["board"].fen())
            self.assertTrue(any("bounded retry" in message for message in events))
        finally:
            restore(saved, rt)

    def test_destination_retry_is_cancelled_when_selection_disappears_before_input(self):
        board = chess.Board()
        for uci in ("e2e4", "c7c6", "b1c3", "g8f6", "d2d4", "d8b6"):
            board.push_uci(uci)
        move = chess.Move.from_uci("e4e5")
        current = {"board": board.copy(stack=True)}
        selected = {"value": False}

        def screen(_):
            image = render(current["board"])
            if selected["value"]:
                image = self._highlight_last_move(image)
                image = self._overlay_source_cursor(image, move, current["board"])
            return image

        setup = live_controller(board, screen, move)
        controller, player, clicks, drags, escs, events, saved, rt = setup
        player._match_generation = 1
        controller.can_click = lambda points=None: True

        def fail_click(x, y):
            clicks.append((x, y))
            if len(clicks) == 1:
                selected["value"] = True
                raise OSError("cursor-mismatch:target=(10,10)")

        controller.input.click = fail_click
        verdict_calls = {"count": 0}

        def fresh_verdict(move, revision, position, pending):
            verdict_calls["count"] += 1
            return "NOT_MOVED", {
                "placement_unchanged": True,
                "source_selected": verdict_calls["count"] == 1,
            }

        controller._uncertain_retry_fresh_verdict = fresh_verdict
        try:
            results = [controller.execute() for _ in range(4)]
            self.assertEqual(results, [False, False, False, False])
            self.assertEqual(verdict_calls["count"], 3)
            # Один немедленный destination-клик после mismatch (новый
            # контракт), дальше — штатный hold без новых кликов.
            self.assertEqual(len(clicks), 2)
            self.assertEqual(len(drags), 0)
            self.assertEqual(len(escs), 0)
            self.assertEqual(player.board.fen(), board.fen())
            self.assertEqual(controller._last_execute_block, "input-uncertain-hold")
            self.assertTrue(any("source selection no longer visible" in message
                                for message in events))
        finally:
            restore(saved, rt)


class TestBackendFallback(unittest.TestCase):
    def _broker(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: None, stop,
                             log=lambda *a: None)
        return broker, stop

    def test_snapshot_backend_tagged(self):
        broker, stop = self._broker()
        try:
            canvas = np.zeros((64, 64, 4), np.uint8)
            roi = np.zeros((32, 32, 3), np.uint8)
            first = broker._publish(canvas, roi, (0, 0), (0, 0, 32), 1, backend="dxcam")
            second = broker._publish(canvas, roi, (0, 0), (0, 0, 32), 1, backend="mss")
            self.assertEqual(first.backend, "dxcam")
            self.assertEqual(second.backend, "mss")
            latest = broker.wait_after(first.capture_seq, 0.05)
            self.assertIsNotNone(latest)
            self.assertEqual(latest.backend, "mss")
        finally:
            stop.set()

    def test_stale_dxcam_frame_allows_fallback_without_disabling_dxcam(self):
        broker, stop = self._broker()
        broker.realtime = True
        broker.use_dxcam = True
        broker._dxcam_ensure = lambda region: True
        broker._dxcam_region = (0, 0, 256, 256)
        broker._mon_shape = (256, 256, 4)
        broker._dxcam_latest = (
            np.zeros((256, 256, 4), dtype=np.uint8),
            time.perf_counter_ns() - 61_000_000)
        try:
            shot = broker._dxcam_grab(
                {"left": 60, "top": 60, "width": 64, "height": 64})
            self.assertIsNone(shot)
            self.assertTrue(broker.use_dxcam)
        finally:
            stop.set()

    def test_high_rate_dxcam_reuses_fresh_latest_frame(self):
        broker, stop = self._broker()
        broker.realtime = True
        broker.use_dxcam = True
        broker._dxcam_ensure = lambda region: True
        broker._dxcam_region = (0, 0, 256, 256)
        broker._mon_shape = (256, 256, 4)
        broker._dxcam_video_mode = True
        broker._dxcam_seq = 1
        broker._dxcam_consumed_seq = 1
        broker._dxcam_latest = (
            np.zeros((256, 256, 4), dtype=np.uint8), time.perf_counter_ns())
        try:
            box = {"left": 60, "top": 60, "width": 64, "height": 64}
            self.assertIsNotNone(broker._dxcam_grab(box))
            self.assertIsNotNone(broker._dxcam_grab(box))
            self.assertTrue(broker.use_dxcam)
        finally:
            stop.set()


class TestExecutorSelection(unittest.TestCase):
    def test_click_click_retry_becomes_destination_only_if_selection_appears(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        setup = live_controller(board, lambda n: render(board), move)
        controller, player, clicks, drags, escs, events, saved, rt = setup
        revision = controller.tracker.revision
        player._match_generation = 1
        pending = {
            "move": move,
            "info": {},
            "revision": revision,
            "fen": board.fen(),
            "at_ns": time.perf_counter_ns(),
            "gen": 1,
            "watch_only": True,
        }
        controller.pending = pending
        controller._uncertain_seen = {
            "key": (revision, board.fen(), move.uci()),
            "verdict": "NOT_MOVED",
            "retried": False,
        }
        controller._watch_only_key = (revision, move.uci())
        controller._watch_only_streak = 3
        controller._input_attempt_rev = revision
        controller._input_attempt_count = 1
        controller._last_sent_input_mode = "drag"
        controller._input_uncertain_enter_or_hold = lambda *args: "retry"
        controller._preinput_gate = lambda *args: (True, False, "")
        controller._native_submit_move = lambda *args: None
        controller._park_cursor_for_vision = lambda *args: True
        controller.verify = lambda *args: (None, None, None)
        verdict_calls = {"count": 0}

        def fresh_verdict(move_arg, revision_arg, position_arg, pending_arg):
            verdict_calls["count"] += 1
            return "NOT_MOVED", {
                "placement_unchanged": True,
                "source_selected": verdict_calls["count"] == 2,
            }

        controller._uncertain_retry_fresh_verdict = fresh_verdict
        try:
            self.assertFalse(controller.execute())
            self.assertEqual(verdict_calls["count"], 2)
            self.assertEqual(clicks, [controller.coordinates[move.to_square]])
            self.assertEqual(drags, [])
            self.assertTrue(any("converted to destination click" in message
                                for message in events))
        finally:
            restore(saved, rt)

    def test_denied_without_proven_signal_proceeds(self):
        board = chess.Board()
        start_roi = render(board)
        setup = live_controller(board, lambda n: start_roi,
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        try:
            self.assertFalse(controller.execute())
            self.assertGreater(len(clicks), 0)
        finally:
            restore(saved, rt)

    def test_stale_selection_proof_does_not_repeat_source_click(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        after = board.copy(stack=False)
        after.push(move)
        start_roi = render(board)
        setup = live_controller(board, lambda n: start_roi,
                                move)
        controller, player, clicks, drags, escs, events, saved, rt = setup
        player._native_adapter_obj = object()
        controller._selection_proven = True
        source = (100, 100)
        destination = (200, 200)
        controller.coordinates[move.from_square] = source
        controller.coordinates[move.to_square] = destination
        state = {"moved": False, "frames": 0}

        def send_click(x, y):
            clicks.append((x, y))
            if (x, y) == destination:
                state["moved"] = True

        controller.input.click = send_click

        def fresh(timeout=0.2):
            state["frames"] += 1
            return SimpleNamespace(
                roi=render(after if state["moved"] else board),
                capture_seq=state["frames"],
                capture_started_ns=time.perf_counter_ns(),
                content_rev=state["frames"],
                geometry_version=(0, 0, 384),
                age=lambda: 0.001)

        controller.fresh = fresh
        try:
            self.assertTrue(controller.execute())
            self.assertEqual(player.board.fen(), after.fen())
            self.assertEqual(clicks, [source, destination])
            self.assertFalse(controller._selection_proven)
        finally:
            restore(saved, rt)

    def test_unseen_selection_blocks_drag_if_live_board_changed(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        changed = board.copy(stack=False)
        changed.push_uci("c2c4")
        setup = live_controller(board, lambda n: render(board), move)
        controller, player, clicks, drags, escs, events, saved, rt = setup
        source = (100, 100)
        destination = (200, 200)
        controller.coordinates[move.from_square] = source
        controller.coordinates[move.to_square] = destination
        state = {"changed": False, "frames": 0}

        def send_click(x, y):
            clicks.append((x, y))
            if (x, y) == source:
                state["changed"] = True

        controller.input.click = send_click

        def fresh(timeout=0.2):
            state["frames"] += 1
            return SimpleNamespace(
                roi=render(changed if state["changed"] else board),
                capture_seq=state["frames"],
                capture_started_ns=time.perf_counter_ns(),
                content_rev=state["frames"],
                geometry_version=(0, 0, 384),
                age=lambda: 0.001)

        controller.fresh = fresh
        try:
            self.assertFalse(controller.execute())
            self.assertEqual(clicks, [source])
            self.assertEqual(drags, [])
            self.assertEqual(controller._last_execute_block, "selection-position-changed")
            self.assertEqual(player.board.fen(), board.fen())
        finally:
            restore(saved, rt)

    def test_cursor_check_present(self):
        import screen_autoplay as rt
        self.assertTrue(callable(getattr(rt.NativeInput, "verify_cursor", None)))
        self.assertTrue(callable(getattr(rt.NativeInput, "cursor_now", None)))

    def test_stale_revision_pending_invalidated(self):
        board = chess.Board()
        setup = live_controller(board, lambda n: render(board),
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        controller.pending = {"move": chess.Move.from_uci("e2e4"), "info": {},
                              "revision": 999, "fen": board.fen(),
                              "at_ns": time.perf_counter_ns(), "gen": 0}
        try:
            ok, _, reason = controller._preinput_gate(
                chess.Move.from_uci("e2e4"), 999, board.fen())
            self.assertFalse(ok)
            self.assertEqual(reason, "preinput_revision_mismatch")
        finally:
            restore(saved, rt)


class TestHighlightFanVeto(unittest.TestCase):
    F1B5_FEN = ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/"
                "RNBQKB1R w KQkq - 2 3")

    def _gated(self, lifts):
        import screen_autoplay as rt
        board = chess.Board(self.F1B5_FEN)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, make_tracker(board))
        base_feat = extract_roi(render(board))
        for sq, val in lifts.items():
            base_feat.texture[sq] = float(val)
            try:
                base_feat.pixels[sq] = base_feat.pixels[sq] + 0.06
            except Exception:
                pass
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(board), capture_seq=1,
            capture_started_ns=time.perf_counter_ns(),
            content_rev=1, geometry_version=(0, 0, 384),
            age=lambda: 0.001)
        saved = (rt.extract_roi, rt.hwnd_at_point, rt.hwnd_title)
        rt.extract_roi = lambda roi, flipped: base_feat
        rt.hwnd_at_point = lambda x, y: 424242
        return controller, player, saved, rt

    def test_bishop_ray_glow_not_suspicious(self):
        import chess as _ch
        ray = [_ch.parse_square(s) for s in ("e2", "d3", "c4", "b5", "a6")]
        controller, player, saved, rt = self._gated(
            {sq: 0.09 for sq in ray})
        try:
            ok, skip, reason = controller._preinput_gate(
                _ch.Move.from_uci("f1b5"), 1, player.board.fen())
            self.assertTrue(ok, reason)
            self.assertFalse(skip)
            self.assertEqual(reason, "ready")
        finally:
            rt.extract_roi, rt.hwnd_at_point, rt.hwnd_title = saved

    def test_solid_ghost_still_blocks(self):
        import chess as _ch
        ray = [_ch.parse_square(s) for s in ("e2", "d3", "c4", "b5", "a6")]
        controller, player, saved, rt = self._gated(
            {sq: 0.20 for sq in ray})
        try:
            ok, skip, reason = controller._preinput_gate(
                _ch.Move.from_uci("f1b5"), 1, player.board.fen())
            self.assertFalse(ok)
            self.assertEqual(reason, "preinput_unsettled")
        finally:
            rt.extract_roi, rt.hwnd_at_point, rt.hwnd_title = saved


class TestNativeCursorPlacement(unittest.TestCase):
    class CursorApi:
        def __init__(self, recover_on_retry, always_displaced=False):
            self.position = (0, 0)
            self.calls = 0
            self.recover_on_retry = recover_on_retry
            self.always_displaced = always_displaced

        def GetSystemMetrics(self, index):
            return {76: 0, 77: 0, 78: 2560, 79: 1600}[index]

        def SetCursorPos(self, x, y):
            self.calls += 1
            if self.always_displaced or (self.recover_on_retry and self.calls == 1):
                self.position = (int(x) + 40, int(y) + 40)
            else:
                self.position = (int(x), int(y))
            return 1

    def _input(self, recover_on_retry, always_displaced=False):
        input_backend = NativeInput.__new__(NativeInput)
        input_backend.user32 = self.CursorApi(recover_on_retry, always_displaced)
        input_backend.verify_cursor = lambda x, y, tol=3: (
            abs(input_backend.user32.position[0] - int(x)) <= tol
            and abs(input_backend.user32.position[1] - int(y)) <= tol)
        input_backend.cursor_now = lambda: input_backend.user32.position
        return input_backend

    def test_transient_cursor_displacement_is_retried_before_click(self):
        input_backend = self._input(True)
        input_backend._set_cursor(100, 200)
        self.assertEqual(input_backend.user32.calls, 2)
        self.assertEqual(input_backend.cursor_now(), (100, 200))

    def test_persistent_cursor_displacement_fails_closed_before_click(self):
        input_backend = self._input(False, always_displaced=True)
        input_backend._send = Mock()
        with self.assertRaisesRegex(OSError, "cursor-mismatch"):
            input_backend.click(100, 200)
        self.assertEqual(input_backend.user32.calls, 3)
        input_backend._send.assert_not_called()


class CursorMismatchRetryTests(unittest.TestCase):
    def test_settle_waits_for_stillness_without_extra_sets(self):
        input_backend = NativeInput.__new__(NativeInput)
        api = TestNativeCursorPlacement.CursorApi(False)
        input_backend.user32 = api
        reads = [(0, 0), (50, 50), (100, 200), (100, 200), (100, 200)]
        state = {"i": 0}

        def _now():
            idx = min(state["i"], len(reads) - 1)
            state["i"] += 1
            return reads[idx]

        def _set_pos(x, y):
            api.calls += 1
            api.position = (int(x), int(y))
            return 1

        api.SetCursorPos = _set_pos
        input_backend.cursor_now = _now
        input_backend.verify_cursor = lambda x, y, tol=3: (
            abs(api.position[0] - int(x)) <= tol
            and abs(api.position[1] - int(y)) <= tol)
        input_backend._set_cursor(100, 200)
        self.assertEqual(api.calls, 1)
        self.assertEqual(api.position, (100, 200))

    def _controller(self):
        from unittest.mock import MagicMock
        controller = RealtimeController.__new__(RealtimeController)
        player = SimpleNamespace(
            board=chess.Board(),
            side="white",
            _match_generation=0,
            stop_event=threading.Event(),
            log=Mock(),
            _control_input_transaction=Mock(
                return_value=MagicMock()),
        )
        controller.player = player
        controller.tracker = SimpleNamespace(
            revision=3, board=player.board.copy(stack=True), flipped=False,
            geometry=(0, 0, 384, False))
        controller.geometry = lambda: controller.tracker.geometry
        controller.pending = {"move": chess.Move.from_uci("e2e4"),
                              "revision": 3, "fen": player.board.fen(),
                              "gen": 0}
        controller.fresh = Mock(return_value=SimpleNamespace(
            roi=np.zeros((384, 384, 3), dtype=np.uint8),
            age=lambda: 0.01))
        controller._input_move_is_current = Mock(return_value=True)
        controller._selected_source_position_unchanged = Mock(
            return_value=True)
        controller.can_click = Mock(return_value=True)
        controller.input = Mock()
        controller._send_move_input = Mock()
        controller._park_cursor_for_vision = Mock(return_value=True)
        controller._last_execute_block = None
        return controller, player

    def test_retry_allowed_once_per_move_revision(self):
        controller, player = self._controller()
        move = chess.Move.from_uci("e2e4")
        exc = OSError("cursor-mismatch:target=(1,1)")
        self.assertTrue(controller._cursor_mismatch_retry_allowed(
            exc, move, 3, player))
        controller._cursor_mismatch_retried = ("e2e4", 3)
        self.assertFalse(controller._cursor_mismatch_retry_allowed(
            exc, move, 3, player))
        self.assertTrue(controller._cursor_mismatch_retry_allowed(
            exc, move, 4, player))
        self.assertFalse(controller._cursor_mismatch_retry_allowed(
            OSError("other"), move, 3, player))
        player.stop_event.set()
        controller._cursor_mismatch_retried = None
        self.assertFalse(controller._cursor_mismatch_retry_allowed(
            exc, move, 5, player))

    def test_reissue_sends_move_once(self):
        controller, player = self._controller()
        move = chess.Move.from_uci("e2e4")
        src, dst = (100, 100), (200, 200)
        self.assertTrue(controller._reissue_move_input(
            player, "clicks", src, dst, move, 3))
        controller._send_move_input.assert_called_once_with(
            "clicks", src, dst, move, 3)
        self.assertEqual(
            controller._cursor_mismatch_retried, ("e2e4", 3))

    def test_reissue_failure_blocks_with_error(self):
        controller, player = self._controller()
        controller._send_move_input = Mock(
            side_effect=OSError("cursor-mismatch:target=(1,1)"))
        move = chess.Move.from_uci("e2e4")
        self.assertFalse(controller._reissue_move_input(
            player, "clicks", (100, 100), (200, 200), move, 3))
        self.assertTrue(
            str(controller._last_execute_block).startswith("input-error"))
        self.assertTrue(player.log.called)

    def test_reissue_blocked_window_aborts(self):
        controller, player = self._controller()
        controller.can_click = Mock(return_value=False)
        move = chess.Move.from_uci("e2e4")
        self.assertFalse(controller._reissue_move_input(
            player, "clicks", (100, 100), (200, 200), move, 3))
        controller._send_move_input.assert_not_called()

    def test_reissue_destination_click_uses_bounded_path(self):
        controller, player = self._controller()
        controller._send_move_input = Mock()
        move = chess.Move.from_uci("e2e4")
        with patch("screen_autoplay.extract_roi", return_value=SimpleNamespace()):
            self.assertTrue(controller._reissue_destination_click(
                player, "clicks", (200, 200), move, 3))
        controller._send_move_input.assert_called_once_with(
            "clicks", None, (200, 200), move, 3)
        self.assertEqual(
            controller._cursor_mismatch_retried, ("e2e4", 3))

    def test_reissue_destination_click_failure_blocks(self):
        controller, player = self._controller()
        controller._send_move_input = Mock(
            side_effect=OSError("cursor-mismatch:target=(1,1)"))
        move = chess.Move.from_uci("e2e4")
        with patch("screen_autoplay.extract_roi", return_value=SimpleNamespace()):
            self.assertFalse(controller._reissue_destination_click(
                player, "clicks", (200, 200), move, 3))
        self.assertTrue(
            str(controller._last_execute_block).startswith("input-error"))


class NativePressFlagTests(unittest.TestCase):
    def _backend(self):
        input_backend = NativeInput.__new__(NativeInput)
        api = TestNativeCursorPlacement.CursorApi(False)
        input_backend.user32 = api
        input_backend._send = Mock()
        input_backend.cursor_now = lambda: api.position
        input_backend.verify_cursor = lambda x, y, tol=3: (
            abs(api.position[0] - int(x)) <= tol
            and abs(api.position[1] - int(y)) <= tol)
        return input_backend, api

    def test_click_tracks_press_issued(self):
        backend, api = self._backend()
        self.assertFalse(getattr(backend, "_press_issued", False))
        backend.click(100, 200)
        self.assertTrue(backend._press_issued)

    def test_drag_holds_press_for_grab(self):
        from unittest.mock import call
        backend, api = self._backend()
        with patch("time.sleep") as slept:
            backend.drag((0, 0), (136, 0))
        durations = [c.args[0] for c in slept.call_args_list]
        self.assertIn(0.15, durations)
        self.assertEqual(durations.count(0.025), 8)
        self.assertTrue(backend._press_issued)


class AutoInputModeTests(unittest.TestCase):
    def test_slide_distance(self):
        from screen_autoplay import RealtimeController as RC
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("e2e4")), 2)
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("g1f3")), 2)
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("e1g1")), 2)
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("d1f3")), 2)
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("c8f5")), 3)
        self.assertEqual(RC._slide_chebyshev(chess.Move.from_uci("a1h8")), 7)

    def test_verify_window_grows_with_distance(self):
        from screen_autoplay import RealtimeController as RC
        self.assertEqual(
            RC._verify_window_ns(chess.Move.from_uci("e1e2")), 480_000_000)
        self.assertEqual(
            RC._verify_window_ns(chess.Move.from_uci("e2e4")), 560_000_000)
        self.assertEqual(
            RC._verify_window_ns(chess.Move.from_uci("c8f5")), 640_000_000)
        self.assertEqual(
            RC._verify_window_ns(chess.Move.from_uci("a1h8")), 960_000_000)

    def _controller(self):
        controller = RealtimeController.__new__(RealtimeController)
        player = SimpleNamespace(
            board=chess.Board("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1"),
            side="white",
            log=Mock(),
        )
        controller.player = player
        controller.tracker = SimpleNamespace(
            revision=3, board=player.board.copy(stack=True), flipped=False,
            geometry=(0, 0, 384, False))
        controller.geometry = lambda: controller.tracker.geometry
        controller.pending = {"revision": 3, "fen": player.board.fen()}
        controller.input = Mock()
        controller._park_cursor_for_vision = Mock(return_value=True)
        controller._retry_destination_only_rev = None
        controller._selection_proven = False
        controller._geometry_proof_reason = ""
        return controller, player

    def test_auto_uses_click_click_input(self):
        controller, player = self._controller()
        board = player.board
        move = chess.Move.from_uci("d1d8")
        player.stop_event = threading.Event()
        player.auto_activate_window = False
        controller.tracker = SimpleNamespace(
            revision=3,
            board=board,
            flipped=False,
            geometry=(0, 0, 384, False),
        )
        controller.pending = {"revision": 3, "fen": board.fen()}
        sequence = []
        controller._park_cursor_for_vision = Mock(
            side_effect=lambda square=None: sequence.append(("park", square)) or True)
        controller.broker = SimpleNamespace(latest=Mock(
            side_effect=lambda: sequence.append(("latest", None))
            or SimpleNamespace(capture_seq=17)))
        controller._geometry_follow = Mock()
        controller._geom_follow_status = "stable"
        controller.fresh = Mock(side_effect=lambda timeout=0.2: (
            sequence.append(("fresh", timeout))
            or SimpleNamespace(roi=render(board))))
        controller._pending_fen_for_revision = Mock(return_value=board.fen())
        controller._check_source_selected = Mock(return_value=("selected", None))
        controller.can_click = Mock(return_value=True)
        controller.coordinates = {
            chess.D1: (100, 100),
            chess.D8: (200, 200),
        }
        features = SimpleNamespace(pixels=np.zeros((64, 2, 2)))
        with patch("screen_autoplay.extract_roi", return_value=features):
            controller._send_move_input(
                "auto", (100, 100), (200, 200), move, 3)
        self.assertEqual(controller.input.click.call_args_list,
                         [((100, 100),), ((200, 200),)])
        self.assertEqual(sequence[0], ("park", None))
        self.assertEqual(sequence[1], ("latest", None))
        self.assertEqual(sequence[2][0], "fresh")
        self.assertEqual(controller.seq, 17)
        controller.input.drag.assert_not_called()
        self.assertTrue(any(
            "AUTO input strategy=clicks (click-click)" in call.args[0]
            for call in player.log.call_args_list))

    def test_explicit_drag_uses_drag_input(self):
        controller, player = self._controller()
        move = chess.Move.from_uci("d1d8")
        controller._send_move_input(
            "drag", (100, 100), (200, 200), move, 3)
        controller.input.drag.assert_called_once_with((100, 100), (200, 200))
        controller.input.click.assert_not_called()

    def test_auto_selection_recovery_never_falls_back_to_drag(self):
        controller, player = self._controller()
        board = player.board
        move = chess.Move.from_uci("d1d8")
        player.stop_event = threading.Event()
        player.auto_activate_window = False
        controller.fresh = Mock(return_value=SimpleNamespace(
            roi=np.zeros((8, 8, 3), dtype=np.uint8)))
        controller._pending_fen_for_revision = Mock(return_value=board.fen())
        controller._check_source_selected = Mock(return_value=("unknown", None))
        controller._source_selection_reconciles_position = Mock(
            return_value=False)
        controller.verify = Mock(return_value=(None, None, None))
        controller._safe_click_for_unseen_selection = Mock(
            side_effect=lambda *args: setattr(
                controller, "_last_execute_block", "selection-position-changed")
            or False)
        controller._safe_drag_for_unseen_selection = Mock(return_value=True)
        controller.can_click = Mock(return_value=True)
        controller.coordinates = {
            chess.D1: (100, 100),
            chess.D8: (200, 200),
        }
        controller._park_cursor_for_vision = Mock(return_value=True)
        features = SimpleNamespace(pixels=np.zeros((64, 2, 2)))
        with patch("screen_autoplay.extract_roi", return_value=features):
            with self.assertRaisesRegex(OSError, "selection-position-changed"):
                controller._send_move_input(
                    "auto", (100, 100), (200, 200), move, 3)

        self.assertEqual(controller.input.click.call_args_list,
                         [((100, 100),)])
        controller._safe_drag_for_unseen_selection.assert_not_called()
        controller.input.drag.assert_not_called()

    def test_auto_waits_for_pending_geometry_and_blocks_after_change(self):
        controller, player = self._controller()
        player.stop_event = threading.Event()
        controller.broker = object()
        states = iter(("pending", "changed", "stable"))

        def follow_geometry():
            controller._geom_follow_status = next(states)

        controller._geometry_follow = follow_geometry
        move = chess.Move.from_uci("d1d8")
        with self.assertRaisesRegex(OSError, "preinput-geometry-changed"):
            controller._send_move_input(
                "auto", (100, 100), (200, 200), move, 3)
        controller.input.drag.assert_not_called()
        controller.input.click.assert_not_called()
        self.assertFalse(hasattr(player, "_realtime_pending_own_move"))

        controller.fresh = Mock(return_value=SimpleNamespace(
            roi=np.zeros((8, 8, 3), dtype=np.uint8)))
        controller._pending_fen_for_revision = Mock(
            return_value=player.board.fen())
        controller._check_source_selected = Mock(
            return_value=("selected", None))
        controller.can_click = Mock(return_value=True)
        controller.coordinates = {
            chess.D1: (101, 101),
            chess.D8: (201, 201),
        }
        features = SimpleNamespace(pixels=np.zeros((64, 2, 2)))
        with patch("screen_autoplay.extract_roi", return_value=features):
            controller._send_move_input(
                "auto", (101, 101), (201, 201), move, 3)
        self.assertEqual(controller.input.click.call_args_list,
                         [((101, 101),), ((201, 201),)])
        controller.input.drag.assert_not_called()

        controller.input.reset_mock()
        controller._geometry_follow = lambda: setattr(controller,
                                                       "_geom_follow_status",
                                                       "pending")
        controller.tracker.revision = 4
        controller.pending = {"revision": 4, "fen": player.board.fen(),
                              "move": move, "gen": 0}
        with self.assertRaisesRegex(OSError, "preinput-geometry-pending"):
            controller._send_move_input(
                "auto", (100, 100), (200, 200), move, 4)
        controller.input.click.assert_not_called()
        controller.input.drag.assert_not_called()

    def test_manual_result_during_geometry_wait_blocks_destination_retry(self):
        controller, player = self._controller()
        player.stop_event = threading.Event()
        player._manual_result_event = threading.Event()
        controller.broker = object()
        controller._retry_destination_only_rev = 3

        def follow_geometry():
            controller._geom_follow_status = "stable"
            player._manual_result_event.set()

        controller._geometry_follow = follow_geometry
        move = chess.Move.from_uci("d1d8")
        with self.assertRaisesRegex(RuntimeError, "manual-result-pending"):
            controller._send_move_input(
                "clicks", (100, 100), (200, 200), move, 3)
        controller.input.click.assert_not_called()
        controller.input.drag.assert_not_called()

    def test_partial_physical_input_is_tracked_after_press(self):
        controller, player = self._controller()
        controller.tracker = SimpleNamespace(
            revision=3, board=player.board, first_change_ns=None)

        class PressThenFail:
            def __init__(self):
                self._press_issued = False

            def drag(self, source, destination):
                self._press_issued = True
                raise OSError("release-failed")

        controller.input = PressThenFail()
        move = chess.Move.from_uci("d1d8")
        with self.assertRaisesRegex(OSError, "release-failed"):
            controller._send_move_input(
                "drag", (100, 100), (200, 200), move, 3)
        self.assertEqual(
            player._realtime_pending_own_move["move_uci"], move.uci())


class CaptureGauntletFallbackTests(unittest.TestCase):
    def _controller(self, gauntlet_ok, gauntlet_block=""):
        controller = RealtimeController.__new__(RealtimeController)
        board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR "
                            "w KQkq - 0 1")
        player = SimpleNamespace(
            board=board, side="white", log=Mock(),
            stop_event=threading.Event())
        controller.player = player
        controller.tracker = SimpleNamespace(
            revision=3, board=board.copy(stack=True), flipped=False,
            geometry=(0, 0, 384, False))
        controller.pending = {"revision": 3, "fen": board.fen()}
        controller.input = Mock()
        controller.can_click = Mock(return_value=True)
        controller._park_cursor_for_vision = Mock(return_value=True)
        controller._check_source_selected = Mock(
            return_value=("denied", {}))
        controller._selection_proven = False
        controller._source_selected = None
        controller.fresh = Mock(return_value=SimpleNamespace(
            roi=render(board)))

        def _gauntlet(move, revision, destination):
            controller._last_execute_block = gauntlet_block
            return gauntlet_ok

        controller._safe_finish_capture_click = Mock(side_effect=_gauntlet)
        return controller, player

    def _selection_revision_case(self, change_position=False):
        import threading

        controller, player = self._controller(False)
        move = chess.Move.from_uci("e4d5")
        tracker = controller.tracker
        tracker.board = player.board.copy(stack=True)
        tracker.geometry = (0, 0, 384, False)
        controller.geometry = lambda: tracker.geometry
        controller.pending.update(move=move, gen=0)
        player._match_generation = 0
        player.stop_event = threading.Event()
        controller._check_source_selected = Mock(
            return_value=("selected", None))
        controller.can_click = lambda points: True
        clicks = []
        source = (100, 100)
        destination = (200, 200)

        def click(x, y):
            clicks.append((x, y))
            if (x, y) == source:
                tracker.revision += 1
                if change_position:
                    tracker.board.push_uci("c2c4")

        controller.input = SimpleNamespace(click=click)
        return controller, player, move, source, destination, clicks

    def test_same_legal_position_after_tracker_refresh_sends_destination(self):
        controller, player, move, source, destination, clicks = (
            self._selection_revision_case())

        controller._send_move_input(
            "clicks", source, destination, move, 3)

        self.assertEqual(clicks, [source, destination])
        player.log.assert_any_call(
            "[realtime] source selection kept after tracker refresh "
            "rev=3->4; legal position unchanged")

    def test_unknown_selection_uses_guarded_click_fallback(self):
        controller, _, move, source, destination, clicks = (
            self._selection_revision_case())
        controller._check_source_selected = Mock(
            return_value=("unknown", None))
        controller.verify = Mock(return_value=(None, None, None))
        controller._safe_click_for_unseen_selection = Mock(
            side_effect=lambda candidate, revision, src, dst:
                clicks.append(dst) or True)
        controller._safe_drag_for_unseen_selection = Mock(return_value=True)

        controller._send_move_input("clicks", source, destination, move, 3)

        self.assertEqual(clicks, [source, destination])
        controller._safe_click_for_unseen_selection.assert_called_once_with(
            move, 3, source, destination)
        controller._safe_drag_for_unseen_selection.assert_not_called()

    def test_tracker_refresh_to_different_position_stops_before_destination(self):
        controller, _, move, source, destination, clicks = (
            self._selection_revision_case(change_position=True))

        with self.assertRaisesRegex(OSError,
                                    "selection-position-changed"):
            controller._send_move_input(
                "clicks", source, destination, move, 3)

        self.assertEqual(clicks, [source])

    def test_noisy_pixels_fall_back_to_plain_click(self):
        controller, player = self._controller(
            False, "capture-confirmation-position-unproven")
        move = chess.Move.from_uci("e4d5")
        controller._send_move_input(
            "clicks", (100, 100), (200, 200), move, 3)
        dest_calls = [c for c in controller.input.click.call_args_list]
        self.assertEqual(len(dest_calls), 2)
        logged = " ".join(str(c.args[0]) for c in player.log.call_args_list)
        self.assertIn("xy=(100, 100)", logged)
        self.assertIn("xy=(200, 200)", logged)

    def test_stale_world_still_blocks(self):
        controller, player = self._controller(
            False, "selection-position-changed")
        move = chess.Move.from_uci("e4d5")
        with self.assertRaisesRegex(OSError, "selection-position-changed"):
            controller._send_move_input(
                "clicks", (100, 100), (200, 200), move, 3)
        self.assertEqual(controller.input.click.call_count, 1)

    def test_proven_capture_untouched(self):
        controller, player = self._controller(True)
        move = chess.Move.from_uci("e4d5")
        controller._send_move_input(
            "clicks", (100, 100), (200, 200), move, 3)
        self.assertEqual(controller.input.click.call_count, 1)


class OpponentMoveCorrectionTests(unittest.TestCase):
    def _controller(self, live_squares):
        import numpy as _np
        controller = RealtimeController.__new__(RealtimeController)
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        board.push(chess.Move.from_uci("e7e5"))
        board.push(chess.Move.from_uci("g1f3"))
        player = SimpleNamespace(
            board=board, log=Mock(), stop_event=threading.Event(),
            side="white", _observer=None,
        )

        def _push(mv):
            if mv not in player.board.legal_moves:
                return False
            player.board.push(mv)
            return True

        player._board_push = _push
        controller.player = player
        controller.tracker = SimpleNamespace(
            revision=8, flipped=False, empty_threshold=0.1,
            geometry=(0, 0, 100, False), atlas={},
            board=board,
        )
        controller.profile = SimpleNamespace(
            normal_confirm_frames=2, max_frame_age_ms=100)
        controller.pending = None
        controller._inputs_issued = {}
        controller._last_search_diag = None
        controller._uncertain_hold = None
        controller._uncertain_seen = None
        controller._verify_fail_rev = None
        controller._verify_fail_streak = 0
        controller._desync_streak = 0
        controller._screen_mismatch_streak = 0
        controller._recover_fails = 0
        controller.geometry = Mock(return_value=(0, 0, 100, False))
        texture = _np.zeros(64)
        for sq in (live_squares or []):
            texture[sq] = 1.0
        features = SimpleNamespace(texture=texture, pixels=None)
        controller.fresh = Mock(return_value=SimpleNamespace(
            roi=object(), capture_seq=99))
        return controller, player, features

    def _adopt_wrong_qh4(self, controller, player):
        # Трекер ошибочно принял 2...Qh4 вместо 2...Nf6.
        wrong = chess.Move.from_uci("d8h4")
        player.board.push(wrong)
        return wrong

    def _truth_nf6_occ(self):
        truth = chess.Board()
        truth.push(chess.Move.from_uci("e2e4"))
        truth.push(chess.Move.from_uci("e7e5"))
        truth.push(chess.Move.from_uci("g1f3"))
        truth.push(chess.Move.from_uci("g8f6"))
        return set(truth.piece_map().keys())

    def test_corrects_misadopted_opponent_move(self):
        import screen_autoplay as rt
        controller, player, features = self._controller(None)
        wrong = self._adopt_wrong_qh4(controller, player)
        live = self._truth_nf6_occ()
        with patch.object(rt, "extract_roi",
                          return_value=features) as _ex, \
                patch.object(rt, "LegalRoiTracker") as _lt:
            features.texture = __import__("numpy").array(
                [1.0 if sq in live else 0.0 for sq in range(64)])
            fake = SimpleNamespace(atlas={}, revision=0,
                                   last_seq=0, last_pixels=None)
            _lt.return_value = fake
            _lt.distance = staticmethod(lambda a, b: 1.0)
            # 3 голоса подряд (защита от анимации): 1-2 лишь голосуют, 3-й правит.
            self.assertFalse(controller._correct_last_opponent_by_occupancy())
            self.assertFalse(controller._correct_last_opponent_by_occupancy())
            self.assertTrue(controller._correct_last_opponent_by_occupancy())
        self.assertEqual(player.board.peek(), chess.Move.from_uci("g8f6"))
        self.assertIs(controller.tracker, fake)
        self.assertIsNone(controller.pending)
        logged = " ".join(str(c.args[0]) for c in player.log.call_args_list)
        self.assertIn("OPPONENT MOVE CORRECTED", logged)
        self.assertIn("d8h4 -> g8f6", logged)
        self.assertNotEqual(wrong.uci(), "g8f6")

    def test_abstains_when_pixels_match_tracked(self):
        import screen_autoplay as rt
        controller, player, features = self._controller(None)
        self._adopt_wrong_qh4(controller, player)
        live = set(player.board.piece_map().keys())
        with patch.object(rt, "extract_roi", return_value=features):
            features.texture = __import__("numpy").array(
                [1.0 if sq in live else 0.0 for sq in range(64)])
            self.assertFalse(controller._correct_last_opponent_by_occupancy())
        self.assertEqual(player.board.peek(),
                         chess.Move.from_uci("d8h4"))

    def test_abstains_on_wrong_side(self):
        import screen_autoplay as rt
        controller, player, features = self._controller(None)
        player.side = "black"
        self._adopt_wrong_qh4(controller, player)
        live = self._truth_nf6_occ()
        with patch.object(rt, "extract_roi", return_value=features):
            features.texture = __import__("numpy").array(
                [1.0 if sq in live else 0.0 for sq in range(64)])
            self.assertFalse(controller._correct_last_opponent_by_occupancy())


class UncertainHoldEscalationTests(unittest.TestCase):
    def _controller(self):
        controller = RealtimeController.__new__(RealtimeController)
        board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR "
                            "w KQkq - 0 1")
        player = SimpleNamespace(board=board, log=Mock(),
                                 stop_event=threading.Event())
        controller.player = player
        controller._uncertain_hold = (29, board.fen(), "e2e4")
        controller._uncertain_seen = {
            "key": (29, board.fen(), "e2e4"),
            "verdict": "UNKNOWN",
            "retried": True,
        }
        controller.pending = {
            "move": chess.Move.from_uci("e2e4"),
            "revision": 29,
            "fen": board.fen(),
            "gen": 0,
        }
        controller._force_drag = False
        controller._force_drag_rev = None
        controller._refresh_coordinates = Mock(return_value=True)
        controller._inputs_issued = {(29, "e2e4"): 2}
        controller._cursor_mismatch_retried = ("e2e4", 29)
        controller._uncertain_retry_fresh_verdict = Mock(
            return_value=("UNKNOWN", {}))
        return controller, player

    def test_escalation_keeps_hold_when_fresh_position_is_unknown(self):
        from unittest.mock import patch as _patch
        controller, player = self._controller()
        with _patch("screen_autoplay.time.monotonic", return_value=100.0):
            self.assertFalse(controller._uncertain_hold_escalate(
                player, 29, controller.player.board))
        self.assertEqual(controller._uncertain_hold,
                         (29, controller.player.board.fen(), "e2e4"))
        self.assertEqual(controller._uncertain_seen["verdict"], "UNKNOWN")
        self.assertFalse(controller._force_drag)
        self.assertEqual(controller._inputs_issued, {(29, "e2e4"): 2})
        self.assertEqual(controller._cursor_mismatch_retried, ("e2e4", 29))
        self.assertTrue(any("no fresh proof" in str(c.args[0])
                            for c in player.log.call_args_list))

    def test_unknown_hold_never_alternates_modalities_or_retries(self):
        from unittest.mock import patch as _patch
        controller, player = self._controller()
        for attempt in range(8):
            now = 100.0 + attempt * 12.0
            with _patch("screen_autoplay.time.monotonic", return_value=now):
                self.assertFalse(controller._uncertain_hold_escalate(
                    player, 29, controller.player.board))
        with _patch("screen_autoplay.time.monotonic", return_value=196.0):
            self.assertFalse(controller._uncertain_hold_escalate(
                player, 29, controller.player.board))
        self.assertFalse(controller._force_drag)
        self.assertEqual(controller._uncertain_hold,
                         (29, controller.player.board.fen(), "e2e4"))
        self.assertEqual(controller._inputs_issued, {(29, "e2e4"): 2})
        self.assertEqual(controller._cursor_mismatch_retried, ("e2e4", 29))
        self.assertEqual(controller._uncertain_retry_fresh_verdict.call_count,
                         8)


class DiagnosticsPolicyTests(unittest.TestCase):
    def test_image_capture_is_off_by_default_and_preserves_files(self):
        from pathlib import Path
        controller = RealtimeController.__new__(RealtimeController)
        player = SimpleNamespace(log=Mock())
        controller.player = player
        screen_player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        screen_player.log = Mock()
        frame = np.zeros((384, 384, 3), dtype=np.uint8)
        with patch.dict(os.environ, {"CHESSNNUE_CAPTURE_DIAGNOSTICS": "0"}):
            with patch.object(Path, "mkdir") as mkdir, \
                    patch.object(Path, "unlink") as unlink, \
                    patch("screen_autoplay.cv2.imwrite") as imwrite:
                controller._save_input_debug("hold")
                controller._save_input_debug("hold")
                screen_player._save_occupancy_debug(frame, {})
                screen_player._save_occupancy_debug(frame, {})
        mkdir.assert_not_called()
        unlink.assert_not_called()
        imwrite.assert_not_called()
        player.log.assert_called_once()
        screen_player.log.assert_called_once()

    def test_opt_in_writes_one_safe_set_and_retains_five_owned_sessions(self):
        from pathlib import Path
        import screen_autoplay as sa
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            root = project_root / "reports" / "diagnostics" / "autoplay"
            root.mkdir(parents=True)
            old_sessions = []
            for index in range(5):
                session = root / f"session-999999999-{index + 1}"
                session.mkdir()
                marker = {
                    "product": "chess-ai-pro",
                    "kind": "screen-autoplay-diagnostic-set",
                    "session_id": session.name,
                    "pid": 999999999,
                    "created_ns": index + 1,
                }
                (session / ".owner.json").write_text(
                    json.dumps(marker), encoding="utf-8")
                (session / f"input_old{index}.json").write_text(
                    "{}", encoding="utf-8")
                stamp = 1_000_000_000 + index * 1_000_000
                os.utime(session, ns=(stamp, stamp))
                old_sessions.append(session)
            user_session = root / "session-999999999-99"
            user_session.mkdir()
            marker = {
                "product": "chess-ai-pro",
                "kind": "screen-autoplay-diagnostic-set",
                "session_id": user_session.name,
                "pid": 999999999,
                "created_ns": 99,
            }
            (user_session / ".owner.json").write_text(
                json.dumps(marker), encoding="utf-8")
            (user_session / "keep.txt").write_text(
                "user data", encoding="utf-8")
            unowned = root / "manual"
            unowned.mkdir()
            (unowned / "keep.txt").write_text(
                "user data", encoding="utf-8")
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.log = Mock()
            player.geom = SimpleNamespace(left=0, top=0, size=384)
            player.flipped = False
            controller = RealtimeController.__new__(RealtimeController)
            controller.player = player
            controller.broker = None
            controller.tracker = None
            controller.pending = None
            controller.geometry = lambda: None
            controller.board_hwnd = 0
            with patch("screen_autoplay.__file__",
                       str(project_root / "screen_autoplay.py")):
                with patch.dict(
                        os.environ,
                        {"CHESSNNUE_CAPTURE_DIAGNOSTICS": "1"}):
                    with patch.object(
                            sa, "_diagnostic_process_is_alive",
                            return_value=False):
                        controller._save_input_debug("unit")
                        controller._save_input_debug("unit")
                        player._save_occupancy_debug(
                            np.zeros((384, 384, 3), dtype=np.uint8), {})
                        player._save_occupancy_debug(
                            np.zeros((384, 384, 3), dtype=np.uint8), {})
            owned = [path for path in root.iterdir()
                     if sa._diagnostic_session_metadata(path) is not None]
            self.assertEqual(len(owned), 5)
            self.assertFalse(old_sessions[0].exists())
            self.assertTrue(user_session.joinpath("keep.txt").exists())
            self.assertTrue(unowned.joinpath("keep.txt").exists())
            current = root / player._autoplay_diagnostic_session_id
            self.assertEqual(len(list(current.glob("input_*.json"))), 1)
            self.assertEqual(len(list(current.glob("occ_*.json"))), 1)
            self.assertEqual(len(list(current.glob("occ_*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
