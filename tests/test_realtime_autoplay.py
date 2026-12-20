import os
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import cv2
import numpy as np

from screen_autoplay import DEFAULT_PROFILE, PROFILES, LegalRoiTracker, RealtimeController, TimingLedger, extract_roi, faststart_proof, load_profile, save_profile
from screen_autoplay import CommitStatus, RoiFeatures, wait_secs_for
from screen_autoplay import FrameBroker, ScreenAutoPlayer


def render(board, flipped=False):
    image = np.zeros((384, 384, 3), np.uint8)
    for sq in chess.SQUARES:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        row, column = (rank, 7 - file) if flipped else (7 - rank, file)
        x, y = column * 48, row * 48
        image[y:y + 48, x:x + 48] = 190 if (file + rank) % 2 else 145
        piece = board.piece_at(sq)
        if piece:
            color = (245,) * 3 if piece.color else (25,) * 3
            radius = 6 + piece.piece_type
            cv2.circle(image, (x + 24, y + 24), radius, color, 3)
            cv2.line(image, (x + 10, y + 12 + piece.piece_type * 3), (x + 36, y + 12 + piece.piece_type * 3), color, 3)
    return image


class TestRealtimeProfiles(unittest.TestCase):
    def test_roundtrip_restart_and_preserve_other_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefs.json"
            path.write_text(json.dumps({"other": 42}), encoding="utf-8")
            for name in PROFILES:
                save_profile(name, path)
                self.assertEqual(load_profile(path), name)
                self.assertEqual(json.loads(path.read_text())["other"], 42)

    def test_invalid_missing_corrupt_preferences(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefs.json"
            self.assertEqual(load_profile(path), DEFAULT_PROFILE)
            for payload in ("broken", "null", "[]", '{"realtime_profile":"unknown"}'):
                path.write_text(payload, encoding="utf-8")
                self.assertEqual(load_profile(path), DEFAULT_PROFILE)
            with self.assertRaises(ValueError):
                save_profile("bad", path)

    def test_switch_transaction_boundary_preserves_history(self):
        board = chess.Board()
        board.push_uci("e2e4")
        geometry = (0, 0, 384, False)
        player = SimpleNamespace(_realtime_profile_lock=threading.Lock(), _pending_realtime_profile=None,
                                 realtime_profile=DEFAULT_PROFILE, board=board, log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player, controller.profile = player, PROFILES[DEFAULT_PROFILE]
        controller.broker = SimpleNamespace(target_capture_hz=165)
        controller.tracker = LegalRoiTracker(board, extract_roi(render(board)), geometry)
        controller.profile_changes = []
        for phase in ("WAIT_OPPONENT", "THINK", "EXECUTE_MOVE"):
            player.state = phase
            player._pending_realtime_profile = "60 Hz Stable"
            self.assertEqual(controller.profile.name, DEFAULT_PROFILE)
            fen, stack, revision = board.fen(), tuple(board.move_stack), controller.tracker.revision
            self.assertTrue(controller.apply_pending_profile())
            self.assertEqual((board.fen(), tuple(board.move_stack), controller.tracker.revision), (fen, stack, revision))
            self.assertEqual(controller.broker.target_capture_hz, 60)
            player._pending_realtime_profile = DEFAULT_PROFILE
            controller.apply_pending_profile()

    def test_unified_wait_for_opponent_move_handles_missing_baseline(self):
        import importlib.util
        if importlib.util.find_spec("tkinter") is None or (os.name != "nt" and not os.environ.get("DISPLAY")):
            self.skipTest("bundled desktop entry point requires Tk and a display")
        import importlib
        import sys
        aliases = (
            "inner_elo", "screen_observer", "screen_selfverify", "screen_vision",
            "autoplay_coordinator", "hint_overlay", "chess_vision_server",
            "chess_ai_pro_launcher", "screen_autoplay",
        )
        prevs = {name: sys.modules.get(name) for name in aliases}
        try:
            unified = importlib.import_module("screen_autoplay_unified")
            player = unified.ScreenAutoPlayer.__new__(unified.ScreenAutoPlayer)
            player.board = chess.Board()
            player.baseline = None
            player.sampler = None
            player._set_state = lambda state: setattr(player, "state", state)
            player.log = lambda *args, **kwargs: None
            player._capture = lambda: (_ for _ in ()).throw(RuntimeError("no frame"))
            self.assertIsNone(player._wait_for_opponent_move())
            self.assertEqual(player.state, "REALTIME_RECOVERING")
        finally:
            for name in aliases:
                old = prevs.get(name)
                if old is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old

    def test_unified_wait_for_opponent_move_handles_empty_baseline(self):
        import importlib.util
        if importlib.util.find_spec("tkinter") is None or (os.name != "nt" and not os.environ.get("DISPLAY")):
            self.skipTest("bundled desktop entry point requires Tk and a display")
        import importlib
        import sys
        aliases = (
            "inner_elo", "screen_observer", "screen_selfverify", "screen_vision",
            "autoplay_coordinator", "hint_overlay", "chess_vision_server",
            "chess_ai_pro_launcher", "screen_autoplay",
        )
        prevs = {name: sys.modules.get(name) for name in aliases}
        try:
            unified = importlib.import_module("screen_autoplay_unified")
            player = unified.ScreenAutoPlayer.__new__(unified.ScreenAutoPlayer)
            player.board = chess.Board()
            player.baseline = {}
            player.sampler = None
            player._set_state = lambda state: setattr(player, "state", state)
            player.log = lambda *args, **kwargs: None
            player._capture = lambda: (_ for _ in ()).throw(RuntimeError("no frame"))
            self.assertIsNone(player._wait_for_opponent_move())
            self.assertEqual(player.state, "REALTIME_RECOVERING")
        finally:
            for name in aliases:
                old = prevs.get(name)
                if old is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old

    def test_player_request_rejects_unknown(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._realtime_profile_lock = threading.Lock()
        player._pending_realtime_profile = None
        with self.assertRaises(ValueError):
            player.request_realtime_profile("wrong")
        self.assertTrue(player.request_realtime_profile("60 Hz Stable"))

    def test_owner_loop_defers_profile_until_transaction_finishes(self):
        from types import MethodType
        for initial, requested in (("165 Hz Ultra", "60 Hz Stable"),
                                   ("60 Hz Stable", "165 Hz Ultra")):
            for phase in ("WAIT_OPPONENT", "THINK", "EXECUTE_MOVE"):
                with self.subTest(initial=initial, requested=requested, phase=phase):
                    board = chess.Board()
                    if phase == "WAIT_OPPONENT":
                        board.push_uci("e2e4")
                    broker = SimpleNamespace(target_capture_hz=PROFILES[initial].target_capture_hz)
                    player = SimpleNamespace(board=board, realtime_profile=initial,
                                             engine_mode="native", state=phase,
                                             stop_event=threading.Event(),
                                             _realtime_profile_lock=threading.Lock(),
                                             _pending_realtime_profile=None, log=lambda message: None,
                                             _ensure_broker=lambda: broker)
                    player.request_realtime_profile = MethodType(ScreenAutoPlayer.request_realtime_profile, player)
                    player._set_state = lambda value: setattr(player, "state", value)
                    controller = RealtimeController(player, input_backend=SimpleNamespace(window_identity=lambda: None))
                    controller.tracker = LegalRoiTracker(board, extract_roi(render(board)), (0, 0, 384, False))
                    controller.initialize = lambda: True
                    controller._sanity_loop = lambda: None
                    controller._stats_heartbeat = lambda: None
                    controller.ai_turn = lambda: board.turn == chess.WHITE
                    own_moves = []
                    opponent_pending = {"candidate": "e7e5"}
                    observations = []
                    def request_during_transaction():
                        player._set_state(phase)
                        player.request_realtime_profile(requested)
                        self.assertEqual(controller.profile.name, initial)
                        self.assertEqual(broker.target_capture_hz, PROFILES[initial].target_capture_hz)
                        self.assertEqual(player._pending_realtime_profile, requested)
                    def execute():
                        request_during_transaction()
                        move = chess.Move.from_uci("e2e4")
                        self.assertIn(move, board.legal_moves)
                        board.push(move)
                        own_moves.append(move.uci())
                        controller.tracker.adopt(board, extract_roi(render(board)))
                        controller.pending = opponent_pending
                        self.assertEqual(controller.profile.name, initial)
                        player._set_state("WAIT_OPPONENT")
                        return True
                    controller.execute = execute
                    def fresh(timeout=0.2):
                        if phase == "WAIT_OPPONENT" and not observations:
                            controller.pending = opponent_pending
                            request_during_transaction()
                            observations.append("requested")
                            return None
                        self.assertEqual(controller.profile.name, requested)
                        self.assertEqual(broker.target_capture_hz, PROFILES[requested].target_capture_hz)
                        self.assertEqual(board.fen(), chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").fen())
                        self.assertEqual([move.uci() for move in board.move_stack], ["e2e4"])
                        self.assertIs(controller.pending, opponent_pending)
                        self.assertEqual(controller.tracker.revision, 1 if phase == "WAIT_OPPONENT" else 2)
                        self.assertIsNone(player._pending_realtime_profile)
                        observations.append("applied")
                        player.stop_event.set()
                        return None
                    controller.fresh = fresh
                    self.assertEqual(controller.run(), 0)
                    self.assertEqual(own_moves, [] if phase == "WAIT_OPPONENT" else ["e2e4"])
                    self.assertEqual(observations[-1], "applied")
                    self.assertEqual(len(controller.profile_changes), 1)

    def test_realtime_loop_finishes_and_reinitializes_after_screen_result(self):
        board = chess.Board()
        board.push_uci("e2e4")
        stop_event = threading.Event()
        player = SimpleNamespace(
            board=board,
            stop_event=stop_event,
            log=lambda message: None,
            _set_state=lambda value: None,
            _pending_external_game_end=False,
        )
        player._check_game_end = unittest.mock.Mock(return_value=True)
        player._finish_and_maybe_continue = unittest.mock.Mock(return_value=True)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.input = object()
        controller.broker = SimpleNamespace(
            realtime=False,
            target_capture_hz=60,
            display_refresh_hz=lambda: 0,
        )
        controller.sanity_thread = None
        controller.sanity_stop = threading.Event()
        controller.sanity_request = threading.Event()
        controller.pending_sanity = None
        controller.apply_pending_profile = lambda: False
        controller._stats_heartbeat = lambda: None
        controller._select_capture_backend = lambda: False
        controller._sanity_loop = lambda: None
        initialize_calls = []

        def initialize():
            initialize_calls.append(True)
            if len(initialize_calls) == 2:
                stop_event.set()
            return True

        controller.initialize = initialize

        self.assertEqual(controller.run(), 0)
        self.assertEqual(len(initialize_calls), 2)
        player._check_game_end.assert_called_once_with(resignation_only=True)
        player._finish_and_maybe_continue.assert_called_once_with()

    def test_wait_for_opponent_move_handles_missing_baseline(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.state = "WAIT_OPPONENT"
        player.baseline = None
        player.sampler = None
        player.last_frame_bgr = None
        player.stop_event = threading.Event()
        player.log = lambda *args, **kwargs: None
        player._capture = lambda: np.zeros((64, 64, 3), dtype=np.uint8)
        player._board_roi_gray = lambda frame: np.zeros((64, 64), dtype=np.uint8)
        player._set_state = lambda value: setattr(player, "state", value)

        self.assertIsNone(player._wait_for_opponent_move())
        self.assertIsNone(player.baseline)
        self.assertEqual(player.state, "REALTIME_RECOVERING")

    def test_wait_for_opponent_move_exits_on_confirmed_resignation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.baseline = {}
        player._baseline_available = lambda baseline: True
        player._opponent_handoff = {
            "piece": {chess.E2: np.zeros((8, 8), dtype=np.uint8)},
            "raw": {},
            "grad": {},
            "roi": np.zeros((32, 32), dtype=np.uint8),
            "own_move": "e2e4",
            "captured_at": time.monotonic(),
        }
        player.stop_event = threading.Event()
        player._manual_result_event = threading.Event()
        player._new_game_match_armed = False
        player._pending_external_game_end = False
        player._new_game_button_clicked_event = threading.Event()
        player._broker = None
        player.opponent_poll_interval = 0.018
        player.side = "white"
        player.log = lambda *args, **kwargs: None
        player._check_game_end = unittest.mock.Mock(return_value=True)

        self.assertIsNone(player._wait_for_opponent_move())

        player._check_game_end.assert_called_once_with(resignation_only=True)
        self.assertTrue(player._opponent_wait_game_end_confirmed)


class TestRealtimeAmbiguousRecovery(unittest.TestCase):
    def test_ambiguous_screen_rebuilds_position_before_tracker_creation(self):
        board = chess.Board()
        rebuilt = chess.Board()
        rebuilt.push_uci("e2e4")
        messages = []
        player = SimpleNamespace(
            stop_event=threading.Event(),
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=False,
            side_mode="white",
            board=board,
            _resume_source="live-midgame-snapshot",
            _vision_lock=threading.Lock(),
            log=messages.append,
            _bootstrap_current_position=lambda: True,
        )
        player._bootstrap_current_position = lambda: (
            setattr(player, "board", rebuilt) or True)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock

        self.assertTrue(controller._reconcile_ambiguous_screen("startup"))
        self.assertEqual(player.board.fen(), rebuilt.fen())
        self.assertTrue(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile:live-midgame-snapshot")
        self.assertTrue(any("live position reconciled" in item
                            for item in messages))

    def test_unproven_reconciliation_keeps_input_blocked(self):
        messages = []
        player = SimpleNamespace(
            stop_event=threading.Event(),
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=False,
            side_mode="white",
            board=chess.Board(),
            _bootstrap_last_block_reason="live-midgame-not-proven-yet",
            _vision_lock=threading.Lock(),
            log=messages.append,
            _bootstrap_current_position=lambda: False,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock

        self.assertFalse(controller._reconcile_ambiguous_screen("startup"))
        self.assertFalse(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile-unproven")
        self.assertTrue(any("input remains blocked" in item
                            for item in messages))

    def test_busy_vision_worker_does_not_block_stop_or_allow_input(self):
        messages = []
        lock = threading.Lock()
        lock.acquire()
        player = SimpleNamespace(
            stop_event=threading.Event(),
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=False,
            side_mode="white",
            board=chess.Board(),
            _vision_lock=lock,
            log=messages.append,
            _bootstrap_current_position=Mock(return_value=True),
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = lock

        started = time.perf_counter()
        try:
            self.assertFalse(controller._reconcile_ambiguous_screen("startup"))
        finally:
            lock.release()

        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertFalse(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile-pending")
        player._bootstrap_current_position.assert_not_called()
        self.assertTrue(any("vision worker is busy" in item
                            for item in messages))

    def test_repeated_ambiguous_frames_trigger_reconciliation(self):
        import screen_autoplay as runtime

        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, timeout):
                self.stopped = True
                return True

        stop_event = StopAfterWait()
        board = chess.Board()
        player = SimpleNamespace(
            stop_event=stop_event,
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=False,
            side_mode="white",
            board=board,
            _resume_source="live-midgame-snapshot",
            _vision_lock=threading.Lock(),
            _check_game_end=lambda resignation_only=False: False,
            log=lambda message: None,
            _bootstrap_current_position=lambda: True,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock
        controller._torn_reasons = {}
        controller.initialize = lambda: (
            setattr(controller, "_torn_reasons", {"torn:ambiguous": 3}) or False)
        controller._geometry_follow = lambda: None

        with patch.object(runtime.time, "monotonic", side_effect=(10.0, 14.0, 14.01, 14.02)):
            self.assertFalse(controller._initialize_until_ready("startup"))

        self.assertTrue(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile:live-midgame-snapshot")

    def test_repeated_midmove_frames_trigger_reconciliation(self):
        import screen_autoplay as runtime

        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, timeout):
                self.stopped = True
                return True

        stop_event = StopAfterWait()
        player = SimpleNamespace(
            stop_event=stop_event,
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=False,
            side_mode="white",
            board=chess.Board(),
            _resume_source="live-midgame-snapshot",
            _vision_lock=threading.Lock(),
            _check_game_end=lambda resignation_only=False: False,
            log=lambda message: None,
            _bootstrap_current_position=lambda: True,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock
        controller._initialization_midmove_frames = 0
        controller.initialize = lambda: (
            setattr(controller, "_initialization_midmove_frames", 3) or False)
        controller._geometry_follow = lambda: None

        with patch.object(runtime.time, "monotonic", side_effect=(10.0, 14.0, 14.01, 14.02)):
            self.assertFalse(controller._initialize_until_ready("recovery"))

        self.assertTrue(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile:live-midgame-snapshot")

    def test_unproven_runtime_position_retries_instead_of_stopping(self):
        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, timeout):
                self.stopped = True
                return True

        stop_event = StopAfterWait()
        messages = []
        redetects = []
        player = SimpleNamespace(
            stop_event=stop_event,
            _screen_state_verified=True,
            _turn_uncertain=False,
            _bootstrap_last_block_reason="live-midgame-not-proven-yet",
            _check_game_end=lambda resignation_only=False: False,
            _force_board_redetect=redetects.append,
            _stop_unproven_position=Mock(
                side_effect=AssertionError("runtime must remain alive")),
            log=messages.append)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._torn_reasons = {}
        controller.initialize = lambda: False
        controller._reconcile_ambiguous_screen = lambda context: False
        controller._geometry_follow = lambda: None

        with patch("screen_autoplay.time.monotonic", side_effect=(0.0, 31.0)):
            self.assertFalse(
                controller._initialize_until_ready("recovery"))

        self.assertFalse(player._screen_state_verified)
        self.assertEqual(redetects, ["realtime-position-proof-persistent"])
        self.assertTrue(any("keeping session alive" in item
                            for item in messages))
        player._stop_unproven_position.assert_not_called()

    def test_uncertain_safe_opponent_bootstrap_waits_without_enabling_input(self):
        messages = []
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("d7d5")
        player = SimpleNamespace(
            stop_event=threading.Event(),
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=True,
            _turn_uncertain_evidence=[{"source": "safe-opponent-default"}],
            side_mode="black",
            side="black",
            board=board,
            _resume_source="live-midgame-snapshot",
            _vision_lock=threading.Lock(),
            log=messages.append,
            _bootstrap_current_position=lambda: True,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock

        self.assertTrue(controller._reconcile_ambiguous_screen("recovery"))
        self.assertTrue(player._screen_state_verified)
        self.assertTrue(player._turn_uncertain)
        self.assertIn("awaiting-opponent-turn", player._screen_state_proof)
        self.assertTrue(any("AI input remains disabled" in item for item in messages))
        player.turn_ownership = lambda: {"our_turn": True}
        self.assertFalse(controller.ai_turn())

    def test_uncertain_turn_without_safe_wait_evidence_stays_blocked(self):
        player = SimpleNamespace(
            stop_event=threading.Event(),
            _screen_state_verified=True,
            _screen_state_proof="startup:checkpoint-exact",
            _turn_uncertain=True,
            _turn_uncertain_evidence=[{"source": "unknown"}],
            side_mode="black",
            side="black",
            board=chess.Board(),
            _resume_source="live-midgame-snapshot",
            _vision_lock=threading.Lock(),
            log=lambda message: None,
            _bootstrap_current_position=lambda: True,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._vision_lock = player._vision_lock

        self.assertFalse(controller._reconcile_ambiguous_screen("recovery"))
        self.assertFalse(player._screen_state_verified)
        self.assertTrue(player._turn_uncertain)
        self.assertEqual(player._screen_state_proof,
                         "realtime-reconcile-turn-unproven")


class TestLegalRealtimeTransitions(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def tracker(self, board, flipped=False):
        return LegalRoiTracker(board, extract_roi(render(board, flipped), flipped), self.geometry, flipped)

    def observe(self, tracker, board, seq=1, expected=None):
        features = extract_roi(render(board, tracker.flipped), tracker.flipped)
        result = None
        start_ns = time.perf_counter_ns()
        for index in range(4):
            captured_ns = start_ns + index * 60_000_000
            result = tracker.observe(
                features, seq + index, captured_ns, self.geometry,
                now_ns=captured_ns, expected=expected)
        return result

    def test_one_hundred_sequential_legal_transitions(self):
        import random
        rng = random.Random(410)
        board = chess.Board()
        tracker = self.tracker(board)
        for index in range(100):
            move = rng.choice(list(board.legal_moves))
            board.push(move)
            result = self.observe(tracker, board, 1 + index * 4)
            self.assertIsNotNone(result, (index, move.uci()))
            self.assertEqual(result.move, move)
            tracker.adopt(board, extract_roi(render(board)))

    def test_capture_castling_en_passant_promotion_and_flipped(self):
        cases = ((chess.STARTING_FEN, "e2e4"),
                 ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
                 ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
                 ("4k3/8/8/8/3p4/4P3/8/4K3 w - - 0 1", "e3d4"),
                 ("4k3/P7/8/8/8/8/8/3QK3 w - - 0 1", "a7a8q"))
        for fen, uci in cases:
            for flipped in (False, True):
                board = chess.Board(fen)
                tracker = self.tracker(board, flipped)
                board.push_uci(uci)
                result = self.observe(tracker, board)
                self.assertIsNotNone(result, (uci, flipped))
                self.assertEqual(result.move.uci(), uci)

    def test_repeated_frame_cannot_vote_or_duplicate_move(self):
        board = chess.Board()
        tracker = self.tracker(board)
        board.push_uci("e2e4")
        features = extract_roi(render(board))
        start_ns = time.perf_counter_ns()
        for _ in range(10):
            self.assertIsNone(tracker.observe(
                features, 1, start_ns, self.geometry, now_ns=start_ns))
        result = None
        for seq, offset_ns in ((2, 0), (3, 60_000_000), (4, 120_000_000)):
            captured_ns = start_ns + 1_000_000 + offset_ns
            result = tracker.observe(
                features, seq, captured_ns, self.geometry,
                now_ns=captured_ns)
        self.assertIsNotNone(result)
        self.assertEqual(result.move, chess.Move.from_uci("e2e4"))
        tracker.adopt(board, features)
        self.assertIsNone(self.observe(tracker, board, 9))

    def test_stale_wrong_geometry_illegal_and_wrong_expected_rejected(self):
        board = chess.Board()
        tracker = self.tracker(board)
        board.push_uci("e2e4")
        features = extract_roi(render(board))
        self.assertIsNone(tracker.observe(features, 1, time.perf_counter_ns() - 150_000_000, self.geometry))
        self.assertIsNone(tracker.observe(features, 2, time.perf_counter_ns(), (1, 0, 384, False)))
        self.assertIsNone(self.observe(tracker, board, 3, chess.Move.from_uci("d2d4")))
        board.remove_piece_at(chess.A8)
        self.assertIsNone(self.observe(tracker, board, 10))

    def test_ambiguous_startup_does_not_mutate_tracker(self):
        board = chess.Board()
        tracker = self.tracker(board)
        before = tracker.board.fen(), tracker.revision
        empty = extract_roi(np.zeros((384, 384, 3), np.uint8))
        with self.assertRaises(ValueError):
            tracker.adopt(board, empty)
        self.assertEqual((tracker.board.fen(), tracker.revision), before)

    def test_background_noise_theme_change_and_animation(self):
        board = chess.Board()
        tracker = self.tracker(board)
        noisy = render(board)
        noisy[100:120, 100:120] = 255
        features = extract_roi(noisy)
        for index in range(4):
            self.assertIsNone(tracker.observe(features, index + 1, time.perf_counter_ns(), self.geometry))
        board.push_uci("e2e4")
        changed = render(board)
        changed[:] = cv2.bitwise_not(changed)
        for index in range(5, 9):
            self.assertIsNone(tracker.observe(extract_roi(changed), index, time.perf_counter_ns(), self.geometry))


class TestLatestFrame(unittest.TestCase):
    def test_slow_consumer_gets_latest_without_backlog(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: None, stop)
        for index in range(80):
            frame = np.full((8, 8, 3), index, np.uint8)
            broker._publish(frame, frame.copy(), (0, 0), (0, 0, 8), index)
        self.assertEqual(broker.wait_after(1, .01).capture_seq, 80)
        self.assertEqual(len(broker._ring), broker.RING)
        stop.set()
        self.assertIsNone(broker.wait_after(80, .01))


class TestFaststartProof(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def test_startpos_proven_both_sides(self):
        board = chess.Board()
        self.assertIsNotNone(faststart_proof(render(board), False, "white"))
        self.assertIsNotNone(faststart_proof(render(board, True), True, "black"))

    def test_occlusion_midgame_wrong_orientation_rejected(self):
        board = chess.Board()
        self.assertIsNone(faststart_proof(np.zeros((384, 384, 3), np.uint8), False, "white"))
        moved = chess.Board()
        moved.push_uci("e2e4")
        self.assertIsNone(faststart_proof(render(moved), False, "white"))

        self.assertIsNone(faststart_proof(render(board, True), False, "white"))
        self.assertIsNone(faststart_proof(render(board), True, "black"))

    def test_noisy_but_visible_startpos_still_proven(self):
        board = chess.Board()
        noisy = render(board).astype(np.int16)
        rng = np.random.RandomState(11)
        noisy += rng.randint(-4, 5, size=noisy.shape)
        self.assertIsNotNone(faststart_proof(np.clip(noisy, 0, 255).astype(np.uint8), False, "white"))

    def test_non_start_position_skips_full_faststart_wait(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side_mode = "manual"
        player.side = "white"
        player.flipped = False
        player.board = chess.Board()
        player.geom = SimpleNamespace(left=0, top=0, size=384)
        player.stop_event = threading.Event()
        player.realtime_profile = DEFAULT_PROFILE
        events = []
        player.log = events.append
        player._realtime_enabled = lambda: True
        moved = chess.Board()
        moved.push_uci("e2e4")
        calls = []
        snapshot = SimpleNamespace(
            roi=render(moved),
            capture_seq=1,
            geometry_version=(0, 0, 384),
            capture_started_ns=time.perf_counter_ns(),
        )
        broker = SimpleNamespace(
            wait_after=lambda seq, timeout: calls.append(seq) or snapshot,
        )
        player._ensure_broker = lambda: broker

        self.assertIsNone(faststart_proof(snapshot.roi, False, "white"))
        self.assertFalse(player._faststart_realtime())
        self.assertEqual(calls, [0])
        self.assertTrue(any("falling back to live position bootstrap" in message
                            for message in events))

    def test_auto_side_faststart_uses_proven_start_position(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side_mode = "auto"
        player.side = "white"
        player.flipped = False
        player._auto_side_locked = True
        player.hint_mode = False
        player.board = chess.Board()
        player.geom = SimpleNamespace(left=0, top=0, size=384)
        player.stop_event = threading.Event()
        player.realtime_profile = DEFAULT_PROFILE
        player.log = Mock()
        player._realtime_enabled = lambda: True
        player._reset_for_new_game = Mock()
        roi = render(chess.Board())
        player.sampler = SimpleNamespace(
            square_images=lambda frame: {},
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._board_roi_gray = lambda frame: roi.copy()
        snapshots = [
            SimpleNamespace(
                roi=roi,
                frame=roi.copy(),
                capture_seq=sequence,
                geometry_version=(0, 0, 384),
                capture_started_ns=time.perf_counter_ns(),
            )
            for sequence in (1, 2)
        ]
        broker = SimpleNamespace(wait_after=Mock(side_effect=snapshots))
        player._ensure_broker = lambda: broker

        self.assertTrue(player._faststart_realtime())
        player._reset_for_new_game.assert_called_once_with(
            "faststart-startpos")
        self.assertEqual(player._resume_source, "faststart-startpos")

    def test_hint_faststart_calibrates_recognizer_for_the_visible_skin(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side_mode = "manual"
        player.side = "white"
        player.flipped = False
        player.hint_mode = True
        player.board = chess.Board()
        player.geom = SimpleNamespace(left=0, top=0, size=384)
        player.stop_event = threading.Event()
        player.realtime_profile = DEFAULT_PROFILE
        player.log = Mock()
        player._realtime_enabled = lambda: False
        player._reset_for_new_game = Mock()
        player._force_startpos_calibration = Mock(return_value=True)
        roi = render(chess.Board())
        player.sampler = SimpleNamespace(
            square_images=lambda frame: {},
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._board_roi_gray = lambda frame: roi.copy()
        snapshots = [
            SimpleNamespace(
                roi=roi,
                frame=roi.copy(),
                capture_seq=sequence,
                geometry_version=(0, 0, 384),
                capture_started_ns=time.perf_counter_ns(),
            )
            for sequence in (1, 2)
        ]
        broker = SimpleNamespace(wait_after=Mock(side_effect=snapshots))
        player._ensure_broker = lambda: broker

        self.assertTrue(player._faststart_realtime())
        player._force_startpos_calibration.assert_called_once()

    def test_saved_game_anchor_recovers_one_highlighted_legal_move(self):
        from unittest.mock import patch
        import screen_autoplay as _sa
        base = chess.Board()
        base.push_uci("e2e4")
        target = base.copy(stack=True)
        target.push_uci("h7h5")
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame2 = np.ones((8, 8, 3), dtype=np.uint8)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = base.copy(stack=True)
        player.flipped = False
        player.sampler = SimpleNamespace(
            flipped=False,
            square_images=Mock(return_value={}),
        )
        player.stop_event = threading.Event()
        player._preferred_flipped_for_side = lambda: False
        player._live_occ_for_orientation = lambda observed, flipped: (
            set(target.piece_map()), 0.0)
        player._infer_turn_from_highlights = lambda *args, **kwargs: (
            chess.WHITE, {"mover": "black", "dest": ["h5"]})
        player._capture = lambda: frame2
        player._screen_turn_evidence_matches = lambda *args, **kwargs: True
        player._board_roi_gray = lambda observed: observed.copy()
        player._save_resume_checkpoint = Mock()
        player._diag_error = Mock()
        player.log = Mock()

        with patch.object(_sa, "_board_window_in_background", return_value=False):
            recovered = player._try_highlighted_one_ply_from_anchor(
                base, frame, "game-library:sample:pos1", False)

        self.assertTrue(recovered)
        self.assertEqual(player.board.fen(), target.fen())
        self.assertEqual(player._last_move_uci, "h7h5")
        self.assertEqual(player._resume_source,
                         "game-library:sample:pos1+highlight-one-ply")
        player._save_resume_checkpoint.assert_called_once_with(
            "startup-highlight-catchup")

    def test_saved_game_catchup_uses_highlight_fallback_when_sequence_is_unknown(self):
        base = chess.Board()
        base.push_uci("e2e4")
        target = base.copy(stack=True)
        target.push_uci("h7h5")
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.sampler = SimpleNamespace(flipped=False)
        player._preferred_flipped_for_side = lambda: False
        player._catchup_anchor_usable = lambda meta: (True, "trusted")
        player._live_occ_for_orientation = lambda observed, flipped: (
            set(target.piece_map()), 0.0)
        player._rank_untracked_screen_sequence = lambda *args, **kwargs: (
            [], {"reason": "no-unique-sequence"})
        player._try_highlighted_one_ply_from_anchor = Mock(return_value=True)
        player.log = Mock()

        recovered = player._try_startup_legal_catchup_from_anchor(
            base, frame, "game-library:sample:pos1", False,
            max_plies=3, anchor_meta={})

        self.assertTrue(recovered)
        player._try_highlighted_one_ply_from_anchor.assert_called_once_with(
            base, frame, "game-library:sample:pos1", False)

    def test_auto_side_faststart_requires_proven_side(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side_mode = "auto"
        player.side = "white"
        player.flipped = False
        player._auto_side_locked = False
        player.hint_mode = False
        player.stop_event = threading.Event()
        player._realtime_enabled = lambda: True
        player._ensure_broker = Mock()

        self.assertFalse(player._faststart_realtime())
        player._ensure_broker.assert_not_called()


class TestVerifyFastTier(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self, board):
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller.ledger = TimingLedger()
        return controller

    def test_quiet_move_confirms_via_fast_tier_before_full(self):
        board = chess.Board()
        controller = self._controller(board)
        move = chess.Move.from_uci("e2e4")
        after = board.copy(stack=False)
        after.push(move)
        features = extract_roi(render(after))
        state = {"fast_ok": True, "fast_votes": 0, "prev_textures": None,
                 "first_src_ns": None, "first_dst_ns": None}
        kind, transition = controller._verify_step(
            features, move, 11, time.perf_counter_ns(), self.geometry, state)
        if transition is None:
            kind, transition = controller._verify_step(
                features, move, 12, time.perf_counter_ns(), self.geometry, state)
        self.assertIn(kind, ("fast", "fast-single", "decisive", "occupancy", "full"))
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move, move)
        self.assertIsNotNone(state["first_src_ns"])
        self.assertIsNotNone(state["first_dst_ns"])

    def test_unrelated_frame_never_fast_confirms(self):
        board = chess.Board()
        controller = self._controller(board)
        move = chess.Move.from_uci("e2e4")
        other = board.copy(stack=False)
        other.push_uci("d2d4")
        state = {"fast_ok": True, "fast_votes": 0, "prev_textures": None,
                 "first_src_ns": None, "first_dst_ns": None}
        for seq in range(20, 26):
            kind, transition = controller._verify_step(
                extract_roi(render(other)), move, seq,
                time.perf_counter_ns(), self.geometry, state)
            self.assertIsNone(transition)

    def test_castling_and_promotion_stay_full_tier(self):
        castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertFalse(RealtimeController._fast_tier_eligible(
            castle, chess.Move.from_uci("e1g1")))
        promo = chess.Board("4k3/P7/8/8/8/8/8/3QK3 w - - 0 1")
        self.assertFalse(RealtimeController._fast_tier_eligible(
            promo, chess.Move.from_uci("a7a8q")))
        start = chess.Board()
        self.assertTrue(RealtimeController._fast_tier_eligible(
            start, chess.Move.from_uci("e2e4")))


class TestOverlayRecoveryAndCache(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def test_occlusion_blocks_but_recovery_continues(self):
        from types import SimpleNamespace
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        occluded = extract_roi(np.zeros((384, 384, 3), np.uint8))
        for seq in range(1, 6):
            self.assertIsNone(tracker.observe(
                occluded, seq, time.perf_counter_ns(), self.geometry))
        self.assertEqual(tracker.votes, 0)
        moved = board.copy(stack=False)
        moved.push_uci("e2e4")
        result = None
        captured_ns = time.perf_counter_ns()
        for index in range(6, 12):
            result = tracker.observe(extract_roi(render(moved)), index,
                                     captured_ns + (index - 6) * 50_000_000,
                                     self.geometry)
        self.assertIsNotNone(result)
        self.assertEqual(result.move.uci(), "e2e4")

    def test_identical_content_skips_reextract(self):
        from types import SimpleNamespace
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller.ledger = TimingLedger()
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller._feat_cache = None
        roi = render(board)
        first = SimpleNamespace(roi=roi, content_rev=7, geometry_version=(0, 0, 384),
                                capture_seq=1)
        features, cached = controller._roi_features(first)
        self.assertIsNotNone(features)
        self.assertFalse(cached)
        second = SimpleNamespace(roi=roi.copy(), content_rev=7, geometry_version=(0, 0, 384),
                                 capture_seq=2)
        features2, cached2 = controller._roi_features(second)
        self.assertTrue(cached2)
        self.assertEqual(controller.frames_processed, 1)
        self.assertEqual(controller.frames_skipped_identical, 1)
        third = SimpleNamespace(roi=render(board), content_rev=8, geometry_version=(0, 0, 384),
                                capture_seq=3)
        _, cached3 = controller._roi_features(third)
        self.assertFalse(cached3)
        self.assertEqual(controller.frames_processed, 2)


class TestSpecialMoveControllerCommit(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller_with_mock_player(self, board):
        from types import SimpleNamespace
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        events = []
        player = SimpleNamespace(
            board=board, log=lambda message: events.append(message),
            move_count=0, _tracker=None)

        def _push(move):
            player.board.push(move)
            return True

        player._board_push = _push
        player._mark_progress = lambda label: events.append(label)
        player._match_ply = lambda move, info: events.append(move.uci())
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.seq = 0
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.position_update_ms = None
        return controller, player, events

    def _observe(self, controller, board, first_seq):
        features = extract_roi(render(board, controller.tracker.flipped),
                               controller.tracker.flipped)
        result = None
        controller.tracker.max_age_ns = max(
            controller.tracker.max_age_ns, 300_000_000)
        captured_ns = time.perf_counter_ns() - 200_000_000
        for index in range(5):
            result = controller.tracker.observe(
                features, first_seq + index,
                captured_ns + index * 40_000_000, self.geometry)
        return result, features

    def test_move_review_queues_only_confirmed_moves_for_selected_side(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        start = chess.Board()
        controller, player, events = self._controller_with_mock_player(start.copy())
        submit = Mock()
        player._move_review = SimpleNamespace(submit=submit)
        player._match_ply_async = Mock()
        player.side = "white"
        self.assertFalse(controller.ai_turn())
        self.assertFalse(controller.can_click())
        with self.assertRaisesRegex(OSError, "move-review-read-only"):
            controller._send_move_input("click", (1, 1), (2, 2), chess.Move.from_uci("e2e4"), 1)

        after = start.copy()
        after.push_uci("e2e4")
        move, features = self._observe(controller, after, 1)
        submit.assert_not_called()
        self.assertTrue(controller.commit(move, features))
        self.assertEqual(submit.call_args.args[0].fen(), start.fen())
        self.assertEqual(submit.call_args.args[1].uci(), "e2e4")
        self.assertTrue(any(
            "[move-review] queued confirmed move=e4 uci=e2e4" in event
            for event in events))

        after.push_uci("e7e5")
        move, features = self._observe(controller, after, 6)
        self.assertTrue(controller.commit(move, features))
        self.assertEqual(player.board.fen(), after.fen())
        self.assertEqual(submit.call_count, 1)
        player._match_ply_async.assert_not_called()

    def test_castling_end_to_end_through_commit(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        controller, player, _ = self._controller_with_mock_player(board)
        board.push_uci("e1g1")
        transition, features = self._observe(controller, board, 1)
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move.uci(), "e1g1")
        player.board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        controller.tracker = LegalRoiTracker(
            chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
            extract_roi(render(chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"))),
            self.geometry)
        castled = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        castled.push_uci("e1g1")
        transition, features = self._observe(controller, castled, 20)
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move.uci(), "e1g1")
        self.assertTrue(controller.commit(transition, features))
        self.assertEqual(player.board.fen(), castled.fen())

    def test_verified_opponent_move_resolves_safe_turn_uncertainty(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("d7d5")
        controller, player, _ = self._controller_with_mock_player(board)
        player.side = "black"
        player._turn_uncertain = True
        player._turn_uncertain_evidence = [{"source": "safe-opponent-default"}]
        after = board.copy(stack=True)
        after.push_uci("e4d5")
        transition = next(t for t in controller.tracker.transitions
                          if t.move == chess.Move.from_uci("e4d5"))
        features = extract_roi(render(after))

        self.assertTrue(controller.commit(transition, features, own=False))

        self.assertFalse(player._turn_uncertain)
        self.assertEqual(player._turn_uncertain_evidence[0]["source"],
                         "observed-opponent-legal-transition")
        self.assertTrue(controller.ai_turn())

    def test_promotion_end_to_end_through_commit(self):
        start = chess.Board("4k3/P7/8/8/8/8/8/3QK3 w - - 0 1")
        controller, player, _ = self._controller_with_mock_player(start)
        promoted = chess.Board("4k3/P7/8/8/8/8/8/3QK3 w - - 0 1")
        promoted.push_uci("a7a8q")
        controller.tracker = LegalRoiTracker(start, extract_roi(render(start)), self.geometry)
        transition, features = self._observe(controller, promoted, 1)
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move.uci(), "a7a8q")
        player.board = chess.Board("4k3/P7/8/8/8/8/8/3QK3 w - - 0 1")
        self.assertTrue(controller.commit(transition, features))
        self.assertEqual(player.board.fen(), promoted.fen())

    def test_vertical_promotion_chooses_queen_from_two_fresh_frames(self):
        from contextlib import nullcontext
        from pathlib import Path
        from types import SimpleNamespace

        import cv2

        from screen_autoplay import BoardGeometry, ScreenAutoPlayer

        image = cv2.imread(str(Path(__file__).parent / "fixtures"
                               / "promotion_vertical_reference.png"))
        self.assertIsNotNone(image)
        start = chess.Board("4k3/7P/8/8/8/8/8/4K3 w - - 0 1")
        controller, player, _ = self._controller_with_mock_player(start)
        move = chess.Move.from_uci("h7h8q")
        detector = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        detector.geom = BoardGeometry(0, 0, 618)
        detector.flipped = False
        detector._capture_to_input_xy = lambda x, y: (round(x), round(y))
        self.assertIsNone(detector._promotion_column_choice(render(start), move))
        self.assertEqual(detector._promotion_column_choice(image, move), (579, 39))
        detector.flipped = True
        self.assertEqual(detector._promotion_column_choice(
            cv2.rotate(image, cv2.ROTATE_180), move), (39, 579))
        detector.flipped = False

        clicks = []
        player.stop_event = threading.Event()
        player._promotion_column_choice = detector._promotion_column_choice
        player._find_promotion_dialog_queen = lambda frame, promotion: None
        player._control_input_transaction = nullcontext
        controller.geometry = lambda: (0, 0, 618, False)
        controller.can_click = lambda points: True
        controller._input_move_is_current = lambda candidate, rev: (
            candidate in start.legal_moves and rev == controller.tracker.revision)
        controller.input = SimpleNamespace(click=lambda x, y: clicks.append((x, y)))
        snapshots = iter(
            SimpleNamespace(capture_seq=sequence, age=lambda: 0.0,
                            geometry_version=(0, 0, 618), frame=image)
            for sequence in (10, 11)
        )
        controller.broker = SimpleNamespace(
            request_full_frame=lambda: None,
            wait_full_after=lambda sequence, timeout: next(snapshots, None),
        )

        self.assertTrue(controller.select_promotion(move))
        self.assertEqual(clicks, [(579, 39)])
        self.assertEqual(controller._promotion_selection_proof[4], 11)

    def test_auto_queen_promotion_requires_stable_live_identity(self):
        from types import SimpleNamespace

        start = chess.Board("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
        controller, player, _ = self._controller_with_mock_player(start)
        move = chess.Move.from_uci("b7b8q")
        promoted = start.copy(stack=True)
        promoted.push(move)
        frame = render(promoted)
        snapshots = [
            SimpleNamespace(
                capture_seq=sequence,
                age=lambda: 0.0,
                geometry_version=(0, 0, 384),
                frame=frame,
                roi=frame,
            )
            for sequence in (10, 11)
        ]
        player.stop_event = threading.Event()
        player.geom = SimpleNamespace(left=0, top=0, size=384)
        player.flipped = False
        player._find_promotion_dialog_queen = lambda frame, promotion: None
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80,
            }
        }
        controller.geometry = lambda: (0, 0, 384, False)
        controller._roi_features = lambda snap: (extract_roi(snap.roi), False)
        controller.broker = SimpleNamespace(
            request_full_frame=lambda: None,
            wait_full_after=lambda sequence, timeout: next(
                (snap for snap in snapshots if snap.capture_seq > sequence),
                None),
        )
        unpromoted_frame = render(start)
        unpromoted_snap = SimpleNamespace(
            capture_seq=9,
            age=lambda: 0.0,
            geometry_version=(0, 0, 384),
            frame=unpromoted_frame,
            roi=unpromoted_frame,
        )
        self.assertIsNone(controller._promotion_auto_choice_evidence(
            move, unpromoted_snap))
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 2.40, "R": 2.41, "B": 3.20, "N": 3.30,
                "P": 3.40, "K": 3.50,
            }
        }
        self.assertIsNone(controller._promotion_auto_choice_evidence(
            move, snapshots[0]))
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80,
            }
        }

        self.assertTrue(controller.select_promotion(move))
        proof = controller._promotion_selection_proof
        self.assertEqual(proof[:5], (
            controller.tracker.revision, start.fen(), move.uci(),
            move.promotion, 11))

    def test_queen_choice_proves_promotion_and_teaches_new_piece_template(self):
        start = chess.Board("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
        controller, player, _ = self._controller_with_mock_player(start)
        player._ai_move_count = 0
        player._verified_moves = 0
        player._sync_executed = 0
        move = chess.Move.from_uci("b7b8q")
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }
        player._find_promotion_dialog_queen = lambda frame, promotion: None
        controller._promotion_selection_proof = (
            controller.tracker.revision, start.fen(), move.uci(),
            move.promotion, 10, time.perf_counter_ns())
        promoted = start.copy(stack=True)
        promoted.push(move)
        features = extract_roi(render(promoted))
        frame = render(promoted)
        state = {}

        self.assertNotIn("Q", controller.tracker.atlas)
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 10, state, frame))
        proof = controller._promotion_selection_proof
        controller._promotion_selection_proof = None
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 11, state, frame))
        controller._promotion_selection_proof = proof
        player._find_promotion_dialog_queen = lambda frame, promotion: (10, 20)
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 11, state, frame))
        player._find_promotion_dialog_queen = lambda frame, promotion: None
        transition = controller._promotion_choice_step(
            features, move, 11, state, frame)
        self.assertIsNone(transition)

        player._template_distance_table = lambda frame: {
            move.to_square: {
                "R": 0.10, "Q": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 12, {}, frame))
        player._template_distance_table = lambda frame: None
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 13, {}, frame))
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 2.40, "R": 2.41, "B": 3.20, "N": 3.30,
                "P": 3.40, "K": 3.50, "q": 4.00,
            }
        }
        self.assertIsNone(controller._promotion_choice_step(
            features, move, 14, {}, frame))
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }

        noisy = RoiFeatures(features.pixels.copy(), features.texture.copy(),
                            features.backgrounds.copy())
        noisy.texture[chess.A3] = controller.tracker.empty_threshold + 0.1
        self.assertIsNone(controller._promotion_choice_step(
            noisy, move, 14, state, frame))
        state = {}
        first = controller._verify_step(
            features, move, 15, time.perf_counter_ns(), self.geometry,
            state, snap_frame=frame)
        kind, transition = controller._verify_step(
            features, move, 16, time.perf_counter_ns(), self.geometry,
            state, snap_frame=frame)

        self.assertEqual(first, (None, None))
        self.assertEqual(kind, "promotion-choice")
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move, move)

        underpromotion = chess.Move.from_uci("b7b8r")
        controller._promotion_selection_proof = (
            controller.tracker.revision, start.fen(),
            underpromotion.uci(), underpromotion.promotion,
            20, time.perf_counter_ns())
        player.board = start.copy(stack=True)
        player._template_distance_table = lambda frame: {
            underpromotion.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }
        underpromotion_state = {}
        self.assertIsNone(controller._promotion_choice_step(
            features, underpromotion, 21, underpromotion_state, frame))
        self.assertEqual(underpromotion_state.get("promotion_choice_votes", 0), 0)
        verify_state = {}
        for sequence in (21, 22, 23):
            self.assertEqual(controller._verify_step(
                features, underpromotion, sequence,
                time.perf_counter_ns(), self.geometry, verify_state,
                snap_frame=frame), (None, None))
        self.assertEqual(verify_state.get("occ_votes", 0), 0)
        controller._promotion_selection_proof = proof
        player.board = start.copy(stack=True)
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 0.10, "R": 0.48, "B": 0.57, "N": 0.63,
                "P": 0.72, "K": 0.80, "q": 0.44,
            }
        }
        self.assertTrue(controller.commit(transition, features, own=True))
        self.assertEqual(player.board.fen(), promoted.fen())
        self.assertIn("Q", controller.tracker.atlas)
        self.assertTrue(controller.tracker.piece_identity_matches(
            "Q", features.pixels[chess.B8]))

    def test_commit_serializes_board_and_revision_for_hint_snapshot(self):
        start = chess.Board()
        controller, player, _ = self._controller_with_mock_player(start)
        player._board_lock = threading.RLock()
        after = start.copy(stack=True)
        after.push_uci("e2e4")
        transition, features = self._observe(controller, after, 1)
        self.assertIsNotNone(transition)
        expected_revision = controller.tracker.revision + 1
        push_started = threading.Event()
        release_push = threading.Event()
        commit_result = []
        snapshot = []
        snapshot_attempting = threading.Event()
        snapshot_done = threading.Event()

        def blocking_push(move):
            player.board.push(move)
            push_started.set()
            release_push.wait(1.0)
            return True

        def commit_transition():
            commit_result.append(controller.commit(transition, features))

        def read_hint_snapshot():
            snapshot_attempting.set()
            with player._board_lock:
                snapshot.append((player.board.fen(), controller.tracker.revision))
                snapshot_done.set()

        player._board_push = blocking_push
        commit_thread = threading.Thread(target=commit_transition)
        commit_thread.start()
        self.assertTrue(push_started.wait(1.0))
        snapshot_thread = threading.Thread(target=read_hint_snapshot)
        snapshot_thread.start()
        self.assertTrue(snapshot_attempting.wait(1.0))
        self.assertFalse(snapshot_done.wait(0.03))
        release_push.set()
        commit_thread.join(timeout=2.0)
        snapshot_thread.join(timeout=2.0)
        self.assertFalse(commit_thread.is_alive())
        self.assertFalse(snapshot_thread.is_alive())
        self.assertEqual(commit_result, [True])
        self.assertEqual(snapshot, [(after.fen(), expected_revision)])


class TestFailureCooldown(unittest.TestCase):
    def test_environmental_blocks_wait_immediately(self):
        from screen_autoplay import FailureCooldown
        for reason in ("window-not-ready:board-covered",
                       "window-not-ready:foreground-changed:X",
                       "geometry-changed"):
            cd = FailureCooldown()
            self.assertEqual(cd.note(False, 4, reason), "wait")
            self.assertEqual(cd.streak, 1)

    def test_positional_recovers_then_cools_down(self):
        from screen_autoplay import FailureCooldown
        cd = FailureCooldown(streak_limit=3)
        self.assertEqual(cd.note(False, 4, "confirm-timeout"), "recover")
        self.assertEqual(cd.note(False, 4, "confirm-timeout"), "recover")
        self.assertEqual(cd.note(False, 4, "verify-failed"), "wait")
        self.assertEqual(cd.cooldowns, 0)

    def test_success_and_board_change_reset(self):
        from screen_autoplay import FailureCooldown
        cd = FailureCooldown(streak_limit=2)
        cd.note(False, 4, "confirm-timeout")
        self.assertEqual(cd.note(True, 5, None), "continue")
        self.assertEqual(cd.streak, 0)
        cd.note(False, 5, "confirm-timeout")
        self.assertEqual(cd.note(False, 6, "confirm-timeout"), "recover")
        self.assertEqual(cd.streak, 1)


class TestBoardWindowGate(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def _controller(self, hit_hwnd):
        from types import SimpleNamespace
        import threading
        import screen_autoplay as rt
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board, flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(),
            _input_window_ready=lambda points: True)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.input = SimpleNamespace(window_identity=lambda: ("w1",))
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
        controller._last_window_block = None
        self._patched_point = rt.hwnd_at_point
        self._patched_title = rt.hwnd_title
        rt.hwnd_at_point = lambda x, y: hit_hwnd
        rt.hwnd_title = lambda hwnd, limit=80: ("Overlay" if hwnd != self.BOARD_HWND else "Board")
        self.addCleanup(setattr, rt, "hwnd_at_point", self._patched_point)
        self.addCleanup(setattr, rt, "hwnd_title", self._patched_title)
        return controller

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_covered_board_reports_covering_window(self):
        controller = self._controller(777)
        self.assertFalse(controller.can_click([(10, 20)]))
        self.assertTrue(str(controller._last_window_block).startswith("board-covered:"))

    def test_foreground_elsewhere_does_not_block(self):

        controller = self._controller(self.BOARD_HWND)
        controller.window = ("something-else-entirely",)
        self.assertTrue(controller.can_click([(10, 20)]))

    def test_geometry_change_reports_reason(self):
        controller = self._controller(self.BOARD_HWND)
        controller.player.geom = SimpleNamespace(left=5, top=0, size=384)
        self.assertFalse(controller.can_click([]))
        self.assertEqual(controller._last_window_block, "geometry-changed")

    def test_gone_board_reports_reason(self):
        controller = self._controller(None)
        self.assertFalse(controller.can_click([]))
        self.assertEqual(controller._last_window_block, "board-gone")

    def test_search_runs_while_click_blocked(self):
        controller = self._controller(777)
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.turn_detected_ns = None
        controller.pending = None
        controller.confirm_current = lambda deadline: True
        engine = object()
        controller.search = SimpleNamespace(
            engine=engine,
            choose=lambda *args, **kwargs: (
                chess.Move.from_uci("e2e4"), {"depth": 8}))
        controller.player.stockfish = engine
        import threading
        controller.player._sf_lock = threading.Lock()
        controller.player.board = chess.Board()
        controller.player._set_state = lambda state: None
        controller.player.click_mode = "clicks"
        controller.player._normalize_click_mode = lambda mode: "clicks"
        self.assertFalse(controller.execute())
        self.assertTrue(str(controller._last_execute_block).startswith("click-blocked:"))
        self.assertIsNotNone(controller.pending)
        self.assertEqual(controller.pending["move"].uci(), "e2e4")


class TestExecuteStaleDeadline(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def test_stale_turn_gets_fresh_budget_and_completes(self):
        from types import SimpleNamespace
        import threading
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        transition = next(t for t in tracker.transitions
                          if t.move.uci() == "e2e4")
        after_features = extract_roi(render(after))
        engine = object()
        messages = []
        player = SimpleNamespace(
            side="white", board=chess.Board(), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), dry_click=False, hint_mode=False,
            click_mode="clicks", stockfish=engine,
            log=lambda message: messages.append(str(message)),
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _clicks=0, _tracker=None, _trusted_legal_lineage=False,
            _screen_state_verified=True,
            _screen_state_proof="test-fixture-live-board",
            _last_move_uci=None)
        player._normalize_click_mode = lambda mode: "clicks"
        player._set_state = lambda state: None
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        player._input_window_ready = lambda points: True
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        player._sf_lock = threading.Lock()
        player.latency = SimpleNamespace(update=lambda **kwargs: None)
        search = SimpleNamespace(engine=engine, choose=lambda *args, **kwargs: (
            chess.Move.from_uci("e2e4"), {"depth": 8}))
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = search
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",), click=lambda x, y: None,
            drag=lambda src, dst: None)
        controller.window = ("w1",)
        controller.coordinates = {sq: (10, 10) for sq in chess.SQUARES}
        controller.turn_detected_ns = time.perf_counter_ns() - 10_000_000_000
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: ("fast", transition, after_features)
        controller._last_verify_info = {"started_ns": time.perf_counter_ns()}
        controller.turn_detected_ns = time.perf_counter_ns() - 10_000_000_000
        controller.board_hwnd = 999999
        controller.pending = None
        controller._source_selected = None
        import screen_autoplay as rt
        _saved_point, _saved_title = rt.hwnd_at_point, rt.hwnd_title
        rt.hwnd_at_point = lambda x, y: 999999
        self.addCleanup(setattr, rt, "hwnd_at_point", _saved_point)
        self.addCleanup(setattr, rt, "hwnd_title", _saved_title)
        controller._last_execute_block = None
        controller._last_window_block = None
        controller._last_settle_ms = None
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        before = time.perf_counter_ns()
        self.assertTrue(controller.execute())
        self.assertEqual(player.board.fen(), after.fen())


        self.assertTrue(any("deadline refreshed" in message for message in messages),
                        messages)


class TestLateAdopt(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def test_landed_move_adopted_without_reclick(self):
        from types import SimpleNamespace
        import threading
        import screen_autoplay as rt
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        transition = next(t for t in tracker.transitions if t.move.uci() == "e2e4")
        after_features = extract_roi(render(after))
        engine = object()
        clicks = []
        player = SimpleNamespace(
            side="white", board=chess.Board(), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), dry_click=False, hint_mode=False,
            click_mode="clicks", stockfish=engine, log=lambda message: None,
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _clicks=0, _tracker=None,
            latency=SimpleNamespace(update=lambda **kwargs: None))
        player._normalize_click_mode = lambda mode: "clicks"
        player._set_state = lambda state: None
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        player._input_window_ready = lambda points: True
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        player._sf_lock = threading.Lock()
        search = SimpleNamespace(engine=engine, choose=lambda *args, **kwargs: (
            chess.Move.from_uci("e2e4"), {"depth": 8}))
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(after), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = search
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",),
            click=lambda x, y: clicks.append((x, y)),
            drag=lambda src, dst: None)
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10, 10) for sq in chess.SQUARES}
        controller.turn_detected_ns = time.perf_counter_ns()
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        controller._last_settle_ms = None
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller.pending = None
        controller._source_selected = None
        controller._last_execute_block = None
        controller._last_window_block = None
        controller._last_verify_info = {"started_ns": time.perf_counter_ns()}
        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: ("fast", transition, after_features)
        for seq in range(1, 5):
            tracker.observe(extract_roi(render(after)), seq,
                            time.perf_counter_ns(), self.geometry,
                            expected=chess.Move.from_uci("e2e4"))
        snaps["n"] = 4
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: self.BOARD_HWND
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        self.assertTrue(controller.execute())
        self.assertEqual(clicks, [])
        self.assertEqual(player.board.fen(), after.fen())
        self.assertTrue(controller.ledger.turns[-1]["late_adopted"])


class TestRecoverOrGiveUp(unittest.TestCase):
    def _controller(self, recover_results):
        from types import SimpleNamespace
        import threading
        calls = {"n": 0, "recovering": 0}

        def fake_recover(reason):
            calls["n"] += 1
            return recover_results[min(calls["n"] - 1, len(recover_results) - 1)]

        controller = RealtimeController.__new__(RealtimeController)
        controller.recover = fake_recover
        controller._heal_light = lambda: False
        controller._recover_fails = 0
        controller._last_full_recover_ns = 0.0
        board = chess.Board()
        controller.tracker = LegalRoiTracker(
            board, extract_roi(render(board)), (0, 0, 384, False))
        controller.profile = PROFILES[DEFAULT_PROFILE]
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            log=lambda message: None, stop_event=threading.Event())
        controller.player = player
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller.fresh = fake_fresh

        def fake_recovering_wait(reason):
            calls["recovering"] += 1
            return True

        controller._recovering_wait = fake_recovering_wait
        return controller, calls

    def test_unconfirmed_own_transition_is_logged_as_pending(self):
        controller, _calls = self._controller([False])
        messages = []
        controller._desync_proven = lambda: False
        controller.player.log = messages.append
        controller.player.stop_event.wait = lambda timeout: False

        self.assertTrue(controller._recover_or_give_up(
            "own_transition_not_seen"))

        self.assertTrue(any("move transition still unconfirmed" in message
                            for message in messages))
        self.assertFalse(any("recovery failed" in message
                             for message in messages))

    def test_never_halts_and_backs_off(self):
        controller, calls = self._controller([False] * 30)
        for _ in range(15):
            self.assertTrue(controller._recover_or_give_up("own_transition_not_seen"))
        self.assertEqual(calls["n"], 0)
        self.assertGreaterEqual(calls["recovering"], 1)

    def test_proven_desync_runs_full_recover(self):
        controller, calls = self._controller([True])
        controller.player.geom = SimpleNamespace(left=900, top=700, size=384)
        self.assertTrue(controller._desync_proven())
        self.assertTrue(controller._recover_or_give_up("opponent-stuck"))
        self.assertEqual(calls["n"], 1)
        self.assertEqual(controller._recover_fails, 0)

    def test_success_resets_counter(self):
        heals = {"n": 0}
        controller, calls = self._controller([True])
        controller._heal_light = lambda: (heals.__setitem__("n", heals["n"] + 1),
                                           True)[1]
        for _ in range(4):
            self.assertTrue(controller._recover_or_give_up("x"))
        self.assertEqual(controller._recover_fails, 0)
        self.assertEqual(calls["n"], 0)
        self.assertEqual(heals["n"], 4)

    def test_recovering_wait_resumes_on_calm_screen(self):
        import threading
        import time as _time
        from types import SimpleNamespace
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)),
                                  (0, 0, 384, False))
        states = []
        player = SimpleNamespace(
            log=lambda message: None, stop_event=threading.Event(),
            state="REALTIME_VERIFY")
        player._set_state = lambda state: (states.append(state),
                                            setattr(player, "state", state))
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller._recover_fails = 12
        snaps = {"n": 0}

        def fake_fresh(timeout=0.25):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=_time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller.fresh = fake_fresh
        self.assertTrue(controller._recovering_wait("own_transition_not_seen"))
        self.assertIn("REALTIME_RECOVERING", states)
        self.assertIn("REALTIME_WAIT", states)
        self.assertEqual(controller._recover_fails, 0)

    def test_recovering_wait_timeout_resets_retry_budget(self):
        player = SimpleNamespace(
            log=Mock(), stop_event=threading.Event(), _set_state=Mock())
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller._recover_fails = 12

        with patch("screen_autoplay.time.monotonic",
                   side_effect=[10.0, 71.0]):
            self.assertTrue(
                controller._recovering_wait("own_transition_not_seen"))

        self.assertEqual(controller._recover_fails, 0)
        player._set_state.assert_called_once_with("REALTIME_RECOVERING")
        self.assertGreaterEqual(player.log.call_count, 2)
        self.assertIn("keeping session alive",
                      player.log.call_args_list[1].args[0])


class TestPendingLifecycle(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def _live_controller(self, hit_hwnd):
        from types import SimpleNamespace
        import threading
        import screen_autoplay as rt
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        transition = next(t for t in tracker.transitions if t.move.uci() == "e2e4")
        after_features = extract_roi(render(after))
        engine = object()
        states = []
        clicks = []
        player = SimpleNamespace(
            side="white", board=chess.Board(), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), dry_click=False, hint_mode=False,
            click_mode="clicks", stockfish=engine, log=lambda message: None,
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _clicks=0, _tracker=None, latency=SimpleNamespace(update=lambda **kwargs: None))
        player._normalize_click_mode = lambda mode: "clicks"
        player._set_state = lambda state: states.append(state)
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        player._sf_lock = threading.Lock()
        search_calls = {"n": 0}

        def choose(*args, **kwargs):
            search_calls["n"] += 1
            return chess.Move.from_uci("e2e4"), {"depth": 8}

        search = SimpleNamespace(engine=engine, choose=choose)
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = search
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",),
            click=lambda x, y: clicks.append((x, y)),
            drag=lambda src, dst: clicks.append((src, dst)))
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10, 10) for sq in chess.SQUARES}
        controller.turn_detected_ns = None
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        controller._last_settle_ms = None
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller.pending = None
        controller._source_selected = None
        controller._last_execute_block = None
        controller._last_window_block = None
        controller._last_verify_info = {"started_ns": time.perf_counter_ns()}
        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: ("fast", transition, after_features)
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: hit_hwnd() if callable(hit_hwnd) else hit_hwnd
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        env = {"controller": controller, "player": player, "states": states,
               "clicks": clicks, "search_calls": search_calls, "after": after}
        return env

    def test_pending_used_after_overlay_heals(self):
        env = self._live_controller(777)
        controller = env["controller"]

        self.assertFalse(controller.execute())
        self.assertEqual(env["search_calls"]["n"], 1)
        self.assertEqual(env["clicks"], [])
        self.assertIsNotNone(controller.pending)
        self.assertIn("REALTIME_THINK", env["states"])


        import screen_autoplay as rt
        rt.hwnd_at_point = lambda x, y: self.BOARD_HWND
        self.assertTrue(controller.execute())
        self.assertEqual(env["search_calls"]["n"], 1)
        self.assertEqual(len(env["clicks"]), 2)
        self.assertIsNone(controller.pending)
        self.assertEqual(env["player"].board.fen(), env["after"].fen())
        self.assertIn("REALTIME_INPUT", env["states"])
        self.assertIn("REALTIME_VERIFY", env["states"])

    def test_pending_discarded_on_revision_change(self):
        env = self._live_controller(777)
        controller = env["controller"]
        self.assertFalse(controller.execute())
        self.assertIsNotNone(controller.pending)
        env["player"].board.push_uci("e2e4")
        env["player"].board.push_uci("e7e5")
        controller.tracker.adopt(env["player"].board,
                                 extract_roi(render(env["player"].board)))
        import screen_autoplay as rt
        rt.hwnd_at_point = lambda x, y: self.BOARD_HWND
        controller.verify = lambda move, deadline: (None, None, None)
        self.assertFalse(controller.execute())

        self.assertEqual(env["search_calls"]["n"], 2)


class TestBrokerBackendFallback(unittest.TestCase):
    def test_dxcam_failure_falls_back_to_mss(self):
        import sys as _sys
        import threading
        import time as _time
        import numpy as _np
        from screen_autoplay import FrameBroker
        box = {"left": 0, "top": 0, "width": 64, "height": 64}
        stop = threading.Event()

        def grab_full():
            return _np.full((200, 200, 4), 64, _np.uint8)

        def grab_box(_box):
            return _np.full((64, 64, 4), 64, _np.uint8)

        broker = FrameBroker(
            grab_full, grab_box,
            lambda: ((0, 0, 64), box, (0, 0, 64)), stop, log=lambda *a: None)
        broker._mon_shape = (200, 200, 4)
        broker.realtime = True
        broker.target_capture_hz = 60
        broker.use_dxcam = True
        saved = _sys.modules.get("dxcam")
        _sys.modules["dxcam"] = None
        try:
            broker.ensure_running()
            deadline = _time.perf_counter() + 2.0
            while _time.perf_counter() < deadline and len(broker._ring) < 3:
                _time.sleep(0.05)
            backends = dict(broker._backend_used)
        finally:
            stop.set()
            if saved is not None:
                _sys.modules["dxcam"] = saved
            else:
                _sys.modules.pop("dxcam", None)
        self.assertGreaterEqual(len(broker._ring), 1)
        self.assertGreater(backends.get("mss", 0), 0)

    def test_hi_res_timer_idempotent(self):
        from screen_autoplay import ensure_hi_res_timer
        first = ensure_hi_res_timer()
        self.assertEqual(ensure_hi_res_timer(), first)


class TestOwnHighlightOverlap(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _after_e4(self):
        board = chess.Board()
        board.push_uci("e2e4")
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        return board, tracker

    def _highlighted(self, board, square, amount=0.06):
        frame = render(board).astype(np.float32) / 255.0
        file_, rank = chess.square_file(square), chess.square_rank(square)
        row, column = 7 - rank, file_
        frame[row * 48:(row + 1) * 48, column * 48:(column + 1) * 48] += amount
        return np.clip(frame * 255.0, 0, 255).astype(np.uint8)

    def test_fading_source_highlight_does_not_veto_opponent(self):
        board, tracker = self._after_e4()
        opponent = board.copy(stack=False)
        opponent.push_uci("e7e5")
        features = extract_roi(render(opponent))


        features.pixels[chess.E4] = np.clip(features.pixels[chess.E4] + 0.25, 0, 1)
        entry = next(t for t in tracker.transitions if t.move.uci() == "e7e5")
        residue = np.zeros(64)
        residue[chess.E7] = 0.08
        residue[chess.E5] = 0.08
        residue[chess.E4] = 0.40

        self.assertFalse(tracker.matches(entry, features, residue))
        tracker.last_own = (chess.E2, chess.E4)
        self.assertTrue(tracker.matches(entry, features, residue))

    def test_adopt_clears_one_shot_tolerance(self):
        board, tracker = self._after_e4()
        tracker.last_own = (chess.E2, chess.E4)
        tracker.adopt(board, extract_roi(render(board)))
        self.assertIsNone(tracker.last_own)

    def test_pending_own_covers_uncommitted_source(self):


        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("h7h5")
        board.push_uci("a2a3")
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        replied = board.copy(stack=False)
        replied.push_uci("g8f6")
        features = extract_roi(render(replied))
        entry = next(t for t in tracker.transitions if t.move.uci() == "g8f6")
        residue = np.zeros(64)
        residue[chess.G8] = 0.09
        residue[chess.F6] = 0.09
        residue[chess.D2] = 0.40
        self.assertFalse(tracker.matches(entry, features, residue))
        tracker.pending_own = (chess.D2, chess.D4)
        self.assertTrue(tracker.matches(entry, features, residue))

    def test_large_foreign_change_still_vetoes(self):
        board, tracker = self._after_e4()
        opponent = board.copy(stack=False)
        opponent.push_uci("e7e5")
        features = extract_roi(render(opponent))
        entry = next(t for t in tracker.transitions if t.move.uci() == "e7e5")
        residue = np.zeros(64)
        residue[chess.E7] = 0.08
        residue[chess.E5] = 0.08
        residue[chess.E3] = 0.45
        tracker.last_own = (chess.E2, chess.E4)
        self.assertFalse(tracker.matches(entry, features, residue))

    def test_highlight_scale_noise_tolerated(self):


        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("h7h5")
        board.push_uci("a2a3")
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        replied = board.copy(stack=False)
        replied.push_uci("g8f6")
        features = extract_roi(render(replied))
        entry = next(t for t in tracker.transitions if t.move.uci() == "g8f6")
        residue = np.zeros(64)
        residue[chess.G8] = 0.09
        residue[chess.F6] = 0.09
        residue[chess.D1] = 0.18
        self.assertTrue(tracker.matches(entry, features, residue))


class TestLegalReadopt(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self, board):
        from types import SimpleNamespace
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            log=lambda message: None, move_count=0, _ai_move_count=0,
            _verified_moves=0, _sync_executed=0, _tracker=None)
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.seq = 0
        controller.ledger = TimingLedger()
        controller.position_update_ms = None
        return controller, player

    def test_readopt_own_late_move(self):
        from screen_autoplay import calibration_margin
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("h7h5")
        controller, player = self._controller(board)
        moved = board.copy(stack=False)
        moved.push_uci("d2d4")
        features = extract_roi(render(moved))
        self.assertIsNotNone(calibration_margin(moved, features))
        self.assertIsNone(calibration_margin(board, features))
        self.assertTrue(controller._legal_readopt(features))
        self.assertEqual(player.board.fen(), moved.fen())
        self.assertEqual(player._ai_move_count, 1)

    def test_readopt_visually_proven_castle_with_unknown_startup_rights(self):
        board = chess.Board()
        for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "b1c3",
                    "g8f6", "f1b5", "f8b4", "d1e2"):
            board.push_uci(uci)
        board.castling_rights = chess.BB_EMPTY
        controller, player = self._controller(board)
        player.side = "white"
        after = board.copy(stack=True)
        after.castling_rights |= chess.BB_H8
        after.push_uci("e8g8")

        self.assertFalse(any(
            entry.move == chess.Move.from_uci("e8g8")
            for entry in controller.tracker.transitions))
        self.assertTrue(controller._legal_readopt(
            extract_roi(render(after))))
        self.assertEqual(player.board.board_fen(), after.board_fen())
        self.assertEqual(player.board.castling_rights, chess.BB_EMPTY)
        self.assertEqual(player.board.peek().uci(), "e8g8")

    def test_readopt_refuses_stalemate_and_garbage(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("h7h5")
        controller, _ = self._controller(board)

        self.assertFalse(controller._legal_readopt(extract_roi(render(board))))

        noisy = (np.random.RandomState(3).rand(384, 384, 3) * 255).astype(np.uint8)
        self.assertFalse(controller._legal_readopt(extract_roi(noisy)))

    def test_geometry_follow_updates_and_noops(self):
        import sys as _sys
        import threading
        from types import SimpleNamespace
        import screen_autoplay as _sa
        controller = RealtimeController.__new__(RealtimeController)
        player = SimpleNamespace(
            flipped=False, log=lambda message: None,
            geom=SimpleNamespace(left=0, top=0, size=64),
            _capture_to_input_xy=lambda x, y: (int(x), int(y)))
        controller.player = player
        controller.coordinates = {}
        controller.board_hwnd = None
        controller._feat_cache = None
        controller.broker = SimpleNamespace(
            wait_full_after=lambda seq, timeout: SimpleNamespace(frame=np.zeros((200, 200, 4), np.uint8),
                                                                  capture_seq=seq + 1, age=lambda: 0),
            request_full_frame=lambda: None)
        saved = _sa.ScreenBoardDetector
        _sa.ScreenBoardDetector = lambda: SimpleNamespace(
            find=lambda frame: SimpleNamespace(left=10, top=20, size=64))
        try:
            controller.geometry = lambda: (int(player.geom.left), int(player.geom.top),
                                           int(player.geom.size), bool(player.flipped))
            controller._geom_follow_candidate = None
            controller._geom_follow_votes = 0
            controller._opp_candidate = None
            controller._opp_votes = 0
            controller._opp_in_transition = False

            for _ in range(11):
                self.assertFalse(controller._geometry_follow())
            self.assertTrue(controller._geometry_follow())
            self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                             (10, 20, 64))
            self.assertFalse(controller._geometry_follow())
        finally:
            _sa.ScreenBoardDetector = saved

    def test_geometry_confirmed_cache_survives_tracker_reset_and_brief_miss(self):
        import collections
        from types import SimpleNamespace
        import screen_autoplay as _sa
        controller = RealtimeController.__new__(RealtimeController)
        player = SimpleNamespace(
            flipped=False, log=lambda message: None,
            geom=SimpleNamespace(left=10, top=20, size=64),
            _capture_to_input_xy=lambda x, y: (int(x), int(y)))
        controller.player = player
        controller.tracker = SimpleNamespace(
            geometry=(10, 20, 64, False))
        controller.coordinates = {}
        controller.board_hwnd = None
        controller._feat_cache = None
        controller.broker = SimpleNamespace(
            latest=lambda: None,
            wait_full_after=lambda seq, timeout: SimpleNamespace(
                frame=np.zeros((200, 200, 4), np.uint8),
                capture_seq=seq + 1, age=lambda: 0),
            request_full_frame=lambda: None)
        controller.geometry = lambda: (player.geom.left, player.geom.top,
                                       player.geom.size, player.flipped)
        controller._geom_follow_samples = collections.deque(maxlen=6)
        controller._geom_follow_confirmed_geometry = None
        controller._geom_follow_confirmed_votes = 0
        controller._geom_follow_candidate = None
        controller._geom_follow_votes = 0
        controller._geom_follow_candidate_index = None
        controller._geom_follow_sample_index = 0
        controller._geometry_coordinates_pending = False
        controller._geometry_rebase_pending = False
        found_geometry = SimpleNamespace(left=10, top=20, size=64)
        detections = [found_geometry] * 6 + [None, found_geometry, found_geometry]
        saved = _sa.ScreenBoardDetector
        _sa.ScreenBoardDetector = lambda: SimpleNamespace(
            min_size=64, max_size=1600,
            find=lambda frame: detections.pop(0))
        try:
            for _ in range(6):
                self.assertFalse(controller._geometry_follow())
            self.assertEqual(controller._geom_follow_status, "stable")
            controller._reset_tracker_scoped_state()
            self.assertEqual(controller._geom_follow_confirmed_geometry,
                             (10, 20, 64))
            self.assertFalse(controller._geometry_follow())
            self.assertEqual(controller._geom_follow_status, "detector-no-board")
            self.assertFalse(controller._geometry_follow())
            self.assertEqual(controller._geometry_proof_reason,
                             "revalidating-previously-confirmed-geometry-1/2")
            self.assertFalse(controller._geometry_follow())
            self.assertEqual(controller._geom_follow_status, "stable")
            self.assertEqual(controller._geometry_proof_reason,
                             "previously-confirmed-geometry-revalidated-2-consecutive-frames")
            player.geom.left = 11
            controller._reset_tracker_scoped_state()
            self.assertIsNone(controller._geom_follow_confirmed_geometry)
        finally:
            _sa.ScreenBoardDetector = saved

    def test_theme_mismatch_retries_fresh_frames_during_resync(self):
        import threading
        from types import SimpleNamespace
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.recognizer = SimpleNamespace(confirm_frames=3)
        player.stop_event = threading.Event()
        player._capture_seq = 0
        player._capture_last_seq = 0
        player._note_broker_stats = lambda: None
        player.log = lambda message: None
        frames = [
            SimpleNamespace(frame=np.zeros((8, 8, 3), np.uint8), capture_seq=1),
            SimpleNamespace(frame=np.ones((8, 8, 3), np.uint8), capture_seq=2),
        ]
        player._broker = SimpleNamespace(
            wait_after=lambda seq, timeout: frames.pop(0) if frames else None)
        confirmed = SimpleNamespace(board=chess.Board())
        calls = {"count": 0}
        def reconstruct(frame, turn):
            calls["count"] += 1
            if calls["count"] < 3:
                player._last_reconstruction_failure = "recognizer-theme-mismatch"
                return SimpleNamespace(board=None)
            player._last_reconstruction_failure = None
            return confirmed
        player._reconstruct = reconstruct
        result, frame = player._reconstruct_stable_resync(
            np.zeros((8, 8, 3), np.uint8), chess.WHITE,
            "realtime:opponent-unrecognized-transition")
        self.assertIs(result, confirmed)
        self.assertEqual(calls["count"], 3)
        self.assertTrue(np.all(frame == 1))

    def test_fresh_skips_old_geometry_frame_and_uses_next_current_frame(self):
        import threading
        from types import SimpleNamespace
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(stop_event=threading.Event())
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.seq = 0
        controller.skipped_frames = 0
        controller.ledger = TimingLedger()
        snapshots = iter((
            SimpleNamespace(roi=np.zeros((64, 64, 3), np.uint8),
                            capture_seq=1, geometry_version=(0, 0, 64),
                            age=lambda: 0.01),
            SimpleNamespace(roi=np.ones((64, 64, 3), np.uint8),
                            capture_seq=2, geometry_version=(10, 20, 64),
                            age=lambda: 0.01)))
        controller.broker = SimpleNamespace(
            wait_after=lambda seq, timeout: next(snapshots))
        controller.geometry = lambda: (10, 20, 64, False)
        snap = controller.fresh(0.12)
        self.assertIsNotNone(snap)
        self.assertEqual(snap.capture_seq, 2)

    def test_move_input_retry_requires_fresh_not_moved_proof(self):
        from types import SimpleNamespace
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(_match_generation=3, log=lambda message: None)
        move = chess.Move.from_uci("e2e4")
        controller._inputs_issued = {(7, "e2e4"): 1}
        controller._input_issued_stage = "AWAITING_CONFIRMATION"
        controller._uncertain_seen = {"verdict": "UNKNOWN"}
        controller._input_retry_authorized_key = None
        controller._last_execute_block = None
        self.assertFalse(controller._guard_duplicate_move_input(move, 7))
        self.assertEqual(controller._last_execute_block,
                         "input-already-sent-awaiting-position-proof")
        controller._uncertain_seen = {"verdict": "NOT_MOVED"}
        controller._input_retry_authorized_key = (3, 7, "e2e4")
        self.assertTrue(controller._guard_duplicate_move_input(move, 7))
        self.assertIsNone(controller._input_retry_authorized_key)

    def test_clock_parser_and_search_caps_follow_lower_clock_thresholds(self):
        import os
        import time
        from unittest.mock import patch
        self.assertEqual(ScreenAutoPlayer._parse_clock_text("00:00.00"), 0.0)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("03.21.5"), 201.5)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("03:21:5"), 201.5)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("5.00"), 300.0)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("12:.34"), 754.0)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("1:02:03"), 3723.0)
        self.assertAlmostEqual(ScreenAutoPlayer._parse_clock_text("00:00:59"), 59.0)
        self.assertIsNone(ScreenAutoPlayer._parse_clock_text("1:62:03"))
        values = {
            "CHESS_CLOCK_ACCELERATED_AT_S": "60",
            "CHESS_CLOCK_PRIORITY_AT_S": "30",
            "CHESS_CLOCK_CRITICAL_AT_S": "10",
            "CHESS_CLOCK_EMERGENCY_AT_S": "5",
            "CHESS_CLOCK_INPUT_RESERVE_S": "1.8",
            "CHESS_CLOCK_SEARCH_CAP_ACCELERATED_S": "2.5",
            "CHESS_CLOCK_SEARCH_CAP_PRIORITY_S": "1.0",
            "CHESS_CLOCK_SEARCH_CAP_CRITICAL_S": "0.45",
            "CHESS_CLOCK_SEARCH_CAP_EMERGENCY_S": "0.15",
        }
        with patch.dict(os.environ, values, clear=False):
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(61)["cap_s"], None)
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(45)["cap_s"], 2.5)
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(20)["cap_s"], 1.0)
            self.assertAlmostEqual(ScreenAutoPlayer._clock_search_plan(7)["cap_s"], 0.45)
            self.assertAlmostEqual(ScreenAutoPlayer._clock_search_plan(3)["cap_s"], 0.15)
            self.assertAlmostEqual(ScreenAutoPlayer._clock_search_plan(0.5)["cap_s"], 0.05)
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(None)["cap_s"],
                             1.0)
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.depth = 25
            player.analysis_mode = ""
            player.think_max_s = 9.0
            player._clock_generation = 0
            player._clock_state = {"own_s": 3.0, "at": time.monotonic(),
                                   "generation": 0}
            profile = player._stockfish_adaptive_profile(chess.Board())
            self.assertEqual(profile["clock_mode"], "emergency")
            self.assertAlmostEqual(profile["hard_cap_s"], 0.15)
            self.assertLessEqual(profile["min_search_s"], profile["hard_cap_s"])

    def test_clock_ocr_tries_native_lower_strip_then_full_roi(self):
        from types import SimpleNamespace

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._easyocr_failed = False
        calls = []
        responses = [[], [([0, 0, 1, 1], "03.21.5", 0.9)]]

        class Reader:
            def readtext(self, image, **kwargs):
                calls.append(tuple(image.shape))
                return responses.pop(0)

        player._easyocr_reader = Reader()
        roi = np.tile(np.linspace(0, 255, 280, dtype=np.uint8), (300, 1))
        self.assertAlmostEqual(player._ocr_clock_roi(roi), 201.5)
        self.assertEqual(calls, [(135, 280), (300, 280)])

    def test_runtime_diagnostics_throttle_and_aggregate_repeats(self):
        from types import SimpleNamespace
        from screen_autoplay import _emit_runtime_diagnostic

        owner = SimpleNamespace(log=Mock())
        with patch("screen_autoplay.time.monotonic", side_effect=(10.0, 11.0, 14.0)):
            self.assertTrue(_emit_runtime_diagnostic(
                owner, "GEOMETRY-0001", "WARN", "preinput", "unstable",
                {"attempt": 1}, interval_s=3.0))
            self.assertFalse(_emit_runtime_diagnostic(
                owner, "GEOMETRY-0001", "WARN", "preinput", "unstable",
                {"attempt": 2}, interval_s=3.0))
            self.assertTrue(_emit_runtime_diagnostic(
                owner, "GEOMETRY-0001", "WARN", "preinput", "unstable",
                {"attempt": 3}, interval_s=3.0))
        self.assertEqual(owner.log.call_count, 2)
        self.assertIn("repeats=2", owner.log.call_args.args[0])

    def test_clock_reads_lower_panel_and_never_scans_upper_clock(self):
        from types import SimpleNamespace
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=20, top=20, size=100)
        frame = np.zeros((150, 400, 3), np.uint8)
        frame[20:70, 128:400] = 240
        frame[70:120, 128:400] = 20
        player._capture_snapshot = lambda: (
            frame, 1, SimpleNamespace(age=lambda: 0.0))
        scanned = []
        def fake_ocr(roi):
            scanned.append(float(np.mean(roi)))
            return 5.0 if float(np.mean(roi)) < 100.0 else 60.0
        player._ocr_clock_roi = fake_ocr
        player._clock_state = {}
        player._clock_generation = 0
        player._clock_ocr_warned = False
        player.log = lambda message: None
        with patch("screen_autoplay.time.monotonic", return_value=100.0):
            player._clock_step()
        self.assertEqual(player._clock_state.get("own_s"), 5.0)
        self.assertEqual(player._clock_state.get("source"), "right-lower")
        self.assertEqual(player._clock_state.get("at"), 100.0)
        with patch("screen_autoplay.time.monotonic", return_value=102.0):
            self.assertAlmostEqual(player._own_clock_seconds(), 3.0)
        self.assertEqual(len(scanned), 1)

    def test_clock_source_frame_age_is_subtracted_and_stale_frame_rejected(self):
        from types import SimpleNamespace
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=20, top=20, size=100)
        player._clock_generation = 0
        player._clock_state = {}
        player._clock_ocr_warned = False
        player.log = lambda message: None
        frame = np.zeros((150, 400, 3), np.uint8)
        player._capture_snapshot = lambda: (
            frame, 7, SimpleNamespace(age=lambda: 0.4))
        player._ocr_clock_roi = lambda _roi: 60.0
        with patch("screen_autoplay.time.monotonic", return_value=100.0):
            player._clock_step()
        self.assertAlmostEqual(player._clock_state["at"], 99.6)
        with patch("screen_autoplay.time.monotonic", return_value=100.1):
            self.assertAlmostEqual(player._own_clock_seconds(), 59.5)

        player._clock_state = {}
        ocr_calls = []
        player._capture_snapshot = lambda: (
            frame, 8, SimpleNamespace(age=lambda: 0.6))
        player._ocr_clock_roi = lambda _roi: ocr_calls.append(True) or 20.0
        with patch("screen_autoplay.time.monotonic", return_value=101.0):
            player._clock_step()
        self.assertEqual(player._clock_state, {})
        self.assertEqual(ocr_calls, [])

    def test_clock_estimate_subtracts_age_and_rejects_stale_samples(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._clock_generation = 4
        player._clock_state = {"own_s": 6.0, "at": 100.0,
                               "generation": 4}
        with patch("screen_autoplay.time.monotonic", return_value=102.0):
            self.assertEqual(player._own_clock_seconds(), 4.0)
        with patch("screen_autoplay.time.monotonic", return_value=105.0):
            self.assertEqual(player._own_clock_seconds(), 1.0)
        with patch("screen_autoplay.time.monotonic", return_value=109.0):
            self.assertIsNone(player._own_clock_seconds())

    def test_clock_zero_negative_and_unknown_values_are_bounded(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._clock_generation = 2
        player._clock_state = {"own_s": 0.0, "at": 50.0,
                               "generation": 2}
        with patch("screen_autoplay.time.monotonic", return_value=50.0):
            self.assertEqual(player._own_clock_seconds(), 0.0)
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(0.0)["cap_s"],
                             0.05)
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(-1.0)["mode"],
                             "unavailable")
            player._clock_state["own_s"] = -1.0
            self.assertIsNone(player._own_clock_seconds())
            player._clock_state["own_s"] = 10.0
            self.assertEqual(ScreenAutoPlayer._clock_search_plan(
                player._own_clock_seconds())["cap_s"], 1.0)

    def test_new_match_resets_clock_and_invalidates_prior_generation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._clock_generation = 7
        player._clock_state = {"own_s": 30.0, "at": time.monotonic(),
                               "generation": 7}
        player._clock_ocr_warned = True
        player._reset_clock_state_for_match()
        self.assertEqual(player._clock_generation, 8)
        self.assertEqual(player._clock_state, {})
        self.assertFalse(player._clock_ocr_warned)

    def test_late_clock_ocr_from_previous_match_is_discarded(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=20, top=20, size=100)
        player._clock_generation = 2
        player._clock_state = {}
        player._clock_ocr_warned = False
        player.log = lambda message: None
        frame = np.zeros((150, 400, 3), np.uint8)
        player._capture_snapshot = lambda: (
            frame, 1, SimpleNamespace(age=lambda: 0.0))

        def late_ocr(_roi):
            player._clock_generation = 3
            return 5.0

        player._ocr_clock_roi = late_ocr
        with patch("screen_autoplay.time.monotonic", return_value=100.0):
            player._clock_step()
        self.assertEqual(player._clock_state, {})

    def test_only_configured_increment_after_confirmed_own_move_is_accepted(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        board = chess.Board()
        tracker = SimpleNamespace(board=board.copy(stack=True), last_own=None)
        player.board = board
        player.side = "white"
        player._realtime_controller = SimpleNamespace(tracker=tracker)
        before = player._clock_position_snapshot(3)
        previous = {"own_s": 20.0, "generation": 3,
                    "position": before}
        for increment_s in (1.0, 3.0, 5.0):
            player.clock_increment_ms = int(increment_s * 1000)
            current_board = board.copy(stack=True)
            move = chess.Move.from_uci("e2e4")
            current_board.push(move)
            player.board = current_board
            tracker.board = current_board.copy(stack=True)
            tracker.last_own = (move.from_square, move.to_square)
            current = player._clock_position_snapshot(3)
            self.assertTrue(player._clock_increment_confirmed(
                previous, current, 20.0 + increment_s))
            self.assertFalse(player._clock_increment_confirmed(
                previous, current, 20.0 + increment_s + 1.0))
            player.board = board
            tracker.board = board.copy(stack=True)
            tracker.last_own = None
        player.clock_increment_ms = 0
        unchanged = player._clock_position_snapshot(3)
        self.assertFalse(player._clock_increment_confirmed(
            previous, unchanged, 21.0))

    def test_clock_increment_environment_setting_is_validated(self):
        import os
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        for increment_ms in (1000, 3000, 5000):
            with patch.dict(os.environ, {
                    "CHESS_CLOCK_INCREMENT_MS": str(increment_ms)}):
                self.assertEqual(player._clock_increment_ms(),
                                 float(increment_ms))
        with patch.dict(os.environ, {"CHESS_CLOCK_INCREMENT_MS": "11000"}):
            self.assertEqual(player._clock_increment_ms(), 0.0)

    def test_requested_clock_profiles_validate_increments_for_both_sides(self):
        profiles = (("3+2", 2000), ("5+0", 0),
                    ("10+5", 5000), ("15+10", 10000))
        for profile, increment_ms in profiles:
            for side in ("white", "black"):
                with self.subTest(profile=profile, side=side):
                    board = chess.Board()
                    if side == "black":
                        board.push_uci("e2e4")
                    move = chess.Move.from_uci(
                        "e2e4" if side == "white" else "e7e5")
                    tracker = SimpleNamespace(
                        board=board.copy(stack=True), last_own=None)
                    player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
                    player.board = board.copy(stack=True)
                    player.side = side
                    player.clock_increment_ms = increment_ms
                    player._realtime_controller = SimpleNamespace(
                        tracker=tracker)
                    before = player._clock_position_snapshot(9)
                    previous = {"own_s": 30.0, "generation": 9,
                                "position": before}
                    after_board = board.copy(stack=True)
                    after_board.push(move)
                    player.board = after_board
                    tracker.board = after_board.copy(stack=True)
                    tracker.last_own = (move.from_square, move.to_square)
                    current = player._clock_position_snapshot(9)
                    observed = 30.0 + max(0, increment_ms) / 1000.0
                    accepted = player._clock_increment_confirmed(
                        previous, current, observed)
                    self.assertEqual(accepted, increment_ms > 0)


class TestCooldownTicks(unittest.TestCase):
    def test_wait_processes_frames_and_stops_fast(self):
        import threading
        import time as _time
        from types import SimpleNamespace
        controller = RealtimeController.__new__(RealtimeController)
        controller.cooldown = __import__("screen_autoplay").FailureCooldown(wait_s=0.5)
        controller.ledger = TimingLedger()
        stop = threading.Event()
        controller.player = SimpleNamespace(stop_event=stop)
        controller.tracker = SimpleNamespace()
        seen = {"n": 0}

        def fake_fresh(timeout=0.05):
            seen["n"] += 1
            return SimpleNamespace()

        controller.fresh = fake_fresh
        controller._roi_features = lambda snap: (object(), False)
        started = _time.perf_counter()
        self.assertTrue(controller._cooldown_wait())
        self.assertGreaterEqual(seen["n"], 3)
        self.assertLess(_time.perf_counter() - started, 2.0)
        stop.set()
        self.assertFalse(controller._cooldown_wait())

    def test_occlusion_wait_is_short_and_positional_is_calm(self):
        import threading
        import time as _time
        from types import SimpleNamespace
        import screen_autoplay as rt
        for reason, lo, hi in (("click-blocked:board-covered:X", 0.05, 0.6),
                               ("board-covered:Overlay", 0.05, 0.6),
                               ("geometry-changed", 0.05, 0.6)):
            controller = RealtimeController.__new__(RealtimeController)
            controller.cooldown = rt.FailureCooldown(wait_s=2.0)
            controller.ledger = TimingLedger()
            controller.player = SimpleNamespace(stop_event=threading.Event())
            controller.tracker = SimpleNamespace()
            controller.fresh = lambda timeout=0.05: None
            controller._roi_features = lambda snap: (None, False)
            started = _time.perf_counter()
            self.assertTrue(controller._cooldown_wait(reason))
            elapsed = _time.perf_counter() - started
            self.assertGreaterEqual(elapsed, lo)
            self.assertLess(elapsed, hi)
        controller = RealtimeController.__new__(RealtimeController)
        controller.cooldown = rt.FailureCooldown(wait_s=2.0)
        controller.ledger = TimingLedger()
        controller.player = SimpleNamespace(stop_event=threading.Event())
        controller.tracker = SimpleNamespace()
        controller.fresh = lambda timeout=0.05: None
        controller._roi_features = lambda snap: (None, False)
        started = _time.perf_counter()
        self.assertTrue(controller._cooldown_wait("confirm-timeout"))
        self.assertGreaterEqual(_time.perf_counter() - started, 1.0)


class TestWindowGuardSplit(unittest.TestCase):

    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def _controller(self, hit_hwnd, board=None):
        from types import SimpleNamespace
        import threading
        import screen_autoplay as rt
        board = board if board is not None else chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.input = SimpleNamespace(window_identity=lambda: ("w1",))
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
        controller._last_window_block = None
        self._patched_point = rt.hwnd_at_point
        self._patched_title = rt.hwnd_title
        rt.hwnd_at_point = lambda x, y: hit_hwnd
        rt.hwnd_title = lambda hwnd, limit=80: ("Overlay" if hwnd != self.BOARD_HWND else "Board")
        self.addCleanup(setattr, rt, "hwnd_at_point", self._patched_point)
        self.addCleanup(setattr, rt, "hwnd_title", self._patched_title)
        return controller

    def test_analysis_allowed_when_foreground_elsewhere(self):
        controller = self._controller(self.BOARD_HWND)
        controller.window = ("something-else-entirely",)
        self.assertTrue(controller.can_analyze())
        self.assertTrue(controller.can_click([(10, 20)]))

    def test_analysis_continues_while_input_blocked(self):
        controller = self._controller(777)

        self.assertTrue(controller.can_analyze())
        self.assertFalse(controller.can_click([(10, 20)]))
        self.assertTrue(str(controller._last_window_block).startswith("board-covered:"))

    def test_board_actually_covered_no_click(self):
        controller = self._controller(777)
        state, detail = controller.board_visibility([(10, 20)])
        self.assertEqual(state, "COVERED")
        self.assertFalse(controller.can_click([(10, 20)]))

    def test_board_visible_reports_visible(self):
        controller = self._controller(self.BOARD_HWND)
        state, detail = controller.board_visibility([(10, 20)])
        self.assertEqual(state, "VISIBLE")
        self.assertIsNone(detail)

    def test_window_guard_does_not_stop_capture(self):
        import threading
        from types import SimpleNamespace
        controller = self._controller(777)
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller._feat_cache = None
        controller.cooldown = __import__("screen_autoplay").FailureCooldown(wait_s=0.15)
        roi = render(chess.Board())
        snap = SimpleNamespace(roi=roi, content_rev=99, geometry_version=(0, 0, 384),
                               capture_seq=5,
                               capture_started_ns=time.perf_counter_ns(),
                               age=lambda: 0.001)
        controller.fresh = lambda timeout=0.05: snap

        self.assertFalse(controller.can_click([(10, 20)]))
        self.assertTrue(controller._cooldown_wait("click-blocked:board-covered:X"))
        self.assertGreater(controller.frames_processed, 0)

    def test_processed_hz_survives_input_block(self):
        import threading
        from types import SimpleNamespace
        controller = self._controller(777)
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller.recoveries = 0
        controller.recovery_durations_ms = []
        controller.overlay_recoveries = []
        controller.profile_changes = []
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller._feat_cache = None
        controller.cooldown = __import__("screen_autoplay").FailureCooldown(wait_s=0.15)
        board = chess.Board()
        roi = render(board)
        snap = SimpleNamespace(roi=roi, content_rev=101, geometry_version=(0, 0, 384),
                               capture_seq=7,
                               capture_started_ns=time.perf_counter_ns(),
                               age=lambda: 0.001)
        controller.fresh = lambda timeout=0.05: snap
        controller._start_monotonic = time.monotonic() - 1.0
        controller.broker = SimpleNamespace(grab_stats=lambda: {"fps": 90.0})
        self.assertTrue(controller._cooldown_wait("click-blocked:board-covered:X"))
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            report = controller.save_report(str(Path(directory) / "r.json"))
        self.assertGreater(report["processed_hz"], 0)

    def test_overlay_resume_under_150ms(self):
        import time as _time
        import screen_autoplay as rt
        controller = self._controller(777)

        self.assertFalse(controller.can_click([(10, 20)]))

        rt.hwnd_at_point = lambda x, y: self.BOARD_HWND
        started = _time.perf_counter()
        self.assertTrue(controller.can_click([(10, 20)]))
        self.assertLess(_time.perf_counter() - started, 0.15)


class TestResumeCheckpointScheduling(unittest.TestCase):
    def test_confirmed_positions_coalesce_without_losing_latest_checkpoint(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player._resume_state_path = Path(directory) / "resume_state.json"
            player._resume_visual_path = Path(directory) / "resume_visual.npz"
            player.geom = object()
            player.sampler = object()
            player._resume_checkpoint_schedule_lock = threading.RLock()
            player._resume_checkpoint_event = threading.Event()
            player._resume_checkpoint_generation = 0
            player._resume_checkpoint_worker_running = False
            player._resume_checkpoint_pending_reason = "confirmed-position"
            player._save_resume_checkpoint = Mock()

            self.assertTrue(player._schedule_resume_checkpoint("ply:e2e4"))
            self.assertTrue(player._schedule_resume_checkpoint("ply:e7e5"))
            worker = player._resume_checkpoint_thread
            worker.join(timeout=2.0)

            self.assertFalse(worker.is_alive())
            self.assertGreaterEqual(
                player._save_resume_checkpoint.call_count, 1)
            self.assertEqual(
                player._save_resume_checkpoint.call_args_list[-1].args[0],
                "ply:e7e5")
            self.assertFalse(player._resume_checkpoint_worker_running)


class TestStrictResume(unittest.TestCase):


    def _player(self):
        from types import SimpleNamespace
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = "white"
        player.flipped = False
        player.geom = SimpleNamespace(left=1878, top=402, size=632)
        return player

    def _game(self, age_s, status="in_progress", side="white",
              flipped=False, geom=None):
        import time as _time
        return {"id": f"g{age_s}{status}{side}",
                "started_epoch": _time.time() - age_s,
                "status": status, "ai_side": side, "flipped": flipped,
                "geometry": dict(geom if geom is not None
                                 else {"left": 1878, "top": 402, "size": 632})}

    def test_stale_finished_foreign_anchors_rejected(self):
        player = self._player()
        old = self._game(90000)
        ok, why = player._library_anchor_usable(old)
        self.assertFalse(ok)
        self.assertIn("stale", why)
        finished = self._game(60, status="finished")
        self.assertFalse(player._library_anchor_usable(finished)[0])
        black = self._game(60, side="black")
        ok, why = player._library_anchor_usable(black)
        self.assertFalse(ok)
        self.assertIn("side", why)
        moved = self._game(60, geom={"left": 500, "top": 100, "size": 632})
        self.assertFalse(player._library_anchor_usable(moved)[0])

    def test_fresh_matching_anchor_usable(self):
        player = self._player()
        ok, why = player._library_anchor_usable(self._game(60))
        self.assertTrue(ok, why)

    def test_catchup_anchor_gate(self):
        player = self._player()
        fresh = self._game(60)
        fresh["id"] = "fresh123"
        player._library_load_all = lambda: [fresh, self._game(90000)]
        ok, _ = player._catchup_anchor_usable({"game_id": "fresh123"})
        self.assertTrue(ok)
        ok, why = player._catchup_anchor_usable({"game_id": "nope"})
        self.assertFalse(ok)

    def test_new_game_shape_guard(self):
        from types import SimpleNamespace
        player = self._player()
        startpos = set(chess.SQUARES[i] for i in
                       list(range(0, 16)) + list(range(48, 64)))
        player._screen_occupancy_sets = lambda frame: {
            False: (set(startpos), {}, 0.05)}
        player._preferred_flipped_for_side = lambda: False
        self.assertTrue(player._live_looks_like_new_game(object()))
        midgame = (set(list(startpos)[:24])
                   | {chess.E4, chess.E5, chess.D4, chess.H5, chess.A3})
        player._screen_occupancy_sets = lambda frame: {
            False: (set(midgame), {}, 0.05)}
        self.assertFalse(player._live_looks_like_new_game(object()))

    def test_reset_for_new_game_drops_history(self):
        from types import SimpleNamespace
        player = self._player()
        player._searched_revision = 7
        player._screen_mismatch_streak = 3
        player._startup_catchup_last_sig = ("x",)
        player._library_resume_game_payload = {"id": "old"}
        player._library_resume_position_index = 14
        player._last_move_uci = "f3e5"
        player._startup_piece_baseline = object()
        player.baseline = object()
        player._legal_cache = {"fen": "x", "cache": object()}
        player.log = lambda message: None
        player._reset_for_new_game("unit-test")
        self.assertIsNone(player._searched_revision)
        self.assertIsNone(player._library_resume_game_payload)
        self.assertIsNone(player._library_resume_position_index)
        self.assertIsNone(player._last_move_uci)
        self.assertIsNone(player._startup_piece_baseline)
        self.assertIsNone(player.baseline)
        self.assertEqual(player._legal_cache["fen"], None)
        self.assertEqual(player._screen_mismatch_streak, 0)


class TestOpponentHysteresis(unittest.TestCase):

    geometry = (0, 0, 384, False)

    def _controller(self):
        from types import SimpleNamespace
        import threading
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        states = []
        player = SimpleNamespace(
            side="black", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None,
            move_count=0, _tracker=None, state="REALTIME_WAIT")
        player._set_state = lambda state: (states.append(state), setattr(player, "state", state))
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._publish_status = lambda: None
        player._match_ply_async = lambda move, info: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _contextlib_mock
        player._control_input_transaction = lambda: _contextlib_mock.nullcontext()
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller._opp_candidate = None
        controller._opp_votes = 0
        controller._opp_in_transition = False
        controller._geom_follow_candidate = None
        controller._geom_follow_votes = 0
        controller.opponent_detection_ms = None
        controller.turn_detected_ns = None
        controller._last_settle_ms = None
        controller.settle_current = lambda timeout_ms=300: True
        env = {"controller": controller, "player": player, "states": states}
        return env

    def _snap(self, seq, captured_ns=None):
        from types import SimpleNamespace
        return SimpleNamespace(capture_seq=seq,
                               capture_started_ns=(
                                   captured_ns if captured_ns is not None
                                   else time.perf_counter_ns()))

    def test_noise_never_enters_transition(self):
        env = self._controller()
        controller = env["controller"]
        noisy = render(chess.Board())
        noisy[100:120, 100:120] = 255
        features = extract_roi(noisy)
        for seq in range(1, 8):
            status, _ = controller._observe_opponent(features, self._snap(seq), None)
            self.assertEqual(status, "ok")
        self.assertNotIn("OPPONENT_TRANSITION", env["states"])
        self.assertIsNone(controller._opp_candidate)

    def test_persistent_candidate_confirms_then_commits(self):
        env = self._controller()
        controller = env["controller"]
        moved = chess.Board()
        moved.push_uci("e2e4")
        features = extract_roi(render(moved))
        status, _ = controller._observe_opponent(
            features, self._snap(1), None)
        self.assertEqual(status, "ok")
        self.assertNotIn("OPPONENT_TRANSITION", env["states"])
        time.sleep(0.13)
        status, _ = controller._observe_opponent(
            features, self._snap(2), None)
        self.assertEqual(status, "ok")
        self.assertIn("OPPONENT_TRANSITION", env["states"])
        self.assertEqual(controller._opp_candidate, "e2e4")
        time.sleep(0.13)
        for seq in (3, 4, 5, 6):
            status, _ = controller._observe_opponent(
                features, self._snap(seq), None)
            self.assertEqual(status, "ok")
        self.assertEqual(env["player"].board.fen(), moved.fen())


class TestDxcamSingleOwner(unittest.TestCase):


    def _broker(self):
        import threading
        from screen_autoplay import FrameBroker
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None,
                             lambda: (None, None, None), stop)
        return broker, stop

    def test_create_once_voted_restart_and_padded_crop(self):
        import sys as _sys
        import sys
        import numpy as _np
        broker, stop = self._broker()
        calls = {"create": 0, "starts": []}

        class FakeCamera:
            is_capturing = False

            def start(self, region=None, target_fps=60, video_mode=False):
                calls["starts"].append(tuple(region))
                self.region = tuple(region)
                type(self).is_capturing = True

            def stop(self):
                type(self).is_capturing = False

            def release(self):
                type(self).is_capturing = False

            def get_latest_frame(self, with_timestamp=False):
                if not type(self).is_capturing:
                    return None
                r = getattr(self, "region", (0, 0, 8, 8))
                h, w = r[3] - r[1], r[2] - r[0]
                frame = _np.zeros((h, w, 4), _np.uint8)
                return (frame, time.perf_counter()) if with_timestamp else frame

        fake_mod = type(sys)("fake_dxcam")
        fake_mod.create = lambda **kwargs: (calls.__setitem__("create", calls["create"] + 1),
                                            FakeCamera())[1]
        saved = _sys.modules.get("dxcam")
        _sys.modules["dxcam"] = fake_mod
        import time as _time
        try:
            box = {"left": 100, "top": 100, "width": 64, "height": 64}
            first = broker._dxcam_grab(dict(box))
            initial_deadline = _time.perf_counter() + .2
            while first is None and _time.perf_counter() < initial_deadline:
                stop.wait(.001)
                first = broker._dxcam_grab(dict(box))
            self.assertIsNotNone(first)
            self.assertEqual(calls["create"], 1)


            _time.sleep(0.02)
            box2 = {"left": 104, "top": 102, "width": 64, "height": 64}
            shot2 = broker._dxcam_grab(dict(box2))
            self.assertIsNotNone(shot2)
            self.assertEqual(shot2.shape, (64, 64, 4))
            self.assertEqual(calls["create"], 1)
            self.assertEqual(len(calls["starts"]), 1)

            far = {"left": 900, "top": 700, "width": 64, "height": 64}
            _time.sleep(0.02)
            broker._dxcam_grab(dict(far))
            _time.sleep(0.02)
            broker._dxcam_grab(dict(far))
            self.assertEqual(len(calls["starts"]), 1)


            _time.sleep(0.02)
            broker._dxcam_grab(dict(far))
            self.assertEqual(calls["create"], 1)
            self.assertEqual(len(calls["starts"]), 2)
            broker._dxcam_stop(release=True)
            self.assertIsNone(broker._dxcam)
        finally:
            if saved is not None:
                _sys.modules["dxcam"] = saved
            else:
                _sys.modules.pop("dxcam", None)
            stop.set()

    def test_display_refresh_query_never_raises(self):
        broker, stop = self._broker()
        try:
            hz = broker.display_refresh_hz()
            self.assertIsInstance(hz, float)
            self.assertGreaterEqual(hz, 0.0)
            self.assertLessEqual(hz, 300.0)
        finally:
            stop.set()


class TestControlWindowManager(unittest.TestCase):
    BOARD = (1878, 402, 2510, 1034)

    class FakeApi:
        def __init__(self):
            self.rects = {1001: (100, 100, 500, 400)}
            self.visible = {1001: True}
            self.iconic = {1001: False}
            self.topmost = {1001: False}
            self.placed = []
            self.restored = []
            self.area = (0, 0, 2560, 1600)

        def console_hwnd(self):
            return 1001

        def foreground_hwnd(self):
            return 2002

        def window_rect(self, hwnd):
            return self.rects.get(int(hwnd))

        def window_visible(self, hwnd):
            return self.visible.get(int(hwnd), False)

        def window_iconic(self, hwnd):
            return self.iconic.get(int(hwnd), False)

        def window_topmost(self, hwnd):
            return self.topmost.get(int(hwnd), False)

        def work_area(self):
            return self.area

        def place_topmost(self, hwnd, rect):
            self.placed.append((int(hwnd), rect))
            if rect is not None:
                self.rects[int(hwnd)] = tuple(rect)
            self.topmost[int(hwnd)] = True
            return True

        def restore(self, hwnd):
            self.restored.append(int(hwnd))
            self.iconic[int(hwnd)] = False
            return True

    def _manager(self):
        from screen_autoplay import ControlWindowManager
        api = self.FakeApi()
        manager = ControlWindowManager(log=lambda *a, **k: None, api=api)
        return manager, api

    def test_topmost_without_activation_or_move(self):
        manager, api = self._manager()
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertTrue(out["windows"][1001]["topmost"])
        self.assertFalse(out["windows"][1001]["moved"])
        self.assertEqual(api.restored, [])
        self.assertEqual(len(api.placed), 1)

    def test_minimized_console_restored(self):
        import os as _os
        # Legacy opt-in поведение (CHESS_CONTROL_WINDOW_ALLOW_MOVE=1):
        # свернутое окно разворачивается. По умолчанию (no-move) — не трогаем.
        _prev = _os.environ.get("CHESS_CONTROL_WINDOW_ALLOW_MOVE")
        _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = "1"
        try:
            manager, api = self._manager()
            api.iconic[1001] = True
            manager.ensure(board_rect=self.BOARD, force=True)
            self.assertEqual(api.restored, [1001])
            self.assertFalse(api.iconic[1001])
        finally:
            if _prev is None:
                _os.environ.pop("CHESS_CONTROL_WINDOW_ALLOW_MOVE", None)
            else:
                _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = _prev

    def test_minimized_console_not_touched_by_default_no_move(self):
        import os as _os
        _os.environ.pop("CHESS_CONTROL_WINDOW_ALLOW_MOVE", None)
        manager, api = self._manager()
        api.iconic[1001] = True
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertEqual(api.restored, [])
        self.assertFalse(out["windows"][1001].get("moved", False))

    def test_native_restore_does_not_activate_window(self):
        from screen_autoplay import ControlWindowManager
        manager = ControlWindowManager(log=lambda *a, **k: None)
        calls = []

        def show_window(hwnd, command):
            calls.append((hwnd, command))
            return True

        user32 = SimpleNamespace(ShowWindow=show_window)
        manager._u32 = lambda: user32
        self.assertTrue(manager._restore(1001))
        self.assertEqual(calls, [(1001, 4)])

    def test_intersecting_board_moves_away(self):
        import os as _os
        from screen_autoplay import ControlWindowManager as _CWM
        # Legacy opt-in поведение: при пересечении с доской окно отодвигается.
        _prev = _os.environ.get("CHESS_CONTROL_WINDOW_ALLOW_MOVE")
        _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = "1"
        try:
            manager, api = self._manager()
            api.rects[1001] = (1900, 500, 2300, 800)
            out = manager.ensure(board_rect=self.BOARD, force=True)
            self.assertTrue(out["windows"][1001]["moved"])
            self.assertFalse(_CWM.rects_intersect(api.rects[1001], self.BOARD))
        finally:
            if _prev is None:
                _os.environ.pop("CHESS_CONTROL_WINDOW_ALLOW_MOVE", None)
            else:
                _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = _prev

    def test_intersecting_board_not_moved_by_default(self):
        import os as _os
        _os.environ.pop("CHESS_CONTROL_WINDOW_ALLOW_MOVE", None)
        manager, api = self._manager()
        api.rects[1001] = (1900, 500, 2300, 800)
        before = tuple(api.rects[1001])
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertFalse(out["windows"][1001].get("moved", False))
        self.assertEqual(tuple(api.rects[1001]), before)

    def test_input_transaction_blocks_ensure(self):
        manager, api = self._manager()
        with manager.input_transaction():
            out = manager.ensure(board_rect=self.BOARD, force=True)
            self.assertTrue(out.get("skipped"))
        self.assertEqual(api.placed, [])

    def test_snapshot_reports_state(self):
        import os as _os
        manager, api = self._manager()
        snap = manager.snapshot()
        self.assertTrue(snap["process_alive"])
        self.assertEqual(snap["pid"], _os.getpid())
        self.assertEqual(snap["console"], 1001)
        self.assertEqual(snap["foreground"], 2002)
        self.assertTrue(snap["windows"][1001]["visible"])

    def test_input_done_logs_hidden_window(self):
        messages = []
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        manager, api = self._manager()
        manager._log = messages.append
        player._control_window = manager
        player.geom = None
        player.log = messages.append
        before = {"windows": {1001: {"visible": True, "iconic": False}},
                  "pid": 999999}
        api.visible[1001] = False
        player._control_note_input_done(before, "e2e4")
        self.assertTrue(any("hidden:1001" in str(m) for m in messages))


class LegacyRetrySelectionTests(unittest.TestCase):
    def _player(self, selection_state):
        board = chess.Board()
        tracker = SimpleNamespace(
            board=board,
            baseline=SimpleNamespace(pixels=np.zeros((64, 8, 8, 3))),
            geometry=(0, 0, 384, False))
        controller = SimpleNamespace(
            tracker=tracker,
            geometry=lambda: (0, 0, 384, False),
            _check_source_selected=Mock(return_value=(selection_state, None)))
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player._realtime_controller = controller
        player._capture = Mock(return_value=object())
        player._own_source_side_guard = Mock(return_value=(True, {}))
        player._recover_source_side_mismatch = Mock()
        player.click_mode = "clicks"
        player.log = Mock()
        return player, chess.Move.from_uci("e2e4")

    def test_selected_source_retries_destination_only(self):
        player, move = self._player("selected")

        self.assertTrue(player._recheck_own_source_before_retry(move))
        self.assertEqual(player._legacy_retry_input_action, "destination")

        player._click_destination_only = Mock(return_value=True)
        player._click_move = Mock(return_value=True)
        self.assertTrue(player._retry_move_after_selection_check(move))
        player._click_destination_only.assert_called_once_with(
            move, move_duration=0.012)
        player._click_move.assert_not_called()

    def test_unselected_source_allows_bounded_full_retry(self):
        player, move = self._player("denied")

        self.assertTrue(player._recheck_own_source_before_retry(move))
        self.assertEqual(player._legacy_retry_input_action, "full")

        player._click_destination_only = Mock(return_value=True)
        player._click_move = Mock(return_value=True)
        self.assertTrue(player._retry_move_after_selection_check(move))
        player._click_move.assert_called_once_with(
            move, select_delay=0.040, move_duration=0.012)
        player._click_destination_only.assert_not_called()

    def test_unknown_selection_state_blocks_retry(self):
        player, move = self._player("unknown")

        self.assertFalse(player._recheck_own_source_before_retry(move))
        self.assertIsNone(player._legacy_retry_input_action)


class TestSelectionGate(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self):
        from screen_autoplay import RoiFeatures
        board = chess.Board()
        roi = render(board)
        tracker = LegalRoiTracker(board, extract_roi(roi), self.geometry)
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller.player = SimpleNamespace(board=board.copy(stack=True))
        controller.geometry = lambda: self.geometry
        controller._selection_baseline_roi = roi
        controller._last_selection_detail = "clean"
        return controller

    def _bumped(self, bumps):
        from screen_autoplay import RoiFeatures
        base = extract_roi(render(chess.Board()))
        pixels = base.pixels.copy()
        texture = base.texture.copy()
        for sq, (add, tex) in bumps.items():
            pixels[sq] = np.clip(pixels[sq] + add, 0, 1)
            if tex is not None:
                texture[sq] = tex
        return RoiFeatures(pixels, texture, base.backgrounds.copy())

    def test_highlight_and_dots_allow_destination(self):
        controller = self._controller()
        move = chess.Move.from_uci("e2e4")
        highlighted = self._bumped({chess.E2: (0.25, None)})
        self.assertTrue(controller.selection_allows_destination(highlighted, move))
        self.assertEqual(controller._last_selection_detail, "clean")
        dotted = self._bumped({chess.E2: (0.25, None), chess.E3: (0.15, None),
                               chess.E4: (0.15, None)})
        self.assertTrue(controller.selection_allows_destination(dotted, move))

    def test_foreign_arrival_blocks(self):
        controller = self._controller()
        move = chess.Move.from_uci("e2e4")
        foreign = self._bumped({chess.F5: (0.40, 0.25)})
        self.assertFalse(controller.selection_allows_destination(foreign, move))
        self.assertIn("f5", controller._last_selection_detail)

    def test_vanished_unrelated_piece_blocks(self):
        controller = self._controller()
        move = chess.Move.from_uci("e2e4")
        vanished = self._bumped({chess.A7: (0.30, 0.0)})
        self.assertFalse(controller.selection_allows_destination(vanished, move))

    def test_selected_source_overlay_proves_unchanged_position(self):
        controller = self._controller()
        board = controller.tracker.board
        move = chess.Move.from_uci("e2e4")
        roi = controller._selection_baseline_roi.copy()
        x = chess.square_file(move.from_square) * 48
        y = (7 - chess.square_rank(move.from_square)) * 48
        for dy in (8, 32):
            for dx in (8, 32):
                roi[y + dy:y + dy + 8, x + dx:x + dx + 8] = (80, 240, 140)
        x = chess.square_file(move.to_square) * 48
        y = (7 - chess.square_rank(move.to_square)) * 48
        cv2.circle(roi, (x + 24, y + 24), 5, (40, 80, 40), -1)
        features = extract_roi(roi)

        self.assertTrue(controller._selection_markers_visible(roi, move))
        self.assertTrue(controller._selected_source_position_unchanged(
            features, roi, move, position=board))
        changed = RoiFeatures(features.pixels.copy(), features.texture.copy(),
                              features.backgrounds.copy())
        changed.texture[chess.A3] = controller.tracker.empty_threshold + 0.1
        self.assertFalse(controller._selected_source_position_unchanged(
            changed, roi, move, position=board))

    def test_selected_knight_overlay_accepts_antialiased_legal_dots(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        baseline = render(board)
        roi = baseline.copy()
        move = chess.Move.from_uci("g1f3")
        x = chess.square_file(move.from_square) * 48
        y = (7 - chess.square_rank(move.from_square)) * 48
        for dy in (8, 32):
            for dx in (8, 32):
                roi[y + dy:y + dy + 8, x + dx:x + dx + 8] = (80, 240, 140)
        for square in (chess.E2, chess.F3, chess.H3):
            x = chess.square_file(square) * 48
            y = (7 - chess.square_rank(square)) * 48
            cv2.circle(roi, (x + 24, y + 24), 5, (145, 145, 145), -1)
        tracker = LegalRoiTracker(board, extract_roi(baseline), self.geometry)
        tracker.baseline.pixels[chess.A1] = np.clip(
            tracker.baseline.pixels[chess.A1] + .2, 0, 1)
        original_identity_match = tracker.piece_identity_matches
        tracker.piece_identity_matches = lambda symbol, pixels: (
            False if symbol == board.piece_at(chess.A1).symbol()
            else original_identity_match(symbol, pixels))
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller.player = SimpleNamespace(board=board.copy(stack=True))
        controller.geometry = lambda: self.geometry
        controller._selection_baseline_roi = baseline

        markers = controller._existing_selection_marker_fractions(roi, move, board)

        self.assertIsNotNone(markers)
        self.assertGreater(tracker.deltas(extract_roi(roi))[chess.A1], .035)
        self.assertTrue(all(markers[square] > .015
                            for square in (chess.E2, chess.F3, chess.H3)))
        self.assertTrue(controller._selected_source_position_unchanged(
            extract_roi(roi), roi, move, position=board, existing_selection=True))


class TestSelectedSourceInput(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def test_source_selection_proof_sends_destination_click(self):
        self._assert_source_selection_clicks(already_selected=False)

    def test_existing_source_selection_is_not_clicked_again(self):
        self._assert_source_selection_clicks(already_selected=True)

    def _assert_source_selection_clicks(self, already_selected):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("g8f6")
        move = chess.Move.from_uci("e4e5")
        baseline = render(board)
        selected = baseline.copy()
        x = chess.square_file(move.from_square) * 48
        y = (7 - chess.square_rank(move.from_square)) * 48
        for dy in (8, 32):
            for dx in (8, 32):
                selected[y + dy:y + dy + 8, x + dx:x + dx + 8] = (80, 240, 140)
        x = chess.square_file(move.to_square) * 48
        y = (7 - chess.square_rank(move.to_square)) * 48
        cv2.circle(selected, (x + 24, y + 24), 5, (40, 80, 40), -1)
        tracker = LegalRoiTracker(board, extract_roi(baseline), self.geometry)
        clicks = []
        frames = {"count": 0}
        player = SimpleNamespace(
            board=board.copy(stack=True), stop_event=threading.Event(),
            _manual_result_event=None, _match_generation=1,
            side="white", auto_activate_window=False,
            log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"revision": tracker.revision, "move": move,
                              "fen": board.fen(), "gen": 1}
        controller.geometry = lambda: self.geometry
        controller.coordinates = {move.from_square: (100, 100),
                                  move.to_square: (200, 200)}
        controller.input = SimpleNamespace(click=lambda x, y: clicks.append((x, y)))
        controller.fresh = lambda timeout=0.2: (
            frames.__setitem__("count", frames["count"] + 1)
            or SimpleNamespace(
                roi=baseline if frames["count"] == 1 and not already_selected else selected,
                age=lambda: 0.001))
        controller.can_click = lambda points=None: True
        controller._park_cursor_for_vision = lambda destination=None: True
        controller._last_execute_block = None
        controller._selection_proven = False
        controller._selection_unproven_rev = None
        controller._preverified_transition = None

        controller._send_move_input("clicks", (100, 100), (200, 200),
                                    move, tracker.revision)

        expected = [(200, 200)] if already_selected else [(100, 100), (200, 200)]
        self.assertEqual(clicks, expected)
        self.assertTrue(controller._selection_proven)

    def test_source_selection_survives_transient_tracker_move(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("g8f6")
        move = chess.Move.from_uci("e4e5")
        baseline = render(board)
        selected = baseline.copy()
        x = chess.square_file(move.from_square) * 48
        y = (7 - chess.square_rank(move.from_square)) * 48
        for dy in (8, 32):
            for dx in (8, 32):
                selected[y + dy:y + dy + 8, x + dx:x + dx + 8] = (80, 240, 140)
        x = chess.square_file(move.to_square) * 48
        y = (7 - chess.square_rank(move.to_square)) * 48
        cv2.circle(selected, (x + 24, y + 24), 5, (40, 80, 40), -1)
        tracker = LegalRoiTracker(board, extract_roi(baseline), self.geometry)
        clicks = []
        frames = {"count": 0}
        player = SimpleNamespace(
            board=board.copy(stack=True), stop_event=threading.Event(),
            _manual_result_event=None, _match_generation=1,
            side="white", auto_activate_window=False,
            log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"revision": tracker.revision, "move": move,
                              "fen": board.fen(), "gen": 1}
        controller.geometry = lambda: self.geometry
        controller.coordinates = {move.from_square: (100, 100),
                                  move.to_square: (200, 200)}

        def click(x, y):
            clicks.append((x, y))
            if (x, y) == (100, 100):
                tracker.board.push(move)
                tracker.revision += 1

        controller.input = SimpleNamespace(click=click)
        controller.fresh = lambda timeout=0.2: (
            frames.__setitem__("count", frames["count"] + 1)
            or SimpleNamespace(
                roi=baseline if frames["count"] == 1 else selected,
                age=lambda: 0.001))
        controller.can_click = lambda points=None: True
        controller._park_cursor_for_vision = lambda destination=None: True
        controller._last_execute_block = None
        controller._selection_proven = False
        controller._selection_unproven_rev = None
        controller._preverified_transition = None

        controller._send_move_input("clicks", (100, 100), (200, 200),
                                    move, tracker.revision)

        self.assertEqual(clicks, [(100, 100), (200, 200)])
        self.assertTrue(controller._selection_proven)

    def test_source_selection_reconciles_after_tracker_advanced_first(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("g8f6")
        move = chess.Move.from_uci("e4e5")
        baseline = render(board)
        selected = baseline.copy()
        x = chess.square_file(move.from_square) * 48
        y = (7 - chess.square_rank(move.from_square)) * 48
        for dy in (8, 32):
            for dx in (8, 32):
                selected[y + dy:y + dy + 8, x + dx:x + dx + 8] = (80, 240, 140)
        x = chess.square_file(move.to_square) * 48
        y = (7 - chess.square_rank(move.to_square)) * 48
        cv2.circle(selected, (x + 24, y + 24), 5, (40, 80, 40), -1)
        tracker = LegalRoiTracker(board, extract_roi(baseline), self.geometry)
        tracker.board.push(move)
        tracker.revision += 1
        player = SimpleNamespace(
            board=board.copy(stack=True), _match_generation=1,
            log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"revision": 1, "move": move,
                              "fen": board.fen(), "gen": 1}
        controller.geometry = lambda: self.geometry
        controller._selection_baseline_roi = baseline
        controller._input_action_sent = True
        controller._last_input_stage = "SOURCE_SENT"
        controller._selection_proven = False
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=selected, age=lambda: 0.001)

        self.assertTrue(controller._source_selection_reconciles_position(
            move, 1, board))
        self.assertTrue(controller._selection_proven)
        self.assertEqual(controller._source_selected, move.from_square)
        self.assertEqual(controller._source_selected_revision, 1)


class TestDragFallback(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def test_streak_arms_drag_and_resets(self):
        import threading
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller._force_drag = False
        controller._force_drag_rev = None
        controller._no_effect_streak = 0
        controller._no_effect_rev = None
        messages = []
        controller.player = SimpleNamespace(
            log=lambda message: messages.append(str(message)),
            click_mode="clicks", _normalize_click_mode=lambda mode: "clicks")
        controller._note_no_effect()
        self.assertFalse(controller._force_drag)
        controller._note_no_effect()
        self.assertTrue(controller._force_drag)
        self.assertEqual(controller._input_mode(tracker.revision), "drag")
        self.assertTrue(any("clicks->drag" in m for m in messages))
        tracker.revision += 1
        controller._note_no_effect()
        self.assertEqual(controller._no_effect_streak, 1)

    def test_execute_falls_back_to_drag(self):
        import threading
        import screen_autoplay as _sa
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        engine = object()
        clicks, drags = [], []
        player = SimpleNamespace(
            side="white", board=chess.Board(), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), dry_click=False, hint_mode=False,
            click_mode="clicks", stockfish=engine,
            log=lambda message: None,
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _sync_searches_started=0, _sync_moves_ready=0,
            _clicks=0, _tracker=None, _trusted_legal_lineage=False,
            _screen_state_verified=True,
            _screen_state_proof="live-screen-fixture",
            _last_move_uci=None, engine_mode="stockfish",
            latency=SimpleNamespace(update=lambda **kwargs: None))
        player._normalize_click_mode = lambda mode: "clicks"
        player._set_state = lambda state: None
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._match_ply_async = lambda move, info: True
        player._publish_status = lambda: None
        player._select_promotion_queen_mouse = lambda move, x, y: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _cl
        player._control_input_transaction = lambda: _cl.nullcontext()
        player._sf_lock = threading.Lock()
        search = SimpleNamespace(
            engine=engine,
            choose=lambda *args, **kwargs: (
                chess.Move.from_uci("e2e4"), {"depth": 8}))
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = search
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",),
            click=lambda x, y: clicks.append((x, y)),
            drag=lambda src, dst: drags.append((src, dst)))
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {
            sq: (chess.square_file(sq) * 48 + 24,
                 (7 - chess.square_rank(sq)) * 48 + 24)
            for sq in chess.SQUARES
        }
        controller.turn_detected_ns = None
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        controller._last_settle_ms = None
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller.pending = None
        controller._source_selected = None
        controller._force_drag = False
        controller._force_drag_rev = None
        controller._retry_destination_only_rev = None
        controller._retry_click_click_rev = None
        controller._no_effect_streak = 1
        controller._no_effect_rev = tracker.revision
        controller._last_selection_detail = "clean"
        controller._last_commit_reason = ""
        controller._last_coord_log_rev = None
        controller._last_execute_block = None
        controller._last_window_block = None
        controller._last_block_reason = None
        controller._last_block_log_ns = 0
        controller._last_verify_info = {"started_ns": time.perf_counter_ns()}
        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: (None, None, None)
        saved = (_sa.hwnd_at_point, _sa.hwnd_title)
        _sa.hwnd_at_point = lambda x, y: self.BOARD_HWND
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, _sa, "hwnd_title", saved[1])
        self.assertFalse(controller.execute())
        self.assertGreater(len(clicks), 0)
        self.assertTrue(controller._force_drag)
        self.assertEqual(len(drags), 0)
        n_clicks = len(clicks)
        self.assertFalse(controller.execute())
        self.assertEqual(len(clicks), n_clicks)
        move = chess.Move.from_uci("e2e4")
        revision = tracker.revision
        controller.pending = {
            "move": move,
            "info": {"depth": 8},
            "revision": revision,
            "fen": board.fen(),
            "at_ns": time.perf_counter_ns(),
            "gen": 0,
            "watch_only": True,
        }
        controller._inputs_issued = {}
        controller._input_attempt_count = 0
        controller._input_attempt_rev = revision
        controller._input_no_click_rev = None
        controller._uncertain_hold = None
        controller._source_selected = None
        controller._last_verification_features = None
        controller._watch_only_key = (revision, move.uci())
        controller._watch_only_streak = 3
        controller._uncertain_seen = {
            "key": (revision, board.fen(), move.uci()),
            "verdict": "NOT_MOVED",
            "retried": False,
        }
        controller._verify_fail_streak = 0
        controller._verify_fail_rev = revision
        controller._native_submit_move = lambda *args: None
        controller._preinput_gate = lambda *args: (True, False, "")
        controller._input_uncertain_enter_or_hold = lambda *args: "retry"

        def prepare_retry(move_arg, revision_arg, position_arg, pending_arg):
            pending_arg["watch_only"] = False
            controller._force_drag = True
            controller._force_drag_rev = revision_arg
            return True

        controller._prepare_uncertain_retry = prepare_retry
        controller._send_move_input = lambda mode, source, destination, move_arg, revision_arg: (
            drags.append((source, destination)) if mode == "drag"
            else clicks.append((source, destination)))
        controller.verify = lambda move_arg, deadline: (None, None, None)
        drags.clear()
        controller._uncertain_retry_fresh_verdict = lambda *args: ("MOVED", {})
        self.assertFalse(controller.execute())
        self.assertEqual(drags, [])
        self.assertTrue(controller.pending["watch_only"])

        controller._uncertain_seen["verdict"] = "NOT_MOVED"
        controller._uncertain_seen["retried"] = False
        controller._uncertain_retry_fresh_verdict = lambda *args: ("NOT_MOVED", {})
        self.assertFalse(controller.execute())
        self.assertEqual(len(drags), 1, controller._last_execute_block)

    def test_capture_with_unproven_highlight_finishes_by_destination_click(self):
        import threading
        import screen_autoplay as _sa
        board = chess.Board()
        for uci in ("e2e4", "c7c5", "g1f3", "d7d6", "b1c3", "c8g4",
                    "f1b5", "b8d7", "d2d4", "g4f3"):
            board.push_uci(uci)
        move = chess.Move.from_uci("g2f3")
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        clicks, drags = [], []
        cursor = {"position": None, "parks": []}
        events = []

        def click(x, y):
            cursor["position"] = (x, y)
            clicks.append((x, y))
            events.append(("click", (x, y)))

        def move_to(x, y):
            cursor["position"] = (x, y)
            cursor["parks"].append((x, y))
            events.append(("park", (x, y)))

        def verify_cursor(x, y, tol=3):
            point = cursor["position"]
            return (point is not None and abs(point[0] - x) <= tol
                    and abs(point[1] - y) <= tol)

        player = SimpleNamespace(
            board=board.copy(stack=True), side="white",
            _match_generation=1, _screen_state_verified=True,
            stop_event=threading.Event(),
            log=lambda message: None, _input_note_physical=lambda *args: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"revision": tracker.revision, "fen": board.fen()}
        controller.geometry = lambda: self.geometry
        def fresh(timeout=0.2):
            return SimpleNamespace(roi=render(board),
                                   geometry_version=self.geometry[:3],
                                   age=lambda: 0.01)

        controller.fresh = fresh
        controller.can_click = lambda points: True
        controller.input = SimpleNamespace(
            click=click,
            drag=lambda source, destination: drags.append((source, destination)),
            move_to=move_to,
            verify_cursor=verify_cursor,
            window_rect=lambda hwnd: (0, 0, 1000, 800))
        controller.coordinates = {chess.G2: (100, 200), chess.F3: (150, 150)}
        controller._cursor_park_required = True
        controller.board_hwnd = self.BOARD_HWND
        controller.geometry = lambda: self.geometry
        controller._check_source_selected = lambda candidate, baseline, revision=None, position=None: ("denied", None)
        controller._last_window_block = None
        controller._last_input_stage = None
        controller._selection_proven = False
        controller._selection_unproven_rev = None
        controller._preverified_transition = None
        saved_hwnd = _sa.hwnd_at_point
        _sa.hwnd_at_point = lambda x, y: self.BOARD_HWND
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved_hwnd)

        controller._send_move_input("click", (100, 200), (150, 150),
                                    move, tracker.revision)

        self.assertEqual(clicks, [(100, 200), (150, 150)])
        self.assertEqual(drags, [])
        self.assertEqual(len(cursor["parks"]), 3)
        self.assertEqual([kind for kind, _ in events],
                         ["park", "click", "park", "click", "park"])

    def test_cursor_parking_points_are_off_board_and_inside_window(self):
        import screen_autoplay as _sa
        points = _sa._cursor_park_candidates(
            (100, 100, 500, 500), (0, 0, 900, 800), 20)
        self.assertTrue(points)
        for x, y in points:
            self.assertTrue(20 <= x < 880)
            self.assertTrue(20 <= y < 780)
            self.assertTrue(x <= 80 or x >= 520 or y <= 80 or y >= 520)
        self.assertEqual(_sa._cursor_park_candidates(
            (100, 100, 500, 500), (100, 100, 500, 500), 20), [])

    def test_capture_destination_click_refuses_changed_live_position(self):
        import threading
        board = chess.Board()
        for uci in ("e2e4", "c7c5", "g1f3", "d7d6", "b1c3", "c8g4",
                    "f1b5", "b8d7", "d2d4", "g4f3"):
            board.push_uci(uci)
        changed = board.copy(stack=True)
        changed.push_uci("g2g3")
        move = chess.Move.from_uci("g2f3")
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        clicks = []
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(
            board=board.copy(stack=True), stop_event=threading.Event(),
            log=lambda message: None)
        controller.tracker = tracker
        controller.pending = {"revision": tracker.revision, "fen": board.fen()}
        controller.geometry = lambda: self.geometry
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(changed), geometry_version=self.geometry[:3],
            age=lambda: 0.01)
        controller.can_click = lambda points: True
        controller.input = SimpleNamespace(click=lambda x, y: clicks.append((x, y)))
        controller._last_window_block = None

        self.assertFalse(controller._safe_finish_capture_click(
            move, tracker.revision, (150, 150)))
        self.assertEqual(clicks, [])


class TestCommitSettlingRetry(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self):
        import threading
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None,
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _clicks=0, _tracker=None, _trusted_legal_lineage=False,
            _screen_state_verified=False, _screen_state_proof=None,
            _last_move_uci=None,
            latency=SimpleNamespace(update=lambda **kwargs: None))
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply_async = lambda move, info: True
        player._publish_status = lambda: None
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller._last_commit_reason = ""
        controller._last_settling_logged = None
        env = {"controller": controller, "player": player, "tracker": tracker}
        return env

    def test_settling_then_success_without_valueerror(self):
        env = self._controller()
        controller, tracker = env["controller"], env["tracker"]
        move = chess.Move.from_uci("e2e4")
        transition = next(t for t in tracker.transitions if t.move == move)
        start = extract_roi(render(chess.Board()))
        after = chess.Board()
        after.push_uci("e2e4")
        landed = extract_roi(render(after))
        blended_pixels = np.clip(
            (start.pixels.astype(np.float64) + landed.pixels.astype(np.float64)) / 2.0,
            0, 1).astype(np.float32)
        anim = RoiFeatures(blended_pixels, start.texture.copy(),
                           start.backgrounds.copy())
        self.assertFalse(controller.commit(transition, anim, own=True))
        self.assertEqual(controller._last_commit_reason, CommitStatus.SETTLING)
        self.assertEqual(env["player"].board.fen(), chess.Board().fen())
        self.assertTrue(controller.commit(transition, landed, own=True))
        self.assertEqual(controller._last_commit_reason, CommitStatus.SUCCESS)
        self.assertEqual(env["player"].board.fen(), after.fen())


class TestTornClassification(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self, board=None, side="white"):
        import threading
        board = board.copy(stack=True) if board is not None else chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side=side, board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller._torn_reasons = {}
        return controller

    def _snap(self, **kwargs):
        from types import SimpleNamespace as _NS
        base = dict(roi=render(chess.Board()), capture_seq=9,
                    capture_started_ns=time.perf_counter_ns(),
                    geometry_version=(0, 0, 384), age=lambda: 0.001)
        base.update(kwargs)
        return _NS(**base)

    def test_midmove_is_not_torn(self):
        controller = self._controller()
        after = chess.Board()
        after.push_uci("e2e4")
        features = extract_roi(render(after))
        self.assertEqual(
            controller._classify_torn(features, self._snap(), self.geometry),
            "midmove")

    def test_stable_opponent_transition_requires_unique_occupancy_and_identity(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("d7d5")
        controller = self._controller(board, side="black")
        after = board.copy(stack=True)
        after.push_uci("e4d5")
        features = extract_roi(render(after))

        transition = controller._stable_opponent_transition(features, self.geometry)

        self.assertIsNotNone(transition)
        self.assertEqual(transition.move.uci(), "e4d5")
        self.assertEqual(len(transition.occupied), 31)

        wrong_identity = RoiFeatures(
            features.pixels.copy(), features.texture.copy(),
            features.backgrounds.copy())
        root_features = extract_roi(render(board))
        wrong_identity.pixels[chess.D5] = root_features.pixels[chess.D5]
        self.assertIsNone(
            controller._stable_opponent_transition(wrong_identity, self.geometry))

        controller.player.side = "white"
        self.assertIsNone(
            controller._stable_opponent_transition(features, self.geometry))

    def test_initialize_adopts_only_repeated_stable_opponent_transition(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("d7d5")
        controller = self._controller(board, side="black")
        controller.player._screen_state_verified = True
        controller.player._turn_uncertain = True
        controller.player._turn_uncertain_evidence = [
            {"source": "safe-opponent-default"}]
        controller.player.stop_event = threading.Event()
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.geometry = lambda: self.geometry
        after = board.copy(stack=True)
        after.push_uci("e4d5")
        roi = render(after)
        seq = {"value": 0}

        def fresh(timeout=None):
            seq["value"] += 1
            return SimpleNamespace(roi=roi, capture_seq=seq["value"])

        controller.fresh = fresh
        controller._classify_torn = lambda features, snap, geometry: "midmove"
        controller.player.log = lambda message: None
        controller.commit = Mock(return_value=True)

        self.assertFalse(controller.initialize())
        self.assertGreaterEqual(controller.commit.call_count, 1)
        args, kwargs = controller.commit.call_args
        self.assertEqual(args[0].move.uci(), "e4d5")
        self.assertFalse(kwargs["own"])

    def test_geometry_changed(self):
        controller = self._controller()
        features = extract_roi(render(chess.Board()))
        snap = self._snap(geometry_version=(10, 20, 384))
        self.assertEqual(
            controller._classify_torn(features, snap, self.geometry),
            "torn:geometry_changed")

    def test_stale_frame(self):
        controller = self._controller()
        features = extract_roi(render(chess.Board()))
        snap = self._snap(age=lambda: 5.0)
        self.assertEqual(
            controller._classify_torn(features, snap, self.geometry),
            "torn:stale_frame")

    def test_roi_bounds(self):
        controller = self._controller()
        base = extract_roi(render(chess.Board()))
        odd = RoiFeatures(np.zeros((64, 10, 10), np.float32),
                          base.texture.copy(), base.backgrounds.copy())
        self.assertEqual(
            controller._classify_torn(odd, self._snap(), self.geometry),
            "torn:roi_bounds_changed")


class TestPreinputGate(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def _controller(self, screen_board=None):
        import threading
        import screen_autoplay as _sa
        shown = screen_board if screen_board is not None else chess.Board()
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None,
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _clicks=0, _tracker=None)
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply_async = lambda move, info: True
        player._publish_status = lambda: None
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.position_update_ms = None
        controller._last_commit_reason = ""
        controller._last_settling_logged = None
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
        controller._last_window_block = None
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(shown), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (_sa.hwnd_at_point, _sa.hwnd_title)
        _sa.hwnd_at_point = lambda x, y: self.BOARD_HWND
        _sa.hwnd_title = lambda hwnd, limit=80: "Board"
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, _sa, "hwnd_title", saved[1])
        return controller, tracker

    def test_proven_position_passes_fast(self):
        controller, tracker = self._controller()
        move = chess.Move.from_uci("e2e4")
        ok, skip, reason = controller._preinput_gate(
            move, tracker.revision, chess.Board().fen())
        self.assertTrue(ok)
        self.assertFalse(skip)
        self.assertEqual(reason, "ready")

    def test_moved_screen_adopted_without_input(self):
        after = chess.Board()
        after.push_uci("e2e4")
        controller, tracker = self._controller(screen_board=after)
        move = chess.Move.from_uci("e2e4")
        ok, skip, reason = controller._preinput_gate(
            move, tracker.revision, chess.Board().fen())
        self.assertIn(reason, ("preinput_screen_moved", "late-landed"))
        if reason == "preinput_screen_moved":
            self.assertFalse(ok)
            self.assertFalse(skip)
            self.assertEqual(controller.player.board.fen(), after.fen())
        else:
            self.assertTrue(ok)
            self.assertTrue(skip)


class TestCooldownTable(unittest.TestCase):
    def test_fast_medium_slow_buckets(self):
        for reason in ("click-blocked:board-covered:X", "preinput_unsettled",
                       "preinput_stale_frame", "preinput_source_missing",
                       "own_commit_settling", "board-gone"):
            self.assertLessEqual(wait_secs_for(reason), 0.5, reason)
        for reason in ("own_transition_not_seen", "verify-failed:lineage"):
            self.assertEqual(wait_secs_for(reason), 0.30)
        self.assertEqual(wait_secs_for("something-unknown"), 2.0)
        self.assertEqual(wait_secs_for("preinput_revision_mismatch"), 2.0)


class TestMetricsSplit(unittest.TestCase):
    def _broker(self):
        import threading
        from screen_autoplay import FrameBroker
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None,
                             lambda: (None, None, None), stop)
        broker.target_capture_hz = 165
        return broker, stop

    def test_delivered_never_exceeds_display(self):
        import time as _time
        broker, stop = self._broker()
        try:
            now = _time.monotonic()
            broker._grab_ts = [now - 0.5 + i * (0.5 / 120) for i in range(121)]
            broker._pump_ts = [now - 0.5 + i * (0.5 / 82) for i in range(83)]
            broker._delivered_ts = [now - 0.5 + i * (0.5 / 80) for i in range(81)]
            broker._unique_ts = list(broker._delivered_ts)
            stats = broker.grab_stats()
            self.assertEqual(stats["fps"], 160.0)
            self.assertEqual(stats["delivered_hz"], 160.0)
            self.assertEqual(stats["published_hz"], 240.0)
            self.assertEqual(stats["pump_hz"], 164.0)
            self.assertLessEqual(stats["delivered_hz"], 165.0)
        finally:
            stop.set()


class TestStatsSnapshot(unittest.TestCase):
    def _controller(self):
        import threading
        controller = RealtimeController.__new__(RealtimeController)
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.ledger = TimingLedger()
        controller.stats = __import__("screen_autoplay").RealtimeStatsSnapshot()
        controller._stats_game_index = None
        controller._stats_game_base = 0
        controller._stats_start = time.monotonic()
        controller._proc_ts = __import__("collections").deque(maxlen=1024)
        controller.frames_processed = 0
        controller._stall_active = False
        controller._last_progress_ns = time.perf_counter_ns()
        player = SimpleNamespace(
            state="REALTIME_WAIT", _series_game_index=1, _verified_moves=0,
            _sync_searches_started=0, _clicks=0, board=chess.Board(),
            log=lambda message: None)
        player._control_window = None
        controller.player = player
        controller.broker = SimpleNamespace(
            grab_stats=lambda: {"pump_hz": 240.0, "display_hz": 165.0,
                                "delivered_hz": 158.0, "published_hz": 241.0,
                                "content_revision_hz": 9.0, "unique_hz": 9.0,
                                "p50_ms": 1.0, "p95_ms": 2.0,
                                "backends": {"dxcam": 900, "mss": 2}})
        controller.recoveries = 0
        controller.wrong_inputs = 0
        controller.duplicate_inputs = 0
        controller.opponent_detection_ms = None
        return controller, player

    def test_delivered_not_pump(self):
        from chess_ai_pro_launcher import format_stats_snapshot
        controller, _ = self._controller()
        snap = controller.refresh_stats_snapshot()
        self.assertEqual(snap["schema"], 1)
        self.assertEqual(snap["delivered_hz"], 158.0)
        main, second, stale = format_stats_snapshot(snap)
        self.assertIn("захват 158", main)
        self.assertNotIn("240", main.split("захват")[0])
        self.assertFalse(stale)

    def test_unknown_processed_shows_dash(self):
        from chess_ai_pro_launcher import format_stats_snapshot
        controller, _ = self._controller()
        snap = controller.refresh_stats_snapshot()
        self.assertIsNone(snap["processed_hz"])
        main, _, _ = format_stats_snapshot(snap)
        self.assertIn("анализ —", main)

    def test_stale_snapshot(self):
        from chess_ai_pro_launcher import format_stats_snapshot, stats_is_stale
        snap = {"schema": 1, "updated_at": time.monotonic() - 5.0}
        self.assertTrue(stats_is_stale(snap))
        main, second, stale = format_stats_snapshot(snap)
        self.assertTrue(stale)
        self.assertIn("stale", main)

    def test_new_session_resets(self):
        controller, player = self._controller()
        snap = controller.refresh_stats_snapshot()
        self.assertEqual(snap["verified_moves"], 0)
        self.assertGreaterEqual(snap["sequence"], 1)
        player._verified_moves = 3
        snap = controller.refresh_stats_snapshot()
        self.assertEqual(snap["game_verified_moves"], 3)
        player._series_game_index = 2
        snap = controller.refresh_stats_snapshot()
        self.assertEqual(snap["game_verified_moves"], 0)

    def test_recovery_keeps_snapshot_alive(self):
        controller, _ = self._controller()
        first = controller.refresh_stats_snapshot()["sequence"]
        second = controller.refresh_stats_snapshot()["sequence"]
        self.assertGreater(second, first)

    def test_schema_mismatch_fallback(self):
        from chess_ai_pro_launcher import format_stats_snapshot
        main, second, stale = format_stats_snapshot({"schema": 999})
        self.assertTrue(stale)
        self.assertIsNone(second)
        main2, _, stale2 = format_stats_snapshot({})
        self.assertTrue(stale2)


class TestTopmostBehavior(unittest.TestCase):
    BOARD = (1878, 402, 2510, 1034)

    def setUp(self):
        # Класс проверяет legacy-поведение (сдвиг/сворачивание окон):
        # включается явным opt-in, по умолчанию окна не двигаются.
        import os as _os
        self._prev_allow_move = _os.environ.get("CHESS_CONTROL_WINDOW_ALLOW_MOVE")
        _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = "1"

    def tearDown(self):
        import os as _os
        if self._prev_allow_move is None:
            _os.environ.pop("CHESS_CONTROL_WINDOW_ALLOW_MOVE", None)
        else:
            _os.environ["CHESS_CONTROL_WINDOW_ALLOW_MOVE"] = self._prev_allow_move

    class FakeApi:
        def __init__(self):
            self.rects = {1001: (100, 100, 500, 400)}
            self.visible = {1001: True}
            self.iconic = {1001: False}
            self.topmost = {1001: False}
            self.placed = []
            self.restored = []
            self.minimized = []
            self.area = (0, 0, 2560, 1600)
            self.place_failures = 0
            self.minimize_failures = 0

        def console_hwnd(self):
            return 1001

        def foreground_hwnd(self):
            return 2002

        def window_rect(self, hwnd):
            return self.rects.get(int(hwnd))

        def window_visible(self, hwnd):
            return self.visible.get(int(hwnd), False)

        def window_iconic(self, hwnd):
            return self.iconic.get(int(hwnd), False)

        def window_topmost(self, hwnd):
            return self.topmost.get(int(hwnd), False)

        def work_area(self):
            return self.area

        def place_topmost(self, hwnd, rect):
            self.placed.append((int(hwnd), rect))
            if self.place_failures > 0:
                self.place_failures -= 1
                return False
            if rect is not None:
                self.rects[int(hwnd)] = tuple(rect)
            self.topmost[int(hwnd)] = True
            return True

        def restore(self, hwnd):
            self.restored.append(int(hwnd))
            self.iconic[int(hwnd)] = False
            return True

        def minimize(self, hwnd):
            self.minimized.append(int(hwnd))
            if self.minimize_failures > 0:
                self.minimize_failures -= 1
                return False
            self.iconic[int(hwnd)] = True
            return True

    def _manager(self):
        from screen_autoplay import ControlWindowManager
        api = self.FakeApi()
        return ControlWindowManager(log=lambda *a, **k: None, api=api), api

    def test_defaults_and_verify_retry(self):
        from screen_autoplay import ControlWindowManager
        from chess_ai_pro_launcher import ALWAYS_ON_TOP_DEFAULT
        self.assertTrue(ALWAYS_ON_TOP_DEFAULT)
        manager, api = self._manager()
        self.assertTrue(manager._enabled)
        api.place_failures = 2
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertTrue(out["windows"][1001]["topmost"])
        self.assertTrue(out["windows"][1001]["restored"])
        self.assertGreaterEqual(len(api.placed), 2)

    def test_tk_fallback_when_win32_fails(self):
        manager, api = self._manager()
        api.place_topmost = lambda hwnd, rect: False
        pinned = []
        manager.set_tk_pinner(lambda: pinned.append(1))
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertEqual(out["failed"], [1001])
        self.assertGreaterEqual(len(pinned), 1)
        self.assertGreaterEqual(manager._tk_fallbacks, 1)

    def test_post_input_restore_logged(self):
        messages = []
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        manager, api = self._manager()
        player._control_window = manager
        player.geom = SimpleNamespace(left=1878, top=402, size=632)
        player.log = messages.append
        before = {"windows": {1001: {"visible": True, "iconic": False}},
                  "pid": 999999}
        player._control_note_input_done(before, "e2e4")
        self.assertTrue(any("restore after input" in str(m) for m in messages))
        self.assertTrue(any("restored=1" in str(m) for m in messages))

    def test_overlap_moves_and_restores(self):
        manager, api = self._manager()
        api.rects[1001] = (1900, 500, 2300, 800)
        out = manager.ensure(board_rect=self.BOARD, force=True)
        self.assertTrue(out["windows"][1001]["moved"])
        self.assertFalse(manager.rects_intersect(api.rects[1001], self.BOARD))
        self.assertTrue(out["windows"][1001]["topmost"])

    def test_no_safe_relocation_minimizes_restored_window(self):
        manager, api = self._manager()
        api.iconic[1001] = True
        api.rects[1001] = (1900, 500, 2300, 800)
        api.area = self.BOARD

        out = manager.ensure(board_rect=self.BOARD, force=True)

        self.assertEqual(api.minimized, [1001])
        self.assertTrue(api.iconic[1001])
        self.assertTrue(out["windows"][1001]["relocation_failed"])
        self.assertIn(1001, out["failed"])
        self.assertFalse(api.placed)

    def test_failed_relocation_minimizes_window_before_pin(self):
        manager, api = self._manager()
        api.rects[1001] = (1900, 500, 2300, 800)
        api.place_failures = 10

        out = manager.ensure(board_rect=self.BOARD, force=True)

        self.assertTrue(api.iconic[1001])
        self.assertEqual(api.minimized, [1001])
        self.assertTrue(out["windows"][1001]["relocation_failed"])
        self.assertIn(1001, out["failed"])

    def test_failed_relocation_and_minimize_reports_unsafe_overlap(self):
        manager, api = self._manager()
        api.rects[1001] = (1900, 500, 2300, 800)
        api.place_failures = 10
        api.minimize_failures = 1

        out = manager.ensure(board_rect=self.BOARD, force=True)

        self.assertTrue(out["windows"][1001]["unsafe_overlap"])
        self.assertIn(1001, out["failed"])

    def test_unknown_visible_window_bounds_requires_successful_minimize(self):
        manager, api = self._manager()
        api.rects[1001] = None
        api.minimize_failures = 1

        out = manager.ensure(board_rect=self.BOARD, force=True)

        self.assertTrue(out["windows"][1001]["unsafe_overlap"])
        self.assertIn(1001, out["failed"])

    def test_lost_bounds_after_failed_move_stays_unsafe(self):
        manager, api = self._manager()
        api.place_failures = 10
        api.minimize_failures = 1
        rects = iter([(1900, 500, 2300, 800), None])
        api.window_rect = lambda hwnd: next(rects, None)

        out = manager.ensure(board_rect=self.BOARD, force=True)

        self.assertTrue(out["windows"][1001]["unsafe_overlap"])
        self.assertIn(1001, out["failed"])

    def test_unsafe_window_overlap_requests_runtime_stop(self):
        from unittest.mock import Mock
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        manager, api = self._manager()
        api.rects[1001] = (1900, 500, 2300, 800)
        api.place_failures = 10
        api.minimize_failures = 1
        player._control_window = manager
        player.geom = None
        player.log = lambda message: None
        player.request_stop = Mock()

        result = player._ensure_control_window(
            board_rect=self.BOARD, force=True)

        self.assertTrue(result["windows"][1001]["unsafe_overlap"])
        player.request_stop.assert_called_once_with(
            "control-window-overlap")

    def test_unknown_window_bounds_request_runtime_stop(self):
        from unittest.mock import Mock
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        manager, api = self._manager()
        api.rects[1001] = None
        api.minimize_failures = 1
        player._control_window = manager
        player.geom = None
        player.log = lambda message: None
        player.request_stop = Mock()

        result = player._ensure_control_window(
            board_rect=self.BOARD, force=True)

        self.assertTrue(result["windows"][1001]["unsafe_overlap"])
        player.request_stop.assert_called_once_with(
            "control-window-overlap")

    def test_no_foreground_steal(self):
        import inspect as _inspect
        import screen_autoplay as _sa
        src = _inspect.getsource(_sa.ControlWindowManager)
        self.assertNotIn("SetForegroundWindow", src)
        manager, api = self._manager()
        manager.ensure(board_rect=self.BOARD, force=True)
        self.assertEqual(api.foreground_hwnd(), 2002)


class TestStallBehavior(unittest.TestCase):
    geometry = (0, 0, 384, False)
    BOARD_HWND = 424242

    def _gate_controller(self, screen_board=None, geom=None):
        import threading
        import screen_autoplay as _sa
        shown = screen_board if screen_board is not None else chess.Board()
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=geom or SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None)
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
        controller._last_window_block = None
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(shown), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (_sa.hwnd_at_point, _sa.hwnd_title)
        _sa.hwnd_at_point = lambda x, y: self.BOARD_HWND
        _sa.hwnd_title = lambda hwnd, limit=80: "Board"
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, _sa, "hwnd_title", saved[1])
        return controller, tracker

    def test_cosmetic_selection_no_resync(self):
        controller, _ = self._gate_controller()
        move = chess.Move.from_uci("e2e4")
        base = extract_roi(render(chess.Board()))
        pixels = base.pixels.copy()
        pixels[chess.E2] = np.clip(pixels[chess.E2] + 0.25, 0, 1)
        pixels[chess.E3] = np.clip(pixels[chess.E3] + 0.15, 0, 1)
        pixels[chess.E4] = np.clip(pixels[chess.E4] + 0.15, 0, 1)
        from screen_autoplay import RoiFeatures
        dotted = RoiFeatures(pixels, base.texture.copy(), base.backgrounds.copy())
        self.assertTrue(controller.selection_allows_destination(dotted, move))

    def test_glow_inputs_fast(self):
        controller = self._controller_glow()
        move = chess.Move.from_uci("e2e4")
        started = time.perf_counter()
        ok, skip, reason = controller._preinput_gate(
            move, controller.tracker.revision, chess.Board().fen())
        elapsed = time.perf_counter() - started
        self.assertTrue(ok)
        self.assertLess(elapsed, 0.3)

    def _controller_glow(self):
        import threading
        import screen_autoplay as _sa
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        player = SimpleNamespace(
            side="white", board=board.copy(stack=True), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), log=lambda message: None)
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10 + sq, 20) for sq in chess.SQUARES}
        controller._last_window_block = None
        snaps = {"n": 0}
        glowing = render(chess.Board()).astype(np.int32)
        glowing[4 * 48:5 * 48, 5 * 48:6 * 48] += 12

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=np.clip(glowing, 0, 255).astype(np.uint8),
                                    capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (_sa.hwnd_at_point, _sa.hwnd_title)
        _sa.hwnd_at_point = lambda x, y: self.BOARD_HWND
        _sa.hwnd_title = lambda hwnd, limit=80: "Board"
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, _sa, "hwnd_title", saved[1])
        return controller

    def test_small_drift_fast_refine(self):
        controller, tracker = self._gate_controller(
            geom=SimpleNamespace(left=4, top=4, size=380))
        move = chess.Move.from_uci("e2e4")
        ok, skip, reason = controller._preinput_gate(
            move, tracker.revision, chess.Board().fen())
        self.assertTrue(ok)
        self.assertEqual(tuple(tracker.geometry[:3]), (4, 4, 380))

    def test_pending_reuse_no_thrash(self):
        import threading
        controller, tracker, player, messages = self._execute_harness(overlay=True)
        controller.execute()
        controller.execute()
        controller.execute()
        states = messages["states"]
        self.assertEqual(states.count("REALTIME_THINK"), 1)
        self.assertEqual(states.count("FAST_FRAME_CONFIRM"), 1)
        waiting = [m for m in messages["logs"] if "pending waiting" in m]
        self.assertEqual(len(waiting), 1)
        created = [m for m in messages["logs"] if "pending created" in m]
        self.assertEqual(len(created), 1)

    def _execute_harness(self, overlay):
        import threading
        import screen_autoplay as _sa
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        engine = object()
        messages = {"states": [], "logs": []}
        player = SimpleNamespace(
            side="white", board=chess.Board(), flipped=False,
            geom=SimpleNamespace(left=0, top=0, size=384),
            stop_event=threading.Event(), dry_click=False, hint_mode=False,
            click_mode="clicks", stockfish=engine,
            log=lambda message: messages["logs"].append(str(message)),
            move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
            _sync_searches_started=0, _sync_moves_ready=0,
            _clicks=0, _tracker=None, _trusted_legal_lineage=False,
            _screen_state_verified=True,
            _screen_state_proof="test-fixture-live-board",
            _last_move_uci=None, engine_mode="stockfish",
            latency=SimpleNamespace(update=lambda **kwargs: None))
        player._normalize_click_mode = lambda mode: "clicks"
        player._set_state = lambda state: messages["states"].append(state)
        player._capture_to_input_xy = lambda x, y: (int(x), int(y))
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player._mark_progress = lambda label: None
        player._match_ply = lambda move, info: None
        player._match_ply_async = lambda move, info: True
        player._publish_status = lambda: None
        player._select_promotion_queen_mouse = lambda move, x, y: True
        player._control_snapshot = lambda: {}
        player._control_note_input_done = lambda before, uci: None
        import contextlib as _cl
        player._control_input_transaction = lambda: _cl.nullcontext()
        player._sf_lock = threading.Lock()
        search = SimpleNamespace(
            engine=engine,
            choose=lambda *args, **kwargs: (
                chess.Move.from_uci("e2e4"), {"depth": 8}))
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                    capture_started_ns=time.perf_counter_ns(),
                                    geometry_version=(0, 0, 384),
                                    age=lambda: 0.001)

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.search = search
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",), click=lambda x, y: None,
            drag=lambda src, dst: None)
        controller.window = ("w1",)
        controller.board_hwnd = self.BOARD_HWND
        controller.coordinates = {sq: (10, 10) for sq in chess.SQUARES}
        controller.turn_detected_ns = None
        controller.opponent_detection_ms = None
        controller.position_update_ms = None
        controller._last_settle_ms = None
        controller.ledger = TimingLedger()
        controller.seq = 0
        controller.skipped_frames = 0
        controller._feat_cache = None
        controller.frames_processed = 0
        controller.frames_skipped_identical = 0
        controller.pending = None
        controller._source_selected = None
        controller._force_drag = False
        controller._force_drag_rev = None
        controller._no_effect_streak = 0
        controller._no_effect_rev = None
        controller._last_selection_detail = "clean"
        controller._last_commit_reason = ""
        controller._last_coord_log_rev = None
        controller._last_execute_block = None
        controller._last_window_block = None
        controller._last_block_reason = None
        controller._last_block_log_ns = 0
        controller._block_started_ns = None
        controller._block_reason_started = None
        controller._pending_wait_logged_rev = None
        controller._last_confirm_rev = None
        controller._last_verify_info = {"started_ns": time.perf_counter_ns()}
        controller._opp_candidate = None
        controller._opp_votes = 0
        controller._opp_in_transition = False
        controller._geom_follow_candidate = None
        controller._geom_follow_votes = 0
        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: (None, None, None)
        hit = (lambda x, y: 777) if overlay else (lambda x, y: self.BOARD_HWND)
        saved = (_sa.hwnd_at_point, _sa.hwnd_title)
        _sa.hwnd_at_point = hit
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, _sa, "hwnd_title", saved[1])
        return controller, tracker, player, messages

    def test_transient_failure_fast_cadence(self):
        import threading
        controller = RealtimeController.__new__(RealtimeController)
        controller.cooldown = __import__("screen_autoplay").FailureCooldown(wait_s=2.0)
        controller.ledger = TimingLedger()
        controller.player = SimpleNamespace(stop_event=threading.Event())
        controller.tracker = None
        controller.fresh = lambda timeout=0.05: None
        controller._roi_features = lambda snap: (None, False)
        started = time.perf_counter()
        self.assertTrue(controller._cooldown_wait("preinput_unsettled"))
        self.assertLess(time.perf_counter() - started, 0.5)

    def test_covered_board_safe_wait(self):
        controller, tracker, _, _ = self._execute_harness(overlay=True)
        controller.pending = {"move": chess.Move.from_uci("e2e4"), "info": {},
                              "revision": tracker.revision,
                              "fen": chess.Board().fen(), "at_ns": time.perf_counter_ns()}
        move = chess.Move.from_uci("e2e4")
        ok, skip, reason = controller._preinput_gate(
            move, tracker.revision, chess.Board().fen())
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("click-blocked"))
        self.assertIsNotNone(controller.pending)


class TestAuthoritativeUnchangedRetry(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def _controller(self, session_token="session-a", native_fen=None):
        import contextlib
        position = chess.Board()
        position.push_uci("b2b4")
        position.push_uci("a7a6")
        move = chess.Move.from_uci("b4b5")
        tracker = LegalRoiTracker(position, extract_roi(render(position)), self.geometry)
        tracker.theme_matches = lambda features: True
        tracker.same_position = lambda features, allowed=None: False
        tracker.piece_identity_matches = lambda symbol, pixels: symbol == "P"
        events = []
        messages = []
        native_state = {
            "game_id": "game-1",
            "session_token": session_token,
            "server_revision": 45,
            "revision": 45,
            "fen": native_fen or position.fen(),
        }
        native = SimpleNamespace(
            game_id="game-1",
            fetch_state=lambda: dict(native_state),
        )
        player = SimpleNamespace(
            stop_event=threading.Event(),
            board=position.copy(stack=True),
            _match_generation=1,
            _native_game_id="game-1",
            _native_session_token="session-a",
            _native_server_revision=44,
            _native_adapter=lambda: native,
            _control_input_transaction=lambda: contextlib.nullcontext(),
            log=messages.append,
        )
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.geometry = lambda: tracker.geometry
        controller.native_state_for_test = native_state
        controller.pending = {
            "move": move,
            "info": {},
            "revision": tracker.revision,
            "fen": position.fen(),
            "at_ns": time.perf_counter_ns(),
            "gen": 1,
            "watch_only": True,
        }
        controller._uncertain_seen = {
            "key": (tracker.revision, position.fen(), move.uci()),
            "verdict": "NOT_MOVED",
            "retried": False,
        }
        controller._uncertain_hold = None
        controller._watch_only_key = (tracker.revision, move.uci())
        controller._watch_only_streak = 3
        controller._input_no_click_rev = None
        controller._force_drag = False
        controller._force_drag_rev = None
        controller._source_selected = None
        controller._input_attempt_count = 1
        controller._input_attempt_rev = tracker.revision
        controller._last_execute_block = None
        controller._last_window_block = None
        controller.coordinates = {move.from_square: (100, 100)}
        controller.input = SimpleNamespace(esc=lambda: events.append("escape"))
        controller.can_click = lambda points: True
        controller.fresh = lambda timeout=0.2: SimpleNamespace(
            roi=render(position), capture_seq=tracker.last_seq + 1,
            geometry_version=(0, 0, 384), age=lambda: 0.01)
        return controller, position, move, events, messages

    def test_native_pre_move_proof_allows_one_drag_retry(self):
        controller, position, move, events, messages = self._controller()

        self.assertTrue(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))
        self.assertEqual(events, [])
        self.assertFalse(controller.pending["watch_only"])
        self.assertTrue(controller._force_drag)
        self.assertTrue(any("native state confirms unchanged" in message
                            for message in messages))

    def test_drag_not_moved_retries_with_click_click(self):
        controller, position, move, events, messages = self._controller()
        controller._last_sent_input_mode = "drag"

        self.assertTrue(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))

        self.assertFalse(controller._force_drag)
        self.assertEqual(controller._retry_click_click_rev,
                         controller.tracker.revision)
        self.assertTrue(any("one click-click retry" in message
                            for message in messages))

    def test_failed_click_retry_keeps_escalated_drag(self):
        controller, position, move, events, messages = self._controller()
        revision = controller.tracker.revision
        controller._last_sent_input_mode = "clicks"
        controller._uncertain_escalations = {
            (revision, position.fen()): {"count": 1, "at": 1.0}}

        self.assertTrue(controller._prepare_uncertain_retry(
            move, revision, position, controller.pending))

        self.assertTrue(controller._force_drag)
        self.assertEqual(controller._force_drag_rev, revision)
        self.assertIsNone(controller._retry_click_click_rev)
        self.assertTrue(any("one drag retry" in message for message in messages))

    def test_native_session_mismatch_does_not_authorize_retry(self):
        controller, position, move, events, _ = self._controller("other-session")

        self.assertFalse(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))
        self.assertEqual(events, [])
        self.assertEqual(controller._uncertain_seen["verdict"], "UNKNOWN")
        self.assertIsNotNone(controller._uncertain_hold)

    def test_native_post_move_proof_blocks_retry(self):
        position = chess.Board()
        position.push_uci("b2b4")
        position.push_uci("a7a6")
        moved_position = position.copy(stack=True)
        moved_position.push_uci("b4b5")
        controller, position, move, events, messages = self._controller(
            native_fen=moved_position.fen())

        self.assertFalse(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))
        self.assertEqual(events, [])
        self.assertEqual(controller._uncertain_seen["verdict"], "MOVED")
        self.assertTrue(controller.pending["watch_only"])
        self.assertEqual(controller._last_execute_block, "uncertain-moved-reverify")
        self.assertTrue(any("move already landed" in message for message in messages))

    def test_exact_visual_position_can_authorize_retry_without_native_adapter(self):
        controller, position, move, events, messages = self._controller()
        controller.player._native_adapter = lambda: None
        controller._same_position_before_move = lambda features, board, candidate: True

        self.assertTrue(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))
        self.assertEqual(events, [])
        self.assertTrue(controller._force_drag)
        self.assertTrue(any("fresh board confirms unchanged" in message
                            for message in messages))

    def test_position_change_during_fresh_confirmation_blocks_retry(self):
        controller, position, move, events, messages = self._controller()
        revision = controller.tracker.revision
        changed = threading.Event()

        def fresh_with_revision_change(timeout=0.2):
            def update_revision():
                controller.tracker.revision += 1
                changed.set()

            worker = threading.Thread(target=update_revision)
            worker.start()
            if not changed.wait(1.0):
                raise RuntimeError("concurrent revision update did not finish")
            worker.join()
            return SimpleNamespace(
                roi=render(position), capture_seq=controller.tracker.last_seq + 1,
                geometry_version=(0, 0, 384), age=lambda: 0.01)

        controller.fresh = fresh_with_revision_change

        self.assertFalse(controller._prepare_uncertain_retry(
            move, revision, position, controller.pending))
        self.assertEqual(events, [])
        self.assertEqual(controller._uncertain_seen["verdict"], "UNKNOWN")
        self.assertIsNotNone(controller._uncertain_hold)
        self.assertTrue(any("changed during fresh confirmation" in message
                            for message in messages))

    def test_last_fresh_check_blocks_move_landed_after_preparation(self):
        controller, position, move, events, _ = self._controller()
        self.assertTrue(controller._prepare_uncertain_retry(
            move, controller.tracker.revision, position, controller.pending))
        moved_position = position.copy(stack=True)
        moved_position.push(move)
        controller.native_state_for_test["fen"] = moved_position.fen()

        verdict, _ = controller._uncertain_retry_fresh_verdict(
            move, controller.tracker.revision, position, controller.pending)

        self.assertEqual(verdict, "MOVED")
        self.assertEqual(events, [])

    def test_unknown_hold_never_releases_into_an_unverified_retry(self):
        position = chess.Board()
        move = chess.Move.from_uci("e2e4")
        tracker = LegalRoiTracker(position, extract_roi(render(position)),
                                  self.geometry)
        messages = []
        player = SimpleNamespace(log=messages.append)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": position.fen(), "gen": 0}
        controller._uncertain_hold = (tracker.revision, position.fen(), move.uci())
        controller._uncertain_seen = {"key": (tracker.revision, position.fen(),
                                                move.uci()),
                                      "verdict": "UNKNOWN", "retried": False}
        controller._uncertain_escalations = {}
        controller._uncertain_retry_fresh_verdict = lambda *args: ("UNKNOWN", {})

        self.assertFalse(controller._uncertain_hold_escalate(
            player, tracker.revision, position))
        self.assertEqual(controller._uncertain_hold,
                         (tracker.revision, position.fen(), move.uci()))
        self.assertEqual(controller._uncertain_seen["verdict"], "UNKNOWN")
        self.assertTrue(any("input stays paused" in message for message in messages))

    def test_fresh_unchanged_hold_queues_only_one_bounded_retry(self):
        position = chess.Board()
        move = chess.Move.from_uci("e2e4")
        tracker = LegalRoiTracker(position, extract_roi(render(position)),
                                  self.geometry)
        player = SimpleNamespace(log=lambda message: None)
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.tracker = tracker
        controller.pending = {"move": move, "revision": tracker.revision,
                              "fen": position.fen(), "gen": 0}
        controller._uncertain_hold = (tracker.revision, position.fen(), move.uci())
        controller._uncertain_seen = {"key": (tracker.revision, position.fen(),
                                                move.uci()),
                                      "verdict": "UNKNOWN", "retried": False}
        controller._uncertain_escalations = {}
        controller._uncertain_retry_fresh_verdict = lambda *args: (
            "NOT_MOVED", {"position_unchanged": True})

        self.assertTrue(controller._uncertain_hold_escalate(
            player, tracker.revision, position))
        self.assertIsNone(controller._uncertain_hold)
        self.assertEqual(controller._uncertain_seen["verdict"], "NOT_MOVED")
        self.assertFalse(controller._uncertain_seen["retried"])


if __name__ == "__main__":
    unittest.main()
