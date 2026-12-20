import contextlib
import pickle
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import chess
import cv2
import numpy as np
from unittest.mock import patch

from screen_autoplay import (
    DEFAULT_PROFILE,
    PROFILES,
    BoardGeometry,
    FrameBroker,
    LegalRoiTracker,
    RealtimeController,
    RoiFeatures,
    ScreenBoardDetector,
    ScreenAutoPlayer,
    ScreenSampler,
    TimingLedger,
    calibration_margin,
    extract_roi,
)
from screen_vision import FEAT_LEN, PieceRecognizer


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


GEOMETRY = (0, 0, 384, False)


def make_tracker(board, flipped=False):
    return LegalRoiTracker(board, extract_roi(render(board, flipped), flipped), GEOMETRY, flipped)


class OccupancyBackgroundRegressionTests(unittest.TestCase):
    def test_padded_live_board_capture_keeps_empty_edge_squares_empty(self):
        board = chess.Board(
            "rnbqkbnr/pp1p1ppp/4p3/8/3pP3/5N2/PPP2PPP/RNBQKB1R "
            "w KQkq - 0 4")
        image = cv2.imread(str(
            Path(__file__).parent / "fixtures" /
            "roblox_live_board_capture_padding.png"))
        self.assertIsNotNone(image)
        features = extract_roi(image)
        margin = calibration_margin(board, features)
        self.assertIsNotNone(margin)
        self.assertGreater(margin, 0.05)
        LegalRoiTracker(board, features, (313, 421, 606, False))

    def test_live_qb6_transition_ignores_empty_square_texture_noise(self):
        board = chess.Board()
        for uci in "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 c2c4 g8e7 c1e3 d8b6".split():
            board.push_uci(uci)
        move = board.pop()
        tracker = LegalRoiTracker(
            board, extract_roi(render(board)), GEOMETRY)
        tracker.piece_identity_matches = lambda label, pixels: True
        transition = next(
            entry for entry in tracker.transitions if entry.move == move)
        image = cv2.imread(str(
            Path(__file__).parent / "fixtures" /
            "roblox_live_board_after_qb6.png"))
        self.assertIsNotNone(image)
        features = extract_roi(image)
        self.assertTrue(tracker.matches(
            transition, features, tracker.deltas(features)))


def distorted_e4_features(after_board):
    base = extract_roi(render(after_board))
    black = extract_roi(render(chess.Board()))
    pixels = base.pixels.copy()
    pixels[chess.E4] = black.pixels[chess.E7].copy()
    texture = np.sqrt(np.mean(pixels * pixels, axis=(1, 2)))
    return RoiFeatures(pixels, texture, base.backgrounds.copy())


def mock_player(board, log_sink=None):
    events = log_sink if log_sink is not None else []
    player = SimpleNamespace(
        side="white", board=board, flipped=False,
        geom=SimpleNamespace(left=0, top=0, size=384),
        stop_event=threading.Event(), dry_click=False, hint_mode=False,
        click_mode="clicks", stockfish=object(), log=lambda m: events.append(str(m)),
        move_count=0, _ai_move_count=0, _verified_moves=0, _sync_executed=0,
        _clicks=0, _tracker=None, _trusted_legal_lineage=False,
        _screen_state_verified=True,
        _screen_state_proof="test-fixture-live-board",
        _last_move_uci=None, latency=SimpleNamespace(update=lambda **k: None))
    player._normalize_click_mode = lambda mode: "clicks"
    player._set_state = lambda state: None
    player._capture_to_input_xy = lambda x, y: (int(x), int(y))
    player._board_push = lambda move: (player.board.push(move), True)[1]
    player._mark_progress = lambda label: events.append(label)
    player._match_ply = lambda move, info: None
    player._publish_status = lambda: None
    player._match_ply_async = lambda move, info: True
    player._control_snapshot = lambda: {}
    player._control_note_input_done = lambda before, uci: None
    player._control_input_transaction = lambda: contextlib.nullcontext()
    player._sf_lock = threading.Lock()
    return player, events


def make_controller(player, tracker):
    controller = RealtimeController.__new__(RealtimeController)
    controller.player = player
    controller.tracker = tracker
    controller.profile = PROFILES[DEFAULT_PROFILE]
    controller.search = None
    controller.ledger = TimingLedger()
    controller.seq = 0
    controller.skipped_frames = 0
    controller._feat_cache = None
    controller.frames_processed = 0
    controller.frames_skipped_identical = 0
    controller.pending = None
    controller._source_selected = None
    controller._source_selected_revision = None
    controller._last_execute_block = None
    controller._last_window_block = None
    controller._cooldown_log_ns = 0
    controller._last_verify_info = {}
    controller._last_verification_features = None
    controller._last_settle_ms = None
    controller.opponent_detection_ms = None
    controller.position_update_ms = None
    controller.turn_detected_ns = None
    controller.board_hwnd = 424242
    controller.coordinates = {sq: (10, 10) for sq in chess.SQUARES}
    controller.input = SimpleNamespace(window_identity=lambda: ("w1",),
                                       click=lambda x, y: None,
                                       drag=lambda s, d: None)
    controller.window = ("w1",)
    return controller


def install_fresh_frames(controller, image_board, repeat_sequence=False):
    state = {"n": 0}
    base_ns = time.perf_counter_ns() - 200_000_000
    geometry = tuple(int(value) for value in controller.tracker.geometry[:3])

    def fresh(timeout=0.2):
        state["n"] += 1
        index = state["n"]
        sequence = 1 if repeat_sequence else index
        return SimpleNamespace(
            roi=render(image_board), capture_seq=sequence,
            geometry_version=geometry,
            capture_started_ns=base_ns + index * 100_000_000,
            age=lambda: 0.001)

    controller.fresh = fresh
    return state


class CriticalRuntimeHotfixTests(unittest.TestCase):
    def test_legacy_recognizer_cache_restores_transient_capture_state(self):
        legacy = PieceRecognizer.__new__(PieceRecognizer)
        legacy.__dict__.update({
            "prototypes": {},
            "proto_weight": {},
            "calibrated_startpos": False,
            "confirm_frames": 3,
            "_history": {chess.A1: deque(("empty",), maxlen=3)},
            "empty_energy_thr": None,
            "image_prototypes": {},
        })
        legacy.__dict__.pop("_last_capture_seq", None)
        restored = pickle.loads(pickle.dumps(legacy))
        self.assertIsNone(restored._last_capture_seq)
        self.assertEqual(restored._history, {})

        features = {square: np.zeros(FEAT_LEN, dtype=np.float32)
                    for square in chess.SQUARES}
        energies = {square: 0.0 for square in chess.SQUARES}
        relative = {square: 0.0 for square in chess.SQUARES}
        restored.classify(features, energies, relative, capture_seq=10)
        self.assertEqual(len(restored._history[chess.A1]), 1)
        restored.classify(features, energies, relative, capture_seq=10)
        self.assertEqual(len(restored._history[chess.A1]), 1)
        restored.classify(features, energies, relative, capture_seq=11)
        self.assertEqual(len(restored._history[chess.A1]), 2)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._board_lock = None
        player._match_generation = 0
        player.recognizer = restored
        player._advance_match_generation()
        self.assertEqual(player._match_generation, 1)
        self.assertIsNone(restored._last_capture_seq)
        self.assertEqual(restored._history, {})

        fresh = PieceRecognizer()
        self.assertIsNone(fresh._last_capture_seq)
        self.assertEqual(fresh._history, {})
        fresh.classify(features, energies, relative, capture_seq=1)
        closed = pickle.loads(pickle.dumps(fresh))
        self.assertIsNone(closed._last_capture_seq)
        self.assertEqual(closed._history, {})

    def test_logged_stable_geometry_shift_uses_window_tolerance(self):
        import screen_autoplay as rt

        board = chess.Board()
        tracker = make_tracker(board)
        tracker.geometry = (696, 228, 1088, False)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(696, 228, 1088)
        player._ensure_control_window = lambda force=False: True
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = False
        frame = np.zeros((1600, 2560, 3), np.uint8)
        state = {"seq": 0}

        class FakeBroker:
            def latest(self):
                return None

            def request_full_frame(self):
                return None

            def wait_full_after(self, sequence, timeout=0.25):
                state["seq"] += 1
                return SimpleNamespace(
                    capture_seq=state["seq"], frame=frame,
                    age=lambda: 0.001)

        class FakeDetector:
            min_size = 260
            max_size = 1600

            def find(self, image):
                return SimpleNamespace(left=214, top=67, size=344)

        controller.broker = FakeBroker()
        with patch("screen_autoplay.ScreenBoardDetector", FakeDetector), \
                patch("screen_autoplay.hwnd_at_point", return_value=424242):
            for _ in range(RealtimeController._GEOMETRY_SAMPLE_COUNT):
                controller._geometry_follow()

        self.assertEqual(controller._geom_follow_status, "stable")
        self.assertEqual(controller.tracker.geometry,
                         (685, 214, 1101, False))
        self.assertFalse(controller._geometry_rebase_pending)
        self.assertEqual(controller._geometry_proof_reason,
                         "geometry-close-stable-refined")

    def test_recorded_board_frame_recovers_and_fake_input_sends_once(self):
        image = cv2.imread(str(
            Path(__file__).parent / "fixtures" / "native_startposition.png"))
        self.assertIsNotNone(image)
        seed = ScreenBoardDetector().find(image)
        self.assertIsNotNone(seed)
        recorded_board = image[
            seed.top:seed.top + seed.size,
            seed.left:seed.left + seed.size]

        def scene(left, top, size):
            frame = np.full((1600, 2560, 3), 35, np.uint8)
            resized = cv2.resize(
                recorded_board, (size, size), interpolation=cv2.INTER_AREA)
            frame[top:top + size, left:left + size] = resized
            return frame

        def follow_detection(frame):
            height, width = frame.shape[:2]
            scale = 1.0
            if max(height, width) > 800:
                scale = 800.0 / float(max(height, width))
                frame = cv2.resize(
                    frame,
                    (max(1, int(width * scale)),
                     max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA)
            detector = ScreenBoardDetector()
            detector.min_size = max(
                64, int(round(float(detector.min_size) * scale)))
            detector.max_size = max(
                detector.min_size,
                int(round(float(detector.max_size) * scale)))
            found = detector.find(frame)
            if found is None:
                return None
            return SimpleNamespace(
                left=int(round(found.left / scale)),
                top=int(round(found.top / scale)),
                size=int(round(found.size / scale)))

        old_frame = scene(696, 228, 1088)
        new_frame = scene(683, 222, 1088)
        old_detected = follow_detection(old_frame)
        new_detected = follow_detection(new_frame)
        self.assertIsNotNone(old_detected)
        self.assertIsNotNone(new_detected)
        old_geometry = (old_detected.left, old_detected.top,
                        old_detected.size, False)
        new_geometry = (new_detected.left, new_detected.top,
                        new_detected.size, False)
        delta = tuple(new_geometry[index] - old_geometry[index]
                      for index in range(3))
        tolerance = max(12, round(max(old_geometry[2],
                                      new_geometry[2]) / 64.0))
        self.assertTrue(any(abs(value) > 12 for value in delta))
        self.assertTrue(all(abs(value) <= tolerance for value in delta))

        board = chess.Board()
        old_roi = old_frame[
            old_geometry[1]:old_geometry[1] + old_geometry[2],
            old_geometry[0]:old_geometry[0] + old_geometry[2]]
        tracker = LegalRoiTracker(
            board, extract_roi(old_roi), old_geometry, False)
        fake, events = mock_player(board.copy(stack=True))
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.__dict__.update(fake.__dict__)
        player._board = board.copy(stack=True)
        player._board_push = lambda move: (player.board.push(move), True)[1]
        player.realtime_profile = DEFAULT_PROFILE
        player.engine_mode = "native"
        player.stockfish = None
        player._match_generation = 1
        player._board_lock = None
        player.flipped = False
        player.geom = BoardGeometry(*old_geometry[:3])

        class LocalRecordedBroker:
            def __init__(self):
                self.full_seq = 0
                self.roi_seq = 0
                self.full_reads = 0
                self.realtime = False
                self.target_capture_hz = 0
                self.use_dxcam = False
                self.roi = new_frame[
                    new_geometry[1]:new_geometry[1] + new_geometry[2],
                    new_geometry[0]:new_geometry[0] + new_geometry[2]]
                self.base_ns = time.perf_counter_ns() - 1_000_000_000

            def latest(self):
                return None

            def request_full_frame(self):
                return None

            def wait_full_after(self, sequence, timeout=0.25):
                self.full_seq = max(self.full_seq, int(sequence)) + 1
                self.full_reads += 1
                return SimpleNamespace(
                    capture_seq=self.full_seq, frame=new_frame,
                    age=lambda: 0.001)

            def wait_after(self, sequence, timeout=0.03):
                self.roi_seq = max(self.roi_seq, int(sequence)) + 1
                return SimpleNamespace(
                    capture_seq=self.roi_seq, roi=self.roi,
                    geometry_version=new_geometry[:3],
                    capture_started_ns=(self.base_ns +
                                        self.roi_seq * 100_000_000),
                    content_rev=self.roi_seq,
                    capture_ms=1.0, age=lambda: 0.001)

        class FakeInput:
            def __init__(self):
                self.clicks = []

            def window_identity(self):
                return ("local-fake-window",)

            def click(self, x, y):
                self.clicks.append((int(x), int(y)))

            def drag(self, source, destination):
                raise AssertionError("drag input was not requested")

        broker = LocalRecordedBroker()
        player._ensure_broker = lambda: broker
        player.stop_event.wait = lambda timeout=None: False
        fake_input = FakeInput()
        controller = RealtimeController(player, input_backend=fake_input)
        controller.tracker = tracker
        controller.board_hwnd = 424242
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._refresh_coordinates())
        controller._park_cursor_for_vision = lambda *args, **kwargs: True
        controller.can_click = lambda *args, **kwargs: True
        controller._check_source_selected = lambda *args, **kwargs: (
            "selected", None)
        controller._selection_position_unchanged = lambda *args, **kwargs: True

        move = chess.Move.from_uci("e2e4")
        revision = tracker.revision
        controller.pending = {
            "move": move, "revision": revision,
            "fen": player.board.fen(), "gen": player._match_generation,
        }
        source = controller.coordinates[move.from_square]
        destination = controller.coordinates[move.to_square]
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            with self.assertRaisesRegex(OSError, "preinput-geometry-pending"):
                controller._send_move_input_impl(
                    "clicks", source, destination, move, revision)
            self.assertEqual(fake_input.clicks, [])
            for _ in range(4):
                self.assertTrue(controller._geometry_recovery_step(
                    "input-error:OSError:preinput-geometry-pending", revision))
                if controller._geometry_recovery_started_at is None:
                    break
            self.assertIsNone(
                controller._geometry_recovery_started_at,
                msg=(f"geometry={controller.geometry()} "
                     f"tracker={controller.tracker.geometry} "
                     f"status={controller._geom_follow_status} "
                     f"proof={controller._geometry_proof_reason} "
                     f"events={events}"))
            self.assertFalse(controller._geometry_rebase_pending)
            self.assertEqual(controller.tracker.geometry, new_geometry)
            self.assertTrue(any("GEOMETRY_RECOVERY complete" in event
                                for event in events))
            self.assertEqual(fake_input.clicks, [])
            source = controller.coordinates[move.from_square]
            destination = controller.coordinates[move.to_square]
            controller._send_move_input_impl(
                "clicks", source, destination, move, revision)

        self.assertEqual(fake_input.clicks, [source, destination])
        self.assertEqual(broker.full_reads, 7)

    def test_underscore_preinput_geometry_keeps_recovering_safely(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, events = mock_player(board.copy(stack=True))
        player.stop_event = threading.Event()
        player._stop_unproven_position = lambda stage, detail: events.append(
            (stage, detail))
        controller = make_controller(player, tracker)
        controller._geometry_follow = lambda: setattr(
            controller, "_geom_follow_status", "pending")
        controller._geometry_proof_reason = "still-pending"
        controller._geometry_rebase_pending = False
        controller._geometry_recovery_started_at = (
            time.monotonic() - RealtimeController._GEOMETRY_RECOVERY_TIMEOUT_S - 1.0)
        controller._heal_light = lambda: self.fail(
            "geometry recovery must not fall through to generic recovery")

        self.assertTrue(RealtimeController._is_geometry_recovery_reason(
            "input-error:OSError:preinput_geometry"))
        self.assertTrue(controller._recover_or_give_up(
            "input-error:OSError:preinput_geometry"))
        self.assertTrue(any("session remains alive, input blocked" in item
                            for item in events if isinstance(item, str)))
        self.assertFalse(player.stop_event.is_set())
        self.assertEqual(controller._geometry_recovery_attempts, 0)

    def test_stockfish_backend_tag_does_not_claim_v15_model(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player._think_engine = None
        player.model_path = "models/v15_100m_a01.pt"
        self.assertEqual(player._engine_tag(), "Stockfish CPU")


class TestOccupancyFallback(unittest.TestCase):
    def test_identity_distorted_but_occupancy_unique(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = distorted_e4_features(after)
        move = chess.Move.from_uci("e2e4")
        entry = next(t for t in tracker.transitions if t.move == move)
        self.assertFalse(tracker.transition_mask_matches(entry, features))
        self.assertFalse(tracker.piece_identity_matches("P", features.pixels[chess.E4]))
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        found = controller._occupancy_only_entry(features, move)
        self.assertIsNotNone(found)
        self.assertEqual(found.move, move)

    def test_occupancy_tier_confirms_after_three_votes(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = distorted_e4_features(after)
        move = chess.Move.from_uci("e2e4")
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        state = {"fast_ok": True, "fast_votes": 0, "prev_textures": None,
                 "first_src_ns": None, "first_dst_ns": None}
        kind, transition = None, None
        for seq in range(11, 15):
            kind, transition = controller._verify_step(
                features, move, seq, time.perf_counter_ns(), GEOMETRY, state)
            if transition is not None:
                break
        self.assertIsNotNone(transition)
        self.assertEqual(transition.move, move)
        self.assertIn(kind, ("occupancy", "fast-single", "fast"))
        state2 = {"fast_ok": False, "fast_votes": 0, "prev_textures": None,
                  "first_src_ns": None, "first_dst_ns": None}
        entry = controller._occupancy_only_entry(features, move)
        self.assertIsNotNone(entry)
        occ_kind, occ_transition = None, None
        for seq in range(21, 26):
            hit = controller._occupancy_verify_step(
                features, move, state2, False)
            if hit is not None:
                occ_kind, occ_transition = hit
                break
        self.assertIsNotNone(occ_transition)
        self.assertEqual(occ_kind, "occupancy")

    def test_occupancy_rejects_ambiguous_occupancy(self):
        board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        features = extract_roi(render(board))
        self.assertIsNone(controller._occupancy_only_entry(
            features, chess.Move.from_uci("e1g1")))


class TestGateRecovery(unittest.TestCase):
    def test_input_move_guard_tracks_ai_side_and_board_turn(self):
        board = chess.Board()
        white_player, _ = mock_player(board.copy(stack=True))
        white_player.side = "white"
        white_controller = make_controller(
            white_player, make_tracker(board.copy(stack=True)))
        self.assertTrue(white_controller._input_move_is_current(
            chess.Move.from_uci("e2e4"), white_controller.tracker.revision))

        black_player, _ = mock_player(board.copy(stack=True))
        black_player.side = "black"
        clicks = []
        black_controller = make_controller(
            black_player, make_tracker(board.copy(stack=True)))
        black_controller.input.click = lambda *xy: clicks.append(tuple(xy))
        legal_white_move = chess.Move.from_uci("e2e4")
        revision = black_controller.tracker.revision
        with self.assertRaisesRegex(OSError, "preinput_wrong_side"):
            black_controller._send_move_input_impl(
                "clicks", (1, 1), (2, 2), legal_white_move, revision)
        self.assertFalse(black_controller.ai_turn())
        self.assertIs(black_player.board.turn, chess.WHITE)
        self.assertNotIn(chess.Move.from_uci("e7e5"), black_player.board.legal_moves)
        black_player.side = "white"
        illegal_move = chess.Move.from_uci("e7e5")
        with self.assertRaisesRegex(OSError, "preinput_guard"):
            black_controller._send_move_input_impl(
                "clicks", (1, 1), (2, 2), illegal_move, revision)
        self.assertEqual(clicks, [])
        self.assertEqual(black_player.board.fen(), chess.Board().fen())

        after_opponent = chess.Board()
        after_opponent.push_uci("c2c4")
        black_player.board = after_opponent.copy(stack=True)
        black_player.side = "black"
        black_controller.tracker = make_tracker(after_opponent.copy(stack=True))
        black_move = chess.Move.from_uci("e7e5")
        self.assertEqual(black_player.board.fen(),
                         "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        self.assertIs(black_player.board.turn, chess.BLACK)
        self.assertIn(black_move, black_player.board.legal_moves)
        black_controller.pending = {
            "move": black_move,
            "revision": black_controller.tracker.revision,
            "fen": black_player.board.fen(),
            "gen": None,
        }
        self.assertTrue(black_controller.ai_turn())
        self.assertFalse(black_controller._input_move_is_current(
            chess.Move.from_uci("e7e6"), black_controller.tracker.revision))
        self.assertEqual(black_controller._last_execute_block,
                         "preinput_pending_move_mismatch")
        self.assertTrue(black_controller._input_move_is_current(
            black_move, black_controller.tracker.revision))

    def test_preinput_gate_blocks_when_close_geometry_cannot_refresh_coordinates(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        tracker.geometry = (10, 10, 384, False)
        controller = make_controller(player, tracker)
        controller.geometry = lambda: (11, 10, 384, False)
        controller._refresh_coordinates = lambda: False
        ok, skip, reason = controller._preinput_gate(
            chess.Move.from_uci("e2e4"), tracker.revision, board.fen())
        self.assertFalse(ok)
        self.assertFalse(skip)
        self.assertEqual(reason, "preinput_geometry_coordinates_unavailable")

    def test_geometry_rebase_refreshes_same_position_without_revision_change(self):
        board = chess.Board()
        for uci in "e2e4 e7e5 g1f3".split():
            board.push_uci(uci)
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(413, 138, 384)
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = True
        controller._geometry_recovery_started_at = time.monotonic() - 2.0
        controller._geometry_recovery_attempts = 7
        controller._geometry_recovery_last_log_at = time.monotonic() - 1.0
        frames = iter((1, 2, 3))
        base_ns = time.perf_counter_ns()

        def fake_fresh(timeout=0.2):
            seq = next(frames)
            return SimpleNamespace(
                roi=render(board), capture_seq=seq,
                geometry_version=(413, 138, 384),
                capture_started_ns=base_ns + seq * 100_000_000,
                age=lambda: 0.001)

        controller.fresh = fake_fresh
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._reconcile_geometry_position())
        self.assertEqual(controller.tracker.board.fen(), board.fen())
        self.assertEqual(controller.tracker.revision, tracker.revision)
        self.assertEqual(controller.tracker.geometry, (413, 138, 384, False))
        self.assertFalse(controller._geometry_rebase_pending)
        self.assertIsNone(controller._geometry_recovery_started_at)
        self.assertEqual(controller._geometry_recovery_attempts, 0)

    def test_stable_geometry_recovery_requires_screen_position_proof(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(0, 0, 384)
        player._match_generation = 5
        player.stop_event = SimpleNamespace(wait=lambda timeout: False)
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._geometry_follow = lambda: setattr(
            controller, "_geom_follow_status", "stable")
        controller._geometry_rebase_pending = False
        install_fresh_frames(controller, board)
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._geometry_recovery_step(
                "click-blocked:geometry-changed", tracker.revision))
        self.assertEqual(controller._geometry_proof_reason,
                         "position-and-orientation-proven")
        self.assertIsNone(controller._geometry_recovery_started_at)
        self.assertEqual(controller._geometry_recovery_attempts, 0)

    def test_stable_geometry_with_unmatched_board_keeps_input_paused(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        player._match_generation = 5
        player.stop_event = SimpleNamespace(wait=lambda timeout: False)
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._geometry_follow = lambda: setattr(
            controller, "_geom_follow_status", "stable")
        controller._geometry_rebase_pending = False
        clicks = []
        controller.input.click = lambda *xy: clicks.append(tuple(xy))
        install_fresh_frames(controller, chess.Board(None))
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._geometry_recovery_step(
                "click-blocked:geometry-changed", tracker.revision))
        self.assertIn("no-unique-stable-position", controller._geometry_proof_reason)
        self.assertIsNotNone(controller._geometry_recovery_started_at)
        self.assertEqual(clicks, [])

    def test_reconcile_rejects_reused_frame_sequence(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.geometry = lambda: tracker.geometry
        controller._geometry_recovery_started_at = time.monotonic() - 1.0
        install_fresh_frames(controller, board, repeat_sequence=True)
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertFalse(controller._reconcile_geometry_position())
        self.assertEqual(controller._geometry_proof_reason,
                         "position-or-orientation-did-not-stabilize")

    def test_reconcile_rejects_geometry_change_during_position_proof(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        current_geometry = [GEOMETRY]
        controller.geometry = lambda: current_geometry[0]
        base_ns = time.perf_counter_ns() - 200_000_000
        state = {"n": 0}

        def fake_fresh(timeout=0.2):
            state["n"] += 1
            if state["n"] == 1:
                current_geometry[0] = (12, 7, 384, False)
                player.geom = BoardGeometry(12, 7, 384)
            index = state["n"]
            return SimpleNamespace(
                roi=render(board), capture_seq=index,
                geometry_version=GEOMETRY[:3],
                capture_started_ns=base_ns + index * 100_000_000,
                age=lambda: 0.001)

        controller.fresh = fake_fresh
        refreshed = []
        controller._refresh_coordinates = lambda: refreshed.append(True) or True
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertFalse(controller._reconcile_geometry_position())
        self.assertEqual(controller._geometry_proof_reason,
                         "position-or-geometry-lineage-changed")
        self.assertEqual(refreshed, [])

    def test_reconcile_aborts_when_revision_or_generation_changes(self):
        for changed_field in ("revision", "generation"):
            with self.subTest(changed_field=changed_field):
                board = chess.Board()
                tracker = make_tracker(board)
                player, _ = mock_player(board.copy(stack=True))
                player._match_generation = 4
                controller = make_controller(player, tracker)
                controller._geometry_recovery_started_at = (
                    time.monotonic() - 1.0)
                base_ns = time.perf_counter_ns() - 200_000_000
                state = {"n": 0}

                def fake_fresh(timeout=0.2):
                    state["n"] += 1
                    if state["n"] == 1:
                        if changed_field == "revision":
                            tracker.revision += 1
                        else:
                            player._match_generation += 1
                    index = state["n"]
                    return SimpleNamespace(
                        roi=render(board), capture_seq=index,
                        geometry_version=GEOMETRY[:3],
                        capture_started_ns=base_ns + index * 100_000_000,
                        age=lambda: 0.001)

                controller.fresh = fake_fresh
                with patch("screen_autoplay.hwnd_at_point",
                           return_value=424242):
                    self.assertFalse(
                        controller._reconcile_geometry_position())
                self.assertEqual(controller._geometry_proof_reason,
                                 "position-or-geometry-lineage-changed")
                self.assertEqual(state["n"], 1)

    def test_geometry_rebase_commits_unique_legal_transition(self):
        board = chess.Board()
        for uci in "e2e4 e7e5 g1f3 b8c6".split():
            board.push_uci(uci)
        tracker = make_tracker(board)
        after = board.copy(stack=True)
        move = chess.Move.from_uci("f1b5")
        after.push(move)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(413, 138, 384)
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = True
        frames = iter((1, 2, 3))
        base_ns = time.perf_counter_ns()
        committed = {}
        clicks = []
        controller.input = SimpleNamespace(
            click=lambda *xy: clicks.append(tuple(xy)))
        controller._last_input_stage = "DESTINATION_SENT"
        controller._input_action_sent = True

        def fake_fresh(timeout=0.2):
            seq = next(frames)
            return SimpleNamespace(
                roi=render(after), capture_seq=seq,
                geometry_version=(413, 138, 384),
                capture_started_ns=base_ns + seq * 100_000_000,
                age=lambda: 0.001)

        def fake_commit(entry, features, own=False, prepared_tracker=None):
            committed["move"] = entry.move
            committed["own"] = own
            player.board.push(entry.move)
            prepared_tracker.revision = tracker.revision + 1
            controller.tracker = prepared_tracker
            return True

        controller.fresh = fake_fresh
        controller.commit = fake_commit
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._reconcile_geometry_position())
        self.assertEqual(committed["move"], move)
        self.assertTrue(committed["own"])
        self.assertEqual(player.board.fen(), after.fen())
        self.assertEqual(controller.tracker.board.fen(), after.fen())
        self.assertFalse(controller._geometry_rebase_pending)
        self.assertEqual(clicks, [])
        self.assertEqual(controller._last_input_stage, "DESTINATION_SENT")

    def test_geometry_follow_fast_refines_close_stable_detector_shift(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        tracker.geometry = (732, 310, 1016, False)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(732, 310, 1016)
        player._ensure_control_window = lambda force=False: True
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = False
        frame = np.zeros((32, 32, 3), np.uint8)
        detections = iter([(723, 298, 1024)] * 18)
        broker_state = {"seq": 0}

        class FakeBroker:
            def latest(self):
                return None

            def request_full_frame(self):
                return None

            def wait_full_after(self, seq, timeout=0.25):
                broker_state["seq"] += 20
                return SimpleNamespace(
                    capture_seq=broker_state["seq"], frame=frame,
                    age=lambda: 0.001)

        class FakeDetector:
            min_size = 260
            max_size = 1600

            def find(self, image):
                left, top, size = next(detections)
                return SimpleNamespace(left=left, top=top, size=size)

        controller.broker = FakeBroker()
        saved_hwnd = rt.hwnd_at_point
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved_hwnd)
        with patch("screen_autoplay.ScreenBoardDetector", FakeDetector):
            for _ in range(5):
                controller._geometry_follow()
            self.assertEqual(controller._geom_follow_status, "pending")
            self.assertEqual((player.geom.left, player.geom.top,
                              player.geom.size), (732, 310, 1016))
            controller._geometry_follow()
            self.assertEqual(controller._geom_follow_status, "stable")
            self.assertEqual((player.geom.left, player.geom.top,
                              player.geom.size), (723, 298, 1024))
            self.assertFalse(controller._geometry_rebase_pending)
            self.assertEqual(tracker.geometry, (723, 298, 1024, False))
            self.assertEqual(controller.coordinates[chess.E2], (1299, 1130))
            for _ in range(6):
                controller._geometry_follow()
        self.assertEqual(controller._geom_follow_status, "stable")
        self.assertEqual(player.geom.top, 298)

    def test_geometry_recovery_reuses_new_coordinates_and_sends_one_move(self):
        import screen_autoplay as rt
        board = chess.Board()
        for uci in "e2e4 e7e5 g1f3 b8c6".split():
            board.push_uci(uci)
        tracker = make_tracker(board)
        tracker.geometry = (696, 228, 1088, False)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(696, 228, 1088)
        player._ensure_control_window = lambda force=False: True
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = False
        clicks = []
        controller.input = SimpleNamespace(
            click=lambda x, y: clicks.append((int(x), int(y))))
        controller._park_cursor_for_vision = lambda *args, **kwargs: True
        controller.can_click = lambda *args, **kwargs: True
        controller._check_source_selected = lambda *args, **kwargs: (
            "selected", None)
        controller._selection_position_unchanged = lambda *args, **kwargs: True
        player.stop_event.wait = lambda timeout=None: False
        frame = np.zeros((1600, 2560, 3), np.uint8)
        detections = iter([(214, 67, 344)] * 7)
        broker_state = {"seq": 0}

        class FakeBroker:
            def latest(self):
                return None

            def request_full_frame(self):
                return None

            def wait_full_after(self, seq, timeout=0.25):
                broker_state["seq"] += 20
                return SimpleNamespace(
                    capture_seq=broker_state["seq"], frame=frame,
                    age=lambda: 0.001)

        class FakeDetector:
            min_size = 260
            max_size = 1600

            def find(self, image):
                left, top, size = next(detections)
                return SimpleNamespace(left=left, top=top, size=size)

        controller.broker = FakeBroker()
        fresh_seq = {"n": 0}
        base_ns = time.perf_counter_ns()

        def fake_fresh(timeout=0.2):
            fresh_seq["n"] += 1
            seq = fresh_seq["n"]
            return SimpleNamespace(
                roi=render(board), capture_seq=seq,
                geometry_version=(685, 214, 1101),
                capture_started_ns=base_ns + seq * 100_000_000,
                age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved_hwnd = rt.hwnd_at_point
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved_hwnd)
        move = chess.Move.from_uci("f1b5")
        revision = tracker.revision
        controller.pending = {"move": move, "revision": revision,
                              "fen": player.board.fen(), "gen": None}
        source = controller.coordinates[move.from_square]
        destination = controller.coordinates[move.to_square]
        with patch("screen_autoplay.ScreenBoardDetector", FakeDetector):
            with self.assertRaisesRegex(OSError, "preinput-geometry-pending"):
                controller._send_move_input_impl(
                    "clicks", source, destination, move, revision)
            self.assertEqual(clicks, [])
            for _ in range(12):
                self.assertTrue(controller._geometry_recovery_step(
                    "input-error:OSError:preinput-geometry-pending", revision))
                if not controller._geometry_rebase_pending and \
                        controller._geometry_recovery_started_at is None:
                    break
            self.assertFalse(controller._geometry_rebase_pending)
            self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                             (685, 214, 1101))
            self.assertEqual(clicks, [])
            source = controller.coordinates[move.from_square]
            destination = controller.coordinates[move.to_square]
            controller._send_move_input_impl(
                "clicks", source, destination, move, revision)
        self.assertEqual(clicks, [source, destination])

    def test_geometry_reconcile_updates_orientation_only_after_position_proof(self):
        board = chess.Board()
        for uci in "e2e4 e7e5 g1f3 b8c6".split():
            board.push_uci(uci)
        tracker = make_tracker(board, flipped=False)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(413, 138, 384)
        controller = make_controller(player, tracker)
        controller._geometry_rebase_pending = True
        frames = iter((1, 2, 3))
        base_ns = time.perf_counter_ns()

        def fake_fresh(timeout=0.2):
            seq = next(frames)
            return SimpleNamespace(
                roi=render(board, flipped=True), capture_seq=seq,
                geometry_version=(413, 138, 384),
                capture_started_ns=base_ns + seq * 100_000_000,
                age=lambda: 0.001)

        controller.fresh = fake_fresh
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._reconcile_geometry_position())
        self.assertTrue(player.flipped)
        self.assertTrue(controller.tracker.flipped)
        self.assertEqual(controller.tracker.geometry,
                         (413, 138, 384, True))
        self.assertEqual(controller._geometry_proof_reason,
                         "position-and-orientation-proven")

    def test_orientation_tracker_rebuild_failure_restores_coordinates_and_holds_input(self):
        board = chess.Board()
        for uci in "e2e4 e7e5 g1f3 b8c6".split():
            board.push_uci(uci)
        tracker = make_tracker(board, flipped=False)
        tracker.geometry = (413, 138, 384, False)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(413, 138, 384)
        controller = make_controller(player, tracker)
        with patch("screen_autoplay.hwnd_at_point", return_value=424242):
            self.assertTrue(controller._refresh_coordinates())
        original_coordinates = dict(controller.coordinates)
        controller._geometry_rebase_pending = True
        frames = iter((1, 2, 3))
        base_ns = time.perf_counter_ns() - 200_000_000

        def fake_fresh(timeout=0.2):
            seq = next(frames)
            return SimpleNamespace(
                roi=render(board, flipped=True), capture_seq=seq,
                geometry_version=(413, 138, 384),
                capture_started_ns=base_ns + seq * 100_000_000,
                age=lambda: 0.001)

        controller.fresh = fake_fresh
        clicks = []
        controller.input.click = lambda *xy: clicks.append(tuple(xy))
        with patch("screen_autoplay.hwnd_at_point", return_value=424242), \
                patch("screen_autoplay.LegalRoiTracker",
                      side_effect=RuntimeError("tracker-rebuild-failed")):
            self.assertFalse(controller._reconcile_geometry_position())
        self.assertFalse(player.flipped)
        self.assertEqual(controller.coordinates, original_coordinates)
        self.assertTrue(controller._geometry_coordinates_pending)
        self.assertTrue(controller._geometry_rebase_pending)
        self.assertEqual(controller._geometry_proof_reason,
                         "tracker-rebuild-failed")
        self.assertEqual(clicks, [])

    def test_geometry_recovery_deadline_restarts_without_stopping(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        self.assertTrue(controller._is_geometry_recovery_reason(
            "click-blocked:geometry-changed"))
        controller._geometry_rebase_pending = True
        controller._geometry_recovery_started_at = (
            time.monotonic() - controller._GEOMETRY_RECOVERY_TIMEOUT_S - 1.0)

        def unavailable_geometry():
            controller._geom_follow_status = "detector-no-board"
            controller._geometry_proof_reason = "board-boundaries-not-detected"
            return False

        controller._geometry_follow = unavailable_geometry
        controller._reconcile_geometry_position = lambda: False
        self.assertTrue(controller._geometry_recovery_step(
            "input-error:OSError:preinput-geometry-rebase-unproven", 4))
        self.assertFalse(player.stop_event.is_set())
        self.assertFalse(player._screen_state_verified)
        self.assertEqual(controller._geometry_recovery_attempts, 0)
        self.assertTrue(any("session remains alive, input blocked" in event
                            for event in events))

    def test_executed_but_unconfirmed_move_adopted_without_reclick(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = extract_roi(render(after))
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, tracker)
        revision = tracker.revision
        fen = player.board.fen()
        move = chess.Move.from_uci("e2e4")
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(after), capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        ok, skip, reason = controller._preinput_gate(move, revision, fen)
        self.assertIn(reason, ("preinput_screen_moved", "late-landed"))
        if reason == "preinput_screen_moved":
            self.assertFalse(ok)
            self.assertFalse(skip)
            self.assertEqual(player.board.fen(), after.fen())
        else:
            self.assertTrue(ok)
            self.assertTrue(skip)

    def test_logged_qxh5_frame_is_not_adopted_as_the_tracked_position(self):
        moves = "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 e7e5 d4b5 d7d6 c2c4 g8f6 b5c3 c8e6 f1d3 f8e7 c3d5 e6d5 e4d5 c6d4 e1g1 e8g8 c1e3 d8b6 b2b3 f8c8 b1c3 c8e8 f2f4 e5f4 f1f4 f6h5 d3h7 g8h7".split()
        board = chess.Board()
        for uci in moves:
            board.push_uci(uci)
        pending = chess.Move.from_uci("d1h5")
        self.assertIn(pending, board.legal_moves)
        player, _ = mock_player(board.copy(stack=True))
        player.geom = BoardGeometry(0, 0, 1024)
        player.sampler = ScreenSampler(player.geom, False)
        player._grid_boxes = lambda shape: ScreenAutoPlayer._grid_boxes(player, shape)
        player._overlay_paint_mask = lambda arr: ScreenAutoPlayer._overlay_paint_mask(player, arr)
        player._frame_memo_key = lambda *args, **kwargs: None
        player._screen_occupancy_sets = lambda frame: ScreenAutoPlayer._screen_occupancy_sets(player, frame)
        player._best_occupancy_score = lambda candidate, frame: ScreenAutoPlayer._best_occupancy_score(player, candidate, frame)
        player._occupancy_board_score = ScreenAutoPlayer._occupancy_board_score
        clicks = []
        player.input = SimpleNamespace(click=lambda *args: clicks.append(args))
        asset = Path(__file__).parent.parent / "logs/autoplay/input_debug/input_20261122_174146_hold.png"
        if not asset.is_file():
            self.skipTest("ASSET_REQUIRED: logs/autoplay/input_debug/input_20261122_174146_hold.png")
        frame = cv2.imread(str(asset))
        self.assertIsNotNone(frame)
        status, _, _ = ScreenAutoPlayer._reconcile_expected_by_occupancy(
            player, pending, frame)
        self.assertNotIn(status, ("expected", "expected+opponent"))
        sequence, evidence = ScreenAutoPlayer._rank_untracked_screen_sequence(
            player, frame)
        self.assertIsNone(sequence)
        self.assertNotEqual(evidence.get("reason"), "exact-live-occupancy")
        self.assertEqual(player.board.fen(), board.fen())
        self.assertEqual(clicks, [])

    def test_recovery_watch_timeout_keeps_session_alive_and_input_blocked(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, events = mock_player(board.copy(stack=True))
        stopped = {}

        def stop_unproven(stage, reason):
            stopped["stage"] = stage
            stopped["reason"] = reason
            player.log("[resume] MANUAL POSITION CONFIRMATION REQUIRED")
            player.stop_event.set()

        player._stop_unproven_position = stop_unproven
        controller = make_controller(player, tracker)
        with patch("screen_autoplay.time.monotonic", side_effect=(0.0, 61.0)):
            result = controller._recovering_wait("own_transition_not_seen")
        self.assertTrue(result)
        self.assertFalse(player.stop_event.is_set())
        self.assertFalse(player._screen_state_verified)
        self.assertFalse(stopped)
        self.assertTrue(any("keeping session alive" in event
                            for event in events))

    def test_manual_position_stop_invalidates_screen_proof_and_keeps_reason(self):
        events = []
        player = SimpleNamespace(
            _screen_state_verified=True,
            _trusted_legal_lineage=True,
            _turn_uncertain=False,
            request_stop=lambda reason: events.append(reason),
            log=lambda message: events.append(message),
            _set_state=lambda state: events.append(state),
        )
        ScreenAutoPlayer._stop_unproven_position(
            player, "startup", "startup-proof-timeout")
        self.assertFalse(player._screen_state_verified)
        self.assertFalse(player._trusted_legal_lineage)
        self.assertTrue(player._turn_uncertain)
        self.assertIn(
            "position-unproven:startup:startup-proof-timeout", events)
        self.assertTrue(any("MANUAL POSITION CONFIRMATION REQUIRED" in event
                            for event in events if isinstance(event, str)))

    def test_distorted_identity_still_readopted_via_occupancy(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = distorted_e4_features(after)
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, tracker)
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            roi = (distorted_e4_features(after).pixels * 255).astype(np.uint8)
            _ = roi
            return SimpleNamespace(roi=render(after), capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        self.assertTrue(controller._legal_readopt(features))
        self.assertEqual(player.board.fen(), after.fen())

    def test_genuine_desync_reports_source_missing(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        other = chess.Board()
        other.push_uci("e2e4")
        other.push_uci("e7e5")
        other.push_uci("g1f3")
        features = extract_roi(render(other))
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, tracker)
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(other), capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        ok, skip, reason = controller._preinput_gate(
            chess.Move.from_uci("e2e4"), tracker.revision, player.board.fen())
        self.assertFalse(ok)
        self.assertIn(reason, ("preinput_source_missing", "preinput_unsettled",
                               "preinput_screen_moved"))
        if reason == "preinput_screen_moved":
            self.assertNotEqual(player.board.fen(), chess.STARTING_FEN)


class TestEndToEndDistortedConfirm(unittest.TestCase):
    def test_execute_confirms_e2e4_when_identity_distorted(self):
        import screen_autoplay as rt
        board = chess.Board()
        after = chess.Board()
        after.push_uci("e2e4")
        plain = render(board)
        distorted = render(after).copy()
        distorted[192:240, 192:240] = plain[48:96, 192:240]
        move = chess.Move.from_uci("e2e4")
        player, events = mock_player(chess.Board())
        engine = object()
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        controller = make_controller(player, make_tracker(board))
        controller.search = SimpleNamespace(
            engine=engine, choose=lambda *args, **kwargs: (
                move, {"depth": 8}))
        clicks = []
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",),
            click=lambda x, y: clicks.append((x, y)),
            drag=lambda src, dst: clicks.append((src, dst)))
        controller.turn_detected_ns = time.perf_counter_ns()
        controller._no_effect_streak = 0
        controller._no_effect_rev = None
        controller._force_drag = False
        controller._force_drag_rev = None
        calls = {"n": 0}

        def fake_fresh(timeout=0.2):
            calls["n"] += 1
            roi = plain if calls["n"] <= 2 else distorted
            return SimpleNamespace(roi=roi, capture_seq=calls["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=calls["n"],
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        self.assertTrue(controller.execute())
        self.assertEqual(player.board.fen(), after.fen())
        self.assertEqual(len(clicks), 1)
        self.assertIn((controller._last_verify_info or {}).get("tier"),
                      ("occupancy", "fast-single", "fast"))
        self.assertFalse(any("STALL_RESOLVED" in m for m in events))


class TestFreshnessContract(unittest.TestCase):
    def test_wait_after_timeout_returns_none(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: None, stop)
        self.assertIsNone(broker.wait_after(0, 0.05))
        frame = np.full((8, 8, 3), 7, np.uint8)
        broker._publish(frame, frame.copy(), (0, 0), (0, 0, 8), 1)
        self.assertIsNone(broker.wait_after(1, 0.05))
        stop.set()

    def test_fresh_never_returns_stale_frame(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: None, stop)
        frame = np.full((384, 384, 3), 60, np.uint8)
        broker._publish(frame, frame.copy(), (0, 0), (0, 0, 384), 1)
        board = chess.Board()
        player, _ = mock_player(board)
        tracker = make_tracker(board)
        controller = make_controller(player, tracker)
        controller.broker = broker
        controller.profile = PROFILES["60 Hz Stable"]
        snap = controller.fresh(0.2)
        self.assertIsNotNone(snap)
        broker._publish(frame, frame.copy(), (0, 0), (0, 0, 384), 2)
        time.sleep(0.12)
        self.assertIsNone(controller.fresh(0.05))
        stop.set()

    def test_geometry_mismatch_rejected(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(board)
        player.geom = SimpleNamespace(left=5, top=0, size=384)
        controller = make_controller(player, tracker)
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        self.assertFalse(controller.can_click([]))
        self.assertEqual(controller._last_window_block, "geometry-changed")

    def test_black_capture_is_discarded_until_visible_frame_arrives(self):
        stop = threading.Event()
        frames = [np.zeros((24, 24, 3), np.uint8),
                  np.full((24, 24, 3), 80, np.uint8)]

        def grab_full():
            frame = frames.pop(0)
            if not frames:
                stop.set()
            return frame

        broker = FrameBroker(grab_full, lambda box: None,
                             lambda: (None, None, None), stop)
        broker._loop()
        snap = broker.latest()
        self.assertIsNotNone(snap)
        self.assertEqual(snap.capture_seq, 1)
        self.assertTrue(np.all(snap.frame == 80))
        self.assertEqual(broker._capture_issue, "")

    def test_black_live_board_fixture_is_not_discarded(self):
        image = cv2.imread(str(
            Path(__file__).parent / "fixtures" /
            "roblox_live_board_capture_padding.png"))
        self.assertIsNotNone(image)
        self.assertFalse(FrameBroker._is_blank_capture(image))

    def test_capture_rejects_stale_last_snapshot(self):
        from screen_autoplay import ScreenAutoPlayer
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.metrics = {"capture_ms": 0.0, "captures": 0}
        player._capture_seq = 1
        player._ensure_broker = lambda: SimpleNamespace(
            latest=lambda: SimpleNamespace(
                frame=np.full((8, 8, 3), 60, np.uint8),
                capture_seq=2, age=lambda: 0.6),
            _capture_issue="", _last_error="")
        player._note_broker_stats = lambda: None
        with self.assertRaisesRegex(RuntimeError, "stale-frame"):
            player._capture()

    def test_recovery_defers_while_capture_reports_black_screen(self):
        board = chess.Board()
        tracker = make_tracker(board)
        player, events = mock_player(board.copy(stack=True))
        controller = make_controller(player, tracker)
        controller.recoveries = 0
        controller.broker = SimpleNamespace(
            latest=lambda: SimpleNamespace(roi=render(board), age=lambda: 0.01),
            _capture_issue="black-frame:mss-full")
        player._set_state = lambda state: events.append(f"state:{state}")
        player._check_game_end = lambda **kwargs: self.fail(
            "recovery must wait for a valid capture")
        player._resync_or_halt = lambda reason: self.fail(
            "recovery must not reconstruct from a black capture")
        self.assertFalse(controller.recover("opponent-unrecognized-transition"))
        self.assertFalse(any(event == "state:RESYNC" for event in events))
        self.assertTrue(any("recovery deferred" in event for event in events))


class TestStallHonesty(unittest.TestCase):
    def test_search_does_not_emit_progress(self):
        board = chess.Board()
        tracker = make_tracker(board)
        engine = object()
        player, events = mock_player(chess.Board())
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        search_calls = {"n": 0}

        def choose(*args, **kwargs):
            search_calls["n"] += 1
            return chess.Move.from_uci("e2e4"), {"depth": 8}

        controller = make_controller(player, tracker)
        controller.search = SimpleNamespace(engine=engine, choose=choose)
        labels = []
        controller._mark_progress = lambda label="": labels.append(label)
        # This test covers search/STALL bookkeeping, not HWND capture. Feed
        # the normal blocked-input verdict at the capture gate.
        controller._preinput_gate = lambda *args: (False, False, "click-blocked:covered")
        self.assertFalse(controller.execute())
        self.assertEqual(search_calls["n"], 1)
        self.assertNotIn("search-start", labels)
        self.assertNotIn("search-done", labels)
        self.assertTrue(str(controller._last_execute_block).startswith("click-blocked:"))
        self.assertIsNotNone(controller.pending)
        self.assertFalse(any("STALL_RESOLVED" in m for m in events))

    def test_real_commit_marks_progress(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = extract_roi(render(after))
        transition = next(t for t in tracker.transitions if t.move.uci() == "e2e4")
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, tracker)
        labels = []
        real_mark = controller._mark_progress.__get__(controller, RealtimeController) \
            if hasattr(controller._mark_progress, "__get__") else None
        controller._mark_progress = lambda label="": labels.append(label)
        self.assertTrue(controller.commit(transition, features, own=True))
        self.assertTrue(any(str(l).startswith("commit:") for l in labels))


class TestSyntheticGame(unittest.TestCase):
    MOVES = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
             "e1g1", "f8e7"]

    def observe_confirm(self, tracker, board, first_seq):
        features = extract_roi(render(board, tracker.flipped), tracker.flipped)
        result = None
        first_ns = time.perf_counter_ns() + first_seq * 200_000_000
        for index in range(6):
            captured_ns = first_ns + index * 30_000_000
            result = tracker.observe(features, first_seq + index,
                                     captured_ns, GEOMETRY,
                                     now_ns=captured_ns,
                                     expected=None)
        return result, features

    def test_ten_plies_white(self):
        board = chess.Board()
        tracker = make_tracker(board)
        seq = 1
        for uci in self.MOVES:
            move = chess.Move.from_uci(uci)
            self.assertIn(move, board.legal_moves)
            board.push(move)
            result, features = self.observe_confirm(tracker, board, seq)
            seq += 6
            self.assertIsNotNone(result, uci)
            self.assertEqual(result.move.uci(), uci)
            tracker.adopt(board, features)
            self.assertEqual(tracker.board.fen(), board.fen())

    def test_ten_plies_black_flipped(self):
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(render(board, True), True),
                                  GEOMETRY, True)
        seq = 1
        for uci in self.MOVES:
            move = chess.Move.from_uci(uci)
            board.push(move)
            features = extract_roi(render(board, True), True)
            result = None
            first_ns = time.perf_counter_ns() + seq * 200_000_000
            for index in range(6):
                captured_ns = first_ns + index * 30_000_000
                result = tracker.observe(features, seq + index,
                                         captured_ns, GEOMETRY,
                                         now_ns=captured_ns)
            seq += 6
            self.assertIsNotNone(result, (uci, "flipped"))
            self.assertEqual(result.move.uci(), uci)
            tracker.adopt(board, features)
            self.assertEqual(tracker.board.fen(), board.fen())

    def test_animation_frame_never_confirms_wrong_move(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        mid = ((render(board).astype(np.float32) + render(after).astype(np.float32)) / 2).astype(np.uint8)
        for index in range(1, 5):
            result = tracker.observe(extract_roi(mid), index,
                                     time.perf_counter_ns(), GEOMETRY)
            if result is not None:
                self.assertEqual(result.move.uci(), "e2e4")
        result, features = self.observe_confirm(tracker, after, 10)
        self.assertIsNotNone(result)
        self.assertEqual(result.move.uci(), "e2e4")

    def test_repeated_frame_cannot_confirm(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = extract_roi(render(after))
        for _ in range(6):
            self.assertIsNone(tracker.observe(features, 3,
                                              time.perf_counter_ns(), GEOMETRY))

    def test_transition_waits_for_a_stable_time_span(self):
        board = chess.Board()
        tracker = make_tracker(board)
        after = board.copy(stack=False)
        after.push_uci("e2e4")
        features = extract_roi(render(after))
        start_ns = 1_000_000_000
        result = None
        for seq, offset in enumerate((0, 15, 30, 100), start=1):
            captured_ns = start_ns + offset * 1_000_000
            result = tracker.observe(features, seq, captured_ns, GEOMETRY,
                                     now_ns=captured_ns)
            self.assertIsNone(result)
        captured_ns = start_ns + 140_000_000
        result = tracker.observe(features, 5, captured_ns, GEOMETRY,
                                 now_ns=captured_ns)
        self.assertIsNotNone(result)
        self.assertEqual(result.move.uci(), "e2e4")


class TestCoordinates(unittest.TestCase):
    def test_user_geometry_centers(self):
        geom = BoardGeometry(288, 459, 904)
        self.assertEqual(geom.center(chess.E2, False), (796, 1193))
        self.assertEqual(geom.center(chess.E4, False), (796, 967))
        self.assertEqual(geom.center(chess.E2, True), (683, 628))

    def test_flipped_centers_mirror(self):
        geom = BoardGeometry(288, 459, 904)
        plain = geom.center(chess.E2, False)
        flipped = geom.center(chess.E2, True)
        self.assertLessEqual(abs(plain[0] + flipped[0] - (2 * 288 + 904)), 1)
        self.assertLessEqual(abs(plain[1] + flipped[1] - (2 * 459 + 904)), 1)

    def test_native_click_sets_and_verifies_cursor_before_button_events(self):
        import screen_autoplay as rt
        inp = rt.NativeInput.__new__(rt.NativeInput)
        calls = []
        sent = []

        class _User32:
            position = (0, 0)

            def GetSystemMetrics(self, index):
                return {76: 0, 77: 0, 78: 2560, 79: 1600}[index]

            def SetCursorPos(self, x, y):
                self.position = (int(x), int(y))
                calls.append(self.position)
                return 1

        inp.user32 = _User32()
        inp.cursor_now = lambda: inp.user32.position
        inp.verify_cursor = lambda x, y, tol=3: (
            abs(inp.user32.position[0] - int(x)) <= tol
            and abs(inp.user32.position[1] - int(y)) <= tol)
        inp._send = lambda batch: sent.append(
            [int(event.mi.dwFlags) for event in batch])
        inp.click(796, 967)
        self.assertEqual(calls, [(796, 967)])
        self.assertEqual(sent, [[0xC001, 0xC001, 2], [4]])
        with self.assertRaises(ValueError):
            inp.move_to(-100000, -100000)
        self.assertEqual(calls, [(796, 967)])

    def test_native_click_accepts_five_pixel_cursor_rounding(self):
        import screen_autoplay as rt
        inp = rt.NativeInput.__new__(rt.NativeInput)
        calls = []
        sent = []

        class _User32:
            position = (0, 0)

            def GetSystemMetrics(self, index):
                return {76: 0, 77: 0, 78: 2560, 79: 1600}[index]

            def SetCursorPos(self, x, y):
                self.position = (int(x), int(y) - 5)
                calls.append((int(x), int(y)))
                return 1

        inp.user32 = _User32()
        inp.cursor_now = lambda: inp.user32.position
        inp._send = lambda batch: sent.append(len(batch))
        inp.click(1303, 881)
        self.assertEqual(calls, [(1303, 881)])
        self.assertEqual(sent, [3, 1])


class TestStockfishLive(unittest.TestCase):
    def test_stockfish_returns_legal_move(self):
        import chess.engine as chess_engine
        root = Path(__file__).resolve().parent.parent
        candidates = list((root / "stockfish").glob("stockfish-windows-*.exe"))
        if not candidates:
            self.skipTest("no stockfish binary")
        engine = chess_engine.SimpleEngine.popen_uci(str(candidates[0]))
        try:
            from screen_autoplay import DeadlineSearch
            board = chess.Board()
            search = DeadlineSearch(engine)
            stop = threading.Event()
            profile = PROFILES["60 Hz Stable"]
            deadline = time.perf_counter_ns() + 2_000_000_000
            move, info = search.choose(board, deadline, stop, 200, profile)
            self.assertIsNotNone(move)
            self.assertIn(move, board.legal_moves)
        finally:
            try:
                engine.quit()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
