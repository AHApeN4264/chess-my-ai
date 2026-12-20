import contextlib
import threading
import time
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import chess
import cv2
import numpy as np

from screen_autoplay import BoardGeometry, FrameBroker, FrameSnapshot, RealtimeController, LegalRoiTracker, RoiFeatures, ScreenAutoPlayer, ScreenSampler, extract_roi
from tests import test_realtime_autoplay as fixtures

render = fixtures.render


class TestCaptureFreshness(unittest.TestCase):
    def test_full_frame_wait_cannot_be_satisfied_by_a_newer_roi(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: (None, None, None), stop)
        full = broker._publish(np.zeros((16, 16, 4), np.uint8), None,
                               (0, 0), (0, 0, 8), 1, full_frame=True)
        for revision in range(2, 8):
            broker._publish(np.ones((16, 16, 4), np.uint8), np.ones((8, 8, 3), np.uint8),
                            (0, 0), (0, 0, 8), revision)
        self.assertIs(broker.wait_full_after(0, .01), full)
        self.assertIsNone(broker.wait_full_after(full.capture_seq, .01))
        self.assertGreater(broker.latest().capture_seq, full.capture_seq)

    def test_published_dxgi_buffer_is_independent_of_camera_reuse(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: (None, None, None), stop)
        frame = np.zeros((8, 8, 4), np.uint8)
        stamp = time.perf_counter()
        calls = []

        def latest(with_timestamp=False):
            if calls:
                frame.fill(255)
                stop.set()
                return frame, stamp
            calls.append(True)
            return frame, stamp

        broker._dxcam = SimpleNamespace(get_latest_frame=latest)
        broker._dxcam_region = (0, 0, 8, 8)
        broker._dxcam_pump_loop()
        self.assertEqual(broker._dxcam_seq, 1)
        self.assertFalse(np.any(broker._dxcam_latest[0]))

    def test_buffered_dxgi_repeats_and_stale_timestamps_do_not_advance_sequence(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: (None, None, None), stop)
        frame = np.zeros((8, 8, 4), dtype=np.uint8)
        stamp = time.perf_counter()
        results = iter([(frame, stamp), (frame, stamp), (frame, stamp - 2), (frame, stamp + .000001)])

        def latest(with_timestamp=False):
            result = next(results)
            if result[1] == stamp + .000001:
                stop.set()
            return result

        broker._dxcam = SimpleNamespace(get_latest_frame=latest)
        broker._dxcam_region = (0, 0, 8, 8)
        broker._dxcam_pump_loop()
        self.assertEqual(broker._dxcam_seq, 2)
        self.assertEqual(broker._dxcam_latest[1], round((stamp + .000001) * 1e9))

    def test_old_acquisition_is_stale_even_when_published_now(self):
        stamp = time.perf_counter_ns() - 2_000_000_000
        snap = FrameSnapshot(1, time.monotonic(), None, None, (0, 0), None, 1, stamp)
        self.assertGreaterEqual(snap.age(), 2)

    def test_same_dxgi_sample_is_consumed_once(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: (None, None, None), stop)
        broker._dxcam_ensure = lambda region: True
        broker._dxcam_region = (0, 0, 128, 128)
        broker._dxcam_seq = 1
        broker._dxcam_latest = (np.zeros((128, 128, 4), np.uint8), time.perf_counter_ns())
        box = dict(left=20, top=20, width=64, height=64)
        self.assertIsNotNone(broker._dxcam_grab(box))
        self.assertIsNone(broker._dxcam_grab(box))

    def test_running_camera_changes_frequency_with_profile(self):
        stop = threading.Event()
        broker = FrameBroker(lambda: None, lambda box: None, lambda: (None, None, None), stop)
        broker._dxcam = SimpleNamespace()
        broker._dxcam_region = (0, 0, 128, 128)
        broker._dxcam_pump = SimpleNamespace(is_alive=lambda: True)
        broker._dxcam_active_hz = 165
        broker.target_capture_hz = 60
        restarted = []
        broker._restart_dxcam_locked = lambda region: restarted.append(region)
        self.assertTrue(broker._dxcam_ensure(broker._dxcam_region))
        self.assertEqual(restarted, [(0, 0, 128, 128)])


class TestPromotionInput(unittest.TestCase):
    def test_horizontal_promotion_menu_keeps_queen_at_left(self):
        frame = np.full((1125, 1150, 3), (70, 80, 90), dtype=np.uint8)
        for x in (360, 496, 632, 768):
            cv2.circle(frame, (x, 562), 62, (175, 175, 175), -1)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(20, 15, 1088)
        player._capture_to_input_xy = lambda x, y: (int(round(x)), int(round(y)))
        player.log = lambda message: None
        self.assertEqual(player._find_promotion_dialog_queen(frame), (360, 562))

    def test_vertical_promotion_menu_selects_queen_near_top_promotion_edge(self):
        frame = np.full((1125, 1150, 3), (70, 80, 90), dtype=np.uint8)
        for y in (83, 219, 355, 491):
            cv2.circle(frame, (632, y), 62, (175, 175, 175), -1)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(20, 15, 1088)
        player._capture_to_input_xy = lambda x, y: (int(round(x)), int(round(y)))
        player.log = lambda message: None
        self.assertEqual(player._find_promotion_dialog_queen(frame), (632, 84))

    def test_vertical_promotion_menu_selects_queen_near_bottom_promotion_edge(self):
        frame = np.full((1125, 1150, 3), (70, 80, 90), dtype=np.uint8)
        for y in (627, 763, 899, 1035):
            cv2.circle(frame, (632, y), 62, (175, 175, 175), -1)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(20, 15, 1088)
        player._capture_to_input_xy = lambda x, y: (int(round(x)), int(round(y)))
        player.log = lambda message: None
        self.assertEqual(player._find_promotion_dialog_queen(frame), (632, 1036))

    def test_terminal_new_game_requests_two_fresh_full_frames_and_guards_window(self):
        for permitted in (False, True):
            stop = threading.Event()
            requested, clicks, captures = [], [], []
            frame = np.zeros((64, 64, 4), np.uint8)

            def fresh(sequence, timeout):
                captures.append(True)
                if len(captures) >= 3:
                    stop.set()
                return SimpleNamespace(frame=frame, age=lambda: .01)

            broker = SimpleNamespace(latest=lambda: SimpleNamespace(capture_seq=len(captures)),
                                     request_full_frame=lambda: requested.append(True), wait_full_after=fresh)
            game_board = chess.Board()
            player = SimpleNamespace(_auto_new_game_enabled=True, stop_event=stop,
                state="GAME_OVER", board=game_board,
                _gameover_proven=True, _gameover_proven_at=time.monotonic(),
                _gameover_proven_fen=game_board.fen(), _match_generation=0,
                _ensure_new_game_button_watcher=lambda: None,
                _new_game_button_clicked_event=threading.Event(),
                _new_game_button_seen_event=threading.Event(),
                _new_game_button_disappeared_event=threading.Event(),
                _new_game_button_watch_lock=threading.Lock(),
                _ensure_broker=lambda: broker,
                _locate_new_3min_button=lambda frame: dict(x=10, y=20, w=40, h=20, score=.99),
                _capture_to_input_xy=lambda x, y: (x, y), human_clicks=False,
                _realtime_controller=SimpleNamespace(can_click=lambda points: permitted),
                _clicks=0, _new_game_button_click_attempts=0,
                _new_game_watcher_save_board_roi=lambda frame: None,
                _fnum=lambda value: value, log=lambda message: None)
            with patch("screen_autoplay.time.monotonic", side_effect=iter(range(100))), \
                    patch("screen_autoplay.pyautogui.click", side_effect=lambda *point: clicks.append(point)):
                result = ScreenAutoPlayer._click_new_3min_when_visible(player)
            self.assertGreaterEqual(len(requested), 2)
            self.assertEqual(len(clicks), int(permitted))
            self.assertEqual(result is not None, permitted)

    def test_only_confirmed_dialog_receives_one_click(self):
        controller = RealtimeController.__new__(RealtimeController)
        captured, clicks = [], []
        board = chess.Board("4k3/5P2/8/8/8/8/8/4K3 w - - 0 1")
        player = SimpleNamespace(stop_event=threading.Event(), log=lambda value: None,
                                 board=board, side="white",
                                 _find_promotion_dialog_queen=lambda frame, promotion: (200, 300),
                                 _control_input_transaction=contextlib.nullcontext)
        controller.player = player
        controller.tracker = SimpleNamespace(revision=7, board=board)
        controller._input_move_is_current = lambda move, revision: (
            move in board.legal_moves and revision == 7)
        controller.seq = 0
        controller.geometry = lambda: (0, 0, 8, False)
        controller.broker = SimpleNamespace(request_full_frame=lambda: captured.append(True),
            wait_full_after=lambda seq, timeout: SimpleNamespace(frame=np.zeros((8, 8, 4)),
                capture_seq=seq + 1, age=lambda: 0.01, geometry_version=(0, 0, 8)))
        controller.can_click = lambda points: True
        controller.input = SimpleNamespace(click=lambda x, y: clicks.append((x, y)))
        self.assertTrue(controller.select_promotion(chess.Move.from_uci("f7f8q")))
        self.assertEqual(clicks, [(200, 300)])

        self.assertEqual(len(captured), 2)
        controller.can_click = lambda points: False
        self.assertFalse(controller.select_promotion(chess.Move.from_uci("f7f8q")))
        self.assertEqual(clicks, [(200, 300)])

    def test_confirmed_queen_click_records_position_scoped_proof(self):
        controller = RealtimeController.__new__(RealtimeController)
        board = chess.Board("4k3/5P2/8/8/8/8/8/4K3 w - - 0 1")
        captured, clicks = [], []
        player = SimpleNamespace(
            board=board, stop_event=threading.Event(), log=lambda value: None,
            _find_promotion_dialog_queen=lambda frame, promotion: (200, 300),
            _control_input_transaction=contextlib.nullcontext)
        controller.player = player
        controller.tracker = SimpleNamespace(revision=7, board=board)
        controller._input_move_is_current = lambda move, revision: (
            move in board.legal_moves and revision == 7)
        controller.seq = 0
        controller.geometry = lambda: (0, 0, 8, False)
        controller.broker = SimpleNamespace(
            request_full_frame=lambda: captured.append(True),
            wait_full_after=lambda seq, timeout: SimpleNamespace(
                frame=np.zeros((8, 8, 4)), capture_seq=seq + 1,
                age=lambda: 0.01, geometry_version=(0, 0, 8)))
        controller.can_click = lambda points: True
        controller.input = SimpleNamespace(
            click=lambda x, y: clicks.append((x, y)))

        self.assertTrue(controller.select_promotion(
            chess.Move.from_uci("f7f8q")))

        self.assertEqual(clicks, [(200, 300)])
        self.assertEqual(controller._promotion_selection_proof[:5],
                         (7, board.fen(), "f7f8q", chess.QUEEN, 2))
        self.assertLessEqual(
            time.perf_counter_ns() - controller._promotion_selection_proof[5],
            5_000_000_000)


class TestFreshTransitionEvidence(unittest.TestCase):
    geometry = (0, 0, 384, False)

    def controller(self, board):
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = LegalRoiTracker(board, extract_roi(render(board)), self.geometry)
        return controller

    def test_cached_features_vote_on_distinct_fresh_acquisitions(self):
        board = chess.Board()
        controller = self.controller(board)
        move = chess.Move.from_uci("e2e4")
        board.push(move)
        features = extract_roi(render(board))
        state = {"fast_ok": True}
        first = controller._verify_step(features, move, 1, time.perf_counter_ns(),
                                        self.geometry, state)[1]
        kind, transition = controller._verify_step(features, move, 2, time.perf_counter_ns(),
                                                  self.geometry, state, from_cache=True)
        if first is None:
            self.assertEqual(kind, "fast")
        else:
            self.assertIn(kind, ("fast", "fast-single", "full", "decisive", "occupancy"))
            transition = transition or first
        self.assertEqual(transition.move, move)

    def test_duplicate_stale_or_changed_geometry_cannot_vote(self):
        for invalid in ("duplicate", "stale", "geometry"):
            board = chess.Board()
            controller = self.controller(board)
            move = chess.Move.from_uci("e2e4")
            board.push(move)
            features = extract_roi(render(board))
            state = {"fast_ok": True}
            controller._verify_step(features, move, 1, time.perf_counter_ns(), self.geometry, state)
            sequence = 1 if invalid == "duplicate" else 2
            captured = time.perf_counter_ns() - (1_000_000_000 if invalid == "stale" else 0)
            geometry = (2, 2, 384, False) if invalid == "geometry" else self.geometry
            self.assertIsNone(controller._verify_step(features, move, sequence, captured,
                                                     geometry, state, from_cache=True)[1])

    def test_en_passant_requires_captured_pawn_to_disappear(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
        controller = self.controller(board)
        move = chess.Move.from_uci("e5d6")
        self.assertFalse(controller._fast_tier_eligible(board, move))
        after = board.copy()
        after.push(move)
        after.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.BLACK))
        features = extract_roi(render(after))
        state = {"fast_ok": False}
        for sequence in range(1, 5):
            self.assertIsNone(controller._verify_step(features, move, sequence, time.perf_counter_ns(),
                                                     self.geometry, state, from_cache=True)[1])

    def test_wrong_promotion_identity_cannot_be_confirmed(self):
        board = chess.Board("4k3/P7/8/8/8/8/8/1N1QK3 w - - 0 1")
        controller = self.controller(board)
        move = chess.Move.from_uci("a7a8n")
        after = board.copy()
        after.push_uci("a7a8q")
        features = extract_roi(render(after))
        state = {"fast_ok": False}
        for sequence in range(1, 5):
            self.assertIsNone(controller._verify_step(features, move, sequence, time.perf_counter_ns(),
                                                     self.geometry, state, from_cache=True)[1])

    def test_native_ring_is_removed_before_king_capture_identity_check(self):
        directory = Path(__file__).parent / "fixtures"
        initial = extract_roi(cv2.imread(str(directory / "native_startposition.png")))
        actual = extract_roi(cv2.imread(str(directory / "native_king_after_promotion.png")))
        tracker = LegalRoiTracker(chess.Board(), initial, self.geometry)
        self.assertTrue(tracker.piece_identity_matches("k", actual.pixels[chess.F8]))
        self.assertFalse(tracker.piece_identity_matches("q", actual.pixels[chess.F8]))
        self.assertFalse(tracker.piece_identity_matches("K", actual.pixels[chess.F8]))
        self.assertFalse(tracker.piece_identity_matches("k", actual.pixels[chess.D8]))

    def test_native_promotion_shapes_reject_other_choices_and_opposite_color(self):
        directory = Path(__file__).parent / "fixtures"
        initial = extract_roi(cv2.imread(str(directory / "native_startposition.png")))
        actual = extract_roi(cv2.imread(str(directory / "native_king_after_promotion.png")))
        tracker = LegalRoiTracker(chess.Board(), initial, self.geometry)
        for square, expected in ((chess.D1, "Q"), (chess.D8, "q")):
            for label in "QRBNqrbn":
                self.assertEqual(tracker.piece_identity_matches(label, actual.pixels[square]),
                                 label == expected, (square, label))
        with np.load(directory / "native_promotion_rook.npz") as fixture:
            features = RoiFeatures(fixture["pixels"], fixture["texture"], fixture["backgrounds"])
            baseline = RoiFeatures(fixture["baseline_pixels"], fixture["baseline_texture"],
                                   fixture["baseline_backgrounds"])
            tracker = LegalRoiTracker(chess.Board(str(fixture["fen"])), baseline, self.geometry)
            tracker.atlas = {key[6:]: list(fixture[key]) for key in fixture.files if key.startswith("atlas_")}
        for label in "QRBNqrbn":
            self.assertEqual(tracker.piece_identity_matches(label, features.pixels[chess.C8]),
                             label == "R", label)

    def test_special_move_source_disappearance_records_bounded_progress(self):
        board = chess.Board("4k3/P7/8/8/8/8/8/1N1QK3 w - - 0 1")
        controller = self.controller(board)
        after = board.copy()
        after.push_uci("a7a8q")
        state = {"fast_ok": False}
        controller._verify_step(extract_roi(render(after)), chess.Move.from_uci("a7a8q"),
                                1, time.perf_counter_ns(), self.geometry, state)
        self.assertIsNotNone(state.get("first_src_ns"))

    def test_capture_destination_occupancy_alone_is_not_progress(self):
        board = chess.Board("4k3/8/5n2/4P3/8/8/8/4K3 w - - 0 1")
        controller = self.controller(board)
        state = {"fast_ok": True}
        controller._fast_verify_step(extract_roi(render(board)),
                                     chess.Move.from_uci("e5f6"), state, False)
        self.assertIsNone(state.get("first_dst_ns"))
        self.assertIsNone(state.get("first_src_ns"))

    def test_source_cell_tint_without_legal_markers_is_not_a_selection(self):
        board = chess.Board()
        controller = self.controller(board)
        move = chess.Move.from_uci("e2e4")
        features = extract_roi(render(board))
        self.assertFalse(controller.source_selection_visible(features, move))
        features.backgrounds[chess.E2] += 20
        self.assertFalse(controller.source_selection_visible(features, move))

    def test_native_check_ring_preserves_rook_identity_and_rejects_queen(self):
        with np.load(Path(__file__).parent / "fixtures" / "promotion_check_rook.npz") as fixture:
            features = RoiFeatures(fixture["pixels"], fixture["texture"], fixture["backgrounds"])
            board = chess.Board(str(fixture["fen"]))
        tracker = LegalRoiTracker(board, features, self.geometry)
        tracker.atlas["R"] = [features.pixels[chess.A1], features.pixels[chess.H1]]
        self.assertTrue(tracker.piece_identity_matches("R", features.pixels[chess.F8]))
        self.assertFalse(tracker.piece_identity_matches("R", features.pixels[chess.D1]))

    def test_native_promotion_queen_identity_requires_correct_shape_and_color(self):
        with np.load(Path(__file__).parent / "fixtures" / "promotion_check_queen.npz") as fixture:
            features = RoiFeatures(fixture["pixels"], fixture["texture"], fixture["backgrounds"])
            board = chess.Board(str(fixture["fen"]))
        tracker = LegalRoiTracker(board, features, self.geometry)
        tracker.atlas["Q"] = [features.pixels[chess.D1]]
        self.assertTrue(tracker.piece_identity_matches("Q", features.pixels[chess.G8]))
        self.assertFalse(tracker.piece_identity_matches("Q", features.pixels[chess.D8]))
        self.assertFalse(tracker.piece_identity_matches("R", features.pixels[chess.G8]))

    def test_commit_preserves_bounded_piece_variants_after_check_highlight(self):
        fixture = fixtures.TestSpecialMoveControllerCommit()
        board = chess.Board()
        controller, player, events = fixture._controller_with_mock_player(board)
        previous = controller.tracker.atlas["k"][0].copy()
        move = chess.Move.from_uci("e2e4")
        transition = next(entry for entry in controller.tracker.transitions if entry.move == move)
        after = board.copy()
        after.push(move)
        features = extract_roi(render(after))
        features.pixels[chess.E8] *= .35
        features.texture[chess.E8] = np.sqrt(np.mean(features.pixels[chess.E8] ** 2))
        self.assertTrue(controller.commit(transition, features))
        self.assertTrue(any(np.array_equal(sample, previous) for sample in controller.tracker.atlas["k"]))
        self.assertLessEqual(len(controller.tracker.atlas["k"]), 4)

    def test_native_second_promotion_does_not_confuse_a_highlighted_black_queen(self):
        directory = Path(__file__).parent / "fixtures"
        with np.load(directory / "promotion_return_queen.npz") as fixture:
            features = RoiFeatures(fixture["pixels"], fixture["texture"], fixture["backgrounds"])
            board = chess.Board(str(fixture["fen"]))
        with np.load(directory / "promotion_check_queen.npz") as fixture:
            black_queen = fixture["pixels"][chess.D8].copy()
        highlighted = black_queen.copy()
        highlighted[highlighted > .001] += .055
        tracker = LegalRoiTracker(board, features, self.geometry)
        tracker.atlas["Q"] = [features.pixels[chess.D2]]
        tracker.atlas["q"] = [black_queen, highlighted]
        self.assertTrue(tracker.piece_identity_matches("Q", features.pixels[chess.A8]))
        self.assertFalse(tracker.piece_identity_matches("Q", highlighted))

    def test_persistent_unknown_transition_can_use_full_recovery(self):
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(stop_event=threading.Event(), log=lambda message: None)
        controller._heal_light = lambda: False
        controller._desync_proven = lambda: False
        controller._recover_fails = 0
        controller._last_full_recover_ns = 0
        recoveries = []
        controller.recover = lambda reason: (recoveries.append(reason), True)[1]
        self.assertTrue(controller._recover_or_give_up("opponent-unrecognized-transition"))
        self.assertEqual(recoveries, ["opponent-unrecognized-transition"])

    def test_persistent_unmatched_opponent_change_reaches_recovery(self):
        fixture = fixtures.TestOpponentHysteresis()
        env = fixture._controller()
        controller = env["controller"]
        controller.tracker.observe = lambda *args, **kwargs: None
        board = chess.Board()
        board.push_uci("e2e4")
        features = extract_roi(render(board))
        readopt = []
        controller._legal_readopt = lambda features: (readopt.append(True), True)[1]
        controller._observe_opponent(features, fixture._snap(1), None)
        controller._opp_unknown_since = time.perf_counter_ns() - 5_000_000_000
        controller._observe_opponent(features, fixture._snap(2), None)
        self.assertEqual(readopt, [True])

    def test_issued_realtime_move_is_scoped_for_live_occupancy_recovery(self):
        board = chess.Board()
        controller = self.controller(board)
        controller.player = SimpleNamespace(board=board, _match_generation=4)
        controller._inputs_issued = {}
        controller._note_input_issued(controller.tracker.revision, "e2e4")
        pending = controller.player._realtime_pending_own_move
        self.assertEqual(pending["move_uci"], "e2e4")
        self.assertEqual(pending["fen"], board.fen())
        self.assertEqual(pending["revision"], controller.tracker.revision)
        self.assertEqual(pending["generation"], 4)
        self.assertGreaterEqual(pending["issued_at"], 0)

    def test_live_occupancy_recovery_uses_only_current_nonpromotion_input(self):
        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player._match_generation = 4
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._realtime_pending_own_move = {
            "move_uci": "e2e4", "fen": board.fen(), "revision": 7,
            "generation": 4, "issued_at": time.monotonic(),
        }
        reconciled = []
        adopted = []
        player._reconcile_expected_by_occupancy = lambda move, frame: (
            reconciled.append(move), "expected", None, {})[1:]
        player._adopt_own_move_from_live_occupancy = lambda move, reply, frame, source: (
            adopted.append((move, source)), True)[1]
        self.assertTrue(player._recover_tracked_board_from_live_occupancy(
            object(), stage="test"))
        self.assertEqual(reconciled, [chess.Move.from_uci("e2e4")])
        self.assertEqual(adopted[0][0], chess.Move.from_uci("e2e4"))

    def test_reconcile_prefers_confirmed_opponent_reply_over_weak_own_match(self):
        board = chess.Board()
        for uci in (
                "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6",
                "e1g1", "c6b4", "d2d4", "f6e4", "f1e1", "d8e7",
                "e1e4", "b4c2", "d1c2", "f7f6", "d4e5", "h8g8",
                "e5f6", "g7f6", "e4e7", "e8e7"):
            board.push_uci(uci)
        expected = chess.Move.from_uci("c2c7")
        reply = chess.Move.from_uci("g8g6")
        after = board.copy(stack=True)
        after.push(expected)
        after.push(reply)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player.geom = BoardGeometry(0, 0, 384)
        player.sampler = ScreenSampler(player.geom, False)
        player.flipped = False
        player.recognizer = None
        player._grid_cache = {}
        player._occ_memo = None
        status, detected_reply, evidence = player._reconcile_expected_by_occupancy(
            expected, render(after))
        self.assertEqual(status, "expected+opponent")
        self.assertEqual(detected_reply, reply)
        self.assertEqual(evidence["two_ply"]["diff"], 0)

    def test_unconfirmed_final_mate_is_adopted_from_live_occupancy(self):
        board = chess.Board(
            "7Q/4nk2/p3p2R/1p6/4P3/2p2P2/P7/1K6 w - - 3 42")
        move = chess.Move.from_uci("h6f6")
        final = board.copy(stack=True)
        final.push(move)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player.side = "white"
        player._match_generation = 4
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._realtime_pending_own_move = {
            "move_uci": move.uci(), "fen": board.fen(), "revision": 7,
            "generation": 4, "issued_at": time.monotonic(),
        }
        player._screen_occupancy_sets = lambda frame: {
            False: (set(final.piece_map()), {}, 16.0)}
        player._board_push = lambda candidate: (
            player.board.push(candidate), True)[1]
        player._match_ply = lambda candidate, info: None
        player._clear_uncertain = lambda: None
        player._board_roi_gray = lambda frame: None
        player.sampler = SimpleNamespace(square_images=lambda frame: None)
        player.reconstructor = None
        player.move_count = 0
        player._verified_moves = 0
        player._last_move_uci = None
        player._observer = None
        player.log = lambda message: None
        self.assertTrue(player._recover_tracked_board_from_live_occupancy(
            object(), stage="final-mate"))
        self.assertTrue(player.board.is_checkmate())
        self.assertEqual(player.board.result(), "1-0")
        self.assertIsNone(player._realtime_pending_own_move)

    def test_promotion_is_not_adopted_from_occupancy_without_piece_proof(self):
        board = chess.Board("4k3/5P2/8/8/8/8/8/4K3 w - - 0 1")
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player._match_generation = 4
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._realtime_pending_own_move = {
            "move_uci": "f7f8q", "fen": board.fen(), "revision": 7,
            "generation": 4, "issued_at": time.monotonic(),
        }
        reconciled = []
        adopted = []
        player._reconcile_expected_by_occupancy = lambda *args: (
            reconciled.append(args), "expected", None, {})[1:]
        player._adopt_own_move_from_live_occupancy = lambda *args, **kwargs: (
            adopted.append(args), True)[1]
        player._rank_untracked_screen_sequence = lambda frame, max_plies: (None, {})
        self.assertFalse(player._recover_tracked_board_from_live_occupancy(
            object(), stage="test"))
        self.assertEqual(reconciled, [])
        self.assertEqual(adopted, [])
        self.assertIsNone(player._realtime_pending_own_move)

    def test_stale_realtime_input_cannot_be_adopted_after_position_changes(self):
        board = chess.Board()
        board.push_uci("g1f3")
        board.push_uci("g8f6")
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player._match_generation = 4
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._realtime_pending_own_move = {
            "move_uci": "e2e4", "fen": chess.Board().fen(), "revision": 7,
            "generation": 4, "issued_at": time.monotonic(),
        }
        reconciled = []
        adopted = []
        player._reconcile_expected_by_occupancy = lambda *args: (
            reconciled.append(args), "expected", None, {})[1:]
        player._adopt_own_move_from_live_occupancy = lambda *args, **kwargs: (
            adopted.append(args), True)[1]
        player._rank_untracked_screen_sequence = lambda frame, max_plies: (None, {})
        self.assertFalse(player._recover_tracked_board_from_live_occupancy(
            object(), stage="test"))
        self.assertEqual(reconciled, [])
        self.assertEqual(adopted, [])
        self.assertIsNone(player._realtime_pending_own_move)

    def test_realtime_own_transition_recovery_checks_occupancy_before_reconstruction(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._desync_streak = 0
        player._resyncs = 0
        player._realtime_pending_own_move = {"move_uci": "e2e4"}
        player.log = lambda message: None
        player._check_game_end = lambda resignation_only=False: False
        player._capture = lambda: "fresh-frame"
        attempts = []
        player._recover_tracked_board_from_live_occupancy = lambda frame, stage: (
            attempts.append((frame, stage)), True)[1]
        self.assertTrue(player._resync_or_halt("realtime:own_transition_not_seen"))
        self.assertEqual(attempts, [("fresh-frame",
                                     "realtime-pending:realtime:own_transition_not_seen")])

    def test_realtime_preinput_source_missing_checks_pending_move_occupancy(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._desync_streak = 0
        player._resyncs = 0
        player._realtime_pending_own_move = {"move_uci": "e2e4"}
        player.log = lambda message: None
        player._check_game_end = lambda resignation_only=False: False
        player._capture = lambda: "fresh-frame"
        attempts = []
        player._recover_tracked_board_from_live_occupancy = lambda frame, stage: (
            attempts.append((frame, stage)), True)[1]
        self.assertTrue(player._resync_or_halt(
            "realtime:input-safe-hold:preinput_source_missing"))
        self.assertEqual(attempts, [(
            "fresh-frame",
            "realtime-pending:realtime:input-safe-hold:preinput_source_missing")])

    def test_transient_unknown_opponent_change_waits_before_full_recovery(self):
        fixture = fixtures.TestOpponentHysteresis()
        env = fixture._controller()
        controller = env["controller"]
        observe = controller.tracker.observe
        controller.tracker.observe = lambda *args, **kwargs: None
        board = chess.Board()
        board.push_uci("e2e4")
        features = extract_roi(render(board))
        readopt = []
        recoveries = []
        controller._legal_readopt = lambda live: (readopt.append(True), False)[1]
        controller._recover_or_give_up = lambda reason: (recoveries.append(reason), True)[1]
        controller._observe_opponent(features, fixture._snap(1), None)
        controller._opp_unknown_since = time.perf_counter_ns() - 1_500_000_000
        controller._observe_opponent(features, fixture._snap(2), None)
        self.assertEqual(readopt, [])
        self.assertEqual(recoveries, [])
        self.assertIsNotNone(controller._opp_unknown_since)
        controller.tracker.observe = observe
        for seq in (3, 4):
            controller._observe_opponent(features, fixture._snap(seq), None)
        time.sleep(0.13)
        for seq in (5, 6):
            controller._observe_opponent(features, fixture._snap(seq), None)
        self.assertEqual(env["player"].board.fen(), board.fen())
        self.assertEqual(recoveries, [])

    def test_live_recovery_rejects_adjacent_wrong_destination_with_opponent_reply(self):
        before = chess.Board()
        for uci in ("e2e4", "e7e5", "g1f3", "d7d6", "d2d4",
                    "g8f6", "d4e5", "f6e4"):
            before.push_uci(uci)
        expected = chess.Move.from_uci("d1d5")
        live = before.copy(stack=True)
        live.push_uci("d1d4")
        live.push_uci("c8f5")
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = before
        player.geom = BoardGeometry(0, 0, 384)
        player.sampler = ScreenSampler(player.geom, False)
        player.flipped = False
        player.recognizer = None
        player._grid_cache = {}
        player._occ_memo = None
        player._match_generation = 4
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=9))
        player._realtime_pending_own_move = {
            "move_uci": expected.uci(), "fen": before.fen(),
            "revision": 9, "generation": 4, "issued_at": time.monotonic(),
        }
        player._rank_untracked_screen_sequence = lambda frame, max_plies: (None, {})
        adopted = []
        player._adopt_own_move_from_live_occupancy = lambda *args, **kwargs: (
            adopted.append(args), True)[1]
        self.assertFalse(player._recover_tracked_board_from_live_occupancy(
            render(live), stage="near-miss"))
        self.assertEqual(adopted, [])
        self.assertEqual(player.board.fen(), before.fen())


if __name__ == "__main__":
    unittest.main()
