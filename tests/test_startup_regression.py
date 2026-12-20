import os
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess
import cv2
import numpy as np

from screen_autoplay import (
    BoardGeometry,
    ScreenAutoPlayer,
    ScreenBoardDetector,
    _capture_window_region,
    extract_roi,
)

FIXTURE_PNG = Path(__file__).resolve().parent / "fixtures" / "occ_shifted_roi_112508.png"
FIXTURE_JSON = Path(__file__).resolve().parent / "fixtures" / "occ_shifted_roi_112508.json"

SHIFTED_RECT = (288, 503, 904)


def load_shifted_roi():
    import json
    img = cv2.imread(str(FIXTURE_PNG))
    meta = json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))
    return img, meta


def synth_board_image(size=904):
    cell = size // 8
    img = np.zeros((size, size, 3), np.uint8)
    light = (240, 224, 176)
    dark = (176, 128, 96)
    for row in range(8):
        for col in range(8):
            color = light if (row + col) % 2 == 0 else dark
            img[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell] = color
    return img


def full_screen_with_board(board_img, at=(300, 400), screen=(2560, 1600)):
    canvas = np.full((screen[1], screen[0], 3), 60, np.uint8)
    x, y = at
    h, w = board_img.shape[:2]
    canvas[y:y + h, x:x + w] = board_img
    return canvas


class TestForegroundWindowCapture(unittest.TestCase):
    def test_window_region_uses_capture_origin_and_clips_to_frame(self):
        frame = np.arange(500 * 600 * 3, dtype=np.uint8).reshape(500, 600, 3)
        region, origin = _capture_window_region(frame, (8, 7, 800, 900), 3, 2)
        self.assertEqual(origin, (5, 5))
        self.assertEqual(region.shape, (495, 595, 3))
        np.testing.assert_array_equal(region, frame[5:500, 5:600])

    def test_window_region_rejects_too_small_capture(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        self.assertIsNone(_capture_window_region(frame, (0, 0, 200, 200)))

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_detect_board_scans_foreground_window_and_restores_screen_origin(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        class FakeInput:
            def window_identity(self):
                return 77, (100, 200, 800, 800)

            def window_rect(self, hwnd):
                self.asserted_hwnd = hwnd
                return (100, 200, 800, 800)

        class FakeDetector:
            last_score = 91.0
            last_refine = {
                "checker": {
                    "rows": 8, "cols": 8,
                    "contrast": 70.0, "noise": 0.0,
                }
            }

            def __init__(self):
                self.shape = None

            def find(self, frame, cancel_event=None):
                self.shape = frame.shape[:2]
                return BoardGeometry(40, 50, 300)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.manual_left = None
        player.manual_top = None
        player.manual_size = None
        player.capture_left = 10
        player.capture_top = 20
        player.geom = None
        player._capture = lambda: np.zeros((900, 1200, 3), dtype=np.uint8)
        player.detector = FakeDetector()
        player.tracker = object()
        player.log = lambda message: None
        player._mark_progress = lambda label: None
        player._select_orientation = lambda: None
        player._save_geometry_cache = lambda frame, geom: None
        player._calibrate_input_coordinates = lambda force=False: None
        player._input_board_box = lambda: None
        player._ensure_control_window = lambda force=False: None
        player.flipped = False
        player.side = "white"
        player._capture_to_input_xy = lambda x, y: (round(x), round(y))

        with patch.object(runtime, "NativeInput", FakeInput), \
                patch.object(runtime, "hwnd_process_name", return_value="chrome.exe"), \
                patch.object(runtime, "hwnd_title", return_value="ChessNNUE"), \
                patch.object(runtime, "hwnd_at_point", return_value=77):
            self.assertTrue(player.detect_board())

        self.assertEqual(player.detector.shape, (600, 700))
        self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                         (130, 230, 300))
        self.assertEqual(player._detected_board_hwnd, 77)

        player.detector.shape = None
        with patch.object(runtime, "NativeInput", FakeInput), \
                patch.object(runtime, "hwnd_process_name", return_value="chrome.exe"), \
                patch.object(runtime, "hwnd_title", return_value="ChessNNUE"), \
                patch.object(runtime, "hwnd_at_point", return_value=77), \
                patch.object(player, "_fast_geometry_hint", return_value=player.geom):
            self.assertTrue(player.detect_board())
        self.assertIsNone(player.detector.shape)
        self.assertEqual(player._last_detect_diag["scan_source"], "foreground-verified-cache")

    def test_incomplete_foreground_candidate_falls_back_to_complete_desktop_candidate(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        class FakeInput:
            def window_identity(self):
                return 77, (100, 200, 800, 800)

            def window_rect(self, hwnd):
                return (100, 200, 800, 800)

        class FakeDetector:
            last_score = 900.0

            def __init__(self):
                self.calls = []
                self.last_refine = {}

            def find(self, frame, cancel_event=None):
                self.calls.append(frame.shape[:2])
                if len(self.calls) == 1:
                    self.last_refine = {
                        "checker": {
                            "rows": 8, "cols": 7,
                            "contrast": 70.0, "noise": 0.0,
                        }
                    }
                    return BoardGeometry(40, 50, 300)
                self.last_refine = {
                    "checker": {
                        "rows": 8, "cols": 8,
                        "contrast": 70.0, "noise": 0.0,
                    }
                }
                return BoardGeometry(150, 250, 300)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.manual_left = None
        player.manual_top = None
        player.manual_size = None
        player.capture_left = 10
        player.capture_top = 20
        player.geom = None
        player._capture = lambda: np.zeros((900, 1200, 3), dtype=np.uint8)
        player.detector = FakeDetector()
        player.tracker = object()
        player.log = lambda message: None
        player._mark_progress = lambda label: None
        player._select_orientation = lambda: None
        player._save_geometry_cache = lambda frame, geom: None
        player._calibrate_input_coordinates = lambda force=False: None
        player._input_board_box = lambda: None
        player._ensure_control_window = lambda force=False: None
        player._capture_to_input_xy = lambda x, y: (round(x), round(y))
        player.flipped = False
        player.side = "white"

        with patch.object(runtime, "NativeInput", FakeInput), \
                patch.object(runtime, "hwnd_process_name", return_value="chrome.exe"), \
                patch.object(runtime, "hwnd_title", return_value="Lichess"), \
                patch.object(runtime, "hwnd_at_point", return_value=77):
            self.assertTrue(player.detect_board())

        self.assertEqual(len(player.detector.calls), 4)
        self.assertEqual(player.detector.calls[-1], (900, 1200))
        self.assertNotEqual(player.detector.calls[1], (900, 1200))
        self.assertNotEqual(player.detector.calls[2], (900, 1200))
        self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                         (150, 250, 300))

    def test_one_file_shifted_candidate_recovers_complete_board_from_local_crop(self):
        class FakeDetector:
            last_score = 900.0

            def __init__(self):
                self.calls = []
                self.last_refine = {}

            def find(self, frame, cancel_event=None):
                self.calls.append(frame.shape[:2])
                if len(self.calls) == 1:
                    self.last_refine = {
                        "checker": {
                            "rows": 8, "cols": 7,
                            "contrast": 70.0, "noise": 0.0,
                        }
                    }
                    return BoardGeometry(564, 229, 1088)
                self.last_refine = {
                    "checker": {
                        "rows": 8, "cols": 8,
                        "contrast": 70.0, "noise": 0.0,
                    }
                }
                return BoardGeometry(3, 231, 1080)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.detector = FakeDetector()
        player.stop_event = threading.Event()
        messages = []
        player.log = messages.append
        frame = np.zeros((1600, 2560, 3), dtype=np.uint8)

        geometry, rejection = player._find_board_candidate(frame)

        self.assertIsNone(rejection)
        self.assertEqual((geometry.left, geometry.top, geometry.size),
                         (703, 231, 1080))
        self.assertEqual(player.detector.calls[0], (1600, 2560))
        self.assertEqual(player.detector.calls[1], (1600, 1360))
        self.assertIn("recovered one-square-shifted candidate", messages[-1])
        self.assertEqual(player.detector.last_refine["checker"]["cols"], 8)

    def test_one_rank_shifted_candidate_recovers_complete_board(self):
        from screen_autoplay import ScreenBoardDetector

        frame = np.full((1600, 2560, 3), 50, dtype=np.uint8)
        colors = ((240, 224, 176), (176, 128, 96))
        board_left, board_top, board_size = 725, 279, 1040
        cell = board_size // 8
        for row in range(8):
            for column in range(8):
                y = board_top + row * cell
                x = board_left + column * cell
                frame[y:y + cell, x:x + cell] = colors[(row + column) % 2]

        detector = ScreenBoardDetector()
        detector.last_refine = {
            "checker": {"rows": 7, "cols": 8,
                        "contrast": 70.0, "noise": 0.0}
        }
        detector.last_score = 50.0

        def find_candidate(_frame, cancel_event=None):
            return BoardGeometry(728, 152, 1032)

        detector.find = find_candidate
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.detector = detector
        player.stop_event = threading.Event()
        messages = []
        player.log = messages.append

        geometry, rejection = player._find_board_candidate(frame)

        self.assertIsNone(rejection)
        self.assertEqual((geometry.left, geometry.top, geometry.size),
                         (728, 281, 1032))
        self.assertEqual(player.detector.last_refine["checker"]["rows"], 8)
        self.assertEqual(player.detector.last_refine["checker"]["cols"], 8)
        self.assertIn("recovered one-square-vertically-shifted candidate",
                      messages[-1])


class TestStaleCheckpointFallback(unittest.TestCase):
    def test_unproven_stale_checkpoint_cannot_replace_live_board(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        live_board = chess.Board()
        saved_board = chess.Board()
        saved_board.push_uci("e2e4")
        messages = []
        now = time.time()
        meta = {
            "saved_at": now - 1901.0,
            "side": "white",
            "flipped": False,
            "fen": saved_board.fen(),
        }
        player._resume_checkpoint_disabled = False
        player._resume_source = ""
        player.side = "white"
        player.flipped = False
        player.board = live_board
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player.log = messages.append
        player._load_resume_checkpoint = lambda: (
            meta, saved_board, {}, {}, None)
        player._replay_checkpoint_history = lambda checkpoint: (None, False)
        player._preferred_flipped_for_side = lambda: False
        player._try_resume_checkpoint_occupancy = lambda *args, **kwargs: False
        player._piece_delta_changes = lambda *args: (_ for _ in ()).throw(
            AssertionError("stale unproven checkpoint must stop before pixel fallback"))

        self.assertFalse(player._try_resume_checkpoint(np.zeros((1, 1, 3), dtype=np.uint8)))
        self.assertIs(player.board, live_board)
        self.assertEqual(player.board.fen(), chess.Board().fen())
        self.assertTrue(player._resume_checkpoint_disabled)
        self.assertEqual(player._resume_checkpoint_disabled_reason,
                         "stale-anchor-unproven")
        self.assertTrue(any(
            "stale checkpoint rejected" in message for message in messages))

    def test_recent_checkpoint_with_mismatched_occupancy_is_rejected(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        live_board = chess.Board()
        saved_board = chess.Board()
        saved_board.push_uci("e2e4")
        saved_board.push_uci("d7d5")
        messages = []
        meta = {
            "saved_at": time.time() - 90.0,
            "side": "white",
            "flipped": False,
            "fen": saved_board.fen(),
        }
        player._resume_checkpoint_disabled = False
        player.side = "white"
        player.flipped = False
        player.board = live_board
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player.log = messages.append
        player._load_resume_checkpoint = lambda: (
            meta, saved_board, {}, {}, None)
        player._replay_checkpoint_history = lambda checkpoint: (None, False)
        player._preferred_flipped_for_side = lambda: False
        occupancy_limits = []

        def fuzzy_occupancy_match(board, frame, *, max_diff=2):
            occupancy_limits.append(max_diff)
            return max_diff >= 2, False, {
                "diff": 2,
                "count_delta": 0,
                "jaccard": 0.94,
                "occupied": 32,
                "threshold": 0.5,
            }

        player._match_board_by_occupancy = fuzzy_occupancy_match
        player._require_template_fit = lambda *args: (True, "no-template-bank")
        player._confirm_resume_board_by_templates = lambda *args: (
            True, "no-template-bank")
        player._try_startup_legal_catchup_from_anchor = lambda *args, **kwargs: False
        player._piece_delta_changes = lambda *args: {chess.E4: 0.0}
        player._best_occupancy_score = lambda *args: {
            "diff": 3,
            "count_delta": 3,
            "jaccard": 0.97,
            "flipped": False,
        }
        player._infer_move_from_piece_delta = lambda *args: (None, None, None)
        player._infer_move_from_raw_delta = lambda *args: (None, None)
        player._resume_visual_path = None
        player._resume_log_paths = []

        self.assertFalse(
            player._try_resume_checkpoint(np.zeros((1, 1, 3), dtype=np.uint8)))
        self.assertIs(player.board, live_board)
        self.assertTrue(player._resume_checkpoint_disabled)
        self.assertEqual(player._resume_checkpoint_disabled_reason,
                         "stale-occupancy-mismatch")
        self.assertTrue(occupancy_limits)
        self.assertTrue(all(limit == 0 for limit in occupancy_limits))
        self.assertNotEqual(
            getattr(player, "_resume_source", ""), "checkpoint-occupancy")
        self.assertTrue(any(
            "checkpoint EXACT restore rejected" in message
            and "diff=3" in message for message in messages))


class TestKnownPositionRuleMetadata(unittest.TestCase):
    def test_unrelated_archive_positions_are_not_parsed(self):
        board = chess.Board()
        board.push_uci("e2e4")
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._library_load_all = lambda: [{
            "id": "history",
            "positions": [board.fen()] + [chess.STARTING_FEN] * 150,
        }]
        with patch("screen_autoplay.chess.Board", wraps=chess.Board) as parse:
            turn, _ = player._infer_turn_from_known_positions(board)
            metadata = player._known_position_rule_metadata(board, turn)
        self.assertEqual(turn, chess.BLACK)
        self.assertIsNotNone(metadata)
        self.assertEqual(parse.call_count, 2)

    def test_hint_refuses_illegal_and_opponent_moves_before_publishing(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.side = "white"
        self.assertFalse(player._hint_move_screen_verified(
            player.board, chess.Move.from_uci("e2f2"), frame=object()))
        player.board.push_uci("e2e4")
        self.assertFalse(player._hint_move_screen_verified(
            player.board, chess.Move.from_uci("g8f6"), frame=object()))

    def test_exact_occupancy_does_not_validate_wrong_piece_type_at_resume(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.side = "white"
        player.flipped = False
        player._screen_occupancy_sets = lambda frame: {
            False: (set(player.board.piece_map()), {}, 10.0)}
        player._template_distance_table = lambda frame, *, squares: {
            chess.E2: {"P": 28.0, "R": 4.0}}
        allowed, evidence = player._own_source_side_guard(
            chess.Move.from_uci("e2e4"), object(), confirm=False)
        self.assertFalse(allowed)
        self.assertEqual(evidence["reason"], "live-source-piece-disagreement")

    def test_exact_resume_checkpoint_restores_midgame_castling_and_ep_rights(self):
        import json
        import tempfile

        board = chess.Board()
        board.push_uci("d2d4")
        board.push_uci("a7a6")
        board.push_uci("d4d5")
        board.push_uci("e7e5")
        stale = board.copy(stack=False)
        stale.castling_rights = chess.BB_EMPTY
        stale.ep_square = None
        stale.castling_rights = stale.clean_castling_rights()

        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "resume.json"
            state_path.write_text(
                json.dumps({"fen": board.fen()}), encoding="utf-8")
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player._resume_state_path = state_path
            player._library_load_all = lambda: [{
                "id": "older-position",
                "status": "completed",
                "positions": [stale.fen()],
            }]

            metadata = player._known_position_rule_metadata(
                board, board.turn)

        self.assertEqual(metadata["castling_rights"], board.castling_rights)
        self.assertEqual(metadata["ep_square"], board.ep_square)
        self.assertEqual(metadata["halfmove_clock"], board.halfmove_clock)
        self.assertEqual(metadata["fullmove_number"], board.fullmove_number)


class TestStartupPositionCatchup(unittest.TestCase):
    def test_live_catchup_does_not_commit_a_near_match_after_several_plies(self):
        base = chess.Board()
        target = base.copy()
        moves = [chess.Move.from_uci(uci) for uci in ("e2e4", "e7e5")]
        for move in moves:
            target.push(move)
        player, initial_frame, log = self._catchup_player(target)
        player._capture = lambda: object()
        player._rank_untracked_screen_sequence = lambda *a, **k: (
            moves, {"template_reliable": True})
        occupied = set(target.piece_map())
        player._live_occ_for_orientation = lambda frame, flipped: (
            occupied if frame is initial_frame else occupied - {chess.A1}, 0.05)

        self.assertFalse(player._try_startup_legal_catchup_from_anchor(
            base, initial_frame, source="fresh-proof"))
        self.assertEqual(player.board.fen(), base.fen())
        self.assertTrue(any("distinct matching frames" in line for line in log))

    def _catchup_player(self, target):
        occupied = set(target.piece_map())
        frame = object()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = "white"
        player.flipped = False
        player._detected_board_hwnd = 42
        player.board = chess.Board()
        player.sampler = SimpleNamespace(
            flipped=False,
            square_images=lambda image: {},
        )
        player._preferred_flipped_for_side = lambda: False
        player._live_occ_for_orientation = lambda image, flipped: (
            occupied, 0.05)
        player._screen_occupancy_sets = lambda image: {
            False: (occupied, {}, 0.05)}
        player._template_distance_table = lambda image: None
        player._template_board_fit = lambda board, table=None: None
        player._capture = lambda: frame
        player.stop_event = SimpleNamespace(
            wait=lambda seconds: False,
            is_set=lambda: False,
        )
        player._board_roi_gray = lambda image: None
        player._save_resume_checkpoint = lambda reason: None
        player._observer = None
        messages = []
        player.log = messages.append
        return player, frame, messages

    def test_board_title_turn_hint_requires_explicit_chess_site_status(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._detected_board_hwnd = 42
        player.side = "white"

        with patch.object(runtime, "hwnd_title",
                          return_value="Your turn - lichess.org"):
            self.assertEqual(player._startup_window_turn_hint(), chess.WHITE)
        with patch.object(runtime, "hwnd_title",
                          return_value="Opponent's turn - lichess.org"):
            self.assertEqual(player._startup_window_turn_hint(), chess.BLACK)
        with patch.object(runtime, "hwnd_title",
                          return_value="Your turn - unrelated page"):
            self.assertIsNone(player._startup_window_turn_hint())

    def test_log_history_catchup_rejects_screen_turn_mismatch(self):
        target = chess.Board()
        target.push_uci("e2e4")
        occupied = set(target.piece_map())
        frame = object()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = "white"
        player.flipped = False
        player.board = chess.Board()
        player.sampler = SimpleNamespace(flipped=False)
        player._preferred_flipped_for_side = lambda: False
        player._live_occ_for_orientation = lambda image, flipped: (
            occupied, 0.05)
        player._occupancy_board_score = lambda board, observed: (
            (0, 1.0, 0) if board.board_fen() == target.board_fen()
            else (2, 0.94, 0))
        player._rank_untracked_screen_sequence = lambda *args, **kwargs: (
            [chess.Move.from_uci("e2e4")],
            {"rights_conservative": False},
        )
        player._capture = lambda: frame
        player.stop_event = SimpleNamespace(
            wait=lambda seconds: False,
            is_set=lambda: False,
        )
        player._infer_turn_from_highlights = lambda *args, **kwargs: (
            chess.WHITE, {"available": True, "mover": "black"})
        messages = []
        player.log = messages.append

        self.assertFalse(player._try_startup_legal_catchup_from_anchor(
            chess.Board(), frame,
            source="log-history:previous.log", max_plies=3))
        self.assertEqual(player.board.fen(), chess.STARTING_FEN)
        self.assertTrue(any("turn mismatch" in message for message in messages))

    def test_ambiguous_exact_occupancy_requires_turn_authority(self):
        target = chess.Board()
        target.push_uci("e2e4")
        target.push_uci("e7e5")
        occupied = set(target.piece_map())
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.sampler = SimpleNamespace(flipped=False)
        player.flipped = False
        player._screen_occupancy_sets = lambda frame: {
            False: (occupied, {}, 0.05)}
        player._template_distance_table = lambda frame: None
        player._template_board_fit = lambda board, table=None: None

        seq, evidence = player._rank_untracked_screen_sequence(
            object(), max_plies=5)
        self.assertIsNone(seq)
        self.assertEqual(evidence.get("reason"), "not-decisive")

        seq, evidence = player._rank_untracked_screen_sequence(
            object(), max_plies=5, turn_hint=chess.WHITE,
            allow_conservative_position=True)
        self.assertEqual([move.uci() for move in seq], ["e2e4", "e7e5"])
        self.assertEqual(evidence.get("reason"),
                         "exact-live-position-rights-unknown")
        self.assertTrue(evidence.get("rights_conservative"))
        self.assertTrue(evidence.get("conservative_search_complete"))
        self.assertEqual(evidence.get("conservative_placement_count"), 1)

    def test_startup_turn_hint_cannot_be_bypassed_by_exact_occupancy(self):
        target = chess.Board()
        target.push_uci("e2e4")
        occupied = set(target.piece_map())
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.sampler = SimpleNamespace(flipped=False)
        player.flipped = False
        player._screen_occupancy_sets = lambda frame: {
            False: (occupied, {}, 0.05)}
        player._template_distance_table = lambda frame: None
        player._template_board_fit = lambda board, table=None: None

        unsafe_seq, unsafe_evidence = player._rank_untracked_screen_sequence(
            object(), max_plies=5)
        self.assertTrue(unsafe_evidence.get("accepted"))
        unsafe_board = chess.Board()
        for move in unsafe_seq:
            unsafe_board.push(move)
        self.assertEqual(unsafe_board.turn, chess.BLACK)

        seq, evidence = player._rank_untracked_screen_sequence(
            object(), max_plies=5, turn_hint=chess.WHITE,
            allow_conservative_position=True)

        self.assertTrue(evidence.get("accepted"))
        self.assertTrue(evidence.get("rights_conservative"))
        board = chess.Board()
        for move in seq:
            board.push(move)
        self.assertEqual(board.turn, chess.WHITE)

    def test_startup_catchup_clears_unproven_rights_and_history(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        target = chess.Board()
        target.push_uci("e2e4")
        target.push_uci("e7e5")
        target.push_uci("e1e2")
        target.push_uci("e8e7")
        player, frame, messages = self._catchup_player(target)

        with patch.object(runtime, "hwnd_title",
                          return_value="Your turn - lichess.org"):
            self.assertTrue(player._try_startup_legal_catchup_from_anchor(
                chess.Board(), frame, source="checkpoint", max_plies=5))

        self.assertEqual(player.board.board_fen(), target.board_fen())
        self.assertEqual(player.board.turn, chess.WHITE)
        self.assertEqual(player.board.castling_rights, chess.BB_EMPTY)
        self.assertIsNone(player.board.ep_square)
        self.assertEqual(player.board.halfmove_clock, 0)
        self.assertEqual(player.board.fullmove_number, 3)
        self.assertFalse(player.board.move_stack)
        self.assertIsNone(player._last_move_uci)
        self.assertIn("conservative", player._resume_source)
        self.assertTrue(player._resume_move_number_lower_bound)
        self.assertFalse(player._is_opening_phase(player.board))
        self.assertTrue(any("history=unknown" in message for message in messages))

    def test_conservative_catchup_refuses_to_guess_castling_rights(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        target = chess.Board()
        target.push_uci("e2e4")
        target.push_uci("e7e5")
        player, frame, messages = self._catchup_player(target)

        with patch.object(runtime, "hwnd_title",
                          return_value="Your turn - lichess.org"):
            self.assertFalse(player._try_startup_legal_catchup_from_anchor(
                chess.Board(), frame, source="checkpoint", max_plies=5))

        self.assertEqual(player.board.fen(), chess.STARTING_FEN)
        self.assertTrue(any(
            "rights may affect legal moves" in message
            and "manual confirmation" in message for message in messages))

    def test_unknown_resume_rights_detect_castling_and_en_passant_risks(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        self.assertTrue(
            ScreenAutoPlayer._unknown_resume_rights_can_affect_legality(board))

        kings_moved = chess.Board()
        for uci in ("e2e4", "e7e5", "e1e2", "e8e7"):
            kings_moved.push_uci(uci)
        self.assertFalse(
            ScreenAutoPlayer._unknown_resume_rights_can_affect_legality(
                kings_moved))

        en_passant_possible = chess.Board(
            "4k3/8/8/3pP3/8/8/8/4K3 w - - 0 1")
        self.assertTrue(
            ScreenAutoPlayer._unknown_resume_rights_can_affect_legality(
                en_passant_possible))

        en_passant_target_occupied = chess.Board(
            "4k3/8/3n4/2Pp4/8/8/8/4K3 w - - 0 1")
        self.assertFalse(
            ScreenAutoPlayer._unknown_resume_rights_can_affect_legality(
                en_passant_target_occupied))

    def test_conservative_catchup_rejects_nonexact_fresh_frame(self):
        target = chess.Board()
        target.push_uci("e2e4")
        target.push_uci("e7e5")
        occupied = set(target.piece_map())
        near_occupied = set(occupied)
        near_occupied.remove(chess.E4)
        near_occupied.add(chess.E3)
        frames = {"calls": 0}
        frame = object()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = "white"
        player.flipped = False
        player.board = chess.Board()
        player.sampler = SimpleNamespace(flipped=False)
        player._preferred_flipped_for_side = lambda: False

        def live_occupancy(image, flipped):
            frames["calls"] += 1
            return (occupied if frames["calls"] == 1 else near_occupied, 0.05)

        def occupancy_score(board, observed):
            if observed == near_occupied:
                return 1, 0.95, 1
            if board.board_fen() == chess.Board().board_fen():
                return 4, 0.8, 0
            return 0, 1.0, 0

        player._live_occ_for_orientation = live_occupancy
        player._occupancy_board_score = occupancy_score
        player._startup_window_turn_hint = lambda: chess.WHITE
        player._rank_untracked_screen_sequence = lambda *args, **kwargs: (
            [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")],
            {"rights_conservative": True, "template_reliable": True},
        )
        player._capture = lambda: frame
        player.stop_event = SimpleNamespace(
            wait=lambda seconds: False,
            is_set=lambda: False,
        )
        player._board_roi_gray = lambda image: None
        player.log = lambda message: None

        self.assertFalse(player._try_startup_legal_catchup_from_anchor(
            chess.Board(), frame, source="checkpoint", max_plies=5))
        self.assertEqual(player.board.fen(), chess.STARTING_FEN)

    def test_conservative_catchup_stop_during_validation_does_not_commit(self):
        import threading

        target = chess.Board()
        target.push_uci("e2e4")
        target.push_uci("e7e5")
        occupied = set(target.piece_map())
        frame = object()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = "white"
        player.flipped = False
        player.board = chess.Board()
        player.sampler = SimpleNamespace(flipped=False)
        player.stop_event = threading.Event()
        player._preferred_flipped_for_side = lambda: False
        player._startup_window_turn_hint = lambda: chess.WHITE
        player._live_occ_for_orientation = lambda image, flipped: (
            occupied, 0.05)
        score_calls = {"count": 0}

        def occupancy_score(board, observed):
            score_calls["count"] += 1
            if score_calls["count"] == 1:
                return 4, 0.8, 0
            player.stop_event.set()
            return 0, 1.0, 0

        player._occupancy_board_score = occupancy_score
        player._rank_untracked_screen_sequence = lambda *args, **kwargs: (
            [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")],
            {"rights_conservative": True},
        )
        player._capture = lambda: frame
        player._save_resume_checkpoint = lambda reason: self.fail(
            "checkpoint must not be saved after stop")
        player._observer = None
        player.log = lambda message: None

        self.assertFalse(player._try_startup_legal_catchup_from_anchor(
            chess.Board(), frame, source="checkpoint", max_plies=5))
        self.assertEqual(player.board.fen(), chess.STARTING_FEN)


class TestDesktopWindowBoardSearch(unittest.TestCase):
    def test_detect_board_falls_back_to_desktop_when_launcher_is_foreground(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        class FakeInput:
            def window_identity(self):
                return 99, (0, 0, 500, 800)

            def window_rect(self, hwnd):
                return (100, 200, 800, 800)

        class FakeDetector:
            last_score = 88.0
            last_refine = {
                "checker": {
                    "rows": 8, "cols": 8,
                    "contrast": 70.0, "noise": 0.0,
                }
            }

            def __init__(self):
                self.shapes = []

            def find(self, frame, cancel_event=None):
                self.shapes.append(frame.shape[:2])
                if frame.shape[:2] == (900, 1200):
                    return BoardGeometry(240, 160, 320)
                return None

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.manual_left = None
        player.manual_top = None
        player.manual_size = None
        player.capture_left = 0
        player.capture_top = 0
        player.geom = None
        player._capture = lambda: np.zeros((900, 1200, 3), dtype=np.uint8)
        player.detector = FakeDetector()
        player.tracker = object()
        player.log = lambda message: None
        player._mark_progress = lambda label: None
        player._select_orientation = lambda: None
        player._save_geometry_cache = lambda frame, geom: None
        player._calibrate_input_coordinates = lambda force=False: None
        player._input_board_box = lambda: None
        player._ensure_control_window = lambda force=False: None
        player._capture_to_input_xy = lambda x, y: (round(x), round(y))
        player.flipped = False
        player.side = "white"

        def process_name(hwnd):
            return "python.exe" if hwnd == 99 else "chrome.exe"

        with patch.object(runtime, "NativeInput", FakeInput), \
                patch.object(runtime, "hwnd_process_name", side_effect=process_name), \
                patch.object(runtime, "hwnd_title", return_value="ChessNNUE"), \
                patch.object(runtime, "hwnd_at_point", return_value=77):
            self.assertTrue(player.detect_board())

        self.assertEqual(player.detector.shapes, [(900, 1200)])
        self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                         (240, 160, 320))
        self.assertEqual(player._detected_board_hwnd, 77)

    def test_downscaled_fallback_returns_original_screen_coordinates(self):
        colors = ((240, 224, 176), (176, 128, 96))
        for size in (480, 900):
            image = np.full((1600, 2560, 3), 60, dtype=np.uint8)
            left, top = 820, 300
            cell = size // 8
            for row in range(8):
                for column in range(8):
                    y = top + row * cell
                    x = left + column * cell
                    image[y:y + cell, x:x + cell] = colors[(row + column) % 2]
            detector = ScreenBoardDetector()

            geometry, meta = detector._dominant_color_checker_fallback(image)

            self.assertIsNotNone(geometry)
            self.assertEqual(meta.get("source"), "dominant-color-checker")
            self.assertLess(abs(geometry.left - left), 16)
            self.assertLess(abs(geometry.top - top), 16)
            self.assertLess(abs(geometry.size - size), 24)


class TestStopResponsiveBoardRecovery(unittest.TestCase):
    def test_board_recovery_exits_when_stop_arrives_during_detection(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player.detect_board = lambda: (player.stop_event.set() or True)
        player._park_cursor_before_position_sync = lambda: (_ for _ in ()).throw(
            AssertionError("stop must prevent startup position sync"))
        player.log = lambda message: None

        self.assertFalse(player._recover_board())

    def test_detector_receives_stop_event_and_exits_in_flight_scan(self):
        from unittest.mock import patch
        import screen_autoplay as runtime

        class FakeInput:
            def window_identity(self):
                return 99, (0, 0, 500, 800)

        class WaitingDetector:
            last_score = 0.0
            last_refine = {}

            def __init__(self):
                self.started = threading.Event()
                self.received_event = None

            def find(self, frame, cancel_event=None):
                self.received_event = cancel_event
                self.started.set()
                cancel_event.wait(1.0)
                return None

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player.manual_left = None
        player.manual_top = None
        player.manual_size = None
        player.capture_left = 0
        player.capture_top = 0
        player._capture = lambda: np.zeros((900, 1200, 3), dtype=np.uint8)
        player.detector = WaitingDetector()
        player.tracker = object()
        player.log = lambda message: None
        player.side = "white"
        player.flipped = False
        player.last_detection_log = time.monotonic()
        result = []

        with patch.object(runtime, "NativeInput", FakeInput), \
                patch.object(runtime, "hwnd_process_name", return_value="python.exe"), \
                patch.object(runtime.os, "name", "nt"):
            worker = threading.Thread(
                target=lambda: result.append(player.detect_board()))
            worker.start()
            self.assertTrue(player.detector.started.wait(1.0))
            player.stop_event.set()
            worker.join(1.0)

        self.assertFalse(worker.is_alive())
        self.assertIs(player.detector.received_event, player.stop_event)
        self.assertEqual(result, [False])

    def test_screen_detector_returns_after_stop_during_preprocessing(self):
        from unittest.mock import patch

        detector = ScreenBoardDetector()
        cancel_event = threading.Event()
        preprocessing_started = threading.Event()
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        result = []

        def wait_for_stop(_frame):
            preprocessing_started.set()
            cancel_event.wait(1.0)
            return np.zeros((128, 128), dtype=np.uint8)

        with patch.object(detector, "_get_optimal_map", side_effect=wait_for_stop):
            worker = threading.Thread(
                target=lambda: result.append(
                    detector.find(frame, cancel_event=cancel_event)))
            worker.start()
            self.assertTrue(preprocessing_started.wait(1.0))
            cancel_event.set()
            worker.join(1.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [None])


class TestShiftedGeometryRejected(unittest.TestCase):
    def test_startup_cursor_parks_outside_visible_board(self):
        import screen_autoplay as _sa
        cursor = {"position": None}

        class FakeInput:
            def window_rect(self, hwnd):
                return (0, 0, 900, 800)

            def move_to(self, x, y):
                cursor["position"] = (x, y)

            def verify_cursor(self, x, y, tol=3):
                point = cursor["position"]
                return point is not None and abs(point[0] - x) <= tol and abs(point[1] - y) <= tol

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.game_mode = "AUTO_PLAY"
        player.dry_click = False
        player.hint_mode = False
        player.geom = BoardGeometry(100, 100, 384)
        player.flipped = False
        messages = []
        player.log = messages.append
        saved_hit = _sa.hwnd_at_point
        saved_input = _sa.NativeInput
        saved_os_name = _sa.os.name
        _sa.hwnd_at_point = lambda x, y: 424242
        _sa.NativeInput = FakeInput
        _sa.os.name = "nt"
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved_hit)
        self.addCleanup(setattr, _sa, "NativeInput", saved_input)
        self.addCleanup(setattr, _sa.os, "name", saved_os_name)
        point = player._park_cursor_before_position_sync()
        self.assertIsNotNone(point)
        self.assertFalse(100 <= point[0] < 484 and 100 <= point[1] < 484)
        self.assertTrue(any("startup pointer parked outside board" in item for item in messages))

    def test_startup_refuses_capture_when_board_is_partly_occluded(self):
        import screen_autoplay as _sa
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.game_mode = "AUTO_PLAY"
        player.dry_click = False
        player.hint_mode = False
        player.geom = BoardGeometry(100, 100, 384)
        player.flipped = False
        player.stop_event = threading.Event()
        player.last_detection_log = 0.0
        messages = []
        player.log = messages.append
        player.detect_board = lambda: True
        player._get_current_sample = lambda: (_ for _ in ()).throw(
            AssertionError("must not capture a board with an unparked cursor"))
        saved_hit = _sa.hwnd_at_point
        saved_os_name = _sa.os.name
        saved_input = _sa.NativeInput
        _sa.hwnd_at_point = lambda x, y: x // 200
        _sa.os.name = "nt"
        self.addCleanup(setattr, _sa, "hwnd_at_point", saved_hit)
        self.addCleanup(setattr, _sa.os, "name", saved_os_name)
        self.addCleanup(setattr, _sa, "NativeInput", saved_input)
        self.assertFalse(player._recover_board())
        self.assertTrue(any("refusing position sync" in item for item in messages))

        class FakeInput:
            def window_rect(self, hwnd):
                return (0, 0, 900, 800)

            def move_to(self, x, y):
                self.position = (x, y)

            def verify_cursor(self, x, y, tol=3):
                return abs(self.position[0] - x) <= tol and abs(self.position[1] - y) <= tol

        _sa.NativeInput = FakeInput
        _sa.hwnd_at_point = lambda x, y: 424242
        player.geom = BoardGeometry(100, 100, 384)
        self.assertIsInstance(player._park_cursor_before_position_sync(), tuple)

    def test_real_roi_checker_rows_below_eight(self):
        img, _ = load_shifted_roi()
        self.assertEqual((img.shape[1], img.shape[0]), (904, 904))
        detector = ScreenBoardDetector()
        opt = detector._get_optimal_map(img[:, :, :3])
        cells = detector._sample_cells(opt, 0, 0, 904)
        _, fit = detector._checker_fit(cells)
        self.assertLess(int(fit.get("rows", 0)), 8)
        self.assertGreaterEqual(int(fit.get("cols", 0)), 8)

    def test_stale_hint_rejected(self):
        img, _ = load_shifted_roi()
        frame = full_screen_with_board(img, at=(SHIFTED_RECT[0], SHIFTED_RECT[1]))
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.detector = ScreenBoardDetector()
        player.log = lambda m: None
        player._geometry_cache_path = None
        found = player._fast_geometry_hint(frame)
        self.assertIsNone(found)

    def test_full_search_scores_shifted_rect_weak(self):
        img, _ = load_shifted_roi()
        frame = full_screen_with_board(img, at=(SHIFTED_RECT[0], SHIFTED_RECT[1]))
        detector = ScreenBoardDetector()
        found = detector.find(np.ascontiguousarray(frame[:, :, :3]))
        if found is not None:
            self.assertLess(float(detector.last_score), 900.0)
            fit = detector._checker_fit(
                detector._sample_cells(detector._get_optimal_map(
                    frame[found.top:found.top + found.size,
                          found.left:found.left + found.size, :3]), 0, 0, found.size))[1]
            self.assertLess(int(fit.get("rows", 0)), 8)

    def test_full_search_finds_complete_board(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(300, 400))
        detector = ScreenBoardDetector()
        found = detector.find(np.ascontiguousarray(frame[:, :, :3]))
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(int(found.left) - 300), 12)
        self.assertLessEqual(abs(int(found.top) - 400), 12)
        self.assertLessEqual(abs(int(found.size) - 904), 16)
        fit = detector._checker_fit(
            detector._sample_cells(detector._get_optimal_map(
                frame[found.top:found.top + found.size,
                      found.left:found.left + found.size, :3]), 0, 0, found.size))[1]
        self.assertEqual(int(fit.get("rows", 0)), 8)
        self.assertEqual(int(fit.get("cols", 0)), 8)
        self.assertGreaterEqual(float(detector.last_score), 900.0 * 0.2)

    def test_startpos_occupancy_miss_signature_locked(self):
        import json
        meta = json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))
        self.assertEqual(meta["diff"], 18)
        self.assertAlmostEqual(meta["jaccard"], 0.55, places=2)
        self.assertIn("a7", meta["missing"])
        self.assertIn("a3", meta["extra"])

    def test_startpos_proof_rejects_shifted_roi(self):
        img, _ = load_shifted_roi()
        from screen_autoplay import faststart_proof
        self.assertIsNone(faststart_proof(img, False, "white"))
        self.assertIsNone(faststart_proof(img, True, "black"))


class TestStagnationEscalation(unittest.TestCase):
    def _player(self):
        import tempfile
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player._startpos_miss_sig = "18:0.550:a7,b7,c1,c7,d7,e7,f1,f7:a3,b3,c3,d3,e3,f3,g3,h3"
        player._startpos_miss_count = 3
        player._startpos_forced_at = 0.0
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.write(b'{"screen_w": 2560, "screen_h": 1600, "left": 288, "top": 503, "size": 904}')
        tmp.close()
        from pathlib import Path as _P
        player._geometry_cache_path = _P(tmp.name)
        player._cache_path_to_clean = tmp.name
        calls = []
        player._force_board_redetect = lambda reason: calls.append(reason) or True
        player._redetect_calls = calls
        return player

    def test_second_identical_miss_forces_redetect(self):
        player = self._player()
        now = time.monotonic()
        redetects, started = player._startup_stagnation_step(now, 0, now - 20.0)
        self.assertEqual(redetects, 1)
        self.assertEqual(started, now)
        self.assertEqual(player._redetect_calls, ["startup-miss-stagnant"])
        from pathlib import Path as _P
        self.assertFalse(_P(player._cache_path_to_clean).exists())

    def test_throttle_and_fresh_signature(self):
        player = self._player()
        now = time.monotonic()
        player._startup_stagnation_step(now, 0, now - 20.0)
        redetects, started = player._startup_stagnation_step(now + 1.0, 1, now)
        self.assertEqual(redetects, 1)
        self.assertEqual(len(player._redetect_calls), 1)
        player._startpos_miss_sig = "different"
        player._startpos_miss_count = 1
        redetects, started = player._startup_stagnation_step(now + 10.0, 1, now)
        self.assertEqual(redetects, 1)
        self.assertEqual(len(player._redetect_calls), 1)

    def test_midgame_occupancy_miss_keeps_valid_geometry(self):
        player = self._player()
        player._startpos_miss_sig = "26:0.316:a1,a2,a7,a8,b1,b8,c2,c7:a3,a6,d3,d4,e5,e6"
        now = time.monotonic()
        redetects, started = player._startup_stagnation_step(
            now, 0, now - 20.0)
        self.assertEqual((redetects, started), (0, now - 20.0))
        self.assertEqual(player._redetect_calls, [])
        from pathlib import Path as _P
        self.assertTrue(_P(player._cache_path_to_clean).exists())

    def test_geometry_watchdog_ignores_position_proof_failures(self):
        player = self._player()
        player._bootstrap_last_block_reason = "live-midgame-not-proven-yet"
        self.assertFalse(player._startup_geometry_unavailable())
        player._bootstrap_last_block_reason = "startup-proof-timeout"
        self.assertFalse(player._startup_geometry_unavailable())
        player._bootstrap_last_block_reason = "capture-failed"
        self.assertTrue(player._startup_geometry_unavailable())

    def test_grid_overlay_written(self):
        import os
        import tempfile
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player._occ_debug_last_at = 0.0
        player.geom = BoardGeometry(0, 0, 904)
        player.flipped = False
        img, _ = load_shifted_roi()
        frame = np.zeros((904, 904, 4), np.uint8)
        frame[:, :, :3] = img
        with tempfile.TemporaryDirectory() as tmp:
            with patch("screen_autoplay._autoplay_diagnostic_session_dir",
                          return_value=Path(tmp) / "reports" / "diagnostics"
                          / "autoplay" / "session-test"), \
                    patch.dict(os.environ,
                               {"CHESSNNUE_CAPTURE_DIAGNOSTICS": "1"}):
                player._save_occupancy_debug(frame, {"reason": "test"})
            grids = sorted((Path(tmp) / "reports" / "diagnostics"
                            / "autoplay" / "session-test")
                            .glob("occ_*_grid.png"))
            self.assertTrue(grids)
            overlay = cv2.imread(str(grids[-1]))
            self.assertIsNotNone(overlay)
            self.assertEqual((overlay.shape[1], overlay.shape[0]), (904, 904))


class TestFastSamplingEquivalence(unittest.TestCase):
    def test_sample_cells_matches_slow(self):
        import numpy as _np
        rng = _np.random.default_rng(7)
        img = rng.integers(0, 255, (1600, 2560), dtype=_np.uint8)
        for box in ((288, 487, 904), (0, 0, 160), (2000, 1200, 300)):
            x, y, s = box
            fast = ScreenBoardDetector._sample_cells(img, x, y, s)
            slow = ScreenBoardDetector._sample_cells_slow(img, x, y, s)
            self.assertIsNotNone(fast)
            self.assertIsNotNone(slow)
            self.assertLess(
                float(_np.abs(fast.astype(_np.float64) - slow.astype(_np.float64)).max()),
                1e-3)

    def test_sample_cells_padded_path_matches(self):
        import numpy as _np
        rng = _np.random.default_rng(9)
        img = rng.integers(0, 255, (1600, 2560), dtype=_np.uint8)
        pad, prad = ScreenBoardDetector._padded_once(img)
        self.assertIsNotNone(pad)
        for box in ((288, 487, 904), (100, 100, 64)):
            x, y, s = box
            a = ScreenBoardDetector._sample_cells(img, x, y, s)
            b = ScreenBoardDetector._sample_cells(img, x, y, s, _pad=pad, _prad=prad)
            self.assertLess(
                float(_np.abs(a.astype(_np.float64) - b.astype(_np.float64)).max()),
                1e-3)

    def test_checker_fit_matches_reference(self):
        import numpy as _np
        rng = _np.random.default_rng(11)
        for _ in range(30):
            cells = rng.integers(0, 255, (8, 8)).astype(_np.float32)
            _, fit = ScreenBoardDetector._checker_fit(cells)
            even = sorted(float(v) for r in range(8) for c in range(8)
                          for v in [cells[r, c]] if (r + c) % 2 == 0)
            odd = sorted(float(v) for r in range(8) for c in range(8)
                         for v in [cells[r, c]] if (r + c) % 2 == 1)
            me = float(_np.median(_np.asarray(even, dtype=_np.float32)))
            mo = float(_np.median(_np.asarray(odd, dtype=_np.float32)))
            self.assertAlmostEqual(fit["contrast"], abs(me - mo), places=4)

    def test_board_score_reuse_matches_resample(self):
        import numpy as _np
        rng = _np.random.default_rng(13)
        img = rng.integers(0, 255, (1600, 2560), dtype=_np.uint8)
        cells = ScreenBoardDetector._sample_cells(img, 288, 487, 904)
        a = ScreenBoardDetector._board_score(img, 288, 487, 904, cells)
        b = ScreenBoardDetector._board_score(img, 288, 487, 904)
        self.assertAlmostEqual(a, b, places=6)


class TestFastStartCache(unittest.TestCase):
    def _player_with_cache(self, box):
        import json as _json
        import tempfile
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.detector = ScreenBoardDetector()
        player.log = lambda m: None
        player._geometry_cache_path = None
        player._recover_iters = 1
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.write(_json.dumps({"screen_w": 2560, "screen_h": 1600,
                               "left": box[0], "top": box[1],
                               "size": box[2]}).encode("utf-8"))
        tmp.close()
        from pathlib import Path as _P
        player._geometry_cache_path = _P(tmp.name)
        player._cache_path_to_clean = tmp.name
        return player

    def test_cache_hit_exact_box(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(300, 400))
        player = self._player_with_cache((300, 400, 904))
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNotNone(found)
        self.assertEqual((found.left, found.top, found.size), (300, 400, 904))

    def test_shared_hint_cache_hit_exact_box(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(300, 400))
        player = self._player_with_cache((300, 400, 904))
        player._shared_geometry_cache_path = player._geometry_cache_path
        player._geometry_cache_path = None
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNotNone(found)
        self.assertEqual((found.left, found.top, found.size), (300, 400, 904))

    def test_shared_hint_cache_rejects_nonboard_screen(self):
        player = self._player_with_cache((300, 400, 904))
        player._shared_geometry_cache_path = player._geometry_cache_path
        player._geometry_cache_path = None
        frame = np.full((720, 1280, 3), 25, np.uint8)
        try:
            found = player._fast_geometry_hint(frame)
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNone(found)

    def test_local_search_finds_drifted_board(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(332, 384))
        player = self._player_with_cache((300, 400, 904))
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(int(found.left) - 332), 24)
        self.assertLessEqual(abs(int(found.top) - 384), 24)

    def test_coarse_hint_is_refined_to_board_grid(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(288, 469))
        player = self._player_with_cache((288, 503, 904))
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNotNone(found)
        self.assertLessEqual(abs(int(found.left) - 288), 4)
        self.assertLessEqual(abs(int(found.top) - 469), 2)
        self.assertEqual(int(found.size), 904)

    def test_stale_screen_size_cache_ignored(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(300, 400))
        player = self._player_with_cache((300, 400, 904))
        import json as _json
        from pathlib import Path as _P
        _P(player._geometry_cache_path).write_text(_json.dumps(
            {"screen_w": 1920, "screen_h": 1080,
             "left": 300, "top": 400, "size": 904}), encoding="utf-8")
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNone(found)

    def test_local_search_skipped_late_iterations(self):
        board_img = synth_board_image(904)
        frame = full_screen_with_board(board_img, at=(332, 384))
        player = self._player_with_cache((300, 400, 904))
        player._recover_iters = 99
        try:
            found = player._fast_geometry_hint(
                np.ascontiguousarray(frame[:, :, :3]))
        finally:
            import os as _os
            try:
                _os.unlink(player._cache_path_to_clean)
            except Exception:
                pass
        self.assertIsNone(found)


class TestOllamaGate(unittest.TestCase):
    def test_review_skipped_when_unreachable(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.ollama_mode = "smart"
        player._ollama_adviser = SimpleNamespace(model_available=lambda: [])
        player._ollama_reachable = False
        player._ollama_disabled_until = 0.0
        player._ollama_skip_logged = True
        player.latency = {}
        player.log = lambda m: None
        move = chess.Move.from_uci("e2e4")
        out = player._ollama_review_move(chess.Board(), SimpleNamespace(), move)
        self.assertEqual(out, move)
        self.assertEqual(player.latency.get("ollama_ms"), 0.0)


class TestVersionMemo(unittest.TestCase):
    def test_stockfish_default_hash_is_bounded(self):
        import inspect
        import screen_autoplay as _sa
        default = inspect.signature(
            _sa.ScreenAutoPlayer.__init__).parameters["stockfish_hash_mb"].default
        self.assertEqual(default, _sa.DEFAULT_STOCKFISH_HASH_MB)
        self.assertLessEqual(default, 512)

    def test_memo_populated_and_stable(self):
        from tests.runtime_assets import require_checkpoints
        require_checkpoints("models/v15_100m_a01.pt")
        from engine import capabilities as _cap
        p = "models/v15_100m_a01.pt"
        v1 = _cap.version_for_model_path(p)
        self.assertEqual(v1, "15.0")
        self.assertTrue(any(k[0].endswith("v15_100m_a01.pt")
                            for k in _cap._version_memo))
        v2 = _cap.version_for_model_path(p)
        self.assertEqual(v1, v2)

    def test_engine_tag_does_not_resolve_full_checkpoint_metadata(self):
        from unittest.mock import patch
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._think_engine = None
        player.model_path = "models/v15_100m_a01.pt"
        with patch("engine.capabilities.version_for_model_path",
                   side_effect=AssertionError("slow resolver must not run")) as resolver:
            self.assertEqual(player._engine_tag(), "v15_100m_a01")
            resolver.assert_not_called()


class TestNativeOptionalDep(unittest.TestCase):
    def test_fast_evaluate_without_numba(self):
        import builtins
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "numba" or name.startswith("numba."):
                raise ImportError("blocked-for-test")
            return real_import(name, *args, **kwargs)

        import sys
        saved = dict(sys.modules)
        for key in [k for k in sys.modules if k == "numba" or k.startswith("numba.")]:
            del sys.modules[key]
        for key in [k for k in sys.modules if k.startswith("engine.fast_evaluate")]:
            del sys.modules[key]
        builtins.__import__ = blocked
        try:
            import engine.fast_evaluate as fe
            self.assertFalse(fe.HAS_NUMBA)
        finally:
            builtins.__import__ = real_import
            for key in [k for k in list(sys.modules) if k.startswith("engine.fast_evaluate")]:
                del sys.modules[key]
            sys.modules.update(saved)


if __name__ == "__main__":
    unittest.main()
