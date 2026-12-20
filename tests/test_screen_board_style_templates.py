import os
import unittest
import threading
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
    ScreenSampler,
)
from screen_vision import BoardReconstructor, LABELS, PieceRecognizer


class BoardStyleShapeTemplateTests(unittest.TestCase):
    def setUp(self):
        self.player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)

    def test_brown_opening_corrects_orientation_without_changing_player_side(self):
        image = cv2.imread(str(Path(__file__).resolve().parent / "fixtures"
                               / "brown_outline_reference_121.png"))
        self.assertIsNotNone(image)
        cell = 121
        file_e = slice(3 * cell, 4 * cell)
        image[3 * cell:4 * cell, file_e] = image[cell:2 * cell, file_e]
        image[cell:2 * cell, file_e] = image[5 * cell:6 * cell, file_e]
        player = self.player
        player.geom = BoardGeometry(0, 0, 8 * cell)
        player.sampler = ScreenSampler(player.geom, False)
        player.flipped = False
        player.side = player.side_mode = "white"
        player.recognizer = PieceRecognizer(confirm_frames=2)
        player.reconstructor = BoardReconstructor()
        player.log = lambda message: None
        player.board = chess.Board()
        player.stop_event = threading.Event()

        self.assertTrue(player._sync_opening_orientation(image))
        self.assertTrue(player.flipped)
        self.assertEqual(player.side, "white")
        opening = player._opening_from_live_occupancy(image)
        expected = chess.Board()
        expected.push_uci("e2e4")
        self.assertEqual(opening["board"].fen(), expected.fen())

    def test_green_reference_pieces_after_real_moves_at_two_scales(self):
        image = cv2.imread(str(Path(__file__).resolve().parent / "fixtures"
                               / "green_silhouette_reference_ranks.png"))
        self.assertIsNotNone(image)
        palette = np.asarray(((150, 194, 165), (104, 143, 88)), dtype=np.uint8)
        board = chess.Board()
        tiles = {}
        occupied = {}
        for row, rank in enumerate((1, 0, 6, 7)):
            for col in range(8):
                square = chess.square(col if row < 2 else 7 - col, rank)
                tile = image[row * 128:(row + 1) * 128, col * 128:(col + 1) * 128]
                tiles[square] = tile
                occupied[square] = square
        for uci in ("e2e4", "d7d5", "e4d5", "g8f6", "g1f3"):
            move = chess.Move.from_uci(uci)
            occupied[move.to_square] = occupied.pop(move.from_square)
            board.push(move)

        for cell, flipped in ((128, False), (90, True)):
            with self.subTest(cell=cell, flipped=flipped):
                geometry = BoardGeometry(0, 0, 8 * cell)
                frame = np.empty((8 * cell, 8 * cell, 3), dtype=np.uint8)
                for row in range(8):
                    for col in range(8):
                        square = ScreenSampler.visual_to_square(row, col, flipped)
                        bg = palette[(row + col) % 2]
                        dest = frame[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
                        original = occupied.get(square)
                        if original is None:
                            dest[:] = bg
                        else:
                            tile = tiles[original].copy()
                            old_bg = palette[(7 - chess.square_rank(original)
                                              + chess.square_file(original)) % 2]
                            bg_mask = np.max(np.abs(tile.astype(np.int16) - old_bg), axis=2) < 15
                            tile[bg_mask] = bg
                            dest[:] = cv2.resize(tile, (cell, cell), interpolation=cv2.INTER_AREA)

                player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
                player.geom = geometry
                player.flipped = flipped
                player.sampler = ScreenSampler(geometry, flipped)
                player.side = "black" if flipped else "white"
                player.board = chess.Board()
                player.recognizer = PieceRecognizer(confirm_frames=2)
                player.reconstructor = BoardReconstructor()
                player.log = lambda message: None
                player.metrics = {}
                player._vision_debug_enabled = False
                theme = player._board_theme_signature(frame)
                self.assertTrue(player._board_style_theme_same(
                    theme, "144,192,160|96,144,96|128"))
                bank = player._load_template_bank(frame)
                self.assertEqual(set(player._green_silhouette_piece_bank), set(LABELS))
                self.assertEqual(set(bank), set(LABELS))
                template_board, diag = player._screen_only_template_board(frame, turn_hint=board.turn)
                self.assertIsNotNone(template_board, diag)
                self.assertEqual(template_board.board_fen(), board.board_fen(), diag)
                for _ in range(2):
                    recognized = player._reconstruct(frame.copy(), board.turn)
                self.assertIsNotNone(recognized.board, recognized)
                self.assertEqual(recognized.board.board_fen(), board.board_fen())
                self.assertEqual(recognized.board.turn, board.turn)

    def test_green_180_templates_load_and_classify_every_sample(self):
        theme = "144,192,160|96,144,96|128"
        templates = self.player._board_style_shape_templates(theme)
        self.assertIsNotNone(templates)
        self.assertEqual(set(templates), set(LABELS))
        recognizer = PieceRecognizer(confirm_frames=2)
        self.assertTrue(recognizer.calibrate_image_templates(templates))
        for label in LABELS:
            self.assertGreater(len(templates[label]), 0)
            for sample in templates[label]:
                actual, confidence = recognizer._nearest_image(sample)
                self.assertEqual(actual, label)
                self.assertGreaterEqual(confidence, 0.75)

    def test_green_180_templates_are_not_loaded_for_another_theme(self):
        templates = self.player._board_style_shape_templates(
            "192,160,128|112,144,192|128")
        self.assertIsNone(templates)

    def test_green_180_templates_scale_to_the_same_board_skin(self):
        templates = self.player._board_style_shape_templates(
            "144,192,160|96,144,96|96")
        self.assertIsNotNone(templates)

    def test_outline_skin_seed_reconstructs_saved_midgame_at_both_scales(self):
        root = Path(__file__).resolve().parents[1]
        expected = chess.Board(
            "2r1b3/1p2kpQ1/p3p3/4r3/3R4/P2B4/1P3PPP/2R3K1 w - - 0 1")
        for name in (
                "lichess_brown_outline_64.png",
                "lichess_brown_outline_136.png"):
            with self.subTest(frame=name):
                image = cv2.imread(str(root / "tests" / "fixtures" / name))
                self.assertIsNotNone(image)
                self.player.geom = BoardGeometry(0, 0, image.shape[1])
                self.player.flipped = True
                self.player.sampler = ScreenSampler(
                    self.player.geom, flipped=True)
                self.player.board = chess.Board()
                self.player._template_bank_path = None
                self.player._builtin_template_bank_cache = None
                self.player.log = lambda message: None
                board, diag = self.player._screen_only_template_board(image)
                self.assertIsNotNone(board)
                self.assertEqual(board.board_fen(), expected.board_fen())
                self.assertEqual(diag["weak"], 0)
                self.assertIsNone(diag["repaired"])

    def test_outline_skin_seed_requires_matching_occupancy_and_scale(self):
        image = cv2.imread(str(
            Path(__file__).resolve().parent / "fixtures"
            / "lichess_brown_outline_136.png"))
        self.assertIsNotNone(image)
        self.player.geom = BoardGeometry(0, 0, image.shape[1])
        self.player.flipped = True
        self.player.sampler = ScreenSampler(self.player.geom, flipped=True)
        theme = "176,224,240|96,128,176|136"
        with patch.object(
                self.player, "_live_occ_for_orientation",
                return_value=({chess.E4}, 0.1)):
            self.assertEqual(
                self.player._screen_skin_seed_bank(image, theme), {})
        self.assertEqual(
            self.player._screen_skin_seed_bank(
                image, "176,224,240|96,128,176|64"), {})

    def test_outline_seed_commits_proven_live_snapshot(self):
        image = cv2.imread(str(
            Path(__file__).resolve().parent / "fixtures"
            / "lichess_brown_outline_136.png"))
        self.assertIsNotNone(image)
        self.player.geom = BoardGeometry(0, 0, image.shape[1])
        self.player.flipped = True
        self.player.sampler = ScreenSampler(self.player.geom, flipped=True)
        self.player.side = "black"
        self.player._preferred_flipped_for_side = lambda: True
        self.player.board = chess.Board()
        self.player.stop_event = threading.Event()
        self.player._template_bank_path = None
        self.player._builtin_template_bank_cache = None
        self.player._capture = lambda: image
        self.player._save_resume_checkpoint = lambda *args, **kwargs: None
        self.player.log = lambda message: None
        accepted = self.player._try_midgame_direct_screen_sync(
            image, relaxed=True)
        self.assertTrue(accepted)
        self.assertEqual(
            self.player.board.board_fen(),
            "2r1b3/1p2kpQ1/p3p3/4r3/3R4/P2B4/1P3PPP/2R3K1")
        self.assertTrue(self.player._screen_state_verified)
        self.assertTrue(self.player._resume_source.startswith(
            "live-midgame-snapshot"))

    def test_impossible_template_falls_back_to_full_vision_on_resume(self):
        image = cv2.imread(str(Path(__file__).resolve().parent / "fixtures"
                               / "lichess_brown_outline_136.png"))
        player = self.player
        expected = chess.Board(
            "2r1b3/1p2kpQ1/p3p3/4r3/3R4/P2B4/1P3PPP/2R3K1 w - - 0 1")
        invalid = chess.Board(
            "r1q2rk1/pppb1ppp/2np4/3NbP2/4P3/8/PPP3PP/1KBRqb1R w - - 0 1")
        player.geom = BoardGeometry(0, 0, image.shape[1])
        player.flipped = True
        player.sampler = ScreenSampler(player.geom, flipped=True)
        player.side = "black"
        player.board = chess.Board()
        player.stop_event = threading.Event()
        player._capture = image.copy
        player._save_resume_checkpoint = lambda *a, **k: None
        player.log = lambda message: None
        player._live_occ_for_orientation = lambda frame, flipped: (
            set(expected.piece_map()), 9.0)
        player._infer_turn_from_highlights = lambda *a, **k: (None, {})
        player._startup_window_turn_hint = lambda: chess.WHITE
        player._screen_only_template_board = lambda frame: (invalid, {
            "weak": 0, "mean_distance": 4.0, "occupied_p90_distance": 8.0})
        player._reconstruct = lambda frame, turn: SimpleNamespace(
            board=expected.copy() if turn == chess.WHITE else None,
            confidence=0.99)

        self.assertTrue(player._try_midgame_direct_screen_sync(
            image, require_exact=True))
        self.assertEqual(player.board.board_fen(), expected.board_fen())
        self.assertFalse(player._turn_uncertain)
        self.assertIn({"source": "board-window-turn"}, player._turn_uncertain_evidence)

    def test_cursor_occlusion_repair_recovers_midgame_queen_color(self):
        image = cv2.imread(str(
            Path(__file__).resolve().parent / "fixtures"
            / "chesscom_brown_cursor_occlusion_896.png"))
        self.assertIsNotNone(image)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(0, 0, image.shape[1])
        player.flipped = False
        player.sampler = ScreenSampler(player.geom, flipped=False)
        player.board = chess.Board()
        player.hint_mode = True
        player._template_bank_path = None
        player._builtin_template_bank_cache = None
        player._cursor_square_for_current_pointer = lambda: chess.E2
        player.log = lambda message: None

        board, diag = player._screen_only_template_board(image)

        self.assertIsNotNone(board)
        self.assertEqual(
            board.board_fen(),
            "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/1b2P3/2N2N2/"
            "PPPPQPPP/R1B1K2R")
        repaired = str(diag["repaired"])
        self.assertTrue(repaired.startswith("material-inventory:"))
        self.assertIn("e2:q->Q", repaired)
        self.assertIn("g8:K->k", repaired)

    def test_cursor_occlusion_repair_allows_relaxed_live_midgame_join(self):
        image = cv2.imread(str(
            Path(__file__).resolve().parent / "fixtures"
            / "chesscom_brown_cursor_occlusion_896.png"))
        self.assertIsNotNone(image)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(0, 0, image.shape[1])
        player.flipped = False
        player.sampler = ScreenSampler(player.geom, flipped=False)
        player.board = chess.Board()
        player.side = "white"
        player.hint_mode = True
        player._preferred_flipped_for_side = lambda: False
        player.stop_event = threading.Event()
        player._template_bank_path = None
        player._builtin_template_bank_cache = None
        player._cursor_square_for_current_pointer = lambda: chess.E2
        player._capture = lambda: image
        player._save_resume_checkpoint = lambda *args, **kwargs: None
        player.log = lambda message: None

        accepted = player._try_midgame_direct_screen_sync(
            image, relaxed=True)

        self.assertTrue(accepted)
        self.assertEqual(
            player.board.board_fen(),
            "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/1b2P3/2N2N2/"
            "PPPPQPPP/R1B1K2R")
        self.assertTrue(player._screen_state_verified)
        self.assertEqual(player.board.turn, chess.WHITE)

    def test_full_material_repair_joins_live_midgame_without_cursor_overlay(self):
        image = cv2.imread(str(
            Path(__file__).resolve().parent / "fixtures"
            / "chesscom_brown_midgame_castled_903.png"))
        self.assertIsNotNone(image)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(0, 0, image.shape[1])
        player.flipped = False
        player.sampler = ScreenSampler(player.geom, flipped=False)
        player.board = chess.Board()
        player.side = "white"
        player.hint_mode = True
        player._preferred_flipped_for_side = lambda: False
        player.stop_event = threading.Event()
        player._template_bank_path = None
        player._builtin_template_bank_cache = None
        player._cursor_square_for_current_pointer = lambda: None
        player._capture = lambda: image
        player._save_resume_checkpoint = lambda *args, **kwargs: None
        player.log = lambda message: None

        board, diag = player._screen_only_template_board(image)
        self.assertIsNotNone(board)
        self.assertEqual(
            board.board_fen(),
            "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/1b2P3/2N2N2/"
            "PPPPQPPP/R1B1K2R")
        self.assertTrue(str(diag["repaired"]).startswith(
            "material-inventory:"))
        repairs = set(diag["repaired_squares"])
        self.assertTrue({"e2", "g8"} <= repairs <= {"a2", "e2", "g8", "h1"})

        accepted = player._try_midgame_direct_screen_sync(
            image, relaxed=True)

        self.assertTrue(accepted)
        self.assertEqual(player.board.board_fen(), board.board_fen())
        self.assertEqual(player.board.turn, chess.WHITE)
        self.assertTrue(player._screen_state_verified)

    def test_green_cream_coordinate_skin_detects_and_reconstructs_move(self):
        root = Path(__file__).resolve().parents[1]
        image = cv2.imread(str(
            root / "tests" / "fixtures"
            / "green_cream_coordinates_160.png"), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(image)
        detector = ScreenBoardDetector()
        geometry = detector.find(image)
        self.assertIsNotNone(geometry)
        self.assertLessEqual(abs(geometry.left - 3), 3)
        self.assertLessEqual(abs(geometry.top - 15), 3)
        self.assertLessEqual(abs(geometry.size - 1296), 4)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = geometry
        player.flipped = True
        player.sampler = ScreenSampler(geometry, flipped=True)
        player.recognizer = PieceRecognizer(confirm_frames=2)
        player.reconstructor = BoardReconstructor()
        player.board = chess.Board()
        player.side = "black"
        player.log = lambda message: None
        player.metrics = {}
        player._vision_debug_enabled = False
        theme = player._board_theme_signature(image)
        self.assertEqual(theme, "208,240,240|80,144,112|160")
        templates = player._board_style_shape_templates(theme)
        self.assertIsNotNone(templates)
        self.assertEqual(set(templates), set(LABELS))
        wrong_theme = player._board_style_shape_templates(
            "192,160,128|112,144,192|160")
        self.assertTrue(wrong_theme is None)

        scaled = cv2.resize(
            image, None, fx=0.99, fy=0.99, interpolation=cv2.INTER_AREA)
        scaled_geometry = ScreenBoardDetector().find(scaled)
        self.assertIsNotNone(scaled_geometry)
        scaled_templates = player._board_style_shape_templates(
            player._board_theme_signature(scaled))
        scaled_recognizer = PieceRecognizer(confirm_frames=2)
        self.assertTrue(
            scaled_recognizer.calibrate_image_templates(scaled_templates))
        scaled_images = ScreenSampler(
            scaled_geometry, flipped=True).piece_shape_images(scaled)
        for square in chess.SQUARES:
            detected, _confidence = scaled_recognizer._nearest_image(
                scaled_images[square])
            piece = chess.Board().piece_at(square)
            expected_label = piece.symbol() if piece else "empty"
            self.assertEqual(detected, expected_label, chess.square_name(square))

        initial = None
        for _ in range(2):
            initial = player._reconstruct(image.copy(), chess.WHITE)
        self.assertIsNotNone(initial)
        self.assertIsNotNone(initial.board)
        self.assertTrue(initial.board.is_valid())
        self.assertEqual(initial.board.board_fen(), chess.Board().board_fen())

        def square_box(square):
            col = 7 - chess.square_file(square)
            row = chess.square_rank(square)
            x1 = int(geometry.left + col * geometry.square)
            y1 = int(geometry.top + row * geometry.square)
            x2 = int(geometry.left + (col + 1) * geometry.square)
            y2 = int(geometry.top + (row + 1) * geometry.square)
            return x1, y1, x2, y2

        source = square_box(chess.E2)
        destination = square_box(chess.E4)
        empty = square_box(chess.G4)
        moved = image.copy()
        empty_cell = image[empty[1]:empty[3], empty[0]:empty[2]].copy()
        pawn_cell = image[source[1]:source[3], source[0]:source[2]].copy()
        moved[source[1]:source[3], source[0]:source[2]] = empty_cell
        moved[destination[1]:destination[3],
              destination[0]:destination[2]] = pawn_cell

        after_move = None
        for _ in range(2):
            after_move = player._reconstruct(moved.copy(), chess.BLACK)
        self.assertIsNotNone(after_move)
        self.assertIsNotNone(after_move.board)
        expected = chess.Board()
        expected.push_uci("e2e4")
        self.assertTrue(after_move.board.is_valid())
        self.assertEqual(after_move.board.board_fen(), expected.board_fen())
        self.assertEqual(after_move.board.turn, chess.BLACK)

    def test_green_cream_window_capture_piece_variant_reconstructs(self):
        root = Path(__file__).resolve().parents[1]
        image = cv2.imread(str(
            root / "tests" / "fixtures"
            / "green_cream_coordinates_window_board.png"),
            cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(image)
        geometry = ScreenBoardDetector().find(image)
        self.assertIsNotNone(geometry)

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = geometry
        player.flipped = True
        player.sampler = ScreenSampler(geometry, flipped=True)
        player.recognizer = PieceRecognizer(confirm_frames=2)
        player.reconstructor = BoardReconstructor()
        player.board = chess.Board()
        player.side = "black"
        player.log = lambda message: None
        player.metrics = {}
        player._vision_debug_enabled = False
        theme = player._board_theme_signature(image)
        templates = player._board_style_shape_templates(theme)
        self.assertIsNotNone(templates)
        self.assertTrue(player.recognizer.calibrate_image_templates(templates))

        shapes = player.sampler.piece_shape_images(image)
        for square in chess.SQUARES:
            detected, _confidence = player.recognizer._nearest_image(
                shapes[square])
            piece = chess.Board().piece_at(square)
            expected_label = piece.symbol() if piece else "empty"
            self.assertEqual(detected, expected_label,
                             chess.square_name(square))

        result = None
        for _ in range(2):
            result = player._reconstruct(image.copy(), chess.WHITE)
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.board)
        self.assertTrue(result.board.is_valid())
        self.assertEqual(result.board.board_fen(), chess.Board().board_fen())

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_hint_mode_accepts_discord_activity_board(self):
        self.player.hint_mode = True
        self.player.capture_left = 0
        self.player.capture_top = 0
        self.player._input_calibrated = True
        self.player._input_scale_x = 1.0
        self.player._input_scale_y = 1.0
        self.player._input_origin_x = 0.0
        self.player._input_origin_y = 0.0
        with patch("screen_autoplay.hwnd_at_point", return_value=123), \
                patch("screen_autoplay.hwnd_process_name",
                      return_value="Discord.exe"), \
                patch("screen_autoplay.NativeInput") as native_input:
            native_input.return_value.window_rect.return_value = (
                0, 0, 1200, 900)
            result = self.player._visible_board_window_for_geometry(
                BoardGeometry(100, 100, 400))
        self.assertEqual(result, (123, (0, 0, 1200, 900), "discord.exe", None))

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_autoplay_rejects_discord_activity_board_owner(self):
        self.player.hint_mode = False
        self.player.capture_left = 0
        self.player.capture_top = 0
        self.player._input_calibrated = True
        self.player._input_scale_x = 1.0
        self.player._input_scale_y = 1.0
        self.player._input_origin_x = 0.0
        self.player._input_origin_y = 0.0
        with patch("screen_autoplay.hwnd_at_point", return_value=123), \
                patch("screen_autoplay.hwnd_process_name",
                      return_value="Discord.exe"):
            result = self.player._visible_board_window_for_geometry(
                BoardGeometry(100, 100, 400))
        self.assertEqual(result, (None, None, "discord.exe",
                                  "unsupported-board-owner=discord.exe"))

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_autoplay_accepts_roblox_player_board_owner(self):
        self.player.hint_mode = False
        self.player.capture_left = 0
        self.player.capture_top = 0
        self.player._input_calibrated = True
        self.player._input_scale_x = 1.0
        self.player._input_scale_y = 1.0
        self.player._input_origin_x = 0.0
        self.player._input_origin_y = 0.0
        with patch("screen_autoplay.hwnd_at_point", return_value=123), \
                patch("screen_autoplay.hwnd_process_name",
                      return_value="RobloxPlayerBeta.exe"), \
                patch("screen_autoplay.NativeInput") as native_input:
            native_input.return_value.window_rect.return_value = (
                0, 0, 2560, 1600)
            result = self.player._visible_board_window_for_geometry(
                BoardGeometry(350, 103, 1010))
        self.assertEqual(result, (123, (0, 0, 2560, 1600),
                                  "robloxplayerbeta.exe", None))

    @unittest.skipUnless(os.name == "nt", "requires Win32 window ownership path")
    def test_detected_discord_board_reports_autoplay_input_block(self):
        root = Path(__file__).resolve().parents[1]
        image = cv2.imread(str(root / "tests" / "fixtures"
                               / "green_cream_coordinates_window_board.png"))
        self.assertIsNotNone(image)
        self.player.detector = ScreenBoardDetector()
        self.player.stop_event = threading.Event()
        self.player.manual_left = None
        self.player.manual_top = None
        self.player.manual_size = None
        self.player.capture_left = 0
        self.player.capture_top = 0
        self.player._input_calibrated = True
        self.player._input_scale_x = 1.0
        self.player._input_scale_y = 1.0
        self.player._input_origin_x = 0.0
        self.player._input_origin_y = 0.0
        self.player._capture = lambda: image
        messages = []
        self.player.log = messages.append
        with patch("screen_autoplay.NativeInput") as native_input, \
                patch("screen_autoplay.hwnd_process_name",
                      return_value="Discord.exe"), \
                patch("screen_autoplay.hwnd_at_point", return_value=123):
            native_input.return_value.window_identity.return_value = (
                123, (0, 0, 1296, 1296))
            detected = self.player.detect_board()
        self.assertFalse(detected)
        self.assertTrue(any(
            "Доска видна в Discord" in message
            and "автоклики заблокированы" in message
            for message in messages))


if __name__ == "__main__":
    unittest.main()
