import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import chess
import cv2
import numpy as np

from screen_autoplay import BoardGeometry, ScreenAutoPlayer, ScreenSampler
from screen_vision import LABELS, PieceRecognizer
from tests.test_realtime_autoplay import render


class FantasySkinTests(unittest.TestCase):
    def fixture(self, name):
        x, y = (14, 15) if name == "pink" else (20, 18)
        frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "skins" / (name + "_d4.png")))
        self.assertIsNotNone(frame)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(x, y, 1040)
        player.sampler = ScreenSampler(player.geom, True)
        player.side = "black"
        player.side_mode = "manual"
        player.flipped = True
        player.stop_event = threading.Event()
        player.log = Mock()
        player._diag_error = Mock(side_effect=AssertionError)
        player.board = chess.Board()
        player.board.push_uci("d2d4")
        return player, frame

    def samples(self, player, frame):
        features, energies, _ = player._visual_feats(frame)
        mapped = lambda values: {player.sampler.visual_to_square(r, c, True): v
                                 for (r, c), v in values.items()}
        return mapped(features), mapped(energies), player.sampler.piece_square_images(frame)

    def test_empty_last_move_square_is_empty_on_both_skins(self):
        for name in ("pink", "blue"):
            with self.subTest(skin=name):
                player, frame = self.fixture(name)
                occupied, _, _ = player._screen_occupancy_sets(frame)[True]
                self.assertEqual(occupied, set(player.board.piece_map()))
                self.assertNotIn(chess.D2, occupied)
                self.assertIn(chess.D4, occupied)
                result = player._opening_from_live_occupancy(frame)
                self.assertEqual(result["path"], ["d2d4"])
                self.assertEqual(result["board"].fen(), player.board.fen())

    def test_live_opening_recovery_resolves_two_plies_without_deep_search(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(0, 0, 384)
        player.sampler = ScreenSampler(player.geom, False)
        player.side = "white"
        player.side_mode = "manual"
        player.flipped = False
        player.stop_event = threading.Event()
        player.log = Mock()
        player._diag_error = Mock(side_effect=AssertionError)
        board = chess.Board()
        moves = ["e2e4", "g8f6"]
        for uci in moves:
            board.push_uci(uci)

        result = player._opening_from_live_occupancy(render(board))

        self.assertIsNotNone(result)
        self.assertEqual(result["path"], moves)
        self.assertEqual(result["board"].fen(), board.fen())

    def test_live_opening_recovery_leaves_deeper_positions_to_verified_resume(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(0, 0, 384)
        player.sampler = ScreenSampler(player.geom, False)
        player.side = "white"
        player.side_mode = "manual"
        player.flipped = False
        player.stop_event = threading.Event()
        player.log = Mock()
        player._diag_error = Mock(side_effect=AssertionError)
        board = chess.Board()
        for uci in ("e2e4", "e7e5", "g1f3"):
            board.push_uci(uci)

        self.assertIsNone(player._opening_from_live_occupancy(render(board)))

    def test_invisible_white_army_is_reported_and_never_accepted_as_opening(self):
        frame = cv2.imread(str(Path(__file__).parent / "fixtures/skins/incomplete_white.png"))
        player, _ = self.fixture("pink")
        player.geom = BoardGeometry(20, 12, 1040)
        player.sampler = ScreenSampler(player.geom, True)
        self.assertTrue(player._skin_visibility_warning(frame))
        self.assertIsNone(player._opening_from_live_occupancy(frame))
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(frame), True))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(side_effect=AssertionError("opponent is still loading"))
        self.assertFalse(player._bootstrap_current_position())
        self.assertEqual(player._bootstrap_last_block_reason, "opponent-loading")
        player._startup_native_recovery.assert_not_called()
        player._startpos_miss_count = 4
        player._force_board_redetect = Mock()
        self.assertEqual(player._startup_stagnation_step(100.0, 0, 90.0), (0, 90.0))
        player._force_board_redetect.assert_not_called()
        player.log.assert_called()

    def test_loading_warning_clears_after_fantasy_pieces_appear(self):
        player, ready = self.fixture("pink")
        loading = cv2.imread(str(Path(__file__).parent / "fixtures/skins/incomplete_white.png"))
        player.geom = BoardGeometry(20, 12, 1040)
        player.sampler = ScreenSampler(player.geom, True)
        self.assertTrue(player._skin_visibility_warning(loading))
        player.geom = BoardGeometry(14, 15, 1040)
        player.sampler = ScreenSampler(player.geom, True)
        self.assertFalse(player._skin_visibility_warning(ready))
        self.assertFalse(player._skin_visibility_incomplete)
        self.assertIsNotNone(player._opening_from_live_occupancy(ready))

    def test_visible_skins_do_not_trigger_missing_army_warning(self):
        for name in ("pink", "blue"):
            player, frame = self.fixture(name)
            self.assertFalse(player._skin_visibility_warning(frame))

    def test_visible_lone_king_is_not_treated_as_loading(self):
        board = chess.Board()
        for square, piece in list(board.piece_map().items()):
            if piece.color == chess.WHITE and piece.piece_type != chess.KING:
                board.remove_piece_at(square)
        board.castling_rights = board.clean_castling_rights()
        self.assertTrue(board.is_valid())
        player, _ = self.fixture("pink")
        player.geom = BoardGeometry(0, 0, 384)
        player.sampler = ScreenSampler(player.geom, False)
        self.assertFalse(player._skin_visibility_warning(render(board)))

    def test_opening_bootstrap_skips_unrelated_result_button_search(self):
        player, frame = self.fixture("pink")
        player.hint_mode = True
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(frame), True))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(return_value=False)
        player._locate_new_3min_button = Mock(side_effect=AssertionError("unexpected full-screen button search"))
        player._force_startpos_calibration = Mock(return_value=True)
        self.assertTrue(player._bootstrap_current_position())
        player._locate_new_3min_button.assert_not_called()
        player._startup_native_recovery.assert_not_called()
        player._force_startpos_calibration.assert_called_once()
        self.assertEqual(player.board.peek().uci(), "d2d4")

    def test_fresh_board_shape_can_resume_only_from_game_library(self):
        player, frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(frame), True))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(return_value=False)
        player._opening_from_live_occupancy = Mock(return_value=None)
        player._startpos_orientation = Mock(return_value=None)
        player._try_startpos_after_first_move = Mock(return_value=False)
        player._try_midgame_direct_screen_sync = Mock(return_value=False)
        player._live_looks_like_new_game = Mock(return_value=True)
        player._startup_history_scan_due = Mock(return_value=True)
        player._try_game_library_recovery = Mock(return_value=True)
        player._try_log_history_recovery = Mock(
            side_effect=AssertionError("generic history cannot bind fresh shape"))
        player._save_resume_checkpoint = Mock()

        self.assertTrue(player._bootstrap_current_position())

        player._try_game_library_recovery.assert_called_once_with(frame)
        player._try_log_history_recovery.assert_not_called()
        player._save_resume_checkpoint.assert_called_once_with(
            "startup-game-library")

    def test_fresh_board_shape_without_library_match_stays_unverified(self):
        player, frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(frame), True))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(return_value=False)
        player._opening_from_live_occupancy = Mock(return_value=None)
        player._startpos_orientation = Mock(return_value=None)
        player._try_startpos_after_first_move = Mock(return_value=False)
        player._try_midgame_direct_screen_sync = Mock(return_value=False)
        player._live_looks_like_new_game = Mock(return_value=True)
        player._startup_history_scan_due = Mock(return_value=True)
        player._try_game_library_recovery = Mock(return_value=False)
        player._try_log_history_recovery = Mock(
            side_effect=AssertionError("generic history cannot bind fresh shape"))
        player._try_resume_checkpoint = Mock(return_value=False)
        player._try_template_reconstruction = Mock(return_value=False)
        player._reconstruct = Mock(return_value=None)
        player._startup_sync_elapsed = Mock(return_value=0.0)
        player._visual_feats = Mock(return_value=(None, None, None))
        player._screen_only_template_board = Mock(return_value=(None, {}))

        self.assertFalse(player._bootstrap_current_position())

        player._try_game_library_recovery.assert_called_once_with(frame)
        player._try_log_history_recovery.assert_not_called()
        self.assertEqual(player._bootstrap_last_block_reason,
                         "fresh-board-awaiting-live-proof")

    def test_autoplay_bootstrap_keeps_native_binding_priority(self):
        player, frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(frame), True))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(return_value=True)
        player._opening_from_live_occupancy = Mock(side_effect=AssertionError("native binding must run first"))
        player._force_startpos_calibration = Mock()
        self.assertTrue(player._bootstrap_current_position())
        player._startup_native_recovery.assert_called_once_with(frame)
        player._opening_from_live_occupancy.assert_not_called()
        player._force_startpos_calibration.assert_not_called()
        self.assertEqual(player._last_position_source, "NATIVE")

    def test_unstable_startup_frame_skips_history_and_retries(self):
        player, frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(return_value=(None, False))
        player._capture = Mock(return_value=frame)
        player._startup_native_recovery = Mock(
            side_effect=AssertionError("unstable frame cannot bind a position"))
        player._try_game_library_recovery = Mock(
            side_effect=AssertionError("unstable frame cannot scan game history"))
        self.assertFalse(player._bootstrap_current_position())
        self.assertEqual(player._bootstrap_last_block_reason,
                         "board-not-perfectly-stable")
        player._startup_native_recovery.assert_not_called()
        player._try_game_library_recovery.assert_not_called()

    def test_bootstrap_rejects_capture_that_differs_from_stable_sample(self):
        player, stable_frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        player.wait_stable_sample_bounded = Mock(
            return_value=(player.sampler.square_images(stable_frame), True))
        changed_frame = stable_frame.copy()
        changed_frame[15:145, 14:144] = 0
        player._capture = Mock(return_value=changed_frame)
        player._startup_native_recovery = Mock(
            side_effect=AssertionError("stale capture cannot bind a position"))
        self.assertFalse(player._bootstrap_current_position())
        self.assertEqual(player._bootstrap_last_block_reason,
                         "stable-sample-stale")
        player._startup_native_recovery.assert_not_called()

    def test_bootstrap_rejects_incomplete_stable_sample(self):
        player, frame = self.fixture("pink")
        player.hint_mode = False
        player.state = "SYNC_POSITION"
        sample = player.sampler.square_images(frame)
        sample.pop(chess.A1)
        player.wait_stable_sample_bounded = Mock(return_value=(sample, True))
        player._capture = Mock(side_effect=AssertionError("incomplete sample cannot be used"))
        self.assertFalse(player._bootstrap_current_position())
        self.assertEqual(player._bootstrap_last_block_reason,
                         "stable-sample-missing")
        player._capture.assert_not_called()

    def test_untrained_first_move_skin_retries_calibration(self):
        player, frame = self.fixture("blue")
        player.screen_fresh_each_turn = player.strict_live_screen = True
        player._trusted_legal_lineage = True
        player.recognizer = PieceRecognizer()
        player.vision_backend = "builtin"
        player._capture = Mock(return_value=frame)
        player._force_startpos_calibration = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock()
        player._builtin_live_board = Mock(return_value=(None, "unavailable", {}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._fresh_board_from_screen()
        player._force_startpos_calibration.assert_called_once()
        player.board.push_uci("g8f6")
        player._calibration_retry_at = 0
        player._force_startpos_calibration.reset_mock()
        player._fresh_board_from_screen()
        player._force_startpos_calibration.assert_not_called()

    def test_first_move_calibration_classifies_all_64_squares(self):
        for name in ("pink", "blue"):
            with self.subTest(skin=name):
                player, frame = self.fixture(name)
                features, energies, images = self.samples(player, frame)
                rec = PieceRecognizer()
                self.assertTrue(rec.calibrate_opening(features, energies, player.board, images))
                self.assertEqual(set(rec.image_prototypes), set(LABELS))
                verdicts = rec.classify(features, energies, {}, images)
                self.assertEqual(len(verdicts), 64)
                for square in chess.SQUARES:
                    piece = player.board.piece_at(square)
                    self.assertEqual(verdicts[square].label, piece.symbol() if piece else "empty")

    def test_learned_shapes_follow_pieces_to_different_squares(self):
        for name in ("pink", "blue"):
            with self.subTest(skin=name):
                player, frame = self.fixture(name)
                features, energies, images = self.samples(player, frame)
                rec = PieceRecognizer()
                self.assertTrue(rec.calibrate_opening(features, energies, player.board, images))
                labels = {piece.symbol(): images[s] for s, piece in player.board.piece_map().items()}
                blank = images[chess.E5]
                moved = player.board.copy(stack=True)
                for uci in ("g8f6", "g1f3", "e7e6", "c1g5", "f8e7"):
                    moved.push_uci(uci)
                samples = {s: labels[moved.piece_at(s).symbol()].copy() if moved.piece_at(s)
                           else blank.copy() for s in chess.SQUARES}
                verdicts = rec.classify(features, energies, {}, samples)
                self.assertEqual([v.label for v in verdicts.values()],
                                 [moved.piece_at(s).symbol() if moved.piece_at(s) else "empty"
                                  for s in features])

    def test_live_calibration_after_first_move_persists_all_classes(self):
        for name in ("pink", "blue"):
            with self.subTest(skin=name), tempfile.TemporaryDirectory() as folder:
                player, frame = self.fixture(name)
                player.recognizer = PieceRecognizer()
                player._capture = lambda: frame.copy()
                signature = player._board_theme_signature(frame)
                player._theme_consider = lambda sig: ("same", sig)
                player._recognizer_cache_path = Path(folder) / "rec.pkl"
                player._template_bank_path = Path(folder) / "bank.npz"
                player._screen_state_verified = True
                player._screen_state_proof = "fresh-live-start+one-ply"
                self.assertTrue(player._force_startpos_calibration(frame))
                self.assertEqual(player._recognizer_theme_sig, signature)
                self.assertTrue(player._recognizer_cache_path.exists())
                with np.load(player._template_bank_path) as bank:
                    self.assertEqual(set(bank.files), set(LABELS))

    def test_uncertain_frame_cannot_train_skin(self):
        player, frame = self.fixture("pink")
        player.recognizer = PieceRecognizer()
        old = player.recognizer
        player._capture = lambda: frame
        self.assertFalse(player._force_startpos_calibration(frame))
        self.assertIs(player.recognizer, old)
        self.assertFalse(player.recognizer.calibrated_startpos)

    def test_arbitrary_midgame_cannot_be_used_as_opening_labels(self):
        player, frame = self.fixture("blue")
        features, energies, images = self.samples(player, frame)
        for board in (chess.Board(player.board.fen()), player.board.copy(stack=True)):
            if board.move_stack:
                board.push_uci("g8f6")
            rec = PieceRecognizer()
            self.assertFalse(rec.calibrate_opening(features, energies, board, images))
            self.assertEqual(rec.prototypes, {})

    def test_standard_pieces_and_uniform_highlighted_empty_cells(self):
        board = chess.Board()
        board.push_uci("e2e4")
        for flipped in (False, True):
            frame = render(board, flipped)
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.geom = BoardGeometry(0, 0, 384)
            player.sampler = ScreenSampler(player.geom, flipped)
            cx, cy = player.geom.center(chess.E2, flipped)
            cv2.rectangle(frame, (int(cx - 20), int(cy - 20)),
                          (int(cx + 20), int(cy + 20)), (60, 75, 90), -1)
            self.assertEqual(player._screen_occupancy_sets(frame)[flipped][0], set(board.piece_map()))

    def test_highlight_cleanup_keeps_actual_piece_on_destination(self):
        player, frame = self.fixture("blue")
        occupied = set(player.board.piece_map()) | {chess.D2, chess.E5}
        player._live_highlight_squares = lambda image: ({chess.D2, chess.D4, chess.E5}, {})
        cleaned, used = player._highlight_cleaned_occupancy(frame, occupied)
        self.assertTrue(used)
        self.assertIn(chess.D4, cleaned)
        self.assertNotIn(chess.D2, cleaned)
        self.assertNotIn(chess.E5, cleaned)

    def test_vectorized_distances_match_reference_and_refresh_after_retraining(self):
        player, frame = self.fixture("blue")
        features, energies, images = self.samples(player, frame)
        rec = PieceRecognizer()
        self.assertTrue(rec.calibrate_opening(features, energies, player.board, images))
        for image in images.values():
            ranked = sorted((min(float(np.mean(np.abs(image - proto))) for proto in bank), label)
                            for label, bank in rec.image_prototypes.items())
            distance, label = ranked[0]
            margin = ranked[1][0] - distance
            confidence = min(.99, max(.35, .65 + .35 * margin / max(1., ranked[1][0])))
            if distance > 28.:
                confidence = min(confidence, .45)
            actual = rec._nearest_image(image)
            self.assertEqual(actual[0], label)
            self.assertAlmostEqual(actual[1], confidence, places=6)
        other, second = self.fixture("pink")
        features, energies, samples = self.samples(other, second)
        self.assertTrue(rec.calibrate_opening(features, energies, other.board, samples))
        self.assertEqual(rec._nearest_image(samples[chess.D1])[0], "Q")

    def recovery_player(self):
        from types import SimpleNamespace
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = player.side_mode = "white"
        player.board = chess.Board()
        player.board.push_uci("e2e4")
        player.log = Mock()
        player._external_candidate_pixels_confirmed = Mock(return_value=True)
        for name in ("_hint_clear", "_match_finish", "_reset_runtime_for_next_game",
                     "_reset_for_new_game", "_force_startpos_calibration",
                     "_clear_pre_match_button_signals", "_match_begin", "_hint_transition", "_set_state"):
            setattr(player, name, Mock())
        player.sampler = SimpleNamespace(piece_square_images=lambda frame: {},
                                         raw_square_images=lambda frame: {},
                                         square_images=lambda frame: {})
        return player

    def test_hint_reset_retires_old_game_after_fresh_start_proof(self):
        player = self.recovery_player()
        old = player.board.copy(stack=True)
        self.assertTrue(player._hint_recover_new_game(object(), set(chess.Board().piece_map()), old))
        self.assertEqual(player.board.fen(), chess.STARTING_FEN)
        player._reset_runtime_for_next_game.assert_called_once()
        player._match_finish.assert_called_once_with("*")
        self.assertTrue(player._screen_state_verified)

    def test_reversible_knight_return_does_not_reset_game_or_history(self):
        player = self.recovery_player()
        board = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1"):
            board.push_uci(uci)
        self.assertFalse(player._hint_recover_new_game(object(), set(chess.Board().piece_map()), board))
        player._reset_runtime_for_next_game.assert_not_called()
        player._external_candidate_pixels_confirmed.assert_not_called()

    def test_hint_reset_needs_fresh_frames_and_exact_start_occupancy(self):
        player = self.recovery_player()
        player._external_candidate_pixels_confirmed.return_value = False
        start = set(chess.Board().piece_map())
        self.assertFalse(player._hint_recover_new_game(object(), start, player.board))
        self.assertFalse(player._hint_recover_new_game(object(), start - {chess.A1}, player.board))
        player._reset_runtime_for_next_game.assert_not_called()


if __name__ == "__main__":
    unittest.main()
