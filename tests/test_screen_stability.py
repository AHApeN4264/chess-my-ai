import json
import random
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np

from screen_autoplay import BoardGeometry, ScreenAutoPlayer, ScreenSampler
from screen_vision import BoardReconstructor, FEAT_LEN, PieceRecognizer, Reconstruction, SquareVerdict


class TestScreenStability(unittest.TestCase):
    def features(self):
        board = chess.Board()
        labels = "PNBRQKpnbrqk"
        feats = {sq: np.full(FEAT_LEN, labels.index(board.piece_at(sq).symbol()) + 1,
                             dtype=np.float32) if board.piece_at(sq) else np.zeros(FEAT_LEN)
                 for sq in chess.SQUARES}
        energies = {sq: 12.0 if board.piece_at(sq) else 2.0 for sq in chess.SQUARES}
        return feats, energies

    def test_template_theme_match_is_independent_of_board_zoom(self):
        base = "176,224,240|96,128,176|112"
        zoomed = "176,224,240|96,128,176|120"
        recolored = "200,224,240|96,128,176|120"
        self.assertTrue(ScreenAutoPlayer._theme_same(base, zoomed))
        self.assertFalse(ScreenAutoPlayer._theme_same(base, recolored))

    def test_incomplete_calibration_preserves_good_prototypes(self):
        rec = PieceRecognizer()
        feats, energies = self.features()
        self.assertTrue(rec.calibrate_startpos(feats, energies, False))
        before = {label: proto.copy() for label, proto in rec.prototypes.items()}
        feats.pop(chess.E1)
        self.assertFalse(rec.calibrate_startpos(feats, energies, False))
        for label in before:
            np.testing.assert_array_equal(before[label], rec.prototypes[label])

    def test_unseparated_or_nonfinite_calibration_is_rejected(self):
        for bad in (0.0, float("nan"), float("inf")):
            rec = PieceRecognizer()
            feats, energies = self.features()
            energies[chess.E1] = bad
            self.assertFalse(rec.calibrate_startpos(feats, energies, False))
            self.assertEqual(rec.prototypes, {})
            self.assertFalse(rec.calibrated_startpos)

    def test_uncalibrated_occupied_squares_are_ambiguous_and_cannot_build_board(self):
        rec = PieceRecognizer(confirm_frames=3)
        feats, energies = self.features()
        verdicts = rec.classify(feats, energies, {})
        self.assertEqual(verdicts[chess.E1].label, "unknown")
        self.assertEqual(verdicts[chess.E1].ambiguity_reason,
                         "piece-types-not-calibrated")
        self.assertFalse(verdicts[chess.E1].confirmed)
        result = BoardReconstructor().reconstruct(verdicts, chess.WHITE)
        self.assertIsNone(result.board)

    def test_calibrated_labels_need_repeated_stable_frames(self):
        rec = PieceRecognizer(confirm_frames=3)
        feats, energies = self.features()
        self.assertTrue(rec.calibrate_startpos(feats, energies, False))
        for _ in range(2):
            verdicts = rec.classify(feats, energies, {})
            self.assertFalse(verdicts[chess.E1].confirmed)
        verdicts = rec.classify(feats, energies, {})
        self.assertTrue(rec.confirm_all(verdicts))
        result = BoardReconstructor().reconstruct(verdicts, chess.WHITE)
        self.assertIsNotNone(result.board)
        self.assertEqual(result.board.board_fen(), chess.Board().board_fen())

    def test_calibration_replaces_stale_classes_and_empty_threshold(self):
        rec = PieceRecognizer()
        rec.prototypes = {"K": np.full(FEAT_LEN, 99.0)}
        rec.proto_weight = {"K": 999.0}
        rec._history = {chess.E1: ["q"]}
        feats, energies = self.features()
        self.assertTrue(rec.calibrate_startpos(feats, energies, False))
        self.assertEqual(set(rec.prototypes), set("PNBRQKpnbrqk"))
        self.assertEqual(rec._history, {})
        self.assertEqual(rec.proto_weight["K"], 1.0)
        self.assertLess(rec.empty_energy_thr, energies[chess.E1])
        self.assertGreater(rec.empty_energy_thr, energies[chess.E4])
        verdicts = rec.classify(feats, energies, {})
        self.assertEqual(verdicts[chess.E1].label, "K")
        self.assertEqual(verdicts[chess.E4].label, "empty")

    def test_restored_calibrated_recognizer_does_not_skip_new_skin(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = chess.Board()
        p.side = "white"
        p.flipped = False
        p.recognizer = PieceRecognizer()
        p.recognizer.calibrated_startpos = True
        p.recognizer.prototypes = {"K": np.full(FEAT_LEN, 99.0)}
        old = p.recognizer
        p.sampler = SimpleNamespace(flipped=False, piece_square_images=lambda frame: {
            sq: np.full((2, 2), float(sq)) for sq in chess.SQUARES})
        p._preferred_flipped_for_side = lambda: False
        p._screen_occupancy_sets = lambda frame: {False: (set(p.board.piece_map()), {}, 1)}
        p._board_theme_signature = lambda frame: "new-theme"
        p._theme_consider = lambda theme: ("switch", "old-theme")
        p._external_candidate_pixels_confirmed = lambda board, frame: True
        feats, energies = self.features()
        visual = lambda values: {(7 - chess.square_rank(s), chess.square_file(s)): v for s, v in values.items()}
        p._visual_feats = lambda frame: (visual(feats), visual(energies), {})
        p._persist_recognizer = Mock()
        p._update_template_bank = Mock()
        p.log = Mock()
        p._diag_error = Mock(side_effect=AssertionError)
        self.assertTrue(p._force_startpos_calibration(object()))
        self.assertIsNot(p.recognizer, old)
        self.assertEqual(len(p.recognizer.prototypes), 12)
        self.assertEqual(p._theme_trusted_sig, "new-theme")
        self.assertEqual(p._recognizer_theme_sig, "new-theme")
        p._persist_recognizer.assert_called_once()

    def test_cached_recognizer_requires_its_own_matching_theme(self):
        current_theme = "176,224,240|96,128,176|128"
        cases = (
            ("", False),
            ("80,96,112|40,48,56|136", False),
            ("176,224,240|96,128,176|136", True),
            (current_theme, True),
        )
        for saved_theme, compatible in cases:
            p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            p.geom = None
            p.recognizer = PieceRecognizer()
            p.recognizer.calibrated_startpos = True
            p.recognizer.classify = Mock(return_value={})
            p._recognizer_theme_sig = saved_theme
            p._board_theme_signature = lambda frame: current_theme
            p._theme_same = ScreenAutoPlayer._theme_same
            p._board_style_shape_templates = lambda theme: {}
            p._visual_feats = lambda frame: ({(0, 0): np.zeros(FEAT_LEN)}, {}, {})
            p.sampler = SimpleNamespace(flipped=False, piece_square_images=Mock(return_value={}))
            p.flipped = False
            p.reconstructor = SimpleNamespace(reconstruct=Mock(return_value=SimpleNamespace(board=None)))
            result = p._reconstruct(object(), chess.WHITE)
            if compatible:
                p.recognizer.classify.assert_called_once()
            else:
                self.assertEqual(result.method, "recognizer-theme-mismatch")
                p.recognizer.classify.assert_not_called()
                p.sampler.piece_square_images.assert_not_called()
            self.assertTrue(p.recognizer.calibrated_startpos)

    def test_recognizer_sidecar_records_sample_theme(self):
        with tempfile.TemporaryDirectory() as folder:
            p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            p.recognizer = PieceRecognizer()
            p.recognizer.calibrated_startpos = True
            p._recognizer_cache_path = Path(folder) / "recognizer.pkl"
            p._recognizer_theme_sig = "sample-theme"
            p._theme_trusted_sig = "different-template-theme"
            p._atomic_replace = lambda src, dest: src.replace(dest)
            p._persist_recognizer()
            stamp = json.loads(p._recognizer_cache_path.with_name("recognizer.theme.json").read_text())
            self.assertEqual(stamp["theme_sig"], "sample-theme")

    def test_partial_stable_frames_cannot_confirm_position(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.stop_event = threading.Event()
        p._capture_seq = 0
        def capture():
            p._capture_seq += 1
            return object()
        p._capture = capture
        p.sampler = SimpleNamespace(square_images=lambda frame: {chess.A1: np.zeros((2, 2))})
        p.reconciler = SimpleNamespace(_diff=lambda a, b: 0.0)
        self.assertFalse(p.wait_stable_sample(0.05)[1])

    def test_click_points_stay_near_center_in_both_orientations(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.geom = BoardGeometry(31, 44, 320)
        p._click_rng = random.Random(123)
        for flipped in (False, True):
            p.flipped = flipped
            for sq in chess.SQUARES:
                cx, cy = p.geom.center(sq, flipped)
                for _ in range(5):
                    x, y = p._random_capture_point_in_square(sq)
                    self.assertLessEqual(abs(x - cx), 3.01)
                    self.assertLessEqual(abs(y - cy), 3.01)
                    self.assertEqual(p._capture_point_to_square(x, y, flipped), sq)

    def test_visual_square_map_covers_every_square_in_both_orientations(self):
        normal = [ScreenSampler.visual_to_square(row, col, False)
                  for row in range(8) for col in range(8)]
        flipped = [ScreenSampler.visual_to_square(row, col, True)
                   for row in range(8) for col in range(8)]
        self.assertEqual(set(normal), set(chess.SQUARES))
        self.assertEqual(set(flipped), set(chess.SQUARES))
        self.assertEqual(ScreenSampler.visual_to_square(0, 0, False), chess.A8)
        self.assertEqual(ScreenSampler.visual_to_square(7, 7, False), chess.H1)
        self.assertEqual(ScreenSampler.visual_to_square(0, 0, True), chess.H1)
        self.assertEqual(ScreenSampler.visual_to_square(7, 7, True), chess.A8)

    def test_vision_debug_snapshot_keeps_orientation_and_cell_evidence(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._vision_debug_enabled = True
        player.geom = BoardGeometry(0, 0, 800)
        player.flipped = None
        player.side = "black"
        player.board = chess.Board()
        player._publish_vision_debug_snapshot(
            np.zeros((820, 820, 4), dtype=np.uint8),
            {(0, 0): SquareVerdict("unknown", 0.0, False, 1,
                                   "piece-types-not-calibrated")},
            True, chess.BLACK,
            Reconstruction(None, 0.0, True, "vision-unconfirmed", [chess.H1]),
            "vision-reconstruction-unconfirmed")
        snapshot = player._vision_debug_snapshot
        self.assertEqual(snapshot["cells"][0]["square"], "h1")
        self.assertEqual(snapshot["cells"][0]["ambiguity_reason"],
                         "piece-types-not-calibrated")
        self.assertEqual(snapshot["turn"], chess.BLACK)
        self.assertEqual(snapshot["side"], "black")
        self.assertEqual(snapshot["method"], "vision-unconfirmed")
        self.assertEqual(snapshot["fen"], None)

    def test_renumbered_same_frame_does_not_confirm_stability(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.stop_event = threading.Event()
        p._capture_seq = 0
        frame = object()
        def capture():
            p._capture_seq += 1
            return frame
        p._capture = capture
        p.sampler = SimpleNamespace(square_images=lambda frame: {sq: np.zeros((2, 2)) for sq in chess.SQUARES})
        p.reconciler = SimpleNamespace(_diff=lambda a, b: 0.0)
        self.assertFalse(p.wait_stable_sample(0.05)[1])

    def test_opponent_resync_confirms_changed_cells_across_fresh_frames(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.recognizer = SimpleNamespace(confirm_frames=3)
        p.stop_event = threading.Event()
        p._capture_seq = 1
        p._capture = Mock()
        p._broker = SimpleNamespace(wait_after=Mock(side_effect=[
            SimpleNamespace(capture_seq=1, frame="duplicate-frame"),
            SimpleNamespace(capture_seq=2, frame="frame-2"),
            SimpleNamespace(capture_seq=3, frame="frame-3")]))
        failed = Reconstruction(None, 0.0, False, "vision-failed", [])
        board = chess.Board()

        def reconstruct(frame, turn):
            if frame == "frame-3":
                p._last_reconstruction_failure = None
                return Reconstruction(board, 0.9, False, "vision", [])
            p._last_reconstruction_failure = (
                "vision-unconfirmed; unconfirmed=d1,d2,b3,e6")
            return failed

        p._reconstruct = Mock(side_effect=reconstruct)
        p.log = Mock()
        result, frame = p._reconstruct_stable_resync(
            "frame-1", chess.WHITE,
            "realtime:opponent-unrecognized-transition")
        self.assertIs(result.board, board)
        self.assertEqual(frame, "frame-3")
        self.assertEqual(p._reconstruct.call_count, 3)
        self.assertEqual(p._broker.wait_after.call_count, 3)
        self.assertEqual(p._capture_seq, 3)
        p._capture.assert_not_called()
        p.log.assert_called_once_with(
            "[screen] resync: vision confirmed after 3 fresh frame samples")

    def test_opponent_resync_stays_unconfirmed_when_fresh_frames_do_not_agree(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.recognizer = SimpleNamespace(confirm_frames=3)
        p.stop_event = threading.Event()
        p._capture_seq = 1
        p._capture = Mock()
        p._broker = SimpleNamespace(wait_after=Mock(side_effect=[
            SimpleNamespace(capture_seq=2, frame="frame-2"),
            SimpleNamespace(capture_seq=3, frame="frame-3")]))
        failed = Reconstruction(None, 0.0, False, "vision-failed", [])

        def reconstruct(frame, turn):
            p._last_reconstruction_failure = (
                "vision-unconfirmed; unconfirmed=d1,d2,b3,e6")
            return failed

        p._reconstruct = Mock(side_effect=reconstruct)
        p.log = Mock()
        result, frame = p._reconstruct_stable_resync(
            "frame-1", chess.WHITE,
            "realtime:opponent-unrecognized-transition")
        self.assertIsNone(result.board)
        self.assertEqual(frame, "frame-3")
        self.assertEqual(p._reconstruct.call_count, 3)
        self.assertEqual(p._broker.wait_after.call_count, 2)
        p._capture.assert_not_called()
        p.log.assert_not_called()

    def test_opponent_resync_does_not_capture_more_frames_after_stop(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.recognizer = SimpleNamespace(confirm_frames=3)
        p.stop_event = threading.Event()
        p.stop_event.set()
        p._capture_seq = 1
        p._capture = Mock()
        p._broker = SimpleNamespace(wait_after=Mock())
        failed = Reconstruction(None, 0.0, False, "vision-failed", [])
        p._last_reconstruction_failure = (
            "vision-unconfirmed; unconfirmed=d1,d2,b3,e6")
        p._reconstruct = Mock(return_value=failed)
        p.log = Mock()

        result, frame = p._reconstruct_stable_resync(
            "frame-1", chess.WHITE,
            "realtime:opponent-unrecognized-transition")

        self.assertIsNone(result.board)
        self.assertEqual(frame, "frame-1")
        p._reconstruct.assert_called_once_with("frame-1", chess.WHITE)
        p._capture.assert_not_called()
        p._broker.wait_after.assert_not_called()

    def test_shape_recognition_rejects_high_energy_empty_marker(self):
        rec = PieceRecognizer()
        feats, energies = self.features()
        board = chess.Board()
        labels = "PNBRQKpnbrqk"
        images = {}
        for sq in chess.SQUARES:
            arr = np.zeros((40, 40), dtype=np.float32)
            if board.piece_at(sq):
                index = labels.index(board.piece_at(sq).symbol())
                arr[5:35, index * 2:index * 2 + 2] = 200.0
            images[sq] = arr
        self.assertTrue(rec.calibrate_startpos(feats, energies, False, images))
        marker = images[chess.E4].copy()
        marker[18:22, 18:22] = 30.0
        images[chess.E4] = marker
        energies[chess.E4] = 35.0
        self.assertEqual(rec.classify(feats, energies, {}, images)[chess.E4].label, "empty")

    def test_input_window_tracks_board_owner_and_refuses_occlusion(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.geom = BoardGeometry(0, 0, 800)
        p._detected_board_hwnd = 10
        p._capture_to_input_xy = lambda x, y: (x, y)
        p._diag_error = Mock(side_effect=AssertionError)
        with patch("sys.platform", "win32"), patch(
                "screen_autoplay.hwnd_at_point", return_value=10) as point_owner:
            self.assertTrue(p._input_window_ready())
            point_owner.side_effect = [10, 10, 30]
            self.assertFalse(p._input_window_ready())
            point_owner.side_effect = [10] * 5 + [30]
            self.assertFalse(p._input_window_ready([(200, 200)]))

    def test_cached_retry_does_not_reserve_nonexistent_search(self):
        from autoplay_coordinator import SearchCoordinator
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.board = chess.Board()
        p._coord = SearchCoordinator("input-recovery-test")
        move = chess.Move.from_uci("e2e4")
        p._input_retry_candidate = (p.board.fen(), move)
        for _ in range(3):
            status, payload, selected = p._request_move_for_position(0, "white")
            self.assertEqual((status, payload, selected), ("retry", None, move))
        p._input_retry_candidate = None
        self.assertEqual(p._request_move_for_position(0, "white")[0], "run")

    def test_cached_retry_is_retired_on_new_position_or_hint(self):
        for hint in (False, True):
            p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            p.board = chess.Board()
            p.hint_mode = hint
            p._coord = Mock()
            p._coord.request.return_value = ("run", "search-id")
            p._input_retry_candidate = (p.board.fen(), chess.Move.from_uci("e2e4"))
            if not hint:
                p.board.push_uci("d2d4")
            self.assertEqual(p._request_move_for_position(1, "white"), ("run", "search-id", None))
            self.assertIsNone(p._input_retry_candidate)

    def test_hint_cannot_reach_any_move_input_method(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p.hint_mode = True
        p._move_coords = Mock(side_effect=AssertionError)
        move = chess.Move.from_uci("e2e4")
        self.assertFalse(p._click_move(move))
        self.assertFalse(p._drag_move(move))
        self.assertFalse(p._click_destination_only(move))
        p._move_coords.assert_not_called()

    def test_missing_theme_does_not_relabel_old_templates(self):
        with tempfile.TemporaryDirectory() as folder:
            p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            p._template_bank_path = Path(folder) / "bank.npz"
            p.board = chess.Board()
            p.board.push_uci("e2e4")
            p._screen_state_verified = True
            p._screen_state_proof = "verified-own"
            p._theme_trusted_sig = "new-theme"
            p._theme_same = lambda a, b: a == b
            p._atomic_replace = lambda src, dest: src.replace(dest)
            np.savez(p._template_bank_path, Q=np.full((1, 2, 2), 999.0))
            p._update_template_bank({chess.E4: np.full((2, 2), 3.0)})
            with np.load(p._template_bank_path) as bank:
                self.assertNotIn("Q", bank.files)
                self.assertIn("P", bank.files)
            stamp = json.loads(p._template_bank_path.with_name("bank.theme.json").read_text())
            self.assertEqual(stamp["theme_sig"], "new-theme")


if __name__ == "__main__":
    unittest.main()
