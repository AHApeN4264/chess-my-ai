import random
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np

from screen_authority import material_verdict, reconcile_reconstruction
from screen_autoplay import BoardStateTracker, ScreenAutoPlayer, ScreenState
from screen_vision import BoardReconstructor, SquareVerdict


BAD_FEN = "b1QnQn1r/qQrQr1qk/2Q5/4r3/2Q1b3/2BP1Q2/QnP2rQN/K1nNq2Q w - - 0 1"
GOOD_FEN = "r1bqkb1r/ppppn1pp/2n5/4p3/2B1p3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6"


class TestScreenAuthority(unittest.TestCase):
    def test_observation_without_a_position_does_not_report_success(self):
        player = self._screen_player()
        player._set_state = lambda state: None
        player._recover_board = lambda: True
        player._reconstruct = lambda frame, turn: None
        player._vision_fail_streak = 0
        player._log_health = lambda **kwargs: None
        with patch("screen_autoplay.time.monotonic", side_effect=[0.0, 0.0, 6.0]), patch(
                "screen_autoplay.time.sleep"):
            self.assertEqual(player._observe_only_loop(5.0), 2)

    def test_observation_with_a_valid_position_reports_success(self):
        player = self._screen_player()
        player._set_state = lambda state: None
        player._recover_board = lambda: True
        player._reconstruct = lambda frame, turn: SimpleNamespace(board=chess.Board(), confidence=0.99)
        player._log_health = lambda **kwargs: None
        with patch("screen_autoplay.time.monotonic", side_effect=[0.0, 0.0, 6.0]), patch(
                "screen_autoplay.time.sleep"):
            self.assertEqual(player._observe_only_loop(5.0), 0)

    def _screen_player(self, backend="builtin"):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player._tracker = BoardStateTracker()
        player._tracker.confirm(player.board, {"source": "start"})
        player.stop_event = threading.Event()
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.screen_authoritative = True
        player.vision_backend = backend
        player.flipped = False
        player.sampler = None
        player.move_count = 0
        player._screen_capture_seq = 0
        player._screen_state_verified = True
        player._preferred_flipped_for_side = lambda: False
        player._capture = lambda: object()
        player._best_occupancy_score = lambda board, frame: {
            "diff": 0, "count_delta": 0, "jaccard": 1.0}
        player._cached_chess_vision_board = lambda turn_hint: (
            None, {"available": False, "reason": "ws-temporarily-unavailable"})
        player._maybe_resolve_promotion_dialog = lambda *args, **kwargs: False
        player._repair_recent_history_from_templates = lambda *args, **kwargs: False
        player._recent_opponent_transition_anchor = lambda frame: (False, {})
        player._publish_status = lambda: None
        player._hard_reset_coordinator = lambda reason: None
        player._match_ply = lambda move, extra: None
        player.log = lambda message: None
        player._observer = None
        return player

    def test_temporary_websocket_failure_uses_confirmed_builtin_transition(self):
        player = self._screen_player("hybrid")
        expected = player.board.copy(stack=True)
        expected.push_uci("e2e4")
        player._builtin_live_board = lambda frame, turn: (
            chess.Board(expected.fen()), "fresh-builtin", {"consensus_votes": 2})
        self.assertTrue(player._fresh_board_from_screen())
        self.assertEqual(player.board.fen(), expected.fen())
        self.assertEqual(player._tracker.confirmed.fen(), expected.fen())

    def test_websocket_candidate_requires_current_stable_pixels(self):
        player = self._screen_player("chess-vision")
        expected = player.board.copy(stack=True)
        expected.push_uci("e2e4")
        player._builtin_live_board = lambda frame, turn: (None, None, {})
        player._cached_chess_vision_board = lambda turn: (expected, {"available": True})
        occupied = set(player.board.piece_map())
        player._screen_occupancy_sets = lambda frame: {False: (occupied, None, 0.1)}
        self.assertFalse(player._fresh_board_from_screen())
        self.assertEqual(len(player.board.move_stack), 0)
        occupied = set(expected.piece_map())
        self.assertTrue(player._fresh_board_from_screen())
        self.assertEqual(player.board.fen(), expected.fen())
        self.assertEqual(player._tracker.confirmed.fen(), expected.fen())

    def test_websocket_duplicate_frame_cannot_prove_stability(self):
        player = self._screen_player()
        frame = object()
        player._capture = lambda: frame
        occupied = set(player.board.piece_map())
        player._screen_occupancy_sets = lambda current: {False: (occupied, None, 0.1)}
        self.assertFalse(player._external_candidate_pixels_confirmed(player.board, frame))

    def test_websocket_pixels_cannot_change_locked_orientation(self):
        player = self._screen_player()
        occupied = set(player.board.piece_map())
        player._screen_occupancy_sets = lambda frame: {True: (occupied, None, 0.1)}
        self.assertFalse(player._external_candidate_pixels_confirmed(player.board, object()))

    def test_temporary_builtin_failure_recovers_without_history_reset(self):
        player = self._screen_player()
        before = player.board.fen()
        player._builtin_live_board = lambda frame, turn: (
            None, None, {"reason": "temporarily-unavailable"})
        self.assertFalse(player._fresh_board_from_screen())
        self.assertEqual(player.board.fen(), before)
        expected = player.board.copy(stack=True)
        expected.push_uci("e2e4")
        player._builtin_live_board = lambda frame, turn: (
            chess.Board(expected.fen()), "fresh-builtin", {"consensus_votes": 2})
        self.assertTrue(player._fresh_board_from_screen())
        self.assertEqual(player.board.fen(), expected.fen())
        self.assertEqual(len(player.board.move_stack), 1)

    def test_complete_simulated_game_survives_vision_failures(self):
        player = self._screen_player()
        actual = chess.Board()
        rng = random.Random(19)
        plies = 0
        while not actual.is_game_over() and plies < 1000:
            if plies % 17 == 0:
                player._builtin_live_board = lambda frame, turn: (
                    None, None, {"reason": "temporarily-unavailable"})
                self.assertFalse(player._fresh_board_from_screen())
                self.assertEqual(player.board.fen(), actual.fen())
            if plies % 23 == 0:
                player._builtin_live_board = lambda frame, turn: (
                    chess.Board(BAD_FEN), "fresh-builtin", {"consensus_votes": 3})
                self.assertFalse(player._fresh_board_from_screen())
                self.assertEqual(player.board.fen(), actual.fen())
            actual.push(rng.choice(list(actual.legal_moves)))
            player._builtin_live_board = lambda frame, turn: (
                chess.Board(actual.fen()), "fresh-builtin", {"consensus_votes": 2})
            self.assertTrue(player._fresh_board_from_screen())
            plies += 1
            self.assertEqual(player.board.fen(), actual.fen())
            self.assertEqual(player._tracker.confirmed.fen(), actual.fen())
            self.assertEqual(len(player.board.move_stack), plies)
        self.assertGreater(plies, 40)
        self.assertTrue(actual.is_game_over())
        self.assertEqual(player.board.result(), actual.result())
        self.assertEqual(player.move_count, plies)

    def test_bad_full_frame_does_not_replace_history(self):
        trusted = chess.Board(GOOD_FEN)
        candidate = chess.Board(BAD_FEN)
        accepted, reason = reconcile_reconstruction(trusted, candidate)
        self.assertIsNone(accepted)
        self.assertNotEqual(reason, "material-plausible")
        self.assertEqual(trusted.fen(), GOOD_FEN)

    def test_repeated_bad_frames_stay_in_recovery(self):
        trusted = chess.Board(GOOD_FEN)
        for _ in range(12):
            accepted, _ = reconcile_reconstruction(trusted, chess.Board(BAD_FEN))
            self.assertIsNone(accepted)
        self.assertEqual(trusted.fen(), GOOD_FEN)

    def test_presearch_template_cannot_replace_history(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board(GOOD_FEN)
        player.screen_authoritative = True
        player._capture = lambda: object()
        player._screen_only_template_board = lambda frame, turn_hint: (
            chess.Board(BAD_FEN), {"weak": 0, "mean_distance": 0.0})
        player._best_occupancy_score = lambda board, frame: {
            "diff": 0, "count_delta": 0, "jaccard": 1.0}
        player._screen_candidate_identity_confident = lambda *args, **kwargs: (
            True, {"source": "test"})
        player.log = lambda message: None
        self.assertFalse(player._screen_authoritative_presearch())
        self.assertEqual(player.board.fen(), GOOD_FEN)

    def test_legal_transition_preserves_history_and_clocks(self):
        trusted = chess.Board()
        for uci in ("e2e4", "e7e5", "g1f3"):
            trusted.push_uci(uci)
        expected = trusted.copy(stack=True)
        expected.push_uci("b8c6")
        observed = chess.Board(expected.fen())
        accepted, reason = reconcile_reconstruction(trusted, observed)
        self.assertEqual(reason, "legal-transition:b8c6")
        self.assertEqual(accepted.fen(), expected.fen())
        self.assertEqual(len(accepted.move_stack), 4)

    def test_recognizer_turn_hint_does_not_hide_legal_move(self):
        trusted = chess.Board()
        actual = trusted.copy(stack=True)
        actual.push_uci("e2e4")
        hinted = chess.Board(actual.fen())
        hinted.turn = trusted.turn
        accepted, reason = reconcile_reconstruction(
            trusted, hinted, turn_is_hint=True)
        self.assertEqual(reason, "legal-transition:e2e4")
        self.assertEqual(accepted.fen(), actual.fen())

    def test_checking_move_survives_synthetic_turn_hint(self):
        trusted = chess.Board()
        trusted.push_uci("e2e4")
        trusted.push_uci("f7f6")
        actual = trusted.copy(stack=True)
        actual.push_uci("d1h5")
        self.assertTrue(actual.is_check())
        hinted = chess.Board(actual.fen())
        hinted.turn = trusted.turn
        self.assertFalse(hinted.is_valid())
        accepted, reason = reconcile_reconstruction(trusted, hinted, turn_is_hint=True)
        self.assertEqual(reason, "legal-transition:d1h5")
        self.assertEqual(accepted.fen(), actual.fen())
        verdicts = {square: SquareVerdict(
            actual.piece_at(square).symbol() if actual.piece_at(square) else "empty",
            0.99, True, 3) for square in chess.SQUARES}
        reconstructed = BoardReconstructor().reconstruct(verdicts, trusted.turn)
        self.assertIsNotNone(reconstructed.board)
        self.assertEqual(reconstructed.board.turn, actual.turn)

    def test_two_ply_live_catchup_preserves_confirmed_history(self):
        trusted = chess.Board()
        actual = trusted.copy(stack=True)
        actual.push_uci("e2e4")
        actual.push_uci("e7e5")
        hinted = chess.Board(actual.fen())
        accepted, reason = reconcile_reconstruction(
            trusted, hinted, turn_is_hint=True)
        self.assertEqual(reason, "legal-catchup:e2e4,e7e5")
        self.assertEqual(accepted.fen(), actual.fen())
        self.assertEqual([move.uci() for move in accepted.move_stack],
                         ["e2e4", "e7e5"])

    def test_reference_position_preserves_piece_identity_and_rejects_wrong_move(self):
        fen = "r4rk1/ppp2pp1/5n1p/nP2R3/8/2q5/P2NQPPP/1RB3K1 b - - 0 1"
        expected = chess.Board(fen)
        verdicts = {square: SquareVerdict(
            expected.piece_at(square).symbol() if expected.piece_at(square) else "empty",
            0.99, True, 3) for square in chess.SQUARES}
        result = BoardReconstructor().reconstruct(verdicts, chess.BLACK)
        self.assertIsNotNone(result.board)
        self.assertEqual(result.board.board_fen(), expected.board_fen())
        self.assertEqual(result.board.piece_at(chess.A5), chess.Piece(chess.KNIGHT, chess.BLACK))
        self.assertEqual(result.board.piece_at(chess.E5), chess.Piece(chess.ROOK, chess.WHITE))
        self.assertEqual(result.board.piece_at(chess.F6), chess.Piece(chess.KNIGHT, chess.BLACK))
        self.assertNotIn(chess.Move.from_uci("a5e5"), result.board.legal_moves)

    def test_missing_or_unconfirmed_square_never_reconstructs(self):
        board = chess.Board()
        verdicts = {square: SquareVerdict(
            board.piece_at(square).symbol() if board.piece_at(square) else "empty",
            0.99, True, 3) for square in chess.SQUARES}
        del verdicts[chess.A3]
        missing = BoardReconstructor().reconstruct(verdicts, chess.WHITE)
        self.assertIsNone(missing.board)
        self.assertIn(chess.A3, missing.unconfirmed_squares)
        verdicts[chess.A3] = SquareVerdict("empty", 0.99, False, 2,
                                           "stability-pending")
        uncertain = BoardReconstructor().reconstruct(verdicts, chess.WHITE)
        self.assertIsNone(uncertain.board)
        self.assertIn(chess.A3, uncertain.unconfirmed_squares)

    def test_same_placement_preserves_history(self):
        trusted = chess.Board()
        trusted.push_uci("e2e4")
        observed = chess.Board(trusted.fen())
        observed.halfmove_clock = 9
        observed.fullmove_number = 17
        accepted, reason = reconcile_reconstruction(trusted, observed)
        self.assertEqual(reason, "confirmed-placement")
        self.assertEqual(accepted.fen(), trusted.fen())
        self.assertEqual(len(accepted.move_stack), 1)

    def test_template_start_placement_preserves_repetition_history(self):
        trusted = chess.Board()
        for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
            trusted.push_uci(move)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = trusted
        player._screen_only_template_board = lambda frame, turn_hint: (
            chess.Board(trusted.fen()), {"weak": 0, "mean_distance": 0.0})
        player._best_occupancy_score = lambda board, frame: {
            "diff": 0, "count_delta": 0, "jaccard": 1.0}
        player._screen_candidate_identity_confident = lambda *args, **kwargs: (
            True, {"source": "test"})
        player.log = lambda message: None
        self.assertTrue(player._try_template_reconstruction(object()))
        self.assertEqual(player.board.fen(), trusted.fen())
        self.assertEqual(len(player.board.move_stack), 4)
        self.assertEqual(player.board.fullmove_number, 3)

    def test_capture_castling_en_passant_and_promotion(self):
        cases = (
            ("r1bqkb1r/ppppn1pp/2n5/4p3/2B1p3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6", "f3e5"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", "d5e6"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        )
        for fen, uci in cases:
            with self.subTest(uci=uci):
                trusted = chess.Board(fen)
                self.assertIn(chess.Move.from_uci(uci), trusted.legal_moves)
                expected = trusted.copy(stack=True)
                expected.push_uci(uci)
                accepted, reason = reconcile_reconstruction(
                    trusted, chess.Board(expected.fen()))
                self.assertEqual(reason, f"legal-transition:{uci}")
                self.assertEqual(accepted.fen(), expected.fen())

    def test_unexplained_turn_and_orientation_are_rejected(self):
        trusted = chess.Board(GOOD_FEN)
        same_turn = chess.Board(GOOD_FEN)
        same_turn.remove_piece_at(chess.E4)
        self.assertEqual(reconcile_reconstruction(trusted, same_turn)[1],
                         "same-turn-difference")
        rotated = chess.Board()
        rotated.clear_board()
        for square, piece in trusted.piece_map().items():
            rotated.set_piece_at(63 - square, piece)
        rotated.turn = chess.BLACK
        accepted, _ = reconcile_reconstruction(trusted, rotated)
        self.assertIsNone(accepted)

    def test_diff_move_preserves_tracked_metadata_for_same_placement_and_turn(self):
        tracked = chess.Board()
        tracked.push_uci("e2e4")
        reconstructed = tracked.copy(stack=False)
        reconstructed.castling_rights = 0
        reconstructed.halfmove_clock = 12
        reconstructed.fullmove_number = 7
        self.assertEqual(tracked.board_fen(), reconstructed.board_fen())
        self.assertEqual(tracked.turn, reconstructed.turn)
        self.assertEqual(ScreenAutoPlayer._diff_move(tracked, reconstructed),
                         (None, "same"))

    def test_opponent_resync_uses_exact_occupancy_before_full_reconstruction(self):
        player = self._screen_player()
        frame = object()
        player._trusted_legal_lineage = True
        player._resyncs = 0
        player._desync_streak = 0
        player._check_game_end = lambda **kwargs: False
        player._capture = lambda: frame
        player._best_occupancy_score = lambda board, current: {
            "diff": 0, "count_delta": 0, "jaccard": 1.0}
        player._get_current_sample = lambda: "baseline"
        player._board_roi_gray = lambda current: "roi"
        player._diag_error = Mock(side_effect=AssertionError)
        player._reconstruct = Mock(side_effect=AssertionError)
        player.log = Mock()
        before = player.board.fen()

        self.assertTrue(player._resync_or_halt(
            "realtime:opponent-unrecognized-transition"))

        self.assertEqual(player.board.fen(), before)
        self.assertEqual(player._screen_state_proof, "trusted-lineage-resync")
        self.assertTrue(player._screen_state_verified)
        self.assertEqual(player.baseline, "baseline")
        self.assertEqual(player.last_frame_bgr, "roi")
        player._reconstruct.assert_not_called()
        player._diag_error.assert_not_called()

    def test_reconstructor_rejects_impossible_material(self):
        board = chess.Board(BAD_FEN)
        verdicts = {square: SquareVerdict(
            board.piece_at(square).symbol() if board.piece_at(square) else "empty",
            0.99, True, 3) for square in chess.SQUARES}
        result = BoardReconstructor().reconstruct(verdicts, chess.WHITE)
        self.assertIsNone(result.board)

    def test_background_snapshot_rejects_impossible_material(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board(BAD_FEN)
        self.assertIsNone(player.position_snapshot())

    def test_board_push_rejects_stale_illegal_move(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        before = player.board.fen()
        self.assertFalse(player._board_push(chess.Move.from_uci("e7e5")))
        self.assertEqual(player.board.fen(), before)

    def test_hint_resync_retires_stale_arrow(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board(GOOD_FEN)
        player.stop_event = threading.Event()
        player._hint_pending = {"fen": chess.Board().fen()}
        retired = []
        player._hint_retire_arrow = lambda: retired.append(True)
        self.assertEqual(player._hint_pending_wait(object()), "waiting")
        self.assertIsNone(player._hint_pending)
        self.assertEqual(retired, [True])

    def test_sync_and_resync_retire_stale_arrow(self):
        for state in (ScreenState.SYNC_POSITION, ScreenState.RESYNC):
            with self.subTest(state=state):
                player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
                player.hint_mode = True
                player.state = ScreenState.WAIT_OPPONENT
                player._state_entered = 0.0
                player._board_lock = None
                player._event_counts = {f"state:{value}": 0 for value in (
                    ScreenState.SYNC_POSITION, ScreenState.WAIT_STABLE,
                    ScreenState.RESYNC)}
                player.log = lambda message: None
                player._govern_resources = lambda: None
                retired = []
                player._hint_retire_arrow = lambda: retired.append(True)
                player._set_state(state)
                self.assertEqual(retired, [True])

    def test_long_legal_lineage(self):
        rng = random.Random(19)
        trusted = chess.Board()
        for ply in range(80):
            if trusted.is_game_over():
                break
            expected = trusted.copy(stack=True)
            expected.push(rng.choice(list(expected.legal_moves)))
            accepted, reason = reconcile_reconstruction(
                trusted, chess.Board(expected.fen()))
            self.assertIsNotNone(accepted, reason)
            self.assertEqual(accepted.fen(), expected.fen())
            self.assertEqual(len(accepted.move_stack), ply + 1)
            trusted = accepted

    def test_tracker_reconciles_split_brain_with_live_occupancy(self):
        trusted = chess.Board(GOOD_FEN)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board(BAD_FEN)
        player._tracker = BoardStateTracker()
        player._tracker.confirm(trusted, {"source": "opponent-move"})
        player._observer = None
        player.log = lambda message: None
        player._best_occupancy_score = lambda board, frame: (
            {"diff": 0, "count_delta": 0, "jaccard": 1.0}
            if board.board_fen() == trusted.board_fen()
            else {"diff": 31, "count_delta": 15, "jaccard": 0.2})
        self.assertTrue(player._reconcile_tracker_from_screen(object()))
        self.assertEqual(player.board.fen(), trusted.fen())
        self.assertEqual(player._screen_state_proof,
                         "tracker-screen-reconciliation")

    def test_tracker_does_not_roll_back_new_legal_move(self):
        tracked = chess.Board()
        current = tracked.copy(stack=True)
        current.push_uci("e2e4")
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = current
        player._tracker = BoardStateTracker()
        player._tracker.confirm(tracked, {"source": "previous-ply"})
        self.assertFalse(player._reconcile_tracker_from_screen(object()))
        self.assertEqual(player.board.fen(), current.fen())

    def test_occupancy_repair_cannot_rewrite_confirmed_lineage(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board(GOOD_FEN)
        player.sampler = object()
        player._trusted_legal_lineage = True
        player._screen_occupancy_sets = lambda frame: self.fail(
            "confirmed history must not reach placement repair")
        self.assertFalse(player._repair_piece_placement_from_occupancy(object()))
        self.assertEqual(player.board.fen(), GOOD_FEN)

    def test_animation_frames_are_not_stable(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player.sampler = type("Sampler", (), {
            "square_images": lambda self, frame: {sq: frame for sq in chess.SQUARES}})()
        player.reconciler = type("Reconciler", (), {
            "_diff": lambda self, a, b: float(np.max(np.abs(a - b)))})()
        frames = [np.full((2, 2), value, dtype=float)
                  for value in (0.0, 0.4, 0.8, 1.0, 1.0, 1.0, 1.0)]
        index = [0]

        def capture():
            selected = frames[min(index[0], len(frames) - 1)]
            index[0] += 1
            player._capture_seq = index[0]
            return selected

        player._capture = capture
        stable, accepted = player.wait_stable_sample(settle_s=0.035)
        self.assertTrue(accepted)
        self.assertEqual(float(stable[0][0, 0]), 1.0)
        self.assertGreaterEqual(index[0], 7)

    def test_duplicate_broker_frame_is_not_stability_evidence(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player._capture_seq = 1
        player._capture = lambda: np.zeros((2, 2), dtype=float)
        player.sampler = type("Sampler", (), {
            "square_images": lambda self, frame: {sq: frame for sq in chess.SQUARES}})()
        player.reconciler = type("Reconciler", (), {
            "_diff": lambda self, a, b: 0.0})()
        _, accepted = player.wait_stable_sample(settle_s=0.035)
        self.assertFalse(accepted)


if __name__ == "__main__":
    unittest.main()
