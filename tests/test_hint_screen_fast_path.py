import unittest
from types import SimpleNamespace
from unittest.mock import patch

import chess

from screen_autoplay import ScreenAutoPlayer


class HintScreenFastPathTests(unittest.TestCase):
    def player(self, anchor):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("c7c5")
        player.board = board
        player.hint_mode = True
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.flipped = False
        player.side = "white"
        player.sampler = None
        player._screen_state_verified = False
        player._screen_state_proof = "fresh-screen-failed"
        player._resume_source = ""
        player._turn_uncertain = False
        player._live_screen_fail_streak = 0
        player._screen_capture_seq = 0
        player._last_live_screen_at = 0.0
        player._last_live_piece_fen = ""
        player._turn_uncertain = False
        player.stop_event = SimpleNamespace(is_set=lambda: False,
                                            wait=lambda duration: None)
        player.log = lambda message: None
        player._preferred_flipped_for_side = lambda: None
        player._capture = lambda: object()
        player._reconcile_tracker_from_screen = lambda frame: None
        player.builtin_calls = []
        player._builtin_live_board = lambda frame, turn: (
            player.builtin_calls.append((frame, turn)) or
            (None, None, {"reason": "vision-unconfirmed"}))
        player._recent_opponent_transition_anchor = lambda *args, **kwargs: (
            True, dict(anchor))
        player._best_occupancy_score = lambda board, frame: {
            "diff": anchor.get("diff", 1),
            "count_delta": anchor.get("count_delta", 1),
            "jaccard": anchor.get("jaccard", 0.966),
        }
        player._maybe_resolve_promotion_dialog = lambda frame, where: False
        player._diag_error = lambda *args, **kwargs: None
        return player

    def test_recent_legal_transition_anchor_reuses_tracked_hint_position(self):
        player = self.player({
            "age": 1.2, "diff": 0, "count_delta": 0,
            "jaccard": 1.0, "move": "c7c5",
            "proof": "LEGAL TRANSITION CONSENSUS",
        })
        fen = player.board.fen()
        self.assertTrue(player._fresh_board_from_screen())
        self.assertEqual(player.board.fen(), fen)
        self.assertEqual(player._screen_state_proof,
                         "fresh-live-transition-anchor")
        self.assertEqual(player.builtin_calls, [])

    def test_transition_anchor_rejects_any_occupancy_error(self):
        player = self.player({
            "age": 1.2, "diff": 1, "count_delta": 0,
            "jaccard": 0.966, "move": "c7c5",
            "proof": "LEGAL TRANSITION CONSENSUS",
        })
        self.assertFalse(player._fresh_board_from_screen())
        self.assertFalse(player._screen_state_verified)


class HintStartupBypassTests(unittest.TestCase):
    def player(self, delta):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_startup_bypass_used = False
        player._sync_searches_started = 0
        player._verified_moves = 0
        player._resume_source = "live-opening-startpos"
        player.board = chess.Board()
        player._startup_piece_baseline = {
            square: square for square in chess.SQUARES
        }
        player._capture = lambda: object()
        player.sampler = SimpleNamespace(piece_square_images=lambda frame: {
            square: square for square in chess.SQUARES
        })
        player._piece_delta_changes = lambda base, current: {
            square: (delta if square == 0 else 0.0)
            for square in chess.SQUARES
        }
        player.log = lambda message: None
        return player

    def test_untouched_live_start_position_allows_one_hint_only_bypass(self):
        player = self.player(0.0)
        self.assertTrue(player._hint_startup_bypass_ok())
        self.assertTrue(player._hint_startup_bypass_used)
        self.assertFalse(player._hint_startup_bypass_ok())

    def test_changed_start_position_does_not_bypass_fresh_screen_proof(self):
        player = self.player(2.0)
        self.assertFalse(player._hint_startup_bypass_ok())
        self.assertFalse(player._hint_startup_bypass_used)

    def test_incomplete_live_square_sample_does_not_bypass_fresh_screen_proof(self):
        player = self.player(0.0)
        player.sampler = SimpleNamespace(piece_square_images=lambda frame: {
            square: square for square in list(chess.SQUARES)[:-1]
        })
        self.assertFalse(player._hint_startup_bypass_ok())
        self.assertFalse(player._hint_startup_bypass_used)

    def test_incomplete_startup_baseline_does_not_bypass_fresh_screen_proof(self):
        player = self.player(0.0)
        player._startup_piece_baseline.pop(0)
        self.assertFalse(player._hint_startup_bypass_ok())
        self.assertFalse(player._hint_startup_bypass_used)


class HintDiagnosticTests(unittest.TestCase):
    def test_errors_include_cause_path_action_and_suppressed_repeat_count(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        events = []
        player.log = events.append
        player._diag_error_last = {}
        player._diag_error_suppressed = {}
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[10.0, 10.1, 41.0]):
            player._diag_error("hint", "consistency-block",
                               detail="screen-vs-internal",
                               context="source=hint-user-move; revision=3")
            player._diag_error("hint", "consistency-block",
                               detail="screen-vs-internal",
                               context="source=hint-user-move; revision=3")
            player._diag_error("hint", "consistency-block",
                               detail="screen-vs-internal",
                               context="source=hint-user-move; revision=3")
        self.assertEqual(len(events), 2)
        for field in ("what=", "cause=", "how=", "action=", "detail="):
            self.assertIn(field, events[0])
        self.assertIn("свежая позиция экрана отличается", events[0])
        self.assertIn("repeats=1", events[1])
