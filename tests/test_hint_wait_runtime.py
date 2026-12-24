import ast
import json
import os
import queue
import subprocess
import sys
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np
import hint_sync_ipc

from chess_ai_pro_launcher import ScreenAutoLauncher
from gui.hint_overlay import Overlay
from screen_autoplay import BoardGeometry, PROFILES, ScreenAutoPlayer, ScreenBoardDetector, ScreenState
from tests.test_live_replay import ReplayPlayer, paint


class HintWaitRuntimeTests(unittest.TestCase):
    def test_overlay_rejects_stale_hint_after_board_returns(self):
        overlay = Overlay.__new__(Overlay)
        overlay._board_hidden_at = None
        old_hint = {"kind": "hint", "ts": 1.0}
        with patch("gui.hint_overlay.time.time", return_value=10.0):
            self.assertEqual(overlay._fresh_hint_after_board_return(
                old_hint, False), old_hint)
        self.assertIsNone(overlay._fresh_hint_after_board_return(old_hint, True))
        fresh_hint = {"kind": "hint", "ts": 10.1}
        self.assertEqual(overlay._fresh_hint_after_board_return(
            fresh_hint, True), fresh_hint)
        self.assertIsNone(overlay._board_hidden_at)

    def test_manual_turn_sync_request_is_consumed_once_and_stale_requests_are_ignored(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = Mock()
        with TemporaryDirectory() as folder:
            request_path = Path(folder) / "manual-turn-sync.request"
            with patch.dict(os.environ, {
                    "CHESS_HINT_TURN_SYNC_FILE": str(request_path)}):
                request_path.write_text(json.dumps({
                    "request": "sync_live_turn",
                    "requested_at": time.time(),
                }), encoding="utf-8")
                self.assertTrue(player._consume_hint_turn_sync_request())
                self.assertFalse(request_path.exists())
                self.assertFalse(player._consume_hint_turn_sync_request())
                request_path.write_text(json.dumps({
                    "request": "sync_live_turn",
                    "requested_at": time.time() - 31,
                }), encoding="utf-8")
                self.assertFalse(player._consume_hint_turn_sync_request())
                self.assertFalse(request_path.exists())

    def test_manual_turn_sync_requests_fresh_frame_without_overriding_turn(self):
        import screen_autoplay as rt

        player = SimpleNamespace(
            hint_mode=True,
            _process_hint_turn_sync_request=Mock(return_value=True),
            turn_ownership=Mock(return_value={"our_turn": False}),
            log=Mock(),
        )
        controller = rt.RealtimeController.__new__(rt.RealtimeController)
        controller.player = player
        controller.broker = SimpleNamespace(request_full_frame=Mock())

        self.assertTrue(controller._handle_hint_turn_sync_request())
        player._process_hint_turn_sync_request.assert_called_once_with(
            controller.broker)
        self.assertFalse(hasattr(player, "board"))

    def test_hint_sync_request_reconciles_live_turn_from_legacy_waiter(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_sync_poll_due = 0.0
        player._consume_hint_turn_sync_request = Mock(return_value={
            "request_id": "manual-1"})
        player._publish_hint_sync_result = Mock()
        player._resync_or_halt = Mock(return_value=True)
        player.turn_ownership = Mock(return_value={"our_turn": True})
        player.log = Mock()
        broker = SimpleNamespace(request_full_frame=Mock())

        self.assertTrue(player._process_hint_turn_sync_request(broker))
        broker.request_full_frame.assert_called_once_with()
        player._resync_or_halt.assert_called_once_with(
            "manual-own-turn-request")
        self.assertIn("confirmed", [call.args[1]
                                    for call in player._publish_hint_sync_result.call_args_list])
        self.assertTrue(player._force_fresh_search)

    def test_manual_sync_sets_user_turn_only_after_verified_live_resync(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_sync_poll_due = 0.0
        player._consume_hint_turn_sync_request = Mock(return_value={
            "request_id": "manual-2", "force_own_turn": True})
        player._publish_hint_sync_result = Mock()
        player._resync_or_halt = Mock(return_value=True)
        player.turn_ownership = Mock(return_value={
            "player_color": "white", "our_turn": False})
        player._screen_state_verified = True
        player._turn_uncertain = True
        player._turn_uncertain_evidence = {"stale": True}
        player.board = chess.Board()
        player._hard_reset_coordinator = Mock()
        player.log = Mock()

        self.assertTrue(player._process_hint_turn_sync_request())
        self.assertEqual(player.board.turn, chess.WHITE)
        self.assertFalse(player._turn_uncertain)
        self.assertTrue(player._force_fresh_search)
        player._hard_reset_coordinator.assert_called_once_with(
            "manual-own-turn-request")
        self.assertIn("forced_own_turn", [
            call.args[1] for call in player._publish_hint_sync_result.call_args_list])

    def test_opponent_waiter_polls_manual_turn_sync_requests(self):
        source = Path(__file__).resolve().parents[1] / "screen_autoplay.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        player_class = next(node for node in tree.body
                            if isinstance(node, ast.ClassDef)
                            and node.name == "ScreenAutoPlayer")
        waiter = next(node for node in player_class.body
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.name == "_wait_for_opponent_move")
        self.assertTrue(any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_process_hint_turn_sync_request"
            for node in ast.walk(waiter)))

    def test_forced_provisional_hint_is_green_confident_user_hint(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = chess.Board()
        player._consistency_monitor = None
        player._detect_instant_move = Mock(
            return_value=(chess.Move.from_uci("e2e4"), "only-legal-move"))
        publish = Mock(return_value=True)
        player._hint_publish = publish
        player.log = lambda _message: None
        with patch("screen_autoplay._board_window_in_background",
                   return_value=False):
            self.assertTrue(player._hint_publish_provisional(player.board))
        publish.assert_called_once_with(
            chess.Move.from_uci("e2e4"), _searched=False,
            _kind="hint", _confidence_level="confident",
            _provisional=False)

    def test_memory_provisional_hint_stays_yellow_until_search_confirms(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = chess.Board()
        player._consistency_monitor = None
        player._detect_instant_move = Mock(return_value=(None, None))
        player._memory_lookup = Mock(return_value=(
            chess.Move.from_uci("e2e4"), "memory-deep", {}))
        player._hint_publish = Mock(return_value=True)
        player.log = lambda _message: None
        with patch("screen_autoplay._board_window_in_background",
                   return_value=False):
            self.assertTrue(player._hint_publish_provisional(player.board))
        player._hint_publish.assert_called_once_with(
            chess.Move.from_uci("e2e4"), _searched=False,
            _kind="hint", _confidence_level="uncertain",
            _provisional=True)

    def test_wait_stable_transition_does_not_remove_arrow(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.state = rt.ScreenState.WAIT_OPPONENT
        player._state_entered = time.monotonic()
        player._event_counts = Counter()
        player._wait_stable_recovery_due_at = 0.0
        player._wait_stable_watchdog_attempts = 0
        player._wait_stable_watchdog_last_at = 0.0
        player._runtime_reports = None
        player._hint_retire_arrow = Mock()
        player.log = lambda _message: None
        player._govern_resources = lambda: None
        player._set_state(rt.ScreenState.WAIT_STABLE)
        player._hint_retire_arrow.assert_not_called()

    def test_unconfirmed_hint_arrow_survives_resync_cleanup(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._hint_pending = {"fen": chess.Board().fen(), "uci": "e2e4"}
        player._hint_forecast_signature = "active"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            path.write_text("{}", encoding="utf-8")
            player._hint_path = lambda: path
            player._hint_retire_arrow()
            self.assertTrue(path.exists())
            self.assertEqual(player._hint_forecast_signature, "active")
            player._hint_retire_arrow(force=True)
            self.assertFalse(path.exists())

    def player(self, result):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.opponent_poll_interval = 1.0 / PROFILES["165 Hz Ultra"].target_capture_hz
        player.stop_event = Mock(spec=threading.Event)
        player._hint_pending_wait = Mock(return_value=result)
        return player

    def test_waiting_uses_initialized_profile_interval(self):
        player = self.player("waiting")
        frame = object()
        for sequence in range(100):
            self.assertEqual(player._hint_wait_for_user(frame, sequence), "waiting")
        self.assertEqual(player.stop_event.wait.call_count, 100)
        player.stop_event.wait.assert_called_with(player.opponent_poll_interval)
        player._hint_pending_wait.assert_called_with(frame, cap_seq=99)

    def test_confirmed_move_and_stop_do_not_delay_next_state(self):
        for result in ("moved", "stop"):
            with self.subTest(result=result):
                player = self.player(result)
                self.assertEqual(player._hint_wait_for_user(object(), 2), result)
                player.stop_event.wait.assert_not_called()

    def test_main_loop_uses_checked_wait_path(self):
        tree = ast.parse(Path("screen_autoplay.py").read_text(encoding="utf-8"))
        player = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ScreenAutoPlayer")
        run = next(node for node in player.body if isinstance(node, ast.FunctionDef) and node.name == "run")
        attributes = [node.attr for node in ast.walk(run) if isinstance(node, ast.Attribute)]
        self.assertIn("_hint_wait_for_user", attributes)
        self.assertIn("_finish_hint_wait_if_game_ended", attributes)
        self.assertIn("_opponent_wait_game_end_confirmed", attributes)
        self.assertNotIn("opponent_poll", attributes)

    def test_wait_opponent_catchup_is_one_ply_and_reconfirmed(self):
        tree = ast.parse(Path("screen_autoplay.py").read_text(encoding="utf-8"))
        player = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ScreenAutoPlayer")
        wait = next(node for node in player.body if isinstance(node, ast.FunctionDef) and node.name == "_wait_for_opponent_move")
        calls = [node for node in ast.walk(wait) if isinstance(node, ast.Call)]
        rank_calls = [
            node for node in calls
            if isinstance(node.func, ast.Attribute)
            and node.func.attr == "_rank_untracked_screen_sequence"
        ]
        self.assertTrue(
            any(
                keyword.arg == "max_plies"
                and isinstance(keyword.value, ast.Name)
                and keyword.value.id == "_seq_depth"
                for call in rank_calls for keyword in call.keywords
            ) and any(
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "_seq_depth"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Constant)
                and node.value.value == 1
                for node in ast.walk(wait)
            ),
            "WAIT_OPPONENT catch-up must never advance beyond the opponent's one move",
        )
        self.assertTrue(
            any(
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "_confirm_wait_opponent_screen_sequence"
                for node in calls
            ),
            "WAIT_OPPONENT catch-up must confirm the same screen move on a later frame",
        )
        self.assertTrue(
            any(
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "_confirm_wait_opponent_screen_sequence"
                and any(
                    keyword.arg == "capture_seq"
                    and isinstance(keyword.value, ast.Name)
                    and keyword.value.id == "_tick_seq"
                    for keyword in node.keywords
                )
                for node in calls
            ),
            "WAIT_OPPONENT confirmation must use distinct captured frames",
        )

    def test_wait_opponent_sequence_requires_two_separated_frames(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        move = chess.Move.from_uci("e7e5")

        self.assertFalse(
            player._confirm_wait_opponent_screen_sequence(
                [move], capture_seq=10, now=10.0))
        self.assertFalse(
            player._confirm_wait_opponent_screen_sequence(
                [move], capture_seq=10, now=10.2))
        self.assertTrue(
            player._confirm_wait_opponent_screen_sequence(
                [move], capture_seq=11, now=10.9))
        self.assertEqual(player.board.peek().uci(), "e2e4")

    def test_wait_opponent_sequence_rejects_multi_ply_and_restarts_confirmation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        opponent_move = chess.Move.from_uci("e7e5")
        followup_move = chess.Move.from_uci("g1f3")

        self.assertFalse(
            player._confirm_wait_opponent_screen_sequence(
                [opponent_move], capture_seq=1, now=10.0))
        self.assertFalse(
            player._confirm_wait_opponent_screen_sequence(
                [opponent_move, followup_move], capture_seq=2, now=10.9))
        self.assertFalse(
            player._confirm_wait_opponent_screen_sequence(
                [opponent_move], capture_seq=3, now=11.8))
        self.assertTrue(
            player._confirm_wait_opponent_screen_sequence(
                [opponent_move], capture_seq=4, now=12.7))

    def test_waiting_hint_finishes_when_resignation_is_confirmed(self):
        player = self.player("waiting")
        player.stop_event = threading.Event()
        player._check_game_end = Mock(return_value=True)
        player._hint_transition = Mock()
        player._finish_and_maybe_continue = Mock(return_value=True)

        self.assertTrue(player._finish_hint_wait_if_game_ended("waiting"))

        player._check_game_end.assert_called_once_with(resignation_only=True)
        player._hint_transition.assert_called_once_with(
            "GAME_OVER", "resignation flag")
        player._finish_and_maybe_continue.assert_called_once_with()

    def test_waiting_hint_preserves_manual_result_reason(self):
        player = self.player("waiting")
        player.stop_event = threading.Event()
        player._gameover_proof_source = "manual-result"
        player._check_game_end = Mock(return_value=True)
        player._hint_transition = Mock()
        player._finish_and_maybe_continue = Mock(return_value=True)

        self.assertTrue(player._finish_hint_wait_if_game_ended("waiting"))

        player._hint_transition.assert_called_once_with(
            "GAME_OVER", "manual result")

    def test_stopped_hint_wait_does_not_finish_or_consume_result(self):
        player = self.player("stop")
        player.stop_event = threading.Event()
        player._check_game_end = Mock(return_value=True)
        player._finish_and_maybe_continue = Mock()

        self.assertIsNone(player._finish_hint_wait_if_game_ended("stop"))

        player._check_game_end.assert_not_called()
        player._finish_and_maybe_continue.assert_not_called()

    def test_real_waiter_adopts_other_legal_moves_across_six_plies(self):
        player = ReplayPlayer().p
        player.opponent_poll_interval = 1.0 / PROFILES["165 Hz Ultra"].target_capture_hz
        expected = chess.Board()
        sequence = 0
        moves = ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "e7e6"]
        for uci in moves:
            before = paint(expected)
            alternative = next(move.uci() for move in expected.legal_moves if move.uci() != uci)
            player._hint_pending = {
                "fen": expected.fen(), "board": expected.copy(stack=True),
                "uci": alternative, "sig": player._midgame_occ_signature(before),
                "pre_occ": set(expected.piece_map()), "pre_thr": 9.0,
                "flipped": False, "proof": "replay", "revision": sequence,
                "cand": None, "hits": 0, "cand_key": None, "ranked_sig": None,
                "armed_at": time.monotonic(), "wait_logged_at": 0.0, "searched": True,
            }
            player._capture = lambda: before
            for _ in range(3):
                sequence += 1
                self.assertEqual(player._hint_wait_for_user(before.copy(), sequence), "waiting")
            move = chess.Move.from_uci(uci)
            expected.push(move)
            after = paint(expected, highlights=(move.from_square, move.to_square))
            player._capture = lambda: after
            result = "waiting"
            for _ in range(4):
                sequence += 1
                result = player._hint_wait_for_user(after.copy(), sequence)
                if result == "moved":
                    break
            self.assertEqual(result, "moved", uci)
            self.assertEqual(player.board.fen(), expected.fen())
            self.assertIsNone(player._hint_pending)
            self.assertEqual(player._resync_calls, [])
        self.assertEqual([move.uci() for move in player.board.move_stack], moves)

    def test_hint_prediction_publishes_current_ponder_lines_without_probabilities(self):
        import screen_autoplay as rt

        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.flipped = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = board
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._internal_game_id = lambda: "game-1:2:1"
        player._hint_expected_reply = None
        player._hint_square_xy = lambda square: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._hint_piece_center_xy = lambda square, frame=None: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._input_board_box = lambda: (0, 0, 800, 800)
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        logs = []
        player.log = logs.append
        snapshot = {
            "root_fen": board.fen(),
            "gen": 4,
            "best_reply": "e2e4",
            "replies": {
                "e2e4": {"score_cp": -20, "depth": 18},
                "d2d4": {"score_cp": -10, "depth": 17},
                "g1f3": {"score_cp": -5, "depth": 16},
                "b1c3": {"score_cp": -3, "depth": 12},
            },
        }
        coordinate_calls = 0

        def advance_ponder_generation_during_publish(square):
            nonlocal coordinate_calls
            coordinate_calls += 1
            if coordinate_calls == 1:
                snapshot["gen"] = 5
            return (
                float(chess.square_file(square) * 50),
                float(chess.square_rank(square) * 50))

        player._hint_square_xy = advance_ponder_generation_during_publish
        player._sf_ponder_snapshot = lambda: snapshot
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            with patch("screen_autoplay.pyautogui.size",
                       return_value=SimpleNamespace(width=1280, height=720)):
                with patch("screen_autoplay._board_window_in_background",
                           return_value=False):
                    self.assertTrue(player._hint_publish_opponent_prediction())
                payload = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    payload["prediction_key"]["ponder_generation"], 4)
                self.assertEqual(snapshot["gen"], 5)
                payload["ts"] = 1.0
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertTrue(player._hint_publish_opponent_prediction())
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["kind"], "opponent_prediction")
        self.assertEqual(payload["uci"], "e2e4")
        self.assertTrue(payload["flipped"])
        self.assertEqual(payload["prediction_san"], "e4")
        self.assertEqual(payload["revision"], 7)
        self.assertEqual(payload["prediction_generation"], 2)
        self.assertEqual(payload["prediction_key"]["ponder_generation"], 5)
        self.assertEqual([row["san"] for row in payload["alternatives"]],
                         ["d4", "Nf3", "Nc3"])
        self.assertEqual([row["san"] for row in payload["opponent_worst_moves"]],
                         ["Nf3", "d4"])
        self.assertFalse(any("probability" in key for key in payload))
        self.assertEqual(sum("[hint-prediction]" in item for item in logs), 1)

    def test_hint_prediction_replaces_old_arrow_when_position_is_untrusted(self):
        import screen_autoplay as rt

        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = board
        player._board_lock = threading.RLock()
        player._consistency_monitor = SimpleNamespace(
            allow_hints=lambda: False)
        player._internal_game_id = lambda: "game-1:2:1"
        player._hint_square_xy = lambda square: (0.0, 0.0)
        player._input_board_box = lambda: None
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player.log = lambda message: None
        player._diag_error = lambda *args, **kwargs: None
        player._sf_ponder_snapshot = lambda: {}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            path.write_text(json.dumps({
                "kind": "opponent_prediction",
                "uci": "e2e4",
                "fen": board.fen(),
                "ts": time.time(),
            }), encoding="utf-8")
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            self.assertTrue(player._hint_publish_opponent_prediction())
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["prediction_status"],
                         "Прогноз приостановлен: позиция не синхронизирована")
        self.assertIsNone(payload["from"])
        self.assertIsNone(payload["to"])
        self.assertNotIn("uci", payload)

    def test_hint_prediction_has_legal_fallback_before_ponder_is_ready(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._sf_ponder_snapshot = lambda: {}
        board = chess.Board()
        forecast = player._hint_opponent_forecast(board)
        self.assertIsNotNone(forecast)
        self.assertEqual(forecast[1], "legal-fallback")
        self.assertIn(forecast[0], board.legal_moves)

    def test_hint_prediction_publishes_provisional_fallback_before_ponder(self):
        import screen_autoplay as rt

        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = board
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._internal_game_id = lambda: "game-1:2:1"
        player._hint_expected_reply = None
        player._hint_square_xy = lambda square: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._input_board_box = lambda: (0, 0, 800, 800)
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player.log = lambda message: None
        player._sf_ponder_snapshot = lambda: {}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            with patch("screen_autoplay.pyautogui.size",
                       return_value=SimpleNamespace(width=1280, height=720)):
                self.assertTrue(player._hint_publish_opponent_prediction())
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn(chess.Move.from_uci(payload["uci"]), board.legal_moves)
        self.assertEqual(payload["source"], "legal-fallback")
        self.assertTrue(payload["prediction_provisional"])

    def test_hint_prediction_replaces_stale_candidate_with_refresh_status(self):
        import screen_autoplay as rt

        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.side = "white"
        player.board = board.copy(stack=True)
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._internal_game_id = lambda: "game-1:2:1"
        player._hint_expected_reply = None
        player._hint_square_xy = lambda square: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._hint_piece_center_xy = lambda square, frame=None: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._input_board_box = lambda: (0, 0, 800, 800)
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player.log = lambda message: None
        player._sf_ponder_snapshot = lambda: {}
        stale_position = board.copy(stack=True)
        player.board.push_uci("e2e4")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            with patch("screen_autoplay.pyautogui.size",
                       return_value=SimpleNamespace(width=1280, height=720)):
                self.assertFalse(player._hint_publish_opponent_prediction(
                    stale_position))
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["prediction_status"], "Обновляю прогноз")
        self.assertEqual(payload["fen"], player.board.fen())
        self.assertNotIn("uci", payload)

    def test_king_forecast_is_hidden_when_screen_position_is_stale(self):
        import screen_autoplay as rt

        board = chess.Board("8/5k2/8/8/8/8/8/R6K b - - 0 1")
        self.assertIn(chess.Move.from_uci("f7g8"), board.legal_moves)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = board
        player.side = "white"
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._internal_game_id = lambda: "game-king-stale"
        player._hint_expected_reply = None
        player._sf_ponder_opponent_turn = lambda position: True
        player._sf_ponder_snapshot = lambda: {
            "root_fen": board.fen(),
            "gen": 1,
            "best_reply": "f7g8",
            "replies": {
                "f7g8": {"score_cp": 12, "depth": 18},
                "f7e7": {"score_cp": 10, "depth": 18},
            },
        }
        player._capture = lambda: object()
        player._best_occupancy_score = lambda position, frame: {
            "diff": 1, "jaccard": 0.96, "count_delta": 1}
        player._hint_retire_arrow = lambda **kwargs: None
        player._diag_error = lambda *args, **kwargs: None
        player._hint_square_xy = lambda square: (100.0, 100.0)
        player._hint_piece_center_xy = lambda square, frame=None: (100.0, 100.0)
        player._input_board_box = lambda: (0, 0, 800, 800)
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=1))
        player.log = lambda message: None
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            with patch("screen_autoplay.pyautogui.size",
                       return_value=SimpleNamespace(width=1280, height=720)):
                self.assertTrue(player._hint_publish_opponent_prediction())
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["prediction_status"],
            "Сверяю позицию перед прогнозом короля")
        self.assertNotIn("opponent_worst_moves", payload)
        self.assertNotIn("uci", payload)

    def test_hint_prediction_status_is_not_published_after_checkmate(self):
        import screen_autoplay as rt

        board = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_checkmate())
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = board
        player._board_lock = threading.RLock()
        player._hint_retire_arrow = lambda: None
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            self.assertFalse(
                player._hint_publish_prediction_status("Обновляю прогноз"))
            self.assertFalse(path.exists())

    def test_hint_prediction_status_rechecks_game_identity_before_write(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._game_id = "game-1"
        player._match_generation = 1
        player._series_game_index = 1
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._diag_error = lambda *args, **kwargs: None
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            game_id_reads = 0

            def game_id_changes_before_status_write():
                nonlocal game_id_reads
                game_id_reads += 1
                return "game-1:1:1" if game_id_reads == 1 else "game-2:1:1"

            player._internal_game_id = game_id_changes_before_status_write
            player._hint_path = lambda: path
            self.assertFalse(
                player._hint_publish_prediction_status("Обновляю прогноз"))
            self.assertFalse(path.exists())

    def test_hint_move_write_serializes_state_transition(self):
        import screen_autoplay as rt

        board = chess.Board()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = board
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._internal_game_id = lambda: "game-1:2:1"
        player._hint_expected_reply = None
        player._hint_square_xy = lambda square: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._hint_piece_center_xy = lambda square, frame=None: (
            float(chess.square_file(square) * 50),
            float(chess.square_rank(square) * 50))
        player._input_board_box = lambda: (0, 0, 800, 800)
        player.geom = SimpleNamespace(square=50)
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player.log = lambda message: None
        player._sf_ponder_snapshot = lambda: {}
        player._state_entered = time.monotonic()
        player._event_counts = Counter()
        player._wait_stable_watchdog_attempts = 0
        player._wait_stable_watchdog_last_at = 0.0
        player._govern_resources = lambda: None
        transition_started = threading.Event()
        transition_finished = threading.Event()
        transition = None
        written_payload = {}

        def replace_while_transition_waits(source, target):
            nonlocal transition

            def change_state():
                transition_started.set()
                player._set_state(rt.ScreenState.WAIT_STABLE)
                transition_finished.set()

            transition = threading.Thread(target=change_state)
            transition.start()
            self.assertTrue(transition_started.wait(1.0))
            self.assertFalse(transition_finished.wait(0.03))
            os.replace(source, target)
            written_payload["value"] = json.loads(
                target.read_text(encoding="utf-8"))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = replace_while_transition_waits
            with patch("screen_autoplay.pyautogui.size",
                       return_value=SimpleNamespace(width=1280, height=720)):
                with patch("screen_autoplay._board_window_in_background",
                           return_value=False):
                    self.assertTrue(player._hint_publish_opponent_prediction())
            transition.join(timeout=1.0)
            self.assertFalse(transition.is_alive())
            payload = written_payload["value"]
        self.assertEqual(payload["kind"], "opponent_prediction")
        self.assertEqual(player.state, rt.ScreenState.WAIT_STABLE)

    def test_board_replacement_serializes_with_hint_snapshot(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._board_lock = threading.RLock()
        player.board = chess.Board()
        replacement = chess.Board()
        replacement.push_uci("d2d4")
        replacement_started = threading.Event()
        replacement_finished = threading.Event()

        def replace_board():
            replacement_started.set()
            player.board = replacement
            replacement_finished.set()

        with player._board_lock:
            thread = threading.Thread(target=replace_board)
            thread.start()
            self.assertTrue(replacement_started.wait(1.0))
            self.assertFalse(replacement_finished.wait(0.03))
            self.assertEqual(player.board.fen(), chess.Board().fen())
        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(player.board.fen(), replacement.fen())

    def test_hint_status_write_serializes_state_transition(self):
        import screen_autoplay as rt

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = rt.ScreenState.WAIT_OPPONENT
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._game_id = "game-1"
        player._match_generation = 1
        player._series_game_index = 1
        player._state_entered = time.monotonic()
        player._event_counts = Counter()
        player._wait_stable_watchdog_attempts = 0
        player._wait_stable_watchdog_last_at = 0.0
        player._govern_resources = lambda: None
        player.log = lambda message: None
        player._realtime_controller = SimpleNamespace(
            tracker=SimpleNamespace(revision=7))
        player._internal_game_id = lambda: "game-1:1:1"
        transition_finished = threading.Event()
        transition = None
        written_payload = {}

        def replace_while_transition_waits(source, target):
            nonlocal transition

            def change_state():
                player._set_state(rt.ScreenState.WAIT_STABLE)
                transition_finished.set()

            transition = threading.Thread(target=change_state)
            transition.start()
            self.assertFalse(transition_finished.wait(0.03))
            os.replace(source, target)
            written_payload["value"] = json.loads(
                target.read_text(encoding="utf-8"))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = replace_while_transition_waits
            self.assertTrue(
                player._hint_publish_prediction_status("Обновляю прогноз"))
            transition.join(timeout=1.0)
            self.assertFalse(transition.is_alive())
            payload = written_payload["value"]
        self.assertEqual(payload["prediction_status"], "Обновляю прогноз")
        self.assertEqual(player.state, rt.ScreenState.WAIT_STABLE)

    def test_prediction_overlay_draws_unique_moves_without_text(self):
        class Canvas:
            def __init__(self):
                self.texts = []
                self.lines = 0
                self.polygons = 0
                self.polygon_fills = []
                self.polygon_outlines = []

            def delete(self, tag):
                return None

            def create_text(self, x, y, **kwargs):
                self.texts.append(kwargs.get("text", ""))

            def create_line(self, *args, **kwargs):
                self.lines += 1

            def create_polygon(self, *args, **kwargs):
                self.polygons += 1
                self.polygon_fills.append(kwargs.get("fill"))
                self.polygon_outlines.append(kwargs.get("outline"))

            def create_oval(self, *args, **kwargs):
                return None

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        position = chess.Board()
        position.push_uci("e2e4")
        hint = {
            "kind": "opponent_prediction",
            "uci": "e7e5",
            "alternatives": [
                {"uci": "e7e5"}, {"uci": "c7c5"},
                {"uci": "d7d5"}, {"uci": "f7f5"},
            ],
            "opponent_worst_moves": [
                {"uci": "e7e5"}, {"uci": "d7d5"},
            ],
            "fen": position.fen(),
            "board": [0, 0, 800, 800],
            "flipped": False,
        }
        arrows = Overlay._prediction_arrows(hint)
        overlay._draw(hint)
        self.assertEqual(len(arrows), 4)
        self.assertEqual(len(Overlay._opponent_worst_arrows(hint)), 2)
        self.assertEqual(overlay.canvas.texts, [])
        self.assertEqual(overlay.canvas.polygons, 4)
        self.assertEqual(
            sum(fill == "#bd79f5" or outline == "#bd79f5"
                for fill, outline in zip(overlay.canvas.polygon_fills,
                                         overlay.canvas.polygon_outlines)), 2)

    def test_opponent_king_arrow_is_rejected_when_queen_controls_destination(self):
        position = chess.Board("7Q/5k2/8/8/8/8/8/4K3 b - - 0 1")
        king_move = chess.Move.from_uci("f7g8")
        self.assertNotIn(king_move, position.legal_moves)
        hint = {
            "kind": "opponent_prediction",
            "fen": position.fen(),
            "opponent_worst_moves": [{"uci": king_move.uci()}],
            "board": [0, 0, 800, 800],
            "flipped": False,
        }
        self.assertEqual(Overlay._opponent_worst_arrows(hint), [])

    def test_opponent_predictions_are_blue_and_confident_user_moves_stay_green(self):
        opponent = Overlay._confidence_palette({
            "kind": "opponent_prediction",
            "confidence_level": "engine",
            "confidence": 0.99,
        })
        own = Overlay._confidence_palette({
            "kind": "hint",
            "confidence_level": "engine",
            "confidence": 0.99,
        })
        provisional = Overlay._confidence_palette({
            "kind": "hint",
            "confidence_level": "uncertain",
            "provisional": True,
        })
        self.assertEqual(opponent[0], "#58b9ff")
        self.assertEqual(own[0], "#2bff4d")
        self.assertEqual(provisional[0], "#ffd23f")

    def test_prediction_overlay_status_does_not_draw_old_move(self):
        class Canvas:
            def __init__(self):
                self.texts = []
                self.lines = 0
                self.polygons = 0

            def delete(self, tag):
                return None

            def create_text(self, x, y, **kwargs):
                self.texts.append(kwargs.get("text", ""))

            def create_line(self, *args, **kwargs):
                self.lines += 1

            def create_polygon(self, *args, **kwargs):
                self.polygons += 1

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        overlay._draw({
            "kind": "opponent_prediction",
            "prediction_status": "Расчёт прогноза",
            "prediction_provisional": True,
            "from": None,
            "to": None,
        })
        self.assertEqual(overlay.canvas.texts, [])
        self.assertEqual(overlay.canvas.lines, 0)
        self.assertEqual(overlay.canvas.polygons, 0)

    def test_prediction_overlay_remains_until_writer_clears_hint(self):
        class Canvas:
            def __init__(self):
                self.deleted = 0

            def delete(self, tag):
                self.deleted += 1

            def create_text(self, x, y, **kwargs):
                return None

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        overlay.root = SimpleNamespace(after=lambda delay, callback: None)
        overlay._last_key = ("old",)
        overlay._read_hint = lambda: {
            "kind": "opponent_prediction",
            "uci": "e2e4",
            "fen": chess.STARTING_FEN,
            "ts": 1.0,
        }
        with patch("gui.hint_overlay.time.time", return_value=10.0):
            overlay._tick()
        self.assertEqual(overlay.canvas.deleted, 1)
        self.assertEqual(overlay._last_key[0], "opponent_prediction")

    def test_overlay_uses_green_for_opponent_and_blue_for_own_move(self):
        class Canvas:
            def __init__(self):
                self.fills = []

            def delete(self, _tag):
                return None

            def create_line(self, *_args, **kwargs):
                self.fills.append(kwargs.get("fill"))

            def create_polygon(self, *_args, **kwargs):
                self.fills.append(kwargs.get("fill"))

            def create_oval(self, *_args, **kwargs):
                return None

            def create_text(self, *_args, **kwargs):
                return None

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        board = chess.Board()
        common = {
            "uci": "e2e4", "fen": board.fen(), "board": [0, 0, 800, 800],
            "flipped": False, "width": 10,
        }
        overlay._draw(dict(common, kind="opponent_prediction"))
        self.assertIn("#35baff", overlay.canvas.fills)
        overlay.canvas.fills.clear()
        overlay._draw(common)
        self.assertIn("#2bff4d", overlay.canvas.fills)


class CompactTerminalTests(unittest.TestCase):
    def setUp(self):
        self.launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)

    def message(self, payload):
        return f"[19:02:41.210] [+0055.782s] [#002615] [WAIT_USER_MOVE] {payload}"

    def test_board_diagnostics_are_hidden(self):
        for payload in ("width: 904", "height: 904", "Square size: 113.00", "[dpi] capture=2560x1600", "[diag] {}", '[diag] {"failed_clicks": 0, "errors": {}}', "[board] FAST-GEOMETRY source=cache"):
            self.assertIsNone(self.launcher._terminal_message(self.message(payload)), payload)

    def test_idle_wait_does_not_replace_last_hint(self):
        hint = self.message("[hint] c4d5 score=59 depth=12")
        self.assertIn("Подсказка: c4d5", self.launcher._terminal_message(hint))
        for _ in range(100):
            self.assertIsNone(self.launcher._terminal_message(self.message("[hint] жду твой ход на доске")))

    def test_confirmed_move_is_visible(self):
        text = self.launcher._terminal_message(self.message("[hint] ты сыграл f3d2 — считаю следующую стрелку"))
        self.assertIn("Твой ход принят: f3d2", text)

    def test_unproven_position_requests_manual_confirmation(self):
        payload = (
            "[resume] MANUAL POSITION CONFIRMATION REQUIRED: "
            "placement, turn and move history are not proven; no clicks")
        text = self.launcher._terminal_message(self.message(payload))
        self.assertIn("позиция не подтверждена", text.lower())
        self.assertIn("вручную", text.lower())

    def test_repeated_board_and_errors_are_throttled(self):
        with patch("chess_ai_pro_launcher.time.monotonic", side_effect=[10.0, 10.1, 30.0]):
            self.assertIsNotNone(self.launcher._terminal_message(self.message("BOARD FOUND")))
            self.assertIsNone(self.launcher._terminal_message(self.message("BOARD FOUND")))
            self.assertIsNotNone(self.launcher._terminal_message(self.message("BOARD FOUND")))
        error = self.message("[ERROR] stage=main-loop count=1 type=AttributeError message='missing' action=recover-board")
        changed_count = error.replace("count=1", "count=2")
        self.assertIn("Ошибка: AttributeError", self.launcher._terminal_message(error))
        self.assertIsNone(self.launcher._terminal_message(changed_count))

    def test_structured_hint_error_shows_cause_path_and_action(self):
        error = self.message(
            '[hint] ERROR id=HINT-0001 stage=fresh-screen-proof '
            'what="Позиция не подтверждена" '
            'cause="occupancy diff=2" '
            'how="распознавание кадра не подтвердило легальный переход" '
            'action="покажите доску целиком" detail="revision=3" repeats=0')
        compact = self.launcher._terminal_message(error)
        self.assertIn("Причина: occupancy diff=2", compact)
        self.assertIn("Как возникла: распознавание кадра", compact)
        self.assertIn("Что проверить: покажите доску целиком", compact)


class EngineBoundaryRuntimeTests(unittest.TestCase):
    def test_real_engines_remain_live_and_next_search_changes_game(self):
        import chess.engine
        from tests.runtime_assets import require_stockfish
        executable = require_stockfish()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._sf_lock = threading.RLock()
        player._sf_bg_lock = threading.RLock()
        player._ponder_stop_now = lambda: None
        player.log = lambda message: None
        player._sf_ponder = {"lock": threading.Lock(), "gen": 4,
                            "replies": {"old": {}}, "answers": {"old": {}}}
        player._sf_game_token = object()
        player.stockfish = chess.engine.SimpleEngine.popen_uci(str(executable), timeout=2.0)
        player.stockfish_bg = chess.engine.SimpleEngine.popen_uci(str(executable), timeout=2.0)
        foreground = player.stockfish
        background = player.stockfish_bg
        try:
            board = chess.Board()
            foreground.play(board, chess.engine.Limit(time=0.02), game=player._sf_game_token)
            previous = foreground.protocol.game
            configured = foreground.configure
            foreground.configure = Mock(side_effect=AssertionError("reset must not wait for configuration"))
            background.quit = Mock(side_effect=AssertionError("reset must preserve background engine"))
            started = time.perf_counter()
            self.assertTrue(player._soft_reset_stockfish("runtime-test"))
            self.assertLess(time.perf_counter() - started, 0.5)
            self.assertIs(player.stockfish, foreground)
            self.assertIs(player.stockfish_bg, background)
            self.assertFalse(foreground.returncode.done())
            self.assertFalse(background.returncode.done())
            self.assertEqual(player._sf_ponder["replies"], {})
            self.assertEqual(player._sf_ponder["answers"], {})
            self.assertEqual(player._sf_ponder["gen"], 5)
            foreground.configure = configured
            move = foreground.play(board, chess.engine.Limit(time=0.02), game=player._sf_game_token).move
            self.assertIn(move, board.legal_moves)
            self.assertIs(foreground.protocol.game, player._sf_game_token)
            self.assertIsNot(foreground.protocol.game, previous)
        finally:
            foreground.close()
            background.close()

    def test_exited_engine_requests_restart(self):
        from concurrent.futures import Future

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._sf_lock = threading.RLock()
        player._ponder_stop_now = lambda: None
        player.log = lambda message: None
        code = Future()
        code.set_result(1)
        player.stockfish = Mock(returncode=code)
        self.assertFalse(player._soft_reset_stockfish("dead-engine"))


class LauncherHintStartTests(unittest.TestCase):
    def test_clear_all_overlays_stops_sessions_and_removes_runtime_payloads(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "hints"
            data_dir.mkdir()
            env = {
                "CHESS_HINT_FILE": str(data_dir / "hint.json"),
                "CHESS_HINT_STOP_FILE": str(data_dir / "stop.request"),
                "CHESS_HINT_TURN_SYNC_FILE": str(data_dir / "sync.request"),
            }
            for key, value in env.items():
                if key != "CHESS_HINT_TURN_SYNC_FILE":
                    Path(value).write_text("stale", encoding="utf-8")
            response = Path(env["CHESS_HINT_TURN_SYNC_FILE"]).with_suffix(
                ".response.json")
            response.write_text("stale", encoding="utf-8")
            launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
            launcher.stop = Mock()
            launcher._cancel_hint_poll = Mock()
            launcher._stop_hint_overlay = Mock()
            launcher._stop_review_overlay = Mock()
            launcher._cleanup_stale_overlay_processes = Mock(return_value=2)
            launcher._hint_process_environment = Mock(return_value=(
                root, data_dir, env))
            launcher._worker_log = Mock()
            launcher._sync_hint_controls = Mock()
            launcher.status = SimpleNamespace(set=Mock())

            launcher.clear_all_overlays()

            launcher.stop.assert_called_once_with()
            launcher._cleanup_stale_overlay_processes.assert_called_once_with()
            self.assertFalse(Path(env["CHESS_HINT_FILE"]).exists())
            self.assertFalse(Path(env["CHESS_HINT_STOP_FILE"]).exists())
            self.assertFalse(response.exists())
            self.assertIn("Оверлеи удалены",
                          launcher.status.set.call_args.args[0])

    def test_manual_turn_button_writes_one_shot_sync_request(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "hints"
            data_dir.mkdir()
            request_path = data_dir / "manual-turn-sync.request"
            launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
            launcher._hint_engine_proc = SimpleNamespace(poll=lambda: None)
            launcher._hint_process_environment = Mock(return_value=(
                root, data_dir, {"CHESS_HINT_TURN_SYNC_FILE": str(request_path)}))
            launcher._worker_log = Mock()
            launcher.status = SimpleNamespace(set=Mock())

            self.assertTrue(launcher.request_hint_turn_sync())
            payload = json.loads(request_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["request"], "sync_live_turn")
            self.assertTrue(payload["force_own_turn"])
            self.assertGreater(payload["requested_at"], 0)
            self.assertIn("Перепроверяю", launcher.status.set.call_args.args[0])

    def test_review_overlay_is_stopped_when_session_is_already_finished(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        process = SimpleNamespace(
            poll=Mock(return_value=None), terminate=Mock(),
            wait=Mock(return_value=0))
        launcher._review_overlay_proc = process
        launcher._review_session = None
        launcher._stop_move_review()
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=2.0)
        self.assertIsNone(launcher._review_overlay_proc)

    def make_launcher(self, running=False):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.running = running
        launcher._acquire_hint_owner = Mock(return_value=True)
        launcher._release_hint_owner = Mock()
        launcher._hint_proc = None
        launcher._hint_engine_proc = None
        launcher._hint_poll_after_id = None
        launcher._hint_overlay_retry_at = 0.0
        launcher.always_on_top_var = SimpleNamespace(get=lambda: False)
        launcher._apply_window_pin = Mock()
        launcher._worker_log = Mock()
        launcher.status = SimpleNamespace(set=Mock())
        launcher._sync_hint_controls = Mock()
        launcher.start = Mock()
        launcher.always_on_top_var.set = Mock()
        launcher.root = SimpleNamespace(after=Mock(return_value="poll"))
        return launcher

    def test_window_pin_change_does_not_restore_minimized_launcher(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.root = SimpleNamespace(
            attributes=Mock(),
            update_idletasks=Mock(),
            winfo_id=Mock(return_value=123),
        )
        launcher.always_on_top_var = SimpleNamespace(get=lambda: False)
        launcher._combo_open_until = 0.0
        launcher._vision_debug_window = None
        with patch("chess_ai_pro_launcher.os.name", "nt"):
            with patch("chess_ai_pro_launcher.ctypes.windll.user32.GetAncestor", return_value=0):
                with patch("chess_ai_pro_launcher.ctypes.windll.user32.SetWindowPos") as set_window_pos:
                    launcher._apply_window_pin()
        self.assertEqual(set_window_pos.call_args.args[-1], 0x0001 | 0x0002 | 0x0010)

    def test_hint_process_starts_independently_while_autoplay_runs(self):
        launcher = self.make_launcher(running=True)
        process = SimpleNamespace(pid=42, poll=lambda: None)

        def start_engine():
            launcher._hint_engine_proc = process
            return True

        launcher._start_hint_engine = Mock(side_effect=start_engine)
        launcher._start_hint_overlay = Mock(return_value=True)
        launcher._schedule_hint_poll = Mock()
        launcher.start = Mock()
        launcher.root.iconify = Mock()
        launcher.start_hints()

        launcher._start_hint_engine.assert_called_once_with()
        launcher._start_hint_overlay.assert_called_once_with()
        launcher._schedule_hint_poll.assert_called_once_with()
        launcher.start.assert_not_called()
        launcher.root.iconify.assert_not_called()
        self.assertTrue(launcher.running)
        self.assertIs(launcher._hint_engine_proc, process)
        self.assertIn("отдельно", launcher.status.set.call_args.args[0])
        launcher._acquire_hint_owner.assert_called_once_with()

    def test_hint_child_survives_autoplay_exit_and_stops_cleanly(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "hints"
            data_dir.mkdir()
            hint_file = data_dir / "hint.json"
            stop_file = data_dir / "stop.request"
            proof_file = data_dir / "child_state.json"
            env = dict(os.environ)
            env.update({
                "CHESS_AUTOPLAY_DATA_DIR": str(data_dir),
                "CHESS_ELO_DIR": str(data_dir),
                "CHESS_HINT_FILE": str(hint_file),
                "CHESS_HINT_STOP_FILE": str(stop_file),
                "PYTHONUNBUFFERED": "1",
            })
            child = (
                "import os,time\n"
                "from pathlib import Path\n"
                f"proof=Path({str(proof_file)!r})\n"
                "stop=Path(os.environ['CHESS_HINT_STOP_FILE'])\n"
                "proof.write_text('running', encoding='utf-8')\n"
                "print('hint-live')\n"
                "deadline=time.monotonic()+8\n"
                "while not stop.exists() and time.monotonic()<deadline:\n"
                "    time.sleep(0.02)\n"
                "proof.write_text('stopped' if stop.exists() else 'timeout', "
                "encoding='utf-8')\n"
            )
            launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
            launcher._hint_engine_proc = None
            launcher._hint_process_environment = Mock(
                return_value=(root, data_dir, env))
            launcher._hint_command = Mock(return_value=[
                sys.executable, "-c", child])
            launcher._worker_log = Mock()
            launcher.log_queue = queue.Queue()

            self.assertTrue(launcher._start_hint_engine())
            try:
                self.assertEqual(env["PYTHONUNBUFFERED"], "1")
                deadline = time.monotonic() + 3.0
                streamed = []
                while (not any("hint-live" in line for line in streamed)
                       and time.monotonic() < deadline):
                    launcher._drain_hint_engine_log()
                    while True:
                        try:
                            streamed.append(launcher.log_queue.get_nowait())
                        except queue.Empty:
                            break
                    time.sleep(0.02)
                self.assertTrue(proof_file.exists())
                self.assertTrue(any("hint-live" in line for line in streamed))
                autoplay = subprocess.Popen(
                    [sys.executable, "-c", "raise SystemExit(3)"])
                self.assertEqual(autoplay.wait(timeout=3.0), 3)
                self.assertTrue(launcher._hint_engine_alive())
                launcher.running = True
                launcher.start_btn = SimpleNamespace(config=Mock())
                launcher.manual_win_btn = SimpleNamespace(config=Mock())
                launcher._session_log_fh = None
                launcher._session_log_path = None
                launcher._match_started_at = None
                launcher._match_finished_elapsed = None
                launcher._update_match_display = Mock()
                launcher._pin_before_start = None
                launcher.always_on_top_var = SimpleNamespace(set=Mock())
                launcher.show_window = Mock()
                launcher._apply_window_pin = Mock()
                launcher.status = SimpleNamespace(set=Mock())
                launcher._append_terminal = Mock()
                launcher._sync_hint_controls = Mock()
                launcher.start_hints = Mock()
                launcher._worker_finished(3)
                self.assertTrue(launcher._hint_engine_alive())
                self.assertIn(
                    "продолжают работать",
                    launcher.status.set.call_args.args[0])
                launcher.start_hints.assert_not_called()
                self.assertTrue(launcher._stop_hint_engine())
                self.assertEqual(
                    proof_file.read_text(encoding="utf-8"), "stopped")
                self.assertIsNone(launcher._hint_engine_proc)
            finally:
                if launcher._hint_engine_alive():
                    launcher._stop_hint_engine()

    def test_hint_overlay_start_failure_does_not_stop_autoplay(self):
        launcher = self.make_launcher(running=True)
        process = SimpleNamespace(pid=42, poll=lambda: None)

        def start_engine():
            launcher._hint_engine_proc = process
            return True

        def stop_engine():
            launcher._hint_engine_proc = None
            return True

        launcher._start_hint_engine = Mock(side_effect=start_engine)
        launcher._start_hint_overlay = Mock(return_value=False)
        launcher._stop_hint_engine = Mock(side_effect=stop_engine)
        launcher._stop_hint_overlay = Mock()
        launcher.show_window = Mock()
        with patch("chess_ai_pro_launcher.messagebox.showerror") as showerror:
            launcher.start_hints()

        launcher._stop_hint_engine.assert_called_once_with()
        launcher._stop_hint_overlay.assert_called_once_with()
        launcher.start.assert_not_called()
        self.assertTrue(launcher.running)
        self.assertIsNone(launcher._hint_engine_proc)
        showerror.assert_called_once()

    def test_hint_owner_lock_allows_one_launcher_at_a_time(self):
        with TemporaryDirectory() as folder:
            data_dir = Path(folder) / "hints"
            data_dir.mkdir()
            launchers = []
            for _ in range(2):
                launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
                launcher._hint_process_environment = Mock(
                    return_value=(Path(folder), data_dir, {}))
                launcher._worker_log = Mock()
                launchers.append(launcher)

            self.assertTrue(launchers[0]._acquire_hint_owner())
            self.assertFalse(launchers[1]._acquire_hint_owner())
            launchers[0]._release_hint_owner()
            self.assertTrue(launchers[1]._acquire_hint_owner())
            launchers[1]._release_hint_owner()

    def test_autoplay_player_reuses_hint_geometry_cache(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root / "hints"
            data_dir.mkdir()
            launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
            launcher._hint_process_environment = Mock(
                return_value=(root, data_dir, {}))
            launcher._worker_log = Mock()
            player = SimpleNamespace()

            launcher._attach_hint_geometry_cache(player)

            self.assertEqual(
                player._shared_geometry_cache_path,
                data_dir / "board_geometry.json")
            launcher._worker_log.assert_called_once()

    def test_overlay_keeps_screen_capture_enabled(self):
        source = Path("gui/hint_overlay.py").read_text(encoding="utf-8")
        self.assertNotIn("SetWindowDisplayAffinity", source)

    def test_hint_environment_separates_runtime_and_elo_state(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        with patch.object(Path, "mkdir"):
            root, data_dir, env = launcher._hint_process_environment()

        self.assertEqual(data_dir, root / "data" / "autoplay" / "hints")
        self.assertEqual(env["CHESS_AUTOPLAY_DATA_DIR"],
                         str(root / "data" / "autoplay"))
        self.assertEqual(env["CHESS_HINT_DATA_DIR"], str(data_dir))
        self.assertEqual(env["CHESS_ELO_DIR"], str(data_dir))
        self.assertEqual(Path(env["CHESS_HINT_FILE"]), data_dir / "hint.json")
        self.assertEqual(Path(env["CHESS_HINT_STOP_FILE"]), data_dir / "stop.request")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

    def test_hint_data_dir_isolated_from_inherited_autoplay_dir(self):
        root = Path("C:/chess-app")
        autoplay_dir = Path("C:/shared/autoplay")
        cases = (
            ({"CHESS_AUTOPLAY_DATA_DIR": str(autoplay_dir)},
             autoplay_dir / "hints"),
            ({"CHESS_AUTOPLAY_DATA_DIR": str(autoplay_dir),
              "CHESS_HINT_DATA_DIR": "C:/dedicated/hints"},
             Path("C:/dedicated/hints")),
            ({}, root / "data" / "autoplay" / "hints"),
        )
        for environ, expected in cases:
            with self.subTest(environ=environ):
                actual = ScreenAutoPlayer._resolve_runtime_data_dir(
                    root, True, environ)
                self.assertEqual(actual, expected)

    def test_autoplay_data_dir_resolution_keeps_configured_root(self):
        root = Path("C:/chess-app")
        configured = Path("C:/shared/autoplay")
        actual = ScreenAutoPlayer._resolve_runtime_data_dir(
            root, False, {"CHESS_AUTOPLAY_DATA_DIR": str(configured)})
        self.assertEqual(actual, configured)

    def test_finished_hint_process_does_not_restart_after_user_stop(self):
        launcher = self.make_launcher()
        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=7))
        launcher._stop_hint_overlay = Mock()
        launcher._start_hint_engine = Mock(return_value=True)
        launcher._start_hint_overlay = Mock(return_value=True)
        launcher._hint_stop_requested = True

        launcher._poll_hint_engine()

        launcher._stop_hint_overlay.assert_called_once_with()
        launcher._start_hint_engine.assert_not_called()
        self.assertIsNone(launcher._hint_engine_proc)
        self.assertIn("остановлены", launcher.status.set.call_args.args[0])

    def test_unexpected_hint_exit_restarts_once(self):
        launcher = self.make_launcher()
        launcher.running = False
        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=7))
        launcher._stop_hint_overlay = Mock()
        launcher._start_hint_engine = Mock(return_value=True)
        launcher._start_hint_overlay = Mock(return_value=True)
        launcher._schedule_hint_poll = Mock()
        launcher._sync_hint_controls = Mock()
        launcher._drain_hint_engine_log = Mock()
        launcher._worker_log = Mock()

        launcher._poll_hint_engine()

        self.assertEqual(launcher._hint_engine_restart_count, 1)
        launcher._start_hint_engine.assert_called_once_with()
        launcher._start_hint_overlay.assert_called_once_with()
        launcher._schedule_hint_poll.assert_called_once_with()

        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=8))
        launcher._poll_hint_engine()

        self.assertEqual(launcher._start_hint_engine.call_count, 1)

    def test_overlay_restart_waits_after_process_exit(self):
        launcher = self.make_launcher(running=True)
        launcher._hint_proc = SimpleNamespace(poll=Mock(return_value=9))
        launcher._start_hint_overlay = Mock(return_value=True)
        before = time.monotonic()

        launcher._poll_hint_overlay()

        retry_at = launcher._hint_overlay_retry_at
        self.assertGreaterEqual(retry_at, before + 4.9)
        launcher._start_hint_overlay.assert_not_called()
        with patch("chess_ai_pro_launcher.time.monotonic", return_value=retry_at - 0.1):
            launcher._poll_hint_overlay()
        launcher._start_hint_overlay.assert_not_called()
        with patch("chess_ai_pro_launcher.time.monotonic", return_value=retry_at + 0.1):
            launcher._poll_hint_overlay()
        launcher._start_hint_overlay.assert_called_once_with()
        self.assertEqual(launcher._hint_overlay_retry_at, 0.0)

    def test_hint_runtime_data_dir_fails_closed(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._autoplay_data_dir = None
        with self.assertRaises(RuntimeError):
            player._runtime_data_dir()

    def test_hint_constructor_keeps_paths_instance_local(self):
        tree = ast.parse(Path("screen_autoplay.py").read_text(encoding="utf-8"))
        player = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef)
                      and node.name == "ScreenAutoPlayer")
        init = next(node for node in player.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "__init__")
        env_assignments = [node for node in ast.walk(init)
                           if isinstance(node, (ast.Assign, ast.AnnAssign))
                           and any(isinstance(target, ast.Subscript)
                                   and isinstance(target.value, ast.Attribute)
                                   and isinstance(target.value.value, ast.Name)
                                   and target.value.value.id == "os"
                                   and target.value.attr == "environ"
                                   for target in (node.targets
                                                  if isinstance(node, ast.Assign)
                                                  else [node.target]))]
        self.assertEqual(env_assignments, [])
        analyzer_call = next(node for node in ast.walk(init)
                             if isinstance(node, ast.Call)
                             and isinstance(node.func, ast.Name)
                             and node.func.id == "_OSA")
        self.assertIn("store_path", [keyword.arg
                                     for keyword in analyzer_call.keywords])
        data_dir_assign = next(node for node in ast.walk(init)
                               if isinstance(node, ast.Assign)
                               and any(isinstance(target, ast.Attribute)
                                       and isinstance(target.value, ast.Name)
                                       and target.value.id == "self"
                                       and target.attr == "_autoplay_data_dir"
                                       for target in node.targets))
        self.assertLess(data_dir_assign.lineno, analyzer_call.lineno)

    def test_hint_live_and_final_elo_use_runtime_directory(self):
        from analysis import inner_elo

        with TemporaryDirectory() as folder:
            runtime_dir = Path(folder) / "hints"
            shared_dir = Path(folder) / "shared"
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = runtime_dir
            player._elo_live_inflight = False
            player._opp_model = {
                "seen": 2, "ponder_hits": 1.0, "ema_gift": 0.0,
                "prediction_samples": 2,
            }
            player._elo_live_moves = {}
            player._strength_analyzer = None
            player._opponent_game_signals = lambda: {}
            player._opponent_strength = lambda: 0.35
            player._elo_recorded = False
            player.side = "white"
            player.board = chess.Board()
            player._library_game = None
            player._native_adapter_obj = None
            player.log = Mock()

            def run_thread(target, **kwargs):
                return SimpleNamespace(start=lambda: target())

            with patch.dict(os.environ, {"CHESS_ELO_DIR": str(shared_dir)}):
                with patch("screen_autoplay.threading.Thread",
                           side_effect=run_thread):
                    player._update_live_async()
                live_state = inner_elo.load_state(data_dir=runtime_dir)
                self.assertEqual(live_state["live"]["seen"], 2)
                self.assertTrue(player._elo_record_result("1-0", "white"))
                state = inner_elo.load_state(data_dir=runtime_dir)
                self.assertEqual(state["games"], 1)
                self.assertEqual(state["wins"], 1)
                self.assertFalse((shared_dir / "inner_elo.json").exists())

    def test_hint_library_isolated_and_does_not_replace_global_viewer(self):
        with TemporaryDirectory() as directory:
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = Path(directory)
            paths = player._library_paths()
            self.assertEqual(paths["root"], Path(directory) / "game_library")
            self.assertEqual(paths["master"], Path(directory) / "game_library" / "games.json")
            self.assertIsNone(paths["viewer"])
            project_root = Path(__file__).resolve().parents[1]
            self.assertEqual(
                paths["read_masters"],
                (project_root / "data" / "game_library" / "games.json",
                 Path(directory) / "game_library" / "games.json"))

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = False
        player._autoplay_data_dir = Path(directory)
        paths = player._library_paths()
        project_root = Path(__file__).resolve().parents[1]
        self.assertEqual(paths["root"], project_root / "data" / "game_library")
        self.assertEqual(paths["viewer"], project_root / "gui" / "game_library.html")

    def test_hint_reads_shared_recovery_history_before_isolated_history(self):
        with TemporaryDirectory() as directory:
            shared = Path(directory) / "shared.json"
            isolated = Path(directory) / "isolated.json"
            shared.write_text(json.dumps([
                {"id": "active-game", "position": "shared"},
                {"id": "duplicate", "position": "shared"},
            ]), encoding="utf-8")
            isolated.write_text(json.dumps([
                {"id": "hint-game", "position": "isolated"},
                {"id": "duplicate", "position": "isolated"},
            ]), encoding="utf-8")
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._library_paths = lambda: {
                "master": isolated,
                "read_masters": (shared, isolated),
            }

            games = player._library_load_all()

        self.assertEqual(
            games,
            [
                {"id": "active-game", "position": "shared"},
                {"id": "duplicate", "position": "shared"},
                {"id": "hint-game", "position": "isolated"},
            ])

    def test_hint_path_uses_isolated_runtime_directory(self):
        with TemporaryDirectory() as directory:
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = Path(directory)
            with patch.dict(os.environ, {"CHESS_HINT_FILE": ""}):
                self.assertEqual(player._hint_path(), Path(directory) / "hint.json")


class HintSpeedProfileTests(unittest.TestCase):
    def test_hint_depth_one_stops_at_search_depth_one(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = 1
        player.analysis_mode = "fixed"
        player._manual_budget = False
        player.movetime = 300
        player._last_turn_score_cp = None
        player._search_nps_ema = 0.0
        player._last_adaptive_reason = ""
        player._own_clock_seconds = lambda max_age_s=8.0: None

        profile = player._stockfish_adaptive_profile(chess.Board())

        self.assertEqual(profile["requested_depth"], 1)
        self.assertEqual(profile["max_depth"], 1)
        self.assertEqual(profile["hard_cap_s"], 0.3)
        self.assertIsNone(profile["auto_depth"])
        self.assertEqual(player._depth_time_budget_ms(1), 300)
        limit = player._fixed_stockfish_limit(300)
        self.assertEqual(limit.depth, 1)
        self.assertEqual(limit.time, 0.3)

    def test_hint_mode_disables_deeper_stockfish_fast_lane(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._sf_play = Mock()

        self.assertEqual(
            player._stockfish_fast_lane(chess.Board()), (None, None, {}))
        player._sf_play.assert_not_called()


class HintOpponentAnalysisTests(unittest.TestCase):
    def test_confirmed_move_can_stop_ponder_without_joining(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._sf_ponder = {"stop": threading.Event()}
        player._ponder_stop = threading.Event()
        player._sf_ponder_join = Mock()

        player._ponder_stop_now(wait=False)

        self.assertTrue(player._sf_ponder["stop"].is_set())
        self.assertTrue(player._ponder_stop.is_set())
        player._sf_ponder_join.assert_not_called()

    def test_hint_governor_does_not_wait_on_busy_background_engine(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.hint_mode = True
        player.state = ScreenState.THINK
        player.log = Mock()
        player.stockfish_bg = Mock()
        player._sf_bg_lock = Mock()
        player._sf_bg_lock.acquire.return_value = False
        player._sf_bg_threads_actual = 2
        player._sf_lock = threading.RLock()
        player.stockfish_fg = Mock()

        with patch("screen_autoplay.os.cpu_count", return_value=24):
            player._govern_resources()

        player._sf_bg_lock.acquire.assert_called_once_with(blocking=False)
        player.stockfish_bg.configure.assert_not_called()
        player.stockfish_fg.configure.assert_called_once_with({"Threads": 4})
        self.assertEqual(player._sf_bg_threads_requested, 1)
        self.assertIsNone(player._govern_last_applied)

    def test_selected_cells_match_full_color_conversion_in_both_orientations(self):
        from screen_autoplay import ScreenSampler

        frame = np.random.default_rng(34).integers(
            0, 256, size=(132, 151, 4), dtype=np.uint8)
        squares = (chess.A1, chess.D4, chess.H8)
        for flipped in (False, True):
            sampler = ScreenSampler(BoardGeometry(7, 11, 113), flipped)
            full = sampler.piece_square_images(frame)
            selected = sampler.piece_square_images(frame, squares=squares)
            self.assertEqual(set(selected), set(squares))
            for square in squares:
                np.testing.assert_array_equal(selected[square], full[square])

    def test_hint_mode_starts_independent_forecast_and_keeps_board_watch(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.engine_mode = "stockfish"
        player._hint_opponent_prediction_enabled = True
        events = []
        player._sf_ponder_restart_async = lambda: (
            events.append("restart-ponder"), True)[1]
        player._sf_ponder_stop_async = lambda: events.append("stop-ponder")
        player._analyst_stop_async = lambda: events.append("stop-analyst")
        player._hint_retire_arrow = lambda: events.append("retire-arrow")
        player._hint_publish_prediction_status = lambda status: (
            events.append("status:" + status), True)[1]
        player._hint_publish_opponent_prediction = lambda: (
            events.append("publish-forecast"), True)[1]
        player.log = events.append
        player._ponder_start()
        self.assertEqual(events, [
            "stop-analyst", "status:Считаю ответ соперника",
            "restart-ponder",
            "[hint-prediction] independent Stockfish background search "
            "started; live board watcher continues in parallel"
        ])
        self.assertNotIn("stop-ponder", events)
        self.assertNotIn("retire-arrow", events)
        self.assertNotIn("publish-forecast", events)

    def test_restart_waits_for_previous_ponder_worker(self):
        import threading

        entered = threading.Event()
        release = threading.Event()
        started = threading.Event()

        def previous_worker():
            entered.set()
            release.wait(2.0)

        old = threading.Thread(target=previous_worker)
        old.start()
        self.addCleanup(release.set)
        self.addCleanup(old.join, 1.0)
        self.assertTrue(entered.wait(1.0))

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player.stop_event = threading.Event()
        player._sf_ponder = {
            "thread": old,
            "restart_thread": None,
            "restart_context": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_stop_async = lambda: player._sf_ponder["stop"].set()
        player._sf_ponder_start_for_context = lambda context: (
            started.set(), True)[1]
        player.log = Mock()

        self.assertTrue(player._sf_ponder_restart_async())
        self.assertFalse(started.wait(0.05))
        release.set()
        self.assertTrue(started.wait(1.0))

    def test_restart_fast_path_rejects_hint_off_and_own_turn(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player.stop_event = threading.Event()
        player._sf_ponder = {
            "thread": None,
            "restart_thread": None,
            "restart_context": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_stop_async = lambda: None
        starts = []
        player._sf_ponder_start_for_context = lambda context: (
            starts.append(context), True)[1]

        self.assertTrue(player._sf_ponder_restart_async())
        self.assertEqual(starts[0]["fen"], chess.Board().fen())
        self.assertTrue(starts[0]["require_hint"])

        player.hint_mode = False
        self.assertFalse(player._sf_ponder_restart_async())
        player.hint_mode = True
        player.side = "white"
        self.assertFalse(player._sf_ponder_restart_async())
        self.assertEqual(len(starts), 1)

    def test_regular_start_does_not_cancel_a_live_worker(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        previous_stop = threading.Event()
        player._sf_ponder = {
            "thread": SimpleNamespace(is_alive=lambda: True),
            "stop": previous_stop,
            "lock": threading.RLock(),
        }

        self.assertFalse(player._sf_ponder_start_for_context())
        self.assertFalse(previous_stop.is_set())

    def test_start_revalidates_the_requested_position_before_launch(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player._sf_ponder = {
            "thread": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_worker = Mock()

        request = player._sf_ponder_request_context(require_hint=True)
        player.board.push_uci("e2e4")

        self.assertFalse(player._sf_ponder_start_for_context(request))
        player._sf_ponder_worker.assert_not_called()

    def test_start_records_the_valid_context_for_the_worker(self):
        finished = threading.Event()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player._sf_game_token = None
        player._sf_ponder = {
            "thread": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_worker = lambda position, token: finished.set()
        player.log = Mock()

        self.assertTrue(player._sf_ponder_start_for_context(
            player._sf_ponder_request_context(require_hint=True)))
        self.assertTrue(finished.wait(1.0))
        snapshot = player._sf_ponder_snapshot()
        self.assertEqual(snapshot["root_fen"], chess.Board().fen())
        self.assertTrue(player._sf_ponder["root_turn"])
        self.assertEqual(player._sf_ponder["match_generation"], 1)
        self.assertEqual(player._sf_ponder["game_id"], "game-1")

    def test_restart_drops_request_after_state_or_position_changes(self):
        for change in ("state", "position"):
            with self.subTest(change=change):
                entered = threading.Event()
                release = threading.Event()
                started = threading.Event()

                def previous_worker():
                    entered.set()
                    release.wait(2.0)

                old = threading.Thread(target=previous_worker)
                old.start()
                self.addCleanup(release.set)
                self.addCleanup(old.join, 1.0)
                self.assertTrue(entered.wait(1.0))

                player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
                player.hint_mode = True
                player.state = ScreenState.WAIT_OPPONENT
                player.side = "black"
                player.board = chess.Board()
                player._board_lock = threading.RLock()
                player._match_generation = 1
                player._internal_game_id = lambda: "game-1"
                player.stop_event = threading.Event()
                player._sf_ponder = {
                    "thread": old,
                    "restart_thread": None,
                    "restart_context": None,
                    "stop": threading.Event(),
                    "lock": threading.RLock(),
                }
                player._sf_ponder_stop_async = lambda: None
                player._sf_ponder_start_for_context = lambda context: (
                    started.set(), True)[1]
                player.log = Mock()

                self.assertTrue(player._sf_ponder_restart_async())
                if change == "state":
                    player.state = ScreenState.WAIT_STABLE
                else:
                    player.board.push_uci("e2e4")
                release.set()
                self.assertFalse(started.wait(0.15))

    def test_hint_prediction_is_suppressed_on_own_turn(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "white"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._hint_retire_arrow = Mock()
        player._sf_ponder_snapshot = Mock(return_value={})

        self.assertFalse(player._hint_publish_opponent_prediction())
        player._sf_ponder_snapshot.assert_not_called()
        player._hint_retire_arrow.assert_not_called()

    def test_hint_prediction_is_disabled_by_default(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_retire_arrow = Mock()
        player._sf_ponder_snapshot = Mock()

        self.assertFalse(player._hint_publish_opponent_prediction())

        player._hint_retire_arrow.assert_called_once_with()
        player._sf_ponder_snapshot.assert_not_called()


class LauncherAutoplayStartTests(unittest.TestCase):
    def test_autoplay_keeps_launcher_visible_topmost_off_the_board(self):
        events = []

        class PinState:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value
                events.append(("pin", value))

        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.always_on_top_var = PinState(True)
        launcher.root = SimpleNamespace(
            update_idletasks=lambda: events.append("update"),
            winfo_width=lambda: 420,
            winfo_reqwidth=lambda: 500,
            winfo_screenwidth=lambda: 1920,
            geometry=lambda value: events.append(("geometry", value)),
        )
        launcher._apply_window_pin = lambda: events.append("apply-pin")

        launcher._keep_launcher_visible_for_autoplay()

        # Окно НЕ должно перемещаться: только topmost-пин, без geometry.
        self.assertEqual(events, [
            ("pin", True), "apply-pin"
        ])
        self.assertTrue(launcher.always_on_top_var.get())


class HintFreshProofTests(unittest.TestCase):
    def test_exact_opponent_occupancy_requires_separate_frames(self):
        player = self._player()
        player.board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        player._unique_occupancy_legal_move = Mock(return_value=(move, {"diff": 0}))
        player._opponent_move_visual_guard = Mock(return_value=(True, "ok"))
        first = object()
        self.assertIsNone(player._confirm_exact_opponent_occupancy(first, 1.0)[0])
        self.assertIsNone(player._confirm_exact_opponent_occupancy(first, 1.2)[0])
        self.assertIsNone(player._confirm_exact_opponent_occupancy(object(), 1.04)[0])
        result, proof = player._confirm_exact_opponent_occupancy(object(), 1.2)
        self.assertEqual(result, move)
        self.assertEqual(proof["temporal_hits"], 2)
        player._opponent_move_visual_guard.return_value = (False, "contradiction")
        self.assertIsNone(player._confirm_exact_opponent_occupancy(object(), 2.0)[0])

    def test_capture_consensus_rejects_unchanged_source_or_destination(self):
        player = self._player()
        player.board = chess.Board("4k3/8/p7/8/2B5/8/8/4K3 w - - 0 1")
        move = chess.Move.from_uci("c4a6")
        proof = {"temporal_hits": 2, "confidence": 0.9}
        player._square_luminance_side_evidence = Mock(side_effect=[
            ("white", {"hard_color": True}), ("black", {"hard_color": True})])
        self.assertEqual(player._opponent_move_visual_guard(move, object(), proof),
                         (False, "source-still-occupied-by-mover"))
        player._square_luminance_side_evidence = Mock(side_effect=[
            (None, {}), ("black", {"hard_color": True})])
        self.assertEqual(player._opponent_move_visual_guard(move, object(), proof),
                         (False, "destination-still-occupied-by-opponent"))

    def test_capture_consensus_requires_evidence(self):
        player = self._player()
        player.board = chess.Board("4k3/8/p7/8/2B5/8/8/4K3 w - - 0 1")
        move = chess.Move.from_uci("c4a6")
        player._square_luminance_side_evidence = Mock(return_value=(None, {}))
        self.assertFalse(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 1, "confidence": 0.658})[0])
        self.assertTrue(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 2, "confidence": 0.9})[0])
        player._square_luminance_side_evidence = Mock(side_effect=[
            (None, {}), ("white", {"hard_color": True})])
        self.assertTrue(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 1, "confidence": 0.9})[0])

    def test_live_friendly_destination_blocks_even_trusted_lineage(self):
        player = self._player()
        player.board = chess.Board("4k3/1b6/8/8/8/8/8/4K3 b - - 0 1")
        player.side = "black"
        player.flipped = True
        move = chess.Move.from_uci("b7a6")
        self.assertIn(move, player.board.legal_moves)
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._screen_occupancy_sets = Mock(return_value={True: (set(player.board.piece_map()), {}, 9)})
        player._template_distance_table = Mock(return_value={})
        player._square_side_evidence = Mock(return_value=("black", {"hard_color": True}))
        ok, evidence = player._own_source_side_guard(move, object())
        self.assertFalse(ok)
        self.assertEqual(evidence["reason"], "live-destination-is-friendly")
        self.assertFalse(player._hint_move_screen_verified(player.board, move, frame=object()))

    def test_hint_rejects_illegal_friendly_capture_before_screen_check(self):
        player = self._player()
        player.board = chess.Board("4k3/1b6/p7/8/8/8/8/4K3 b - - 0 1")
        move = chess.Move.from_uci("b7a6")
        self.assertFalse(player._hint_move_screen_verified(player.board, move, frame=object()))

    def test_repairs_misidentified_opponent_from_two_screen_reads(self):
        player = self._player()
        base = chess.Board("rnb1k2r/ppppqppp/8/4p3/4n3/NP3N2/P1PP1PPP/R2QKB1R w KQkq - 1 6")
        wrong = base.copy()
        wrong.push_uci("f3e5")
        actual = base.copy()
        actual.push_uci("a3c4")
        player.board = wrong
        player.side = "black"
        first = object()
        player._capture = Mock(side_effect=[first, object()])
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.9))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, first))
        self.assertEqual(player.board.fen(), wrong.fen())
        self.assertTrue(player._repair_recent_opponent_move(wrong, actual, first))
        self.assertEqual(player.board.peek().uci(), "a3c4")
        self.assertEqual(player._screen_state_proof, "fresh-opponent-history-repair")

    def test_does_not_rewrite_own_move_or_unconfirmed_screen(self):
        player = self._player()
        base = chess.Board()
        wrong = base.copy()
        wrong.push_uci("e2e4")
        actual = base.copy()
        actual.push_uci("d2d4")
        player.board = wrong
        player.side = "white"
        player._capture = Mock(return_value=object())
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, object()))
        player._capture.assert_not_called()
        player.side = "black"
        player._reconstruct = Mock(return_value=SimpleNamespace(board=wrong, confidence=0.9))
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, object()))
        self.assertEqual(player.board.fen(), wrong.fen())

    def test_corrects_castling_before_the_next_reply(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        wrong = base.copy()
        wrong.push_uci("h1f1")
        actual = base.copy()
        actual.push_uci("e1g1")
        player.board = wrong
        player._last_move_uci = "h1f1"
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player.side = "black"
        score = {"diff": 2, "count_delta": 0, "jaccard": 0.9}
        occupied = set(actual.piece_map())
        energies = {sq: 1.0 for sq in occupied}
        player._screen_occupancy_sets = Mock(return_value={False: (occupied, energies, 1.0)})
        self.assertFalse(player._recent_opponent_transition_anchor(
            object(), score=score, hint_mode=True)[0])
        frame = object()
        player._capture = Mock(return_value=object())
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.9))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()
        self.assertTrue(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), actual.fen())
        self.assertEqual(player._last_move_uci, "e1g1")

    def test_castling_and_rook_move_are_distinguished_on_fresh_frames(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        rook = chess.Move.from_uci("h1f1")
        castle = chess.Move.from_uci("e1g1")
        self.assertEqual(player._castling_alternative(base, rook), castle)
        after = base.copy()
        after.push(castle)
        player._reconstruct = Mock(return_value=SimpleNamespace(board=after, confidence=0.822))
        pending = {}
        frame = object()
        self.assertIsNone(player._hint_reconstruction_vote(base, frame, pending, 1, 10.0))
        self.assertIsNone(player._hint_reconstruction_vote(base, frame, pending, 2, 10.4))
        self.assertIsNone(player._hint_reconstruction_vote(base, object(), pending, 1, 10.5))
        self.assertEqual(player._hint_reconstruction_vote(base, object(), pending, 2, 10.6), castle)
        self.assertEqual(player._reconstruct.call_count, 2)

    def test_corrects_logged_false_rook_move_without_switching_windows(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        wrong = base.copy()
        wrong.push_uci("h1f1")
        wrong.push_uci("c8b7")
        actual = base.copy()
        actual.push_uci("e1g1")
        actual.push_uci("c8b7")
        player.board = wrong
        frame = object()
        player._capture = Mock(side_effect=[frame, object()])
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.822))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()

        self.assertFalse(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), wrong.fen())
        self.assertTrue(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), actual.fen())
        self.assertEqual(player.board.move_stack[-2].uci(), "e1g1")
        self.assertEqual(player._screen_state_proof, "fresh-castling-history-repair")

    def test_realtime_input_blocks_when_board_is_behind_active_window(self):
        from screen_autoplay import RealtimeController

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = self._player()
        controller.board_hwnd = 123
        controller.board_visibility = Mock(return_value=("VISIBLE", None))
        user32 = SimpleNamespace(
            IsWindow=Mock(return_value=True),
            GetForegroundWindow=Mock(return_value=456))

        with patch("screen_autoplay._win32_user32", return_value=user32):
            self.assertFalse(controller.can_click())
            self.assertEqual(controller._last_window_block, "board-not-foreground")
            controller.board_visibility.assert_not_called()
            user32.GetForegroundWindow.return_value = controller.board_hwnd
            self.assertTrue(controller.can_click())
            controller.board_visibility.assert_called_once()

    def test_duplicate_capture_does_not_reclassify_or_vote(self):
        player = self._player()
        first = object()
        other = object()
        false_position = chess.Board()
        false_position.push_uci("e2e4")
        player._screen_occupancy_sets = Mock(return_value={})
        player._best_occupancy_score = Mock(return_value=None)
        player._screen_candidate_identity_confident = Mock(return_value=(True, {}))
        player._screen_only_template_board = Mock(
            side_effect=[(player.board, {}), (false_position, {})])
        player._capture = Mock(side_effect=[first, other])

        candidate, _, diagnostic = player._builtin_live_board(first, chess.WHITE)

        self.assertEqual(candidate.fen(), player.board.fen())
        self.assertEqual(diagnostic["consensus_votes"], 1)
        self.assertEqual([call.args[0] for call in
                          player._screen_only_template_board.call_args_list],
                         [first, other])

    def test_window_pause_keeps_position_until_fresh_proof(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player.log = Mock()
        player._hint_retire_arrow = Mock()
        player._sf_ponder_stop_async = Mock()
        player._input_window_ready = Mock(return_value=True)
        player._fresh_board_from_screen = Mock(side_effect=[False, True])
        player._capture = Mock(return_value=object())
        player._try_midgame_direct_screen_sync = Mock(return_value=False)
        player._get_current_sample = Mock(return_value={"e4": object()})
        player._baseline_available = Mock(return_value=True)
        player._set_state = Mock()
        player._hint_pending = {
            "searched": True,
            "fen": player.board.fen(),
            "uci": "e2e4",
            "published": True,
        }
        original = player.board.fen()

        with patch("screen_autoplay._board_window_in_background", return_value=True):
            self.assertTrue(player._pause_background_board())
            self.assertTrue(player._pause_background_board())
            self.assertFalse(player._hint_publish(chess.Move.from_uci("e2e4")))
        player._hint_retire_arrow.assert_called_once_with(force=True)
        self.assertFalse(player._hint_pending["published"])
        self.assertEqual(player._hint_pending["publish_retry_at"], 0.0)
        player._sf_ponder_stop_async.assert_called_once()
        self.assertEqual(player._hint_session()["state"], "PAUSED")
        player._fresh_board_from_screen.assert_not_called()

        with patch("screen_autoplay._board_window_in_background", return_value=False):
            self.assertFalse(player._resume_legacy_board_window())
            self.assertTrue(player._board_window_paused)
            self.assertIsNotNone(player._hint_pending)
            self.assertTrue(player._resume_legacy_board_window())
        self.assertFalse(player._board_window_paused)
        self.assertEqual(player._hint_session()["state"], "OBSERVING")
        self.assertIsNotNone(player._hint_pending)
        self.assertFalse(player._hint_pending["published"])
        self.assertEqual(player._hint_retire_arrow.call_count, 1)
        player._hint_publish = Mock(return_value=True)
        player.stop_event = threading.Event()
        frame = object()
        self.assertEqual(player._hint_pending_wait(frame), "waiting")
        player._hint_publish.assert_called_once_with(
            chess.Move.from_uci("e2e4"), frame=frame)
        self.assertEqual(player.board.fen(), original)

    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        return player

    def _recent_opponent_transition_player(self, local=True):
        player = self._player()
        before = chess.Board()
        before.push(chess.Move.from_uci("e2e4"))
        before.push(chess.Move.from_uci("e7e5"))
        current = before.copy(stack=True)
        current.push(chess.Move.from_uci("g1f3"))
        player.board = current
        player.side = "black"
        player.flipped = True
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player.move_count = 4
        player._screen_capture_seq = 0
        player._turn_uncertain = False
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player._last_move_uci = "e7e5"
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._capture = Mock(return_value=object())
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._diag_error = Mock()
        occupied = set(current.piece_map()) if local else set(before.piece_map())
        energies = {square: 0.0 for square in chess.SQUARES}
        if local:
            energies[chess.F3] = 8.0
            energies[chess.E8] = 8.0
        else:
            energies[chess.G1] = 8.0
            energies[chess.E8] = 8.0
        player._screen_occupancy_sets = Mock(
            return_value={True: (occupied, energies, 9.0)})
        player._best_occupancy_score = Mock(
            return_value={"diff": 2, "count_delta": 1,
                          "jaccard": 0.95, "flipped": True,
                          "threshold": 9.0})
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "stale-theme-template",
                                      "retries": []}))
        return player, before, current

    def test_single_vote_pixel_exact_legal_candidate_accepted(self):
        player = self._player()
        start_fen = chess.Board().board_fen()

        def after(uci):
            b = chess.Board()
            b.push(chess.Move.from_uci(uci))
            return b

        boards = [after("e2e4"), after("d2d4"), after("g1f3")]
        diag = {"weak": 0, "mean_distance": 1.0, "valid": True}
        player._screen_occupancy_sets = lambda frame: {}
        player._screen_only_template_board = Mock(
            side_effect=[(boards[0], dict(diag)),
                         (boards[1], dict(diag)),
                         (boards[2], dict(diag))])
        player._screen_candidate_identity_confident = Mock(
            return_value=(True, {}))

        def occ_score(board, frame):
            if board.board_fen() == start_fen:
                return {"diff": 6, "count_delta": 0, "jaccard": 0.66,
                        "flipped": False, "threshold": 9.0}
            return {"diff": 0, "count_delta": 0, "jaccard": 1.0,
                    "flipped": False, "threshold": 9.0}

        player._best_occupancy_score = Mock(side_effect=occ_score)
        player._capture = Mock(side_effect=[object(), object()])

        candidate, proof, out_diag = player._builtin_live_board(
            object(), chess.WHITE)

        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.board_fen(), boards[0].board_fen())
        self.assertTrue(out_diag.get("single_vote_legal_accept"))
        self.assertEqual(out_diag.get("consensus_votes"), 1)

    def test_turn_recheck_after_fresh_proof_present(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer.run)
        # TOCTOU-защита: после fresh-proof повторная проверка очереди,
        # уход в WAIT_OPPONENT вместо поиска/публикации для чужого хода.
        self.assertIn("TOCTOU", src)
        self.assertIn("suppress publish", src)
        self.assertIn("WAIT_OPPONENT", src)

    def test_transition_anchor_uses_hint_mode(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._builtin_live_board)
        self.assertIn("hint_mode=bool(getattr(self, \"hint_mode\"",
                      src.replace("'", '"'))

    def test_recent_opponent_anchor_uses_confirmed_move_and_local_pixels(self):
        player, _before, current = self._recent_opponent_transition_player()

        accepted, evidence = player._recent_opponent_transition_anchor(
            object(), hint_mode=True)

        self.assertTrue(accepted)
        self.assertTrue(evidence.get("local_ok"))
        self.assertEqual(evidence.get("move"), "g1f3")
        self.assertEqual(player.board.fen(), current.fen())

    def test_recent_opponent_anchor_rejects_wrong_side_to_move(self):
        player, _before, _current = self._recent_opponent_transition_player()
        player.board.turn = chess.WHITE

        accepted, evidence = player._recent_opponent_transition_anchor(
            object(), hint_mode=True)

        self.assertFalse(accepted)
        self.assertEqual(evidence.get("reason"), "not-ai-turn")

    def test_position_summary_uses_confirmed_board_history(self):
        player = self._player()
        player.board.push_uci("e2e4")
        player._last_move_uci = None
        player.slog = Mock()

        player._position_summary("after-opponent")

        summary = player.slog.call_args.args[1]
        self.assertEqual(summary.get("last_move"), "e2e4")

    def test_hint_fresh_screen_accepts_local_anchor_with_changed_occupancy(self):
        player, _before, current = self._recent_opponent_transition_player()

        accepted = player._fresh_board_from_screen()

        self.assertTrue(accepted)
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-live-transition-anchor")
        player._builtin_live_board.assert_not_called()

    def test_logged_midgame_transition_anchor_bypasses_stale_theme_template(self):
        player = self._player()
        before = chess.Board(
            "2Q5/4rk2/5n2/2Pp1p1p/2bPp3/2N1P1PP/1B3PB1/6K1 w - - 0 1")
        current = before.copy(stack=True)
        current.push_uci("g2h1")
        player.board = current
        player.side = "black"
        player.flipped = True
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player.move_count = 1
        player._screen_capture_seq = 0
        player._turn_uncertain = False
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player._last_move_uci = None
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._capture = Mock(return_value=object())
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._diag_error = Mock()
        occupied = set(current.piece_map())
        energies = {square: 0.0 for square in chess.SQUARES}
        energies[chess.H1] = 8.0
        energies[chess.F7] = 8.0
        player._screen_occupancy_sets = Mock(
            return_value={True: (occupied, energies, 9.0)})
        player._best_occupancy_score = Mock(
            return_value={"diff": 2, "count_delta": 0, "jaccard": 0.9,
                          "flipped": True, "threshold": 9.0})
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "recognizer-theme-mismatch"}))

        accepted = player._fresh_board_from_screen()

        self.assertTrue(accepted)
        self.assertEqual(current.fen(),
                         "2Q5/4rk2/5n2/2Pp1p1p/2bPp3/2N1P1PP/1B3P2/6KB b - - 1 1")
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-live-transition-anchor")
        player._builtin_live_board.assert_not_called()

    def test_hint_fresh_screen_rejects_stale_template_without_local_anchor(self):
        player, before, current = self._recent_opponent_transition_player(
            local=False)
        stale = before.copy(stack=True)
        stale.turn = current.turn
        player._builtin_live_board.return_value = (
            stale, "fresh-live-template", {"consensus_votes": 1})

        accepted = player._fresh_board_from_screen()

        self.assertFalse(accepted)
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-screen-continuity-retry")
        player._builtin_live_board.assert_called_once()

    def test_hint_recovery_attempted_earlier(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._fresh_board_from_screen)
        self.assertIn("streak >= 2", src)

    def test_stale_checkpoint_rejected_on_live_occupancy_mismatch(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        saved.push(chess.Move.from_uci("d2d4"))
        saved.push(chess.Move.from_uci("d7d5"))
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time() - 45.8,
                "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        # Низкий delta-сигнал (как в логе 22:52 — статичная чужая позиция),
        # но живая occupancy полностью противоречит checkpoint (diff=34).
        player._piece_delta_changes = Mock(return_value={"a1": 0.1})
        player._best_occupancy_score = Mock(
            return_value={"diff": 34, "count_delta": 6, "jaccard": 0.26,
                          "flipped": False, "threshold": 14.96})

        ok = player._try_resume_checkpoint(object())

        self.assertFalse(ok)
        self.assertTrue(player._resume_checkpoint_disabled)
        self.assertEqual(player._resume_checkpoint_disabled_reason,
                         "stale-occupancy-mismatch")

    def test_fresh_checkpoint_accepted_when_occupancy_agrees(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        saved.push(chess.Move.from_uci("d2d4"))
        saved.push(chess.Move.from_uci("d7d5"))
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time() - 5.0,
                "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._infer_turn_from_highlights = Mock(
            return_value=(saved.turn, {"available": True, "mover": "black"}))
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._piece_delta_changes = Mock(return_value={"a1": 0.1})
        player._best_occupancy_score = Mock(
            return_value={"diff": 0, "count_delta": 0, "jaccard": 1.0,
                          "flipped": False, "threshold": 9.0})

        ok = player._try_resume_checkpoint(object())

        self.assertTrue(ok)
        self.assertEqual(player._resume_source, "checkpoint-exact")
        self.assertEqual(player.board.fen(), saved.fen())

    def test_checkpoint_one_ply_is_held_when_live_occupancy_disagrees(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        move = chess.Move.from_uci("e2e4")
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time(), "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._piece_delta_changes = Mock(return_value={"e2": 9.0, "e4": 9.0})
        player._infer_move_from_piece_delta = Mock(return_value=(move, 1.0, {}))
        player._infer_move_from_raw_delta = Mock(return_value=(move, 1.0))
        player._resume_candidate_is_clean = Mock(return_value=True)
        player._best_occupancy_score = Mock(return_value={
            "diff": 12, "count_delta": 2, "jaccard": 0.69,
            "flipped": False})
        player._screen_turn_evidence_matches = Mock(return_value=True)

        self.assertFalse(player._try_resume_checkpoint(object()))
        player._screen_turn_evidence_matches.assert_not_called()
        self.assertEqual(player._resume_source, "")


    def test_screen_refresh_exception_has_source_and_early_resync(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player._state_entered = time.monotonic()
        player._wait_stable_watchdog_fails = 0
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player._preferred_flipped_for_side = Mock(return_value=None)
        player._capture = Mock(side_effect=KeyError(
            "r2qk2r/ppp1bppp/2b2n2/4p3/4P3/2N2N2/PPP1QPPP/R1B1K2R"))
        player.log = Mock()

        self.assertFalse(player._fresh_board_from_screen())

        messages = [call.args[0] for call in player.log.call_args_list]
        error = next(message for message in messages
                     if "stage=screen-refresh" in message)
        self.assertIn("screen_autoplay.py", error)
        self.assertIn("_fresh_board_from_screen", error)
        self.assertGreater(player._wait_stable_recovery_due_at,
                           time.monotonic())
        self.assertFalse(player._screen_state_verified)

    def test_wait_stable_recovery_uses_exception_deadline_and_timeout(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player._state_entered = 100.0
        player._wait_stable_recovery_due_at = 102.0

        self.assertIsNone(player._wait_stable_recovery_reason(101.99))
        player._screen_state_verified = True
        self.assertIsNone(player._wait_stable_recovery_reason(102.0))
        self.assertEqual(player._wait_stable_recovery_due_at, 0.0)
        player._screen_state_verified = False
        player._wait_stable_recovery_due_at = 102.0
        self.assertEqual(
            player._wait_stable_recovery_reason(102.0),
            "screen-refresh-exception")

        player._wait_stable_recovery_due_at = 0.0
        self.assertEqual(
            player._wait_stable_recovery_reason(111.0),
            "wait-stable-timeout")
        player.hint_mode = True
        player._live_screen_fail_streak = 1
        player._state_entered = 200.0
        self.assertIsNone(player._wait_stable_recovery_reason(201.99))
        self.assertEqual(
            player._wait_stable_recovery_reason(202.0),
            "wait-stable-timeout")
        player._live_screen_fail_streak = 0
        player._state_entered = 300.0
        self.assertIsNone(player._wait_stable_recovery_reason(304.99))
        player.state = ScreenState.WAIT_OPPONENT
        self.assertIsNone(player._wait_stable_recovery_reason(112.0))


class DetectorRefineGuardTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        return player

    def _detector(self, rough_fit, refined_fit, refined_geom):
        det = ScreenBoardDetector()
        det._get_optimal_map = Mock(
            return_value=np.zeros((100, 100), dtype=np.uint8))
        det._padded_once = Mock(return_value=(None, 0))
        det._full_candidates = Mock(return_value=[(700, 230, 1080, 50.0)])
        det._sample_cells = Mock(return_value=object())
        det._board_score = Mock(return_value=10.0)
        det._checker_fit = Mock(side_effect=[
            (50.0, dict(rough_fit)), (10.0, dict(refined_fit))])
        det._refine_geometry = Mock(
            return_value=(refined_geom, {"refined": True}))
        return det

    def test_refine_losing_checker_row_keeps_rough(self):
        # Кейс из лога 22:59: refine увёл (702,230) -> (696,93), т.е. ровно
        # на клетку, с потерей строки (rows 8->7). Такое ухудшение запрещаем.
        det = self._detector(
            {"rows": 8, "cols": 8, "contrast": 70.0, "noise": 0.0},
            {"rows": 7, "cols": 8, "contrast": 70.0, "noise": 0.0},
            BoardGeometry(696, 93, 1088))
        geom = det.find(np.zeros((1600, 2560, 4), dtype=np.uint8))
        self.assertEqual((geom.left, geom.top, geom.size), (700, 230, 1080))

    def test_refine_improving_checker_is_kept(self):
        det = self._detector(
            {"rows": 7, "cols": 8, "contrast": 70.0, "noise": 0.0},
            {"rows": 8, "cols": 8, "contrast": 70.0, "noise": 0.0},
            BoardGeometry(696, 93, 1088))
        geom = det.find(np.zeros((1600, 2560, 4), dtype=np.uint8))
        self.assertEqual((geom.left, geom.top, geom.size), (696, 93, 1088))

    def test_geometry_cache_skips_penalized_detection(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer)
        self.assertIn("geometry cache NOT updated", src)

    def test_identity_accepts_pixel_perfect_with_soft_tint_mismatch(self):
        # Кандидат pixel-exact + сильные шаблоны + чистый hard-цвет,
        # но 2 soft-расхождения (подсветка последнего хода): принимать.
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        frame = object()
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 2})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 2,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, frame, diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted:highlight-tint-tolerance")

    def test_identity_still_rejects_hard_color_mismatch(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 2})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 5,
            "hard_classified": 20, "hard_mismatches": 1}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_still_rejects_weak_templates(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 2,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 8, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_keeps_perfect_weak_zero(self):
        # weak=0 — идеал, а не «нет данных»: не должен превращаться в 99.
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 1.0, "occupied_p90": 2.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(True, {
            "available": True, "classified": 27, "mismatches": 0,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted")

    def test_hint_sync_guard_skips_rebuild(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer.run)
        self.assertIn("hint mode: no clicks", src)


class SideDetectionTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.side_mode = "auto"
        player.side = "auto"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player._auto_side_locked = False
        player.log = lambda *a, **k: None
        player.sampler = SimpleNamespace(flipped=False)
        return player

    def test_template_color_distribution_overrides_brightness_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.95}))
        table = {}
        for file_index in range(4):
            table[chess.square(file_index, 7)] = {
                "P": 1.0, "p": 8.0, "empty": 9.0}
            table[chess.square(file_index, 0)] = {
                "p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("white", {"confidence": 0.99}))
        frame = object()
        side = player._auto_side_from_live_screen(frame)
        self.assertEqual(side, "black")
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)
        player._auto_side_luminance_fallback.assert_not_called()

    def test_rank_and_luminance_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        player._template_distance_table = Mock(return_value=None)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(player.side, "auto")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_flipped_start_position_abstains_when_rank_disagrees_with_pixels(self):
        player = self._player()
        player.geom = BoardGeometry(0, 0, 800)
        frame = np.full((800, 800, 3), 130, dtype=np.uint8)
        for square, piece in chess.Board().piece_map().items():
            x, y = player.geom.center(square, True)
            color = 245 if piece.color else 15
            frame[y - 32:y + 32, x - 32:x + 32] = color
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.85}))
        player._template_distance_table = Mock(return_value=None)
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(
            player._auto_side_evidence["luminance"]["method"],
            "luminance64")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_ambiguous_template_and_rank_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        table = {}
        for square, piece in (
                (chess.A8, "P"), (chess.B1, "P"), (chess.C4, "P"),
                (chess.D1, "p"), (chess.E8, "p"), (chess.F5, "p")):
            row = {"P": 8.0, "p": 8.0, "empty": 9.0}
            row[piece] = 1.0
            table[square] = row
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_side_wait_does_not_lock_from_rank_brightness_retry(self):
        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, _delay):
                self.stopped = True
                return True

        player = self._player()
        player.stop_event = StopAfterWait()
        player._new_game_match_armed = False
        player._new_game_button_clicked_event = threading.Event()
        frame = object()
        player._capture = Mock(return_value=frame)
        player._auto_side_from_live_screen = Mock(return_value=None)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        self.assertFalse(player._resolve_auto_side_or_wait())
        player._auto_side_from_live_screen.assert_called_once_with(frame)
        player._auto_side_rank_brightness.assert_not_called()
        self.assertFalse(player._auto_side_locked)

    def test_startup_sanity_reuses_verified_side_resolver(self):
        player = self._player()
        player.geom = object()
        frame = object()
        player._capture = Mock(return_value=frame)

        def resolve_side(_frame, force=False):
            self.assertTrue(force)
            player.side = "black"
            player.flipped = True
            player._auto_side_locked = True
            return "black"

        player._auto_side_from_live_screen = Mock(side_effect=resolve_side)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        player.turn_ownership = Mock(return_value={})
        self.assertFalse(player._startup_side_turn_sanity())
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        player._auto_side_from_live_screen.assert_called_once_with(
            frame, force=True)
        player._auto_side_rank_brightness.assert_not_called()

    def test_checkpoint_cannot_resolve_ambiguous_live_side(self):
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(return_value=(
            True, True, {"diff": 2, "count_delta": 0, "jaccard": 0.94}))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        side = player._auto_side_from_live_screen(object())

        self.assertIsNone(side)
        player._match_board_by_occupancy.assert_not_called()
        player._load_resume_checkpoint.assert_not_called()
        self.assertEqual(player.side, "auto")
        self.assertFalse(player._auto_side_locked)

    def test_checkpoint_side_ignored_for_foreign_game(self):
        import time as _time
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(
            return_value=(False, False, None))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        with patch("screen_autoplay.time.monotonic",
                    return_value=_time.monotonic() + 100.0):
            side = player._auto_side_from_live_screen(object())
        self.assertIsNone(side)
        self.assertEqual(player.side, "auto")

    def test_away_luminance_decides_sparse_endgame(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=0, top=0, size=320)
        frame = np.full((320, 320, 3), 100, dtype=np.uint8)
        # Верхние 3 ряда: белые фигуры (яркие пятна); низ пуст.
        for r in range(3):
            for c in range(8):
                y0, x0 = r * 40 + 10, c * 40 + 10
                frame[y0:y0 + 20, x0:x0 + 20] = 220
        side, ev = player._auto_side_luminance_fallback(frame)
        self.assertEqual(side, "black")
        self.assertTrue(ev.get("away_side"))
        self.assertGreaterEqual(ev.get("top_cells", 0), 5)
        self.assertLessEqual(ev.get("bottom_cells", 99), 2)

    def test_away_decision_abstains_on_template_contradiction(self):
        player = self._player()
        frame = object()
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        table = {}
        for sq in (chess.A1, chess.B1, chess.C1, chess.D1):
            table[sq] = {"P": 1.0, "p": 8.0, "empty": 9.0}
        for sq in (chess.E1, chess.F1, chess.G1):
            table[sq] = {"p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("black", {"away_side": True}))
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertTrue(
            getattr(player, "_auto_side_evidence", {}).get("away_abstained"))

    def test_side_wait_visible_in_terminal_early(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:12.198] [+0002.085s] [#000036] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=3.3s "
               "evidence={}")
        self.assertIn("Определяю вашу сторону",
                      launcher._terminal_message(msg))

    def test_side_wait_suggests_manual_side_when_stuck(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:32.045] [+0021.932s] [#000048] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=21.5s "
               "evidence={}")
        self.assertIn("ручной стороной",
                      launcher._terminal_message(msg))


class HintOverlayCoordinateTests(unittest.TestCase):
    def test_square_centers_follow_board_orientation(self):
        board = [100, 100, 900, 900]
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=False),
            ((250.0, 150.0), (350.0, 350.0)))
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=True),
            ((750.0, 850.0), (650.0, 650.0)))

    def test_draw_centers_marker_and_arrow_from_uci_on_flipped_board(self):
        class Canvas:
            def __init__(self):
                self.ovals = []
                self.polygons = []

            def delete(self, _tag):
                return None

            def create_oval(self, *coords, **_kwargs):
                self.ovals.append(coords)

            def create_line(self, *_args, **_kwargs):
                return None

            def create_polygon(self, *coords, **_kwargs):
                self.polygons.append(coords)

            def create_text(self, *_args, **_kwargs):
                return None

            def winfo_width(self):
                return 1000

            def winfo_height(self):
                return 1000

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        overlay.root = SimpleNamespace(
            winfo_screenwidth=lambda: 1000,
            winfo_screenheight=lambda: 1000)
        overlay._draw({
            "uci": "b8c6",
            "from": [150, 150],
            "to": [250, 250],
            "board": [100, 100, 900, 900],
            "flipped": True,
            "screen": [1000, 1000],
            "width": 12,
        })
        marker = overlay.canvas.ovals[1]
        self.assertEqual(((marker[0] + marker[2]) / 2,
                          (marker[1] + marker[3]) / 2), (750.0, 850.0))
        self.assertEqual(overlay.canvas.polygons[-1][:2], (650.0, 650.0))

    def test_mouse_coordinates_follow_black_bottom_orientation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(100, 200, 800)
        player.side = "black"
        player.flipped = False
        player.sampler = SimpleNamespace(flipped=False)
        player._click_safe_inset = 0.0
        player.log = lambda *args, **kwargs: None
        player._validate_live_8x8_grid = lambda: True
        player._random_capture_point_in_square = lambda square: (
            player.geom.center(square, player.flipped))
        player._capture_to_input_xy = lambda x, y: (x, y)
        player._validate_random_input_point = lambda *args: True
        coords = player._move_coords(chess.Move.from_uci("e2e4"))
        self.assertEqual(coords, (450, 350, 450, 550))
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)


class OccupancyMoveTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = "black"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player.log = lambda *a, **k: None
        player.move_count = 0
        player._screen_capture_seq = 0
        return player

    def _after_e5_set(self):
        b = chess.Board()
        b.push(chess.Move.from_uci("e2e4"))
        b.push(chess.Move.from_uci("e7e5"))
        return set(b.piece_map().keys())

    def test_unique_move_found_without_templates(self):
        player = self._player()
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e7e5")

    def test_noisy_pixels_abstain(self):
        # Лишний фантом (хойвер): точного совпадения нет — не выдумываем ход.
        player = self._player()
        occ = set(self._after_e5_set())
        occ.add(chess.E3)
        player._screen_occupancy_sets = Mock(
            return_value={False: (occ, {}, 9.0), True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNone(mv)
        self.assertEqual(ev.get("reason"), "no-exact-move")

    def test_fresh_proof_adopts_occupancy_move(self):
        player = self._player()
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof, "fresh-occupancy-move")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        self.assertEqual(
            player._match_ply.call_args[0][0].uci(), "e7e5")

    def test_forward_catchup_adopts_fast_game_start(self):
        # Трекер на стартовой, на экране уже 1.e4: forward catch-up
        # принимает отставание, а не вечный HINT-0001.
        player = self._player()
        player.board = chess.Board()
        player.flipped = False
        player.side = "white"
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 0
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)

        def _adopt(board, frame, source, flipped=None, max_plies=5,
                   anchor_meta=None):
            mv = chess.Move.from_uci("e2e4")
            board.push(mv)
            player._last_move_uci = "e2e4"
            return True

        player._try_startup_legal_catchup_from_anchor = Mock(
            side_effect=_adopt)
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._tracker_confirm_board = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof,
                         "fresh-forward-catchup")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        called_move = player._match_ply.call_args[0][0]
        self.assertEqual(called_move.uci(), "e2e4")

    def _stable_hint_player(self, occ):
        player = self._player()
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.board.push(chess.Move.from_uci("e7e5"))
        player.board.push(chess.Move.from_uci("g1f3"))
        player.side = "black"
        player.flipped = True
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 4
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player._tracker = SimpleNamespace(revision=2)
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._try_startup_legal_catchup_from_anchor = Mock(
            return_value=False)
        player._best_occupancy_score = Mock(return_value=dict(occ))
        return player

    def test_hint_tracked_fallback_on_stable_noisy_pixels(self):
        # Наш ход, пиксели близки (diff=2 — шум/подсветка), история сильная:
        # подсказка с tracked вместо вечного HINT-0001.
        player = self._stable_hint_player(
            {"diff": 2, "count_delta": 0, "jaccard": 0.94,
             "flipped": True, "threshold": 9.0})
        before = player.board.fen()
        ok = player._fresh_board_from_screen()
        self.assertTrue(ok)
        self.assertEqual(player.board.fen(), before)
        self.assertEqual(player._screen_state_proof, "fresh-hint-tracked")
        self.assertEqual(player.move_count, 4)

    def test_hint_tracked_fallback_refuses_diverged_pixels(self):
        # Пиксели сильно другие (diff=10): fallback молчит, ждём catch-up.
        player = self._stable_hint_player(
            {"diff": 10, "count_delta": 2, "jaccard": 0.70,
             "flipped": True, "threshold": 9.0})
        ok = player._fresh_board_from_screen()
        self.assertFalse(ok)
        self.assertNotEqual(player._screen_state_proof, "fresh-hint-tracked")


class ResignFlagTests(unittest.TestCase):
    def _player(self, side="black"):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(50, 50, 320)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = side
        player.flipped = side == "black"
        player.state = "WAIT_STABLE"
        player._series_game_index = 1
        player._screen_state_verified = True
        player._elo_recorded = False
        player._elo_pending = None
        player._manual_result_lock = threading.Lock()
        player._manual_result_event = threading.Event()
        player._manual_result_request = None
        player.stop_event = threading.Event()
        player.log = lambda *a, **k: None
        return player

    def _bar_frame(self, player, badge=True, yellow=False,
                   resigned_color="black"):
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        if badge:
            yy, xx = np.mgrid[0:400, 0:600]
            king = player.board.king(resigned_color == "white")
            flipped = player._preferred_flipped_for_side()
            king_x, king_y = player.geom.center(king, flipped)
            center_x = int(round(king_x + player.geom.square * 0.35))
            center_y = int(round(king_y - player.geom.square * 0.35))
            disk = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= 22 ** 2
            frame[disk] = (30, 30, 220)
            frame[max(0, center_y - 18):center_y - 2,
                  center_x:center_x + 12] = (255, 255, 255)
        if yellow:
            frame[60:110, 60:110] = (0, 220, 220)
        return frame

    def test_detector_finds_badge(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="black"))
        self.assertTrue(found)
        self.assertIn("bbox", ev)
        self.assertEqual(ev.get("resigned_color"), "black")
        self.assertGreaterEqual(ev.get("core_red", 0.0), 0.50)

    def test_detector_rejects_drawn_ring(self):
        # Нарисованное кольцо-аннотация: красное, круглое, с белым рядом,
        # но ПУСТАЯ середина — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        yy, xx = np.mgrid[0:400, 0:600]
        dist2 = (xx - 150) ** 2 + (yy - 100) ** 2
        ring = (dist2 <= 22 ** 2) & (dist2 > 14 ** 2)
        frame[ring] = (30, 30, 220)
        frame[82:100, 150:170] = (255, 255, 255)
        player = self._player(side="white")
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)
        self.assertEqual(ev.get("reason"), "no-badge")

    def test_detector_covers_board_area(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_maps_flag_with_flipped_board(self):
        player = self._player(side="black")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_rejects_sparse_red_text(self):
        # Красные тонкие штрихи (часы/текст): некомпактно — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        for i in range(150):
            frame[60 + i:63 + i, 100 + i] = (30, 30, 220)
        player = self._player()
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)

    def test_detector_ignores_plain_bar(self):
        player = self._player()
        found, ev = player._resign_flag_present(
            self._bar_frame(player, badge=False))
        self.assertFalse(found)

    def test_detector_ignores_yellow_highlight(self):
        player = self._player()
        found, _ev = player._resign_flag_present(
            self._bar_frame(player, badge=False, yellow=True))
        self.assertFalse(found)

    def test_probe_confirms_after_4_hits(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                    side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertEqual(player._elo_pending, "win")
            self.assertFalse(player._probe_opponent_resign_flag())

    def test_probe_ignores_empty_game(self):
        player = self._player()
        player.board = chess.Board()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock()
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_accepts_resignation_at_verified_start_position(self):
        player = self._player(side="white")
        player.board = chess.Board()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_accepts_resumed_position_without_move_history(self):
        player = self._player()
        progressed = chess.Board()
        progressed.push_uci("e2e4")
        player.board = chess.Board(progressed.fen())
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_runs_during_unverified_resync_with_progressed_board(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_skips_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_latches_first_game_index_zero(self):
        player = self._player()
        player._series_game_index = 0
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
        self.assertEqual(player._resign_flag_present.call_count, 4)
        self.assertEqual(player._resign_flag_hits, 0)

    def test_probe_marks_loss_when_ai_king_is_flagged(self):
        player = self._player(side="black")
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "loss")

    def test_probe_refuses_flag_without_owner(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(True, {}))
        self.assertFalse(player._probe_opponent_resign_flag())
        self.assertIsNone(player._elo_pending)

    def test_probe_skipped_outside_play_states(self):
        player = self._player()
        player.state = "SYNC_POSITION"
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_check_game_end_resignation(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=True)
        player._probe_external_result = Mock(return_value=None)
        player._resign_fired_color = "white"
        self.assertTrue(player._check_game_end())

    def test_check_game_end_no_false_positive(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=False)
        self.assertFalse(player._check_game_end())

    def test_elo_win_mapping(self):
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "black"), "0-1")
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "white"), "1-0")

    def test_manual_win_is_accepted_during_unverified_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        self.assertTrue(player.request_manual_result("win"))
        self.assertEqual(player._consume_manual_result_request(), "win")
        self.assertEqual(player._elo_pending, "win")

    def test_manual_win_refuses_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        self.assertFalse(player.request_manual_result("win"))

    def test_resignation_finalization_submits_win_to_elo(self):
        player = self._player(side="white")
        player._elo_pending = "win"
        player._auto_new_game_enabled = False
        player._series_results = []
        player._terminal_board_roi = np.zeros((64, 64), dtype=np.uint8)
        player._disarm_new_game_match = Mock()
        player._set_state = Mock()
        player._ponder_stop_now = Mock()
        player._analyst_stop_async = Mock()
        player._elo_record_result = Mock(return_value=True)
        self.assertFalse(player._finish_and_maybe_continue())
        self.assertEqual(player._series_results, ["1-0"])
        player._elo_record_result.assert_called_once_with("1-0", "white")

    def test_terminal_shows_resign(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:59:59.000] [+0100.000s] [#000999] [WAIT_STABLE] "
               "[screen-auto] Соперник сдался (белый флаг) — "
               "ваша победа засчитана")
        self.assertIn("Соперник сдался",
                      launcher._terminal_message(msg))


class FakeVar:
    def __init__(self, value=None):
        self._value = value
        self.traces = []

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def trace_add(self, mode, callback):
        self.traces.append((mode, callback))
        return f"trace-{len(self.traces)}"


class FakeRoot:
    def __init__(self):
        self.after_calls = []
        self.cancelled = []

    def after(self, ms, callback):
        self.after_calls.append((ms, callback))
        return len(self.after_calls)

    def after_cancel(self, ident):
        self.cancelled.append(ident)


class LauncherSettingsTests(unittest.TestCase):
    def test_roundtrip_preserves_all_settings(self):
        from chess_ai_pro_launcher import (
            load_launcher_settings_dict, save_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            patch = {"side": "black", "depth": 25, "movetime": 3000,
                     "hint_depth": 1,
                     "click_mode": "drag", "analysis_mode": "fixed",
                     "scan": 0.1, "delay": 0.5, "total_limit": 9000,
                     "ollama_model": "qwen3:8b", "ollama_timeout": 20.0,
                     "ollama_weight": 0.3, "ollama_auto_pull": False,
                     "always_on_top": False, "auto_replay": False,
                     "performance": True, "model": "M"}
            self.assertTrue(save_launcher_settings_dict(patch, path))
            loaded = load_launcher_settings_dict(path)
            for key, value in patch.items():
                self.assertEqual(loaded[key], value)

    def test_invalid_values_clamped_to_defaults(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "side": "zzz", "click_mode": "nope", "depth": 999,
                "movetime": "abc", "analysis_mode": "maybe",
                "scan": -5, "ollama_weight": 99.0,
            }}), encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["side"], "auto")
            self.assertEqual(loaded["click_mode"], "auto")
            self.assertEqual(loaded["depth"], 50)
            self.assertEqual(loaded["movetime"], 2500)
            self.assertEqual(loaded["analysis_mode"], "adaptive")
            self.assertEqual(loaded["scan"], 0.001)
            self.assertEqual(loaded["ollama_weight"], 0.60)

    def test_missing_file_gives_depth_25_defaults(self):
        from chess_ai_pro_launcher import (
            LAUNCHER_SETTINGS_DEFAULTS, load_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            loaded = load_launcher_settings_dict(
                str(Path(tmp) / "absent.json"))
            self.assertEqual(loaded, LAUNCHER_SETTINGS_DEFAULTS)
            self.assertEqual(loaded["depth"], 25)
            self.assertEqual(loaded["hint_depth"], 12)

    def test_save_merges_without_touching_other_keys(self):
        from chess_ai_pro_launcher import save_launcher_settings_dict
        import json as _json
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(_json.dumps(
                {"realtime_profile": "60 Hz Stable", "other": 1}),
                encoding="utf-8")
            self.assertTrue(
                save_launcher_settings_dict({"depth": 25}, path))
            data = _json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(data["realtime_profile"], "60 Hz Stable")
            self.assertEqual(data["other"], 1)
            self.assertEqual(data["launcher"]["depth"], 25)

    def _launcher(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.model_var = FakeVar("")
        launcher.side_var = FakeVar("auto")
        launcher.click_mode_var = FakeVar("auto")
        launcher.depth_var = FakeVar(10)
        launcher.hint_depth_var = FakeVar(1)
        launcher.depth_lo_var = FakeVar(10)
        launcher.depth_hi_var = FakeVar(20)
        launcher.manual_budget_var = FakeVar(False)
        launcher.movetime_var = FakeVar(2500)
        launcher.total_limit_var = FakeVar(0)
        launcher.analysis_mode_var = FakeVar("adaptive")
        launcher.unlimited_analysis_var = FakeVar(True)
        launcher.scan_var = FakeVar(0.05)
        launcher.delay_var = FakeVar(0.0)
        launcher.ollama_model_var = FakeVar("")
        launcher.ollama_timeout_var = FakeVar(18.0)
        launcher.ollama_weight_var = FakeVar(0.20)
        launcher.ollama_auto_pull_var = FakeVar(True)
        launcher.always_on_top_var = FakeVar(True)
        launcher.auto_replay_var = FakeVar(True)
        launcher.performance_var = FakeVar(False)
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        launcher._model_specs = {}
        launcher.root = FakeRoot()
        return launcher

    def test_collect_and_load_roundtrip(self):
        launcher = self._launcher()
        launcher.side_var.set("black")
        launcher.depth_var.set(25)
        launcher.hint_depth_var.set(1)
        collected = launcher._collect_launcher_settings()
        self.assertEqual(collected["side"], "black")
        self.assertEqual(collected["depth"], 25)
        self.assertEqual(collected["hint_depth"], 1)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            from chess_ai_pro_launcher import save_launcher_settings_dict
            save_launcher_settings_dict(collected, path)
            launcher2 = self._launcher()
            self.assertTrue(launcher2._load_launcher_settings(path))
            self.assertEqual(launcher2.side_var.get(), "black")
            self.assertEqual(launcher2.depth_var.get(), 25)
            self.assertEqual(launcher2.hint_depth_var.get(), 1)

    def test_watch_attaches_traces_and_debounces_save(self):
        launcher = self._launcher()
        launcher._watch_setting_vars()
        self.assertTrue(all(len(var.traces) >= 1 for var in (
            launcher.side_var, launcher.depth_var, launcher.hint_depth_var,
            launcher.model_var)))
        launcher._schedule_settings_save()
        launcher._schedule_settings_save()
        self.assertEqual(len(launcher.root.cancelled), 1)
        self.assertEqual(len(launcher.root.after_calls), 2)

    def test_hint_command_uses_separate_depth_one_and_short_budget(self):
        launcher = self._launcher()
        launcher.hint_depth_var.set(1)
        launcher._selected_model_spec = lambda: {
            "kind": "nnue", "path": str(Path(__file__).resolve())}
        launcher._numeric_args = lambda: (
            25, 2500, 0.05, 0.0, 0, True, "adaptive", 1, 10, True)
        launcher._tk_handle = lambda: None

        command = launcher._hint_command()

        self.assertEqual(command[command.index("--depth") + 1], "1")
        self.assertEqual(command[command.index("--movetime") + 1], "1000")
        self.assertEqual(command[command.index("--analysis-mode") + 1],
                         "fixed")
        self.assertNotIn("--unlimited-analysis", command)
        self.assertNotIn("--depth-hi", command)
        self.assertEqual(command[command.index("--think-max-s") + 1], "1.25")
        self.assertEqual(command[command.index("--ollama-mode") + 1], "off")
        self.assertNotIn("--manual-budget", command)

    def test_realtime_status_suffix_follows_profile(self):
        launcher = self._launcher()
        launcher.side_var = FakeVar("auto")
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("165", suffix)
        self.assertIn("900", suffix)
        launcher.realtime_profile_var = FakeVar("60 Hz Stable")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("60", suffix)
        self.assertNotIn("165", suffix)

    def test_auto_depth_numeric_args(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth")
        launcher.movetime_var.set(2500)
        launcher.total_limit_var.set(9000)
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth"),
                         "AUTO-DEPTH")

    def test_removed_auto_depth_fast_alias_normalizes_to_auto_depth(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth_fast")
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth_fast"),
                         "AUTO-DEPTH")

    def test_auto_depth_persists(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth", "depth": 32}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "auto_depth")
            self.assertEqual(loaded["depth"], 32)

    def test_removed_auto_depth_fast_preference_falls_back_to_adaptive(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth_fast", "depth": 25}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "adaptive")


class ThinkBudgetTests(unittest.TestCase):
    def _player(self, depth, think_max_s):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = depth
        player.think_max_s = think_max_s
        return player

    def test_depth_25_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(25, 3.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertEqual(profile["max_depth"], 25)
        self.assertEqual(profile["requested_depth"], 25)
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_depth_10_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(10, 9.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_convergence_honours_min_search_floor(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._stockfish_adaptive_play)
        self.assertIn("min_search_s", src)

    def test_fast_lane_instant_only_for_forced(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._make_stockfish_move)
        self.assertIn("_instant_ok", src)
        self.assertIn('startswith("fast-mate")', src.replace("'", '"'))


class AutoDepthModeTests(unittest.TestCase):
    def _player(self, mode="auto_depth", depth=25):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.analysis_mode = mode
        player.depth = depth
        player.think_max_s = 3.0
        return player

    def test_convergence_modes(self):
        self.assertTrue(self._player("adaptive")._uses_adaptive_convergence())
        self.assertTrue(self._player("auto_depth")._uses_adaptive_convergence())
        self.assertFalse(
            self._player("auto_depth_fast")._uses_adaptive_convergence())
        self.assertFalse(self._player("fixed")._uses_adaptive_convergence())

    def test_removed_fast_alias_uses_current_user_range(self):
        self.assertEqual(
            self._player("auto_depth")._auto_depth_range(), (10, 20, 10))
        self.assertEqual(
            self._player("auto_depth_fast")._auto_depth_range(), (10, 20, 10))

    def test_removed_fast_alias_keeps_base_depth(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_raise_depth_within_current_range(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_low_material_keeps_user_minimum(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.10)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_quiet_startpos_gets_base(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_deepen(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_thin_endgame_shallows(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_opponent_strength_does_not_override_user_range(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)
        player._opponent_strength = Mock(return_value=0.20)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_murky_score_deepens_decisive_converts(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_turn_score_cp = 30
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 20)
        player._last_turn_score_cp = 500
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 18)

    def test_slow_machine_caps_by_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        player._search_nps_ema = 200000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 17)
        self.assertIn("nps-cap", ev["why"])

    def test_smart_manual_budget_caps_depth_using_measured_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 500000.0
        player._manual_budget = True
        player.movetime = 450
        depth, budget_ms, ev = player._smart_pick(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 16)
        self.assertEqual(budget_ms, 450)
        self.assertIn("budget-fit450->16", ev["why"])

    def test_fast_machine_keeps_tactical_depth(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 100000000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)
        self.assertNotIn("nps-cap", ev["why"])

    def test_user_ceiling_clamps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 16)
        self.assertEqual(depth, 16)
        self.assertIn("user-ceiling", ev["why"])

    def test_low_clock_caps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)
        fast = self._player("auto_depth_fast", 25)
        fast._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = fast._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)

    def test_previous_cap_hit_deepens(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_adaptive_reason = "deadlock-safety-cap"
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 12)

    def test_profile_uses_picked_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("auto_depth", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 10)
        self.assertEqual(profile["max_depth"], 10)
        self.assertIsNotNone(profile["auto_depth"])
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)

    def test_fixed_mode_has_no_auto_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("adaptive", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 25)
        self.assertIsNone(profile["auto_depth"])




class HintCaptureLivenessTests(unittest.TestCase):
    def test_human_inactivity_does_not_trigger_repair_when_frames_are_live(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = Mock()
        player._diag_error = Mock()
        player.request_force_repair = Mock(return_value=True)
        pending = {}
        for second in range(0, 121):
            player._hint_capture_health(
                pending, frame=object(), cap_seq=second + 1, now=float(second))
        player.request_force_repair.assert_not_called()

    def test_stalled_capture_requests_one_safe_repair(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = Mock()
        player._diag_error = Mock()
        player.request_force_repair = Mock(return_value=True)
        pending = {}
        player._hint_capture_health(
            pending, frame=object(), cap_seq=100, now=0.0)
        player._hint_capture_health(
            pending, frame=object(), cap_seq=100, now=5.9)
        player.request_force_repair.assert_not_called()
        self.assertTrue(player._hint_capture_health(
            pending, frame=None, cap_seq=100, now=6.1))
        player.request_force_repair.assert_called_once_with(
            "hint-capture-stalled")
        player._hint_capture_health(
            pending, frame=None, cap_seq=100, now=10.0)
        player.request_force_repair.assert_called_once()


class HintRuntimePathIsolationTests(unittest.TestCase):
    def test_launcher_does_not_hide_itself_from_capture(self):
        source = (Path(__file__).resolve().parents[1] / "chess_ai_pro_launcher.py").read_text(
            encoding="utf-8")
        self.assertNotIn("SetWindowDisplayAffinity", source)

    def test_hint_environment_separates_runtime_and_elo_state(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        with patch.object(Path, "mkdir"):
            root, data_dir, env = launcher._hint_process_environment()

        self.assertEqual(data_dir, root / "data" / "autoplay" / "hints")
        self.assertEqual(env["CHESS_AUTOPLAY_DATA_DIR"],
                         str(root / "data" / "autoplay"))
        self.assertEqual(env["CHESS_HINT_DATA_DIR"], str(data_dir))
        self.assertEqual(env["CHESS_ELO_DIR"], str(data_dir))
        self.assertEqual(Path(env["CHESS_HINT_FILE"]), data_dir / "hint.json")
        self.assertEqual(Path(env["CHESS_HINT_STOP_FILE"]), data_dir / "stop.request")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

    def test_hint_data_dir_isolated_from_inherited_autoplay_dir(self):
        root = Path("C:/chess-app")
        autoplay_dir = Path("C:/shared/autoplay")
        cases = (
            ({"CHESS_AUTOPLAY_DATA_DIR": str(autoplay_dir)},
             autoplay_dir / "hints"),
            ({"CHESS_AUTOPLAY_DATA_DIR": str(autoplay_dir),
              "CHESS_HINT_DATA_DIR": "C:/dedicated/hints"},
             Path("C:/dedicated/hints")),
            ({}, root / "data" / "autoplay" / "hints"),
        )
        for environ, expected in cases:
            with self.subTest(environ=environ):
                actual = ScreenAutoPlayer._resolve_runtime_data_dir(
                    root, True, environ)
                self.assertEqual(actual, expected)

    def test_autoplay_data_dir_resolution_keeps_configured_root(self):
        root = Path("C:/chess-app")
        configured = Path("C:/shared/autoplay")
        actual = ScreenAutoPlayer._resolve_runtime_data_dir(
            root, False, {"CHESS_AUTOPLAY_DATA_DIR": str(configured)})
        self.assertEqual(actual, configured)

    def test_finished_hint_process_does_not_restart_after_user_stop(self):
        launcher = self.make_launcher()
        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=7))
        launcher._stop_hint_overlay = Mock()
        launcher._start_hint_engine = Mock(return_value=True)
        launcher._start_hint_overlay = Mock(return_value=True)
        launcher._hint_stop_requested = True

        launcher._poll_hint_engine()

        launcher._stop_hint_overlay.assert_called_once_with()
        launcher._start_hint_engine.assert_not_called()
        self.assertIsNone(launcher._hint_engine_proc)
        self.assertIn("остановлены", launcher.status.set.call_args.args[0])

    def test_unexpected_hint_exit_restarts_once(self):
        launcher = self.make_launcher()
        launcher.running = False
        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=7))
        launcher._stop_hint_overlay = Mock()
        launcher._start_hint_engine = Mock(return_value=True)
        launcher._start_hint_overlay = Mock(return_value=True)
        launcher._schedule_hint_poll = Mock()
        launcher._sync_hint_controls = Mock()
        launcher._drain_hint_engine_log = Mock()
        launcher._worker_log = Mock()

        launcher._poll_hint_engine()

        self.assertEqual(launcher._hint_engine_restart_count, 1)
        launcher._start_hint_engine.assert_called_once_with()
        launcher._start_hint_overlay.assert_called_once_with()
        launcher._schedule_hint_poll.assert_called_once_with()

        launcher._hint_engine_proc = SimpleNamespace(
            poll=Mock(return_value=8))
        launcher._poll_hint_engine()

        self.assertEqual(launcher._start_hint_engine.call_count, 1)

    def test_overlay_restart_waits_after_process_exit(self):
        launcher = self.make_launcher(running=True)
        launcher._hint_proc = SimpleNamespace(poll=Mock(return_value=9))
        launcher._start_hint_overlay = Mock(return_value=True)
        before = time.monotonic()

        launcher._poll_hint_overlay()

        retry_at = launcher._hint_overlay_retry_at
        self.assertGreaterEqual(retry_at, before + 4.9)
        launcher._start_hint_overlay.assert_not_called()
        with patch("chess_ai_pro_launcher.time.monotonic", return_value=retry_at - 0.1):
            launcher._poll_hint_overlay()
        launcher._start_hint_overlay.assert_not_called()
        with patch("chess_ai_pro_launcher.time.monotonic", return_value=retry_at + 0.1):
            launcher._poll_hint_overlay()
        launcher._start_hint_overlay.assert_called_once_with()
        self.assertEqual(launcher._hint_overlay_retry_at, 0.0)

    def test_hint_runtime_data_dir_fails_closed(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._autoplay_data_dir = None
        with self.assertRaises(RuntimeError):
            player._runtime_data_dir()

    def test_hint_constructor_keeps_paths_instance_local(self):
        tree = ast.parse(Path("screen_autoplay.py").read_text(encoding="utf-8"))
        player = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef)
                      and node.name == "ScreenAutoPlayer")
        init = next(node for node in player.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "__init__")
        env_assignments = [node for node in ast.walk(init)
                           if isinstance(node, (ast.Assign, ast.AnnAssign))
                           and any(isinstance(target, ast.Subscript)
                                   and isinstance(target.value, ast.Attribute)
                                   and isinstance(target.value.value, ast.Name)
                                   and target.value.value.id == "os"
                                   and target.value.attr == "environ"
                                   for target in (node.targets
                                                  if isinstance(node, ast.Assign)
                                                  else [node.target]))]
        self.assertEqual(env_assignments, [])
        analyzer_call = next(node for node in ast.walk(init)
                             if isinstance(node, ast.Call)
                             and isinstance(node.func, ast.Name)
                             and node.func.id == "_OSA")
        self.assertIn("store_path", [keyword.arg
                                     for keyword in analyzer_call.keywords])
        data_dir_assign = next(node for node in ast.walk(init)
                               if isinstance(node, ast.Assign)
                               and any(isinstance(target, ast.Attribute)
                                       and isinstance(target.value, ast.Name)
                                       and target.value.id == "self"
                                       and target.attr == "_autoplay_data_dir"
                                       for target in node.targets))
        self.assertLess(data_dir_assign.lineno, analyzer_call.lineno)

    def test_hint_live_and_final_elo_use_runtime_directory(self):
        from analysis import inner_elo

        with TemporaryDirectory() as folder:
            runtime_dir = Path(folder) / "hints"
            shared_dir = Path(folder) / "shared"
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = runtime_dir
            player._elo_live_inflight = False
            player._opp_model = {
                "seen": 2, "ponder_hits": 1.0, "ema_gift": 0.0,
                "prediction_samples": 2,
            }
            player._elo_live_moves = {}
            player._strength_analyzer = None
            player._opponent_game_signals = lambda: {}
            player._opponent_strength = lambda: 0.35
            player._elo_recorded = False
            player.side = "white"
            player.board = chess.Board()
            player._library_game = None
            player._native_adapter_obj = None
            player.log = Mock()

            def run_thread(target, **kwargs):
                return SimpleNamespace(start=lambda: target())

            with patch.dict(os.environ, {"CHESS_ELO_DIR": str(shared_dir)}):
                with patch("screen_autoplay.threading.Thread",
                           side_effect=run_thread):
                    player._update_live_async()
                live_state = inner_elo.load_state(data_dir=runtime_dir)
                self.assertEqual(live_state["live"]["seen"], 2)
                self.assertTrue(player._elo_record_result("1-0", "white"))
                state = inner_elo.load_state(data_dir=runtime_dir)
                self.assertEqual(state["games"], 1)
                self.assertEqual(state["wins"], 1)
                self.assertFalse((shared_dir / "inner_elo.json").exists())

    def test_hint_library_isolated_and_does_not_replace_global_viewer(self):
        with TemporaryDirectory() as directory:
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = Path(directory)
            paths = player._library_paths()
            self.assertEqual(paths["root"], Path(directory) / "game_library")
            self.assertEqual(paths["master"], Path(directory) / "game_library" / "games.json")
            self.assertIsNone(paths["viewer"])
            project_root = Path(__file__).resolve().parents[1]
            self.assertEqual(
                paths["read_masters"],
                (project_root / "data" / "game_library" / "games.json",
                 Path(directory) / "game_library" / "games.json"))

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = False
        player._autoplay_data_dir = Path(directory)
        paths = player._library_paths()
        project_root = Path(__file__).resolve().parents[1]
        self.assertEqual(paths["root"], project_root / "data" / "game_library")
        self.assertEqual(paths["viewer"], project_root / "gui" / "game_library.html")

    def test_hint_reads_shared_recovery_history_before_isolated_history(self):
        with TemporaryDirectory() as directory:
            shared = Path(directory) / "shared.json"
            isolated = Path(directory) / "isolated.json"
            shared.write_text(json.dumps([
                {"id": "active-game", "position": "shared"},
                {"id": "duplicate", "position": "shared"},
            ]), encoding="utf-8")
            isolated.write_text(json.dumps([
                {"id": "hint-game", "position": "isolated"},
                {"id": "duplicate", "position": "isolated"},
            ]), encoding="utf-8")
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._library_paths = lambda: {
                "master": isolated,
                "read_masters": (shared, isolated),
            }

            games = player._library_load_all()

        self.assertEqual(
            games,
            [
                {"id": "active-game", "position": "shared"},
                {"id": "duplicate", "position": "shared"},
                {"id": "hint-game", "position": "isolated"},
            ])

    def test_hint_path_uses_isolated_runtime_directory(self):
        with TemporaryDirectory() as directory:
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player.hint_mode = True
            player._autoplay_data_dir = Path(directory)
            with patch.dict(os.environ, {"CHESS_HINT_FILE": ""}):
                self.assertEqual(player._hint_path(), Path(directory) / "hint.json")


class HintSpeedProfileTests(unittest.TestCase):
    def test_hint_depth_one_stops_at_search_depth_one(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = 1
        player.analysis_mode = "fixed"
        player._manual_budget = False
        player.movetime = 300
        player._last_turn_score_cp = None
        player._search_nps_ema = 0.0
        player._last_adaptive_reason = ""
        player._own_clock_seconds = lambda max_age_s=8.0: None

        profile = player._stockfish_adaptive_profile(chess.Board())

        self.assertEqual(profile["requested_depth"], 1)
        self.assertEqual(profile["max_depth"], 1)
        self.assertEqual(profile["hard_cap_s"], 0.3)
        self.assertIsNone(profile["auto_depth"])
        self.assertEqual(player._depth_time_budget_ms(1), 300)
        limit = player._fixed_stockfish_limit(300)
        self.assertEqual(limit.depth, 1)
        self.assertEqual(limit.time, 0.3)

    def test_hint_mode_disables_deeper_stockfish_fast_lane(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._sf_play = Mock()

        self.assertEqual(
            player._stockfish_fast_lane(chess.Board()), (None, None, {}))
        player._sf_play.assert_not_called()


class HintOpponentAnalysisTests(unittest.TestCase):
    def test_confirmed_move_can_stop_ponder_without_joining(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._sf_ponder = {"stop": threading.Event()}
        player._ponder_stop = threading.Event()
        player._sf_ponder_join = Mock()

        player._ponder_stop_now(wait=False)

        self.assertTrue(player._sf_ponder["stop"].is_set())
        self.assertTrue(player._ponder_stop.is_set())
        player._sf_ponder_join.assert_not_called()

    def test_hint_governor_does_not_wait_on_busy_background_engine(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.hint_mode = True
        player.state = ScreenState.THINK
        player.log = Mock()
        player.stockfish_bg = Mock()
        player._sf_bg_lock = Mock()
        player._sf_bg_lock.acquire.return_value = False
        player._sf_bg_threads_actual = 2
        player._sf_lock = threading.RLock()
        player.stockfish_fg = Mock()

        with patch("screen_autoplay.os.cpu_count", return_value=24):
            player._govern_resources()

        player._sf_bg_lock.acquire.assert_called_once_with(blocking=False)
        player.stockfish_bg.configure.assert_not_called()
        player.stockfish_fg.configure.assert_called_once_with({"Threads": 4})
        self.assertEqual(player._sf_bg_threads_requested, 1)
        self.assertIsNone(player._govern_last_applied)

    def test_selected_cells_match_full_color_conversion_in_both_orientations(self):
        from screen_autoplay import ScreenSampler

        frame = np.random.default_rng(34).integers(
            0, 256, size=(132, 151, 4), dtype=np.uint8)
        squares = (chess.A1, chess.D4, chess.H8)
        for flipped in (False, True):
            sampler = ScreenSampler(BoardGeometry(7, 11, 113), flipped)
            full = sampler.piece_square_images(frame)
            selected = sampler.piece_square_images(frame, squares=squares)
            self.assertEqual(set(selected), set(squares))
            for square in squares:
                np.testing.assert_array_equal(selected[square], full[square])

    def test_hint_mode_starts_independent_forecast_and_keeps_board_watch(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.engine_mode = "stockfish"
        player._hint_opponent_prediction_enabled = True
        events = []
        player._sf_ponder_restart_async = lambda: (
            events.append("restart-ponder"), True)[1]
        player._sf_ponder_stop_async = lambda: events.append("stop-ponder")
        player._analyst_stop_async = lambda: events.append("stop-analyst")
        player._hint_retire_arrow = lambda: events.append("retire-arrow")
        player._hint_publish_prediction_status = lambda status: (
            events.append("status:" + status), True)[1]
        player._hint_publish_opponent_prediction = lambda: (
            events.append("publish-forecast"), True)[1]
        player.log = events.append
        player._ponder_start()
        self.assertEqual(events, [
            "stop-analyst", "status:Считаю ответ соперника",
            "restart-ponder",
            "[hint-prediction] independent Stockfish background search "
            "started; live board watcher continues in parallel"
        ])
        self.assertNotIn("stop-ponder", events)
        self.assertNotIn("retire-arrow", events)
        self.assertNotIn("publish-forecast", events)

    def test_restart_waits_for_previous_ponder_worker(self):
        import threading

        entered = threading.Event()
        release = threading.Event()
        started = threading.Event()

        def previous_worker():
            entered.set()
            release.wait(2.0)

        old = threading.Thread(target=previous_worker)
        old.start()
        self.addCleanup(release.set)
        self.addCleanup(old.join, 1.0)
        self.assertTrue(entered.wait(1.0))

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player.stop_event = threading.Event()
        player._sf_ponder = {
            "thread": old,
            "restart_thread": None,
            "restart_context": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_stop_async = lambda: player._sf_ponder["stop"].set()
        player._sf_ponder_start_for_context = lambda context: (
            started.set(), True)[1]
        player.log = Mock()

        self.assertTrue(player._sf_ponder_restart_async())
        self.assertFalse(started.wait(0.05))
        release.set()
        self.assertTrue(started.wait(1.0))

    def test_restart_fast_path_rejects_hint_off_and_own_turn(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player.stop_event = threading.Event()
        player._sf_ponder = {
            "thread": None,
            "restart_thread": None,
            "restart_context": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_stop_async = lambda: None
        starts = []
        player._sf_ponder_start_for_context = lambda context: (
            starts.append(context), True)[1]

        self.assertTrue(player._sf_ponder_restart_async())
        self.assertEqual(starts[0]["fen"], chess.Board().fen())
        self.assertTrue(starts[0]["require_hint"])

        player.hint_mode = False
        self.assertFalse(player._sf_ponder_restart_async())
        player.hint_mode = True
        player.side = "white"
        self.assertFalse(player._sf_ponder_restart_async())
        self.assertEqual(len(starts), 1)

    def test_regular_start_does_not_cancel_a_live_worker(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        previous_stop = threading.Event()
        player._sf_ponder = {
            "thread": SimpleNamespace(is_alive=lambda: True),
            "stop": previous_stop,
            "lock": threading.RLock(),
        }

        self.assertFalse(player._sf_ponder_start_for_context())
        self.assertFalse(previous_stop.is_set())

    def test_start_revalidates_the_requested_position_before_launch(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player._sf_ponder = {
            "thread": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_worker = Mock()

        request = player._sf_ponder_request_context(require_hint=True)
        player.board.push_uci("e2e4")

        self.assertFalse(player._sf_ponder_start_for_context(request))
        player._sf_ponder_worker.assert_not_called()

    def test_start_records_the_valid_context_for_the_worker(self):
        finished = threading.Event()
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.engine_mode = "stockfish"
        player.stockfish = object()
        player.stop_event = threading.Event()
        player._sf_ponder_enabled = True
        player.hint_mode = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "black"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._match_generation = 1
        player._internal_game_id = lambda: "game-1"
        player._sf_game_token = None
        player._sf_ponder = {
            "thread": None,
            "stop": threading.Event(),
            "lock": threading.RLock(),
        }
        player._sf_ponder_worker = lambda position, token: finished.set()
        player.log = Mock()

        self.assertTrue(player._sf_ponder_start_for_context(
            player._sf_ponder_request_context(require_hint=True)))
        self.assertTrue(finished.wait(1.0))
        snapshot = player._sf_ponder_snapshot()
        self.assertEqual(snapshot["root_fen"], chess.Board().fen())
        self.assertTrue(player._sf_ponder["root_turn"])
        self.assertEqual(player._sf_ponder["match_generation"], 1)
        self.assertEqual(player._sf_ponder["game_id"], "game-1")

    def test_restart_drops_request_after_state_or_position_changes(self):
        for change in ("state", "position"):
            with self.subTest(change=change):
                entered = threading.Event()
                release = threading.Event()
                started = threading.Event()

                def previous_worker():
                    entered.set()
                    release.wait(2.0)

                old = threading.Thread(target=previous_worker)
                old.start()
                self.addCleanup(release.set)
                self.addCleanup(old.join, 1.0)
                self.assertTrue(entered.wait(1.0))

                player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
                player.hint_mode = True
                player.state = ScreenState.WAIT_OPPONENT
                player.side = "black"
                player.board = chess.Board()
                player._board_lock = threading.RLock()
                player._match_generation = 1
                player._internal_game_id = lambda: "game-1"
                player.stop_event = threading.Event()
                player._sf_ponder = {
                    "thread": old,
                    "restart_thread": None,
                    "restart_context": None,
                    "stop": threading.Event(),
                    "lock": threading.RLock(),
                }
                player._sf_ponder_stop_async = lambda: None
                player._sf_ponder_start_for_context = lambda context: (
                    started.set(), True)[1]
                player.log = Mock()

                self.assertTrue(player._sf_ponder_restart_async())
                if change == "state":
                    player.state = ScreenState.WAIT_STABLE
                else:
                    player.board.push_uci("e2e4")
                release.set()
                self.assertFalse(started.wait(0.15))

    def test_hint_prediction_is_suppressed_on_own_turn(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_opponent_prediction_enabled = True
        player.state = ScreenState.WAIT_OPPONENT
        player.side = "white"
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._hint_retire_arrow = Mock()
        player._sf_ponder_snapshot = Mock(return_value={})

        self.assertFalse(player._hint_publish_opponent_prediction())
        player._sf_ponder_snapshot.assert_not_called()
        player._hint_retire_arrow.assert_not_called()

    def test_hint_prediction_is_disabled_by_default(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_retire_arrow = Mock()
        player._sf_ponder_snapshot = Mock()

        self.assertFalse(player._hint_publish_opponent_prediction())

        player._hint_retire_arrow.assert_called_once_with()
        player._sf_ponder_snapshot.assert_not_called()


class LauncherAutoplayStartTests(unittest.TestCase):
    def test_autoplay_keeps_launcher_visible_topmost_off_the_board(self):
        events = []

        class PinState:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

            def set(self, value):
                self.value = value
                events.append(("pin", value))

        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.always_on_top_var = PinState(True)
        launcher.root = SimpleNamespace(
            update_idletasks=lambda: events.append("update"),
            winfo_width=lambda: 420,
            winfo_reqwidth=lambda: 500,
            winfo_screenwidth=lambda: 1920,
            geometry=lambda value: events.append(("geometry", value)),
        )
        launcher._apply_window_pin = lambda: events.append("apply-pin")

        launcher._keep_launcher_visible_for_autoplay()

        # Окно НЕ должно перемещаться: только topmost-пин, без geometry.
        self.assertEqual(events, [
            ("pin", True), "apply-pin"
        ])
        self.assertTrue(launcher.always_on_top_var.get())


class HintFreshProofTests(unittest.TestCase):
    def test_exact_opponent_occupancy_requires_separate_frames(self):
        player = self._player()
        player.board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        player._unique_occupancy_legal_move = Mock(return_value=(move, {"diff": 0}))
        player._opponent_move_visual_guard = Mock(return_value=(True, "ok"))
        first = object()
        self.assertIsNone(player._confirm_exact_opponent_occupancy(first, 1.0)[0])
        self.assertIsNone(player._confirm_exact_opponent_occupancy(first, 1.2)[0])
        self.assertIsNone(player._confirm_exact_opponent_occupancy(object(), 1.04)[0])
        result, proof = player._confirm_exact_opponent_occupancy(object(), 1.2)
        self.assertEqual(result, move)
        self.assertEqual(proof["temporal_hits"], 2)
        player._opponent_move_visual_guard.return_value = (False, "contradiction")
        self.assertIsNone(player._confirm_exact_opponent_occupancy(object(), 2.0)[0])

    def test_capture_consensus_rejects_unchanged_source_or_destination(self):
        player = self._player()
        player.board = chess.Board("4k3/8/p7/8/2B5/8/8/4K3 w - - 0 1")
        move = chess.Move.from_uci("c4a6")
        proof = {"temporal_hits": 2, "confidence": 0.9}
        player._square_luminance_side_evidence = Mock(side_effect=[
            ("white", {"hard_color": True}), ("black", {"hard_color": True})])
        self.assertEqual(player._opponent_move_visual_guard(move, object(), proof),
                         (False, "source-still-occupied-by-mover"))
        player._square_luminance_side_evidence = Mock(side_effect=[
            (None, {}), ("black", {"hard_color": True})])
        self.assertEqual(player._opponent_move_visual_guard(move, object(), proof),
                         (False, "destination-still-occupied-by-opponent"))

    def test_capture_consensus_requires_evidence(self):
        player = self._player()
        player.board = chess.Board("4k3/8/p7/8/2B5/8/8/4K3 w - - 0 1")
        move = chess.Move.from_uci("c4a6")
        player._square_luminance_side_evidence = Mock(return_value=(None, {}))
        self.assertFalse(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 1, "confidence": 0.658})[0])
        self.assertTrue(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 2, "confidence": 0.9})[0])
        player._square_luminance_side_evidence = Mock(side_effect=[
            (None, {}), ("white", {"hard_color": True})])
        self.assertTrue(player._opponent_move_visual_guard(
            move, object(), {"temporal_hits": 1, "confidence": 0.9})[0])

    def test_live_friendly_destination_blocks_even_trusted_lineage(self):
        player = self._player()
        player.board = chess.Board("4k3/1b6/8/8/8/8/8/4K3 b - - 0 1")
        player.side = "black"
        player.flipped = True
        move = chess.Move.from_uci("b7a6")
        self.assertIn(move, player.board.legal_moves)
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._screen_occupancy_sets = Mock(return_value={True: (set(player.board.piece_map()), {}, 9)})
        player._template_distance_table = Mock(return_value={})
        player._square_side_evidence = Mock(return_value=("black", {"hard_color": True}))
        ok, evidence = player._own_source_side_guard(move, object())
        self.assertFalse(ok)
        self.assertEqual(evidence["reason"], "live-destination-is-friendly")
        self.assertFalse(player._hint_move_screen_verified(player.board, move, frame=object()))

    def test_hint_rejects_illegal_friendly_capture_before_screen_check(self):
        player = self._player()
        player.board = chess.Board("4k3/1b6/p7/8/8/8/8/4K3 b - - 0 1")
        move = chess.Move.from_uci("b7a6")
        self.assertFalse(player._hint_move_screen_verified(player.board, move, frame=object()))

    def test_repairs_misidentified_opponent_from_two_screen_reads(self):
        player = self._player()
        base = chess.Board("rnb1k2r/ppppqppp/8/4p3/4n3/NP3N2/P1PP1PPP/R2QKB1R w KQkq - 1 6")
        wrong = base.copy()
        wrong.push_uci("f3e5")
        actual = base.copy()
        actual.push_uci("a3c4")
        player.board = wrong
        player.side = "black"
        first = object()
        player._capture = Mock(side_effect=[first, object()])
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.9))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, first))
        self.assertEqual(player.board.fen(), wrong.fen())
        self.assertTrue(player._repair_recent_opponent_move(wrong, actual, first))
        self.assertEqual(player.board.peek().uci(), "a3c4")
        self.assertEqual(player._screen_state_proof, "fresh-opponent-history-repair")

    def test_does_not_rewrite_own_move_or_unconfirmed_screen(self):
        player = self._player()
        base = chess.Board()
        wrong = base.copy()
        wrong.push_uci("e2e4")
        actual = base.copy()
        actual.push_uci("d2d4")
        player.board = wrong
        player.side = "white"
        player._capture = Mock(return_value=object())
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, object()))
        player._capture.assert_not_called()
        player.side = "black"
        player._reconstruct = Mock(return_value=SimpleNamespace(board=wrong, confidence=0.9))
        self.assertFalse(player._repair_recent_opponent_move(wrong, actual, object()))
        self.assertEqual(player.board.fen(), wrong.fen())

    def test_corrects_castling_before_the_next_reply(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        wrong = base.copy()
        wrong.push_uci("h1f1")
        actual = base.copy()
        actual.push_uci("e1g1")
        player.board = wrong
        player._last_move_uci = "h1f1"
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player.side = "black"
        score = {"diff": 2, "count_delta": 0, "jaccard": 0.9}
        occupied = set(actual.piece_map())
        energies = {sq: 1.0 for sq in occupied}
        player._screen_occupancy_sets = Mock(return_value={False: (occupied, energies, 1.0)})
        self.assertFalse(player._recent_opponent_transition_anchor(
            object(), score=score, hint_mode=True)[0])
        frame = object()
        player._capture = Mock(return_value=object())
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.9))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()
        self.assertTrue(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), actual.fen())
        self.assertEqual(player._last_move_uci, "e1g1")

    def test_castling_and_rook_move_are_distinguished_on_fresh_frames(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        rook = chess.Move.from_uci("h1f1")
        castle = chess.Move.from_uci("e1g1")
        self.assertEqual(player._castling_alternative(base, rook), castle)
        after = base.copy()
        after.push(castle)
        player._reconstruct = Mock(return_value=SimpleNamespace(board=after, confidence=0.822))
        pending = {}
        frame = object()
        self.assertIsNone(player._hint_reconstruction_vote(base, frame, pending, 1, 10.0))
        self.assertIsNone(player._hint_reconstruction_vote(base, frame, pending, 2, 10.4))
        self.assertIsNone(player._hint_reconstruction_vote(base, object(), pending, 1, 10.5))
        self.assertEqual(player._hint_reconstruction_vote(base, object(), pending, 2, 10.6), castle)
        self.assertEqual(player._reconstruct.call_count, 2)

    def test_corrects_logged_false_rook_move_without_switching_windows(self):
        player = self._player()
        base = chess.Board("rnb2b1r/p2pk1pp/1qp5/4N3/4n3/1B6/PPPP1PPP/RNBQK2R w KQ - 3 8")
        wrong = base.copy()
        wrong.push_uci("h1f1")
        wrong.push_uci("c8b7")
        actual = base.copy()
        actual.push_uci("e1g1")
        actual.push_uci("c8b7")
        player.board = wrong
        frame = object()
        player._capture = Mock(side_effect=[frame, object()])
        player._reconstruct = Mock(return_value=SimpleNamespace(board=actual, confidence=0.822))
        player._tracker_confirm_board = Mock()
        player._schedule_resume_checkpoint = Mock()
        player._consistency_note = Mock()
        player.log = Mock()

        self.assertFalse(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), wrong.fen())
        self.assertTrue(player._repair_missed_castling(wrong, actual, frame))
        self.assertEqual(player.board.fen(), actual.fen())
        self.assertEqual(player.board.move_stack[-2].uci(), "e1g1")
        self.assertEqual(player._screen_state_proof, "fresh-castling-history-repair")

    def test_realtime_input_blocks_when_board_is_behind_active_window(self):
        from screen_autoplay import RealtimeController

        controller = RealtimeController.__new__(RealtimeController)
        controller.player = self._player()
        controller.board_hwnd = 123
        controller.board_visibility = Mock(return_value=("VISIBLE", None))
        user32 = SimpleNamespace(
            IsWindow=Mock(return_value=True),
            GetForegroundWindow=Mock(return_value=456))

        with patch("screen_autoplay._win32_user32", return_value=user32):
            self.assertFalse(controller.can_click())
            self.assertEqual(controller._last_window_block, "board-not-foreground")
            controller.board_visibility.assert_not_called()
            user32.GetForegroundWindow.return_value = controller.board_hwnd
            self.assertTrue(controller.can_click())
            controller.board_visibility.assert_called_once()

    def test_duplicate_capture_does_not_reclassify_or_vote(self):
        player = self._player()
        first = object()
        other = object()
        false_position = chess.Board()
        false_position.push_uci("e2e4")
        player._screen_occupancy_sets = Mock(return_value={})
        player._best_occupancy_score = Mock(return_value=None)
        player._screen_candidate_identity_confident = Mock(return_value=(True, {}))
        player._screen_only_template_board = Mock(
            side_effect=[(player.board, {}), (false_position, {})])
        player._capture = Mock(side_effect=[first, other])

        candidate, _, diagnostic = player._builtin_live_board(first, chess.WHITE)

        self.assertEqual(candidate.fen(), player.board.fen())
        self.assertEqual(diagnostic["consensus_votes"], 1)
        self.assertEqual([call.args[0] for call in
                          player._screen_only_template_board.call_args_list],
                         [first, other])

    def test_window_pause_keeps_position_until_fresh_proof(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player.log = Mock()
        player._hint_retire_arrow = Mock()
        player._sf_ponder_stop_async = Mock()
        player._input_window_ready = Mock(return_value=True)
        player._fresh_board_from_screen = Mock(side_effect=[False, True])
        player._capture = Mock(return_value=object())
        player._try_midgame_direct_screen_sync = Mock(return_value=False)
        player._get_current_sample = Mock(return_value={"e4": object()})
        player._baseline_available = Mock(return_value=True)
        player._set_state = Mock()
        player._hint_pending = {"searched": True}
        original = player.board.fen()

        with patch("screen_autoplay._board_window_in_background", return_value=True):
            self.assertTrue(player._pause_background_board())
            self.assertTrue(player._pause_background_board())
            self.assertFalse(player._hint_publish(chess.Move.from_uci("e2e4")))
        player._hint_retire_arrow.assert_not_called()
        player._sf_ponder_stop_async.assert_called_once()
        self.assertEqual(player._hint_session()["state"], "PAUSED")
        player._fresh_board_from_screen.assert_not_called()

        with patch("screen_autoplay._board_window_in_background", return_value=False):
            self.assertFalse(player._resume_legacy_board_window())
            self.assertTrue(player._board_window_paused)
            self.assertIsNotNone(player._hint_pending)
            self.assertTrue(player._resume_legacy_board_window())
        self.assertFalse(player._board_window_paused)
        self.assertEqual(player._hint_session()["state"], "OBSERVING")
        self.assertIsNone(player._hint_pending)
        self.assertEqual(player.board.fen(), original)

    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        return player

    def _recent_opponent_transition_player(self, local=True):
        player = self._player()
        before = chess.Board()
        before.push(chess.Move.from_uci("e2e4"))
        before.push(chess.Move.from_uci("e7e5"))
        current = before.copy(stack=True)
        current.push(chess.Move.from_uci("g1f3"))
        player.board = current
        player.side = "black"
        player.flipped = True
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player.move_count = 4
        player._screen_capture_seq = 0
        player._turn_uncertain = False
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player._last_move_uci = "e7e5"
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._capture = Mock(return_value=object())
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._diag_error = Mock()
        occupied = set(current.piece_map()) if local else set(before.piece_map())
        energies = {square: 0.0 for square in chess.SQUARES}
        if local:
            energies[chess.F3] = 8.0
            energies[chess.E8] = 8.0
        else:
            energies[chess.G1] = 8.0
            energies[chess.E8] = 8.0
        player._screen_occupancy_sets = Mock(
            return_value={True: (occupied, energies, 9.0)})
        player._best_occupancy_score = Mock(
            return_value={"diff": 2, "count_delta": 1,
                          "jaccard": 0.95, "flipped": True,
                          "threshold": 9.0})
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "stale-theme-template",
                                      "retries": []}))
        return player, before, current

    def test_single_vote_pixel_exact_legal_candidate_accepted(self):
        player = self._player()
        start_fen = chess.Board().board_fen()

        def after(uci):
            b = chess.Board()
            b.push(chess.Move.from_uci(uci))
            return b

        boards = [after("e2e4"), after("d2d4"), after("g1f3")]
        diag = {"weak": 0, "mean_distance": 1.0, "valid": True}
        player._screen_occupancy_sets = lambda frame: {}
        player._screen_only_template_board = Mock(
            side_effect=[(boards[0], dict(diag)),
                         (boards[1], dict(diag)),
                         (boards[2], dict(diag))])
        player._screen_candidate_identity_confident = Mock(
            return_value=(True, {}))

        def occ_score(board, frame):
            if board.board_fen() == start_fen:
                return {"diff": 6, "count_delta": 0, "jaccard": 0.66,
                        "flipped": False, "threshold": 9.0}
            return {"diff": 0, "count_delta": 0, "jaccard": 1.0,
                    "flipped": False, "threshold": 9.0}

        player._best_occupancy_score = Mock(side_effect=occ_score)
        player._capture = Mock(side_effect=[object(), object()])

        candidate, proof, out_diag = player._builtin_live_board(
            object(), chess.WHITE)

        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.board_fen(), boards[0].board_fen())
        self.assertTrue(out_diag.get("single_vote_legal_accept"))
        self.assertEqual(out_diag.get("consensus_votes"), 1)

    def test_turn_recheck_after_fresh_proof_present(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer.run)
        # TOCTOU-защита: после fresh-proof повторная проверка очереди,
        # уход в WAIT_OPPONENT вместо поиска/публикации для чужого хода.
        self.assertIn("TOCTOU", src)
        self.assertIn("suppress publish", src)
        self.assertIn("WAIT_OPPONENT", src)

    def test_transition_anchor_uses_hint_mode(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._builtin_live_board)
        self.assertIn("hint_mode=bool(getattr(self, \"hint_mode\"",
                      src.replace("'", '"'))

    def test_recent_opponent_anchor_uses_confirmed_move_and_local_pixels(self):
        player, _before, current = self._recent_opponent_transition_player()

        accepted, evidence = player._recent_opponent_transition_anchor(
            object(), hint_mode=True)

        self.assertTrue(accepted)
        self.assertTrue(evidence.get("local_ok"))
        self.assertEqual(evidence.get("move"), "g1f3")
        self.assertEqual(player.board.fen(), current.fen())

    def test_recent_opponent_anchor_rejects_wrong_side_to_move(self):
        player, _before, _current = self._recent_opponent_transition_player()
        player.board.turn = chess.WHITE

        accepted, evidence = player._recent_opponent_transition_anchor(
            object(), hint_mode=True)

        self.assertFalse(accepted)
        self.assertEqual(evidence.get("reason"), "not-ai-turn")

    def test_position_summary_uses_confirmed_board_history(self):
        player = self._player()
        player.board.push_uci("e2e4")
        player._last_move_uci = None
        player.slog = Mock()

        player._position_summary("after-opponent")

        summary = player.slog.call_args.args[1]
        self.assertEqual(summary.get("last_move"), "e2e4")

    def test_hint_fresh_screen_accepts_local_anchor_with_changed_occupancy(self):
        player, _before, current = self._recent_opponent_transition_player()

        accepted = player._fresh_board_from_screen()

        self.assertTrue(accepted)
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-live-transition-anchor")
        player._builtin_live_board.assert_not_called()

    def test_logged_midgame_transition_anchor_bypasses_stale_theme_template(self):
        player = self._player()
        before = chess.Board(
            "2Q5/4rk2/5n2/2Pp1p1p/2bPp3/2N1P1PP/1B3PB1/6K1 w - - 0 1")
        current = before.copy(stack=True)
        current.push_uci("g2h1")
        player.board = current
        player.side = "black"
        player.flipped = True
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player.move_count = 1
        player._screen_capture_seq = 0
        player._turn_uncertain = False
        player._last_opponent_confirmed_at = time.monotonic()
        player._last_opponent_screen_proof = "LEGAL TRANSITION CONSENSUS"
        player._last_move_uci = None
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._capture = Mock(return_value=object())
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._diag_error = Mock()
        occupied = set(current.piece_map())
        energies = {square: 0.0 for square in chess.SQUARES}
        energies[chess.H1] = 8.0
        energies[chess.F7] = 8.0
        player._screen_occupancy_sets = Mock(
            return_value={True: (occupied, energies, 9.0)})
        player._best_occupancy_score = Mock(
            return_value={"diff": 2, "count_delta": 0, "jaccard": 0.9,
                          "flipped": True, "threshold": 9.0})
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "recognizer-theme-mismatch"}))

        accepted = player._fresh_board_from_screen()

        self.assertTrue(accepted)
        self.assertEqual(current.fen(),
                         "2Q5/4rk2/5n2/2Pp1p1p/2bPp3/2N1P1PP/1B3P2/6KB b - - 1 1")
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-live-transition-anchor")
        player._builtin_live_board.assert_not_called()

    def test_hint_fresh_screen_rejects_stale_template_without_local_anchor(self):
        player, before, current = self._recent_opponent_transition_player(
            local=False)
        stale = before.copy(stack=True)
        stale.turn = current.turn
        player._builtin_live_board.return_value = (
            stale, "fresh-live-template", {"consensus_votes": 1})

        accepted = player._fresh_board_from_screen()

        self.assertFalse(accepted)
        self.assertEqual(player.board.fen(), current.fen())
        self.assertEqual(player._screen_state_proof,
                         "fresh-screen-continuity-retry")
        player._builtin_live_board.assert_called_once()

    def test_hint_recovery_attempted_earlier(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._fresh_board_from_screen)
        self.assertIn("streak >= 2", src)

    def test_stale_checkpoint_rejected_on_live_occupancy_mismatch(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        saved.push(chess.Move.from_uci("d2d4"))
        saved.push(chess.Move.from_uci("d7d5"))
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time() - 45.8,
                "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        # Низкий delta-сигнал (как в логе 22:52 — статичная чужая позиция),
        # но живая occupancy полностью противоречит checkpoint (diff=34).
        player._piece_delta_changes = Mock(return_value={"a1": 0.1})
        player._best_occupancy_score = Mock(
            return_value={"diff": 34, "count_delta": 6, "jaccard": 0.26,
                          "flipped": False, "threshold": 14.96})

        ok = player._try_resume_checkpoint(object())

        self.assertFalse(ok)
        self.assertTrue(player._resume_checkpoint_disabled)
        self.assertEqual(player._resume_checkpoint_disabled_reason,
                         "stale-occupancy-mismatch")

    def test_fresh_checkpoint_accepted_when_occupancy_agrees(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        saved.push(chess.Move.from_uci("d2d4"))
        saved.push(chess.Move.from_uci("d7d5"))
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time() - 5.0,
                "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._infer_turn_from_highlights = Mock(
            return_value=(saved.turn, {"available": True, "mover": "black"}))
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._piece_delta_changes = Mock(return_value={"a1": 0.1})
        player._best_occupancy_score = Mock(
            return_value={"diff": 0, "count_delta": 0, "jaccard": 1.0,
                          "flipped": False, "threshold": 9.0})

        ok = player._try_resume_checkpoint(object())

        self.assertTrue(ok)
        self.assertEqual(player._resume_source, "checkpoint-exact")
        self.assertEqual(player.board.fen(), saved.fen())

    def test_checkpoint_one_ply_is_held_when_live_occupancy_disagrees(self):
        import time as _time
        player = self._player()
        player.side = "white"
        player.flipped = False
        player.log = lambda *a, **k: None
        saved = chess.Board()
        move = chess.Move.from_uci("e2e4")
        meta = {"side": "white", "flipped": False,
                "saved_at": _time.time(), "fen": saved.fen()}
        player._load_resume_checkpoint = Mock(
            return_value=(meta, saved, {}, {}, None))
        player._replay_checkpoint_history = Mock(return_value=(None, False))
        player._try_resume_checkpoint_occupancy = Mock(return_value=False)
        player._preferred_flipped_for_side = Mock(return_value=False)
        player.sampler = SimpleNamespace(
            flipped=False,
            piece_square_images=lambda frame: {},
            raw_square_images=lambda frame: {},
        )
        player._piece_delta_changes = Mock(return_value={"e2": 9.0, "e4": 9.0})
        player._infer_move_from_piece_delta = Mock(return_value=(move, 1.0, {}))
        player._infer_move_from_raw_delta = Mock(return_value=(move, 1.0))
        player._resume_candidate_is_clean = Mock(return_value=True)
        player._best_occupancy_score = Mock(return_value={
            "diff": 12, "count_delta": 2, "jaccard": 0.69,
            "flipped": False})
        player._screen_turn_evidence_matches = Mock(return_value=True)

        self.assertFalse(player._try_resume_checkpoint(object()))
        player._screen_turn_evidence_matches.assert_not_called()
        self.assertEqual(player._resume_source, "")


    def test_screen_refresh_exception_has_source_and_early_resync(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player._state_entered = time.monotonic()
        player._wait_stable_watchdog_fails = 0
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player._preferred_flipped_for_side = Mock(return_value=None)
        player._capture = Mock(side_effect=KeyError(
            "r2qk2r/ppp1bppp/2b2n2/4p3/4P3/2N2N2/PPP1QPPP/R1B1K2R"))
        player.log = Mock()

        self.assertFalse(player._fresh_board_from_screen())

        messages = [call.args[0] for call in player.log.call_args_list]
        error = next(message for message in messages
                     if "stage=screen-refresh" in message)
        self.assertIn("screen_autoplay.py", error)
        self.assertIn("_fresh_board_from_screen", error)
        self.assertGreater(player._wait_stable_recovery_due_at,
                           time.monotonic())
        self.assertFalse(player._screen_state_verified)

    def test_wait_stable_recovery_uses_exception_deadline_and_timeout(self):
        player = self._player()
        player.state = ScreenState.WAIT_STABLE
        player._state_entered = 100.0
        player._wait_stable_recovery_due_at = 102.0

        self.assertIsNone(player._wait_stable_recovery_reason(101.99))
        player._screen_state_verified = True
        self.assertIsNone(player._wait_stable_recovery_reason(102.0))
        self.assertEqual(player._wait_stable_recovery_due_at, 0.0)
        player._screen_state_verified = False
        player._wait_stable_recovery_due_at = 102.0
        self.assertEqual(
            player._wait_stable_recovery_reason(102.0),
            "screen-refresh-exception")

        player._wait_stable_recovery_due_at = 0.0
        self.assertEqual(
            player._wait_stable_recovery_reason(111.0),
            "wait-stable-timeout")
        player.state = ScreenState.WAIT_OPPONENT
        self.assertIsNone(player._wait_stable_recovery_reason(112.0))


class DetectorRefineGuardTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        return player

    def _detector(self, rough_fit, refined_fit, refined_geom):
        det = ScreenBoardDetector()
        det._get_optimal_map = Mock(
            return_value=np.zeros((100, 100), dtype=np.uint8))
        det._padded_once = Mock(return_value=(None, 0))
        det._full_candidates = Mock(return_value=[(700, 230, 1080, 50.0)])
        det._sample_cells = Mock(return_value=object())
        det._board_score = Mock(return_value=10.0)
        det._checker_fit = Mock(side_effect=[
            (50.0, dict(rough_fit)), (10.0, dict(refined_fit))])
        det._refine_geometry = Mock(
            return_value=(refined_geom, {"refined": True}))
        return det

    def test_refine_losing_checker_row_keeps_rough(self):
        # Кейс из лога 22:59: refine увёл (702,230) -> (696,93), т.е. ровно
        # на клетку, с потерей строки (rows 8->7). Такое ухудшение запрещаем.
        det = self._detector(
            {"rows": 8, "cols": 8, "contrast": 70.0, "noise": 0.0},
            {"rows": 7, "cols": 8, "contrast": 70.0, "noise": 0.0},
            BoardGeometry(696, 93, 1088))
        geom = det.find(np.zeros((1600, 2560, 4), dtype=np.uint8))
        self.assertEqual((geom.left, geom.top, geom.size), (700, 230, 1080))

    def test_refine_improving_checker_is_kept(self):
        det = self._detector(
            {"rows": 7, "cols": 8, "contrast": 70.0, "noise": 0.0},
            {"rows": 8, "cols": 8, "contrast": 70.0, "noise": 0.0},
            BoardGeometry(696, 93, 1088))
        geom = det.find(np.zeros((1600, 2560, 4), dtype=np.uint8))
        self.assertEqual((geom.left, geom.top, geom.size), (696, 93, 1088))

    def test_geometry_cache_skips_penalized_detection(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer)
        self.assertIn("geometry cache NOT updated", src)

    def test_identity_accepts_pixel_perfect_with_soft_tint_mismatch(self):
        # Кандидат pixel-exact + сильные шаблоны + чистый hard-цвет,
        # но 2 soft-расхождения (подсветка последнего хода): принимать.
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        frame = object()
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 2})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 2,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, frame, diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted:highlight-tint-tolerance")

    def test_identity_still_rejects_hard_color_mismatch(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 2})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 5,
            "hard_classified": 20, "hard_mismatches": 1}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_still_rejects_weak_templates(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 2,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 8, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_keeps_perfect_weak_zero(self):
        # weak=0 — идеал, а не «нет данных»: не должен превращаться в 99.
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 1.0, "occupied_p90": 2.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(True, {
            "available": True, "classified": 27, "mismatches": 0,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted")

    def test_hint_sync_guard_skips_rebuild(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer.run)
        self.assertIn("hint mode: no clicks", src)


class SideDetectionTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.side_mode = "auto"
        player.side = "auto"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player._auto_side_locked = False
        player.log = lambda *a, **k: None
        player.sampler = SimpleNamespace(flipped=False)
        return player

    def test_template_color_distribution_overrides_brightness_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.95}))
        table = {}
        for file_index in range(4):
            table[chess.square(file_index, 7)] = {
                "P": 1.0, "p": 8.0, "empty": 9.0}
            table[chess.square(file_index, 0)] = {
                "p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("white", {"confidence": 0.99}))
        frame = object()
        side = player._auto_side_from_live_screen(frame)
        self.assertEqual(side, "black")
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)
        player._auto_side_luminance_fallback.assert_not_called()

    def test_rank_and_luminance_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        player._template_distance_table = Mock(return_value=None)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(player.side, "auto")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_flipped_start_position_abstains_when_rank_disagrees_with_pixels(self):
        player = self._player()
        player.geom = BoardGeometry(0, 0, 800)
        frame = np.full((800, 800, 3), 130, dtype=np.uint8)
        for square, piece in chess.Board().piece_map().items():
            x, y = player.geom.center(square, True)
            color = 245 if piece.color else 15
            frame[y - 32:y + 32, x - 32:x + 32] = color
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.85}))
        player._template_distance_table = Mock(return_value=None)
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(
            player._auto_side_evidence["luminance"]["method"],
            "luminance64")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_ambiguous_template_and_rank_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        table = {}
        for square, piece in (
                (chess.A8, "P"), (chess.B1, "P"), (chess.C4, "P"),
                (chess.D1, "p"), (chess.E8, "p"), (chess.F5, "p")):
            row = {"P": 8.0, "p": 8.0, "empty": 9.0}
            row[piece] = 1.0
            table[square] = row
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_side_wait_does_not_lock_from_rank_brightness_retry(self):
        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, _delay):
                self.stopped = True
                return True

        player = self._player()
        player.stop_event = StopAfterWait()
        player._new_game_match_armed = False
        player._new_game_button_clicked_event = threading.Event()
        frame = object()
        player._capture = Mock(return_value=frame)
        player._auto_side_from_live_screen = Mock(return_value=None)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        self.assertFalse(player._resolve_auto_side_or_wait())
        player._auto_side_from_live_screen.assert_called_once_with(frame)
        player._auto_side_rank_brightness.assert_not_called()
        self.assertFalse(player._auto_side_locked)

    def test_startup_sanity_reuses_verified_side_resolver(self):
        player = self._player()
        player.geom = object()
        frame = object()
        player._capture = Mock(return_value=frame)

        def resolve_side(_frame, force=False):
            self.assertTrue(force)
            player.side = "black"
            player.flipped = True
            player._auto_side_locked = True
            return "black"

        player._auto_side_from_live_screen = Mock(side_effect=resolve_side)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        player.turn_ownership = Mock(return_value={})
        self.assertFalse(player._startup_side_turn_sanity())
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        player._auto_side_from_live_screen.assert_called_once_with(
            frame, force=True)
        player._auto_side_rank_brightness.assert_not_called()

    def test_checkpoint_cannot_resolve_ambiguous_live_side(self):
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(return_value=(
            True, True, {"diff": 2, "count_delta": 0, "jaccard": 0.94}))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        side = player._auto_side_from_live_screen(object())

        self.assertIsNone(side)
        player._match_board_by_occupancy.assert_not_called()
        player._load_resume_checkpoint.assert_not_called()
        self.assertEqual(player.side, "auto")
        self.assertFalse(player._auto_side_locked)

    def test_checkpoint_side_ignored_for_foreign_game(self):
        import time as _time
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(
            return_value=(False, False, None))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        with patch("screen_autoplay.time.monotonic",
                    return_value=_time.monotonic() + 100.0):
            side = player._auto_side_from_live_screen(object())
        self.assertIsNone(side)
        self.assertEqual(player.side, "auto")

    def test_away_luminance_decides_sparse_endgame(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=0, top=0, size=320)
        frame = np.full((320, 320, 3), 100, dtype=np.uint8)
        # Верхние 3 ряда: белые фигуры (яркие пятна); низ пуст.
        for r in range(3):
            for c in range(8):
                y0, x0 = r * 40 + 10, c * 40 + 10
                frame[y0:y0 + 20, x0:x0 + 20] = 220
        side, ev = player._auto_side_luminance_fallback(frame)
        self.assertEqual(side, "black")
        self.assertTrue(ev.get("away_side"))
        self.assertGreaterEqual(ev.get("top_cells", 0), 5)
        self.assertLessEqual(ev.get("bottom_cells", 99), 2)

    def test_away_decision_abstains_on_template_contradiction(self):
        player = self._player()
        frame = object()
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        table = {}
        for sq in (chess.A1, chess.B1, chess.C1, chess.D1):
            table[sq] = {"P": 1.0, "p": 8.0, "empty": 9.0}
        for sq in (chess.E1, chess.F1, chess.G1):
            table[sq] = {"p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("black", {"away_side": True}))
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertTrue(
            getattr(player, "_auto_side_evidence", {}).get("away_abstained"))

    def test_side_wait_visible_in_terminal_early(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:12.198] [+0002.085s] [#000036] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=3.3s "
               "evidence={}")
        self.assertIn("Определяю вашу сторону",
                      launcher._terminal_message(msg))

    def test_side_wait_suggests_manual_side_when_stuck(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:32.045] [+0021.932s] [#000048] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=21.5s "
               "evidence={}")
        self.assertIn("ручной стороной",
                      launcher._terminal_message(msg))


class HintOverlayCoordinateTests(unittest.TestCase):
    def test_square_centers_follow_board_orientation(self):
        board = [100, 100, 900, 900]
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=False),
            ((250.0, 150.0), (350.0, 350.0)))
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=True),
            ((750.0, 850.0), (650.0, 650.0)))

    def test_draw_centers_marker_and_arrow_from_uci_on_flipped_board(self):
        class Canvas:
            def __init__(self):
                self.ovals = []
                self.polygons = []

            def delete(self, _tag):
                return None

            def create_oval(self, *coords, **_kwargs):
                self.ovals.append(coords)

            def create_line(self, *_args, **_kwargs):
                return None

            def create_polygon(self, *coords, **_kwargs):
                self.polygons.append(coords)

            def create_text(self, *_args, **_kwargs):
                return None

            def winfo_width(self):
                return 1000

            def winfo_height(self):
                return 1000

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        overlay.root = SimpleNamespace(
            winfo_screenwidth=lambda: 1000,
            winfo_screenheight=lambda: 1000)
        overlay._draw({
            "uci": "b8c6",
            "from": [150, 150],
            "to": [250, 250],
            "board": [100, 100, 900, 900],
            "flipped": True,
            "screen": [1000, 1000],
            "width": 12,
        })
        marker = overlay.canvas.ovals[1]
        self.assertEqual(((marker[0] + marker[2]) / 2,
                          (marker[1] + marker[3]) / 2), (750.0, 850.0))
        self.assertEqual(overlay.canvas.polygons[-1][:2], (650.0, 650.0))

    def test_mouse_coordinates_follow_black_bottom_orientation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(100, 200, 800)
        player.side = "black"
        player.flipped = False
        player.sampler = SimpleNamespace(flipped=False)
        player._click_safe_inset = 0.0
        player.log = lambda *args, **kwargs: None
        player._validate_live_8x8_grid = lambda: True
        player._random_capture_point_in_square = lambda square: (
            player.geom.center(square, player.flipped))
        player._capture_to_input_xy = lambda x, y: (x, y)
        player._validate_random_input_point = lambda *args: True
        coords = player._move_coords(chess.Move.from_uci("e2e4"))
        self.assertEqual(coords, (450, 350, 450, 550))
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)


class OccupancyMoveTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = "black"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player.log = lambda *a, **k: None
        player.move_count = 0
        player._screen_capture_seq = 0
        return player

    def _after_e5_set(self):
        b = chess.Board()
        b.push(chess.Move.from_uci("e2e4"))
        b.push(chess.Move.from_uci("e7e5"))
        return set(b.piece_map().keys())

    def test_unique_move_found_without_templates(self):
        player = self._player()
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e7e5")

    def test_noisy_pixels_abstain(self):
        # Лишний фантом (хойвер): точного совпадения нет — не выдумываем ход.
        player = self._player()
        occ = set(self._after_e5_set())
        occ.add(chess.E3)
        player._screen_occupancy_sets = Mock(
            return_value={False: (occ, {}, 9.0), True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNone(mv)
        self.assertEqual(ev.get("reason"), "no-exact-move")

    def test_fresh_proof_adopts_occupancy_move(self):
        player = self._player()
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof, "fresh-occupancy-move")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        self.assertEqual(
            player._match_ply.call_args[0][0].uci(), "e7e5")

    def test_forward_catchup_adopts_fast_game_start(self):
        # Трекер на стартовой, на экране уже 1.e4: forward catch-up
        # принимает отставание, а не вечный HINT-0001.
        player = self._player()
        player.board = chess.Board()
        player.flipped = False
        player.side = "white"
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 0
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)

        def _adopt(board, frame, source, flipped=None, max_plies=5,
                   anchor_meta=None):
            mv = chess.Move.from_uci("e2e4")
            board.push(mv)
            player._last_move_uci = "e2e4"
            return True

        player._try_startup_legal_catchup_from_anchor = Mock(
            side_effect=_adopt)
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._tracker_confirm_board = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof,
                         "fresh-forward-catchup")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        called_move = player._match_ply.call_args[0][0]
        self.assertEqual(called_move.uci(), "e2e4")

    def _stable_hint_player(self, occ):
        player = self._player()
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.board.push(chess.Move.from_uci("e7e5"))
        player.board.push(chess.Move.from_uci("g1f3"))
        player.side = "black"
        player.flipped = True
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 4
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player._tracker = SimpleNamespace(revision=2)
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._try_startup_legal_catchup_from_anchor = Mock(
            return_value=False)
        player._best_occupancy_score = Mock(return_value=dict(occ))
        return player

    def test_hint_tracked_fallback_on_stable_noisy_pixels(self):
        # Наш ход, пиксели близки (diff=2 — шум/подсветка), история сильная:
        # подсказка с tracked вместо вечного HINT-0001.
        player = self._stable_hint_player(
            {"diff": 2, "count_delta": 0, "jaccard": 0.94,
             "flipped": True, "threshold": 9.0})
        before = player.board.fen()
        ok = player._fresh_board_from_screen()
        self.assertTrue(ok)
        self.assertEqual(player.board.fen(), before)
        self.assertEqual(player._screen_state_proof, "fresh-hint-tracked")
        self.assertEqual(player.move_count, 4)

    def test_hint_tracked_fallback_refuses_diverged_pixels(self):
        # Пиксели сильно другие (diff=10): fallback молчит, ждём catch-up.
        player = self._stable_hint_player(
            {"diff": 10, "count_delta": 2, "jaccard": 0.70,
             "flipped": True, "threshold": 9.0})
        ok = player._fresh_board_from_screen()
        self.assertFalse(ok)
        self.assertNotEqual(player._screen_state_proof, "fresh-hint-tracked")


class ResignFlagTests(unittest.TestCase):
    def _player(self, side="black"):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(50, 50, 320)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = side
        player.flipped = side == "black"
        player.state = "WAIT_STABLE"
        player._series_game_index = 1
        player._screen_state_verified = True
        player._elo_recorded = False
        player._elo_pending = None
        player._manual_result_lock = threading.Lock()
        player._manual_result_event = threading.Event()
        player._manual_result_request = None
        player.stop_event = threading.Event()
        player.log = lambda *a, **k: None
        return player

    def _bar_frame(self, player, badge=True, yellow=False,
                   resigned_color="black"):
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        if badge:
            yy, xx = np.mgrid[0:400, 0:600]
            king = player.board.king(resigned_color == "white")
            flipped = player._preferred_flipped_for_side()
            king_x, king_y = player.geom.center(king, flipped)
            center_x = int(round(king_x + player.geom.square * 0.35))
            center_y = int(round(king_y - player.geom.square * 0.35))
            disk = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= 22 ** 2
            frame[disk] = (30, 30, 220)
            frame[max(0, center_y - 18):center_y - 2,
                  center_x:center_x + 12] = (255, 255, 255)
        if yellow:
            frame[60:110, 60:110] = (0, 220, 220)
        return frame

    def test_detector_finds_badge(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="black"))
        self.assertTrue(found)
        self.assertIn("bbox", ev)
        self.assertEqual(ev.get("resigned_color"), "black")
        self.assertGreaterEqual(ev.get("core_red", 0.0), 0.50)

    def test_detector_rejects_drawn_ring(self):
        # Нарисованное кольцо-аннотация: красное, круглое, с белым рядом,
        # но ПУСТАЯ середина — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        yy, xx = np.mgrid[0:400, 0:600]
        dist2 = (xx - 150) ** 2 + (yy - 100) ** 2
        ring = (dist2 <= 22 ** 2) & (dist2 > 14 ** 2)
        frame[ring] = (30, 30, 220)
        frame[82:100, 150:170] = (255, 255, 255)
        player = self._player(side="white")
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)
        self.assertEqual(ev.get("reason"), "no-badge")

    def test_detector_covers_board_area(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_maps_flag_with_flipped_board(self):
        player = self._player(side="black")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_rejects_sparse_red_text(self):
        # Красные тонкие штрихи (часы/текст): некомпактно — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        for i in range(150):
            frame[60 + i:63 + i, 100 + i] = (30, 30, 220)
        player = self._player()
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)

    def test_detector_ignores_plain_bar(self):
        player = self._player()
        found, ev = player._resign_flag_present(
            self._bar_frame(player, badge=False))
        self.assertFalse(found)

    def test_detector_ignores_yellow_highlight(self):
        player = self._player()
        found, _ev = player._resign_flag_present(
            self._bar_frame(player, badge=False, yellow=True))
        self.assertFalse(found)

    def test_probe_confirms_after_4_hits(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                    side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertEqual(player._elo_pending, "win")
            self.assertFalse(player._probe_opponent_resign_flag())

    def test_probe_ignores_empty_game(self):
        player = self._player()
        player.board = chess.Board()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock()
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_accepts_resignation_at_verified_start_position(self):
        player = self._player(side="white")
        player.board = chess.Board()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_accepts_resumed_position_without_move_history(self):
        player = self._player()
        progressed = chess.Board()
        progressed.push_uci("e2e4")
        player.board = chess.Board(progressed.fen())
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_runs_during_unverified_resync_with_progressed_board(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_skips_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_latches_first_game_index_zero(self):
        player = self._player()
        player._series_game_index = 0
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
        self.assertEqual(player._resign_flag_present.call_count, 4)
        self.assertEqual(player._resign_flag_hits, 0)

    def test_probe_marks_loss_when_ai_king_is_flagged(self):
        player = self._player(side="black")
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "loss")

    def test_probe_refuses_flag_without_owner(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(True, {}))
        self.assertFalse(player._probe_opponent_resign_flag())
        self.assertIsNone(player._elo_pending)

    def test_probe_skipped_outside_play_states(self):
        player = self._player()
        player.state = "SYNC_POSITION"
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_check_game_end_resignation(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=True)
        player._probe_external_result = Mock(return_value=None)
        player._resign_fired_color = "white"
        self.assertTrue(player._check_game_end())

    def test_check_game_end_no_false_positive(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=False)
        self.assertFalse(player._check_game_end())

    def test_elo_win_mapping(self):
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "black"), "0-1")
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "white"), "1-0")

    def test_manual_win_is_accepted_during_unverified_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        self.assertTrue(player.request_manual_result("win"))
        self.assertEqual(player._consume_manual_result_request(), "win")
        self.assertEqual(player._elo_pending, "win")

    def test_manual_win_refuses_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        self.assertFalse(player.request_manual_result("win"))

    def test_resignation_finalization_submits_win_to_elo(self):
        player = self._player(side="white")
        player._elo_pending = "win"
        player._auto_new_game_enabled = False
        player._series_results = []
        player._terminal_board_roi = np.zeros((64, 64), dtype=np.uint8)
        player._disarm_new_game_match = Mock()
        player._set_state = Mock()
        player._ponder_stop_now = Mock()
        player._analyst_stop_async = Mock()
        player._elo_record_result = Mock(return_value=True)
        self.assertFalse(player._finish_and_maybe_continue())
        self.assertEqual(player._series_results, ["1-0"])
        player._elo_record_result.assert_called_once_with("1-0", "white")

    def test_terminal_shows_resign(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:59:59.000] [+0100.000s] [#000999] [WAIT_STABLE] "
               "[screen-auto] Соперник сдался (белый флаг) — "
               "ваша победа засчитана")
        self.assertIn("Соперник сдался",
                      launcher._terminal_message(msg))


class FakeVar:
    def __init__(self, value=None):
        self._value = value
        self.traces = []

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def trace_add(self, mode, callback):
        self.traces.append((mode, callback))
        return f"trace-{len(self.traces)}"


class FakeRoot:
    def __init__(self):
        self.after_calls = []
        self.cancelled = []

    def after(self, ms, callback):
        self.after_calls.append((ms, callback))
        return len(self.after_calls)

    def after_cancel(self, ident):
        self.cancelled.append(ident)


class LauncherSettingsTests(unittest.TestCase):
    def test_roundtrip_preserves_all_settings(self):
        from chess_ai_pro_launcher import (
            load_launcher_settings_dict, save_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            patch = {"side": "black", "depth": 25, "movetime": 3000,
                     "hint_depth": 1,
                     "click_mode": "drag", "analysis_mode": "fixed",
                     "scan": 0.1, "delay": 0.5, "total_limit": 9000,
                     "ollama_model": "qwen3:8b", "ollama_timeout": 20.0,
                     "ollama_weight": 0.3, "ollama_auto_pull": False,
                     "always_on_top": False, "auto_replay": False,
                     "performance": True, "model": "M"}
            self.assertTrue(save_launcher_settings_dict(patch, path))
            loaded = load_launcher_settings_dict(path)
            for key, value in patch.items():
                self.assertEqual(loaded[key], value)

    def test_invalid_values_clamped_to_defaults(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "side": "zzz", "click_mode": "nope", "depth": 999,
                "movetime": "abc", "analysis_mode": "maybe",
                "scan": -5, "ollama_weight": 99.0,
            }}), encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["side"], "auto")
            self.assertEqual(loaded["click_mode"], "auto")
            self.assertEqual(loaded["depth"], 50)
            self.assertEqual(loaded["movetime"], 2500)
            self.assertEqual(loaded["analysis_mode"], "adaptive")
            self.assertEqual(loaded["scan"], 0.001)
            self.assertEqual(loaded["ollama_weight"], 0.60)

    def test_missing_file_gives_depth_25_defaults(self):
        from chess_ai_pro_launcher import (
            LAUNCHER_SETTINGS_DEFAULTS, load_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            loaded = load_launcher_settings_dict(
                str(Path(tmp) / "absent.json"))
            self.assertEqual(loaded, LAUNCHER_SETTINGS_DEFAULTS)
            self.assertEqual(loaded["depth"], 25)
            self.assertEqual(loaded["hint_depth"], 12)

    def test_save_merges_without_touching_other_keys(self):
        from chess_ai_pro_launcher import save_launcher_settings_dict
        import json as _json
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(_json.dumps(
                {"realtime_profile": "60 Hz Stable", "other": 1}),
                encoding="utf-8")
            self.assertTrue(
                save_launcher_settings_dict({"depth": 25}, path))
            data = _json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(data["realtime_profile"], "60 Hz Stable")
            self.assertEqual(data["other"], 1)
            self.assertEqual(data["launcher"]["depth"], 25)

    def _launcher(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.model_var = FakeVar("")
        launcher.side_var = FakeVar("auto")
        launcher.click_mode_var = FakeVar("auto")
        launcher.depth_var = FakeVar(10)
        launcher.hint_depth_var = FakeVar(1)
        launcher.depth_lo_var = FakeVar(10)
        launcher.depth_hi_var = FakeVar(20)
        launcher.manual_budget_var = FakeVar(False)
        launcher.movetime_var = FakeVar(2500)
        launcher.total_limit_var = FakeVar(0)
        launcher.analysis_mode_var = FakeVar("adaptive")
        launcher.unlimited_analysis_var = FakeVar(True)
        launcher.scan_var = FakeVar(0.05)
        launcher.delay_var = FakeVar(0.0)
        launcher.ollama_model_var = FakeVar("")
        launcher.ollama_timeout_var = FakeVar(18.0)
        launcher.ollama_weight_var = FakeVar(0.20)
        launcher.ollama_auto_pull_var = FakeVar(True)
        launcher.always_on_top_var = FakeVar(True)
        launcher.auto_replay_var = FakeVar(True)
        launcher.performance_var = FakeVar(False)
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        launcher._model_specs = {}
        launcher.root = FakeRoot()
        return launcher

    def test_collect_and_load_roundtrip(self):
        launcher = self._launcher()
        launcher.side_var.set("black")
        launcher.depth_var.set(25)
        launcher.hint_depth_var.set(1)
        collected = launcher._collect_launcher_settings()
        self.assertEqual(collected["side"], "black")
        self.assertEqual(collected["depth"], 25)
        self.assertEqual(collected["hint_depth"], 1)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            from chess_ai_pro_launcher import save_launcher_settings_dict
            save_launcher_settings_dict(collected, path)
            launcher2 = self._launcher()
            self.assertTrue(launcher2._load_launcher_settings(path))
            self.assertEqual(launcher2.side_var.get(), "black")
            self.assertEqual(launcher2.depth_var.get(), 25)
            self.assertEqual(launcher2.hint_depth_var.get(), 1)

    def test_watch_attaches_traces_and_debounces_save(self):
        launcher = self._launcher()
        launcher._watch_setting_vars()
        self.assertTrue(all(len(var.traces) >= 1 for var in (
            launcher.side_var, launcher.depth_var, launcher.hint_depth_var,
            launcher.model_var)))
        launcher._schedule_settings_save()
        launcher._schedule_settings_save()
        self.assertEqual(len(launcher.root.cancelled), 1)
        self.assertEqual(len(launcher.root.after_calls), 2)

    def test_hint_command_uses_separate_depth_one_and_short_budget(self):
        launcher = self._launcher()
        launcher.hint_depth_var.set(1)
        launcher._selected_model_spec = lambda: {
            "kind": "nnue", "path": str(Path(__file__).resolve())}
        launcher._numeric_args = lambda: (
            25, 2500, 0.05, 0.0, 0, True, "adaptive", 1, 10, True)
        launcher._tk_handle = lambda: None

        command = launcher._hint_command()

        self.assertEqual(command[command.index("--depth") + 1], "1")
        self.assertEqual(command[command.index("--movetime") + 1], "1000")
        self.assertEqual(command[command.index("--analysis-mode") + 1],
                         "fixed")
        self.assertNotIn("--unlimited-analysis", command)
        self.assertNotIn("--depth-hi", command)
        self.assertEqual(command[command.index("--think-max-s") + 1], "1.25")
        self.assertEqual(command[command.index("--ollama-mode") + 1], "off")
        self.assertNotIn("--manual-budget", command)

    def test_realtime_status_suffix_follows_profile(self):
        launcher = self._launcher()
        launcher.side_var = FakeVar("auto")
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("165", suffix)
        self.assertIn("900", suffix)
        launcher.realtime_profile_var = FakeVar("60 Hz Stable")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("60", suffix)
        self.assertNotIn("165", suffix)

    def test_auto_depth_numeric_args(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth")
        launcher.movetime_var.set(2500)
        launcher.total_limit_var.set(9000)
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth"),
                         "AUTO-DEPTH")

    def test_removed_auto_depth_fast_alias_normalizes_to_auto_depth(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth_fast")
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth_fast"),
                         "AUTO-DEPTH")

    def test_auto_depth_persists(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth", "depth": 32}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "auto_depth")
            self.assertEqual(loaded["depth"], 32)

    def test_removed_auto_depth_fast_preference_falls_back_to_adaptive(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth_fast", "depth": 25}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "adaptive")


class ThinkBudgetTests(unittest.TestCase):
    def _player(self, depth, think_max_s):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = depth
        player.think_max_s = think_max_s
        return player

    def test_depth_25_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(25, 3.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertEqual(profile["max_depth"], 25)
        self.assertEqual(profile["requested_depth"], 25)
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_depth_10_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(10, 9.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_convergence_honours_min_search_floor(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._stockfish_adaptive_play)
        self.assertIn("min_search_s", src)

    def test_fast_lane_instant_only_for_forced(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._make_stockfish_move)
        self.assertIn("_instant_ok", src)
        self.assertIn('startswith("fast-mate")', src.replace("'", '"'))


class AutoDepthModeTests(unittest.TestCase):
    def _player(self, mode="auto_depth", depth=25):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.analysis_mode = mode
        player.depth = depth
        player.think_max_s = 3.0
        return player

    def test_convergence_modes(self):
        self.assertTrue(self._player("adaptive")._uses_adaptive_convergence())
        self.assertTrue(self._player("auto_depth")._uses_adaptive_convergence())
        self.assertFalse(
            self._player("auto_depth_fast")._uses_adaptive_convergence())
        self.assertFalse(self._player("fixed")._uses_adaptive_convergence())

    def test_removed_fast_alias_uses_current_user_range(self):
        self.assertEqual(
            self._player("auto_depth")._auto_depth_range(), (10, 20, 10))
        self.assertEqual(
            self._player("auto_depth_fast")._auto_depth_range(), (10, 20, 10))

    def test_removed_fast_alias_keeps_base_depth(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_raise_depth_within_current_range(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_low_material_keeps_user_minimum(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.10)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_quiet_startpos_gets_base(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_deepen(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_thin_endgame_shallows(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_opponent_strength_does_not_override_user_range(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)
        player._opponent_strength = Mock(return_value=0.20)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_murky_score_deepens_decisive_converts(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_turn_score_cp = 30
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 20)
        player._last_turn_score_cp = 500
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 18)

    def test_slow_machine_caps_by_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        player._search_nps_ema = 200000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 17)
        self.assertIn("nps-cap", ev["why"])

    def test_smart_manual_budget_caps_depth_using_measured_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 500000.0
        player._manual_budget = True
        player.movetime = 450
        depth, budget_ms, ev = player._smart_pick(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 16)
        self.assertEqual(budget_ms, 450)
        self.assertIn("budget-fit450->16", ev["why"])

    def test_fast_machine_keeps_tactical_depth(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 100000000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)
        self.assertNotIn("nps-cap", ev["why"])

    def test_user_ceiling_clamps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 16)
        self.assertEqual(depth, 16)
        self.assertIn("user-ceiling", ev["why"])

    def test_low_clock_caps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)
        fast = self._player("auto_depth_fast", 25)
        fast._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = fast._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)

    def test_previous_cap_hit_deepens(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_adaptive_reason = "deadlock-safety-cap"
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 12)

    def test_profile_uses_picked_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("auto_depth", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 10)
        self.assertEqual(profile["max_depth"], 10)
        self.assertIsNotNone(profile["auto_depth"])
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)

    def test_fixed_mode_has_no_auto_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("adaptive", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 25)
        self.assertIsNone(profile["auto_depth"])


if __name__ == "__main__":
    unittest.main()
ayer._screen_candidate_identity_confident(
            board, frame, diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted:highlight-tint-tolerance")

    def test_identity_still_rejects_hard_color_mismatch(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 2})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 5,
            "hard_classified": 20, "hard_mismatches": 1}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_still_rejects_weak_templates(self):
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 2.0, "occupied_p90": 5.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(False, {
            "available": True, "classified": 27, "mismatches": 2,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 8, "repaired": None},
            occupancy=dict(occ))
        self.assertFalse(ok)
        self.assertEqual(ev["reason"], "identity-proof-too-weak")

    def test_identity_keeps_perfect_weak_zero(self):
        # weak=0 — идеал, а не «нет данных»: не должен превращаться в 99.
        player = self._player()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        occ = {"diff": 0, "count_delta": 0, "jaccard": 1.0,
               "flipped": False, "threshold": 9.0}
        player._template_board_fit = Mock(return_value={
            "occupied_mean": 1.0, "occupied_p90": 2.0,
            "identity_disagreements": 0, "color_disagreements": 0})
        player._candidate_color_identity_ok = Mock(return_value=(True, {
            "available": True, "classified": 27, "mismatches": 0,
            "hard_classified": 20, "hard_mismatches": 0}))
        ok, ev = player._screen_candidate_identity_confident(
            board, object(), diag={"weak": 0, "repaired": None},
            occupancy=dict(occ))
        self.assertTrue(ok)
        self.assertEqual(ev["reason"], "accepted")

    def test_hint_sync_guard_skips_rebuild(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer.run)
        self.assertIn("hint mode: no clicks", src)


class SideDetectionTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.side_mode = "auto"
        player.side = "auto"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player._auto_side_locked = False
        player.log = lambda *a, **k: None
        player.sampler = SimpleNamespace(flipped=False)
        return player

    def test_template_color_distribution_overrides_brightness_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.95}))
        table = {}
        for file_index in range(4):
            table[chess.square(file_index, 7)] = {
                "P": 1.0, "p": 8.0, "empty": 9.0}
            table[chess.square(file_index, 0)] = {
                "p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("white", {"confidence": 0.99}))
        frame = object()
        side = player._auto_side_from_live_screen(frame)
        self.assertEqual(side, "black")
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)
        player._auto_side_luminance_fallback.assert_not_called()

    def test_rank_and_luminance_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        player._template_distance_table = Mock(return_value=None)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(player.side, "auto")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_flipped_start_position_abstains_when_rank_disagrees_with_pixels(self):
        player = self._player()
        player.geom = BoardGeometry(0, 0, 800)
        frame = np.full((800, 800, 3), 130, dtype=np.uint8)
        for square, piece in chess.Board().piece_map().items():
            x, y = player.geom.center(square, True)
            color = 245 if piece.color else 15
            frame[y - 32:y + 32, x - 32:x + 32] = color
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32, "confidence": 0.85}))
        player._template_distance_table = Mock(return_value=None)
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertFalse(player._auto_side_locked)
        self.assertEqual(
            player._auto_side_evidence["luminance"]["method"],
            "luminance64")
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_ambiguous_template_and_rank_conflict_does_not_lock_side(self):
        player = self._player()
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 24, "confidence": 0.8}))
        table = {}
        for square, piece in (
                (chess.A8, "P"), (chess.B1, "P"), (chess.C4, "P"),
                (chess.D1, "p"), (chess.E8, "p"), (chess.F5, "p")):
            row = {"P": 8.0, "p": 8.0, "empty": 9.0}
            row[piece] = 1.0
            table[square] = row
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(return_value=(
            "black", {"confidence": 0.9}))
        self.assertIsNone(player._auto_side_from_live_screen(object()))
        self.assertFalse(player._auto_side_locked)
        self.assertTrue(player._auto_side_evidence["conflict"])

    def test_side_wait_does_not_lock_from_rank_brightness_retry(self):
        class StopAfterWait:
            def __init__(self):
                self.stopped = False

            def is_set(self):
                return self.stopped

            def wait(self, _delay):
                self.stopped = True
                return True

        player = self._player()
        player.stop_event = StopAfterWait()
        player._new_game_match_armed = False
        player._new_game_button_clicked_event = threading.Event()
        frame = object()
        player._capture = Mock(return_value=frame)
        player._auto_side_from_live_screen = Mock(return_value=None)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        self.assertFalse(player._resolve_auto_side_or_wait())
        player._auto_side_from_live_screen.assert_called_once_with(frame)
        player._auto_side_rank_brightness.assert_not_called()
        self.assertFalse(player._auto_side_locked)

    def test_startup_sanity_reuses_verified_side_resolver(self):
        player = self._player()
        player.geom = object()
        frame = object()
        player._capture = Mock(return_value=frame)

        def resolve_side(_frame, force=False):
            self.assertTrue(force)
            player.side = "black"
            player.flipped = True
            player._auto_side_locked = True
            return "black"

        player._auto_side_from_live_screen = Mock(side_effect=resolve_side)
        player._auto_side_rank_brightness = Mock(return_value=(
            "white", {"active_cells": 32}))
        player.turn_ownership = Mock(return_value={})
        self.assertFalse(player._startup_side_turn_sanity())
        self.assertEqual(player.side, "black")
        self.assertTrue(player.flipped)
        player._auto_side_from_live_screen.assert_called_once_with(
            frame, force=True)
        player._auto_side_rank_brightness.assert_not_called()

    def test_checkpoint_cannot_resolve_ambiguous_live_side(self):
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(return_value=(
            True, True, {"diff": 2, "count_delta": 0, "jaccard": 0.94}))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        side = player._auto_side_from_live_screen(object())

        self.assertIsNone(side)
        player._match_board_by_occupancy.assert_not_called()
        player._load_resume_checkpoint.assert_not_called()
        self.assertEqual(player.side, "auto")
        self.assertFalse(player._auto_side_locked)

    def test_checkpoint_side_ignored_for_foreign_game(self):
        import time as _time
        player = self._player()
        saved = chess.Board()
        player._load_resume_checkpoint = Mock(
            return_value=({"side": "black"}, saved, {}, {}, None))
        player._match_board_by_occupancy = Mock(
            return_value=(False, False, None))
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        player._template_distance_table = Mock(return_value={})
        player._auto_side_luminance_fallback = Mock(return_value=(None, {}))
        with patch("screen_autoplay.time.monotonic",
                    return_value=_time.monotonic() + 100.0):
            side = player._auto_side_from_live_screen(object())
        self.assertIsNone(side)
        self.assertEqual(player.side, "auto")

    def test_away_luminance_decides_sparse_endgame(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = SimpleNamespace(left=0, top=0, size=320)
        frame = np.full((320, 320, 3), 100, dtype=np.uint8)
        # Верхние 3 ряда: белые фигуры (яркие пятна); низ пуст.
        for r in range(3):
            for c in range(8):
                y0, x0 = r * 40 + 10, c * 40 + 10
                frame[y0:y0 + 20, x0:x0 + 20] = 220
        side, ev = player._auto_side_luminance_fallback(frame)
        self.assertEqual(side, "black")
        self.assertTrue(ev.get("away_side"))
        self.assertGreaterEqual(ev.get("top_cells", 0), 5)
        self.assertLessEqual(ev.get("bottom_cells", 99), 2)

    def test_away_decision_abstains_on_template_contradiction(self):
        player = self._player()
        frame = object()
        player._auto_side_rank_brightness = Mock(return_value=(None, {}))
        table = {}
        for sq in (chess.A1, chess.B1, chess.C1, chess.D1):
            table[sq] = {"P": 1.0, "p": 8.0, "empty": 9.0}
        for sq in (chess.E1, chess.F1, chess.G1):
            table[sq] = {"p": 1.0, "P": 8.0, "empty": 9.0}
        player._template_distance_table = Mock(return_value=table)
        player._auto_side_luminance_fallback = Mock(
            return_value=("black", {"away_side": True}))
        side = player._auto_side_from_live_screen(frame)
        self.assertIsNone(side)
        self.assertTrue(
            getattr(player, "_auto_side_evidence", {}).get("away_abstained"))

    def test_side_wait_visible_in_terminal_early(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:12.198] [+0002.085s] [#000036] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=3.3s "
               "evidence={}")
        self.assertIn("Определяю вашу сторону",
                      launcher._terminal_message(msg))

    def test_side_wait_suggests_manual_side_when_stuck(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:47:32.045] [+0021.932s] [#000048] [SYNC_POSITION] "
               "[auto-side] determining bottom player color from LIVE "
               "SCREEN; no clicks until side is proven elapsed=21.5s "
               "evidence={}")
        self.assertIn("ручной стороной",
                      launcher._terminal_message(msg))


class HintOverlayCoordinateTests(unittest.TestCase):
    def test_square_centers_follow_board_orientation(self):
        board = [100, 100, 900, 900]
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=False),
            ((250.0, 150.0), (350.0, 350.0)))
        self.assertEqual(
            Overlay._square_center("b8c6", board, flipped=True),
            ((750.0, 850.0), (650.0, 650.0)))

    def test_draw_centers_marker_and_arrow_from_uci_on_flipped_board(self):
        class Canvas:
            def __init__(self):
                self.ovals = []
                self.polygons = []

            def delete(self, _tag):
                return None

            def create_oval(self, *coords, **_kwargs):
                self.ovals.append(coords)

            def create_line(self, *_args, **_kwargs):
                return None

            def create_polygon(self, *coords, **_kwargs):
                self.polygons.append(coords)

            def create_text(self, *_args, **_kwargs):
                return None

            def winfo_width(self):
                return 1000

            def winfo_height(self):
                return 1000

        overlay = Overlay.__new__(Overlay)
        overlay.canvas = Canvas()
        overlay.root = SimpleNamespace(
            winfo_screenwidth=lambda: 1000,
            winfo_screenheight=lambda: 1000)
        overlay._draw({
            "uci": "b8c6",
            "from": [150, 150],
            "to": [250, 250],
            "board": [100, 100, 900, 900],
            "flipped": True,
            "screen": [1000, 1000],
            "width": 12,
        })
        marker = overlay.canvas.ovals[1]
        self.assertEqual(((marker[0] + marker[2]) / 2,
                          (marker[1] + marker[3]) / 2), (750.0, 850.0))
        self.assertEqual(overlay.canvas.polygons[-1][:2], (650.0, 650.0))

    def test_mouse_coordinates_follow_black_bottom_orientation(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(100, 200, 800)
        player.side = "black"
        player.flipped = False
        player.sampler = SimpleNamespace(flipped=False)
        player._click_safe_inset = 0.0
        player.log = lambda *args, **kwargs: None
        player._validate_live_8x8_grid = lambda: True
        player._random_capture_point_in_square = lambda square: (
            player.geom.center(square, player.flipped))
        player._capture_to_input_xy = lambda x, y: (x, y)
        player._validate_random_input_point = lambda *args: True
        coords = player._move_coords(chess.Move.from_uci("e2e4"))
        self.assertEqual(coords, (450, 350, 450, 550))
        self.assertTrue(player.flipped)
        self.assertTrue(player.sampler.flipped)


class OccupancyMoveTests(unittest.TestCase):
    def _player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = "black"
        player.flipped = False
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._screen_state_proof = "test"
        player._screen_state_verified = False
        player._resume_source = ""
        player.log = lambda *a, **k: None
        player.move_count = 0
        player._screen_capture_seq = 0
        return player

    def _after_e5_set(self):
        b = chess.Board()
        b.push(chess.Move.from_uci("e2e4"))
        b.push(chess.Move.from_uci("e7e5"))
        return set(b.piece_map().keys())

    def test_unique_move_found_without_templates(self):
        player = self._player()
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNotNone(mv)
        self.assertEqual(mv.uci(), "e7e5")

    def test_noisy_pixels_abstain(self):
        # Лишний фантом (хойвер): точного совпадения нет — не выдумываем ход.
        player = self._player()
        occ = set(self._after_e5_set())
        occ.add(chess.E3)
        player._screen_occupancy_sets = Mock(
            return_value={False: (occ, {}, 9.0), True: (set(), {}, 9.0)})
        mv, ev = player._unique_occupancy_legal_move(object())
        self.assertIsNone(mv)
        self.assertEqual(ev.get("reason"), "no-exact-move")

    def test_fresh_proof_adopts_occupancy_move(self):
        player = self._player()
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        occ = self._after_e5_set()
        player._screen_occupancy_sets = Mock(
            return_value={False: (set(occ), {}, 9.0),
                          True: (set(), {}, 9.0)})
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._tracker_confirm_board = Mock()
        player._match_ply = Mock()
        player._publish_status = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof, "fresh-occupancy-move")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        self.assertEqual(
            player._match_ply.call_args[0][0].uci(), "e7e5")

    def test_forward_catchup_adopts_fast_game_start(self):
        # Трекер на стартовой, на экране уже 1.e4: forward catch-up
        # принимает отставание, а не вечный HINT-0001.
        player = self._player()
        player.board = chess.Board()
        player.flipped = False
        player.side = "white"
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 0
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=False)
        player.geom = None
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=False)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)

        def _adopt(board, frame, source, flipped=None, max_plies=5,
                   anchor_meta=None):
            mv = chess.Move.from_uci("e2e4")
            board.push(mv)
            player._last_move_uci = "e2e4"
            return True

        player._try_startup_legal_catchup_from_anchor = Mock(
            side_effect=_adopt)
        player._match_ply = Mock()
        player._publish_status = Mock()
        player._tracker_confirm_board = Mock()

        ok = player._fresh_board_from_screen()

        self.assertTrue(ok)
        self.assertEqual(
            player.board.board_fen(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
        self.assertEqual(player._screen_state_proof,
                         "fresh-forward-catchup")
        self.assertEqual(player.move_count, 1)
        player._match_ply.assert_called_once()
        called_move = player._match_ply.call_args[0][0]
        self.assertEqual(called_move.uci(), "e2e4")

    def _stable_hint_player(self, occ):
        player = self._player()
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.board.push(chess.Move.from_uci("e7e5"))
        player.board.push(chess.Move.from_uci("g1f3"))
        player.side = "black"
        player.flipped = True
        player.log = lambda *a, **k: None
        player.screen_fresh_each_turn = True
        player.strict_live_screen = True
        player.vision_backend = "builtin"
        player.move_count = 4
        player._screen_capture_seq = 0
        player.sampler = SimpleNamespace(flipped=True)
        player.geom = None
        player._tracker = SimpleNamespace(revision=2)
        player._capture = Mock(return_value=object())
        player._preferred_flipped_for_side = Mock(return_value=True)
        player._reconcile_tracker_from_screen = Mock(return_value=None)
        player._builtin_live_board = Mock(
            return_value=(None, None, {"reason": "x", "retries": []}))
        player._maybe_resolve_promotion_dialog = Mock(return_value=False)
        player._try_startup_legal_catchup_from_anchor = Mock(
            return_value=False)
        player._best_occupancy_score = Mock(return_value=dict(occ))
        return player

    def test_hint_tracked_fallback_on_stable_noisy_pixels(self):
        # Наш ход, пиксели близки (diff=2 — шум/подсветка), история сильная:
        # подсказка с tracked вместо вечного HINT-0001.
        player = self._stable_hint_player(
            {"diff": 2, "count_delta": 0, "jaccard": 0.94,
             "flipped": True, "threshold": 9.0})
        before = player.board.fen()
        ok = player._fresh_board_from_screen()
        self.assertTrue(ok)
        self.assertEqual(player.board.fen(), before)
        self.assertEqual(player._screen_state_proof, "fresh-hint-tracked")
        self.assertEqual(player.move_count, 4)

    def test_hint_tracked_fallback_refuses_diverged_pixels(self):
        # Пиксели сильно другие (diff=10): fallback молчит, ждём catch-up.
        player = self._stable_hint_player(
            {"diff": 10, "count_delta": 2, "jaccard": 0.70,
             "flipped": True, "threshold": 9.0})
        ok = player._fresh_board_from_screen()
        self.assertFalse(ok)
        self.assertNotEqual(player._screen_state_proof, "fresh-hint-tracked")


class ResignFlagTests(unittest.TestCase):
    def _player(self, side="black"):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.geom = BoardGeometry(50, 50, 320)
        player.board = chess.Board()
        player.board.push(chess.Move.from_uci("e2e4"))
        player.side = side
        player.flipped = side == "black"
        player.state = "WAIT_STABLE"
        player._series_game_index = 1
        player._screen_state_verified = True
        player._elo_recorded = False
        player._elo_pending = None
        player._manual_result_lock = threading.Lock()
        player._manual_result_event = threading.Event()
        player._manual_result_request = None
        player.stop_event = threading.Event()
        player.log = lambda *a, **k: None
        return player

    def _bar_frame(self, player, badge=True, yellow=False,
                   resigned_color="black"):
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        if badge:
            yy, xx = np.mgrid[0:400, 0:600]
            king = player.board.king(resigned_color == "white")
            flipped = player._preferred_flipped_for_side()
            king_x, king_y = player.geom.center(king, flipped)
            center_x = int(round(king_x + player.geom.square * 0.35))
            center_y = int(round(king_y - player.geom.square * 0.35))
            disk = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= 22 ** 2
            frame[disk] = (30, 30, 220)
            frame[max(0, center_y - 18):center_y - 2,
                  center_x:center_x + 12] = (255, 255, 255)
        if yellow:
            frame[60:110, 60:110] = (0, 220, 220)
        return frame

    def test_detector_finds_badge(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="black"))
        self.assertTrue(found)
        self.assertIn("bbox", ev)
        self.assertEqual(ev.get("resigned_color"), "black")
        self.assertGreaterEqual(ev.get("core_red", 0.0), 0.50)

    def test_detector_rejects_drawn_ring(self):
        # Нарисованное кольцо-аннотация: красное, круглое, с белым рядом,
        # но ПУСТАЯ середина — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        yy, xx = np.mgrid[0:400, 0:600]
        dist2 = (xx - 150) ** 2 + (yy - 100) ** 2
        ring = (dist2 <= 22 ** 2) & (dist2 > 14 ** 2)
        frame[ring] = (30, 30, 220)
        frame[82:100, 150:170] = (255, 255, 255)
        player = self._player(side="white")
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)
        self.assertEqual(ev.get("reason"), "no-badge")

    def test_detector_covers_board_area(self):
        player = self._player(side="white")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_maps_flag_with_flipped_board(self):
        player = self._player(side="black")
        found, ev = player._resign_flag_present(
            self._bar_frame(player, resigned_color="white"))
        self.assertTrue(found)
        self.assertEqual(ev.get("resigned_color"), "white")

    def test_detector_rejects_sparse_red_text(self):
        # Красные тонкие штрихи (часы/текст): некомпактно — не бейдж.
        frame = np.full((400, 600, 3), 40, dtype=np.uint8)
        for i in range(150):
            frame[60 + i:63 + i, 100 + i] = (30, 30, 220)
        player = self._player()
        found, ev = player._resign_flag_present(frame)
        self.assertFalse(found)

    def test_detector_ignores_plain_bar(self):
        player = self._player()
        found, ev = player._resign_flag_present(
            self._bar_frame(player, badge=False))
        self.assertFalse(found)

    def test_detector_ignores_yellow_highlight(self):
        player = self._player()
        found, _ev = player._resign_flag_present(
            self._bar_frame(player, badge=False, yellow=True))
        self.assertFalse(found)

    def test_probe_confirms_after_4_hits(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                    side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertEqual(player._elo_pending, "win")
            self.assertFalse(player._probe_opponent_resign_flag())

    def test_probe_ignores_empty_game(self):
        player = self._player()
        player.board = chess.Board()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock()
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_accepts_resignation_at_verified_start_position(self):
        player = self._player(side="white")
        player.board = chess.Board()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_accepts_resumed_position_without_move_history(self):
        player = self._player()
        progressed = chess.Board()
        progressed.push_uci("e2e4")
        player.board = chess.Board(progressed.fen())
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_runs_during_unverified_resync_with_progressed_board(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "win")

    def test_probe_skips_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_probe_latches_first_game_index_zero(self):
        player = self._player()
        player._series_game_index = 0
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "white"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9, 101.2]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
        self.assertEqual(player._resign_flag_present.call_count, 4)
        self.assertEqual(player._resign_flag_hits, 0)

    def test_probe_marks_loss_when_ai_king_is_flagged(self):
        player = self._player(side="black")
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(
            True, {"resigned_color": "black"}))
        with patch("screen_autoplay.time.monotonic",
                   side_effect=[100.0, 100.3, 100.6, 100.9]):
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertFalse(player._probe_opponent_resign_flag())
            self.assertTrue(player._probe_opponent_resign_flag())
        self.assertEqual(player._elo_pending, "loss")

    def test_probe_refuses_flag_without_owner(self):
        player = self._player()
        player._capture = Mock(return_value=object())
        player._resign_flag_present = Mock(return_value=(True, {}))
        self.assertFalse(player._probe_opponent_resign_flag())
        self.assertIsNone(player._elo_pending)

    def test_probe_skipped_outside_play_states(self):
        player = self._player()
        player.state = "SYNC_POSITION"
        player._capture = Mock()
        self.assertFalse(player._probe_opponent_resign_flag())
        player._capture.assert_not_called()

    def test_check_game_end_resignation(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=True)
        player._probe_external_result = Mock(return_value=None)
        player._resign_fired_color = "white"
        self.assertTrue(player._check_game_end())

    def test_check_game_end_no_false_positive(self):
        player = self._player()
        player._probe_opponent_resign_flag = Mock(return_value=False)
        self.assertFalse(player._check_game_end())

    def test_elo_win_mapping(self):
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "black"), "0-1")
        self.assertEqual(
            ScreenAutoPlayer._elo_pending_result("win", "white"), "1-0")

    def test_manual_win_is_accepted_during_unverified_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        self.assertTrue(player.request_manual_result("win"))
        self.assertEqual(player._consume_manual_result_request(), "win")
        self.assertEqual(player._elo_pending, "win")

    def test_manual_win_refuses_unverified_empty_resync(self):
        player = self._player()
        player.state = "RESYNC"
        player._screen_state_verified = False
        player.board = chess.Board()
        self.assertFalse(player.request_manual_result("win"))

    def test_resignation_finalization_submits_win_to_elo(self):
        player = self._player(side="white")
        player._elo_pending = "win"
        player._auto_new_game_enabled = False
        player._series_results = []
        player._terminal_board_roi = np.zeros((64, 64), dtype=np.uint8)
        player._disarm_new_game_match = Mock()
        player._set_state = Mock()
        player._ponder_stop_now = Mock()
        player._analyst_stop_async = Mock()
        player._elo_record_result = Mock(return_value=True)
        self.assertFalse(player._finish_and_maybe_continue())
        self.assertEqual(player._series_results, ["1-0"])
        player._elo_record_result.assert_called_once_with("1-0", "white")

    def test_terminal_shows_resign(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        msg = ("[23:59:59.000] [+0100.000s] [#000999] [WAIT_STABLE] "
               "[screen-auto] Соперник сдался (белый флаг) — "
               "ваша победа засчитана")
        self.assertIn("Соперник сдался",
                      launcher._terminal_message(msg))


class FakeVar:
    def __init__(self, value=None):
        self._value = value
        self.traces = []

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def trace_add(self, mode, callback):
        self.traces.append((mode, callback))
        return f"trace-{len(self.traces)}"


class FakeRoot:
    def __init__(self):
        self.after_calls = []
        self.cancelled = []

    def after(self, ms, callback):
        self.after_calls.append((ms, callback))
        return len(self.after_calls)

    def after_cancel(self, ident):
        self.cancelled.append(ident)


class LauncherSettingsTests(unittest.TestCase):
    def test_roundtrip_preserves_all_settings(self):
        from chess_ai_pro_launcher import (
            load_launcher_settings_dict, save_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            patch = {"side": "black", "depth": 25, "movetime": 3000,
                     "hint_depth": 1,
                     "click_mode": "drag", "analysis_mode": "fixed",
                     "scan": 0.1, "delay": 0.5, "total_limit": 9000,
                     "ollama_model": "qwen3:8b", "ollama_timeout": 20.0,
                     "ollama_weight": 0.3, "ollama_auto_pull": False,
                     "always_on_top": False, "auto_replay": False,
                     "performance": True, "model": "M"}
            self.assertTrue(save_launcher_settings_dict(patch, path))
            loaded = load_launcher_settings_dict(path)
            for key, value in patch.items():
                self.assertEqual(loaded[key], value)

    def test_invalid_values_clamped_to_defaults(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "side": "zzz", "click_mode": "nope", "depth": 999,
                "movetime": "abc", "analysis_mode": "maybe",
                "scan": -5, "ollama_weight": 99.0,
            }}), encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["side"], "auto")
            self.assertEqual(loaded["click_mode"], "auto")
            self.assertEqual(loaded["depth"], 50)
            self.assertEqual(loaded["movetime"], 2500)
            self.assertEqual(loaded["analysis_mode"], "adaptive")
            self.assertEqual(loaded["scan"], 0.001)
            self.assertEqual(loaded["ollama_weight"], 0.60)

    def test_missing_file_gives_depth_25_defaults(self):
        from chess_ai_pro_launcher import (
            LAUNCHER_SETTINGS_DEFAULTS, load_launcher_settings_dict)
        with TemporaryDirectory() as tmp:
            loaded = load_launcher_settings_dict(
                str(Path(tmp) / "absent.json"))
            self.assertEqual(loaded, LAUNCHER_SETTINGS_DEFAULTS)
            self.assertEqual(loaded["depth"], 25)
            self.assertEqual(loaded["hint_depth"], 12)

    def test_save_merges_without_touching_other_keys(self):
        from chess_ai_pro_launcher import save_launcher_settings_dict
        import json as _json
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(_json.dumps(
                {"realtime_profile": "60 Hz Stable", "other": 1}),
                encoding="utf-8")
            self.assertTrue(
                save_launcher_settings_dict({"depth": 25}, path))
            data = _json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(data["realtime_profile"], "60 Hz Stable")
            self.assertEqual(data["other"], 1)
            self.assertEqual(data["launcher"]["depth"], 25)

    def _launcher(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.model_var = FakeVar("")
        launcher.side_var = FakeVar("auto")
        launcher.click_mode_var = FakeVar("auto")
        launcher.depth_var = FakeVar(10)
        launcher.hint_depth_var = FakeVar(1)
        launcher.depth_lo_var = FakeVar(10)
        launcher.depth_hi_var = FakeVar(20)
        launcher.manual_budget_var = FakeVar(False)
        launcher.movetime_var = FakeVar(2500)
        launcher.total_limit_var = FakeVar(0)
        launcher.analysis_mode_var = FakeVar("adaptive")
        launcher.unlimited_analysis_var = FakeVar(True)
        launcher.scan_var = FakeVar(0.05)
        launcher.delay_var = FakeVar(0.0)
        launcher.ollama_model_var = FakeVar("")
        launcher.ollama_timeout_var = FakeVar(18.0)
        launcher.ollama_weight_var = FakeVar(0.20)
        launcher.ollama_auto_pull_var = FakeVar(True)
        launcher.always_on_top_var = FakeVar(True)
        launcher.auto_replay_var = FakeVar(True)
        launcher.performance_var = FakeVar(False)
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        launcher._model_specs = {}
        launcher.root = FakeRoot()
        return launcher

    def test_collect_and_load_roundtrip(self):
        launcher = self._launcher()
        launcher.side_var.set("black")
        launcher.depth_var.set(25)
        launcher.hint_depth_var.set(1)
        collected = launcher._collect_launcher_settings()
        self.assertEqual(collected["side"], "black")
        self.assertEqual(collected["depth"], 25)
        self.assertEqual(collected["hint_depth"], 1)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            from chess_ai_pro_launcher import save_launcher_settings_dict
            save_launcher_settings_dict(collected, path)
            launcher2 = self._launcher()
            self.assertTrue(launcher2._load_launcher_settings(path))
            self.assertEqual(launcher2.side_var.get(), "black")
            self.assertEqual(launcher2.depth_var.get(), 25)
            self.assertEqual(launcher2.hint_depth_var.get(), 1)

    def test_watch_attaches_traces_and_debounces_save(self):
        launcher = self._launcher()
        launcher._watch_setting_vars()
        self.assertTrue(all(len(var.traces) >= 1 for var in (
            launcher.side_var, launcher.depth_var, launcher.hint_depth_var,
            launcher.model_var)))
        launcher._schedule_settings_save()
        launcher._schedule_settings_save()
        self.assertEqual(len(launcher.root.cancelled), 1)
        self.assertEqual(len(launcher.root.after_calls), 2)

    def test_hint_command_uses_separate_depth_one_and_short_budget(self):
        launcher = self._launcher()
        launcher.hint_depth_var.set(1)
        launcher._selected_model_spec = lambda: {
            "kind": "nnue", "path": str(Path(__file__).resolve())}
        launcher._numeric_args = lambda: (
            25, 2500, 0.05, 0.0, 0, True, "adaptive", 1, 10, True)
        launcher._tk_handle = lambda: None

        command = launcher._hint_command()

        self.assertEqual(command[command.index("--depth") + 1], "1")
        self.assertEqual(command[command.index("--movetime") + 1], "1000")
        self.assertEqual(command[command.index("--analysis-mode") + 1],
                         "fixed")
        self.assertNotIn("--unlimited-analysis", command)
        self.assertNotIn("--depth-hi", command)
        self.assertEqual(command[command.index("--think-max-s") + 1], "1.25")
        self.assertEqual(command[command.index("--ollama-mode") + 1], "off")
        self.assertNotIn("--manual-budget", command)

    def test_realtime_status_suffix_follows_profile(self):
        launcher = self._launcher()
        launcher.side_var = FakeVar("auto")
        launcher.realtime_profile_var = FakeVar("165 Hz Ultra")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("165", suffix)
        self.assertIn("900", suffix)
        launcher.realtime_profile_var = FakeVar("60 Hz Stable")
        suffix = launcher._realtime_status_suffix()
        self.assertIn("60", suffix)
        self.assertNotIn("165", suffix)

    def test_auto_depth_numeric_args(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth")
        launcher.movetime_var.set(2500)
        launcher.total_limit_var.set(9000)
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth"),
                         "AUTO-DEPTH")

    def test_removed_auto_depth_fast_alias_normalizes_to_auto_depth(self):
        launcher = self._launcher()
        launcher.analysis_mode_var.set("auto_depth_fast")
        depth, movetime, scan, delay, total_limit, unlimited, mode = \
            launcher._numeric_args()[:7]
        self.assertEqual(mode, "auto_depth")
        self.assertTrue(unlimited)
        self.assertEqual(total_limit, 0)
        self.assertEqual(launcher._analysis_mode_label("auto_depth_fast"),
                         "AUTO-DEPTH")

    def test_auto_depth_persists(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth", "depth": 32}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "auto_depth")
            self.assertEqual(loaded["depth"], 32)

    def test_removed_auto_depth_fast_preference_falls_back_to_adaptive(self):
        from chess_ai_pro_launcher import load_launcher_settings_dict
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "preferences.json")
            Path(path).write_text(json.dumps({"launcher": {
                "analysis_mode": "auto_depth_fast", "depth": 25}}),
                encoding="utf-8")
            loaded = load_launcher_settings_dict(path)
            self.assertEqual(loaded["analysis_mode"], "adaptive")


class ThinkBudgetTests(unittest.TestCase):
    def _player(self, depth, think_max_s):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = depth
        player.think_max_s = think_max_s
        return player

    def test_depth_25_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(25, 3.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertEqual(profile["max_depth"], 25)
        self.assertEqual(profile["requested_depth"], 25)
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_depth_10_obeys_unknown_clock_cap(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        with patch.dict(_os.environ, env, clear=True):
            profile = self._player(10, 9.0)._stockfish_adaptive_profile(
                chess.Board())
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)
        self.assertAlmostEqual(profile["min_search_s"], 1.0)

    def test_convergence_honours_min_search_floor(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._stockfish_adaptive_play)
        self.assertIn("min_search_s", src)

    def test_fast_lane_instant_only_for_forced(self):
        import inspect
        import screen_autoplay as sa
        src = inspect.getsource(sa.ScreenAutoPlayer._make_stockfish_move)
        self.assertIn("_instant_ok", src)
        self.assertIn('startswith("fast-mate")', src.replace("'", '"'))


class AutoDepthModeTests(unittest.TestCase):
    def _player(self, mode="auto_depth", depth=25):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.analysis_mode = mode
        player.depth = depth
        player.think_max_s = 3.0
        return player

    def test_convergence_modes(self):
        self.assertTrue(self._player("adaptive")._uses_adaptive_convergence())
        self.assertTrue(self._player("auto_depth")._uses_adaptive_convergence())
        self.assertFalse(
            self._player("auto_depth_fast")._uses_adaptive_convergence())
        self.assertFalse(self._player("fixed")._uses_adaptive_convergence())

    def test_removed_fast_alias_uses_current_user_range(self):
        self.assertEqual(
            self._player("auto_depth")._auto_depth_range(), (10, 20, 10))
        self.assertEqual(
            self._player("auto_depth_fast")._auto_depth_range(), (10, 20, 10))

    def test_removed_fast_alias_keeps_base_depth(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_raise_depth_within_current_range(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_low_material_keeps_user_minimum(self):
        player = self._player("auto_depth_fast", 25)
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.10)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_quiet_startpos_gets_base(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)

    def test_tactics_deepen(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_thin_endgame_shallows(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 8, 0, 0, 0, 5, False, 50)
        self.assertEqual(depth, 10)

    def test_opponent_strength_does_not_override_user_range(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 10)
        player._opponent_strength = Mock(return_value=0.20)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)

    def test_murky_score_deepens_decisive_converts(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_turn_score_cp = 30
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 20)
        player._last_turn_score_cp = 500
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 18)

    def test_slow_machine_caps_by_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._opponent_strength = Mock(return_value=0.80)
        player._search_nps_ema = 200000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 17)
        self.assertIn("nps-cap", ev["why"])

    def test_smart_manual_budget_caps_depth_using_measured_nps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 500000.0
        player._manual_budget = True
        player.movetime = 450
        depth, budget_ms, ev = player._smart_pick(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 16)
        self.assertEqual(budget_ms, 450)
        self.assertIn("budget-fit450->16", ev["why"])

    def test_fast_machine_keeps_tactical_depth(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._search_nps_ema = 100000000.0
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 19)
        self.assertNotIn("nps-cap", ev["why"])

    def test_user_ceiling_clamps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 16)
        self.assertEqual(depth, 16)
        self.assertIn("user-ceiling", ev["why"])

    def test_low_clock_caps(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = player._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)
        fast = self._player("auto_depth_fast", 25)
        fast._own_clock_seconds = Mock(return_value=10.0)
        depth, ev = fast._auto_pick_depth(
            None, [1] * 40, 5, 3, 0, 24, True, 50)
        self.assertEqual(depth, 14)

    def test_previous_cap_hit_deepens(self):
        player = self._player()
        player._own_clock_seconds = Mock(return_value=None)
        player._last_adaptive_reason = "deadlock-safety-cap"
        depth, ev = player._auto_pick_depth(
            None, [1] * 20, 0, 0, 0, 32, False, 50)
        self.assertEqual(depth, 12)

    def test_profile_uses_picked_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("auto_depth", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 10)
        self.assertEqual(profile["max_depth"], 10)
        self.assertIsNotNone(profile["auto_depth"])
        self.assertAlmostEqual(profile["hard_cap_s"], 1.0)

    def test_fixed_mode_has_no_auto_depth(self):
        import os as _os
        env = {k: v for k, v in _os.environ.items()
               if k not in ("CHESS_ADAPTIVE_HARD_CAP_S", "CHESS_MIN_SEARCH_S")}
        player = self._player("adaptive", 25)
        player._own_clock_seconds = Mock(return_value=None)
        with patch.dict(_os.environ, env, clear=True):
            profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["requested_depth"], 25)
        self.assertIsNone(profile["auto_depth"])




class HintManualForceRepairTests(unittest.TestCase):
    def test_force_repair_ipc_request_is_queued_and_proof_gated(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.hint_mode = True
        player._hint_sync_poll_due = 0.0
        request = {
            "request": "force_repair",
            "request_id": "a" * 32,
            "requested_at": time.time(),
        }
        player._consume_hint_turn_sync_request = Mock(return_value=request)
        player._publish_hint_sync_result = Mock()
        player.request_force_repair = Mock(return_value=True)
        player.log = Mock()
        broker = SimpleNamespace(request_full_frame=Mock())

        self.assertTrue(player._process_hint_turn_sync_request(broker))
        broker.request_full_frame.assert_called_once_with()
        player.request_force_repair.assert_called_once_with("launcher-button")
        statuses = [call.args[1] for call in player._publish_hint_sync_result.call_args_list]
        self.assertEqual(statuses, ["checking", "repair_queued"])

    def test_force_repair_completion_is_returned_over_hint_ipc(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        request = {"request": "force_repair", "request_id": "b" * 32}
        player._force_repair_ipc_request = request
        player._publish_hint_sync_result = Mock()

        self.assertTrue(player._publish_force_repair_ipc_result("repaired"))
        player._publish_hint_sync_result.assert_called_once_with(
            request, "repaired")
        self.assertIsNone(player._force_repair_ipc_request)

    def test_launcher_force_repair_uses_ipc_for_isolated_hint_process(self):
        launcher = ScreenAutoLauncher.__new__(ScreenAutoLauncher)
        launcher.player = None
        launcher._review_player = None
        launcher.status = SimpleNamespace(set=Mock())
        launcher._worker_log = Mock()
        launcher._hint_sync_pending = None
        launcher._hint_engine_alive = Mock(return_value=True)
        folder = TemporaryDirectory()
        request_path = Path(folder.name) / "force-repair.request"
        launcher._hint_process_environment = Mock(return_value=(
            Path(folder.name), Path(folder.name),
            {"CHESS_HINT_TURN_SYNC_FILE": str(request_path)},
        ))
        launcher._poll_hint_sync_result = Mock()

        try:
            self.assertTrue(launcher.force_repair())
            payload = hint_sync_ipc.read_message(request_path)
            self.assertEqual(payload["request"], "force_repair")
            self.assertRegex(payload["request_id"], r"^[0-9a-f]{32}$")
        finally:
            folder.cleanup()



class HintIpcPayloadPreservationTests(unittest.TestCase):
    def test_consumed_ipc_request_preserves_repair_kind_and_turn_flag(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = Mock()
        with TemporaryDirectory() as folder:
            request_path = Path(folder) / "manual-turn-sync.request"
            with patch.dict(os.environ, {
                    "CHESS_HINT_TURN_SYNC_FILE": str(request_path)}):
                request_path.write_text(json.dumps({
                    "request": "force_repair",
                    "requested_at": time.time(),
                    "request_id": "c" * 32,
                }), encoding="utf-8")
                consumed = player._consume_hint_turn_sync_request()
                self.assertEqual(consumed["request"], "force_repair")
                self.assertEqual(consumed["request_id"], "c" * 32)

                request_path.write_text(json.dumps({
                    "request": "sync_live_turn",
                    "requested_at": time.time(),
                    "request_id": "d" * 32,
                    "force_own_turn": True,
                }), encoding="utf-8")
                consumed = player._consume_hint_turn_sync_request()
                self.assertEqual(consumed["request"], "sync_live_turn")
                self.assertTrue(consumed["force_own_turn"])

if __name__ == "__main__":
    unittest.main()
