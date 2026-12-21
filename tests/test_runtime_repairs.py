import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess

import inner_elo
from screen_autoplay import PROFILES, RealtimeController, ScreenAutoPlayer


class SchedulerRepairs(unittest.TestCase):
    def player(self, side):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.side = side
        player.game_mode = "AUTO_PLAY"
        player.board = chess.Board()
        player.log = lambda message: None
        player._series_game_index = 1
        self.arms = []
        player._native_adapter_obj = SimpleNamespace(
            base_url="http://127.0.0.1:5000", game_id="test",
            arm_opponent=lambda color, **kw: self.arms.append(color) or True,
            opponent_status=lambda: {"success": True, "opponent_scheduler_armed": True,
                                     "armed_game_id": "test", "armed_color": "white"})
        return player

    def test_white_never_arms_itself_across_both_turns(self):
        player = self.player("white")
        self.assertTrue(player._native_arm_opponent())
        player.board.push_uci("e2e4")
        self.assertTrue(player._native_arm_opponent())
        player.board.push_uci("e7e5")
        self.assertTrue(player._native_arm_opponent())
        self.assertEqual(self.arms, ["black"])
        self.assertFalse(player._native_arm_opponent(color_override="white"))
        self.assertEqual(self.arms, ["black"])

    def test_black_scheduler_and_repair_keep_opponent_side(self):
        player = self.player("black")
        self.assertTrue(player._native_arm_opponent())
        player.board.push_uci("e2e4")
        self.assertTrue(player._verify_opponent_scheduler())
        self.assertEqual(self.arms, ["white"])

    def test_wrong_side_scheduler_is_repaired(self):
        player = self.player("white")
        self.assertTrue(player._verify_opponent_scheduler())
        self.assertEqual(self.arms, ["black"])

    def test_mouse_execution_cannot_submit_via_server(self):
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = self.player("white")
        controller.player._native_adapter_obj.submit_move = lambda *a, **kw: self.fail("API move")
        self.assertIsNone(controller._native_submit_move(chess.Move.from_uci("e2e4"), 1, chess.Board()))

    def test_hint_cannot_arm_a_side(self):
        player = self.player("white")
        player.game_mode = "HINT_ONLY"
        self.assertFalse(player._native_arm_opponent())
        self.assertEqual(self.arms, [])


class RatingRepairs(unittest.TestCase):
    def test_no_samples_has_low_confidence_and_wide_interval(self):
        estimate = inner_elo.estimate_opp_elo_full({"seen": 0, "moves": 0, "plies": 100})
        self.assertTrue(estimate["provisional"])
        self.assertLessEqual(estimate["confidence"], .15)
        self.assertGreater(estimate["hi"] - estimate["lo"], 900)
        self.assertEqual(estimate["breakdown"]["w_ponder"], 0)

    def test_unobserved_prediction_is_not_counted_as_failure(self):
        estimate = inner_elo.estimate_opp_elo_full({"seen": 25, "ponder_samples": 0,
                                                 "meaningful_moves": 25, "acpl": 25})
        self.assertEqual(estimate["breakdown"]["w_ponder"], 0)
        self.assertGreater(estimate["elo"], 1700)

    def test_lower_move_loss_improves_estimate(self):
        estimates = [inner_elo.estimate_opp_elo_full({"meaningful_moves": 30, "acpl": loss})["elo"]
                     for loss in (10, 40, 100, 250)]
        self.assertEqual(estimates, sorted(estimates, reverse=True))
        self.assertGreater(estimates[0] - estimates[-1], 700)

    def test_unknown_and_forced_moves_do_not_inflate_accuracy(self):
        result = inner_elo.summarize_moves([{"label": "unknown", "norm_loss": 0},
                                            {"forced": True, "norm_loss": 0},
                                            {"label": "mistake", "norm_loss": 200}])
        self.assertEqual(result["meaningful"], 1)
        self.assertEqual(result["acpl"], 200)

    def test_flush_waits_for_dequeued_active_task(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player._elo_analysis_queue = queue.Queue()
        player._elo_analysis_queue.put({"game_id": "g"})
        player._elo_analysis_queue.get()
        worker = threading.Thread(target=lambda: (time.sleep(.07), player._elo_analysis_queue.task_done()))
        worker.start()
        started = time.monotonic()
        self.assertTrue(player._elo_flush_game("g", timeout_s=.5))
        self.assertGreaterEqual(time.monotonic() - started, .07)
        worker.join()

    def test_result_identity_is_persisted_and_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rating.json"
            with patch.object(inner_elo, "_path", return_value=path), patch.object(inner_elo, "_append_ledger"):
                first = inner_elo.record_game_result_full(result="1-0", side="white", game_key="session:a")
                before = inner_elo.load_state()
                duplicate = inner_elo.record_game_result_full(result="1-0", side="white", game_key="session:a")
                self.assertTrue(first)
                self.assertEqual(duplicate, "")
                self.assertEqual(inner_elo.load_state(), before)
                self.assertTrue(inner_elo.record_game_result_full(result="1-0", side="white", game_key="session:b"))
                self.assertEqual(inner_elo.load_state()["games"], 2)

    def test_concurrent_duplicate_results_count_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rating.json"
            gate = threading.Barrier(4)
            results = []
            def record():
                gate.wait(timeout=3)
                results.append(inner_elo.record_game_result_full(result="1-0", side="white", game_key="same"))
            with patch.object(inner_elo, "_path", return_value=path), patch.object(inner_elo, "_append_ledger"):
                workers = [threading.Thread(target=record) for _ in range(4)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=3)
                    self.assertFalse(worker.is_alive())
                self.assertEqual(sum(bool(result) for result in results), 1)
                self.assertEqual(inner_elo.load_state()["games"], 1)

    def test_failed_rating_save_does_not_log_an_award(self):
        with patch.object(inner_elo, "load_state", side_effect=inner_elo._defaults), \
                patch.object(inner_elo, "_save", return_value=False), \
                patch.object(inner_elo, "_append_ledger") as ledger:
            self.assertEqual(inner_elo.record_game_result_full(result="1-0", side="white", game_key="failed"), "")
            ledger.assert_not_called()

    def test_adopted_terminal_session_cannot_be_rated_again(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._elo_session_started_terminal = True
        with patch.object(inner_elo, "record_game_result_full") as record:
            self.assertFalse(player._elo_record_result("1-0"))
            record.assert_not_called()

    def test_small_rating_gain_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            rating_path = Path(directory) / "rating.json"
            state = inner_elo._defaults()
            state.update(rating=2400.0, games=100)
            with patch.object(inner_elo, "_path", return_value=rating_path), patch.object(inner_elo, "_append_ledger"):
                inner_elo._save(state)
                line = inner_elo.record_game_result_full(result="1-0", side="white",
                                                        signals={"meaningful_moves": 30, "acpl": 100}, plies=60)
                self.assertIn("(+0.", line)


class LifecycleRepairs(unittest.TestCase):
    def test_profiles_apply_to_hint_capture(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.realtime_profile = "165 Hz Ultra"
        player.autoplay_profile = "realtime"
        player.scan_interval = .05
        player._broker = SimpleNamespace(realtime=False, target_capture_hz=30, use_dxcam=False)
        with patch.dict("os.environ", {"CHESS_CAPTURE_BACKEND": "dxgi"}):
            player._configure_capture_profile()
        self.assertTrue(player._broker.realtime)
        self.assertTrue(player._broker.use_dxcam)
        self.assertEqual(player._broker.target_capture_hz, 165)
        self.assertLess(player.opponent_poll_interval, .007)

    def test_hint_game_over_stays_alive_without_auto_repeat(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        player.hint_mode = True
        player._auto_new_game_enabled = False
        player._series_results = []
        player.side = "white"
        player.log = lambda message: None
        events = []
        for name in ("_disarm_new_game_match", "_set_state", "_memory_persist", "_postmortem_enqueue",
                     "_match_finish", "_ponder_stop_now", "_analyst_stop_async"):
            setattr(player, name, lambda *a, **kw: None)
        player._elo_flush_game = lambda *a, **kw: events.append("flushed")
        player._elo_record_result = lambda *a: events.append("rated")
        player._hint_wait_next_game = lambda: events.append("waiting") or True
        self.assertTrue(player._finish_and_maybe_continue())
        self.assertEqual(events, ["flushed", "rated", "waiting"])


class FastReplyRepairs(unittest.TestCase):
    def controller(self):
        from tests.test_realtime_autoplay import render
        from screen_autoplay import LegalRoiTracker, extract_roi
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = LegalRoiTracker(board, extract_roi(render(board)), (0, 0, 384, False))
        return controller, render, extract_roi

    def test_two_ply_reply_requires_unique_identity_and_fresh_votes(self):
        controller, render, extract_roi = self.controller()
        final = controller.tracker.board.copy(stack=True)
        final.push_uci("g1f3")
        final.push_uci("b8c6")
        features = extract_roi(render(final))
        state = {}
        move = chess.Move.from_uci("g1f3")
        self.assertIsNone(controller._fast_reply_step(features, move, state))
        result = controller._fast_reply_step(features, move, state)
        self.assertEqual(result[0], "fast-reply")
        self.assertEqual(controller._verified_fast_reply[1].move.uci(), "b8c6")
        self.assertEqual(controller.tracker.board.fullmove_number, 2)

    def test_unrelated_or_wrong_piece_cannot_prove_reply(self):
        controller, render, extract_roi = self.controller()
        final = controller.tracker.board.copy(stack=True)
        final.push_uci("g1f3")
        final.push_uci("b8c6")
        final.set_piece_at(chess.F3, chess.Piece(chess.BISHOP, chess.WHITE))
        features = extract_roi(render(final))
        for _ in range(3):
            self.assertIsNone(controller._fast_reply_step(features, chess.Move.from_uci("g1f3"), {}))


class TerminalRepairs(unittest.TestCase):
    def test_terminal_frame_delay_keeps_controller_alive(self):
        from unittest.mock import Mock
        stop = threading.Event()
        player = Mock()
        player.stop_event = stop
        player._consume_manual_result_request.return_value = None
        player.board.is_game_over.return_value = True
        checks = []
        def check_end():
            checks.append(True)
            return len(checks) == 3
        player._check_game_end.side_effect = check_end
        player._finish_and_maybe_continue.return_value = False
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = player
        controller.sanity_stop = threading.Event()
        controller.sanity_request = threading.Event()
        controller.initialize = Mock(return_value=True)
        controller._sanity_loop = Mock()
        controller._select_capture_backend = Mock(return_value=False)
        controller._stats_heartbeat = Mock()
        controller.apply_pending_profile = Mock()
        controller.profile = PROFILES['165 Hz Ultra']
        controller.input = Mock()
        controller.broker = Mock()
        controller.broker.display_refresh_hz.return_value = 165
        controller.save_report = Mock()
        controller._geometry_follow = Mock(return_value=False)
        self.assertEqual(controller.run(), 0)
        self.assertEqual(len(checks), 3)
        player._finish_and_maybe_continue.assert_called_once()
        controller._geometry_follow.assert_called_once()
        self.assertEqual(controller.broker.request_full_frame.call_count, 2)

    def test_geometry_follow_requires_two_distinct_fresh_full_frames(self):
        import numpy as np
        from unittest.mock import Mock
        from screen_autoplay import BoardGeometry
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(geom=BoardGeometry(20, 100, 384), log=Mock(),
                                            _ensure_control_window=Mock())
        controller.geometry = lambda: (controller.player.geom.left, controller.player.geom.top,
                                       controller.player.geom.size, False)
        controller._refresh_coordinates = Mock()
        controller.tracker = SimpleNamespace(geometry=(20, 100, 384, False), flipped=False,
                                             pending=object(), votes=1, last_pixels=object())
        frame = np.zeros((600, 600, 3), dtype=np.uint8)
        frames = [SimpleNamespace(capture_seq=seq, age=lambda: .01, frame=frame)
                  for seq in range(1, 13)]
        controller.broker = SimpleNamespace(request_full_frame=Mock(),
                                            wait_full_after=Mock(side_effect=frames))
        with patch('screen_autoplay.ScreenBoardDetector') as detector:
            detector.return_value.find.return_value = BoardGeometry(20, 58, 384)
            for _ in range(11):
                self.assertFalse(controller._geometry_follow())
            self.assertEqual(controller.geometry()[1], 100)
            self.assertTrue(controller._geometry_follow())
        self.assertEqual(controller.geometry()[1], 58)
        self.assertEqual(controller.tracker.geometry, (20, 100, 384, False))
        self.assertIsNone(controller.tracker.pending)
        self.assertTrue(controller._geometry_rebase_pending)

    def test_geometry_follow_scales_detector_limits_with_downsampled_frame(self):
        import numpy as np
        from unittest.mock import Mock
        from screen_autoplay import BoardGeometry
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(
            geom=BoardGeometry(118, 250, 600), log=Mock())
        controller.geometry = lambda: (
            controller.player.geom.left,
            controller.player.geom.top,
            controller.player.geom.size,
            False,
        )
        frame = np.zeros((1600, 2560, 4), dtype=np.uint8)
        frames = [SimpleNamespace(capture_seq=seq, age=lambda: 0.01, frame=frame)
                  for seq in range(1, 7)]
        controller.broker = SimpleNamespace(
            request_full_frame=Mock(),
            wait_full_after=Mock(side_effect=frames),
        )

        detectors = []
        with patch("screen_autoplay.ScreenBoardDetector") as detector:
            for _ in range(6):
                instance = SimpleNamespace(
                    min_size=260,
                    max_size=1600,
                    find=Mock(return_value=BoardGeometry(37, 78, 187)),
                )
                detectors.append(instance)
            detector.side_effect = detectors
            for _ in range(6):
                self.assertFalse(controller._geometry_follow())
            self.assertTrue(all(item.min_size == 81 for item in detectors))
            self.assertTrue(all(item.max_size == 500 for item in detectors))
        self.assertEqual(controller._geom_follow_status, "coordinates-unavailable")

    def test_geometry_follow_waits_after_latest_roi_frame(self):
        import numpy as np
        from unittest.mock import Mock
        from screen_autoplay import BoardGeometry
        controller = RealtimeController.__new__(RealtimeController)
        controller.player = SimpleNamespace(
            geom=BoardGeometry(118, 250, 600), log=Mock())
        controller.geometry = lambda: (
            controller.player.geom.left,
            controller.player.geom.top,
            controller.player.geom.size,
            False,
        )
        frame = np.zeros((600, 600, 3), dtype=np.uint8)
        frames = [SimpleNamespace(capture_seq=seq, age=lambda: 0.01, frame=frame)
                  for seq in range(19, 25)]
        controller.broker = SimpleNamespace(
            latest=Mock(return_value=SimpleNamespace(capture_seq=18)),
            request_full_frame=Mock(),
            wait_full_after=Mock(side_effect=frames),
        )

        with patch("screen_autoplay.ScreenBoardDetector") as detector:
            detector.return_value.find.return_value = BoardGeometry(118, 250, 600)
            for _ in range(6):
                self.assertFalse(controller._geometry_follow())

        self.assertEqual(
            [call.args[0] for call in controller.broker.wait_full_after.call_args_list],
            list(range(18, 24)),
        )
        self.assertEqual(controller._geom_follow_status, "stable")

    def test_draw_stability_timer_does_not_restart_on_each_probe(self):
        from unittest.mock import Mock
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        player._manual_result_lock = threading.Lock()
        player._manual_result_event = threading.Event()
        player._manual_result_request = None
        for move in ['g1f3', 'g8f6', 'f3g1', 'f6g8'] * 2:
            player.board.push_uci(move)
        player.log = Mock()
        player._gameover_screen_proof = Mock(return_value=True)
        player._probe_external_result = Mock(return_value=None)
        with patch('screen_autoplay.time.monotonic', side_effect=[10.0, 11.0, 13.1, 13.2]):
            self.assertFalse(player._check_game_end())
            self.assertFalse(player._check_game_end())
            self.assertTrue(player._check_game_end())
        self.assertEqual(player._draw_claim_since, 10.0)


class SiteRaceRepairs(unittest.TestCase):
    def test_browser_ai_request_cannot_move_when_scheduler_owns_reply(self):
        import io
        import json
        from unittest.mock import Mock
        from gui.web_server import ChessRequestHandler, GLOBAL_OPPONENT_SCHEDULER
        handler = ChessRequestHandler.__new__(ChessRequestHandler)
        payload = json.dumps({"game_id": "race"}).encode()
        handler.path = "/api/ai_move"
        handler.headers = {"Content-Length": str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        game = Mock()
        game.to_dict.return_value = {"turn": "white"}
        handler.get_game = Mock(return_value=game)
        handler._send_json = Mock()
        with patch.object(GLOBAL_OPPONENT_SCHEDULER, "status", return_value={"opponent_scheduler_armed": True}), patch.object(GLOBAL_OPPONENT_SCHEDULER, "after_move"):
            handler.do_POST()
        game.compute_ai_move.assert_not_called()
        response = handler._send_json.call_args.args[0]
        self.assertTrue(response["scheduled"])
        self.assertFalse(response["success"])


if __name__ == "__main__":
    unittest.main()


class ManualForceRepairContracts(unittest.TestCase):
    def test_force_repair_request_is_queued_without_clicking(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player._force_repair_event = threading.Event()
        player._force_repair_lock = threading.RLock()
        player.log = Mock()
        self.assertTrue(player.request_force_repair("test-button"))
        self.assertTrue(player._force_repair_event.is_set())
        player.log.assert_called_once()
        self.assertFalse(player._repair_must_wait_for_input_transaction(
            "WAIT_USER_MOVE"))
        self.assertTrue(player._repair_must_wait_for_input_transaction(
            "EXECUTE_MOVE"))

    def test_force_repair_waits_for_an_input_transaction(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player._force_repair_event = threading.Event()
        player._force_repair_lock = threading.RLock()
        player._force_repair_event.set()
        player.state = "EXECUTE_MOVE"
        player.log = Mock()
        self.assertFalse(player._process_force_repair_request())
        self.assertTrue(player._force_repair_event.is_set())

    def test_unproven_manual_repair_stays_in_safe_hold(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stop_event = threading.Event()
        player._force_repair_event = threading.Event()
        player._force_repair_lock = threading.RLock()
        player._force_repair_event.set()
        player._force_repair_reason = "fixture"
        player._force_repair_attempts = 0
        player.state = "WAIT_USER_MOVE"
        player.board = chess.Board()
        player._screen_state_verified = False
        player._screen_state_proof = "unverified"
        player._resync_or_halt = Mock(return_value=False)
        player._force_board_redetect = Mock(return_value=False)
        player._set_state = Mock()
        player._publish_status = Mock()
        player._mark_progress = Mock()
        player.log = Mock()
        self.assertTrue(player._process_force_repair_request())
        self.assertFalse(player._screen_state_verified)
        self.assertEqual(player._screen_state_proof, "manual-repair-unresolved")
        self.assertTrue(any(
            "REPAIR_FAILED" in call.args[0]
            for call in player.log.call_args_list
        ))
        player._resync_or_halt.assert_called_once_with("manual-force-repair")
