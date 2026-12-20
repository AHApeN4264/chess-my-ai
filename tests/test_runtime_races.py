import io
import json
import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import numpy as np

from gui import web_server
from screen_autoplay import ScreenAutoPlayer


class RuntimeRaceRepairs(unittest.TestCase):
    def _device_switch_game(self, active=True):
        game = web_server.ChessGameState.__new__(web_server.ChessGameState)
        game.lock = threading.RLock()
        game.board = chess.Board()
        game.state_revision = 12
        game.white_model_path = game.black_model_path = "stockfish:bundled"
        game.engines = {"old": object()}
        game.engines_lock = threading.Lock()
        game._active_analysis_lock = threading.Lock()
        game._active_search_count = int(active)
        game._active_analysis_revision = game.state_revision if active else None
        game._active_analysis_event = threading.Event() if active else None
        game._device_analysis_events = (
            {game._active_analysis_event} if active else set())
        return game

    def test_device_switch_cancels_nnue_search_and_preserves_position(self):
        game = self._device_switch_game()
        cancel_event = game._active_analysis_event
        original_fen = game.board.fen()
        pool = SimpleNamespace(clear=Mock())
        manager = SimpleNamespace(
            lock=threading.Lock(), games={"default": game})
        finished = threading.Event()

        def finish_when_cancelled():
            self.assertTrue(cancel_event.wait(2))
            game._end_analysis(cancel_event)
            finished.set()

        worker = threading.Thread(target=finish_when_cancelled)
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                web_server, "GLOBAL_GAME_MANAGER", manager))
            stack.enter_context(patch.object(web_server, "ENGINE_POOL", pool))
            stack.enter_context(patch.object(
                web_server, "get_device_mode", return_value="cpu"))
            stack.enter_context(patch.object(
                web_server, "resolve_device", return_value="cuda"))
            stack.enter_context(patch.object(
                web_server, "set_device_mode",
                side_effect=lambda mode: {"mode": mode, "device": mode}))
            with web_server._NNUE_DEVICE_TRANSITION_LOCK:
                web_server._NNUE_DEVICE_TRANSITION.clear()
                web_server._NNUE_DEVICE_TRANSITION_PHASE = None
            worker.start()
            try:
                selected = web_server.switch_nnue_device(
                    "cuda", game_id="default", timeout_s=2)
            finally:
                worker.join(2)
                with web_server._NNUE_DEVICE_TRANSITION_LOCK:
                    web_server._NNUE_DEVICE_TRANSITION.clear()
                    web_server._NNUE_DEVICE_TRANSITION_PHASE = None

        self.assertEqual(selected["mode"], "cuda")
        self.assertTrue(finished.is_set())
        self.assertTrue(cancel_event.is_set())
        self.assertEqual(game.state_revision, 13)
        self.assertEqual(game.board.fen(), original_fen)
        self.assertEqual(game.engines, {})
        pool.clear.assert_called_once_with()

    def test_device_switch_timeout_keeps_old_backend_and_caches(self):
        game = self._device_switch_game()
        old_engine = game.engines["old"]
        pool = SimpleNamespace(clear=Mock())
        manager = SimpleNamespace(
            lock=threading.Lock(), games={"default": game})

        with ExitStack() as stack:
            stack.enter_context(patch.object(
                web_server, "GLOBAL_GAME_MANAGER", manager))
            stack.enter_context(patch.object(web_server, "ENGINE_POOL", pool))
            stack.enter_context(patch.object(
                web_server, "get_device_mode", return_value="cpu"))
            stack.enter_context(patch.object(
                web_server, "resolve_device", return_value="cuda"))
            set_mode = stack.enter_context(patch.object(
                web_server, "set_device_mode"))
            with web_server._NNUE_DEVICE_TRANSITION_LOCK:
                web_server._NNUE_DEVICE_TRANSITION.clear()
                web_server._NNUE_DEVICE_TRANSITION_PHASE = None
            try:
                with self.assertRaises(TimeoutError):
                    web_server.switch_nnue_device(
                        "cuda", game_id="default", timeout_s=0.02)
            finally:
                game._end_analysis(game._active_analysis_event)
                with web_server._NNUE_DEVICE_TRANSITION_LOCK:
                    web_server._NNUE_DEVICE_TRANSITION.clear()
                    web_server._NNUE_DEVICE_TRANSITION_PHASE = None

        set_mode.assert_not_called()
        pool.clear.assert_not_called()
        self.assertIs(game.engines["old"], old_engine)
        self.assertFalse(web_server._NNUE_DEVICE_TRANSITION.is_set())

    def delayed_browser_request(self, llm):
        started = threading.Event()
        release = threading.Event()
        move = chess.Move.from_uci("e2e4")

        def delayed_result(*args, **kwargs):
            started.set()
            if not release.wait(3):
                raise RuntimeError("review-search-timeout")
            return move

        game = web_server.ChessGameState.__new__(web_server.ChessGameState)
        game.lock = threading.RLock()
        game._active_analysis_lock = threading.Lock()
        game._active_analysis_event = None
        game._active_search_count = 0
        game._active_analysis_revision = None
        game._device_analysis_events = set()
        game.board = chess.Board()
        game.state_revision = 0
        game.white_model_path = game.black_model_path = "review-model"
        game.allow_fallback = False
        game.game_start_time = None
        game.move_history_san = []
        game._clock_consume_locked = lambda mover: True
        game._clock_restart_locked = lambda: None
        game._note_applied_actor = lambda *args: None
        game.to_dict = lambda **kwargs: {"fen": game.board.fen()}
        scheduler = web_server.OpponentTurnScheduler.__new__(web_server.OpponentTurnScheduler)
        scheduler._lock = threading.Lock()
        scheduler._armed = {}
        scheduler._tasks = {}
        scheduler._last_failure = {}
        scheduler.after_move = Mock(return_value=False)
        handler = web_server.ChessRequestHandler.__new__(web_server.ChessRequestHandler)
        payload = json.dumps({"game_id": "review"}).encode()
        handler.path = "/api/ai_move"
        handler.headers = {"Content-Length": str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        handler.get_game = lambda **kwargs: game
        handler._send_json = Mock()
        with ExitStack() as stack:
            stack.enter_context(patch.object(web_server, "GLOBAL_OPPONENT_SCHEDULER", scheduler))
            stack.enter_context(patch.object(web_server, "GLOBAL_GAME_MANAGER", SimpleNamespace(get_game=lambda gid: game)))
            stack.enter_context(patch.object(web_server, "model_display_name", return_value="review"))
            stack.enter_context(patch.object(web_server, "is_llm_identifier", return_value=llm))
            stack.enter_context(patch.object(web_server, "llm_key_from_identifier", return_value="review"))
            if llm:
                from engine import llm_evaluate
                evaluator = SimpleNamespace(pick_move=delayed_result, last_score_cp=10)
                stack.enter_context(patch.object(llm_evaluate, "LLMEvaluator", return_value=evaluator))
            else:
                from engine import v8_engine
                fake_engine_type = type("RaceEngine", (), {})
                engine = fake_engine_type()
                engine.search_lock = threading.Lock()
                engine.searcher = SimpleNamespace()
                engine.model_path = "review-model"
                game.get_engine = lambda path: engine

                def analyze(*args, **kwargs):
                    best = delayed_result()
                    return SimpleNamespace(best_move=best, score=10, pv=[best], veto_log=[], stalled=False)

                stack.enter_context(patch.object(v8_engine, "V8Engine", return_value=SimpleNamespace(analyze=analyze)))
                stack.enter_context(patch.object(
                    web_server, "resolve_search_limits",
                    return_value=SimpleNamespace(depth=5, movetime=100)))
                stack.enter_context(patch.object(web_server.stats_tracker, "record_move", return_value={}))
                stack.enter_context(patch.object(web_server, "SAFE_STOCKFISH_ONLY", False))
                stack.enter_context(patch.object(web_server, "UCIEngine", fake_engine_type))
            worker = threading.Thread(target=handler.do_POST)
            worker.start()
            try:
                self.assertTrue(started.wait(3))
                self.assertTrue(scheduler.arm("review", "black"))
            finally:
                release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(game.board.fen(), chess.STARTING_FEN)
            self.assertEqual(game.state_revision, 0)
            self.assertEqual(game.move_history_san, [])
            self.assertFalse(handler._send_json.call_args.args[0]["success"])

    def test_pending_llm_browser_move_is_rejected_after_scheduler_arm(self):
        self.delayed_browser_request(llm=True)

    def test_pending_normal_browser_move_is_rejected_after_scheduler_arm(self):
        self.delayed_browser_request(llm=False)

    def test_hint_accepts_new_board_started_during_postgame_flush(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        player.hint_mode = True
        player._auto_new_game_enabled = False
        player._series_results = []
        player._series_game_index = 1
        player._resume_source = "review"
        player.side = player.side_mode = "white"
        player.stop_event = threading.Event()
        player.geom = object()
        player.log = Mock()
        terminal = np.zeros((16, 16), dtype=np.uint8)
        next_board = np.full((16, 16), 100, dtype=np.uint8)
        current = [terminal]
        captures = []
        for name in ("_disarm_new_game_match", "_set_state", "_memory_persist", "_postmortem_enqueue",
                     "_match_finish", "_ponder_stop_now", "_analyst_stop_async", "_elo_record_result",
                     "_hint_clear", "_invalidate_roi", "_reset_runtime_for_next_game", "_position_summary",
                     "_clear_pre_match_button_signals", "_match_begin"):
            setattr(player, name, Mock())

        def flush(*args, **kwargs):
            current[0] = next_board
            return True

        def capture():
            captures.append(True)
            if len(captures) >= 6:
                player.stop_event.set()
            return current[0]

        player._elo_flush_game = flush
        player._capture = capture
        player._board_roi_gray = lambda frame: frame
        player._recover_board = Mock(return_value=True)
        player._faststart_realtime = Mock(return_value=True)
        player.turn_ownership = lambda: {"our_turn": True}
        self.assertTrue(player._finish_and_maybe_continue())
        self.assertFalse(player.stop_event.is_set())
        player._match_begin.assert_called_once()
        self.assertEqual(player._series_game_index, 2)
        self.assertEqual(player._series_results, ["1-0"])


if __name__ == "__main__":
    unittest.main()
