import json
import os
import threading
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import chess


def _hint_player():
    import screen_autoplay as rt
    player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
    player.game_mode = "HINT_ONLY"
    player.hint_mode = True
    player.dry_click = True
    player.state = "GAME_OVER"
    player.board = chess.Board("8/8/8/8/8/1k6/8/4K2R w K - 0 1")
    player._gameover_proven = True
    player._gameover_proven_at = __import__("time").monotonic()
    player._gameover_proven_fen = player.board.fen()
    player._match_generation = 3
    player._auto_new_game_enabled = True
    player._new_game_button_seen_event = threading.Event()
    player._new_game_button_clicked_event = threading.Event()
    player._new_game_button_watch_lock = threading.RLock()
    player._new_game_match_armed = True
    player._new_game_button_click_attempts = 0
    player._new_game_click_owner = None
    player.stop_event = threading.Event()
    player.log = lambda *a: None
    return player


class TestHintReadonly(unittest.TestCase):
    def test_search_preview_is_legal_marked_and_does_not_arm_move(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player.hint_mode = True
        player.board = chess.Board()
        player._board_lock = threading.RLock()
        player._consistency_monitor = None
        player._capture = lambda: object()
        player._own_source_side_guard = Mock(return_value=(True, {}))
        player.geom = SimpleNamespace(square=56)
        player._hint_square_xy = lambda square: (float(square), float(square))
        player._input_board_box = lambda: (10, 20, 470, 480)
        player.log = lambda message: None
        move = chess.Move.from_uci("e2e4")
        info = {"depth": 4, "pv": [move, chess.Move.from_uci("e7e5")]}
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "hint.json"
            player._hint_path = lambda: path
            player._atomic_replace = lambda source, target: os.replace(
                source, target)
            self.assertTrue(player._hint_publish_search_preview(
                player.board.copy(stack=True), move, info, 42.0))
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["uci"], "e2e4")
        self.assertEqual(payload["source"], "engine-preview")
        self.assertTrue(payload["provisional"])
        self.assertEqual(payload["depth"], 4)
        self.assertEqual(payload["search_elapsed_ms"], 42.0)
        self.assertIsNone(payload["ponder_uci"])
        self.assertEqual(payload["pv_uci"], ["e2e4"])
        self.assertEqual(payload["pv_pts"], [])
        self.assertEqual(player.board.fen(), chess.Board().fen())
        self.assertIsNone(getattr(player, "_hint_pending", None))

    def test_search_preview_rejects_stale_or_illegal_position(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player.hint_mode = True
        player.board = chess.Board()
        player._consistency_monitor = None
        player._hint_square_xy = lambda square: (float(square), float(square))
        move = chess.Move.from_uci("e2e4")
        player.board.push(move)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "hint.json"
            player._hint_path = lambda: path
            self.assertFalse(player._hint_publish_search_preview(
                chess.Board(), move, {"depth": 4, "pv": [move]}, 12.0))
            self.assertFalse(path.exists())

    def test_adaptive_search_publishes_one_preview_before_final_move(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player.hint_mode = True
        player.stop_event = threading.Event()
        player._sf_game_token = object()
        player._pending_external_game_end = False
        player._new_game_button_clicked_event = threading.Event()
        logs = []
        player.log = lambda message: logs.append(str(message))
        player._coord_ctx = lambda *args: ""
        position = chess.Board()
        move = chess.Move.from_uci("e2e4")
        reply = chess.Move.from_uci("e7e5")
        profile = {"legal": len(list(position.legal_moves)),
                   "hard_cap_s": 1.0, "requested_depth": 10,
                   "stable_depths": 2, "score_tolerance_cp": 20,
                   "max_nodes": 100000, "max_depth": 5,
                   "complexity": 1, "pv_stable_plies": 2,
                   "min_depth": 4, "decisive_cp": 500}
        player._stockfish_adaptive_profile = lambda board: dict(profile)
        previews = []
        player._hint_publish_search_preview = lambda board, candidate, info, elapsed: previews.append(
            (candidate.uci(), int(info["depth"]))) or True

        class Analysis:
            def __iter__(self):
                return iter({"depth": depth, "pv": [move, reply], "nodes": depth}
                            for depth in range(1, 6))

            def stop(self):
                return None

            def wait(self):
                return SimpleNamespace(move=move, ponder=reply,
                                       info={"depth": 5, "pv": [move, reply]})

        player._sf_analysis = lambda *args, **kwargs: Analysis()
        result, info, reason = player._stockfish_adaptive_play(position)
        self.assertEqual(previews, [("e2e4", 4)], logs)
        self.assertEqual(result.move, move)
        self.assertEqual(info["depth"], 5)
        self.assertIn("quality-ceiling", reason)

    def test_search_preview_overlay_is_distinct_and_labeled(self):
        import hint_overlay as overlay_module
        overlay = object.__new__(overlay_module.Overlay)
        canvas = Mock()
        canvas.winfo_width.return_value = 1000
        canvas.winfo_height.return_value = 1000
        overlay.canvas = canvas
        overlay.root = SimpleNamespace(
            winfo_screenwidth=lambda: 1000,
            winfo_screenheight=lambda: 1000)
        overlay._draw({"from": [100, 100], "to": [300, 300],
                       "screen": [1000, 1000], "width": 8,
                       "uci": "e2e4", "score_cp": 0,
                       "provisional": True})
        labels = [call.kwargs["text"]
                  for call in canvas.create_text.call_args_list]
        colors = [call.kwargs.get("fill")
                  for call in canvas.create_line.call_args_list]
        self.assertTrue(any("анализ продолжается" in label
                            for label in labels))
        self.assertIn("#ffb020", colors)

    def test_new_game_denied_on_mate(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.board = chess.Board(
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")
        player._gameover_proven_fen = player.board.fen()
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "new-game-click"))

    def test_new_game_denied_on_stalemate(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        player._gameover_proven_fen = player.board.fen()
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "new-game-click"))

    def test_new_game_denied_on_draw(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.board = chess.Board("8/8/4k3/8/8/4K3/8/8 w - - 0 1")
        player._gameover_proven_fen = player.board.fen()
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "new-game-click"))

    def test_new_game_denied_midgame_button_visible(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.state = "WAIT_USER_MOVE"
        player.board = chess.Board()
        player._gameover_proven_fen = player.board.fen()
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "new-game-click"))

    def test_new_game_denied_on_time_and_resign(self):
        import screen_autoplay as rt
        for fen in ("8/8/8/8/8/1k6/8/4K2R w K - 0 1",
                    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1"):
            player = _hint_player()
            player.board = chess.Board(fen)
            player._gameover_proven_fen = player.board.fen()
            self.assertIsNone(rt.GameStateController.authorize_ui_action(
                player, "new-game-click"), fen)

    def test_move_click_denied_in_hint(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.state = "REALTIME_INPUT"
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "move-click", revision=5))

    def test_auto_allows_both_when_proven(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.game_mode = "AUTO_PLAY"
        player.board = chess.Board(
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")
        player._gameover_proven_fen = player.board.fen()
        token = rt.GameStateController.authorize_ui_action(
            player, "new-game-click")
        self.assertIsNotNone(token)
        self.assertEqual(token.get("mode"), "AUTO_PLAY")
        self.assertEqual(token.get("generation"), 3)

    def test_stale_generation_denied(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.game_mode = "AUTO_PLAY"
        player.board = chess.Board(
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")
        player._gameover_proven_fen = player.board.fen()
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "new-game-click", generation=2))

    def test_mode_switch_cancels_stale_tasks(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.game_mode = "AUTO_PLAY"
        player.pending = {"move": chess.Move.from_uci("e2e4"), "gen": 3,
                          "revision": 1, "fen": chess.STARTING_FEN,
                          "at_ns": 0}
        player._inputs_issued = {(1, "e2e4"): 2}
        player._new_game_button_clicked_event.set()
        player._new_game_match_armed = True
        disarmed = []
        player._native_adapter_obj = SimpleNamespace(
            disarm_opponent=lambda: disarmed.append(1) or True)
        gen_before = player._match_generation
        self.assertTrue(player.set_game_mode("HINT_ONLY"))
        self.assertEqual(player.game_mode, "HINT_ONLY")
        self.assertGreater(player._match_generation, gen_before)
        self.assertIsNone(player.pending)
        self.assertEqual(dict(player._inputs_issued), {})
        self.assertFalse(player._new_game_match_armed)
        self.assertFalse(player._new_game_button_clicked_event.is_set())
        self.assertFalse(player.allow_auto_new_game())
        self.assertEqual(disarmed, [1])
        self.assertIsNone(rt.GameStateController.authorize_ui_action(
            player, "move-click", revision=1, generation=gen_before))

    def test_watcher_gate_closed_in_hint(self):
        player = _hint_player()
        player.game_mode = "HINT_ONLY"
        player._auto_new_game_enabled = True
        self.assertFalse(player.allow_auto_new_game())
        player.game_mode = "AUTO_PLAY"
        self.assertTrue(player.allow_auto_new_game())

    def test_native_submit_blocked_in_hint(self):
        import screen_autoplay as rt
        from types import SimpleNamespace as _SN
        controller = rt.RealtimeController.__new__(rt.RealtimeController)
        posted = []

        class _FakeAdapter:
            def submit_move(self, uci, revision=None):
                posted.append((uci, revision))
                return {"fen": chess.STARTING_FEN}

        player = _SN(game_mode="HINT_ONLY", hint_mode=True, dry_click=True,
                     _native_adapter=lambda: _FakeAdapter())
        controller.player = player
        board = chess.Board()
        self.assertIsNone(controller._native_submit_move(
            chess.Move.from_uci("e2e4"), 1, board))
        self.assertEqual(posted, [])

    def test_game_over_message_and_resume(self):
        import screen_autoplay as rt
        player = _hint_player()
        player.game_mode = "HINT_ONLY"
        logged = []
        player.log = lambda m: logged.append(str(m))
        player._hint_clear = lambda paused=True: None
        player.stop_event.set()
        self.assertFalse(player._hint_wait_next_game())
        player.stop_event.clear()
        self.assertTrue(any("GAME OVER" in m for m in logged))


if __name__ == "__main__":
    unittest.main()
