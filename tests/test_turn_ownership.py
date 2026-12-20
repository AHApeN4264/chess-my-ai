import unittest
from types import SimpleNamespace

import chess


def _fake_player(board, side="white", game_mode="AUTO_PLAY",
                 verified=True, flipped=False):
    return SimpleNamespace(
        board=board, side=side, flipped=flipped,
        game_mode=game_mode,
        _screen_state_verified=verified,
        _game_id="test", _match_generation=0, _series_game_index=1,
        tracker=None, _realtime_controller=None, synchronizer=None,
        _turn_owner=None, _last_position_source="SCREEN",
        _native_game_id="", _internal_game_id=None,
    )


def _own(player):
    import screen_autoplay as rt
    return rt.ScreenAutoPlayer.turn_ownership(player)


class TestTurnTable(unittest.TestCase):
    def _snap(self, fen, side, mode="AUTO_PLAY", verified=True):
        player = _fake_player(chess.Board(fen), side, mode, verified)
        return _own(player)

    def test_white_to_move_ai_white_auto_thinks(self):
        s = self._snap(chess.STARTING_FEN, "white")
        self.assertEqual(s["player_color"], "white")
        self.assertEqual(s["opponent_color"], "black")
        self.assertEqual(s["side_to_move"], "white")
        self.assertTrue(s["our_turn"])
        self.assertEqual(s["expect"], "THINK")

    def test_white_to_move_ai_black_waits(self):
        s = self._snap(chess.STARTING_FEN, "black")
        self.assertFalse(s["our_turn"])
        self.assertEqual(s["expect"], "WAIT_OPPONENT")

    def test_black_to_move_ai_white_waits(self):
        b = chess.Board()
        b.push_uci("e2e4")
        s = self._snap(b.fen(), "white")
        self.assertEqual(s["side_to_move"], "black")
        self.assertFalse(s["our_turn"])
        self.assertEqual(s["expect"], "WAIT_OPPONENT")

    def test_black_to_move_ai_black_thinks(self):
        b = chess.Board()
        b.push_uci("e2e4")
        s = self._snap(b.fen(), "black")
        self.assertTrue(s["our_turn"])
        self.assertEqual(s["expect"], "THINK")

    def test_midgame_position_no_startpos_assumption(self):
        fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        s = self._snap(fen, "white")
        self.assertTrue(s["our_turn"])
        self.assertEqual(s["expect"], "THINK")
        s2 = self._snap(fen, "black")
        self.assertFalse(s2["our_turn"])

    def test_stale_fen_does_not_change_turn(self):
        s = self._snap(chess.STARTING_FEN, "white")
        self.assertTrue(s["our_turn"])

    def test_game_over_never_our_turn(self):
        s = self._snap("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1",
                       "white")
        self.assertEqual(s["game_status"], "checkmate")
        self.assertFalse(s["our_turn"])
        self.assertEqual(s["expect"], "GAME_OVER")

    def test_claimable_fifty_move_draw_remains_playable_until_claimed(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 51"
        board = chess.Board(fen)
        self.assertTrue(board.can_claim_fifty_moves())
        self.assertFalse(board.is_game_over())

        player = _fake_player(board, "white")
        snap = _own(player)

        self.assertEqual(snap["game_status"], "live")
        self.assertTrue(snap["our_turn"])
        self.assertEqual(snap["expect"], "THINK")

    def test_claimable_threefold_repetition_remains_playable_until_claimed(self):
        board = chess.Board()
        cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
        for _ in range(2):
            for uci in cycle:
                board.push_uci(uci)
        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(board.is_game_over())

        snap = _own(_fake_player(board, "white"))

        self.assertEqual(snap["game_status"], "live")
        self.assertTrue(snap["our_turn"])
        self.assertEqual(snap["expect"], "THINK")

    def test_startup_does_not_wait_on_claimable_draw(self):
        from screen_autoplay import ScreenAutoPlayer

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = chess.Board()
        for _ in range(2):
            for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
                player.board.push_uci(uci)
        self.assertTrue(player.board.can_claim_threefold_repetition())
        self.assertFalse(player.board.is_game_over())
        player.side = "white"
        player.side_mode = "fixed"
        player.geom = None
        player.flipped = False
        player.sampler = None
        player.game_mode = "AUTO_PLAY"
        player._screen_state_verified = True
        player._last_position_source = "SCREEN"
        player.tracker = None
        player._realtime_controller = None
        player.synchronizer = None
        player._turn_owner = None
        messages = []
        player.log = messages.append

        self.assertTrue(ScreenAutoPlayer._startup_side_turn_sanity(player))
        self.assertTrue(any("ai_turn=True" in message for message in messages))

    def test_hint_mode_waits_user_on_our_turn(self):
        s = self._snap(chess.STARTING_FEN, "white", mode="HINT_ONLY")
        self.assertTrue(s["our_turn"])
        self.assertEqual(s["expect"], "WAIT_USER")

    def test_hint_mode_opponent_turn(self):
        b = chess.Board()
        b.push_uci("e2e4")
        s = self._snap(b.fen(), "white", mode="HINT_ONLY")
        self.assertEqual(s["expect"], "WAIT_OPPONENT")
        self.assertEqual(s["expected_state"], "WAIT_OPPONENT")

    def test_observe_only_never_thinks(self):
        s = self._snap(chess.STARTING_FEN, "white", mode="OBSERVE_ONLY")
        self.assertEqual(s["expect"], "WAIT_OPPONENT")

    def test_dry_run_thinks_without_input(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white", "TEST_DRY_RUN", True)
        self.assertFalse(rt.ScreenAutoPlayer.game_mode_allows_input(player))
        s = _own(player)
        self.assertEqual(s["expect"], "THINK")

    def test_orientation_reported(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white")
        player.flipped = True
        s = _own(player)
        self.assertEqual(s["board_orientation"], "flipped")

    def test_revision_and_game_id_present(self):
        s = self._snap(chess.STARTING_FEN, "white")
        self.assertIn("position_revision", s)
        self.assertIn("game_id", s)
        self.assertIn("position_source", s)
        self.assertIn("sync_status", s)

    def test_midgame_resume_is_not_reported_as_startpos(self):
        board = chess.Board()
        board.push_uci("e2e4")
        player = _fake_player(board, "black")
        player._last_position_source = "STARTPOS"
        player._resume_source = "live-midgame-snapshot"

        snapshot = _own(player)

        self.assertEqual(snapshot["position_source"], "SCREEN")

    def test_auto_after_hint_same_position(self):
        s1 = self._snap(chess.STARTING_FEN, "white", mode="HINT_ONLY")
        s2 = self._snap(chess.STARTING_FEN, "white", mode="AUTO_PLAY")
        self.assertEqual(s1["expect"], "WAIT_USER")
        self.assertEqual(s2["expect"], "THINK")

    def test_hint_after_auto_same_position(self):
        s1 = self._snap(chess.STARTING_FEN, "white", mode="AUTO_PLAY")
        s2 = self._snap(chess.STARTING_FEN, "white", mode="HINT_ONLY")
        self.assertEqual(s1["expect"], "THINK")
        self.assertEqual(s2["expect"], "WAIT_USER")


class TestGameModeMatrix(unittest.TestCase):
    def test_auto_play_clicks_allowed(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white", "AUTO_PLAY", True)
        player.game_mode = "AUTO_PLAY"
        self.assertTrue(rt.ScreenAutoPlayer.game_mode_allows_input(player))

    def test_hint_never_clicks(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white", "HINT_ONLY", True)
        self.assertFalse(rt.ScreenAutoPlayer.game_mode_allows_input(player))

    def test_observe_never_clicks(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white", "OBSERVE_ONLY", True)
        self.assertFalse(rt.ScreenAutoPlayer.game_mode_allows_input(player))

    def test_dry_run_never_clicks(self):
        import screen_autoplay as rt
        player = _fake_player(chess.Board(), "white", "TEST_DRY_RUN", True)
        self.assertFalse(rt.ScreenAutoPlayer.game_mode_allows_input(player))

    def test_hint_execute_is_dry_run(self):
        import types as _types
        import screen_autoplay as _rt
        from tests.test_input_recovery import live_controller, restore
        from tests.test_realtime_recovery_regressions import render
        board = chess.Board()
        setup = live_controller(board, lambda n: render(board),
                                chess.Move.from_uci("e2e4"))
        controller, player, clicks, drags, escs, events, saved, rt = setup
        player.game_mode = "HINT_ONLY"
        player.game_mode_allows_input = _types.MethodType(
            _rt.ScreenAutoPlayer.game_mode_allows_input, player)
        try:
            self.assertFalse(controller.execute())
            self.assertEqual(controller._last_execute_block, "dry-run")
            self.assertEqual(clicks, [])
            self.assertEqual(drags, [])
        finally:
            restore(saved, rt)


if __name__ == "__main__":
    unittest.main()
