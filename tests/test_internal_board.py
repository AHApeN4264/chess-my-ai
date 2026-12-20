import unittest
from types import SimpleNamespace

import chess


class TestBoardConsistencyMonitor(unittest.TestCase):
    def _mon(self):
        import screen_autoplay as rt
        return rt.BoardConsistencyMonitor()

    def test_match_allows_hints(self):
        mon = self._mon()
        fen = chess.STARTING_FEN
        self.assertEqual(mon.note(fen, fen, fen), "match")
        self.assertTrue(mon.allow_hints())

    def test_native_divergence_suppresses_hints(self):
        mon = self._mon()
        b = chess.Board()
        b.push_uci("e2e4")
        self.assertEqual(mon.note(chess.STARTING_FEN, chess.STARTING_FEN,
                                 b.fen()),
                         "diverged")
        self.assertFalse(mon.allow_hints())
        self.assertEqual(mon.note(b.fen(), b.fen(), b.fen()), "match")
        self.assertTrue(mon.allow_hints())

    def test_screen_ahead_does_not_suppress(self):
        mon = self._mon()
        b = chess.Board()
        b.push_uci("e2e4")
        self.assertEqual(mon.note(chess.STARTING_FEN, b.fen(), None),
                         "screen-ahead")
        self.assertTrue(mon.allow_hints())

    def test_unresolved_hint_position_waits_without_repeating_search(self):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player.board = chess.Board()
        player.hint_mode = True
        player._consistency_monitor = rt.BoardConsistencyMonitor()
        changed = player.board.copy(stack=False)
        changed.push_uci("e2e4")
        player._consistency_monitor.note(player.board.fen(), changed.fen(),
                                         changed.fen())
        events = []
        player.log = events.append
        self.assertTrue(player._hint_consistency_blocks_search())
        self.assertTrue(player._hint_consistency_blocks_search())
        self.assertEqual(len(events), 1)
        player._consistency_monitor.note(changed.fen(), changed.fen(), None)
        player.board = changed
        self.assertFalse(player._hint_consistency_blocks_search())


class TestInternalBoardGameId(unittest.TestCase):
    def test_ensure_aligned_keeps_game_id(self):
        from screen_autoplay import InternalBoardManager
        mgr = InternalBoardManager()
        self.assertTrue(mgr.reset("game:7:0:1", None, "startup", 0.5))
        probe = chess.Board()
        probe.push_uci("e2e4")
        self.assertTrue(mgr.ensure_aligned(probe, "game:7:0:1"))
        self.assertEqual(mgr.game_id, "game:7:0:1")
        self.assertEqual(mgr.revision, 1)
        snap = mgr.snapshot()
        self.assertEqual(snap["game_id"], "game:7:0:1")
        self.assertIn("at", snap)
        self.assertGreater(snap["at"], 0)

    def test_new_game_id_resets(self):
        from screen_autoplay import InternalBoardManager
        mgr = InternalBoardManager()
        mgr.reset("game:7:0:1", None, "startup", 0.5)
        probe = chess.Board()
        probe.push_uci("e2e4")
        mgr.ensure_aligned(probe, "game:7:0:1")
        fresh = chess.Board()
        self.assertTrue(mgr.ensure_aligned(fresh, "game:7:0:2"))
        self.assertEqual(mgr.game_id, "game:7:0:2")
        self.assertEqual(mgr.revision, 0)

    def test_snapshot_pgn_roundtrip(self):
        from screen_autoplay import InternalBoardManager
        mgr = InternalBoardManager()
        mgr.reset("g", None, "t", 0.9)
        for uci in ("e2e4", "e7e5", "g1f3"):
            probe = mgr.board.copy(stack=False)
            probe.push_uci(uci)
            self.assertTrue(mgr.ensure_aligned(probe, "g"))
        pgn = mgr.to_pgn()
        self.assertIn("e4", pgn)
        self.assertIn("e5", pgn)
        self.assertIn("Nf3", pgn)


class TestCheckpointHistoryReplay(unittest.TestCase):
    def _player(self):
        import screen_autoplay as rt
        return rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)

    def test_valid_stack_replayed(self):
        player = self._player()
        meta = {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "move_stack": ["e2e4"]}
        board, certain = player._replay_checkpoint_history(meta)
        self.assertTrue(certain)
        self.assertIsNotNone(board)
        self.assertEqual(len(board.move_stack), 1)
        self.assertEqual(board.fen(), meta["fen"])

    def test_corrupt_stack_flagged_not_fabricated(self):
        player = self._player()
        meta = {"fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "move_stack": ["e2e5"]}
        board, certain = player._replay_checkpoint_history(meta)
        self.assertFalse(certain)
        self.assertIsNone(board)

    def test_missing_stack_returns_none(self):
        player = self._player()
        board, certain = player._replay_checkpoint_history({"fen": chess.STARTING_FEN})
        self.assertFalse(certain)
        self.assertIsNone(board)


class TestGatherBoardDiff(unittest.TestCase):
    def test_real_vs_internal_diff(self):
        import chess_ai_pro_launcher as launcher
        base = chess.Board()
        after = base.copy(stack=False)
        after.push_uci("e2e4")
        from screen_autoplay import InternalBoardManager
        mgr = InternalBoardManager()
        mgr.reset("game:t:0:1", None, "t", 0.9)
        fake_player = SimpleNamespace(
            internal_board=mgr, board=after,
            _native_adapter_obj=SimpleNamespace(
                _last={"fen": after.fen(), "revision": 1, "at": 0.0}))
        fake_self = SimpleNamespace(player=fake_player)
        data = launcher.ScreenAutoLauncher._gather_board_data(fake_self)
        self.assertEqual(data["real_source"], "NATIVE")
        self.assertTrue(set(data["diff"]) >= {chess.parse_square("e2"),
                                              chess.parse_square("e4")})
        self.assertTrue(data["cause"])

    def test_no_player_disconnected(self):
        import chess_ai_pro_launcher as launcher
        fake_self = SimpleNamespace(player=None)
        data = launcher.ScreenAutoLauncher._gather_board_data(fake_self)
        self.assertEqual(data["internal_fen"], "")
        self.assertEqual(data["diff"], [])


if __name__ == "__main__":
    unittest.main()
