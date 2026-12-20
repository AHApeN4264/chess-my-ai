import unittest
from types import SimpleNamespace
from unittest.mock import patch

import chess

import native_adapter as na


START = chess.Board().fen()
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _state(fen=START, revision=0, last_move=None, moves=20):
    return {"fen": fen, "turn": "white" if chess.Board(fen).turn else "black",
            "last_move": last_move,
            "last_actor": "human" if last_move else None,
            "legal_moves": [m.uci() for m in chess.Board(fen).legal_moves],
            "move_history": [], "is_game_over": False, "winner": None,
            "timer": {"enabled": False, "white_ms": 0, "black_ms": 0,
                      "flagged": None},
            "revision": revision}


class TestNativeGameAdapter(unittest.TestCase):
    def _adapter(self, states, posts=None):
        adapter = na.NativeGameAdapter(base_url="http://127.0.0.1:9",
                                       game_id="default", timeout=0.5)
        queue = list(states)

        def fake_get(url, timeout):
            if queue:
                return dict(queue.pop(0))
            return _state()

        calls = []
        results = list(posts or [])

        def fake_post(url, payload, timeout):
            calls.append((url, dict(payload)))
            if results:
                return results.pop(0)
            return {"success": False}

        na_get, na_post = na._http_get_json, na._http_post_json
        na._http_get_json = fake_get
        na._http_post_json = fake_post
        self.addCleanup(setattr, na, "_http_get_json", na_get)
        self.addCleanup(setattr, na, "_http_post_json", na_post)
        return adapter, calls

    def test_fetch_valid_and_invalid(self):
        adapter, _ = self._adapter([_state()])
        st = adapter.fetch_state()
        self.assertEqual(st["fen"], START)
        self.assertEqual(st["revision"], 0)
        self.assertEqual(len(st["legal_moves"]), 20)
        adapter2, _ = self._adapter([{"fen": "not-a-fen"}])
        self.assertIsNone(adapter2.fetch_state())

    def test_fetch_carries_actor(self):
        adapter, _ = self._adapter([_state(AFTER_E4, 1, "e2e4")])
        st = adapter.fetch_state()
        self.assertEqual(st["last_move"], "e2e4")
        self.assertEqual(st["last_actor"], "human")

    def test_poll_event_legal_transition(self):
        adapter, _ = self._adapter([_state(START, 0),
                                    _state(AFTER_E4, 1, "e2e4")])
        self.assertIsNone(adapter.poll_event())
        ev = adapter.poll_event()
        self.assertIsNotNone(ev)
        self.assertEqual(ev["move_uci"], "e2e4")
        self.assertEqual(ev["revision_before"], 0)
        self.assertEqual(ev["revision_after"], 1)
        self.assertEqual(ev["fen_before"], START)
        self.assertEqual(ev["fen_after"], AFTER_E4)
        self.assertEqual(ev["player_color"], "white")
        self.assertEqual(ev["source"], "native")
        self.assertIn("event_id", ev)
        self.assertIn("timestamp", ev)

    def test_poll_event_redelivered_until_superseded(self):
        adapter, _ = self._adapter([_state(START, 0),
                                    _state(AFTER_E4, 1, "e2e4"),
                                    _state(AFTER_E4, 1, "e2e4")])
        adapter.poll_event()
        first = adapter.poll_event()
        second = adapter.poll_event()
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(first["event_id"], second["event_id"])

    def test_missed_two_moves_restored_in_order(self):
        import chess as _chess
        b0 = _chess.Board()
        b1 = b0.copy(stack=False)
        b1.push_uci("e2e4")
        b2 = b1.copy(stack=False)
        b2.push_uci("e7e5")
        s0 = _state(b0.fen(), 0)
        s2 = _state(b2.fen(), 2, "e7e5")
        s2["move_history"] = ["e4", "e5"]
        adapter, _ = self._adapter([s0, s2, s2, s2])
        self.assertIsNone(adapter.poll_event())
        first = adapter.poll_event()
        self.assertIsNotNone(first)
        self.assertEqual(first["move_uci"], "e2e4")
        self.assertEqual(first["revision_before"], 0)
        second = adapter.poll_event()
        self.assertIsNotNone(second)
        self.assertEqual(second["move_uci"], "e7e5")
        self.assertEqual(second["revision_before"], 1)
        self.assertEqual(second["revision_after"], 2)

    def test_poll_event_dedup_and_jump(self):
        adapter, _ = self._adapter([_state(START, 0),
                                    _state(AFTER_E4, 1, "e2e4"),
                                    _state(AFTER_E4, 1, "e2e4")])
        adapter.poll_event()
        first = adapter.poll_event()
        self.assertIsNotNone(first)
        adapter2, _ = self._adapter([_state(START, 0)])
        b = chess.Board(START)
        b.push_uci("e2e4")
        b.push_uci("e7e5")
        adapter2.fetch_state()
        na_get = na._http_get_json
        na._http_get_json = lambda url, timeout: _state(b.fen(), 2, "e7e5")
        try:
            self.assertIsNone(adapter2.poll_event())
        finally:
            na._http_get_json = na_get

    def test_submit_move_idempotent(self):
        ok = {"success": True, "state": _state(AFTER_E4, 1, "e2e4")}
        adapter, calls = self._adapter([_state(AFTER_E4, 1, "e2e4")],
                                       posts=[ok])
        st = adapter.submit_move("e2e4", revision=0)
        self.assertIsNotNone(st)
        self.assertEqual(st["fen"], AFTER_E4)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["move"], "e2e4")
        again = adapter.submit_move("e2e4", revision=0)
        self.assertIsNone(again)
        self.assertEqual(len(calls), 1)

    def test_submit_move_rejected(self):
        adapter, calls = self._adapter([],
                                       posts=[{"success": False,
                                               "error": "Illegal move"}])
        self.assertIsNone(adapter.submit_move("e2e9", revision=0))
        self.assertEqual(len(calls), 1)

    def test_set_game_resets(self):
        adapter, _ = self._adapter([_state()])
        adapter.fetch_state()
        adapter.set_game("game_2")
        self.assertEqual(adapter.game_id, "game_2")
        self.assertIsNone(adapter._last)

    def test_clocks_passthrough(self):
        st0 = _state()
        st0["timer"] = {"enabled": True, "white_ms": 60000,
                        "black_ms": 59000, "flagged": None}
        adapter, _ = self._adapter([st0])
        st = adapter.fetch_state()
        self.assertEqual(st["clocks"]["white_ms"], 60000)


class TestNativeHintWiring(unittest.TestCase):
    def test_ambiguous_native_binding_falls_back_to_screen(self):
        import os as _os
        from unittest.mock import patch
        from tests.test_fourth_pass import TestP0IdenticalFramesConfirm
        helper = TestP0IdenticalFramesConfirm()
        player = helper._player_for_hint(chess.Board())
        player._native_adapter_obj = None
        player._native_probe_at = 0.0
        player._native_games_on = lambda probe: ["default"]
        events = []
        player.log = events.append
        old_env = _os.environ.pop("CHESS_NATIVE_ADAPTER", None)

        class _FakeAdapter:
            def __init__(self, base_url, game_id, timeout):
                self.base_url = base_url
                self.game_id = game_id

            def fetch_state(self):
                return {"fen": START, "move_history": [],
                        "revision": 0, "server_revision": 0,
                        "session_token": self.base_url + self.game_id}

            def set_game(self, game_id):
                self.game_id = game_id

        try:
            with patch("native_adapter.NativeGameAdapter", _FakeAdapter):
                adapter = player._native_adapter()
            self.assertIsNone(adapter)
            self.assertIsNone(player._native_adapter_obj)
            self.assertTrue(any("HINT SCREEN-ONLY" in event
                                for event in events))
        finally:
            if old_env is not None:
                _os.environ["CHESS_NATIVE_ADAPTER"] = old_env

    def test_consistency_match_without_native_binding_allows_hint(self):
        import os as _os
        import time as _time
        from unittest.mock import patch
        from tests.test_fourth_pass import TestP0IdenticalFramesConfirm
        helper = TestP0IdenticalFramesConfirm()
        before = chess.Board()
        after = before.copy(stack=True)
        after.push_uci("e2e4")
        player = helper._player_for_hint(before)
        player.board = after
        player._native_adapter_obj = None
        player._native_probe_at = _time.monotonic()
        player.log = lambda *args, **kwargs: None

        class _InternalBoard:
            last_proven_fen = after.fen()

            def ensure_aligned(self, board, game_id, source, confidence):
                self.last_proven_fen = board.fen()
                return True

        player.internal_board = _InternalBoard()
        player._internal_game_id = lambda: "game:1"
        player._consistency_monitor = __import__(
            "screen_autoplay").BoardConsistencyMonitor()
        player._consistency_monitor.note(before.fen(), before.fen(),
                                         before.fen())
        old_env = _os.environ.pop("CHESS_NATIVE_ADAPTER", None)
        try:
            with patch("native_adapter.NativeGameAdapter"):
                player._consistency_note("hint-user-move")
            self.assertTrue(player._consistency_monitor.allow_hints())
        finally:
            if old_env is not None:
                _os.environ["CHESS_NATIVE_ADAPTER"] = old_env

    def test_hint_mode_ignores_native_events_and_stale_bindings(self):
        from unittest.mock import Mock
        import chess as _chess
        from tests.test_fourth_pass import TestP0IdenticalFramesConfirm
        helper = TestP0IdenticalFramesConfirm()
        base = _chess.Board()
        p = helper._player_for_hint(base)
        after = base.copy(stack=False)
        after.push_uci("e2e4")
        p.board = base
        p._native_adapter = Mock()
        p._native_adapter_obj = Mock()
        p._native_stash = {
            "fen_before": base.fen(), "move_uci": "e2e4",
            "player_color": "white"}
        monitor = __import__("screen_autoplay").BoardConsistencyMonitor()
        monitor.note(base.fen(), base.fen(), base.fen())
        monitor.note(base.fen(), base.fen(), after.fen())
        p._consistency_monitor = monitor

        class _InternalBoard:
            def __init__(self, initial_fen):
                self.last_proven_fen = initial_fen

            def ensure_aligned(self, board, game_id, source, confidence):
                self.last_proven_fen = board.fen()
                return True

        p.internal_board = _InternalBoard(after.fen())
        p._internal_game_id = lambda: "hint-game"
        p.log = lambda *args, **kwargs: None
        self.assertEqual(p._consistency_note("hint-user-move"), "match")
        self.assertTrue(monitor.allow_hints())
        self.assertIsNone(p._native_poll_move())
        self.assertIsNone(p._native_stash)
        p._native_adapter.assert_not_called()

    def test_native_disabled_by_default(self):
        import os as _os
        from tests.test_fourth_pass import TestP0IdenticalFramesConfirm
        import chess as _chess
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(_chess.Board())
        old_env = _os.environ.get("CHESS_NATIVE_ADAPTER")
        _os.environ["CHESS_NATIVE_ADAPTER"] = "0"
        try:
            if hasattr(p, "_native_adapter_obj"):
                try:
                    delattr(p, "_native_adapter_obj")
                except Exception:
                    pass
            self.assertIsNone(p._native_adapter())
            self.assertIsNone(p._native_poll_move())
        finally:
            try:
                if old_env is None:
                    del _os.environ["CHESS_NATIVE_ADAPTER"]
                else:
                    _os.environ["CHESS_NATIVE_ADAPTER"] = old_env
            except Exception:
                pass

    def test_native_adapter_is_disabled_without_explicit_mode(self):
        import os as _os
        from tests.test_fourth_pass import TestP0IdenticalFramesConfirm
        import chess as _chess
        helper = TestP0IdenticalFramesConfirm()
        p = helper._player_for_hint(_chess.Board())
        p.hint_mode = False
        old_env = _os.environ.get("CHESS_NATIVE_ADAPTER")
        _os.environ.pop("CHESS_NATIVE_ADAPTER", None)
        try:
            if hasattr(p, "_native_adapter_obj"):
                try:
                    delattr(p, "_native_adapter_obj")
                except Exception:
                    pass
            try:
                p._native_probe_at = 0.0
            except Exception:
                pass
            with patch.object(na, "NativeGameAdapter") as adapter:
                self.assertIsNone(p._native_adapter())
                adapter.assert_not_called()
        finally:
            try:
                if old_env is None:
                    _os.environ.pop("CHESS_NATIVE_ADAPTER", None)
                else:
                    _os.environ["CHESS_NATIVE_ADAPTER"] = old_env
            except Exception:
                pass


class TestStartupNativeRecovery(unittest.TestCase):
    def _position(self):
        sans = (
            "e4", "e5", "Nf3", "Nf6", "Nxe5", "Qe7", "d4", "d6",
            "Nf3", "Qxe4+", "Be2", "Bg4", "O-O", "Nbd7", "h3", "Bf5",
            "Bd3", "Qe6", "Re1", "Be4", "Ng5", "Bd5", "Nxe6", "fxe6",
            "Re3", "Ke7", "f3", "Ne8", "a3", "Ndf6", "h4", "Nh5",
            "Qe1", "Rg8",
        )
        board = chess.Board()
        for san in sans:
            board.push_san(san)
        return board, list(sans)

    def _player(self, board, live_occupied, identity_disagreements=0):
        import screen_autoplay as rt
        player = rt.ScreenAutoPlayer.__new__(rt.ScreenAutoPlayer)
        player.board = chess.Board()
        player.flipped = False
        player.sampler = SimpleNamespace(flipped=False)
        player.internal_board = None
        player.log = lambda message: None
        player._preferred_flipped_for_side = lambda: False
        player._screen_occupancy_sets = lambda frame: {
            False: (set(live_occupied), {}, 8.0)
        }
        player._template_board_fit = lambda board, frame=None: {
            "occupied_mean": 5.0,
            "occupied_p90": 9.0,
            "identity_disagreements": identity_disagreements,
            "color_disagreements": 0,
        }
        player._candidate_color_identity_ok = lambda board, frame, require_positive=False: (
            True, {"hard_classified": 8, "hard_mismatches": 0})
        player._native_games_on = lambda probe: (
            ["game_3"] if probe.base_url.endswith(":5001") else [])
        player._set_native_game_id = lambda game_id: setattr(
            player, "_native_game_id", str(game_id))
        return player

    def _fake_adapter(self, state, ports=(5001,)):
        class FakeAdapter:
            def __init__(self, base_url, game_id, timeout):
                self.base_url = base_url
                self.game_id = game_id

            def set_game(self, game_id):
                self.game_id = str(game_id)

            def fetch_state(self):
                port = int(self.base_url.rsplit(":", 1)[1])
                if self.game_id == "game_3" and port in ports:
                    return dict(state)
                return None

        return FakeAdapter

    def test_one_extra_occupancy_cell_uses_exact_visual_and_history_proof(self):
        board, sans = self._position()
        state = _state(board.fen(), revision=35)
        state["move_history"] = sans
        live_occupied = set(board.piece_map()) | {chess.F7}
        player = self._player(board, live_occupied)
        with patch.dict("os.environ", {"CHESS_NATIVE_ADAPTER": "1"}), \
                patch.object(na, "NativeGameAdapter",
                             self._fake_adapter(state)):
            self.assertTrue(player._startup_native_recovery("frame"))
        self.assertEqual(player.board.fen(), board.fen())
        self.assertEqual(len(player.board.move_stack), 34)
        self.assertIsNone(player.board.piece_at(chess.F7))
        self.assertEqual(player._native_game_id, "game_3")
        self.assertEqual(player._resume_source, "native-authoritative")

    def test_native_recovery_rejects_weak_identity(self):
        board, sans = self._position()
        state = _state(board.fen(), revision=35)
        state["move_history"] = sans
        live_occupied = set(board.piece_map()) | {chess.F7}
        player = self._player(board, live_occupied, identity_disagreements=1)
        with patch.dict("os.environ", {"CHESS_NATIVE_ADAPTER": "1"}), \
                patch.object(na, "NativeGameAdapter",
                             self._fake_adapter(state)):
            self.assertFalse(player._startup_native_recovery("frame"))
        self.assertEqual(player.board.fen(), chess.Board().fen())

    def test_native_recovery_rejects_ambiguous_screen_matches(self):
        board, sans = self._position()
        state = _state(board.fen(), revision=35)
        state["move_history"] = sans
        player = self._player(board, set(board.piece_map()))
        player._native_games_on = lambda probe: (
            ["game_3"] if probe.base_url.endswith((":5001", ":5002")) else [])
        with patch.dict("os.environ", {"CHESS_NATIVE_ADAPTER": "1"}), \
                patch.object(na, "NativeGameAdapter",
                             self._fake_adapter(state, ports=(5001, 5002))):
            self.assertFalse(player._startup_native_recovery("frame"))
        self.assertEqual(player.board.fen(), chess.Board().fen())


if __name__ == "__main__":
    unittest.main()
