import ast
import queue
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import chess

import screen_autoplay as rt
from screen_autoplay import ScreenAutoPlayer, TurnOwnershipController

SOURCE = Path(__file__).with_name("..").joinpath("../screen_autoplay.py")


def _player_shell(side="black", mode="HINT_ONLY"):
    p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
    p.side = side
    p.game_mode = mode
    p.board = chess.Board()
    p.flipped = True if side == "black" else False
    p.log = lambda m: None
    p._hint_session_state = None
    p._adopt_source = None
    p._last_position_source = ""
    p._native_adapter_obj = None
    p._native_adapter = lambda: None
    p._realtime_controller = None
    p._elo_recorded_keys = set()
    p._elo_analysis_queue = queue.Queue(maxsize=256)
    p._elo_ensure_worker = lambda: True
    p._elo_live_moves = {"analyzed": 0, "errors": 0, "pending": 0}
    p.latency = {}
    p.move_count = 0
    p._last_move_uci = None
    p._screen_state_verified = False
    p._screen_state_proof = None
    p._desync_streak = 0
    p._verify_attempts = 0
    p._game_id = "g1"
    p._series_game_index = 0
    p.sampler = None
    p._hint_pending = None
    p._hint_retire_arrow = lambda **_kwargs: True
    p._publish_status = lambda *a, **k: None
    p._consistency_monitor = None
    p.internal_board = None
    p._tracker = None
    p._diag_log = []
    p._diag_error = lambda *a: p._diag_log.append(a)
    return p


class TestBaselineContract(unittest.TestCase):
    def test_no_assert_in_opponent_wait(self):
        src = Path("screen_autoplay.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "ScreenAutoPlayer")
        fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "_wait_for_opponent_move")
        asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [])

    def test_baseline_available(self):
        self.assertFalse(ScreenAutoPlayer._baseline_available(None))
        self.assertFalse(ScreenAutoPlayer._baseline_available({}))
        self.assertFalse(ScreenAutoPlayer._baseline_available([]))
        self.assertTrue(ScreenAutoPlayer._baseline_available({"a": 1}))

    def test_ensure_baseline_no_sampler(self):
        p = _player_shell()
        p.baseline = None
        p._capture = lambda: (_ for _ in ()).throw(RuntimeError("no cam"))
        self.assertIsNone(p._ensure_live_baseline("test"))

    def test_wait_returns_none_not_raise(self):
        p = _player_shell()
        p.baseline = None
        p._capture = lambda: (_ for _ in ()).throw(RuntimeError("no cam"))
        states = []
        p._set_state = lambda s: states.append(s)
        self.assertIsNone(p._wait_for_opponent_move())
        self.assertTrue(states)


class TestHintMatchSequence(unittest.TestCase):
    def test_single_ply(self):
        base = chess.Board()
        live = set(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1").piece_map().keys())
        seq, ev = ScreenAutoPlayer._hint_match_sequence(base, live, max_plies=2)
        self.assertIsNotNone(seq)
        self.assertEqual([m.uci() for m in seq], ["e2e4"])

    def test_two_ply(self):
        base = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        b = base.copy(stack=False)
        b.push_uci("f7f5")
        b.push_uci("a2a4")
        live = set(b.piece_map().keys()) | {chess.G5, chess.H5}
        seq, ev = ScreenAutoPlayer._hint_match_sequence(base, live, max_plies=2)
        self.assertIsNotNone(seq)
        self.assertEqual([m.uci() for m in seq], ["f7f5", "a2a4"])
        self.assertEqual(ev.get("reason"), "matched-2ply")

    def test_ambiguous_returns_none(self):
        base = chess.Board()
        live = set(chess.Board().piece_map().keys()) | {chess.A3, chess.H6}
        seq, ev = ScreenAutoPlayer._hint_match_sequence(base, live, max_plies=1)
        self.assertIsNone(seq)

    def test_still_base_returns_none(self):
        base = chess.Board()
        live = set(base.piece_map().keys())
        seq, ev = ScreenAutoPlayer._hint_match_sequence(base, live, max_plies=2)
        self.assertIsNone(seq)
        self.assertEqual(ev.get("reason"), "still-base")


class TestHintReconstructedPosition(unittest.TestCase):
    def test_exact_reconstruction_selects_legal_successor(self):
        base = chess.Board()
        observed = base.copy(stack=False)
        observed.push_uci("g1f3")

        move, evidence = ScreenAutoPlayer._hint_match_reconstructed_position(
            base, observed)

        self.assertEqual(move, chess.Move.from_uci("g1f3"))
        self.assertEqual(evidence["reason"], "exact-reconstruction")

    def test_invalid_or_non_successor_reconstruction_is_rejected(self):
        base = chess.Board()
        invalid = chess.Board.empty()

        move, evidence = ScreenAutoPlayer._hint_match_reconstructed_position(
            base, invalid)

        self.assertIsNone(move)
        self.assertEqual(evidence["reason"], "invalid-reconstruction")


class TestActorForMover(unittest.TestCase):
    def test_hint_black(self):
        p = _player_shell(side="black", mode="HINT_ONLY")
        self.assertEqual(p._actor_for_mover("white"), "Opponent")
        self.assertEqual(p._actor_for_mover("black"), "user")

    def test_auto_white(self):
        p = _player_shell(side="white", mode="AUTO_PLAY")
        self.assertEqual(p._actor_for_mover("black"), "Opponent")
        self.assertEqual(p._actor_for_mover("white"), "ai:self")


class TestTurnOwnership(unittest.TestCase):
    def _ctl(self, side, turn_white, mode):
        ctl = TurnOwnershipController()
        b = chess.Board()
        b.turn = chess.WHITE if turn_white else chess.BLACK
        ctl.update(game_id="g", revision=1, board=b, player_color=side,
                   orientation="flipped", game_mode=mode,
                   position_source="SCREEN", sync_status="SYNCED")
        return ctl

    def test_hint_black_white_to_move(self):
        ctl = self._ctl("black", True, "HINT_ONLY")
        snap = ctl.snapshot()
        self.assertFalse(snap["our_turn"])
        self.assertEqual(snap["expect"], "WAIT_OPPONENT")
        self.assertEqual(snap["expected_state"], "WAIT_OPPONENT")

    def test_hint_black_our_turn(self):
        ctl = self._ctl("black", False, "HINT_ONLY")
        snap = ctl.snapshot()
        self.assertTrue(snap["our_turn"])
        self.assertEqual(snap["expect"], "WAIT_USER")
        self.assertEqual(snap["expected_state"], "WAIT_USER_MOVE")

    def test_auto_opponent_turn(self):
        ctl = self._ctl("white", False, "AUTO_PLAY")
        snap = ctl.snapshot()
        self.assertEqual(snap["expect"], "WAIT_OPPONENT")
        self.assertEqual(snap["expected_state"], "WAIT_OPPONENT")

    def test_game_over(self):
        ctl = TurnOwnershipController()
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        ctl.update(game_id="g", revision=5, board=b, player_color="white",
                   orientation="normal", game_mode="HINT_ONLY",
                   position_source="SCREEN", sync_status="SYNCED")
        snap = ctl.snapshot()
        self.assertEqual(snap["expect"], "GAME_OVER")
        self.assertEqual(snap["expected_state"], "GAME_OVER")


class TestAtomicSequence(unittest.TestCase):
    def test_illegal_is_atomic_waiting(self):
        p = _player_shell()
        calls = []
        p._finalize_hint_adoption = lambda *a: calls.append(a) or "moved"
        res = p._adopt_hint_sequence_moves(
            [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e2e3")],
            {}, None, "matched-2ply")
        self.assertEqual(res, "waiting")
        self.assertEqual(calls, [])
        self.assertEqual(p.board.fen(), chess.Board().fen())

    def test_legal_applies_both_with_actors(self):
        p = _player_shell(side="black", mode="HINT_ONLY")
        p.board = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        calls = []
        real_finalize = ScreenAutoPlayer._finalize_hint_adoption

        def fake_finalize(self, smv, u, pend, frame, actor, source_label, one_hit=False):
            calls.append((u, actor))
            self.board.push(smv)
            return "moved"

        p._finalize_hint_adoption = fake_finalize.__get__(p, ScreenAutoPlayer)
        res = p._adopt_hint_sequence_moves(
            [chess.Move.from_uci("f7f5"), chess.Move.from_uci("a2a4")],
            {}, None, "matched-2ply")
        _ = real_finalize
        self.assertEqual(res, "moved")
        self.assertEqual([c[0] for c in calls], ["f7f5", "a2a4"])
        self.assertEqual(calls[0][1], "user")
        self.assertEqual(calls[1][1], "Opponent")
        b = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        b.push_uci("f7f5")
        b.push_uci("a2a4")
        self.assertEqual(p.board.fen(), b.fen())


class TestFinalizeSyncsTracker(unittest.TestCase):
    def test_finalize_touches_realtime_tracker(self):
        p = _player_shell(side="black", mode="HINT_ONLY")
        p.board = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        p._board_roi_gray = lambda frame: None
        adopted = {}

        class FakeTracker:
            flipped = False

            def adopt(self, board, features):
                adopted["fen"] = board.fen()

        p._realtime_controller = SimpleNamespace(
            tracker=FakeTracker(), synchronizer=None,
            fresh=lambda timeout=0.3: SimpleNamespace(roi=object()))
        import numpy as _np

        class Feats:
            pass
        real_extract = rt.extract_roi
        rt.extract_roi = lambda roi, flipped: Feats()
        try:
            mv = chess.Move.from_uci("c7c5")
            res = p._finalize_hint_adoption(mv, "c7c5", {"fen": p.board.fen(), "uci": "e7e6"},
                                            None, "Opponent", "hint-user-move")
        finally:
            rt.extract_roi = real_extract
        self.assertEqual(res, "moved")
        b = chess.Board("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1")
        b.push_uci("c7c5")
        self.assertEqual(p.board.fen(), b.fen())
        self.assertEqual(adopted.get("fen"), b.fen())


class TestEloDedup(unittest.TestCase):
    def test_dedup_and_enqueue(self):
        p = _player_shell()
        self.assertTrue(p._elo_record_confirmed("g:0", 0, 0, chess.Board().fen(), "e2e4", "Opponent", "opening"))
        self.assertEqual(p._elo_analysis_queue.qsize(), 1)
        self.assertTrue(p._elo_record_confirmed("g:0", 0, 0, chess.Board().fen(), "e2e4", "Opponent", "opening"))
        self.assertEqual(p._elo_analysis_queue.qsize(), 1)
        self.assertTrue(p._elo_record_confirmed("g:0", 0, 2, chess.Board().fen(), "e7e5", "Opponent", "opening"))
        self.assertEqual(p._elo_analysis_queue.qsize(), 2)


class TestHintReadonly(unittest.TestCase):
    def test_authorizer_denies_hint(self):
        player = SimpleNamespace(game_mode="HINT_ONLY", state="WAIT_USER_MOVE",
                                 _match_generation=3, _gameover_proven=False,
                                 _realtime_controller=None, board=chess.Board())
        self.assertIsNone(rt.GameStateController.authorize_ui_action(player, "move-click", revision=1, generation=3))
        self.assertIsNone(rt.GameStateController.authorize_ui_action(player, "new-game-click", generation=3))

    def test_allow_auto_new_game_false_in_hint(self):
        p = _player_shell(mode="HINT_ONLY")
        p._auto_new_game_enabled = True
        self.assertFalse(p.allow_auto_new_game())

    def test_stale_generation_denied(self):
        player = SimpleNamespace(game_mode="AUTO_PLAY", state="GAME_OVER",
                                 _match_generation=5, _gameover_proven=True,
                                 _gameover_proven_at=time.monotonic(),
                                 _gameover_proven_fen=chess.Board().fen(),
                                 _realtime_controller=None, board=chess.Board())
        self.assertIsNone(rt.GameStateController.authorize_ui_action(player, "new-game-click", generation=4))


class TestRequestStopResets(unittest.TestCase):
    def test_stop_bumps_generation_and_clears(self):
        p = _player_shell()
        p.stop_event = threading.Event()
        p._match_generation = 7
        p._opponent_handoff = {"x": 1}
        p._pending_screen_sequence = {"moves": ["e2e4"]}
        p.baseline = {"x": 1}
        p._native_disarm_opponent = lambda: True
        p._analyst_shutdown = lambda: None
        p._hint_clear = lambda: None
        p._scanner_shutdown = lambda: None
        p.engine = SimpleNamespace(searcher=SimpleNamespace(stop=lambda: None))
        p.request_stop("test")
        self.assertEqual(p._match_generation, 8)
        self.assertIsNone(p._opponent_handoff)
        self.assertIsNone(p._pending_screen_sequence)
        self.assertIsNone(p.baseline)
        self.assertTrue(p.stop_event.is_set())


class TestHighlightCleanedOccupancy(unittest.TestCase):
    def test_small_occupancy_untouched(self):
        p = _player_shell()
        occ = set(chess.Board().piece_map().keys())
        out, used = p._highlight_cleaned_occupancy(None, occ)
        self.assertFalse(used)
        self.assertEqual(out, occ)

    def test_highlight_squares_without_piece_images_are_preserved(self):
        p = _player_shell()
        occ = set(chess.Board().piece_map().keys()) | {chess.H3, chess.H4}
        p._live_highlight_squares = lambda frame: ({chess.H3, chess.H4}, {"available": True})
        out, used = p._highlight_cleaned_occupancy(object(), occ)
        self.assertFalse(used)
        self.assertEqual(out, occ)

    def test_too_many_highlights_ignored(self):
        p = _player_shell()
        occ = set(chess.Board().piece_map().keys()) | {chess.H3, chess.H4}
        p._live_highlight_squares = lambda frame: (set(chess.SQUARES), {"available": True})
        out, used = p._highlight_cleaned_occupancy(object(), occ)
        self.assertFalse(used)


class TestInternalBoardPgn(unittest.TestCase):
    def test_pgn_after_push_sequence(self):
        from screen_autoplay import InternalBoardManager
        mgr = InternalBoardManager()
        for uci in ("e2e4", "e7e5", "g1f3"):
            mgr.on_push(chess.Move.from_uci(uci))
        pgn = mgr.to_pgn()
        self.assertIn("e4", pgn)
        self.assertEqual(mgr.revision, 3)
        self.assertEqual(mgr.history, ["e2e4", "e7e5", "g1f3"])


if __name__ == "__main__":
    unittest.main()
