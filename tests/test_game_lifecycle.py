import threading
import time
import unittest
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess
import chess.engine

from screen_autoplay import (
    DEFAULT_PROFILE,
    PROFILES,
    BoardGeometry,
    DeadlineSearch,
    FrameBroker,
    InternalBoardManager,
    LegalRoiTracker,
    RealtimeController,
    RealtimeProfile,
    ScreenAutoPlayer,
    ScreenState,
    TimeManager,
    extract_roi,
)
from tests.test_realtime_recovery_regressions import (
    GEOMETRY,
    make_controller,
    make_tracker,
    mock_player,
    render,
)


class StubAnalysis:
    def __init__(self, updates=None, result_move=None, explode=False):
        self._updates = list(updates or [])
        self._result_move = result_move
        self._explode = explode
        self.stopped = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        if self._explode:
            raise RuntimeError("engine-died")
        for update in self._updates:
            yield update

    def stop(self):
        self.stopped = True

    def wait(self):
        return SimpleNamespace(move=self._result_move)


class StubEngine:
    def __init__(self, analysis):
        self._analysis = analysis
        self.calls = 0
        self.limits = []

    def analysis(self, board, limit, info):
        self.calls += 1
        self.limits.append(limit)
        return self._analysis


def score_update(board, move_uci, depth, cp):
    move = chess.Move.from_uci(move_uci)
    return {"pv": [move], "depth": depth,
            "score": chess.engine.PovScore(chess.engine.Cp(cp), board.turn)}


FOOLS_MATE = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1"


class TestSearchTimebox(unittest.TestCase):
    def test_requested_depth_expands_budget_but_respects_clock_share(self):
        manager = TimeManager(PROFILES[DEFAULT_PROFILE])
        with patch.dict(os.environ, {
                "CHESS_CLOCK_SEARCH_CAP_UNAVAILABLE_S": "1.0"}):
            allowance, forced = manager.search_allowance_ms(
                0, requested_ms=9000)
            self.assertFalse(forced)
            self.assertEqual(allowance, 1000)
            allowance, forced = manager.search_allowance_ms(
                0, requested_ms=9000, override=True)
            self.assertFalse(forced)
            self.assertEqual(allowance, 1000)
        manager.remaining_ms = 11000
        allowance, forced = manager.search_allowance_ms(
            0, requested_ms=9000)
        self.assertFalse(forced)
        self.assertLessEqual(allowance, 525)

    def test_low_or_expired_clock_forces_fast_fallback_before_search(self):
        manager = TimeManager(PROFILES[DEFAULT_PROFILE])
        for remaining_ms in (0.0, 49.0, 100.0, 200.0):
            manager.remaining_ms = remaining_ms
            with self.subTest(remaining_ms=remaining_ms):
                allowance, forced = manager.search_allowance_ms(
                    0, requested_ms=9000)
                self.assertEqual(allowance, 0.0)
                self.assertTrue(forced)
        manager.remaining_ms = 300.0
        allowance, forced = manager.search_allowance_ms(
            0, requested_ms=9000)
        self.assertFalse(forced)
        self.assertLessEqual(allowance + 250.0, 300.0)

    def test_unknown_clock_deadline_caps_deadline_search_integration(self):
        profile = PROFILES[DEFAULT_PROFILE]
        manager = TimeManager(profile)
        self.assertFalse(manager.update_from_player(SimpleNamespace(
            _own_clock_seconds=lambda max_age_s: None)))
        with patch.dict(os.environ, {
                "CHESS_CLOCK_SEARCH_CAP_UNAVAILABLE_S": "1.0"}):
            allowance, forced = manager.search_allowance_ms(
                0, requested_ms=9000)
        self.assertFalse(forced)
        self.assertEqual(allowance, 1000.0)
        engine = StubEngine(StubAnalysis())
        search = DeadlineSearch(engine)
        board = chess.Board()
        stop = threading.Event()
        deadline_ns = time.perf_counter_ns() + int(
            (allowance + profile.verification_reserve_ms) * 1_000_000)
        move, _ = search.choose(
            board, deadline_ns, stop,
            reserve_ms=profile.verification_reserve_ms,
            profile=profile, target_depth=25,
            min_budget_s=9.0)
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertLessEqual(engine.limits[0].time, 1.0)

    def test_zero_clock_is_known_and_forces_fallback(self):
        manager = TimeManager(PROFILES[DEFAULT_PROFILE])
        self.assertTrue(manager.update_from_player(SimpleNamespace(
            _own_clock_seconds=lambda max_age_s: 0.0)))
        allowance, forced = manager.search_allowance_ms(
            0, requested_ms=9000)
        self.assertEqual(allowance, 0.0)
        self.assertTrue(forced)

    def test_silent_engine_returns_fallback_fast(self):
        board = chess.Board()
        search = DeadlineSearch(StubEngine(StubAnalysis()))
        stop = threading.Event()
        t0 = time.perf_counter()
        move, info = search.choose(board, time.perf_counter_ns() + 2_000_000_000,
                                   stop, 150, PROFILES[DEFAULT_PROFILE])
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertTrue(str(info.get("reason", "")).startswith("fallback"))
        self.assertLess(elapsed, 1.0)

    def test_dying_engine_returns_fallback_without_hang(self):
        board = chess.Board()
        board.push_uci("e2e4")
        search = DeadlineSearch(StubEngine(StubAnalysis(explode=True)))
        stop = threading.Event()
        t0 = time.perf_counter()
        move, info = search.choose(board, time.perf_counter_ns() + 2_000_000_000,
                                   stop, 150, PROFILES[DEFAULT_PROFILE])
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertLess(elapsed, 1.0)

    def test_exhausted_budget_returns_immediate_fallback(self):
        board = chess.Board()
        engine = StubEngine(StubAnalysis())
        search = DeadlineSearch(engine)
        stop = threading.Event()
        t0 = time.perf_counter()
        move, info = search.choose(board, time.perf_counter_ns() - 1_000_000,
                                   stop, 150, PROFILES[DEFAULT_PROFILE])
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertTrue(str(info.get("reason", "")).startswith("fallback"))
        self.assertLess(elapsed, 0.5)

    def test_healthy_engine_result_preferred(self):
        board = chess.Board()
        updates = [score_update(board, "e2e4", 8, 30),
                   score_update(board, "e2e4", 9, 32),
                   score_update(board, "e2e4", 10, 31)]
        search = DeadlineSearch(StubEngine(StubAnalysis(updates)))
        stop = threading.Event()
        move, info = search.choose(board, time.perf_counter_ns() + 2_000_000_000,
                                   stop, 150, PROFILES[DEFAULT_PROFILE])
        self.assertEqual(move.uci(), "e2e4")
        self.assertIn(info.get("reason"),
                      ("stable-bestmove", "deadline", "target-depth-reached"))
        self.assertEqual(info.get("engine_source"), "stockfish")

    def test_requested_depth_caps_search_and_prevents_early_stability_stop(self):
        board = chess.Board()
        updates = [score_update(board, "e2e4", 8, 30),
                   score_update(board, "e2e4", 9, 32),
                   score_update(board, "e2e4", 10, 31)]
        analysis = StubAnalysis(updates)
        engine = StubEngine(analysis)
        search = DeadlineSearch(engine)
        move, info = search.choose(
            board, time.perf_counter_ns() + 2_000_000_000,
            threading.Event(), 150, PROFILES[DEFAULT_PROFILE],
            target_depth=20)
        self.assertEqual(move.uci(), "e2e4")
        self.assertEqual(engine.limits[0].depth, 20)
        self.assertFalse(analysis.stopped)
        self.assertEqual(info["depth"], 10)
        self.assertEqual(info["requested_depth"], 20)
        self.assertFalse(info["target_depth_reached"])
        self.assertEqual(info["pv_plies"], 1)

    def test_stop_event_aborts_without_input(self):
        board = chess.Board()
        player, _ = mock_player(chess.Board())
        player.stockfish = object()
        player._sf_lock = threading.Lock()
        controller = make_controller(player, make_tracker(board))
        controller.search = SimpleNamespace(
            engine=player.stockfish,
            choose=lambda *a: (None, {}))
        player.stop_event.set()
        import screen_autoplay as rt
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        self.assertFalse(controller.execute())
        self.assertEqual(controller._last_execute_block, "search-cancelled")

    def test_f8_during_verify_aborts_fast(self):
        board = chess.Board()
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, make_tracker(board))
        player.stop_event.set()
        t0 = time.perf_counter()
        kind, transition, features = controller.verify(
            chess.Move.from_uci("e2e4"), time.perf_counter_ns() + 1_000_000_000)
        elapsed = time.perf_counter() - t0
        self.assertIsNone(transition)
        self.assertIsNone(kind)
        self.assertLess(elapsed, 0.5)

    def test_search_streak_forces_fallback(self):
        import screen_autoplay as rt
        board = chess.Board()
        after = chess.Board()
        after.push_uci("e2e4")
        player, events = mock_player(chess.Board())
        engine = object()
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        controller = make_controller(player, make_tracker(board))
        controller.search = SimpleNamespace(engine=engine,
                                            choose=lambda *a, **kwargs: (None, {}))
        controller.turn_detected_ns = time.perf_counter_ns()
        clicks = []
        controller.input = SimpleNamespace(window_identity=lambda: ("w1",),
                                           click=lambda x, y: clicks.append((x, y)),
                                           drag=lambda s, d: None)
        start_roi = render(board)
        after_roi = render(after)
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            roi = start_roi if snaps["n"] <= 2 else after_roi
            return SimpleNamespace(roi=roi, capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=snaps["n"],
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        t0 = time.perf_counter()
        self.assertFalse(controller.execute())
        self.assertEqual(controller._last_execute_block,
                         "search-no-result:deadline-or-converge")
        snaps["n"] = 0
        self.assertTrue(controller.execute())
        elapsed = time.perf_counter() - t0
        self.assertEqual(player.board.fen(), after.fen())
        self.assertTrue(any("fallback" in str(m) for m in events))
        self.assertLess(elapsed, 3.0)


class TestStaleSearchDiscarded(unittest.TestCase):
    def test_revision_change_discards_pending(self):
        import screen_autoplay as rt
        board = chess.Board()
        tracker = make_tracker(board)
        player, _ = mock_player(chess.Board())
        engine = object()
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        controller = make_controller(player, tracker)
        calls = {"n": 0}

        def choose(*args, **kwargs):
            calls["n"] += 1
            return chess.Move.from_uci("d2d4"), {"depth": 8}

        controller.search = SimpleNamespace(engine=engine, choose=choose)
        controller.pending = {"move": chess.Move.from_uci("e2e4"), "info": {},
                              "revision": tracker.revision,
                              "fen": chess.Board().fen(),
                              "at_ns": time.perf_counter_ns()}
        player.board.push_uci("e2e4")
        player.board.push_uci("e7e5")
        controller.tracker.adopt(player.board, extract_roi(render(player.board)))
        controller.turn_detected_ns = time.perf_counter_ns()
        snaps = {"n": 100}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(player.board), capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=snaps["n"],
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        controller.verify = lambda move, deadline: (None, None, None)
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        controller.execute()
        self.assertEqual(calls["n"], 1)


class TestGameOverProof(unittest.TestCase):
    def _proof_player(self, board, tracker_board, roi_board):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player.log = lambda m: None
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = LegalRoiTracker(tracker_board,
                                             extract_roi(render(tracker_board)),
                                             GEOMETRY)
        controller.profile = PROFILES[DEFAULT_PROFILE]
        controller.seq = 0
        controller.skipped_frames = 0
        controller.ledger = SimpleNamespace(add=lambda *a: None)
        features_board = roi_board
        n = {"v": 0}

        def fresh(timeout=0.2):
            n["v"] += 1
            return SimpleNamespace(roi=render(features_board),
                                   capture_seq=n["v"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fresh
        player._realtime_controller = controller
        player._broker = None
        return player

    def test_mate_without_screen_proof_deferred(self):
        board = chess.Board(FOOLS_MATE)
        self.assertTrue(board.is_checkmate())
        live = chess.Board()
        player = self._proof_player(board, board.copy(stack=False), live)
        player.state = ScreenState.GAME_OVER
        player._new_game_button_click_attempts = 0
        self.assertFalse(player._check_game_end())
        self.assertEqual(player._new_game_button_click_attempts, 0)

    def test_confirmed_terminal_transition_finishes_without_second_pixel_proof(self):
        board = chess.Board()
        for uci in ("f2f3", "e7e5", "g2g4"):
            board.push_uci(uci)
        player = self._proof_player(board, board.copy(stack=False), chess.Board())
        self.assertTrue(player._board_push(chess.Move.from_uci("d8h4")))
        player._realtime_controller.tracker = LegalRoiTracker(
            board.copy(stack=True), extract_roi(render(board)), GEOMETRY)
        self.assertTrue(board.is_checkmate())
        self.assertFalse(player._gameover_screen_proof())
        player._gameover_screen_proof = Mock(
            side_effect=AssertionError("pixel proof must be skipped"))
        self.assertTrue(player._check_game_end())
        player._gameover_screen_proof.assert_not_called()
        self.assertEqual(player._gameover_proof_source,
                         "confirmed-legal-transition")

    def test_unverified_promotion_mate_is_not_terminal_proof(self):
        board = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")
        self.assertTrue(board.is_valid())
        move = chess.Move.from_uci("a7a8q")
        self.assertIn(move, board.legal_moves)
        player = self._proof_player(
            board, board.copy(stack=False), board.copy(stack=False))
        player._internal_game_id = lambda: "promotion-game"
        self.assertTrue(player._board_push(move, record_confirmation=False))
        self.assertTrue(board.is_checkmate())
        self.assertFalse(player._confirmed_terminal_position_matches())
        self.assertIsNone(player._confirmed_board_transition)

    def test_verified_promotion_mate_uses_full_reconstruction_and_advances_manager(self):
        before = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")
        move = chess.Move.from_uci("a7a8q")
        after = before.copy(stack=True)
        after.push(move)
        self.assertTrue(after.is_checkmate())
        player = self._proof_player(before, before, before)
        player._internal_game_id = lambda: "promotion-game"
        manager = InternalBoardManager()
        self.assertTrue(manager.reset("promotion-game", before.fen()))
        player.internal_board = manager
        self.assertTrue(player._board_push(move, record_confirmation=False))
        player.stop_event = threading.Event()
        player._capture = lambda: object()
        player._reconstruct = lambda frame, turn: SimpleNamespace(
            board=after.copy(stack=True), confidence=0.99,
            unconfirmed_squares=[])
        player.log = lambda message: None
        self.assertTrue(player._verify_promotion(move))
        self.assertEqual(player._promotion_verification_proof,
                         "full-promotion-reconstruction")
        self.assertTrue(manager.on_push(move, player.board))
        player._record_confirmed_board_transition(
            move, screen_proof=player._promotion_verification_proof)
        self.assertTrue(player._confirmed_terminal_position_matches())

    def test_partial_promotion_reconstruction_cannot_bypass_tracker(self):
        before = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")
        move = chess.Move.from_uci("a7a8q")
        after = before.copy(stack=True)
        after.push(move)
        player = self._proof_player(after, before, before)
        player._internal_game_id = lambda: "promotion-game"
        player.stop_event = threading.Event()
        player._capture = lambda: object()
        player._reconstruct = lambda frame, turn: SimpleNamespace(
            board=after.copy(stack=True), confidence=0.99,
            unconfirmed_squares=[chess.B2])
        player.log = lambda message: None
        self.assertTrue(player._verify_promotion(move))
        self.assertEqual(player._promotion_verification_proof, "")
        manager = InternalBoardManager()
        self.assertTrue(manager.reset("promotion-game", before.fen()))
        self.assertTrue(manager.on_push(move, after))
        player.internal_board = manager
        player._record_confirmed_board_transition(move)
        self.assertFalse(player._confirmed_terminal_position_matches())

    def test_ambiguous_promotion_piece_template_is_not_verification(self):
        before = chess.Board("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
        move = chess.Move.from_uci("b7b8q")
        after = before.copy(stack=True)
        after.push(move)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = after
        player.stop_event = threading.Event()
        player._capture = lambda: object()
        player._reconstruct = lambda frame, turn: None
        player._template_distance_table = lambda frame: {
            move.to_square: {
                "Q": 2.40, "R": 2.41, "B": 3.20, "N": 3.30,
                "P": 3.40, "K": 3.50,
            }
        }
        player.log = lambda message: None

        self.assertFalse(player._verify_promotion(move))
        self.assertEqual(player._promotion_verification_proof, "")

    def test_native_game_over_requires_matching_game_revision_and_fen(self):
        board = chess.Board(FOOLS_MATE)
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player._native_game_id = "local-game-7"
        player._native_server_revision = 12
        player._native_adapter_obj = SimpleNamespace(
            game_id="local-game-7",
            _last=None,
            _last_at=0.0,
            fetch_state=lambda: {
                "game_id": "local-game-7",
                "revision": 13,
                "server_revision": 13,
                "fen": board.fen(),
                "is_game_over": True,
                "winner": "white",
            },
        )
        result = player._probe_external_result()
        self.assertEqual(result["source"], "native-authoritative")
        self.assertEqual(result["revision"], 13)
        player._native_adapter_obj.game_id = "different-game"
        player._external_result_probe_cache = None
        self.assertIsNone(player._probe_external_result())

    def test_mate_with_screen_proof_confirmed(self):
        board = chess.Board(FOOLS_MATE)
        player = self._proof_player(board, board.copy(stack=False), board.copy(stack=False))
        self.assertTrue(player._check_game_end())

    def test_mate_proof_accepts_pixel_shift_with_matching_piece_identity(self):
        from unittest.mock import patch
        import screen_autoplay as rt

        board = chess.Board(FOOLS_MATE)
        player = self._proof_player(board, board.copy(stack=False), board.copy(stack=False))
        tracker = player._realtime_controller.tracker
        features = rt.extract_roi(render(board))
        square = chess.A8
        pixels = features.pixels.copy()
        mask = pixels[square] > .001
        pixels[square][mask] += .1
        shifted = SimpleNamespace(pixels=pixels, texture=features.texture,
                                  backgrounds=features.backgrounds)

        self.assertFalse(tracker.same_position(shifted))
        self.assertTrue(tracker.piece_identity_matches(
            board.piece_at(square).symbol(), shifted.pixels[square]))
        with patch("screen_autoplay.extract_roi", return_value=shifted):
            self.assertTrue(player._gameover_screen_proof())

    def test_playable_position_never_game_over(self):
        board = chess.Board()
        board.push_uci("e2e4")
        player = self._proof_player(board, board.copy(stack=False), board.copy(stack=False))
        player._board_absent_streak = 40
        player._vision_fail_streak = 0
        player._debug_snapshot = lambda *a: None
        player._invalidate_roi = lambda: None
        self.assertFalse(player._check_game_end())

    def test_external_result_probe_defaults_none(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        self.assertIsNone(player._probe_external_result())


class TestNewGameSingleOwner(unittest.TestCase):
    def _owner_player(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._new_game_button_watch_lock = threading.RLock()
        player._new_game_button_click_attempts = 0
        player._new_game_button_clicked_event = threading.Event()
        player._match_generation = 7
        player._new_game_click_owner = None
        return player

    def test_concurrent_claims_single_winner(self):
        player = self._owner_player()
        winners = []

        def worker():
            with player._new_game_button_watch_lock:
                if ScreenAutoPlayer._claim_newgame_click(player, "t", 7):
                    winners.append(1)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(winners), 1)
        self.assertEqual(player._new_game_click_owner, "t")

    def test_stale_generation_rejected(self):
        player = self._owner_player()
        self.assertFalse(ScreenAutoPlayer._claim_newgame_click(player, "old", 6))
        self.assertTrue(ScreenAutoPlayer._claim_newgame_click(player, "new", 7))
        self.assertFalse(ScreenAutoPlayer._claim_newgame_click(player, "late", 7))

    def test_clicked_event_blocks_second(self):
        player = self._owner_player()
        player._new_game_button_clicked_event.set()
        self.assertFalse(ScreenAutoPlayer._claim_newgame_click(player, "x", 7))

    def test_match_start_resets_and_bumps(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._pending_external_game_end = True
        player._pending_external_game_end_reason = "x"
        player._new_game_button_seen_event = threading.Event()
        player._new_game_button_clicked_event = threading.Event()
        player._new_game_button_clicked_event.set()
        player._new_game_button_last_match = {"x": 1}
        player._new_game_button_last_seen_at = 1.0
        player._new_game_button_last_click_at = 1.0
        player._new_game_button_click_attempts = 1
        player._new_game_preclick_board_roi = object()
        player._new_game_clicked_frame = object()
        player._new_game_match_armed = False
        player._new_game_match_started_at = 0.0
        player._match_generation = 3
        player._new_game_click_owner = "old"
        player._broker = None
        player.log = lambda m: None
        player._clear_pre_match_button_signals("next-match-start")
        self.assertEqual(player._match_generation, 4)
        self.assertEqual(player._new_game_button_click_attempts, 0)
        self.assertFalse(player._new_game_button_clicked_event.is_set())
        self.assertTrue(player._new_game_match_armed)
        self.assertIsNone(player._new_game_click_owner)

    def test_lookalike_button_during_active_game_rejected(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.state = ScreenState.REALTIME_WAIT
        player._new_game_match_armed = True
        player._match_ply_n = 20
        found = {"score": 0.60, "gray_score": 0.60, "coarse_score": 0.50,
                 "label": "Новая партия", "kind": "green", "x": 1, "y": 2,
                 "w": 100, "h": 30}
        ok, ev = player._trusted_active_new_game_match(found, hits=5)
        self.assertFalse(ok)

    def test_weak_gameover_score_rejected(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.state = ScreenState.GAME_OVER
        player._new_game_match_armed = False
        found = {"score": 0.40, "label": "New 3 min"}
        ok, ev = player._trusted_active_new_game_match(found, hits=3)
        self.assertFalse(ok)

    def test_snapshot_three_kings_rejected(self):
        matrix = [["empty"] * 8 for _ in range(8)]
        matrix[7] = ["wR", "wN", "wB", "wQ", "wK", "wB", "wN", "wR"]
        matrix[6] = ["wP"] * 8
        matrix[0] = ["bR", "bN", "bB", "bQ", "bK", "bB", "bN", "bR"]
        matrix[1] = ["bP"] * 8
        matrix[4][4] = "wK"
        matrix[3][3] = "bK"
        status, diag = ScreenAutoPlayer._validate_cv_snapshot(matrix, True)
        self.assertIsNone(status)
        self.assertNotEqual((diag or {}).get("reason"), "ok")

    def test_empty_snapshot_is_waiting_not_invalid_board(self):
        import json
        import time

        class EmptySnapshotSocket:
            def settimeout(self, value):
                return None

            def send(self, value):
                return None

            def recv(self):
                return json.dumps({
                    "event": "board_snapshot",
                    "board": [["empty"] * 8 for _ in range(8)],
                })

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.vision_backend = "hybrid"
        player._chess_vision_session_disabled = False
        player._chess_vision_circuit_until = 0.0
        player._chess_vision_next_retry_at = 0.0
        player._chess_vision_ws = EmptySnapshotSocket()
        player.chess_vision_url = "ws://127.0.0.1:9001"
        player.chess_vision_key = "test"
        player._chess_vision_invalid_boards = 0
        player._chess_vision_last_board = chess.Board()
        player._chess_vision_last_board_at = time.monotonic()
        statuses = []
        player._chess_vision_status = lambda status, detail: statuses.append(
            (status, detail))

        board, info = ScreenAutoPlayer._chess_vision_board(
            player, True, allow_connect=True)

        self.assertIsNone(board)
        self.assertFalse(info.get("available"))
        self.assertEqual(info.get("reason"), "board-not-ready")
        self.assertEqual(info.get("diag", {}).get("reason"),
                         "empty-board-not-ready")
        self.assertEqual(player._chess_vision_invalid_boards, 0)
        self.assertEqual(statuses[-1][0], "WAITING FOR BOARD")
        cached, cache_info = ScreenAutoPlayer._cached_chess_vision_board(
            player, True)
        self.assertIsNone(cached)
        self.assertEqual(cache_info.get("reason"), "no-fresh-cache")


class TestGeometrySafety(unittest.TestCase):
    def test_small_jitter_not_adopted(self):
        import screen_autoplay as rt
        board = chess.Board()
        player, _ = mock_player(chess.Board())
        player.geom = BoardGeometry(288, 459, 904)
        tracker = LegalRoiTracker(board, extract_roi(render(board)), GEOMETRY)
        tracker.geometry = (288, 459, 904, False)
        controller = make_controller(player, tracker)
        controller.broker = SimpleNamespace(
            request_full_frame=lambda: None,
            wait_full_after=lambda seq, timeout: SimpleNamespace(frame=render(board), capture_seq=seq + 1, age=lambda: 0))
        saved = rt.ScreenBoardDetector
        try:
            rt.ScreenBoardDetector = lambda: SimpleNamespace(
                find=lambda img: BoardGeometry(292, 463, 900))
            self.assertFalse(controller._geometry_follow())
        finally:
            rt.ScreenBoardDetector = saved
        self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                         (288, 459, 904))

    def test_large_drift_adopted_after_two_votes(self):
        import screen_autoplay as rt
        board = chess.Board()
        player, _ = mock_player(chess.Board())
        controller = make_controller(player, make_tracker(board))
        controller._refresh_coordinates = lambda: True
        controller.broker = SimpleNamespace(
            request_full_frame=lambda: None,
            wait_full_after=lambda seq, timeout: SimpleNamespace(frame=render(board), capture_seq=seq + 1, age=lambda: 0))
        player._ensure_control_window = lambda force=False: True
        saved = rt.ScreenBoardDetector
        try:
            rt.ScreenBoardDetector = lambda: SimpleNamespace(
                find=lambda img: BoardGeometry(400, 500, 380))
            for _ in range(11):
                self.assertFalse(controller._geometry_follow())
            self.assertTrue(controller._geometry_follow())
        finally:
            rt.ScreenBoardDetector = saved
        self.assertEqual((player.geom.left, player.geom.top, player.geom.size),
                         (400, 500, 380))

    def test_geometry_change_blocks_input(self):
        import screen_autoplay as rt
        board = chess.Board()
        player, _ = mock_player(chess.Board())
        player.geom = SimpleNamespace(left=50, top=50, size=384)
        controller = make_controller(player, make_tracker(board))
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        snaps = {"n": 0}

        def fake_fresh(timeout=0.2):
            snaps["n"] += 1
            return SimpleNamespace(roi=render(board), capture_seq=snaps["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=snaps["n"],
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        ok, skip, reason = controller._preinput_gate(
            chess.Move.from_uci("e2e4"), controller.tracker.revision,
            player.board.fen())
        self.assertFalse(ok)
        self.assertEqual(reason, "preinput_geometry")


class TestVisionFallback(unittest.TestCase):
    def test_circuit_open_returns_fast(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.vision_backend = "hybrid"
        player._chess_vision_session_disabled = False
        player._chess_vision_circuit_until = time.monotonic() + 30.0
        player._chess_vision_next_retry_at = 0.0
        player._chess_vision_last_status = None
        player._chess_vision_last_log_at = 0.0
        player.log = lambda m: None
        t0 = time.perf_counter()
        board, info = ScreenAutoPlayer._chess_vision_board(player, True, allow_connect=True)
        elapsed = time.perf_counter() - t0
        self.assertIsNone(board)
        self.assertFalse(info.get("available"))
        self.assertLess(elapsed, 0.5)


class TestSoftReset(unittest.TestCase):
    def test_healthy_engine_kept(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player._sf_lock = threading.RLock()
        player._sf_bg_lock = threading.RLock()
        configured = {}

        class FakeProtocol:
            def __init__(self):
                self.lines = []

            def send_line(self, line):
                self.lines.append(line)

        class FakeEngine:
            def __init__(self):
                self.protocol = FakeProtocol()

            def configure(self, opts):
                configured.update(opts)

        engine = FakeEngine()
        player.stockfish = engine
        player.stockfish_bg = None
        player._ponder_stop_now = lambda: None
        before = engine
        self.assertTrue(player._soft_reset_stockfish("new-game-boundary"))
        self.assertIs(player.stockfish, before)
        self.assertEqual(engine.protocol.lines, [])
        self.assertEqual(configured, {})

    def test_dead_engine_falls_back(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player._sf_lock = threading.RLock()
        player.stockfish = None
        self.assertFalse(player._soft_reset_stockfish("new-game-boundary"))


class TestLogReplayTiming(unittest.TestCase):
    def test_stall_scenario_resolves_by_fallback(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("c7c5")
        board.push_uci("g1f3")
        search = DeadlineSearch(StubEngine(StubAnalysis()))
        stop = threading.Event()
        profile = PROFILES["60 Hz Stable"]
        latencies = []
        for _ in range(3):
            t0 = time.perf_counter()
            move, info = search.choose(board, time.perf_counter_ns() + 900_000_000,
                                       stop, 200, profile)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            self.assertIsNotNone(move)
            self.assertIn(move, board.legal_moves)
        self.assertLess(max(latencies), 1500.0)


    def test_three_lifecycles_no_mixing(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._pending_external_game_end = False
        player._pending_external_game_end_reason = None
        player._new_game_button_seen_event = threading.Event()
        player._new_game_button_clicked_event = threading.Event()
        player._new_game_button_last_match = None
        player._new_game_button_last_seen_at = 0.0
        player._new_game_button_last_click_at = 0.0
        player._new_game_button_click_attempts = 0
        player._new_game_preclick_board_roi = None
        player._new_game_clicked_frame = None
        player._new_game_match_armed = False
        player._new_game_match_started_at = 0.0
        player._match_generation = 0
        player._new_game_click_owner = None
        player._new_game_button_watch_lock = threading.RLock()
        player._broker = None
        player.log = lambda m: None
        mate = chess.Board(FOOLS_MATE)
        self.assertTrue(mate.is_checkmate())
        for cycle in range(1, 4):
            player._new_game_button_clicked_event.clear()
            player._clear_pre_match_button_signals("next-match-start")
            gen = int(player._match_generation)
            self.assertEqual(gen, cycle)
            with player._new_game_button_watch_lock:
                self.assertTrue(ScreenAutoPlayer._claim_newgame_click(
                    player, "fast-watcher", gen))
                self.assertFalse(ScreenAutoPlayer._claim_newgame_click(
                    player, "sync-fallback", gen))
            player._new_game_button_clicked_event.set()
        self.assertEqual(int(player._match_generation), 3)
        self.assertFalse(ScreenAutoPlayer._claim_newgame_click(
            player, "late", 2))


class TestStress(unittest.TestCase):
    def test_mixed_faults_bounded_no_wrong_actions(self):
        import screen_autoplay as rt
        board = chess.Board()
        search = DeadlineSearch(StubEngine(StubAnalysis()))
        stop = threading.Event()
        profile = PROFILES["60 Hz Stable"]
        latencies = []
        wrong_actions = 0
        recoveries = 0
        max_block = 0.0
        moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4",
                 "g8f6", "e1g1", "f8e7"]
        live = chess.Board()
        for uci in moves:
            live.push_uci(uci)
        tracker = make_tracker(chess.Board())
        for i in range(30):
            t0 = time.perf_counter()
            mode = i % 6
            if mode == 0:
                move, info = search.choose(chess.Board(), time.perf_counter_ns() + 900_000_000,
                                           stop, 200, profile)
                if move is None:
                    wrong_actions += 1
            elif mode == 1:
                features = extract_roi(render(live))
                entry = None
                for cand in tracker.transitions:
                    if tracker.transition_mask_matches(cand, features):
                        entry = cand
                        break
                if entry is not None and entry.move.uci() != moves[0]:
                    wrong_actions += 1
                recoveries += 1
            elif mode == 2:
                matrix = [["empty"] * 8 for _ in range(8)]
                matrix[7][4] = "wK"
                matrix[0][4] = "bK"
                matrix[4][4] = "wK"
                status, diag = ScreenAutoPlayer._validate_cv_snapshot(matrix, True)
                if status is not None:
                    wrong_actions += 1
            elif mode == 3:
                player = self._claim_holder()
                if ScreenAutoPlayer._claim_newgame_click(player, "stress", 1):
                    player._new_game_button_clicked_event.set()
                else:
                    recoveries += 1
            elif mode == 4:
                move, info = search.choose(chess.Board(), time.perf_counter_ns() - 1,
                                           stop, 200, profile)
                if move is None or move not in chess.Board().legal_moves:
                    wrong_actions += 1
            else:
                features = extract_roi(render(chess.Board()))
                if not tracker.same_position(features):
                    wrong_actions += 1
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed)
            max_block = max(max_block, elapsed)
        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95) - 1]
        p99 = latencies[-1]
        print(f"[stress] n={len(latencies)} p50={p50:.1f}ms p95={p95:.1f}ms "
              f"p99={p99:.1f}ms max_block={max_block:.1f}ms "
              f"recoveries={recoveries} wrong_actions={wrong_actions}")
        self.assertEqual(wrong_actions, 0)
        self.assertLess(max_block, 2000.0)
        self.assertLess(p95, 1500.0)
        _ = (p50, p95, p99, recoveries)

    def _claim_holder(self):
        if not hasattr(self, "_holder"):
            player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
            player._new_game_button_watch_lock = threading.RLock()
            player._new_game_button_click_attempts = 0
            player._new_game_button_clicked_event = threading.Event()
            player._match_generation = 1
            player._new_game_click_owner = None
            self._holder = player
        return self._holder


if __name__ == "__main__":
    unittest.main()
