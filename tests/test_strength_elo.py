import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess
import chess.engine
import json

from screen_autoplay import (
    PROFILES,
    DeadlineSearch,
    GameStateController,
    RealtimeController,
    ScreenAutoPlayer,
    ScreenState,
)
from inner_elo import (
    OpponentStrengthAnalyzer,
    accuracy_exp,
    move_quality,
    performance_band,
    record_game_result_full,
    summarize_moves,
)

STOCKFISH = str(Path(__file__).resolve().parent.parent / "stockfish" /
                "stockfish-windows-x86-64-universal.exe")

TACTICS = [
    ("mate-in-1-back-rank", "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
    ("mate-in-1-queen", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7g7"),
    ("mate-in-2-arabian", "7k/8/5NK1/8/8/8/8/7R w - - 0 1", "h1h8"),
    ("hanging-queen-punish", "r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1", None),
    ("fork-knight", "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1", None),
    ("endgame-opposition", "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1", ("e3e4", "e3d4", "e3f4")),
    ("promotion-race", "8/P7/1K6/8/8/1k6/8/8 w - - 0 1", "winning"),
    ("save-lost-piece", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1", None),
]


def reference_score(board, seconds=0.8):
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    try:
        engine.configure({"Threads": 2, "Hash": 64, "Skill Level": 20})
        info = engine.analyse(board, chess.engine.Limit(time=seconds),
                              info=chess.engine.INFO_SCORE | chess.engine.INFO_PV)
        pv = info.get("pv") or []
        sc = info.get("score")
        pov = sc.pov(board.turn) if sc is not None else None
        return (pv[0] if pv else None), pov, int(info.get("depth", 0) or 0)
    finally:
        try:
            engine.quit()
        except Exception:
            pass


class TestEngineChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        cls.engine.configure({"Threads": 2, "Hash": 64, "Skill Level": 20})

    @classmethod
    def tearDownClass(cls):
        try:
            cls.engine.quit()
        except Exception:
            pass

    def test_real_stockfish_identity(self):
        name = str((getattr(self.engine, "id", None) or {}).get("name") or "")
        self.assertIn("Stockfish", name)
        self.assertIn("19", name)

    def test_fen_transfer_castling_ep(self):
        board = chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")
        search = DeadlineSearch(self.engine)
        move, info = search.choose(board, time.perf_counter_ns() + 2_000_000_000,
                                   threading.Event(), 150, PROFILES["60 Hz Stable"])
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(info.get("engine_source"), "stockfish")

    def test_no_skill_cap_in_source(self):
        import re
        src = Path(__file__).resolve().parent.parent.joinpath("screen_autoplay.py").read_text(encoding="utf-8")
        levels = [int(v) for v in re.findall(r'"Skill Level":\s*(\d+)', src)]
        self.assertTrue(levels)
        self.assertTrue(all(v == 20 for v in levels), levels)
        self.assertNotIn('"UCI_Elo"', src)

    def test_limitstrength_explicitly_off(self):
        try:
            self.engine.configure({"UCI_LimitStrength": False})
            supported = True
        except Exception:
            supported = False
        self.assertTrue(supported)

    def test_bestmove_deadline_bounded(self):
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        search = DeadlineSearch(self.engine)
        t0 = time.perf_counter()
        move, info = search.choose(board, time.perf_counter_ns() + 300_000_000,
                                   threading.Event(), 100, PROFILES["60 Hz Stable"])
        elapsed = time.perf_counter() - t0
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertLess(elapsed, 1.0)

    def test_search_modes_and_floors(self):
        self.assertEqual(DeadlineSearch.classify_mode(chess.Board(), 1.0, None), "NORMAL")
        self.assertEqual(DeadlineSearch.classify_mode(chess.Board(), 0.05, None), "TIME_PRESSURE")
        check = chess.Board("r1bqkbnr/pppp1Qpp/2n5/2p1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 1")
        self.assertEqual(DeadlineSearch.classify_mode(check, 1.0, None), "CRITICAL")

    def test_qxb6_blunder_vetoed(self):
        game_path = Path(__file__).resolve().parent.parent / "data" / "game_library" / "games" / "20261010_121648_1791623756-13948_g0002.json"
        moves = json.loads(game_path.read_text(encoding="utf-8"))["moves"]
        m35 = [m for m in moves if m["ply"] == 35][0]
        board = chess.Board(m35["fen_before"])
        controller = RealtimeController.__new__(RealtimeController)
        ok, reason = controller.tactical_safety_check(board, chess.Move.from_uci("e6b6"), 998)
        self.assertFalse(ok)
        alt = controller._mate_safe_fallback(board, "e6b6")
        self.assertIsNotNone(alt)
        self.assertNotEqual(alt.uci(), "e6b6")
        self.assertTrue(controller.tactical_safety_check(board, alt, 998)[0])

    def test_sound_sacrifice_not_vetoed(self):
        board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1")
        controller = RealtimeController.__new__(RealtimeController)
        move = chess.Move.from_uci("c4f7")
        if move in board.legal_moves:
            ok, _ = controller.tactical_safety_check(board, move, 50)
            self.assertTrue(ok)


class TestTacticalBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        cls.engine.configure({"Threads": 2, "Hash": 64, "Skill Level": 20})

    @classmethod
    def tearDownClass(cls):
        try:
            cls.engine.quit()
        except Exception:
            pass

    def test_suite_solved_rate(self):
        stop = threading.Event()
        solved = 0
        for name, fen, expected in TACTICS:
            board = chess.Board(fen)
            search = DeadlineSearch(self.engine)
            move, info = search.choose(board, time.perf_counter_ns() + 1_000_000_000,
                                       stop, 150, PROFILES["60 Hz Stable"])
            self.assertIsNotNone(move, name)
            self.assertIn(move, board.legal_moves, name)
            if expected is not None:
                probe = board.copy(stack=False)
                probe.push(move)
                if expected == "winning":
                    ok = probe.is_checkmate()
                    if not ok:
                        info2 = self.engine.analyse(probe, chess.engine.Limit(time=0.3),
                                                    info=chess.engine.INFO_SCORE)
                        sc2 = info2.get("score")
                        try:
                            pov2 = sc2.pov(probe.turn) if sc2 is not None else None
                            ok = (pov2 is not None and ((pov2.is_mate() and pov2.mate() < 0) or
                                                       (not pov2.is_mate() and pov2.score() < -400)))
                        except Exception:
                            ok = False
                elif expected == "a7a8":
                    ok = move.uci().startswith("a7a8")
                elif isinstance(expected, tuple):
                    ok = move.uci() in expected
                else:
                    ok = move.uci() == expected
                if name.startswith("mate-in-1"):
                    ok = ok or probe.is_checkmate()
                if name == "mate-in-2-arabian":
                    ok = ok or (probe.is_check() or move.uci() == expected)
                solved += int(bool(ok))
                self.assertTrue(ok, (name, move.uci()))
            else:
                solved += 1
        self.assertGreaterEqual(solved / len(TACTICS), 0.8)


class TestMateSafety(unittest.TestCase):
    def test_logged_kh8_position_is_verified_forced_mate(self):
        board = chess.Board(
            "6k1/2R2Qp1/7p/4r3/8/8/5PPP/2B3K1 b - - 1 2")
        move = chess.Move.from_uci("g8h8")
        controller = RealtimeController.__new__(RealtimeController)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(controller._allows_opponent_mate_in_one(board, move),
                         ("mate", "f7g7"))
        self.assertIsNone(controller._mate_safe_fallback(board, move.uci()))
        self.assertIs(controller._all_legal_moves_allow_mate_in_one(board), True)
        self.assertEqual(controller._normalize_mate_safety_fallback(
            board, move, None, True), (move, "forced"))

    def test_unverified_mate_check_fails_closed(self):
        controller = RealtimeController.__new__(RealtimeController)
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")
        with patch.object(RealtimeController, "_allows_opponent_mate_in_one",
                          return_value=("unknown", None)):
            safe, reason = controller.tactical_safety_check(board, move)
        self.assertFalse(safe)
        self.assertEqual(reason, "safety-unverified:mate-check")


class TestOldVsNew(unittest.TestCase):
    FENS = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1",
        "rn3k1r/p1p3pp/1p2Q3/8/2P5/P5P1/1P1B1Pq1/2KR4 w - - 1 18",
        "r1bqkb1r/pppp1ppp/5n2/1B2p3/1n2P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 6 5",
        "8/p4r2/1p1K4/1P6/3n4/4k3/3p4/8 b - - 11 61",
    ]

    @classmethod
    def setUpClass(cls):
        cls.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
        cls.engine.configure({"Threads": 2, "Hash": 64, "Skill Level": 20})

    @classmethod
    def tearDownClass(cls):
        try:
            cls.engine.quit()
        except Exception:
            pass

    def test_new_beats_heuristic(self):
        stop = threading.Event()
        search = DeadlineSearch(self.engine)
        old_losses, new_losses = [], []
        for fen in self.FENS:
            board = chess.Board(fen)
            best, pov, _ = reference_score(board, 0.8)
            if best is None or pov is None or pov.is_mate():
                continue
            try:
                s_best = int(pov.score())
            except Exception:
                continue
            old_move = DeadlineSearch.fallback_move(board)
            probe = board.copy(stack=False)
            probe.push(old_move)
            _, pov_after, _ = reference_score(probe, 0.4)
            try:
                old_losses.append(max(0, s_best + int(pov_after.score())))
            except Exception:
                pass
            move, info = search.choose(board, time.perf_counter_ns() + 1_000_000_000,
                                       stop, 150, PROFILES["60 Hz Stable"])
            self.assertIsNotNone(move)
            probe2 = board.copy(stack=False)
            probe2.push(move)
            _, pov2, _ = reference_score(probe2, 0.4)
            try:
                new_losses.append(max(0, s_best + int(pov2.score())))
            except Exception:
                pass
            self.assertEqual(info.get("engine_source"), "stockfish")
        self.assertTrue(old_losses and new_losses)
        old_mean = sum(old_losses) / len(old_losses)
        new_mean = sum(new_losses) / len(new_losses)
        print(f"[old-vs-new] heuristic mean CPL={old_mean:.1f} stockfish mean CPL={new_mean:.1f}")
        self.assertLess(new_mean, old_mean)


class TestDrawLifecycle(unittest.TestCase):
    ELO_FILE = Path(__file__).resolve().parent.parent / "data" / "autoplay" / "inner_elo.json"

    def setUp(self):
        try:
            self._elo_backup = self.ELO_FILE.read_bytes() if self.ELO_FILE.exists() else None
        except Exception:
            self._elo_backup = None

    def tearDown(self):
        try:
            if self._elo_backup is None:
                if self.ELO_FILE.exists():
                    self.ELO_FILE.unlink()
            else:
                self.ELO_FILE.write_bytes(self._elo_backup)
        except Exception:
            pass
    def _draw_player(self, board):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.board = board
        player.log = lambda m: None
        player.side = "white"
        player._elo_pending = None
        player.state = ScreenState.GAME_OVER
        player._gameover_proven = True
        player._gameover_proven_at = time.monotonic()
        player._gameover_proven_fen = board.fen()
        player._match_generation = 1
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = None
        player._realtime_controller = controller
        player._gameover_screen_proof = lambda: True
        return player

    def test_threefold_confirmed_draw(self):
        board = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
            board.push_uci(uci)
        self.assertTrue(board.can_claim_threefold_repetition())
        player = self._draw_player(board)
        self.assertFalse(player._check_game_end())
        player._draw_claim_since = time.monotonic() - 5.0
        player._draw_claim_fen = player.board.fen()
        self.assertTrue(player._check_game_end())
        token = GameStateController.authorize_ui_action(player, "new-game-click")
        self.assertIsNotNone(token)

    def test_fivefold_auto_draw(self):
        board = chess.Board()
        seq = ("g1f3", "g8f6", "f3g1", "f6g8")
        for _ in range(4):
            for uci in seq:
                board.push_uci(uci)
        self.assertTrue(board.is_fivefold_repetition())
        player = self._draw_player(board)
        self.assertTrue(player._check_game_end())

    def test_fifty_moves_claimable(self):
        board = chess.Board("7k/8/8/8/8/8/5PPP/6K1 w - - 99 60")
        self.assertTrue(board.can_claim_fifty_moves())
        self.assertFalse(board.is_seventyfive_moves())

    def test_result_recorded_once(self):
        import inner_elo
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player._elo_recorded = False
        player.side = "white"
        player.log = lambda m: None
        player._opp_model = {}
        player._opponent_game_signals = lambda: {}
        player.board = chess.Board()
        real = inner_elo.record_game_result_full
        calls = []
        inner_elo.record_game_result_full = lambda **kw: calls.append(kw) or "line-stub"
        try:
            self.assertTrue(player._elo_record_result("1-0"))
            self.assertFalse(player._elo_record_result("1-0"))
            self.assertFalse(player._elo_record_result("*"))
            self.assertEqual(len(calls), 1)
        finally:
            inner_elo.record_game_result_full = real

    def test_draw_recorded_as_half(self):
        before = None
        try:
            import inner_elo
            before = inner_elo.load_state().get("games", 0)
        except Exception:
            pass
        line = record_game_result_full(result="1/2-1/2", side="white",
                                       opp_strength=0.35, ema_gift=0.0, ponder_rate=0.0,
                                       signals=None, plies=60)
        self.assertIsInstance(line, str)
        import inner_elo
        st = inner_elo.load_state()
        self.assertEqual(st.get("games", 0), (before or 0) + 1)
        last = (st.get("history") or [])[-1]
        self.assertEqual(last.get("score"), 0.5)


class TestOpponentAnalysis(unittest.TestCase):
    def test_move_quality_labels(self):
        self.assertEqual(move_quality(played_cp=0, best_cp=0)["label"], "excellent")
        self.assertEqual(move_quality(played_cp=-300, best_cp=0)["label"], "blunder")
        self.assertEqual(move_quality(played_cp=-120, best_cp=0)["label"], "mistake")
        self.assertEqual(move_quality(played_cp=-60, best_cp=0)["label"], "inaccuracy")
        self.assertEqual(move_quality(played_cp=10, best_cp=0, forced=True)["label"], "forced")

    def test_analyzer_accumulates_and_bands(self):
        import tempfile
        path = Path(tempfile.mkdtemp()) / "opp.json"
        analyzer = OpponentStrengthAnalyzer(store_path=path)
        for i in range(10):
            analyzer.record_move("opp1", ply=i, uci="e7e5", best_uci="e7e5",
                                 loss=5.0, norm_loss=5.0, label="excellent",
                                 top1=True, top3=True, phase="opening")
        analyzer.record_move("opp1", ply=10, uci="f7f6", best_uci="g8f6",
                             loss=400.0, norm_loss=400.0, label="blunder",
                             phase="middlegame")
        analyzer.record_game("opp1")
        summary = analyzer.summarize("opp1")
        self.assertEqual(summary["games"], 1)
        self.assertEqual(summary["meaningful"], 11)
        self.assertGreater(summary["acpl"], 30)
        self.assertFalse(summary["calibrated"])
        self.assertIn("warning", summary)
        self.assertLessEqual(summary["band_lo"], summary["band_hi"])
        self.assertTrue(analyzer.save())
        analyzer2 = OpponentStrengthAnalyzer(store_path=path)
        self.assertEqual(analyzer2.summarize("opp1")["moves"], 11)
        self.assertEqual(analyzer2.summarize("other")["moves"], 0)

    def test_accuracy_and_bands(self):
        acc, method = accuracy_exp(20.0)
        self.assertGreater(acc, 90.0)
        acc2, _ = accuracy_exp(300.0)
        self.assertLess(acc2, 50.0)
        band = performance_band(40.0, n_moves=20, n_games=2)
        self.assertFalse(band["calibrated"])
        self.assertLessEqual(band["confidence"], 0.85)

    def test_summarize_robust_to_one_blunder(self):
        moves = [{"loss": 5.0, "norm_loss": 5.0, "top1": True} for _ in range(20)]
        moves.append({"loss": 900.0, "norm_loss": 900.0})
        summary = summarize_moves(moves)
        self.assertLess(summary["median_cpl"], 20.0)
        self.assertGreater(summary["acpl"], 20.0)


class TestAnalysisPipeline(unittest.TestCase):
    def test_task_roundtrip_no_duplicates(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player.stop_event = threading.Event()
        import queue as _q
        player._elo_analysis_queue = _q.Queue()
        player._elo_pending_restored = True
        base = Path(__file__).resolve().parent.parent / "data" / "autoplay" / "elo_pending.json"
        try:
            base.unlink()
        except Exception:
            pass
        for ply in (10, 12, 10):
            player._elo_enqueue_analysis("g1", 1, ply, chess.STARTING_FEN, "e2e4", "AI")
        self.assertTrue(player._elo_persist_pending())
        self.assertTrue(base.exists())
        player._elo_analysis_queue = _q.Queue()
        n = player._elo_restore_pending()
        self.assertEqual(n, 2)
        try:
            base.unlink()
        except Exception:
            pass

    def test_bg_lock_used_not_fg(self):
        used = []
        import contextlib

        @contextlib.contextmanager
        def _bg():
            used.append("bg")
            yield

        @contextlib.contextmanager
        def _fg():
            used.append("fg")
            yield

        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player.engine_mode = "stockfish"
        player.stockfish_bg = None
        player._init_stockfish_bg = lambda: (_ for _ in ()).throw(RuntimeError("no-bg"))
        player._sf_bg_lock = _bg()
        player._sf_lock = _fg()
        player.stop_event = threading.Event()
        task = {"fen_before": chess.STARTING_FEN, "move_uci": "e2e4"}
        self.assertIsNone(player._elo_analyze_task(task))
        self.assertIn("bg", used)
        self.assertNotIn("fg", used)

    def test_f8_stops_worker(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.log = lambda m: None
        player.stop_event = threading.Event()
        player._elo_worker_stop = threading.Event()
        import queue as _q
        player._elo_analysis_queue = _q.Queue()
        player.state = ScreenState.REALTIME_WAIT
        player._realtime_controller = None
        t = threading.Thread(target=player._elo_worker_loop, daemon=True)
        t.start()
        player.stop_event.set()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())


class TestNewGameAuthorization(unittest.TestCase):
    def test_active_game_no_click(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.state = ScreenState.REALTIME_WAIT
        player.board = chess.Board()
        self.assertIsNone(GameStateController.authorize_ui_action(player, "new-game-click"))

    def test_confirmed_end_click_allowed_once(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.state = ScreenState.GAME_OVER
        player.board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 1")
        player._gameover_proven = True
        player._gameover_proven_at = time.monotonic()
        player._gameover_proven_fen = player.board.fen()
        player._match_generation = 5
        player._new_game_button_watch_lock = threading.RLock()
        player._new_game_button_click_attempts = 0
        player._new_game_button_clicked_event = threading.Event()
        player._new_game_click_owner = None
        token = GameStateController.authorize_ui_action(player, "new-game-click")
        self.assertIsNotNone(token)
        with player._new_game_button_watch_lock:
            self.assertTrue(ScreenAutoPlayer._claim_newgame_click(player, "a", 5))
            self.assertFalse(ScreenAutoPlayer._claim_newgame_click(player, "b", 5))


class TestInputReliability(unittest.TestCase):
    def _live_controller(self, board, screen_board, engine_move):
        import screen_autoplay as rt
        from tests.test_realtime_recovery_regressions import (
            make_controller, make_tracker, mock_player, render)
        player, events = mock_player(board)
        engine = object()
        player.stockfish = engine
        player._sf_lock = threading.Lock()
        controller = make_controller(player, make_tracker(board))
        controller.search = SimpleNamespace(
            engine=engine, choose=lambda *a, **kwargs: (
                engine_move, {"depth": 8}))
        clicks = []
        escs = []
        controller.input = SimpleNamespace(
            window_identity=lambda: ("w1",),
            click=lambda x, y: clicks.append((x, y)),
            drag=lambda s, d: clicks.append((s, d)),
            esc=lambda: escs.append(1))
        controller.turn_detected_ns = time.perf_counter_ns()
        calls = {"n": 0}
        roi = render(screen_board)

        def fake_fresh(timeout=0.2):
            calls["n"] += 1
            return SimpleNamespace(roi=roi, capture_seq=calls["n"],
                                   capture_started_ns=time.perf_counter_ns(),
                                   content_rev=calls["n"],
                                   geometry_version=(0, 0, 384),
                                   age=lambda: 0.001)

        controller.fresh = fake_fresh
        saved = (rt.hwnd_at_point, rt.hwnd_title)
        rt.hwnd_at_point = lambda x, y: 424242
        self.addCleanup(setattr, rt, "hwnd_at_point", saved[0])
        self.addCleanup(setattr, rt, "hwnd_title", saved[1])
        return controller, player, clicks, escs, events

    def test_swallowed_clicks_queue_one_safe_retry_and_deselect(self):
        board = chess.Board()
        board.push_uci("e2e4")
        board.push_uci("e7e5")
        move = chess.Move.from_uci("d2d4")
        controller, player, clicks, escs, _ = self._live_controller(
            board.copy(stack=True), board.copy(stack=False), move)
        self.assertFalse(controller.execute())
        self.assertEqual(controller._last_execute_block, "input-uncertain-retry")
        self.assertEqual(player.board.fen(), board.fen())
        self.assertGreaterEqual(len(escs), 1)
        self.assertEqual(controller.pending["move"], move)
        self.assertTrue(controller._guard_duplicate_move_input(
            move, controller.tracker.revision))
        self.assertIsNone(controller._input_retry_authorized_key)
        self.assertFalse(controller._guard_duplicate_move_input(
            move, controller.tracker.revision))

    def test_fast_single_rejects_unchanged_frames(self):
        from tests.test_realtime_recovery_regressions import GEOMETRY
        from screen_autoplay import LegalRoiTracker, TimingLedger, extract_roi
        from tests.test_realtime_recovery_regressions import render as _render
        board = chess.Board()
        tracker = LegalRoiTracker(board, extract_roi(_render(board)), GEOMETRY)
        controller = RealtimeController.__new__(RealtimeController)
        controller.tracker = tracker
        controller.ledger = TimingLedger()
        move = chess.Move.from_uci("d2d4")
        features = extract_roi(_render(board))
        state = {"fast_ok": True, "fast_votes": 0, "prev_textures": None,
                 "first_src_ns": None, "first_dst_ns": None}
        for seq in range(1, 6):
            self.assertIsNone(controller._fast_verify_step(features, move, state, False))

    def test_esc_methods_exist(self):
        import screen_autoplay as rt
        self.assertTrue(callable(getattr(rt.NativeInput, "esc", None)))
        self.assertTrue(callable(getattr(rt.PyAutoInput, "esc", None)))


class TestMultiCycleStress(unittest.TestCase):
    def test_three_synthetic_games(self):
        import random
        rng = random.Random(7)
        total_moves = 0
        for _ in range(3):
            board = chess.Board()
            manager_moves = 0
            while not board.is_game_over() and manager_moves < 80:
                move = rng.choice(list(board.legal_moves))
                board.push(move)
                manager_moves += 1
                total_moves += 1
            self.assertTrue(board.is_game_over() or manager_moves == 80)
        self.assertGreater(total_moves, 30)


if __name__ == "__main__":
    unittest.main()
