"""Stockfish integration tests: the engine wrappers must call the REAL
engine API (regression: _sf_play/_sf_analysis once recursed into
themselves -> RecursionError stack overflow in LIVE runs).

Uses the real bundled Stockfish binary; skipped cleanly when absent.
Headless, deterministic outcomes (legality/depth, not specific moves).
"""

import threading
import time
import unittest
import os
import signal
from pathlib import Path

import chess
import chess.engine

from screen_autoplay import ScreenAutoPlayer
from gui.web_server import ChessGameState


EXE = (Path(__file__).resolve().parent.parent / "stockfish"
       / "stockfish-windows-x86-64-universal.exe")


def _needs_engine(test):
    if not EXE.is_file():
        test.skipTest(f"stockfish binary missing: {EXE}")
    try:
        eng = chess.engine.SimpleEngine.popen_uci(str(EXE))
        eng.quit()
    except Exception as exc:
        test.skipTest(f"stockfish cannot start: {exc}")


def _player_with_engine():
    p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
    p._sf_lock = threading.RLock()
    p.stockfish = chess.engine.SimpleEngine.popen_uci(str(EXE))
    p.stop_event = threading.Event()
    return p


class TestStockfishWrappers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _needs_engine(cls)

    def _mk(self):
        p = _player_with_engine()
        self.addCleanup(lambda: p.stockfish.quit())
        return p

    def test_sf1_play_returns_legal_move(self):
        # SF1: real process, startpos, legal move out.
        p = self._mk()
        res = p._sf_play(chess.Board(),
                         chess.engine.Limit(time=0.15, depth=10),
                         info=chess.engine.INFO_ALL)
        self.assertIsNotNone(res.move)
        self.assertIn(res.move, chess.Board().legal_moves)

    def test_web_stockfish_play_honors_depth_with_time_limit(self):
        p = self._mk()
        game = ChessGameState()
        game.stockfish_engine = p.stockfish
        result = game._stockfish_play(chess.Board(), depth=2, movetime=5000)
        self.assertIn(result.move, chess.Board().legal_moves)
        self.assertEqual(int(result.info.get("depth", 0)), 2)

    def test_adaptive_profile_uses_requested_depth_and_think_cap(self):
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.depth = 50
        player.think_max_s = 9.0
        player._clock_generation = 0
        player._clock_state = None
        profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["min_depth"], 50)
        self.assertEqual(profile["max_depth"], 50)
        self.assertEqual(profile["clock_mode"], "unavailable")
        self.assertEqual(profile["hard_cap_s"], 1.0)
        self.assertEqual(profile["min_search_s"], 1.0)
        player._clock_state = {
            "own_s": 120.0,
            "generation": 0,
            "at": time.monotonic(),
        }
        profile = player._stockfish_adaptive_profile(chess.Board())
        self.assertEqual(profile["clock_mode"], "normal")
        self.assertEqual(profile["hard_cap_s"], 3.0)
        player.depth = 5
        self.assertEqual(player._stockfish_adaptive_profile(chess.Board())["hard_cap_s"], 0.8)

    def test_position_change_stops_stockfish_search_and_returns_for_retry(self):
        game = ChessGameState()
        self.addCleanup(lambda: game.stockfish_engine.quit()
                        if game.stockfish_engine is not None else None)
        result = {}

        def search():
            result["value"] = game.compute_ai_move(
                depth=50, movetime=60000,
                model_path="stockfish:bundled")

        worker = threading.Thread(target=search)
        worker.start()
        deadline = time.monotonic() + 2.0
        while game._active_analysis_event is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNotNone(game._active_analysis_event)
        game.set_models(black_model="stockfish:bundled")
        worker.join(timeout=3.0)
        self.assertFalse(worker.is_alive())
        self.assertTrue(result["value"][2].get("position_changed"))

    def test_impossible_reconstruction_never_reaches_engine(self):
        p = self._mk()
        damaged = chess.Board(
            "b1QnQn1r/qQrQr1qk/2Q5/4r3/2Q1b3/2BP1Q2/QnP2rQN/K1nNq2Q w - - 0 1")
        with self.assertRaises(ValueError):
            p._sf_play(damaged, chess.engine.Limit(depth=1))
        result = p._sf_play(chess.Board(), chess.engine.Limit(depth=2))
        self.assertIn(result.move, chess.Board().legal_moves)

    def test_sf2_analysis_info_depth_pv(self):
        # SF2: real info dict with depth and PV.
        p = self._mk()
        got = {}
        with p._sf_analysis(chess.Board(),
                            chess.engine.Limit(time=0.25, depth=8),
                            info=chess.engine.INFO_ALL) as analysis:
            for info in analysis:
                got = dict(info or {})
                if int(got.get("depth", 0) or 0) >= 6:
                    break
        self.assertGreaterEqual(int(got.get("depth", 0) or 0), 6)
        self.assertTrue(got.get("pv"))

    def test_sf3_twenty_ops_no_recursion(self):
        # SF3: 20 mixed play/analysis ops, no RecursionError/stack death.
        p = self._mk()
        for i in range(10):
            r = p._sf_play(chess.Board(),
                           chess.engine.Limit(time=0.05, depth=6))
            self.assertIsNotNone(r)
            with p._sf_analysis(
                    chess.Board(), chess.engine.Limit(time=0.05, depth=6),
                    info=chess.engine.INFO_BASIC) as an:
                for _ in an:
                    break

    def test_sf4_restart_searches_again(self):
        # SF4: quit + fresh process searches fine.
        p = self._mk()
        p.stockfish.quit()
        p.stockfish = chess.engine.SimpleEngine.popen_uci(str(EXE))
        res = p._sf_play(chess.Board(),
                         chess.engine.Limit(time=0.15, depth=8))
        self.assertIsNotNone(res.move)
        self.assertIn(res.move, chess.Board().legal_moves)

    def test_new_play_stops_active_foreground_analysis(self):
        p = self._mk()
        analysis = p._sf_analysis(chess.Board(), chess.engine.Limit(time=5.0))
        result = p._sf_play(chess.Board(), chess.engine.Limit(depth=2))
        self.assertIn(result.move, chess.Board().legal_moves)
        self.assertIsNone(p._sf_active_analysis)
        analysis.wait()

    def test_actual_crash_restart_preserves_position(self):
        p = _player_with_engine()
        self.addCleanup(p._close_stockfish)
        p.stockfish_path = str(EXE)
        p.stockfish_threads = 1
        p.stockfish_hash_mb = 16
        p._sf_ponder_enabled = False
        p.log = lambda message: None
        p.board = chess.Board()
        p.board.push_uci("e2e4")
        trusted = p.board.fen()
        old = p.stockfish
        old_pid = old.transport.get_pid()
        os.kill(old_pid, signal.SIGTERM)
        old.returncode.result(timeout=5.0)
        self.assertTrue(p._restart_stockfish("regression-crash"))
        self.assertNotEqual(old_pid, p.stockfish.transport.get_pid())
        self.assertTrue(old.returncode.done())
        self.assertEqual(p.board.fen(), trusted)
        result = p._sf_play(p.board.copy(stack=True), chess.engine.Limit(depth=2))
        self.assertIn(result.move, p.board.legal_moves)

    def test_restart_budget_blocks_fourth_rapid_attempt(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        p._sf_lock = threading.RLock()
        p._ponder_stop_now = lambda: None
        p._close_stockfish = lambda: None
        calls = []
        p._init_stockfish = lambda: calls.append(True)
        p.log = lambda message: None
        self.assertEqual([p._restart_stockfish("test") for _ in range(4)],
                         [True, True, True, False])
        self.assertEqual(len(calls), 3)

    def test_background_rejects_impossible_material(self):
        p = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        damaged = chess.Board(
            "b1QnQn1r/qQrQr1qk/2Q5/4r3/2Q1b3/2BP1Q2/QnP2rQN/K1nNq2Q w - - 0 1")
        with self.assertRaises(ValueError):
            p._sf_bg_play(damaged, chess.engine.Limit(depth=1))

    def test_sf5_background_foreground_no_deadlock(self):
        # SF5: background worker + foreground search share one UCI
        # transport via the lock without deadlock.
        p = self._mk()
        errors = []
        done = []

        def _bg():
            try:
                for _ in range(4):
                    p._sf_play(chess.Board(),
                               chess.engine.Limit(time=0.10, depth=8))
                done.append("bg")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=_bg, daemon=True)
        t0 = time.monotonic()
        t.start()
        try:
            for _ in range(4):
                p._sf_play(chess.Board(),
                           chess.engine.Limit(time=0.10, depth=8))
            done.append("fg")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        t.join(timeout=30.0)
        dt = time.monotonic() - t0
        self.assertFalse(t.is_alive(), "background worker deadlocked")
        self.assertEqual(errors, [])
        self.assertEqual(sorted(done), ["bg", "fg"])
        self.assertLess(dt, 30.0)


class TestStockfishNoWindowOptions(unittest.TestCase):
    def test_stockfish_processes_do_not_open_windows(self):
        from unittest.mock import Mock, patch
        player = ScreenAutoPlayer.__new__(ScreenAutoPlayer)
        player.stockfish = None
        player.stockfish_fg = None
        player.stockfish_bg = None
        player.stockfish_path = str(EXE)
        player.stockfish_threads = 1
        player.stockfish_hash_mb = 64
        player.hint_mode = False
        player.engine_mode = "stockfish"
        player._sf_ponder_enabled = False
        player._sf_lock = threading.RLock()
        player._sf_bg_lock = threading.RLock()
        player._bg_threads = 1
        player._analyst_hash_mb = 64
        player.log = Mock()
        player._lower_process_priority = Mock()
        engine = Mock()
        engine.id = {"name": "test"}
        with patch("screen_autoplay.chess_engine.SimpleEngine.popen_uci",
                   return_value=engine) as popen:
            player._init_stockfish()
            self.assertTrue(player._init_stockfish_bg())
        expected = {}
        if os.name == "nt":
            import subprocess
            expected["creationflags"] = getattr(
                subprocess, "CREATE_NO_WINDOW", 0)
        self.assertEqual(len(popen.call_args_list), 2)
        self.assertEqual(popen.call_args_list[0].kwargs, expected)
        self.assertEqual(popen.call_args_list[1].kwargs, expected)


if __name__ == "__main__":
    unittest.main()
