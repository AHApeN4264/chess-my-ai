import contextlib
import io
import threading
import time
import unittest

import chess

from engine.search import SearchLimits, Searcher
from engine.uci import UCIEngine


class DelayedPolicyEvaluator:
    actual_device = "cpu"

    def __init__(self, delay_s=0.0, delay_first_only=False):
        self.delay_s = delay_s
        self.delay_first_only = delay_first_only
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.entered = threading.Event()

    def policy_scores(self, board):
        with self.lock:
            self.calls += 1
            call = self.calls
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if self.delay_s and (not self.delay_first_only or call == 1):
                time.sleep(self.delay_s)
            return [0.0] * 64, [0.0] * 64
        finally:
            with self.lock:
                self.active -= 1

    def evaluate(self, board):
        return 0


class SearchDeadlineReliabilityTests(unittest.TestCase):
    def _run_delayed(self, delay_ms):
        evaluator = DelayedPolicyEvaluator(delay_ms / 1000.0)
        searcher = Searcher(evaluator, hash_size_mb=1,
                            model_path="models/v15_100m_a01.pt")
        board = chess.Board()
        started = time.perf_counter()
        move, _, _ = searcher.iterative_deepening(
            board.copy(), SearchLimits(
                depth=4, movetime=80, use_book=False,
                use_experience=False))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.assertIn(move, board.legal_moves)
        self.assertEqual(searcher.last_result_source, "v15-fallback")
        self.assertEqual(searcher.last_search_depth, 0)
        self.assertIn(searcher.policy_telemetry["status"],
                      ("inference-budget-expired", "deadline-expired"))
        self.assertTrue(searcher.policy_telemetry["inference_pending"])
        self.assertLess(elapsed_ms, 180.0)
        active = searcher._policy_active
        self.assertIsNotNone(active)
        self.assertTrue(active["done"].wait(delay_ms / 1000.0 + 0.5))
        active["thread"].join(0.2)
        self.assertFalse(active["thread"].is_alive())
        self.assertEqual(evaluator.active, 0)
        self.assertGreater(searcher.policy_telemetry["inference_overrun_ms"],
                           0.0)
        return elapsed_ms

    def test_delayed_policy_respects_budget_from_100_to_1000ms(self):
        observed = [self._run_delayed(delay) for delay in
                    (100, 250, 500, 1000)]
        self.assertEqual(len(observed), 4)

    def test_single_flight_rejects_overlap_and_recovers(self):
        evaluator = DelayedPolicyEvaluator(0.25, delay_first_only=True)
        searcher = Searcher(evaluator, hash_size_mb=1,
                            model_path="models/v15_100m_a01.pt")
        board = chess.Board()
        first, _, _ = searcher.iterative_deepening(
            board.copy(), SearchLimits(
                depth=2, movetime=80, use_book=False,
                use_experience=False))
        self.assertIn(first, board.legal_moves)
        self.assertTrue(evaluator.entered.is_set())
        second, _, _ = searcher.iterative_deepening(
            board.copy(), SearchLimits(
                depth=2, movetime=80, use_book=False,
                use_experience=False))
        self.assertIn(second, board.legal_moves)
        self.assertEqual(searcher.policy_telemetry["status"],
                         "single-flight-busy")
        self.assertEqual(evaluator.calls, 1)
        self.assertEqual(evaluator.max_active, 1)
        self.assertTrue(searcher._policy_active["done"].wait(1.0))
        searcher._policy_active["thread"].join(0.2)
        self.assertFalse(searcher._policy_active["thread"].is_alive())
        third, _, _ = searcher.iterative_deepening(
            board.copy(), SearchLimits(
                depth=1, movetime=2000, use_book=False,
                use_experience=False))
        self.assertIn(third, board.legal_moves)
        self.assertEqual(evaluator.calls, 2)
        self.assertEqual(evaluator.max_active, 1)

    def test_single_flight_is_shared_between_searchers(self):
        first_evaluator = DelayedPolicyEvaluator(0.25)
        second_evaluator = DelayedPolicyEvaluator()
        first = Searcher(first_evaluator, hash_size_mb=1,
                         model_path="models/v15_100m_a01.pt")
        second = Searcher(second_evaluator, hash_size_mb=1,
                          model_path="models/v15_100m_a01.pt")
        board = chess.Board()
        first_move = first.iterative_deepening(
            board.copy(), SearchLimits(
                depth=2, movetime=80, use_book=False,
                use_experience=False))[0]
        second_move = second.iterative_deepening(
            board.copy(), SearchLimits(
                depth=2, movetime=80, use_book=False,
                use_experience=False))[0]
        self.assertIn(first_move, board.legal_moves)
        self.assertIn(second_move, board.legal_moves)
        self.assertEqual(second.policy_telemetry["status"],
                         "single-flight-busy")
        self.assertEqual(second_evaluator.calls, 0)
        self.assertEqual(first_evaluator.max_active, 1)
        self.assertTrue(first._policy_active["done"].wait(1.0))
        first._policy_active["thread"].join(0.2)
        self.assertFalse(first._policy_active["thread"].is_alive())
        recovered, _, _ = second.iterative_deepening(
            board.copy(), SearchLimits(
                depth=1, movetime=2000, use_book=False,
                use_experience=False))
        self.assertIn(recovered, board.legal_moves)
        self.assertEqual(second_evaluator.calls, 1)

    def test_root_policy_is_reused_across_completed_depths(self):
        evaluator = DelayedPolicyEvaluator()
        searcher = Searcher(evaluator, hash_size_mb=1,
                            model_path="models/v15_100m_a01.pt")
        board = chess.Board()
        move, _, _ = searcher.iterative_deepening(
            board.copy(), SearchLimits(
                depth=2, movetime=3000, use_book=False,
                use_experience=False))
        self.assertIn(move, board.legal_moves)
        self.assertGreaterEqual(searcher.last_search_depth, 2)
        self.assertEqual(evaluator.calls, 1)
        self.assertEqual(searcher.last_result_source,
                         "v15-completed-iteration")

    def test_stop_during_unbounded_policy_wait_returns_legal_fallback(self):
        evaluator = DelayedPolicyEvaluator(0.5)
        searcher = Searcher(evaluator, hash_size_mb=1,
                            model_path="models/v15_100m_a01.pt")
        board = chess.Board()
        result = {}

        def search():
            result["move"] = searcher.iterative_deepening(
                board.copy(), SearchLimits(
                    infinite=True, use_book=False, use_experience=False))[0]

        thread = threading.Thread(target=search, daemon=True)
        thread.start()
        self.assertTrue(evaluator.entered.wait(1.0))
        started = time.perf_counter()
        searcher.stop()
        thread.join(0.2)
        self.assertFalse(thread.is_alive())
        self.assertLess((time.perf_counter() - started) * 1000.0, 150.0)
        self.assertIn(result["move"], board.legal_moves)
        self.assertEqual(searcher.last_result_source, "v15-fallback")
        self.assertTrue(searcher._policy_active["done"].wait(1.0))
        searcher._policy_active["thread"].join(0.2)
        self.assertFalse(searcher._policy_active["thread"].is_alive())

    def test_position_change_discards_stale_uci_result(self):
        evaluator = DelayedPolicyEvaluator(0.2)
        model_path = "models/v15_100m_a01.pt"
        engine = UCIEngine(model_path=model_path, evaluator=evaluator,
                           hash_size_mb=1)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            engine.cmd_go(["infinite"])
            self.assertTrue(evaluator.entered.wait(1.0))
            engine.cmd_position(["startpos", "moves", "e2e4"])
            engine.search_thread.join(0.2)
            self.assertFalse(engine.search_thread.is_alive())
            self.assertTrue(evaluator.calls == 1)
            self.assertTrue(engine.searcher._policy_active["done"].wait(1.0))
            engine.cmd_go(["depth", "1"])
            engine.search_thread.join(2.0)
        lines = [line for line in output.getvalue().splitlines()
                 if line.startswith("bestmove ")]
        self.assertEqual(len(lines), 1)
        move = chess.Move.from_uci(lines[0].split()[1])
        self.assertIn(move, engine.board.legal_moves)
        source_lines = [line for line in output.getvalue().splitlines()
                        if line.startswith("info string source=")]
        self.assertEqual(len(source_lines), 1)
        self.assertEqual(source_lines[0].split("=", 1)[1],
                         engine.searcher.last_result_source)

    def test_uci_stop_emits_one_legal_fallback_without_waiting_for_inference(self):
        evaluator = DelayedPolicyEvaluator(0.5)
        engine = UCIEngine(model_path="models/v15_100m_a01.pt",
                           evaluator=evaluator, hash_size_mb=1)
        board = engine.board.copy()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            engine.cmd_go(["infinite"])
            self.assertTrue(evaluator.entered.wait(1.0))
            started = time.perf_counter()
            engine.cmd_stop()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.assertLess(elapsed_ms, 200.0)
        lines = [line for line in output.getvalue().splitlines()
                 if line.startswith("bestmove ")]
        self.assertEqual(len(lines), 1)
        self.assertIn(chess.Move.from_uci(lines[0].split()[1]),
                      board.legal_moves)
        self.assertIn("source=v15-fallback", output.getvalue())
        self.assertTrue(engine.searcher._policy_active["done"].wait(1.0))
        engine.searcher._policy_active["thread"].join(0.2)
        self.assertFalse(engine.searcher._policy_active["thread"].is_alive())

    def test_explicit_auto_device_resolves_before_evaluator_init(self):
        model_path = "models/v15_100m_a01.pt"
        from unittest.mock import patch
        with patch("engine.uci.resolve_device", return_value="cpu") as resolve:
            engine = UCIEngine(model_path=model_path, device="auto",
                               evaluator=DelayedPolicyEvaluator())
        resolve.assert_called_once_with("auto")
        self.assertEqual(engine.device, "cpu")


if __name__ == "__main__":
    unittest.main()
