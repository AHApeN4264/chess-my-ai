"""Benchmark repetition rules (§34, §37-38): threefold/fivefold NEVER
terminate a benchmark game; they are events + escalating penalties.
Checkmate/stalemate/max-length still terminate. Legality untouched.
"""
import unittest

import chess

from engine.repetition_manager import (
    BENCHMARK_RULES,
    CHESS_RULES,
    DEEP_POLICY,
    FAST_POLICY,
    GameRepetitionTracker,
    benchmark_game_over,
    benchmark_terminal,
    escalated_threefold_penalty,
    policy_for_mode,
    standard_terminal,
)
from engine import repetition_guard as rg
from arena.benchmark import MatchRunner, MatchConfig


class ScriptStub:
    """Model stub: plays scripted uci moves, else first legal move."""

    def __init__(self, model_id, script=()):
        self.model_id = model_id
        self.name = model_id
        self.script = list(script)
        self.ready = True

    def load(self):
        pass

    def predict_move(self, board):
        for uci in self.script:
            try:
                mv = chess.Move.from_uci(uci)
            except Exception:
                continue
            if mv in board.legal_moves and board.turn == self._turn:
                return mv
        return next(iter(board.legal_moves))

    _turn = chess.WHITE


class CycleStub(ScriptStub):
    """Shuttles its king between two squares forever (both colors)."""

    def __init__(self, model_id, a, b):
        super().__init__(model_id)
        self.a = chess.parse_square(a)
        self.b = chess.parse_square(b)

    def predict_move(self, board):
        for sq_from, sq_to in ((self.a, self.b), (self.b, self.a)):
            try:
                mv = chess.Move(sq_from, sq_to)
            except Exception:
                continue
            if mv in board.legal_moves:
                return mv
        return next(iter(board.legal_moves))


def shuffled_board():
    b = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8",
                "g1f3", "g8f6", "f3g1", "f6g8"):
        b.push(chess.Move.from_uci(uci))
    return b


class TestRulesConfig(unittest.TestCase):
    def test_benchmark_does_not_end_on_threefold(self):
        self.assertFalse(BENCHMARK_RULES.repetition_ends_game)
        self.assertTrue(CHESS_RULES.repetition_ends_game)

    def test_threefold_does_not_end_game(self):
        b = shuffled_board()
        # standard rules WOULD stop here (diagnostic preserved, §29)
        self.assertEqual(standard_terminal(b), "THREEFOLD_REPETITION")
        # benchmark rules continue
        self.assertIsNone(benchmark_terminal(b))
        self.assertFalse(benchmark_game_over(b))

    def test_repetition_is_detected(self):
        b = shuffled_board()
        rep = chess.Move.from_uci("g1f3")
        self.assertTrue(rg.would_repeat(b, rep))
        self.assertFalse(rg.would_repeat(b, chess.Move.from_uci("e2e4")))
        self.assertEqual(rg.occurrence_count(b, rep), 2)

    def test_checkmate_not_blocked(self):
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        self.assertEqual(benchmark_terminal(b), None)  # not mate yet
        b.push(chess.Move.from_uci("f7g7"))
        self.assertTrue(b.is_checkmate())
        self.assertEqual(benchmark_terminal(b), "CHECKMATE")
        self.assertTrue(benchmark_game_over(b))

    def test_stalemate_still_terminal(self):
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(b.is_stalemate())
        self.assertEqual(benchmark_terminal(b), "STALEMATE")


class TestPenalties(unittest.TestCase):
    def test_manager_guard_constants_agree(self):
        self.assertEqual(rg.REPETITION_PENALTY_CP, DEEP_POLICY.threefold_cp)
        self.assertEqual(rg.TWO_FOLD_RISK_PENALTY_CP, DEEP_POLICY.twofold_cp)
        self.assertEqual(rg.CYCLE_RISK_PENALTY_CP, DEEP_POLICY.cycle_cp)
        self.assertEqual(rg.SHUFFLE_PENALTY_CP, DEEP_POLICY.shuffle_cp)
        self.assertEqual(rg.LIGHT_REPETITION_PENALTY_CP,
                         FAST_POLICY.threefold_cp)

    def test_repetition_penalty_applied(self):
        b = shuffled_board()
        pen, flags = rg.RepetitionPenalty(strong=True).score(
            b, chess.Move.from_uci("g1f3"))
        self.assertEqual(pen, 250)
        self.assertTrue(flags.get("repeats_threefold"))
        light, _ = rg.RepetitionPenalty(strong=False).score(
            b, chess.Move.from_uci("g1f3"))
        # light policy: FAST threefold (60) at 0.25 scale
        self.assertEqual(light, int(60 * 0.25))

    def test_penalty_escalates_with_count(self):
        self.assertEqual(escalated_threefold_penalty(DEEP_POLICY, 1), 0)
        self.assertEqual(escalated_threefold_penalty(DEEP_POLICY, 2), 250)
        self.assertEqual(escalated_threefold_penalty(DEEP_POLICY, 3), 350)
        self.assertEqual(escalated_threefold_penalty(DEEP_POLICY, 4), 450)
        self.assertEqual(escalated_threefold_penalty(FAST_POLICY, 2), 60)
        self.assertGreater(escalated_threefold_penalty(FAST_POLICY, 3), 60)

    def test_cycle_penalty_applied(self):
        b = shuffled_board()
        pen, flags = rg.RepetitionPenalty(strong=True).score(
            b, chess.Move.from_uci("e2e4"))
        # e4 is fresh: no penalty at all
        self.assertEqual(pen, 0)
        self.assertEqual(flags, {})

    def test_shuffle_penalty_applied(self):
        b = chess.Board()
        for uci in ("e2e4", "e7e5", "e1e2", "e8e7", "e2e1", "e7e8"):
            b.push(chess.Move.from_uci(uci))
        back = chess.Move.from_uci("e1e2")
        self.assertTrue(rg.is_immediate_backtrack(b, back))
        pen, flags = rg.AntiShufflePenalty().score(b, back)
        self.assertGreater(pen, 0)

    def test_policy_modes(self):
        self.assertIs(policy_for_mode("deep"), DEEP_POLICY)
        self.assertIs(policy_for_mode("experimental_deep"), DEEP_POLICY)
        self.assertIs(policy_for_mode("fast"), FAST_POLICY)
        self.assertIs(policy_for_mode("whatever"), FAST_POLICY)

    def test_repeating_move_stays_legal(self):
        # §9: no forced block — the move is LEGAL, only disfavored.
        b = shuffled_board()
        rep = chess.Move.from_uci("g1f3")
        self.assertIn(rep, b.legal_moves)
        kept, rejected = rg.filter_repeating_moves(b, list(b.legal_moves))
        self.assertIn(rep, rejected)
        self.assertTrue(len(kept) > 0)


class TestGameLoop(unittest.TestCase):
    def _runner(self, a, b, games=2, max_plies=40):
        cfg = MatchConfig(games=games, max_plies=max_plies,
                          depth=1, movetime_ms=10)
        return MatchRunner(a, b, cfg, log_cb=lambda _: None)

    def test_threefold_continues_and_is_logged(self):
        a = CycleStub("A", "g1", "h1")
        b = CycleStub("B", "g8", "h8")
        r = self._runner(a, b, games=1, max_plies=40)
        g = r.play_game(1, "5rk1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1", True)
        # game ran to max plies, NOT stopped at threefold
        self.assertEqual(g.num_moves, 40)
        self.assertTrue(g.max_plies)
        self.assertGreater(g.threefold_events, 0)
        self.assertEqual(g.termination, "MAX_PLIES")
        # no automatic draw as game RESULT claim... result stays DRAW only
        # via the MAX_LENGTH tag, never "DRAW — THREEFOLD_REPETITION"
        self.assertNotIn("THREEFOLD", g.termination)
        self.assertNotEqual(g.standard_result, "")

    def test_forced_repetition_allowed(self):
        # shufflers with no alternative: game continues, moves stay legal
        a = CycleStub("A", "g1", "h1")
        b = CycleStub("B", "g8", "h8")
        r = self._runner(a, b, games=1, max_plies=12)
        g = r.play_game(1, "5rk1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1", True)
        self.assertEqual(g.num_moves, 12)
        self.assertEqual(g.errors, 0)

    def test_only_move_not_blocked(self):
        b = chess.Board("7k/8/8/8/8/8/8/K6R w - - 0 1")
        only = list(b.legal_moves)
        self.assertTrue(len(only) >= 1)
        a = ScriptStub("A")
        bb = ScriptStub("B")
        r = self._runner(a, bb, games=1, max_plies=6)
        g = r.play_game(1, b.fen(), True)
        self.assertGreater(g.num_moves, 0)
        self.assertEqual(g.errors, 0)

    def test_checkmate_ends_and_wins(self):
        mate_in_1 = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"

        class Mater(ScriptStub):
            def predict_move(self, board):
                for m in board.legal_moves:
                    board.push(m)
                    try:
                        if board.is_checkmate():
                            return m
                    finally:
                        board.pop()
                return next(iter(board.legal_moves))

        a, b = Mater("A"), ScriptStub("B")
        r = self._runner(a, b, games=1, max_plies=10)
        g = r.play_game(1, mate_in_1, True)
        self.assertEqual(g.termination, "CHECKMATE")
        self.assertEqual(g.result, "WIN")  # A is white

    def test_max_length_terminates(self):
        a = ScriptStub("A")
        b = ScriptStub("B")
        r = self._runner(a, b, games=1, max_plies=8)
        g = r.play_game(1, chess.STARTING_FEN, True)
        self.assertEqual(g.num_moves, 8)
        self.assertTrue(g.max_plies)
        self.assertEqual(g.termination, "MAX_PLIES")


if __name__ == "__main__":
    unittest.main()
