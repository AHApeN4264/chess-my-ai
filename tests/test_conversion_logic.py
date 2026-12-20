"""Tests: progress score + anti-draw warnings (pure functions, no model)."""
import unittest

import chess

from engine.conversion import (progress_score, anti_draw_warnings,
                               conversion_score, passed_pawns)


class TestProgressScore(unittest.TestCase):
    def test_pawn_push_positive(self):
        b = chess.Board("4k3/8/8/8/3P4/8/5PPP/4K3 w - - 0 1")
        a = b.copy(stack=False)
        a.push(chess.Move.from_uci("d4d5"))
        p = progress_score(b, a, chess.WHITE)
        self.assertGreater(p["total"], 0)
        self.assertGreater(p["pawn_advance"], 0)

    def test_capture_simplification(self):
        b = chess.Board("r3k3/8/8/8/8/8/5PPP/R3K3 w - - 0 1")
        a = b.copy(stack=False)
        a.push(chess.Move.from_uci("a1a8"))
        p = progress_score(b, a, chess.WHITE)
        self.assertGreater(p["simplification"], 400)

    def test_quiet_shuffle_near_zero(self):
        b = chess.Board("4k3/8/8/8/8/8/5PPP/4K2R w - - 0 1")
        a = b.copy(stack=False)
        a.push(chess.Move.from_uci("h1g1"))
        p = progress_score(b, a, chess.WHITE)
        self.assertLess(abs(p["total"]), 30)

    def test_passed_pawn_detected(self):
        b = chess.Board("4k3/8/8/3P4/8/8/5PPP/4K3 w - - 0 1")
        pp = passed_pawns(b, chess.WHITE)
        self.assertIn(chess.D5, pp)


class TestAntiDrawWarnings(unittest.TestCase):
    def test_repeat_while_winning(self):
        b = chess.Board()
        w = anti_draw_warnings(b, chess.Move.from_uci("g1f3"), 600.0, 2, 0.0)
        self.assertIn("repeats_position_while_winning", w)
        self.assertIn("winning_no_progress", w)

    def test_no_warning_when_losing(self):
        b = chess.Board()
        w = anti_draw_warnings(b, chess.Move.from_uci("g1f3"), -600.0, 3, 0.0)
        self.assertEqual(w, [])

    def test_no_warning_first_visit(self):
        b = chess.Board()
        w = anti_draw_warnings(b, chess.Move.from_uci("g1f3"), 600.0, 0, 10.0)
        self.assertEqual(w, [])

    def test_shuffle_suspect(self):
        b = chess.Board("4k3/8/8/8/8/8/5PPP/4K2R w - - 0 1")
        w = anti_draw_warnings(
            b, chess.Move.from_uci("h1g1"), 800.0, 1, 0.0)
        self.assertIn("winning_shuffle_suspect", w)


class TestConversionScoreUnchanged(unittest.TestCase):
    def test_promotion_bonus(self):
        b = chess.Board("4k3/1P6/8/8/8/8/5PPP/4K3 w - - 0 1")
        r = conversion_score(b, chess.Move.from_uci("b7b8q"), 300.0, 900.0)
        self.assertIn("promotion", r["flags"])

    def test_stalemate_risk(self):
        # Qxg7+?? stalemates: K vs Q ending gone wrong is flagged.
        b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        mv = chess.Move.from_uci("f7g7")
        if mv in b.legal_moves:
            r = conversion_score(b, mv, 900.0, 0.0)
            self.assertTrue(r["score"] < 0)


if __name__ == "__main__":
    unittest.main()
