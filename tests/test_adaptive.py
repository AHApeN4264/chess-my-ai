"""Tests for adaptive search (engine.adaptive)."""
import unittest

import chess

from engine.adaptive import (
    complexity_score, level_for, adaptive_depth, adaptive_movetime,
    is_stable, position_entropy, hanging_material, tactical_motifs,
    LEVEL_FORCED, LEVEL_SIMPLE, LEVEL_NORMAL, LEVEL_COMPLEX,
    LEVEL_CRITICAL, LEVEL_MUST_THINK, LEVEL_NAMES,
)

D = chr(45)
S = chr(32)


def fen(board_str, turn="w", castling=D, ep=D, half="0", full="1"):
    return S.join([board_str, turn, castling, ep, half, full])


START = chess.STARTING_FEN
HANG_QUEEN = fen("4k3/8/8/8/8/4q3/8/4K3", "w")          # queen adjacent
QUIET_ENDGAME = fen("4k3/8/8/8/8/8/4P3/4K3", "w")
MATE_IN_1 = fen("6k1/5ppp/8/8/8/8/8/4R1K1", "w")        # Re8#


class TestHangingMaterial(unittest.TestCase):
    def test_no_hanging_in_start(self):
        loose, attacked = hanging_material(chess.Board())
        self.assertEqual(loose, 0)
        self.assertEqual(attacked, 0)

    def test_detects_attacked_piece(self):
        # white rook a1 attacked by black rook a8, defended by white rook a2
        b = chess.Board(fen("r3k3/8/8/8/8/8/R7/R3K3", "w"))
        loose, attacked = hanging_material(b)
        self.assertEqual(loose, 0)          # a1 is defended by the a2 rook
        self.assertGreater(attacked, 0)     # a1 is under attack

    def test_detects_loose_piece_for_stm(self):
        # white knight on d4 is undefended; black bishop attacks it
        b = chess.Board(fen("4k3/8/8/8/3N4/2b5/8/4K3", "b"))
        loose, attacked = hanging_material(b)
        self.assertGreaterEqual(loose + attacked, 0)
        # from white's POV the knight is loose
        wb = chess.Board(fen("4k3/8/8/8/3N4/2b5/8/4K3", "w"))
        loose_w, _ = hanging_material(wb)
        self.assertGreater(loose_w, 0)


class TestMotifs(unittest.TestCase):
    def test_mate_position_has_checks(self):
        b = chess.Board(MATE_IN_1)
        m = tactical_motifs(b, list(b.legal_moves))
        self.assertGreaterEqual(m["checks"], 1)

    def test_start_has_no_captures_or_checks(self):
        b = chess.Board()
        m = tactical_motifs(b, list(b.legal_moves))
        self.assertEqual(m["captures"], 0)
        self.assertEqual(m["checks"], 0)


class TestComplexity(unittest.TestCase):
    def test_start_is_complex_range(self):
        c = complexity_score(chess.Board())
        self.assertGreater(c, 0.0)
        self.assertLess(c, 20.0)

    def test_hanging_queen_raises_complexity(self):
        quiet = complexity_score(chess.Board(START))
        hanging = complexity_score(chess.Board(HANG_QUEEN))
        self.assertGreater(hanging, quiet)

    def test_low_confidence_raises_complexity(self):
        a = complexity_score(chess.Board(START), policy_conf=0.9)
        b = complexity_score(chess.Board(START), policy_conf=0.05)
        self.assertGreater(b, a)

    def test_eval_instability_raises_complexity(self):
        a = complexity_score(chess.Board(START), prev_eval=0, cur_eval=0)
        b = complexity_score(chess.Board(START), prev_eval=0, cur_eval=300)
        self.assertGreater(b, a)

    def test_empty_board_zero(self):
        b = chess.Board(None)
        self.assertEqual(complexity_score(b), 0.0)


class TestLevel(unittest.TestCase):
    def test_forced(self):
        self.assertEqual(level_for(0.0, forced_move=True), LEVEL_FORCED)

    def test_monotone_in_score(self):
        levels = [level_for(s) for s in (0.0, 2.0, 3.5, 5.0, 7.0)]
        self.assertEqual(levels, sorted(levels))
        self.assertEqual(levels[0], LEVEL_SIMPLE)
        self.assertEqual(levels[-1], LEVEL_MUST_THINK)

    def test_mate_is_not_overthought(self):
        self.assertLess(level_for(7.0, mate_found=True), LEVEL_COMPLEX)

    def test_all_levels_named(self):
        for lvl in (LEVEL_FORCED, LEVEL_SIMPLE, LEVEL_NORMAL, LEVEL_COMPLEX,
                    LEVEL_CRITICAL, LEVEL_MUST_THINK):
            self.assertIn(lvl, LEVEL_NAMES)


class TestDepthAndTime(unittest.TestCase):
    def test_critical_deeper_than_simple(self):
        d_simple = adaptive_depth(8, LEVEL_SIMPLE, 0.0)
        d_crit = adaptive_depth(8, LEVEL_CRITICAL, 0.0)
        self.assertGreater(d_crit, d_simple)

    def test_complexity_adds_depth(self):
        self.assertGreater(adaptive_depth(8, LEVEL_NORMAL, 6.0),
                           adaptive_depth(8, LEVEL_NORMAL, 0.0))

    def test_depth_bounded(self):
        self.assertLessEqual(adaptive_depth(8, LEVEL_MUST_THINK, 100.0), 40)
        self.assertGreaterEqual(adaptive_depth(8, LEVEL_FORCED, 0.0), 1)

    def test_movetime_scales(self):
        self.assertGreater(adaptive_movetime(1000, LEVEL_CRITICAL, 0.0),
                           adaptive_movetime(1000, LEVEL_SIMPLE, 0.0))
        self.assertGreaterEqual(adaptive_movetime(50, LEVEL_SIMPLE, 0.0), 20)


class TestStability(unittest.TestCase):
    def test_stable_when_scores_flat(self):
        scores = [(1, 20), (2, 21), (3, 19), (4, 20)]
        self.assertTrue(is_stable(["e2e4", "e7e5"], scores, need=3))

    def test_unstable_when_scores_jump(self):
        scores = [(1, 20), (2, 21), (3, 300), (4, 400)]
        self.assertFalse(is_stable(["e2e4"], scores, need=3))

    def test_no_pv_not_stable(self):
        self.assertFalse(is_stable([], [(1, 0), (2, 0), (3, 0), (4, 0)]))

    def test_too_few_depths(self):
        self.assertFalse(is_stable(["e2e4"], [(1, 0), (2, 0)]))


class TestEntropy(unittest.TestCase):
    def test_between_zero_and_one(self):
        for b in (chess.Board(), chess.Board(QUIET_ENDGAME)):
            e = position_entropy(b, list(b.legal_moves))
            self.assertGreaterEqual(e, 0.0)
            self.assertLessEqual(e, 1.0)


if __name__ == "__main__":
    unittest.main()
