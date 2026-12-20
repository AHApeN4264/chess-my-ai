"""Regression tests for engine/see.py (fixed 2026-09-17):
pawns/knights/kings never counted as attackers (`x in int` TypeError),
victim counted as its own recapturer, gain formula subtracted the
attacker instead of the captured piece with no side alternation.
All expectations below are hand-computed swap sequences.
"""
import unittest

import chess

from engine.see import see, _attacks


class TestSee(unittest.TestCase):
    def test_free_rook(self):
        b = chess.Board("r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        self.assertEqual(see(b, chess.Move.from_uci("a1a8")), 500)

    def test_poisoned_knight(self):
        # 1.Nxd5 cxd5 2.exd5 Qxd5: static +100, net -220.
        b = chess.Board(
            "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1")
        self.assertLess(see(b, chess.Move.from_uci("c3d5")), 0)

    def test_winning_knight_without_c6_pawn(self):
        # Same capture with no cxd5 recapture: 1.Nxd5 Qxd5 2.exd5 wins.
        b = chess.Board(
            "rnbqkbnr/ppp1pppp/8/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1")
        self.assertGreater(see(b, chess.Move.from_uci("c3d5")), 0)

    def test_quiet_move_zero(self):
        self.assertEqual(see(chess.Board(),
                             chess.Move.from_uci("e2e4")), 0)

    def test_pawn_attacks_recognized(self):
        b = chess.Board(
            "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1")
        occ = b.occupied
        self.assertTrue(_attacks(b, chess.C6, chess.D5, occ))
        self.assertTrue(_attacks(b, chess.E4, chess.D5, occ))
        self.assertFalse(_attacks(b, chess.E4, chess.E5, occ))

    def test_knight_attacks_recognized(self):
        b = chess.Board(
            "rnbqkbnr/pp2pppp/2p5/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1")
        occ = b.occupied
        self.assertTrue(_attacks(b, chess.C3, chess.D5, occ))
        self.assertFalse(_attacks(b, chess.C3, chess.C5, occ))

    def test_king_capture_returns_zero(self):
        # Illegal quirk move: SEE must not score a king capture.
        b = chess.Board("k7/8/1K6/8/8/8/8/R7 w - - 0 1")
        self.assertEqual(see(b, chess.Move.from_uci("a1a8")), 0)

    def test_en_passant_flat(self):
        b = chess.Board(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1")
        self.assertEqual(see(b, chess.Move.from_uci("e5d6")), 100)


if __name__ == "__main__":
    unittest.main()
