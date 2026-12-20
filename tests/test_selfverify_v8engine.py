"""Tests for SelfMoveVerifier (§1-6) and V8Engine (§67-68, §20)."""

import threading
import unittest

import chess

from screen_selfverify import (
    SelfMoveVerifier, expected_changes, piece_label,
    CONFIRMED, FAILED, PARTIAL,
)
from screen_vision import Reconstruction
from engine.v8_engine import V8Engine, MoveAnalysis


class FakePlayer:
    """Headless stand-in: scripted screen board + change gate."""

    def __init__(self, screen_board, change_after=1):
        self.screen = screen_board
        self.calls = 0
        self.change_after = change_after
        self.stop_event = threading.Event()
        self.scan_interval = 0.001

    def log(self, msg):
        pass

    def _capture(self):
        return "frame"

    def _board_roi_gray(self, f):
        self.calls += 1
        return self.calls

    def _roi_changed(self, a, c):
        return self.calls > self.change_after

    def _reconstruct(self, f, turn):
        return Reconstruction(self.screen, 0.9, False, "vision", [])

    @staticmethod
    def _diff_move(old, new):
        from screen_autoplay import ScreenAutoPlayer
        return ScreenAutoPlayer._diff_move(old, new)

    def _click_move(self, mv):
        pass


def _run(player, move, before):
    return SelfMoveVerifier(player, max_checks=2,
                            change_timeout_s=0.2).run(move, before)


class TestExpectedChanges(unittest.TestCase):
    def test_quiet(self):
        b = chess.Board()
        exp = expected_changes(b, chess.Move.from_uci("e2e4"))
        self.assertEqual(exp, {chess.E2: "empty", chess.E4: "P"})

    def test_castling(self):
        b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
        exp = expected_changes(b, chess.Move.from_uci("e1g1"))
        self.assertEqual(exp, {chess.E1: "empty", chess.F1: "R",
                               chess.G1: "K", chess.H1: "empty"})

    def test_en_passant(self):
        b = chess.Board(
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1")
        exp = expected_changes(b, chess.Move.from_uci("e5d6"))
        self.assertEqual(exp, {chess.E5: "empty", chess.D5: "empty",
                               chess.D6: "P"})

    def test_labels(self):
        self.assertEqual(piece_label(None), "empty")
        self.assertEqual(
            piece_label(chess.Piece(chess.QUEEN, chess.BLACK)), "q")


class TestSelfMoveVerifier(unittest.TestCase):
    def test_confirmed(self):
        b = chess.Board()
        after = b.copy(stack=False)
        after.push(chess.Move.from_uci("e2e4"))
        p = FakePlayer(after, change_after=2)
        self.assertEqual(
            _run(p, chess.Move.from_uci("e2e4"), b.copy(stack=False)),
            CONFIRMED)

    def test_failed_no_change(self):
        b = chess.Board()
        p = FakePlayer(b.copy(stack=False), change_after=10 ** 9)
        self.assertEqual(
            _run(p, chess.Move.from_uci("e2e4"), b.copy(stack=False)),
            FAILED)

    def test_partial_wrong_change(self):
        b = chess.Board()
        other = b.copy(stack=False)
        other.push(chess.Move.from_uci("d2d4"))
        p = FakePlayer(other, change_after=0)
        self.assertEqual(
            _run(p, chess.Move.from_uci("e2e4"), b.copy(stack=False)),
            PARTIAL)


class TestV8Engine(unittest.TestCase):
    def test_analyze_startpos_fast(self):
        from tests.runtime_assets import require_checkpoints
        require_checkpoints("models/v8_3m_strong.pt")
        from engine.fast_evaluate import FastNNUEEvaluator
        from engine.search import Searcher, SearchLimits
        ev = FastNNUEEvaluator("models/v8_3m_strong.pt")
        se = Searcher(ev, hash_size_mb=16,
                      model_path="models/v8_3m_strong.pt")
        eng = V8Engine(se, model_path="models/v8_3m_strong.pt",
                       log=lambda _: None)
        a = eng.analyze(chess.Board(),
                        SearchLimits(depth=2, movetime=200,
                                     use_book=False, use_experience=False))
        self.assertIsInstance(a, MoveAnalysis)
        self.assertIsNotNone(a.best_move)
        self.assertIn(a.best_move, chess.Board().legal_moves)
        self.assertGreaterEqual(a.nodes, 1)
        self.assertLessEqual(a.timing_ms["wall"], 2000)
        self.assertFalse(a.stalled)


if __name__ == "__main__":
    unittest.main()
